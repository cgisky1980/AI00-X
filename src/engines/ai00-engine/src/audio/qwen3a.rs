//! Qwen3-ASR audio encoder (`clip.audio.projector_type = "qwen3a"`): mel chunks -> 3 conv2d + GELU_erf ->
//! 7680-d frame features -> 896-d projection -> 18-layer non-causal LayerNorm transformer -> 1024-d embeddings.
//! Mirrors llama.cpp `tools/mtmd/models/qwen3a.cpp`.

use super::mel::{MelWindow, qwen3a_tokens_for_frames};
use super::{f32_vec, gelu_erf, layer_norm_rows, linear_batch, tensor};
use crate::gguf::Gguf;
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};

struct Conv2d {
    w: Vec<f32>,
    b: Vec<f32>,
    ic: usize,
    oc: usize,
    kw: usize,
    kh: usize,
}

impl Conv2d {
    fn load(g: &Gguf, prefix: &str) -> Result<Self> {
        let t = g.tensors.get(&format!("{prefix}.weight")).with_context(|| format!("missing {prefix}.weight"))?;
        ensure!(t.dims.len() == 4, "{prefix}: conv2d needs 4 dims, got {:?}", t.dims);
        let (kw, kh, ic, oc) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize, t.dims[3] as usize);
        let w = f32_vec(g, &format!("{prefix}.weight"))?;
        let b = f32_vec(g, &format!("{prefix}.bias"))?;
        ensure!(w.len() == kw * kh * ic * oc, "{prefix}: weight {} values, expected {}", w.len(), kw * kh * ic * oc);
        ensure!(b.len() == oc, "{prefix}: bias {} values, expected {oc}", b.len());
        Ok(Self { w, b, ic, oc, kw, kh })
    }

    /// Conv2d with kw=kh=3, stride (2,2), pad (1,1) on token-major per-chunk maps `[ic][h][t]`; adds bias and GELU_erf.
    /// Uses im2col + `sgemm_nt` (the raw weight layout `[oc][ic][kh][kw]` is already `[oc][kdim]`).
    fn forward(&self, xs: &[Vec<f32>], h_in: usize, t_in: usize) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        let (kh, kw, oc) = (self.kh, self.kw, self.oc);
        let (h_out, t_out) = (h_in.div_ceil(2), t_in.div_ceil(2));
        let kdim = self.ic * kh * kw;
        let p = h_out * t_out;
        xs.par_iter()
            .map(|x| {
                let mut out_p = vec![0f32; p * oc];
                out_p.par_chunks_mut(64 * oc).enumerate().for_each(|(bi, block)| {
                    let m = block.len() / oc;
                    let p0 = bi * 64;
                    let mut xcat = vec![0f32; m * kdim];
                    for r in 0..m {
                        let pos = p0 + r;
                        let y = pos / t_out;
                        let tx = pos % t_out;
                        let row = &mut xcat[r * kdim..(r + 1) * kdim];
                        for ic in 0..self.ic {
                            let in_off = ic * h_in * t_in;
                            for ky in 0..kh {
                                let iy = (2 * y + ky) as isize - 1;
                                if iy < 0 || iy >= h_in as isize {
                                    continue;
                                }
                                for kx in 0..kw {
                                    let ix = (2 * tx + kx) as isize - 1;
                                    if ix < 0 || ix >= t_in as isize {
                                        continue;
                                    }
                                    row[(ic * kh + ky) * kw + kx] = x[in_off + iy as usize * t_in + ix as usize];
                                }
                            }
                        }
                    }
                    crate::weights::sgemm_nt(&xcat, &self.w, block, m, oc, kdim, oc, 1.0);
                });
                let mut out = vec![0f32; oc * p];
                for (pos, row) in out_p.chunks_exact(oc).enumerate() {
                    for o in 0..oc {
                        out[o * p + pos] = gelu_erf(row[o] + self.b[o]);
                    }
                }
                out
            })
            .collect()
    }
}

struct Block {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: Tensor<'static>,
    q_b: Vec<f32>,
    k_w: Tensor<'static>,
    k_b: Vec<f32>,
    v_w: Tensor<'static>,
    v_b: Vec<f32>,
    o_w: Tensor<'static>,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    up_w: Tensor<'static>,
    up_b: Vec<f32>,
    down_w: Tensor<'static>,
    down_b: Vec<f32>,
}

pub struct Qwen3a {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub eps: f32,
    n_mel: usize,
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    pos: Vec<f32>,
    conv_out_w: Tensor<'static>,
    conv_out_b: Vec<f32>,
    layers: Vec<Block>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mlp1_w: Tensor<'static>,
    mlp1_b: Vec<f32>,
    mlp2_w: Tensor<'static>,
    mlp2_b: Vec<f32>,
}

fn u64_meta(g: &Gguf, key: &str) -> Result<usize> {
    Ok(g.get(key).with_context(|| format!("missing {key}"))?.as_u64().with_context(|| format!("{key}: not an integer"))? as usize)
}

impl Qwen3a {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(path).with_context(|| format!("opening {}", path.display()))?));
        let ptype = g.get("clip.audio.projector_type").ok().and_then(|v| v.as_str()).unwrap_or("");
        ensure!(ptype == "qwen3a", "unsupported audio projector '{ptype}' (expected qwen3a)");
        let n_layer = u64_meta(g, "clip.audio.block_count")?;
        let n_embd = u64_meta(g, "clip.audio.embedding_length")?;
        let n_ff = u64_meta(g, "clip.audio.feed_forward_length")?;
        let n_head = u64_meta(g, "clip.audio.attention.head_count")?;
        let n_mel = u64_meta(g, "clip.audio.num_mel_bins")?;
        let eps = g.get("clip.audio.attention.layer_norm_epsilon")?.as_f32().context("clip.audio.attention.layer_norm_epsilon")?;
        ensure!(n_mel == 128 && n_embd % n_head == 0, "qwen3a: unexpected shape mel={n_mel} embd={n_embd} heads={n_head}");
        let conv1 = Conv2d::load(g, "a.conv2d.1")?;
        let conv2 = Conv2d::load(g, "a.conv2d.2")?;
        let conv3 = Conv2d::load(g, "a.conv2d.3")?;
        let pos_all = f32_vec(g, "a.position_embd.weight")?;
        ensure!(pos_all.len() >= 13 * n_embd, "a.position_embd.weight too small");
        let pos = pos_all[..13 * n_embd].to_vec();
        let conv_out_w = tensor(g, "a.conv_out.weight")?;
        ensure!(conv_out_w.cols == 7680 && conv_out_w.rows == n_embd, "a.conv_out.weight: bad shape");
        let conv_out_b = f32_vec(g, "a.conv_out.bias").unwrap_or_default();
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("a.blk.{i}.{s}");
            let t = |s: &str| -> Result<Tensor<'static>> { tensor(g, &p(s)) };
            let q_w = t("attn_q.weight")?;
            ensure!(q_w.cols == n_embd && q_w.rows == n_embd, "{}: bad shape", p("attn_q.weight"));
            layers.push(Block {
                ln1_w: f32_vec(g, &p("ln1.weight"))?,
                ln1_b: f32_vec(g, &p("ln1.bias"))?,
                q_w,
                q_b: f32_vec(g, &p("attn_q.bias"))?,
                k_w: t("attn_k.weight")?,
                k_b: f32_vec(g, &p("attn_k.bias"))?,
                v_w: t("attn_v.weight")?,
                v_b: f32_vec(g, &p("attn_v.bias"))?,
                o_w: t("attn_out.weight")?,
                o_b: f32_vec(g, &p("attn_out.bias"))?,
                ln2_w: f32_vec(g, &p("ln2.weight"))?,
                ln2_b: f32_vec(g, &p("ln2.bias"))?,
                up_w: t("ffn_up.weight")?,
                up_b: f32_vec(g, &p("ffn_up.bias"))?,
                down_w: t("ffn_down.weight")?,
                down_b: f32_vec(g, &p("ffn_down.bias"))?,
            });
        }
        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            n_ff,
            eps,
            n_mel,
            conv1,
            conv2,
            conv3,
            pos,
            conv_out_w,
            conv_out_b,
            layers,
            post_ln_w: f32_vec(g, "a.post_ln.weight")?,
            post_ln_b: f32_vec(g, "a.post_ln.bias")?,
            mlp1_w: tensor(g, "mm.a.mlp.1.weight")?,
            mlp1_b: f32_vec(g, "mm.a.mlp.1.bias")?,
            mlp2_w: tensor(g, "mm.a.mlp.2.weight")?,
            mlp2_b: f32_vec(g, "mm.a.mlp.2.bias")?,
        })
    }

    /// Encode one mel window: returns `qwen3a_tokens_for_frames(n_frames)` rows of 1024-d embeddings.
    pub fn encode_window(&self, mel: &MelWindow) -> Result<Vec<Vec<f32>>> {
        let n_frames = mel.n_frames;
        let n_chunks = n_frames.div_ceil(100);
        let (h0, t0) = (self.n_mel, 100usize);
        let mut inp = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let mut chunk = vec![0f32; self.n_mel * 100];
            for f in 0..100 {
                let frame = c * 100 + f;
                if frame >= n_frames {
                    break;
                }
                for m in 0..self.n_mel {
                    chunk[m * 100 + f] = mel.data[m * n_frames + frame];
                }
            }
            inp.push(chunk);
        }
        let t_start = std::time::Instant::now();
        let c1 = self.conv1.forward(&inp, h0, t0);
        let (h1, t1) = (h0.div_ceil(2), t0.div_ceil(2)); // 64, 50
        let t_conv1 = t_start.elapsed().as_secs_f64();
        let c2 = self.conv2.forward(&c1, h1, t1);
        let (h2, t2) = (h1.div_ceil(2), t1.div_ceil(2)); // 32, 25
        let t_conv2 = t_start.elapsed().as_secs_f64();
        let c3 = self.conv3.forward(&c2, h2, t2);
        let t_conv3 = t_start.elapsed().as_secs_f64();
        let (h3, t3) = (h2.div_ceil(2), t2.div_ceil(2)); // 16, 13
        ensure!(h3 == 16 && t3 == 13 && self.conv3.oc == 480, "qwen3a conv output {h3}x{t3}x{}, expected 16x13x480", self.conv3.oc);

        let n_pos_all = n_chunks * t3;
        let n_out = qwen3a_tokens_for_frames(n_frames).min(n_pos_all);
        // frame features: index = f + 16 * c (OH fastest, then OC), 7680 per position.
        let mut feat = vec![0f32; n_out * 7680];
        for p in 0..n_out {
            let (chunk, tl) = (p / t3, p % t3);
            let src = &c3[chunk];
            for oc in 0..480 {
                for f in 0..h3 {
                    feat[p * 7680 + f + 16 * oc] = src[(oc * h3 + f) * t3 + tl];
                }
            }
        }
        let mut x = vec![0f32; n_out * self.n_embd];
        self.conv_out_w.matmul_tiled(&feat, n_out, &mut x);
        for (p, row) in x.chunks_exact_mut(self.n_embd).enumerate() {
            let tl = p % t3;
            let pos_row = &self.pos[tl * self.n_embd..(tl + 1) * self.n_embd];
            for (d, v) in row.iter_mut().enumerate() {
                *v += self.conv_out_b.get(d).copied().unwrap_or(0.0) + pos_row[d];
            }
        }
        // Transformer: non-causal full attention, pre-LayerNorm, GELU_erf FFN.
        let (nh, hd) = (self.n_head, self.n_embd / self.n_head);
        let scale = 1.0 / (hd as f32).sqrt();
        for layer in &self.layers {
            let h = layer_norm_rows(&x, self.n_embd, &layer.ln1_w, &layer.ln1_b, self.eps);
            let q = linear_batch(&layer.q_w, &layer.q_b, &h, n_out);
            let k = linear_batch(&layer.k_w, &layer.k_b, &h, n_out);
            let v = linear_batch(&layer.v_w, &layer.v_b, &h, n_out);
            let mut attn = vec![0f32; n_out * self.n_embd];
            for head in 0..nh {
                let off = head * hd;
                let mut scores = vec![0f32; n_out * n_out];
                for i in 0..n_out {
                    let qi = &q[i * self.n_embd + off..i * self.n_embd + off + hd];
                    for j in 0..n_out {
                        let kj = &k[j * self.n_embd + off..j * self.n_embd + off + hd];
                        scores[i * n_out + j] = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                }
                for i in 0..n_out {
                    let row = &mut scores[i * n_out..(i + 1) * n_out];
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for s in row.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for s in row.iter_mut() {
                        *s /= sum;
                    }
                    let dst = &mut attn[i * self.n_embd + off..i * self.n_embd + off + hd];
                    for j in 0..n_out {
                        let w = row[j];
                        if w == 0.0 {
                            continue;
                        }
                        let vj = &v[j * self.n_embd + off..j * self.n_embd + off + hd];
                        for d in 0..hd {
                            dst[d] += w * vj[d];
                        }
                    }
                }
            }
            let o = linear_batch(&layer.o_w, &layer.o_b, &attn, n_out);
            for (xv, ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            let h2 = layer_norm_rows(&x, self.n_embd, &layer.ln2_w, &layer.ln2_b, self.eps);
            let mut up = linear_batch(&layer.up_w, &layer.up_b, &h2, n_out);
            for v in up.iter_mut() {
                *v = gelu_erf(*v);
            }
            let down = linear_batch(&layer.down_w, &layer.down_b, &up, n_out);
            for (xv, dv) in x.iter_mut().zip(&down) {
                *xv += dv;
            }
        }
        let mut x = layer_norm_rows(&x, self.n_embd, &self.post_ln_w, &self.post_ln_b, self.eps);
        let mut h = linear_batch(&self.mlp1_w, &self.mlp1_b, &x, n_out);
        for v in h.iter_mut() {
            *v = gelu_erf(*v);
        }
        x = linear_batch(&self.mlp2_w, &self.mlp2_b, &h, n_out);
        let dim = self.mlp2_w.rows;
        crate::say!(
            "qwen3a window: frames={n_frames} chunks={n_chunks} tokens={n_out} conv={:.0}/{:.0}/{:.0}ms total={:.0}ms",
            t_conv1 * 1000.0,
            (t_conv2 - t_conv1) * 1000.0,
            (t_conv3 - t_conv2) * 1000.0,
            t_start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(x.chunks_exact(dim).map(<[f32]>::to_vec).collect())
    }
}
