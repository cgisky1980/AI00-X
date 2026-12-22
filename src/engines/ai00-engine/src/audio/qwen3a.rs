//! Qwen3-ASR audio encoder (`clip.audio.projector_type = "qwen3a"`): mel chunks -> 3 conv2d + GELU_erf ->
//! 7680-d frame features -> 896-d projection -> 18-layer non-causal LayerNorm transformer -> 1024-d embeddings.
//! Mirrors llama.cpp `tools/mtmd/models/qwen3a.cpp`.

use super::mel::{MelWindow, qwen3a_tokens_for_frames};
use super::{f32_vec, gelu_erf, layer_norm_rows, linear_batch, tensor};
use crate::backend::{Backend, Buf, GpuTensor, SAME_X};
use crate::gguf::Gguf;
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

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
    gpu: Option<Qwen3aGpu>,
}

const MAX_GPU_TOKENS: usize = 128;

struct GpuBlock {
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    o: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
}

struct GpuScratch {
    xin: Buf,
    proj: Buf,
    norm: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    o_out: Buf,
    up: Buf,
    down: Buf,
}

/// Packed fused-path state: all per-layer LayerNorm/bias vectors plus conv_out bias, position embeddings, post_ln and
/// mlp1 bias live in one device buffer (`params`); layer `li` starts at float offset `li * layer_stride`:
/// `[ln1_w, ln1_b, ln2_w, ln2_b, q_b, k_b, v_b, o_b, up_b(nf), down_b](ne)`.
struct FusedCtx {
    params: Buf,
    layer_stride: usize,
    conv_out_b_off: usize,
    pos_off: usize,
    post_ln_w_off: usize,
    post_ln_b_off: usize,
    mlp1_b_off: usize,
    mlp1_w: GpuTensor,
    mlp2_w: GpuTensor,
    out: Buf,
}

struct Qwen3aGpu {
    be: Box<dyn Backend>,
    conv_out_w: GpuTensor,
    layers: Vec<GpuBlock>,
    scratch: GpuScratch,
    fused: Option<FusedCtx>,
}

fn fused_push(p: &mut Vec<f32>, v: &[f32], n: usize) -> Result<()> {
    ensure!(v.len() == n, "qwen3a fused: vector of {} values, expected {n}", v.len());
    p.extend_from_slice(v);
    Ok(())
}

fn u64_meta(g: &Gguf, key: &str) -> Result<usize> {
    Ok(g.get(key).with_context(|| format!("missing {key}"))?.as_u64().with_context(|| format!("{key}: not an integer"))? as usize)
}

impl Qwen3a {
    pub fn open(path: &std::path::Path, gpu: bool) -> Result<Self> {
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
        let mut model = Self {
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
            gpu: None,
        };
        if gpu {
            match model.build_gpu() {
                Ok(g) => {
                    crate::say!("qwen3a: transformer on GPU ({}{})", g.be.name(), if g.fused.is_some() { ", fused" } else { "" });
                    model.gpu = Some(g);
                }
                Err(e) => crate::say!("qwen3a: GPU unavailable ({e:#}), using the CPU transformer"),
            }
        }
        Ok(model)
    }

    fn build_gpu(&self) -> Result<Qwen3aGpu> {
        let be = crate::backend::open(None, 0).context("qwen3a: open GPU device 0")?;
        let mut types = vec![crate::backend::upload_type(self.conv_out_w.ty)];
        for l in &self.layers {
            for t in [&l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.up_w, &l.down_w] {
                types.push(crate::backend::upload_type(t.ty));
            }
        }
        for t in [&self.mlp1_w, &self.mlp2_w] {
            types.push(crate::backend::upload_type(t.ty));
        }
        types.sort_by_key(|t| *t as u32);
        types.dedup();
        be.preflight(&types, false).context("qwen3a: GPU preflight")?;
        let up = |t: &Tensor| -> Result<GpuTensor> { be.upload(t).context("qwen3a: upload weight") };
        let conv_out_w = up(&self.conv_out_w)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(GpuBlock {
                q: up(&l.q_w)?,
                k: up(&l.k_w)?,
                v: up(&l.v_w)?,
                o: up(&l.o_w)?,
                up: up(&l.up_w)?,
                down: up(&l.down_w)?,
            });
        }
        let alloc = |elems: usize| -> Result<Buf> { be.alloc(elems * 4).context("qwen3a: GPU scratch") };
        let scratch = GpuScratch {
            xin: alloc(MAX_GPU_TOKENS * 7680)?,
            proj: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            norm: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            q: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            k: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            v: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            attn: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            o_out: alloc(MAX_GPU_TOKENS * self.n_embd)?,
            up: alloc(MAX_GPU_TOKENS * self.n_ff)?,
            down: alloc(MAX_GPU_TOKENS * self.n_embd)?,
        };
        let fused = if be.qwen3a_fused() {
            match self.build_fused(be.as_ref()) {
                Ok(f) => Some(f),
                Err(e) => {
                    crate::say!("qwen3a: fused GPU path unavailable ({e:#}), keeping the hybrid path");
                    None
                }
            }
        } else {
            None
        };
        Ok(Qwen3aGpu { be, conv_out_w, layers, scratch, fused })
    }

    /// Pack all vector parameters into one upload and upload the output MLP for `forward_gpu_fused`.
    fn build_fused(&self, be: &dyn Backend) -> Result<FusedCtx> {
        let (ne, nf, nh) = (self.n_embd, self.n_ff, self.n_head);
        ensure!(nh > 0 && ne == nh * 64, "qwen3a fused: embd {ne} / heads {nh} is not head_dim 64");
        ensure!(ne <= 1024 && ne % 64 == 0 && nf % 64 == 0, "qwen3a fused: widths embd={ne} ff={nf}");
        ensure!(!self.layers.is_empty(), "qwen3a fused: no layers");
        let mlp_h = self.mlp1_w.rows;
        ensure!(self.mlp1_w.cols == ne && self.mlp1_b.len() == mlp_h, "qwen3a fused: mm.a.mlp.1 shape");
        ensure!(self.mlp2_w.cols == mlp_h && self.mlp2_b.len() == self.mlp2_w.rows, "qwen3a fused: mm.a.mlp.2 shape");
        ensure!(mlp_h <= nf && mlp_h.is_multiple_of(64), "qwen3a fused: mlp width {mlp_h}");
        ensure!(self.pos.len() >= 13 * ne, "qwen3a fused: position embeddings");
        let layer_stride = 9 * ne + nf;
        let mut p: Vec<f32> = Vec::with_capacity(self.layers.len() * layer_stride + 16 * ne + mlp_h);
        for l in &self.layers {
            fused_push(&mut p, &l.ln1_w, ne)?;
            fused_push(&mut p, &l.ln1_b, ne)?;
            fused_push(&mut p, &l.ln2_w, ne)?;
            fused_push(&mut p, &l.ln2_b, ne)?;
            fused_push(&mut p, &l.q_b, ne)?;
            fused_push(&mut p, &l.k_b, ne)?;
            fused_push(&mut p, &l.v_b, ne)?;
            fused_push(&mut p, &l.o_b, ne)?;
            fused_push(&mut p, &l.up_b, nf)?;
            fused_push(&mut p, &l.down_b, ne)?;
        }
        let conv_out_b_off = p.len();
        if self.conv_out_b.is_empty() {
            p.resize(p.len() + ne, 0.0);
        } else {
            fused_push(&mut p, &self.conv_out_b, ne)?;
        }
        let pos_off = p.len();
        p.extend_from_slice(&self.pos[..13 * ne]);
        let post_ln_w_off = p.len();
        fused_push(&mut p, &self.post_ln_w, ne)?;
        let post_ln_b_off = p.len();
        fused_push(&mut p, &self.post_ln_b, ne)?;
        let mlp1_b_off = p.len();
        fused_push(&mut p, &self.mlp1_b, mlp_h)?;
        let params = be.alloc(p.len() * 4).context("qwen3a fused: params buffer")?;
        // SAFETY: f32 has no padding; hosts are little-endian.
        let bytes = unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), p.len() * 4) };
        be.htod(bytes, &params, 0).context("qwen3a fused: upload params")?;
        let mlp1_w = be.upload(&self.mlp1_w).context("qwen3a fused: upload mlp1")?;
        let mlp2_w = be.upload(&self.mlp2_w).context("qwen3a fused: upload mlp2")?;
        let out = be.alloc(MAX_GPU_TOKENS * self.mlp2_w.rows * 4).context("qwen3a fused: out buffer")?;
        Ok(FusedCtx { params, layer_stride, conv_out_b_off, pos_off, post_ln_w_off, post_ln_b_off, mlp1_b_off, mlp1_w, mlp2_w, out })
    }

    /// Fused GPU encode: conv_out, the 18-layer transformer, post_ln and the output MLP all stay in VRAM, with one
    /// upload of `feat` and one download of the `n_out x mlp2.rows` result. LayerNorm (plus residual bias adds),
    /// bias+position, bias+GELU and bias+attention run as single kernels (`qwen3a_*` in `kernels.cu`).
    fn forward_gpu_fused(&self, gpu: &Qwen3aGpu, fc: &FusedCtx, feat: &[f32], n_out: usize, t3: usize) -> Result<Vec<f32>> {
        ensure!(n_out <= MAX_GPU_TOKENS, "qwen3a: {n_out} tokens exceed GPU scratch ({MAX_GPU_TOKENS})");
        let be = gpu.be.as_ref();
        let sc = &gpu.scratch;
        let (ne, nf, nh) = (self.n_embd, self.n_ff, self.n_head);
        let hd = ne / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let p = fc.params.addr();
        let at = |off: usize| p + (off as u64) * 4;
        let ls = fc.layer_stride;
        let down_b = |li: usize| 8 * ne + nf + li * ls;

        Self::gpu_upload(be, feat, &sc.xin)?;
        be.gemm_dense(&gpu.conv_out_w, n_out, sc.xin.addr(), 7680, sc.proj.addr(), ne, 0).context("qwen3a fused: conv_out")?;
        be.qwen3a_conv_bias_pos(sc.proj.addr(), at(fc.conv_out_b_off), at(fc.pos_off), n_out, ne, t3)
            .context("qwen3a fused: conv bias/pos")?;
        for li in 0..self.layers.len() {
            let gl = &gpu.layers[li];
            let base = li * ls;
            let ln1_bias = if li == 0 { 0 } else { at(down_b(li - 1)) };
            be.qwen3a_ln(sc.proj.addr(), ln1_bias, at(base), at(base + ne), sc.norm.addr(), n_out, ne, self.eps)
                .context("qwen3a fused: ln1")?;
            be.gemm_dense(&gl.q, n_out, sc.norm.addr(), ne, sc.q.addr(), ne, 0).context("qwen3a fused: attn_q")?;
            be.gemm_dense(&gl.k, n_out, sc.norm.addr(), ne, sc.k.addr(), ne, SAME_X).context("qwen3a fused: attn_k")?;
            be.gemm_dense(&gl.v, n_out, sc.norm.addr(), ne, sc.v.addr(), ne, SAME_X).context("qwen3a fused: attn_v")?;
            be.qwen3a_attn(sc.q.addr(), sc.k.addr(), sc.v.addr(), at(base + 4 * ne), at(base + 5 * ne), at(base + 6 * ne), sc.attn.addr(), n_out, nh, hd, scale)
                .context("qwen3a fused: attn")?;
            be.gemm_dense(&gl.o, n_out, sc.attn.addr(), ne, sc.proj.addr(), ne, 2).context("qwen3a fused: attn_out")?;
            be.qwen3a_ln(sc.proj.addr(), at(base + 7 * ne), at(base + 2 * ne), at(base + 3 * ne), sc.norm.addr(), n_out, ne, self.eps)
                .context("qwen3a fused: ln2")?;
            be.gemm_dense(&gl.up, n_out, sc.norm.addr(), ne, sc.up.addr(), nf, 0).context("qwen3a fused: ffn_up")?;
            be.qwen3a_gelu_bias(sc.up.addr(), at(base + 8 * ne), n_out, nf).context("qwen3a fused: ffn_gelu")?;
            be.gemm_dense(&gl.down, n_out, sc.up.addr(), nf, sc.proj.addr(), ne, 2).context("qwen3a fused: ffn_down")?;
        }
        be.qwen3a_ln(sc.proj.addr(), at(down_b(self.layers.len() - 1)), at(fc.post_ln_w_off), at(fc.post_ln_b_off), sc.norm.addr(), n_out, ne, self.eps)
            .context("qwen3a fused: post_ln")?;
        let mlp_h = fc.mlp1_w.rows;
        be.gemm_dense(&fc.mlp1_w, n_out, sc.norm.addr(), ne, sc.up.addr(), mlp_h, 0).context("qwen3a fused: mlp1")?;
        be.qwen3a_gelu_bias(sc.up.addr(), at(fc.mlp1_b_off), n_out, mlp_h).context("qwen3a fused: mlp1_gelu")?;
        let dim = fc.mlp2_w.rows;
        be.gemm_dense(&fc.mlp2_w, n_out, sc.up.addr(), mlp_h, fc.out.addr(), dim, 0).context("qwen3a fused: mlp2")?;
        let mut tmp = Vec::new();
        let mut out = Vec::new();
        Self::gpu_download(be, &fc.out, n_out * dim, &mut tmp, &mut out)?;
        if !self.mlp2_b.is_empty() {
            for row in out.chunks_exact_mut(dim) {
                for (o, &bi) in self.mlp2_b.iter().enumerate() {
                    row[o] += bi;
                }
            }
        }
        Ok(out)
    }

    fn gpu_upload(be: &dyn Backend, data: &[f32], dst: &Buf) -> Result<()> {
        // SAFETY: f32 has no padding; hosts are little-endian.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        be.htod(bytes, dst, 0).context("qwen3a: htod")
    }

    fn gpu_download(be: &dyn Backend, src: &Buf, elems: usize, tmp: &mut Vec<u8>, out: &mut Vec<f32>) -> Result<()> {
        tmp.resize(elems * 4, 0);
        be.dtoh(src, 0, &mut tmp[..elems * 4]).context("qwen3a: dtoh")?;
        out.clear();
        out.extend(tmp[..elems * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        Ok(())
    }

    /// Project the 7680-d frame features, run the 18-layer transformer on GPU (with CPU attention/LayerNorm/GELU on the
    /// tiny [tokens][896] activations), and return the residual stream before `post_ln`.
    fn forward_gpu(&self, gpu: &Qwen3aGpu, feat: &[f32], n_out: usize, t3: usize) -> Result<Vec<f32>> {
        ensure!(n_out <= MAX_GPU_TOKENS, "qwen3a: {n_out} tokens exceed GPU scratch ({MAX_GPU_TOKENS})");
        let be = gpu.be.as_ref();
        let sc = &gpu.scratch;
        let (ne, nf, nh) = (self.n_embd, self.n_ff, self.n_head);
        let hd = ne / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut tmp_bytes = Vec::new();
        let mut x = Vec::new();

        Self::gpu_upload(be, feat, &sc.xin)?;
        be.gemm_dense(&gpu.conv_out_w, n_out, sc.xin.addr(), 7680, sc.proj.addr(), ne, 0).context("qwen3a: conv_out")?;
        Self::gpu_download(be, &sc.proj, n_out * ne, &mut tmp_bytes, &mut x)?;
        for (p, row) in x.chunks_exact_mut(ne).enumerate() {
            let tl = p % t3;
            let pos_row = &self.pos[tl * ne..(tl + 1) * ne];
            for (d, v) in row.iter_mut().enumerate() {
                *v += self.conv_out_b.get(d).copied().unwrap_or(0.0) + pos_row[d];
            }
        }

        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut attn = vec![0f32; n_out * ne];
        let mut o = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for (li, layer) in self.layers.iter().enumerate() {
            let gl = &gpu.layers[li];
            let h = layer_norm_rows(&x, ne, &layer.ln1_w, &layer.ln1_b, self.eps);
            Self::gpu_upload(be, &h, &sc.norm)?;
            be.gemm_dense(&gl.q, n_out, sc.norm.addr(), ne, sc.q.addr(), ne, 0).context("qwen3a: attn_q")?;
            be.gemm_dense(&gl.k, n_out, sc.norm.addr(), ne, sc.k.addr(), ne, SAME_X).context("qwen3a: attn_k")?;
            be.gemm_dense(&gl.v, n_out, sc.norm.addr(), ne, sc.v.addr(), ne, SAME_X).context("qwen3a: attn_v")?;
            Self::gpu_download(be, &sc.q, n_out * ne, &mut tmp_bytes, &mut q)?;
            Self::gpu_download(be, &sc.k, n_out * ne, &mut tmp_bytes, &mut k)?;
            Self::gpu_download(be, &sc.v, n_out * ne, &mut tmp_bytes, &mut v)?;
            for row in q.chunks_exact_mut(ne) {
                for (d, val) in row.iter_mut().enumerate() {
                    *val += layer.q_b[d];
                }
            }
            for row in k.chunks_exact_mut(ne) {
                for (d, val) in row.iter_mut().enumerate() {
                    *val += layer.k_b[d];
                }
            }
            for row in v.chunks_exact_mut(ne) {
                for (d, val) in row.iter_mut().enumerate() {
                    *val += layer.v_b[d];
                }
            }
            let heads: Vec<(usize, Vec<f32>)> = (0..nh)
                .into_par_iter()
                .map(|head| {
                    let off = head * hd;
                    let mut scores = vec![0f32; n_out * n_out];
                    for i in 0..n_out {
                        let qi = &q[i * ne + off..i * ne + off + hd];
                        for j in 0..n_out {
                            let kj = &k[j * ne + off..j * ne + off + hd];
                            scores[i * n_out + j] = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                    }
                    let mut out = vec![0f32; n_out * hd];
                    for i in 0..n_out {
                        let row = &mut scores[i * n_out..(i + 1) * n_out];
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0f32;
                        for s in row.iter_mut() {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let dst = &mut out[i * hd..(i + 1) * hd];
                        for j in 0..n_out {
                            let w = row[j] / sum;
                            if w == 0.0 {
                                continue;
                            }
                            let vj = &v[j * ne + off..j * ne + off + hd];
                            for d in 0..hd {
                                dst[d] += w * vj[d];
                            }
                        }
                    }
                    (head, out)
                })
                .collect();
            for (head, out) in heads {
                let off = head * hd;
                for i in 0..n_out {
                    attn[i * ne + off..i * ne + off + hd].copy_from_slice(&out[i * hd..(i + 1) * hd]);
                }
            }
            Self::gpu_upload(be, &attn, &sc.attn)?;
            be.gemm_dense(&gl.o, n_out, sc.attn.addr(), ne, sc.o_out.addr(), ne, 0).context("qwen3a: attn_out")?;
            Self::gpu_download(be, &sc.o_out, n_out * ne, &mut tmp_bytes, &mut o)?;
            for (xv, ov) in x.iter_mut().zip(&o) {
                *xv += *ov;
            }
            for row in x.chunks_exact_mut(ne) {
                for (d, val) in row.iter_mut().enumerate() {
                    *val += layer.o_b[d];
                }
            }
            let h2 = layer_norm_rows(&x, ne, &layer.ln2_w, &layer.ln2_b, self.eps);
            Self::gpu_upload(be, &h2, &sc.norm)?;
            be.gemm_dense(&gl.up, n_out, sc.norm.addr(), ne, sc.up.addr(), nf, 0).context("qwen3a: ffn_up")?;
            Self::gpu_download(be, &sc.up, n_out * nf, &mut tmp_bytes, &mut up)?;
            for (i, val) in up.iter_mut().enumerate() {
                *val = gelu_erf(*val + layer.up_b[i % nf]);
            }
            Self::gpu_upload(be, &up, &sc.up)?;
            be.gemm_dense(&gl.down, n_out, sc.up.addr(), nf, sc.down.addr(), ne, 0).context("qwen3a: ffn_down")?;
            Self::gpu_download(be, &sc.down, n_out * ne, &mut tmp_bytes, &mut down)?;
            for (xv, dv) in x.iter_mut().zip(&down) {
                *xv += *dv;
            }
            for row in x.chunks_exact_mut(ne) {
                for (d, val) in row.iter_mut().enumerate() {
                    *val += layer.down_b[d];
                }
            }
        }
        Ok(x)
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
        let fused = match &self.gpu {
            Some(gpu) if gpu.fused.is_some() => {
                let fc = gpu.fused.as_ref().unwrap();
                Some((self.forward_gpu_fused(gpu, fc, &feat, n_out, t3)?, fc.mlp2_w.rows))
            }
            _ => None,
        };
        let (x, dim) = if let Some(out) = fused {
            out
        } else {
            let x = match &self.gpu {
                Some(gpu) => self.forward_gpu(gpu, &feat, n_out, t3)?,
                None => {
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
                    x
                }
            };
            let x = layer_norm_rows(&x, self.n_embd, &self.post_ln_w, &self.post_ln_b, self.eps);
            let mut h = linear_batch(&self.mlp1_w, &self.mlp1_b, &x, n_out);
            for v in h.iter_mut() {
                *v = gelu_erf(*v);
            }
            (linear_batch(&self.mlp2_w, &self.mlp2_b, &h, n_out), self.mlp2_w.rows)
        };
        crate::say!(
            "qwen3a window: frames={n_frames} chunks={n_chunks} tokens={n_out} gpu={} conv={:.0}/{:.0}/{:.0}ms total={:.0}ms",
            self.gpu.is_some(),
            t_conv1 * 1000.0,
            (t_conv2 - t_conv1) * 1000.0,
            (t_conv3 - t_conv2) * 1000.0,
            t_start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(x.chunks_exact(dim).map(<[f32]>::to_vec).collect())
    }
}
