//! Qwen3-TTS code2wav decoder (`clip.gen.audio.projector_type = "qwen3tts_gen"`), from the mmproj GGUF.
//! RVQ dequantizer -> causal pre_conv -> 8-layer sliding-window transformer -> 2 ConvNeXt upsamplers ->
//! DAC decoder (SnakeBeta / ConvTranspose / residual dilated convs) -> 24 kHz mono PCM (1920 samples per frame).
//! Mirrors llama.cpp `tools/mtmd/models/qwen3tts-gen.cpp`; CPU sgemm (`weights::sgemm_nt`) and stateful convs.

use super::{f32_vec, layer_norm_rows, linear_batch, tensor};
use crate::gguf::Gguf;
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

const SWA_FRAMES: usize = 72;
const CODES_PER_FRAME: usize = 16;
const N_LAYER: usize = 8;
const N_EMBD: usize = 512;
const N_HEAD: usize = 16;
const D_HEAD: usize = 64; // attn_q/k/v project 512 -> 1024 (16 heads * 64)
const KV_CH: usize = N_HEAD * D_HEAD; // 1024
const N_FF: usize = 1024;
const TFN_EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 10_000.0;
pub const SAMPLES_PER_FRAME: usize = 1920;
const DAC_DILATIONS: [usize; 3] = [1, 3, 9];

struct Conv1d {
    k: usize,
    ic: usize,
    oc: usize,
    /// `[oc][k * ic]`, `k` outer then `ic` (matches the im2col row layout).
    wcat: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv1d {
    fn load(g: &Gguf, name: &str) -> Result<Self> {
        let t = g.tensors.get(&format!("{name}.weight")).with_context(|| format!("missing {name}.weight"))?;
        ensure!(t.dims.len() == 3, "{name}: conv1d weight dims {:?}", t.dims);
        let (k, ic, oc) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
        let w = f32_vec(g, &format!("{name}.weight"))?;
        let bias = f32_vec(g, &format!("{name}.bias"))?;
        ensure!(w.len() == k * ic * oc && bias.len() == oc, "{name}: bad conv1d shapes");
        let mut wcat = vec![0f32; oc * k * ic];
        for o in 0..oc {
            for i in 0..ic {
                for kk in 0..k {
                    wcat[o * (k * ic) + kk * ic + i] = w[(o * ic + i) * k + kk];
                }
            }
        }
        Ok(Self { k, ic, oc, wcat, bias })
    }

    /// Causal conv1d (stride 1, `dilation`) with left-context state `[pad][ic]` (`pad = (k-1)*dilation`).
    fn forward(&self, x: &[f32], t: usize, dilation: usize, state: &mut Vec<f32>) -> Vec<f32> {
        let pad = (self.k - 1) * dilation;
        if state.len() != pad * self.ic {
            state.clear();
            state.resize(pad * self.ic, 0.0);
        }
        let mut xf = vec![0f32; (pad + t) * self.ic];
        if pad > 0 {
            xf[..pad * self.ic].copy_from_slice(state);
        }
        xf[pad * self.ic..].copy_from_slice(&x[..t * self.ic]);
        let kdim = self.k * self.ic;
        let oc = self.oc;
        let mut out = vec![0f32; t * oc];
        let chunk = 256usize;
        out.par_chunks_mut(chunk * oc).enumerate().for_each(|(ci, out_chunk)| {
            let m = out_chunk.len() / oc;
            let t0 = ci * chunk;
            let mut xcat = vec![0f32; m * kdim];
            for r in 0..m {
                let dst = &mut xcat[r * kdim..(r + 1) * kdim];
                for kk in 0..self.k {
                    let row = t0 + r + kk * dilation;
                    dst[kk * self.ic..(kk + 1) * self.ic].copy_from_slice(&xf[row * self.ic..(row + 1) * self.ic]);
                }
            }
            crate::weights::sgemm_nt(&xcat, &self.wcat, out_chunk, m, oc, kdim, oc, 1.0);
        });
        for row in out.chunks_exact_mut(oc) {
            for (v, bv) in row.iter_mut().zip(&self.bias) {
                *v += *bv;
            }
        }
        if pad > 0 {
            state.copy_from_slice(&xf[t * self.ic..(t + pad) * self.ic]);
        }
        out
    }
}

struct ConvT {
    k: usize,
    ic: usize,
    oc: usize,
    stride: usize,
    trim: usize,
    /// One `[oc][ic]` matrix per kernel tap.
    w_by_k: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

impl ConvT {
    fn load(g: &Gguf, name: &str, stride: Option<usize>) -> Result<Self> {
        let t = g.tensors.get(&format!("{name}.weight")).with_context(|| format!("missing {name}.weight"))?;
        ensure!(t.dims.len() == 3, "{name}: conv_t weight dims {:?}", t.dims);
        let (k, oc, ic) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
        let w = f32_vec(g, &format!("{name}.weight"))?;
        let bias = f32_vec(g, &format!("{name}.bias"))?;
        ensure!(w.len() == k * oc * ic && bias.len() == oc, "{name}: bad conv_t shapes");
        let mut w_by_k = vec![vec![0f32; oc * ic]; k];
        for i in 0..ic {
            for o in 0..oc {
                for kk in 0..k {
                    w_by_k[kk][o * ic + i] = w[(i * oc + o) * k + kk];
                }
            }
        }
        let stride = stride.unwrap_or(k / 2);
        ensure!(k >= stride, "{name}: conv_t kernel {k} < stride {stride}");
        Ok(Self { k, ic, oc, stride, trim: k - stride, w_by_k, bias })
    }

    /// Causal transposed conv1d, stride `k/2`; output rows = `t * stride`, `state` tail `trim * oc`.
    fn forward(&self, x: &[f32], t: usize, state: &mut Vec<f32>) -> Vec<f32> {
        let oc = self.oc;
        if self.trim > 0 && state.len() != self.trim * oc {
            state.clear();
            state.resize(self.trim * oc, 0.0);
        }
        let parts: Vec<Vec<f32>> = (0..self.k)
            .into_par_iter()
            .map(|kk| {
                let mut p = vec![0f32; t * oc];
                crate::weights::sgemm_nt(x, &self.w_by_k[kk], &mut p, t, oc, self.ic, oc, 1.0);
                p
            })
            .collect();
        let emit_len = t * self.stride;
        let trim = self.trim;
        let mut y_full = vec![0f32; (emit_len + trim) * oc];
        for (kk, part) in parts.iter().enumerate() {
            for n in 0..t {
                let dst = &mut y_full[(n * self.stride + kk) * oc..(n * self.stride + kk + 1) * oc];
                let src = &part[n * oc..(n + 1) * oc];
                for o in 0..oc {
                    dst[o] += src[o];
                }
            }
        }
        let mut out = vec![0f32; emit_len * oc];
        if trim > 0 {
            let head = trim.min(emit_len);
            for r in 0..head {
                for o in 0..oc {
                    out[r * oc + o] = y_full[r * oc + o] + state[r * oc + o] + self.bias[o];
                }
            }
            for r in head..emit_len {
                for o in 0..oc {
                    out[r * oc + o] = y_full[r * oc + o] + self.bias[o];
                }
            }
            state.copy_from_slice(&y_full[emit_len * oc..(emit_len + trim) * oc]);
        } else {
            for r in 0..emit_len {
                for o in 0..oc {
                    out[r * oc + o] = y_full[r * oc + o] + self.bias[o];
                }
            }
        }
        out
    }
}

struct DwConv {
    k: usize,
    c: usize,
    /// `[c][k]`
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl DwConv {
    fn load(g: &Gguf, name: &str) -> Result<Self> {
        let t = g.tensors.get(&format!("{name}.weight")).with_context(|| format!("missing {name}.weight"))?;
        let (k, c) = (t.dims[0] as usize, t.dims[2] as usize);
        let w = f32_vec(g, &format!("{name}.weight"))?;
        let bias = f32_vec(g, &format!("{name}.bias"))?;
        ensure!(w.len() == k * c && bias.len() == c, "{name}: bad dwconv shapes");
        Ok(Self { k, c, w, bias })
    }

    fn forward(&self, x: &[f32], t: usize, state: &mut Vec<f32>) -> Vec<f32> {
        let pad = self.k - 1;
        let c = self.c;
        if state.len() != pad * c {
            state.clear();
            state.resize(pad * c, 0.0);
        }
        let mut xf = vec![0f32; (pad + t) * c];
        if pad > 0 {
            xf[..pad * c].copy_from_slice(state);
        }
        xf[pad * c..].copy_from_slice(&x[..t * c]);
        let mut out = vec![0f32; t * c];
        out.par_chunks_mut(64 * c).enumerate().for_each(|(ci, chunk)| {
            let m = chunk.len() / c;
            let t0 = ci * 64;
            for r in 0..m {
                let dst = &mut chunk[r * c..(r + 1) * c];
                let base = (t0 + r) * c;
                for ch in 0..c {
                    let mut acc = self.bias[ch];
                    let wch = &self.w[ch * self.k..(ch + 1) * self.k];
                    for kk in 0..self.k {
                        acc += xf[base + kk * c + ch] * wch[kk];
                    }
                    dst[ch] = acc;
                }
            }
        });
        if pad > 0 {
            state.copy_from_slice(&xf[t * c..(t + pad) * c]);
        }
        out
    }
}

struct TfmLayer {
    ln1: Vec<f32>,
    q: Tensor<'static>,
    k: Tensor<'static>,
    v: Tensor<'static>,
    o: Tensor<'static>,
    ls1: Vec<f32>,
    ln2: Vec<f32>,
    gate: Tensor<'static>,
    up: Tensor<'static>,
    down: Tensor<'static>,
    ls2: Vec<f32>,
}

struct UpBlock {
    conv: ConvT,
    dw: DwConv,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    pw1: Tensor<'static>,
    pw1_b: Vec<f32>,
    pw2: Tensor<'static>,
    pw2_b: Vec<f32>,
    gamma: Vec<f32>,
}

struct DacRes {
    a1: Vec<f32>,
    b1: Vec<f32>,
    conv1: Conv1d,
    a2: Vec<f32>,
    b2: Vec<f32>,
    conv2: Conv1d,
}

struct DacBlock {
    snake_a: Vec<f32>,
    snake_b: Vec<f32>,
    conv: ConvT,
    res: Vec<DacRes>,
}

pub struct C2wState {
    tfm_pos: usize,
    tfm_k: Vec<Vec<f32>>,
    tfm_v: Vec<Vec<f32>>,
    pre_conv: Vec<f32>,
    up_dw: Vec<Vec<f32>>,
    dac_entry: Vec<f32>,
    dac_tail: Vec<Vec<f32>>,
    dac_res: Vec<Vec<Vec<Vec<f32>>>>,
    dac_post: Vec<f32>,
}

pub struct Code2Wav {
    quant_first_cb: Vec<f32>,
    quant_rest_cb: Vec<f32>,
    quant_first_out: Tensor<'static>,
    quant_rest_out: Tensor<'static>,
    pre_conv: Conv1d,
    tfm_in: Tensor<'static>,
    tfm_in_b: Vec<f32>,
    tfm_layers: Vec<TfmLayer>,
    tfm_out_norm: Vec<f32>,
    tfm_out: Tensor<'static>,
    tfm_out_b: Vec<f32>,
    ups: Vec<UpBlock>,
    dac_entry: Conv1d,
    dac_blocks: Vec<DacBlock>,
    post_a: Vec<f32>,
    post_b: Vec<f32>,
    post_conv: Conv1d,
}

fn rms_norm_rows(x: &[f32], n: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (src, dst) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let ms = src.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..n {
            dst[i] = src[i] * inv * w[i];
        }
    }
    out
}

fn snake(x: &mut [f32], t: usize, c: usize, a: &[f32], b: &[f32]) {
    for row in x.chunks_exact_mut(c).take(t) {
        for i in 0..c {
            let s = (row[i] * a[i]).sin();
            row[i] += s * s * b[i];
        }
    }
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

impl C2wState {
    pub fn new(dec: &Code2Wav) -> Self {
        Self {
            tfm_pos: 0,
            tfm_k: vec![vec![0.0; (SWA_FRAMES - 1) * KV_CH]; N_LAYER],
            tfm_v: vec![vec![0.0; (SWA_FRAMES - 1) * KV_CH]; N_LAYER],
            pre_conv: Vec::new(),
            up_dw: vec![Vec::new(); dec.ups.len()],
            dac_entry: Vec::new(),
            dac_tail: vec![Vec::new(); dec.dac_blocks.len()],
            dac_res: dec
                .dac_blocks
                .iter()
                .map(|b| {
                    b.res
                        .iter()
                        .map(|_| vec![Vec::new(), Vec::new()])
                        .collect()
                })
                .collect(),
            dac_post: Vec::new(),
        }
    }

    pub fn reset(&mut self, dec: &Code2Wav) {
        *self = Self::new(dec);
    }
}

impl Code2Wav {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(path).with_context(|| format!("opening {}", path.display()))?));
        let p = |s: &str| format!("a.gen.wav.{s}");
        let t = |s: &str| -> Result<Tensor<'static>> { tensor(g, &p(s)) };
        let quant_first_cb = f32_vec(g, &p("quant.first.codebook.weight"))?;
        let quant_rest_cb = f32_vec(g, &p("quant.rest.codebook.weight"))?;
        ensure!(quant_first_cb.len() == 2048 * 256 && quant_rest_cb.len() == 15 * 2048 * 256, "code2wav: bad codebook sizes");
        let mut tfm_layers = Vec::with_capacity(N_LAYER);
        for i in 0..N_LAYER {
            let b = |s: &str| p(&format!("tfm.blk.{i}.{s}"));
            tfm_layers.push(TfmLayer {
                ln1: f32_vec(g, &b("ln1.weight"))?,
                q: tensor(g, &b("attn_q.weight"))?,
                k: tensor(g, &b("attn_k.weight"))?,
                v: tensor(g, &b("attn_v.weight"))?,
                o: tensor(g, &b("attn_out.weight"))?,
                ls1: f32_vec(g, &b("ls1.weight"))?,
                ln2: f32_vec(g, &b("ln2.weight"))?,
                gate: tensor(g, &b("ffn_gate.weight"))?,
                up: tensor(g, &b("ffn_up.weight"))?,
                down: tensor(g, &b("ffn_down.weight"))?,
                ls2: f32_vec(g, &b("ls2.weight"))?,
            });
        }
        let mut ups = Vec::with_capacity(2);
        for i in 0..2 {
            let b = |s: &str| p(&format!("up.blk.{i}.{s}"));
            ups.push(UpBlock {
                conv: ConvT::load(g, &p(&format!("up.blk.{i}.conv")), Some(2))?,
                dw: DwConv::load(g, &p(&format!("up.blk.{i}.dwconv")))?,
                norm_w: f32_vec(g, &b("norm.weight"))?,
                norm_b: f32_vec(g, &b("norm.bias"))?,
                pw1: tensor(g, &b("pw1.weight"))?,
                pw1_b: f32_vec(g, &b("pw1.bias"))?,
                pw2: tensor(g, &b("pw2.weight"))?,
                pw2_b: f32_vec(g, &b("pw2.bias"))?,
                gamma: f32_vec(g, &b("gamma"))?,
            });
        }
        let mut dac_blocks = Vec::with_capacity(4);
        for i in 0..4 {
            let b = |s: &str| p(&format!("dac.blk.{i}.{s}"));
            let mut res = Vec::with_capacity(3);
            for j in 0..3 {
                let rb = |s: &str| b(&format!("res.{j}.{s}"));
                res.push(DacRes {
                    a1: f32_vec(g, &rb("act1.alpha"))?,
                    b1: f32_vec(g, &rb("act1.beta"))?,
                    conv1: Conv1d::load(g, &p(&format!("dac.blk.{i}.res.{j}.conv1")))?,
                    a2: f32_vec(g, &rb("act2.alpha"))?,
                    b2: f32_vec(g, &rb("act2.beta"))?,
                    conv2: Conv1d::load(g, &p(&format!("dac.blk.{i}.res.{j}.conv2")))?,
                });
            }
            dac_blocks.push(DacBlock {
                snake_a: f32_vec(g, &b("snake.alpha"))?,
                snake_b: f32_vec(g, &b("snake.beta"))?,
                conv: ConvT::load(g, &p(&format!("dac.blk.{i}.conv")), None)?,
                res,
            });
        }
        Ok(Self {
            quant_first_cb,
            quant_rest_cb,
            quant_first_out: t("quant.first.out_proj.weight")?,
            quant_rest_out: t("quant.rest.out_proj.weight")?,
            pre_conv: Conv1d::load(g, &p("pre_conv"))?,
            tfm_in: t("tfm.in_proj.weight")?,
            tfm_in_b: f32_vec(g, &p("tfm.in_proj.bias"))?,
            tfm_layers,
            tfm_out_norm: f32_vec(g, &p("tfm.output_norm.weight"))?,
            tfm_out: t("tfm.out_proj.weight")?,
            tfm_out_b: f32_vec(g, &p("tfm.out_proj.bias"))?,
            ups,
            dac_entry: Conv1d::load(g, &p("dac.entry"))?,
            dac_blocks,
            post_a: f32_vec(g, &p("dac.post_snake.alpha"))?,
            post_b: f32_vec(g, &p("dac.post_snake.beta"))?,
            post_conv: Conv1d::load(g, &p("dac.post_conv"))?,
        })
    }

    fn quant_decode(&self, codes: &[i32], frames: usize) -> Vec<f32> {
        let mut sem = vec![0f32; frames * 256];
        let mut ac = vec![0f32; frames * 256];
        for f in 0..frames {
            let c0 = codes[f * CODES_PER_FRAME].clamp(0, 2047) as usize;
            sem[f * 256..(f + 1) * 256].copy_from_slice(&self.quant_first_cb[c0 * 256..(c0 + 1) * 256]);
            let dst = &mut ac[f * 256..(f + 1) * 256];
            for q in 1..CODES_PER_FRAME {
                let c = codes[f * CODES_PER_FRAME + q].clamp(0, 2047) as usize;
                let src = &self.quant_rest_cb[(q - 1) * 2048 * 256 + c * 256..(q - 1) * 2048 * 256 + (c + 1) * 256];
                for i in 0..256 {
                    dst[i] += src[i];
                }
            }
        }
        let mut h = linear_batch(&self.quant_first_out, &[], &sem, frames);
        let ac_out = linear_batch(&self.quant_rest_out, &[], &ac, frames);
        for (a, b) in h.iter_mut().zip(&ac_out) {
            *a += *b;
        }
        h
    }

    /// Decode `frames` code frames (`frames <= 72`, 16 RVQ codes each) into `frames * 1920` samples, advancing `st`.
    pub fn decode_window(&self, st: &mut C2wState, codes: &[i32], frames: usize) -> Result<Vec<f32>> {
        ensure!(frames > 0 && frames <= SWA_FRAMES, "code2wav: bad frame count {frames}");
        ensure!(codes.len() >= frames * CODES_PER_FRAME, "code2wav: codes too short");
        let t = frames;
        let mut x = self.quant_decode(codes, t); // [t, 512]

        // pre_conv: 512 -> 1024 (k=3, causal).
        x = self.pre_conv.forward(&x, t, 1, &mut st.pre_conv); // [t, 1024]

        // Pre-transformer: in_proj 1024 -> 512, 8 layers with sliding-window attention, out_proj -> 1024.
        let mut h = linear_batch(&self.tfm_in, &self.tfm_in_b, &x, t); // [t, 512]
        let base = st.tfm_pos;
        let prefix = SWA_FRAMES - 1;
        for (li, layer) in self.tfm_layers.iter().enumerate() {
            let res = h.clone();
            let hn = rms_norm_rows(&h, N_EMBD, &layer.ln1, TFN_EPS);
            let mut q = linear_batch(&layer.q, &[], &hn, t); // [t, 1024]
            let mut k = linear_batch(&layer.k, &[], &hn, t);
            let v = linear_batch(&layer.v, &[], &hn, t);
            for ti in 0..t {
                let pos = base + ti;
                let qrow = &mut q[ti * KV_CH..(ti + 1) * KV_CH];
                let krow = &mut k[ti * KV_CH..(ti + 1) * KV_CH];
                for head in 0..N_HEAD {
                    let off = head * D_HEAD;
                    crate::ops::rope_neox(&mut qrow[off..off + D_HEAD], D_HEAD, pos, ROPE_THETA);
                    crate::ops::rope_neox(&mut krow[off..off + D_HEAD], D_HEAD, pos, ROPE_THETA);
                }
            }
            // full = [old prefix (prefix frames) | new t frames], frame-major [frame][KV_CH].
            let total = prefix + t;
            let mut kf = Vec::with_capacity(total * KV_CH);
            kf.extend_from_slice(&st.tfm_k[li]);
            kf.extend_from_slice(&k);
            let mut vf = Vec::with_capacity(total * KV_CH);
            vf.extend_from_slice(&st.tfm_v[li]);
            vf.extend_from_slice(&v);
            let scale = 1.0 / (D_HEAD as f32).sqrt();
            let mut attn = vec![0f32; t * KV_CH];
            for ti in 0..t {
                let j_min = ti.max(prefix.saturating_sub(base));
                let j_max = (prefix + ti).min(total - 1);
                let qi = &q[ti * KV_CH..(ti + 1) * KV_CH];
                let mut scores = vec![f32::NEG_INFINITY; total];
                let mut mx = f32::NEG_INFINITY;
                for j in j_min..=j_max {
                    let kj = &kf[j * KV_CH..(j + 1) * KV_CH];
                    let mut acc = 0f32;
                    for head in 0..N_HEAD {
                        let off = head * D_HEAD;
                        let mut dot = 0f32;
                        for d in 0..D_HEAD {
                            dot += qi[off + d] * kj[off + d];
                        }
                        acc += dot * scale;
                    }
                    scores[j] = acc;
                    mx = mx.max(acc);
                }
                let mut sum = 0f32;
                for s in &mut scores[j_min..=j_max] {
                    let e = (*s - mx).exp();
                    *s = e;
                    sum += e;
                }
                let dst = &mut attn[ti * KV_CH..(ti + 1) * KV_CH];
                for j in j_min..=j_max {
                    let w = scores[j] / sum;
                    let vj = &vf[j * KV_CH..(j + 1) * KV_CH];
                    for d in 0..KV_CH {
                        dst[d] += w * vj[d];
                    }
                }
            }
            // Update sliding-window prefix state: last `prefix` frames of `full` (= full[t..], count prefix).
            st.tfm_k[li].copy_from_slice(&kf[t * KV_CH..total * KV_CH]);
            st.tfm_v[li].copy_from_slice(&vf[t * KV_CH..total * KV_CH]);
            let o = linear_batch(&layer.o, &[], &attn, t); // [t, 512]
            for ti in 0..t {
                for i in 0..N_EMBD {
                    h[ti * N_EMBD + i] = res[ti * N_EMBD + i] + o[ti * N_EMBD + i] * layer.ls1[i];
                }
            }
            let hn2 = rms_norm_rows(&h, N_EMBD, &layer.ln2, TFN_EPS);
            let gate = linear_batch(&layer.gate, &[], &hn2, t);
            let up = linear_batch(&layer.up, &[], &hn2, t);
            let mut gu = vec![0f32; t * N_FF];
            for i in 0..t * N_FF {
                gu[i] = gate[i] * (1.0 / (1.0 + (-gate[i]).exp())) * up[i];
            }
            let down = linear_batch(&layer.down, &[], &gu, t);
            for ti in 0..t {
                for i in 0..N_EMBD {
                    h[ti * N_EMBD + i] += down[ti * N_EMBD + i] * layer.ls2[i];
                }
            }
        }
        st.tfm_pos += t;
        let hn = rms_norm_rows(&h, N_EMBD, &self.tfm_out_norm, TFN_EPS);
        let mut x = linear_batch(&self.tfm_out, &self.tfm_out_b, &hn, t); // [t, 1024]

        // Two upsampling blocks: causal ConvTranspose(stride 2) + ConvNeXt.
        let mut cur_t = t;
        for (bi, up) in self.ups.iter().enumerate() {
            x = up.conv.forward(&x, cur_t, &mut Vec::new());
            cur_t *= 2;
            let res = x.clone();
            let dw = up.dw.forward(&x, cur_t, &mut st.up_dw[bi]);
            let n = layer_norm_rows(&dw, 1024, &up.norm_w, &up.norm_b, 1e-6);
            let mut p1 = linear_batch(&up.pw1, &up.pw1_b, &n, cur_t);
            for v in p1.iter_mut() {
                *v = gelu_tanh(*v);
            }
            let p2 = linear_batch(&up.pw2, &up.pw2_b, &p1, cur_t);
            for ti in 0..cur_t {
                for i in 0..1024 {
                    x[ti * 1024 + i] = res[ti * 1024 + i] + p2[ti * 1024 + i] * up.gamma[i];
                }
            }
        }

        // DAC decoder.
        x = self.dac_entry.forward(&x, cur_t, 1, &mut st.dac_entry); // [cur_t, 1536]
        let mut c = 1536usize;
        for (bi, blk) in self.dac_blocks.iter().enumerate() {
            snake(&mut x, cur_t, c, &blk.snake_a, &blk.snake_b);
            x = blk.conv.forward(&x, cur_t, &mut st.dac_tail[bi]);
            cur_t *= blk.conv.stride;
            c = blk.conv.oc;
            for (ri, res) in blk.res.iter().enumerate() {
                let skip = x.clone();
                snake(&mut x, cur_t, c, &res.a1, &res.b1);
                x = res.conv1.forward(&x, cur_t, DAC_DILATIONS[ri], &mut st.dac_res[bi][ri][0]);
                snake(&mut x, cur_t, c, &res.a2, &res.b2);
                x = res.conv2.forward(&x, cur_t, 1, &mut st.dac_res[bi][ri][1]);
                for i in 0..x.len() {
                    x[i] += skip[i];
                }
            }
        }
        snake(&mut x, cur_t, c, &self.post_a, &self.post_b);
        let mut y = self.post_conv.forward(&x, cur_t, 1, &mut st.dac_post); // [cur_t, 1]
        for v in y.iter_mut() {
            *v = v.clamp(-1.0, 1.0);
        }
        ensure!(y.len() == t * SAMPLES_PER_FRAME, "code2wav: produced {} samples for {t} frames", y.len());
        Ok(y)
    }
}
