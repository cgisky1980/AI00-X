//! Qwen3-TTS code2wav decoder (`clip.gen.audio.projector_type = "qwen3tts_gen"`), from the mmproj GGUF.
//! RVQ dequantizer -> causal pre_conv -> 8-layer sliding-window transformer -> 2 ConvNeXt upsamplers ->
//! DAC decoder (SnakeBeta / ConvTranspose / residual dilated convs) -> 24 kHz mono PCM (1920 samples per frame).
//! Mirrors llama.cpp `tools/mtmd/models/qwen3tts-gen.cpp`; CPU sgemm (`weights::sgemm_nt`) and stateful convs.

use super::{f32_vec, layer_norm_rows, linear_batch, tensor};
use crate::backend::{Backend, Buf, GpuTensor};
use crate::gguf::Gguf;
use crate::quant::GgmlType;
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
                let dst = &mut attn[ti * KV_CH..(ti + 1) * KV_CH];
                let mut scores = vec![f32::NEG_INFINITY; total];
                for head in 0..N_HEAD {
                    let off = head * D_HEAD;
                    let mut mx = f32::NEG_INFINITY;
                    for j in j_min..=j_max {
                        let kj = &kf[j * KV_CH + off..j * KV_CH + off + D_HEAD];
                        let mut dot = 0f32;
                        for d in 0..D_HEAD {
                            dot += qi[off + d] * kj[d];
                        }
                        let s = dot * scale;
                        scores[j] = s;
                        mx = mx.max(s);
                    }
                    let mut sum = 0f32;
                    for s in &mut scores[j_min..=j_max] {
                        let e = (*s - mx).exp();
                        *s = e;
                        sum += e;
                    }
                    for j in j_min..=j_max {
                        let w = scores[j] / sum;
                        let vj = &vf[j * KV_CH + off..j * KV_CH + off + D_HEAD];
                        for d in 0..D_HEAD {
                            dst[off + d] += w * vj[d];
                        }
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

// ---- Device-side decoder: weights, sliding-window/conv states and scratch stay in VRAM ----

struct DevConv1d {
    k: usize,
    ic: usize,
    oc: usize,
    kpad: usize,
    w: GpuTensor,
    bias: Buf,
}

struct DevConvT {
    k: usize,
    ic: usize,
    oc: usize,
    stride: usize,
    trim: usize,
    w: Vec<GpuTensor>,
    bias: Buf,
}

struct DevDw {
    k: usize,
    c: usize,
    w: Buf,
    bias: Buf,
}

struct DevTfm {
    ln1: Buf,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    o: GpuTensor,
    ls1: Buf,
    ln2: Buf,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    ls2: Buf,
}

struct DevUp {
    conv: DevConvT,
    dw: DevDw,
    norm_w: Buf,
    norm_b: Buf,
    pw1: GpuTensor,
    pw1_b: Buf,
    pw2: GpuTensor,
    pw2_b: Buf,
    gamma: Buf,
}

struct DevDacRes {
    a1: Buf,
    b1: Buf,
    conv1: DevConv1d,
    a2: Buf,
    b2: Buf,
    conv2: DevConv1d,
}

struct DevDacBlk {
    snake_a: Buf,
    snake_b: Buf,
    conv: DevConvT,
    res: Vec<DevDacRes>,
}

struct C2wDevW {
    quant_first_cb: Buf,
    quant_rest_cb: Buf,
    quant_first_out: GpuTensor,
    quant_rest_out: GpuTensor,
    pre_conv: DevConv1d,
    tfm_in: GpuTensor,
    tfm_in_b: Buf,
    tfm_layers: Vec<DevTfm>,
    tfm_out_norm: Buf,
    tfm_out: GpuTensor,
    tfm_out_b: Buf,
    ups: Vec<DevUp>,
    dac_entry: DevConv1d,
    dac_blocks: Vec<DevDacBlk>,
    post_a: Buf,
    post_b: Buf,
    post_conv: DevConv1d,
}

struct C2wWs {
    codes: Buf,
    sem: Buf,
    ac: Buf,
    a0: Buf,
    a1: Buf,
    a2: Buf,
    part: Buf,
    yfull: Buf,
    col: Buf,
    p1: Buf,
    samples: Buf,
    tfm_h: Buf,
    tfm_res: Buf,
    tfm_hn: Buf,
    tfm_q: Buf,
    tfm_attn: Buf,
    tfm_o: Buf,
    tfm_gate: Buf,
    tfm_up: Buf,
    tfm_down: Buf,
    tfm_kf: Buf,
    tfm_vf: Buf,
    rope_step: Buf,
    state_tmp: Buf,
}

struct C2wSt {
    tfm_pos: usize,
    tfm_k: Vec<Buf>,
    tfm_v: Vec<Buf>,
    pre: Buf,
    up_dw: Vec<Buf>,
    dac_entry: Buf,
    dac_tail: Vec<Buf>,
    dac_res: Vec<Vec<Buf>>,
    dac_post: Buf,
}

/// GPU code2wav decoder (CUDA): every layer, conv state and the transformer sliding-window cache live in VRAM; a
/// decode window uploads only its code ids and downloads the `frames * 1920` samples.
pub struct Code2WavDev {
    be: Box<dyn Backend>,
    w: C2wDevW,
    ws: C2wWs,
    st: C2wSt,
    max_frames: usize,
}

fn c2w_up_t(be: &dyn Backend, t: &Tensor) -> Result<GpuTensor> {
    be.upload(t).context("code2wav: upload tensor")
}

fn c2w_up_buf(be: &dyn Backend, v: &[f32]) -> Result<Buf> {
    let b = be.alloc(v.len().max(1) * 4)?;
    if !v.is_empty() {
        // SAFETY: f32 has no padding; hosts are little-endian.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        be.htod(bytes, &b, 0)?;
    }
    Ok(b)
}

fn c2w_up_f32(be: &dyn Backend, rows: usize, cols: usize, data: &[f32]) -> Result<GpuTensor> {
    ensure!(data.len() == rows * cols, "code2wav: f32 tensor {} values != {rows}x{cols}", data.len());
    let b = be.alloc(rows * cols * 4)?;
    // SAFETY: f32 has no padding; hosts are little-endian.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
    be.htod(bytes, &b, 0)?;
    Ok(GpuTensor::new(GgmlType::F32, rows, cols, b))
}

fn c2w_up_conv1d(be: &dyn Backend, c: &Conv1d) -> Result<DevConv1d> {
    let kdim = c.k * c.ic;
    let kpad = kdim.div_ceil(64) * 64;
    let w = if kpad == kdim {
        c2w_up_f32(be, c.oc, kdim, &c.wcat)?
    } else {
        let mut p = vec![0f32; c.oc * kpad];
        for o in 0..c.oc {
            p[o * kpad..o * kpad + kdim].copy_from_slice(&c.wcat[o * kdim..(o + 1) * kdim]);
        }
        c2w_up_f32(be, c.oc, kpad, &p)?
    };
    let bias = c2w_up_buf(be, &c.bias)?;
    Ok(DevConv1d { k: c.k, ic: c.ic, oc: c.oc, kpad, w, bias })
}

fn c2w_up_convt(be: &dyn Backend, c: &ConvT) -> Result<DevConvT> {
    let mut w = Vec::with_capacity(c.k);
    for kk in 0..c.k {
        w.push(c2w_up_f32(be, c.oc, c.ic, &c.w_by_k[kk])?);
    }
    let bias = c2w_up_buf(be, &c.bias)?;
    Ok(DevConvT { k: c.k, ic: c.ic, oc: c.oc, stride: c.stride, trim: c.trim, w, bias })
}

/// Advance a causal conv state (`pad` rows of `ic`): the last `pad` rows of `[old_state | x]`.
fn c2w_update_state(be: &dyn Backend, st: &Buf, x: &Buf, tmp: &Buf, t: usize, pad: usize, ic: usize) -> Result<()> {
    if pad == 0 { return Ok(()); }
    let row = ic * 4;
    if t >= pad {
        be.dtod(x, (t - pad) * row, st, 0, pad * row)?;
    } else {
        let keep = pad - t;
        if keep > 0 { be.dtod(st, t * row, tmp, 0, keep * row)?; }
        be.dtod(x, 0, tmp, keep * row, t * row)?;
        be.dtod(tmp, 0, st, 0, pad * row)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn c2w_dev_conv1d(be: &dyn Backend, c: &DevConv1d, x: &Buf, st: &Buf, tmp: &Buf, col: &Buf, out: &Buf, t: usize, dilation: usize) -> Result<()> {
    let pad = (c.k - 1) * dilation;
    if c.k == 1 && c.kpad == c.ic {
        be.gemm_dense(&c.w, t, x.addr(), c.ic, out.addr(), c.oc, 0)?;
    } else {
        ensure!(t * c.kpad * 4 <= col.len(), "code2wav: im2col buffer too small");
        be.c2w_conv_im2col(x.addr(), st.addr(), col.addr(), t, c.ic, c.k, dilation, pad, c.kpad)?;
        be.gemm_dense(&c.w, t, col.addr(), c.kpad, out.addr(), c.oc, 0)?;
    }
    be.bias_add(out.addr(), c.bias.addr(), t, c.oc)?;
    c2w_update_state(be, st, x, tmp, t, pad, c.ic)
}

#[allow(clippy::too_many_arguments)]
fn c2w_dev_convt(be: &dyn Backend, c: &DevConvT, x: &Buf, part: &Buf, yfull: &Buf, out: &Buf, st: &Buf, t: usize) -> Result<()> {
    let emit = t * c.stride;
    ensure!((emit + c.trim) * c.oc * 4 <= yfull.len(), "code2wav: conv_t y_full buffer too small");
    ensure!(t * c.oc * 4 <= part.len(), "code2wav: conv_t part buffer too small");
    be.memset(yfull)?;
    for kk in 0..c.k {
        be.gemm_dense(&c.w[kk], t, x.addr(), c.ic, part.addr(), c.oc, 0)?;
        be.c2w_convt_scatter(part.addr(), yfull.addr(), t, c.oc, c.stride, kk)?;
    }
    be.c2w_convt_finish(yfull.addr(), out.addr(), st.addr(), c.bias.addr(), emit, c.trim, c.oc)?;
    if c.trim > 0 {
        be.dtod(yfull, emit * c.oc * 4, st, 0, c.trim * c.oc * 4)?;
    }
    Ok(())
}

impl Code2WavDev {
    pub fn build(dec: &Code2Wav, be: Box<dyn Backend>) -> Result<Self> {
        ensure!(be.c2w_supported(), "code2wav GPU kernels unavailable on {}", be.name());
        let g = be.as_ref();
        let max_t = SWA_FRAMES;
        let kpad_of = |k: usize, ic: usize| (k * ic).div_ceil(64) * 64;
        // Sizes of the reusable scratch buffers over the largest window (`max_t` frames).
        let mut max_act = max_t * 512;
        let mut max_col = max_t * kpad_of(dec.pre_conv.k, dec.pre_conv.ic);
        let mut max_part = 0usize;
        let mut max_yfull = 0usize;
        let mut max_p1 = 0usize;
        let mut max_state = (dec.pre_conv.k - 1) * dec.pre_conv.ic;
        let mut cur_t = max_t;
        for up in &dec.ups {
            max_part = max_part.max(cur_t * up.conv.oc);
            max_yfull = max_yfull.max((cur_t * up.conv.stride + up.conv.trim) * up.conv.oc);
            cur_t *= up.conv.stride;
            max_act = max_act.max(cur_t * up.conv.oc);
            max_state = max_state.max((up.dw.k - 1) * up.dw.c);
            max_p1 = max_p1.max(cur_t * up.pw1.rows);
        }
        max_act = max_act.max(cur_t * dec.dac_entry.ic).max(cur_t * dec.dac_entry.oc);
        max_col = max_col.max(cur_t * kpad_of(dec.dac_entry.k, dec.dac_entry.ic));
        max_state = max_state.max((dec.dac_entry.k - 1) * dec.dac_entry.ic);
        let mut c = dec.dac_entry.oc;
        for blk in &dec.dac_blocks {
            max_act = max_act.max(cur_t * c);
            max_part = max_part.max(cur_t * blk.conv.oc);
            max_yfull = max_yfull.max((cur_t * blk.conv.stride + blk.conv.trim) * blk.conv.oc);
            cur_t *= blk.conv.stride;
            c = blk.conv.oc;
            max_act = max_act.max(cur_t * c);
            max_state = max_state.max(blk.conv.trim * c);
            for (ri, res) in blk.res.iter().enumerate() {
                max_col = max_col.max(cur_t * kpad_of(res.conv1.k, res.conv1.ic));
                max_col = max_col.max(cur_t * kpad_of(res.conv2.k, res.conv2.ic));
                max_state = max_state.max((res.conv1.k - 1) * DAC_DILATIONS[ri] * res.conv1.ic);
            }
        }
        max_state = max_state.max((dec.post_conv.k - 1) * dec.post_conv.ic);

        let w = C2wDevW {
            quant_first_cb: c2w_up_buf(g, &dec.quant_first_cb)?,
            quant_rest_cb: c2w_up_buf(g, &dec.quant_rest_cb)?,
            quant_first_out: c2w_up_t(g, &dec.quant_first_out)?,
            quant_rest_out: c2w_up_t(g, &dec.quant_rest_out)?,
            pre_conv: c2w_up_conv1d(g, &dec.pre_conv)?,
            tfm_in: c2w_up_t(g, &dec.tfm_in)?,
            tfm_in_b: c2w_up_buf(g, &dec.tfm_in_b)?,
            tfm_layers: dec
                .tfm_layers
                .iter()
                .map(|l| -> Result<DevTfm> {
                    Ok(DevTfm {
                        ln1: c2w_up_buf(g, &l.ln1)?,
                        q: c2w_up_t(g, &l.q)?,
                        k: c2w_up_t(g, &l.k)?,
                        v: c2w_up_t(g, &l.v)?,
                        o: c2w_up_t(g, &l.o)?,
                        ls1: c2w_up_buf(g, &l.ls1)?,
                        ln2: c2w_up_buf(g, &l.ln2)?,
                        gate: c2w_up_t(g, &l.gate)?,
                        up: c2w_up_t(g, &l.up)?,
                        down: c2w_up_t(g, &l.down)?,
                        ls2: c2w_up_buf(g, &l.ls2)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            tfm_out_norm: c2w_up_buf(g, &dec.tfm_out_norm)?,
            tfm_out: c2w_up_t(g, &dec.tfm_out)?,
            tfm_out_b: c2w_up_buf(g, &dec.tfm_out_b)?,
            ups: dec
                .ups
                .iter()
                .map(|u| -> Result<DevUp> {
                    Ok(DevUp {
                        conv: c2w_up_convt(g, &u.conv)?,
                        dw: DevDw { k: u.dw.k, c: u.dw.c, w: c2w_up_buf(g, &u.dw.w)?, bias: c2w_up_buf(g, &u.dw.bias)? },
                        norm_w: c2w_up_buf(g, &u.norm_w)?,
                        norm_b: c2w_up_buf(g, &u.norm_b)?,
                        pw1: c2w_up_t(g, &u.pw1)?,
                        pw1_b: c2w_up_buf(g, &u.pw1_b)?,
                        pw2: c2w_up_t(g, &u.pw2)?,
                        pw2_b: c2w_up_buf(g, &u.pw2_b)?,
                        gamma: c2w_up_buf(g, &u.gamma)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            dac_entry: c2w_up_conv1d(g, &dec.dac_entry)?,
            dac_blocks: dec
                .dac_blocks
                .iter()
                .map(|b| -> Result<DevDacBlk> {
                    Ok(DevDacBlk {
                        snake_a: c2w_up_buf(g, &b.snake_a)?,
                        snake_b: c2w_up_buf(g, &b.snake_b)?,
                        conv: c2w_up_convt(g, &b.conv)?,
                        res: b
                            .res
                            .iter()
                            .map(|r| -> Result<DevDacRes> {
                                Ok(DevDacRes {
                                    a1: c2w_up_buf(g, &r.a1)?,
                                    b1: c2w_up_buf(g, &r.b1)?,
                                    conv1: c2w_up_conv1d(g, &r.conv1)?,
                                    a2: c2w_up_buf(g, &r.a2)?,
                                    b2: c2w_up_buf(g, &r.b2)?,
                                    conv2: c2w_up_conv1d(g, &r.conv2)?,
                                })
                            })
                            .collect::<Result<Vec<_>>>()?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            post_a: c2w_up_buf(g, &dec.post_a)?,
            post_b: c2w_up_buf(g, &dec.post_b)?,
            post_conv: c2w_up_conv1d(g, &dec.post_conv)?,
        };

        let alloc = |elems: usize| -> Result<Buf> { g.alloc(elems.max(1) * 4) };
        let ws = C2wWs {
            codes: g.alloc(max_t * CODES_PER_FRAME * 4)?,
            sem: alloc(max_t * 256)?,
            ac: alloc(max_t * 256)?,
            a0: alloc(max_act)?,
            a1: alloc(max_act)?,
            a2: alloc(max_act)?,
            part: alloc(max_part)?,
            yfull: alloc(max_yfull)?,
            col: alloc(max_col)?,
            p1: alloc(max_p1)?,
            samples: alloc(max_t * SAMPLES_PER_FRAME)?,
            tfm_h: alloc(max_t * N_EMBD)?,
            tfm_res: alloc(max_t * N_EMBD)?,
            tfm_hn: alloc(max_t * N_EMBD)?,
            tfm_q: alloc(max_t * KV_CH)?,
            tfm_attn: alloc(max_t * KV_CH)?,
            tfm_o: alloc(max_t * N_EMBD)?,
            tfm_gate: alloc(max_t * N_FF)?,
            tfm_up: alloc(max_t * N_FF)?,
            tfm_down: alloc(max_t * N_EMBD)?,
            tfm_kf: alloc((SWA_FRAMES - 1 + max_t) * KV_CH)?,
            tfm_vf: alloc((SWA_FRAMES - 1 + max_t) * KV_CH)?,
            rope_step: g.alloc(8)?,
            state_tmp: alloc(max_state)?,
        };
        let zero = |elems: usize| -> Result<Buf> { g.alloc(elems.max(1) * 4) };
        let st = C2wSt {
            tfm_pos: 0,
            tfm_k: (0..N_LAYER).map(|_| zero((SWA_FRAMES - 1) * KV_CH)).collect::<Result<Vec<_>>>()?,
            tfm_v: (0..N_LAYER).map(|_| zero((SWA_FRAMES - 1) * KV_CH)).collect::<Result<Vec<_>>>()?,
            pre: zero((dec.pre_conv.k - 1) * dec.pre_conv.ic)?,
            up_dw: dec.ups.iter().map(|u| zero((u.dw.k - 1) * u.dw.c)).collect::<Result<Vec<_>>>()?,
            dac_entry: zero((dec.dac_entry.k - 1) * dec.dac_entry.ic)?,
            dac_tail: dec.dac_blocks.iter().map(|b| zero(b.conv.trim * b.conv.oc)).collect::<Result<Vec<_>>>()?,
            dac_res: dec
                .dac_blocks
                .iter()
                .map(|b| {
                    b.res
                        .iter()
                        .enumerate()
                        .map(|(ri, r)| zero((r.conv1.k - 1) * DAC_DILATIONS[ri] * r.conv1.ic))
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?,
            dac_post: zero((dec.post_conv.k - 1) * dec.post_conv.ic)?,
        };
        g.sync()?;
        crate::say!(
            "TTS code2wav on GPU: weights uploaded (scratch col={} MiB, act={} MiB)",
            max_col * 4 / (1 << 20),
            max_act * 4 / (1 << 20)
        );
        Ok(Self { be, w, ws, st, max_frames: max_t })
    }

    /// Zero all convolution / sliding-window states (start of a new synthesis request).
    pub fn reset(&mut self) -> Result<()> {
        let g = self.be.as_ref();
        let st = &mut self.st;
        st.tfm_pos = 0;
        for b in st.tfm_k.iter().chain(&st.tfm_v).chain([&st.pre]).chain(&st.up_dw).chain([&st.dac_entry]).chain(&st.dac_tail)
            .chain(st.dac_res.iter().flatten()).chain([&st.dac_post])
        {
            g.memset(b)?;
        }
        Ok(())
    }

    /// Decode `frames` code frames (`<= 72`, 16 RVQ codes each) into `frames * 1920` samples on the GPU.
    pub fn decode_window(&mut self, codes: &[i32], frames: usize) -> Result<Vec<f32>> {
        ensure!(frames > 0 && frames <= self.max_frames, "code2wav: bad frame count {frames}");
        ensure!(codes.len() >= frames * CODES_PER_FRAME, "code2wav: codes too short");
        let be = self.be.as_ref();
        let w = &self.w;
        let ws = &self.ws;
        let st = &mut self.st;
        let t = frames;

        be.put(&codes[..t * CODES_PER_FRAME], &ws.codes, 0)?;
        be.c2w_quant_decode(ws.codes.addr(), w.quant_first_cb.addr(), w.quant_rest_cb.addr(), ws.sem.addr(), ws.ac.addr(), t)?;
        be.gemm_dense(&w.quant_first_out, t, ws.sem.addr(), 256, ws.a0.addr(), 512, 0)?;
        be.gemm_dense(&w.quant_rest_out, t, ws.ac.addr(), 256, ws.a1.addr(), 512, 0)?;
        be.add(ws.a0.addr(), ws.a1.addr(), t * 512)?;

        let acts = [&ws.a0, &ws.a1, &ws.a2];
        let mut cur = 0usize;
        c2w_dev_conv1d(be, &w.pre_conv, acts[cur], &st.pre, &ws.state_tmp, &ws.col, acts[1], t, 1)?;
        cur = 1;

        // Transformer: 8 layers of RMSNorm, sliding-window attention (prefix 71) and SwiGLU FFN.
        be.gemm_dense(&w.tfm_in, t, acts[cur].addr(), 1024, ws.tfm_h.addr(), N_EMBD, 0)?;
        be.bias_add(ws.tfm_h.addr(), w.tfm_in_b.addr(), t, N_EMBD)?;
        let base = st.tfm_pos;
        let prefix = SWA_FRAMES - 1;
        be.put(&[base as i32, 0i32], &ws.rope_step, 0)?;
        let knew = (prefix * KV_CH * 4) as u64;
        for (li, layer) in w.tfm_layers.iter().enumerate() {
            be.dtod(&ws.tfm_h, 0, &ws.tfm_res, 0, t * N_EMBD * 4)?;
            be.rms_norm(ws.tfm_h.addr(), N_EMBD, layer.ln1.addr(), ws.tfm_hn.addr(), N_EMBD, N_EMBD, t, TFN_EPS)?;
            be.gemm_dense(&layer.q, t, ws.tfm_hn.addr(), N_EMBD, ws.tfm_q.addr(), KV_CH, 0)?;
            be.dtod(&st.tfm_k[li], 0, &ws.tfm_kf, 0, prefix * KV_CH * 4)?;
            be.gemm_dense(&layer.k, t, ws.tfm_hn.addr(), N_EMBD, ws.tfm_kf.addr() + knew, KV_CH, 0)?;
            be.dtod(&st.tfm_v[li], 0, &ws.tfm_vf, 0, prefix * KV_CH * 4)?;
            be.gemm_dense(&layer.v, t, ws.tfm_hn.addr(), N_EMBD, ws.tfm_vf.addr() + knew, KV_CH, 0)?;
            be.rope_neox(ws.tfm_q.addr(), D_HEAD, t * N_HEAD, N_HEAD, D_HEAD, ws.rope_step.addr(), ROPE_THETA)?;
            be.rope_neox(ws.tfm_kf.addr() + knew, D_HEAD, t * N_HEAD, N_HEAD, D_HEAD, ws.rope_step.addr(), ROPE_THETA)?;
            let scale = 1.0 / (D_HEAD as f32).sqrt();
            be.c2w_attn(ws.tfm_q.addr(), ws.tfm_kf.addr(), ws.tfm_vf.addr(), ws.tfm_attn.addr(), t, base, prefix, KV_CH, scale)?;
            be.dtod(&ws.tfm_kf, t * KV_CH * 4, &st.tfm_k[li], 0, prefix * KV_CH * 4)?;
            be.dtod(&ws.tfm_vf, t * KV_CH * 4, &st.tfm_v[li], 0, prefix * KV_CH * 4)?;
            be.gemm_dense(&layer.o, t, ws.tfm_attn.addr(), KV_CH, ws.tfm_o.addr(), N_EMBD, 0)?;
            be.dtod(&ws.tfm_res, 0, &ws.tfm_h, 0, t * N_EMBD * 4)?;
            be.c2w_add_mul(ws.tfm_h.addr(), ws.tfm_o.addr(), layer.ls1.addr(), t * N_EMBD, N_EMBD)?;
            be.rms_norm(ws.tfm_h.addr(), N_EMBD, layer.ln2.addr(), ws.tfm_hn.addr(), N_EMBD, N_EMBD, t, TFN_EPS)?;
            be.gemm_dense(&layer.gate, t, ws.tfm_hn.addr(), N_EMBD, ws.tfm_gate.addr(), N_FF, 0)?;
            be.gemm_dense(&layer.up, t, ws.tfm_hn.addr(), N_EMBD, ws.tfm_up.addr(), N_FF, 0)?;
            be.swiglu(ws.tfm_gate.addr(), ws.tfm_up.addr(), t * N_FF)?;
            be.gemm_dense(&layer.down, t, ws.tfm_gate.addr(), N_FF, ws.tfm_down.addr(), N_EMBD, 0)?;
            be.c2w_add_mul(ws.tfm_h.addr(), ws.tfm_down.addr(), layer.ls2.addr(), t * N_EMBD, N_EMBD)?;
        }
        st.tfm_pos += t;
        be.rms_norm(ws.tfm_h.addr(), N_EMBD, w.tfm_out_norm.addr(), ws.tfm_hn.addr(), N_EMBD, N_EMBD, t, TFN_EPS)?;
        be.gemm_dense(&w.tfm_out, t, ws.tfm_hn.addr(), N_EMBD, acts[0].addr(), 1024, 0)?;
        be.bias_add(acts[0].addr(), w.tfm_out_b.addr(), t, 1024)?;
        cur = 0;

        // Two upsampling blocks: causal ConvTranspose (stride 2) + ConvNeXt (DepthwiseConv, LayerNorm, MLP, gamma).
        let mut cur_t = t;
        for (bi, up) in w.ups.iter().enumerate() {
            let other = 1 - cur;
            c2w_dev_convt(be, &up.conv, acts[cur], &ws.part, &ws.yfull, acts[other], &st.up_dw[bi], cur_t)?;
            cur = other;
            cur_t *= up.conv.stride;
            let tmp = 1 - cur;
            be.c2w_dwconv(acts[cur].addr(), st.up_dw[bi].addr(), acts[tmp].addr(), up.dw.w.addr(), up.dw.bias.addr(), cur_t, up.dw.c, up.dw.k)?;
            // The depthwise conv state takes the pre-residual block input (acts[cur], still untouched here).
            c2w_update_state(be, &st.up_dw[bi], acts[cur], &ws.state_tmp, cur_t, up.dw.k - 1, up.dw.c)?;
            // LayerNorm (in place) then GELU-tanh MLP into `tmp`, followed by the gamma residual on `cur`.
            be.qwen3a_ln(acts[tmp].addr(), 0u64, up.norm_w.addr(), up.norm_b.addr(), acts[tmp].addr(), cur_t, up.dw.c, 1e-6)?;
            let pw1_rows = up.pw1.rows;
            be.gemm_dense(&up.pw1, cur_t, acts[tmp].addr(), up.dw.c, ws.p1.addr(), pw1_rows, 0)?;
            be.bias_add(ws.p1.addr(), up.pw1_b.addr(), cur_t, pw1_rows)?;
            be.c2w_gelu_tanh(ws.p1.addr(), cur_t * pw1_rows)?;
            be.gemm_dense(&up.pw2, cur_t, ws.p1.addr(), pw1_rows, acts[tmp].addr(), up.dw.c, 0)?;
            be.bias_add(acts[tmp].addr(), up.pw2_b.addr(), cur_t, up.dw.c)?;
            be.c2w_add_mul(acts[cur].addr(), acts[tmp].addr(), up.gamma.addr(), cur_t * up.dw.c, up.dw.c)?;
        }

        // DAC decoder: entry conv, 4 blocks of (SnakeBeta, ConvTranspose, 3 residual dilated conv pairs), post conv.
        let other = 1 - cur;
        c2w_dev_conv1d(be, &w.dac_entry, acts[cur], &st.dac_entry, &ws.state_tmp, &ws.col, acts[other], cur_t, 1)?;
        cur = other;
        let mut ch = w.dac_entry.oc;
        for (bi, blk) in w.dac_blocks.iter().enumerate() {
            be.c2w_snake(acts[cur].addr(), blk.snake_a.addr(), blk.snake_b.addr(), cur_t * ch, ch)?;
            let other = 1 - cur;
            c2w_dev_convt(be, &blk.conv, acts[cur], &ws.part, &ws.yfull, acts[other], &st.dac_tail[bi], cur_t)?;
            cur = other;
            cur_t *= blk.conv.stride;
            ch = blk.conv.oc;
            for (ri, res) in blk.res.iter().enumerate() {
                be.dtod(acts[cur], 0, acts[2], 0, cur_t * ch * 4)?;
                be.c2w_snake(acts[cur].addr(), res.a1.addr(), res.b1.addr(), cur_t * ch, ch)?;
                let other = 1 - cur;
                c2w_dev_conv1d(be, &res.conv1, acts[cur], &st.dac_res[bi][ri], &ws.state_tmp, &ws.col, acts[other], cur_t, DAC_DILATIONS[ri])?;
                cur = other;
                be.c2w_snake(acts[cur].addr(), res.a2.addr(), res.b2.addr(), cur_t * ch, ch)?;
                let other = 1 - cur;
                c2w_dev_conv1d(be, &res.conv2, acts[cur], &st.pre, &ws.state_tmp, &ws.col, acts[other], cur_t, 1)?;
                cur = other;
                be.add(acts[cur].addr(), acts[2].addr(), cur_t * ch)?;
            }
        }
        be.c2w_snake(acts[cur].addr(), w.post_a.addr(), w.post_b.addr(), cur_t * ch, ch)?;
        be.c2w_post_conv(acts[cur].addr(), st.dac_post.addr(), w.post_conv.w.ptr, w.post_conv.bias.addr(), ws.samples.addr(), cur_t, ch, w.post_conv.k)?;
        c2w_update_state(be, &st.dac_post, acts[cur], &ws.state_tmp, cur_t, w.post_conv.k - 1, ch)?;
        let out: Vec<f32> = be.get(&ws.samples, 0, cur_t)?;
        ensure!(out.len() == t * SAMPLES_PER_FRAME, "code2wav: produced {} samples for {t} frames", out.len());
        Ok(out)
    }
}
