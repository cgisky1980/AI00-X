//! RWKV-7 GGUF (`general.architecture = "rwkv7"`), World vocabulary.
//!
//! Math mirrors rwkv-rsv's CPU forward and llama.cpp `src/models/rwkv7.cpp` (DPLR time mixing,
//! channel mixing, token shift, group norm). Matrices reuse `deepseek::mat` so the GEMVs run on
//! the GPU backend when one opens (and on CPU quantized dots otherwise).

use crate::deepseek::mat::{Mat, dev, matvec_many, matvec_rows, matvec_rows_many, matvec_rows_sets};
use crate::gguf::Gguf;
use crate::quant::GgmlType;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

pub mod chat;
mod gpu;
pub mod hidden;

pub const ARCH: &str = "rwkv7";

/// Group norm epsilon of `time_mix_ln` (`att.ln_x`).
const GN_EPS: f32 = 64e-5;
const L2_EPS: f32 = 1e-12;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub head_size: usize,
    pub w_mid: usize,
    pub a_mid: usize,
    pub v_mid: usize,
    pub g_mid: usize,
    pub eps: f32,
    pub n_ctx: usize,
}

/// One layer's RNN state: the two token-shift rows and the DPLR `[H, N, N]` matrix per head.
struct LayerState {
    tmix_x: Vec<f32>,
    tmix_rnn: Vec<f32>,
    cmix_x: Vec<f32>,
}

impl LayerState {
    fn new(c: usize, h: usize, n: usize) -> Self {
        Self { tmix_x: vec![0.0; c], tmix_rnn: vec![0.0; h * n * n], cmix_x: vec![0.0; c] }
    }
    fn reset(&mut self) {
        self.tmix_x.fill(0.0);
        self.tmix_rnn.fill(0.0);
        self.cmix_x.fill(0.0);
    }
}

struct Layer<'a> {
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    attn_norm_2_w: Vec<f32>,
    attn_norm_2_b: Vec<f32>,
    time_mix_ln_w: Vec<f32>,
    time_mix_ln_b: Vec<f32>,
    /// `time_mix_lerp_fused`: six rows `[r, w, k, v, a, g]`, each `C` wide.
    lerp_fused: Vec<f32>,
    w0: Vec<f32>,
    r_k: Vec<f32>,
    k_k: Vec<f32>,
    k_a: Vec<f32>,
    a0: Vec<f32>,
    v0: Vec<f32>,
    w1: Mat<'a>,
    w2: Mat<'a>,
    a1: Mat<'a>,
    a2: Mat<'a>,
    v1: Mat<'a>,
    v2: Mat<'a>,
    g1: Mat<'a>,
    g2: Mat<'a>,
    receptance: Mat<'a>,
    key: Mat<'a>,
    value: Mat<'a>,
    output: Mat<'a>,
    channel_mix_lerp_k: Vec<f32>,
    channel_mix_key: Mat<'a>,
    channel_mix_value: Mat<'a>,
}

/// Fully dequantised 1-D (or `[C, ...]`) tensor on the host; never uploaded to VRAM.
fn host_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows {
        m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]);
    }
    Ok(v)
}

fn host_vec_n(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = host_vec(g, name)?;
    ensure!(v.len() == len, "{name}: {} values, expected {len}", v.len());
    Ok(v)
}

fn check_cols(name: &str, m: &Mat, cols: usize) -> Result<()> {
    ensure!(m.cols == cols, "{name}: cols {} expected {cols}", m.cols);
    Ok(())
}

impl Config {
    fn from_gguf(g: &Gguf) -> Result<Config> {
        ensure!(
            g.get("general.architecture")?.as_str() == Some(ARCH),
            "not an rwkv7 model"
        );
        let u = |k: &str| -> Result<usize> {
            Ok(g.get(&format!("{ARCH}.{k}"))?.as_u64().with_context(|| format!("{ARCH}.{k}"))? as usize)
        };
        let opt_u = |k: &str| g.meta.get(&format!("{ARCH}.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize);
        let eps = g
            .meta
            .get(&format!("{ARCH}.attention.layer_norm_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let n_embd = u("embedding_length")?;
        let head_size = opt_u("wkv.head_size").unwrap_or(64);
        ensure!(head_size > 0 && n_embd % head_size == 0, "embedding_length {n_embd} not divisible by head_size {head_size}");
        let emb = g.tensors.get("token_embd.weight").context("missing token_embd.weight")?;
        let n_vocab = emb.dims.get(1).copied().unwrap_or(0) as usize;
        ensure!(n_vocab > 0, "token_embd.weight: bad shape");
        let trained = g
            .meta
            .get(&format!("{ARCH}.context_length"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(8192);
        Ok(Config {
            n_layer: u("block_count")?,
            n_embd,
            n_vocab,
            n_ff: u("feed_forward_length")?,
            n_head: n_embd / head_size,
            head_size,
            w_mid: opt_u("attention.decay_lora_rank").unwrap_or(0),
            a_mid: opt_u("attention.iclr_lora_rank").unwrap_or(0),
            v_mid: opt_u("attention.value_residual_mix_lora_rank").unwrap_or(0),
            g_mid: opt_u("attention.gate_lora_rank").unwrap_or(0),
            eps,
            n_ctx: crate::ctx_limit(trained),
        })
    }
}

/// Quantize an F16 matrix (`[rows][cols]`, row-major) to GGUF Q8_0 blocks: per row, `cols / 32` blocks of
/// `[f16 d][32 int8]` with symmetric `d = amax / 127`. Requires `cols % 32 == 0`.
fn quantize_f16_to_q8(data: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let rb_in = cols * 2;
    let nb = cols / 32;
    let rb_out = nb * 34;
    let mut out = vec![0u8; rows * rb_out];
    out.par_chunks_mut(rb_out).enumerate().for_each(|(r, dst)| {
        let mut v = vec![0f32; cols];
        crate::quant::dequant_row(GgmlType::F16, &data[r * rb_in..(r + 1) * rb_in], &mut v);
        for bi in 0..nb {
            let g = &v[bi * 32..(bi + 1) * 32];
            let mut amax = 0f32;
            for &x in g {
                amax = amax.max(x.abs());
            }
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let blk = &mut dst[bi * 34..(bi + 1) * 34];
            blk[..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for (j, &x) in g.iter().enumerate() {
                blk[2 + j] = ((x * id).round().clamp(-127.0, 127.0) as i8) as u8;
            }
        }
    });
    out
}

/// Load an RWKV matrix. F16 tensors are uploaded as Q8_0 (`q8`, quantized here to GGUF Q8_0 blocks) or as
/// native F16 (`f16`) when the backend runs those formats; otherwise `Mat::load` converts them to F32 as before.
fn rwkv_mat<'a>(g: &'a Gguf, name: &str, q8: bool, f16: bool) -> Result<Mat<'a>> {
    if (q8 || f16) && GgmlType::from_u32(g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?.ty)? == GgmlType::F16 {
        let mut m = Mat::load_host(g, name)?;
        if q8 && m.cols % 32 == 0 {
            let data = quantize_f16_to_q8(m.data, m.rows, m.cols);
            let lock = dev::get().context("rwkv7: GPU not open")?;
            let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(id) = d.upload_raw_heap(&data, GgmlType::Q8_0, m.rows, m.cols, m.scale) {
                m.gpu = Some(id);
                return Ok(m);
            }
        }
        if f16 {
            let lock = dev::get().context("rwkv7: GPU not open")?;
            let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(id) = d.upload_raw(m.data, m.ty, m.rows, m.cols, m.scale) {
                m.gpu = Some(id);
                return Ok(m);
            }
        }
        return Ok(m);
    }
    Mat::load(g, name)
}

fn load_layer<'a>(g: &'a Gguf, i: usize, cfg: &Config, q8: bool, f16: bool) -> Result<Layer<'a>> {
    let p = |s: &str| format!("blk.{i}.{s}");
    let c = cfg.n_embd;
    let mat = |s: &str| rwkv_mat(g, &p(s), q8, f16);
    let w1 = mat("time_mix_w1.weight")?;
    let a1 = mat("time_mix_a1.weight")?;
    let v1 = mat("time_mix_v1.weight")?;
    let g1 = mat("time_mix_g1.weight")?;
    for (name, m) in [("w1", &w1), ("a1", &a1), ("v1", &v1), ("g1", &g1)] {
        check_cols(&p(name), m, c)?;
    }
    let receptance = mat("time_mix_receptance.weight")?;
    let key = mat("time_mix_key.weight")?;
    let value = mat("time_mix_value.weight")?;
    let output = mat("time_mix_output.weight")?;
    for (name, m) in [("receptance", &receptance), ("key", &key), ("value", &value), ("output", &output)] {
        ensure!(m.cols == c && m.rows == c, "{}: {}x{} expected {c}x{c}", p(name), m.rows, m.cols);
    }
    let channel_mix_key = mat("channel_mix_key.weight")?;
    let channel_mix_value = mat("channel_mix_value.weight")?;
    ensure!(channel_mix_key.cols == c && channel_mix_key.rows == cfg.n_ff, "channel_mix_key: bad shape");
    ensure!(channel_mix_value.cols == cfg.n_ff && channel_mix_value.rows == c, "channel_mix_value: bad shape");
    Ok(Layer {
        attn_norm_w: host_vec_n(g, &p("attn_norm.weight"), c)?,
        attn_norm_b: host_vec_n(g, &p("attn_norm.bias"), c)?,
        attn_norm_2_w: host_vec_n(g, &p("attn_norm_2.weight"), c)?,
        attn_norm_2_b: host_vec_n(g, &p("attn_norm_2.bias"), c)?,
        time_mix_ln_w: host_vec_n(g, &p("time_mix_ln.weight"), c)?,
        time_mix_ln_b: host_vec_n(g, &p("time_mix_ln.bias"), c)?,
        lerp_fused: host_vec_n(g, &p("time_mix_lerp_fused.weight"), 6 * c)?,
        w0: host_vec_n(g, &p("time_mix_w0.weight"), c)?,
        r_k: host_vec_n(g, &p("time_mix_r_k.weight"), c)?,
        k_k: host_vec_n(g, &p("time_mix_k_k.weight"), c)?,
        k_a: host_vec_n(g, &p("time_mix_k_a.weight"), c)?,
        a0: host_vec_n(g, &p("time_mix_a0.weight"), c)?,
        v0: host_vec_n(g, &p("time_mix_v0.weight"), c)?,
        w1,
        w2: mat("time_mix_w2.weight")?,
        a1,
        a2: mat("time_mix_a2.weight")?,
        v1,
        v2: mat("time_mix_v2.weight")?,
        g1,
        g2: mat("time_mix_g2.weight")?,
        receptance,
        key,
        value,
        output,
        channel_mix_lerp_k: host_vec_n(g, &p("channel_mix_lerp_k.weight"), c)?,
        channel_mix_key,
        channel_mix_value,
    })
}

/// Layer norm over a row: `y = (x - mean) / sqrt(var + eps) * w + b`.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Per-head L2 normalisation with a floor of [`L2_EPS`].
fn l2_norm_groups(x: &[f32], h: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * n];
    for hi in 0..h {
        let g = &x[hi * n..(hi + 1) * n];
        let inv = 1.0 / g.iter().map(|v| v * v).sum::<f32>().sqrt().max(L2_EPS);
        for j in 0..n {
            out[hi * n + j] = g[j] * inv;
        }
    }
    out
}

/// Per-head group norm (`att.ln_x`): mean/variance over each `head_size` block, then `* w + b`.
fn group_norm(x: &[f32], w: &[f32], b: &[f32], h: usize, n: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0f32; h * n];
    for hi in 0..h {
        let g = &x[hi * n..(hi + 1) * n];
        let mean = g.iter().sum::<f32>() / n as f32;
        let var = g.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..n {
            y[hi * n + j] = (g[j] - mean) * inv * w[hi * n + j] + b[hi * n + j];
        }
    }
    y
}

/// DPLR update `S = S * w + v k^T + (S a) b^T` per head (`S: [H, N, N]`).
#[allow(clippy::too_many_arguments)]
fn dplr_update(s: &mut [f32], k: &[f32], v: &[f32], w: &[f32], a: &[f32], b: &[f32], h: usize, n: usize) {
    let mut sa = vec![0f32; n];
    for hi in 0..h {
        let ss = &mut s[hi * n * n..(hi + 1) * n * n];
        let (wh, kh, vh, ah, bh) = (
            &w[hi * n..(hi + 1) * n],
            &k[hi * n..(hi + 1) * n],
            &v[hi * n..(hi + 1) * n],
            &a[hi * n..(hi + 1) * n],
            &b[hi * n..(hi + 1) * n],
        );
        for i in 0..n {
            let row = &ss[i * n..(i + 1) * n];
            let mut t = 0f32;
            for j in 0..n {
                t += ah[j] * row[j];
            }
            sa[i] = t;
        }
        for i in 0..n {
            let row = &mut ss[i * n..(i + 1) * n];
            let (si, vi) = (sa[i], vh[i]);
            for j in 0..n {
                row[j] = row[j] * wh[j] + vi * kh[j] + si * bh[j];
            }
        }
    }
}

/// `y = S r` per head.
fn dplr_matvec(s: &[f32], r: &[f32], h: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0f32; h * n];
    for hi in 0..h {
        let ss = &s[hi * n * n..(hi + 1) * n * n];
        let rh = &r[hi * n..(hi + 1) * n];
        for i in 0..n {
            let row = &ss[i * n..(i + 1) * n];
            let mut t = 0f32;
            for j in 0..n {
                t += row[j] * rh[j];
            }
            y[hi * n + i] = t;
        }
    }
    y
}

pub struct Rwkv7Model<'a> {
    pub cfg: Config,
    emb: Mat<'a>,
    emb_norm_w: Vec<f32>,
    emb_norm_b: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
    head: Mat<'a>,
    layers: Vec<Layer<'a>>,
    state: Vec<LayerState>,
    /// Device-resident forward when a GPU holds every matrix; `None` runs the host forward.
    gpu: Option<gpu::Rwkv7Gpu>,
    /// Tokens whose forward already ran (the state is after them).
    pub toks: Vec<u32>,
    last_logits: Vec<f32>,
}

impl<'a> Rwkv7Model<'a> {
    /// Most concurrent slots batched decode supports (one token per slot per step).
    pub const MAX_SLOTS: usize = gpu::CHUNK;

    pub fn new(g: &'a Gguf) -> Result<Self> {
        Self::new_with_slots(g, 1)
    }

    /// Like [`Self::new`], with GPU state for `slots` concurrent sequences (batched decode).
    pub fn new_with_slots(g: &'a Gguf, slots: usize) -> Result<Self> {
        let slots = slots.clamp(1, Self::MAX_SLOTS);
        // Own-forward models opt into `deepseek::mat`'s GPU path through this env default.
        crate::deepseek::chat::gpu_defaults();
        let cfg = Config::from_gguf(g)?;
        let c = cfg.n_embd;
        // F16 weights upload as Q8_0 (quantized here, half the VRAM and bandwidth of F16 and a quarter of F32);
        // `STRATA_RWKV_Q8=0` keeps native F16 upload, `STRATA_RWKV_F16=0` restores the old F16->F32 conversion.
        let gpu_rwkv = !std::env::var("STRATA_RWKV_GPU").is_ok_and(|v| v == "0");
        let (q8, f16) = if gpu_rwkv && !std::env::var("STRATA_RWKV_F16").is_ok_and(|v| v == "0") {
            match dev::get() {
                Some(d) => {
                    let g = d.lock().unwrap_or_else(|e| e.into_inner());
                    let ok = |ty| g.parts.first().is_some_and(|p| p.be.rwkv_proj_supported(ty));
                    (
                        !std::env::var("STRATA_RWKV_Q8").is_ok_and(|v| v == "0") && ok(GgmlType::Q8_0),
                        ok(GgmlType::F16),
                    )
                }
                None => (false, false),
            }
        } else {
            (false, false)
        };
        let emb = Mat::load_host(g, "token_embd.weight")?;
        ensure!(emb.cols == c && emb.rows == cfg.n_vocab, "token_embd.weight: bad shape");
        let head = rwkv_mat(g, "output.weight", q8, f16)?;
        ensure!(head.cols == c && head.rows == cfg.n_vocab, "output.weight: bad shape");
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            layers.push(load_layer(g, i, &cfg, q8, f16).with_context(|| format!("loading rwkv7 layer {i}"))?);
        }
        // Derive a missing lora rank from the loaded matrices.
        let mut cfg = cfg;
        if cfg.w_mid == 0 {
            cfg.w_mid = layers[0].w1.rows;
        }
        if cfg.a_mid == 0 {
            cfg.a_mid = layers[0].a1.rows;
        }
        if cfg.v_mid == 0 {
            cfg.v_mid = layers[0].v1.rows;
        }
        if cfg.g_mid == 0 {
            cfg.g_mid = layers[0].g1.rows;
        }
        let state = (0..cfg.n_layer).map(|_| LayerState::new(c, cfg.n_head, cfg.head_size)).collect();
        let emb_norm_w = host_vec_n(g, "token_embd_norm.weight", c)?;
        let emb_norm_b = host_vec_n(g, "token_embd_norm.bias", c)?;
        let out_norm_w = host_vec_n(g, "output_norm.weight", c)?;
        let out_norm_b = host_vec_n(g, "output_norm.bias", c)?;
        let gpu = gpu::Rwkv7Gpu::new(&cfg, &layers, &head, &out_norm_w, &out_norm_b, slots);
        Ok(Self {
            emb_norm_w,
            emb_norm_b,
            out_norm_w,
            out_norm_b,
            emb,
            head,
            layers,
            state,
            gpu,
            toks: Vec::new(),
            last_logits: vec![0f32; cfg.n_vocab],
            cfg,
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.cfg.n_ctx
    }

    /// Drop the recurrent state and the token history.
    pub fn reset(&mut self) {
        for st in &mut self.state {
            st.reset();
        }
        self.toks.clear();
        if let Some(g) = &self.gpu {
            if let Err(e) = g.reset() {
                crate::say!("rwkv7: GPU reset failed: {e:#}");
            }
        }
    }

    /// Embedding row + `token_embd_norm` for each id, laid out `[ids.len()][C]`.
    fn embed_rows(&self, ids: &[u32]) -> Vec<f32> {
        let c = self.cfg.n_embd;
        let mut rows = vec![0f32; ids.len() * c];
        let mut row = vec![0f32; c];
        let mut normed = vec![0f32; c];
        for (i, &id) in ids.iter().enumerate() {
            row.fill(0.0);
            if (id as usize) < self.emb.rows {
                self.emb.row_into(id as usize, &mut row);
            }
            layer_norm(&row, &self.emb_norm_w, &self.emb_norm_b, self.cfg.eps, &mut normed);
            rows[i * c..(i + 1) * c].copy_from_slice(&normed);
        }
        rows
    }

    /// Run one token through the layers and advance the state, returning the final residual `x`
    /// (after the last channel mix, before the output norm and head).
    fn forward_host(&mut self, token: u32) -> Vec<f32> {
        let cfg = &self.cfg;
        let (c, h, n, eps) = (cfg.n_embd, cfg.n_head, cfg.head_size, cfg.eps);
        let token = token as usize;
        let mut x = vec![0f32; c];
        if token < self.emb.rows {
            self.emb.row_into(token, &mut x);
        }
        {
            let mut normed = vec![0f32; c];
            layer_norm(&x, &self.emb_norm_w, &self.emb_norm_b, eps, &mut normed);
            x = normed;
        }
        let mut v_first: Option<Vec<f32>> = None;
        let Self { layers, state, .. } = self;
        for (li, layer) in layers.iter().enumerate() {
            let st = &mut state[li];
            // Layer 0's v1/v2/v0 are copies of a1/a2/a0 (a wider rank); ranks are read per layer.
            let (wm, am, vm, gm) = (layer.w1.rows, layer.a1.rows, layer.v1.rows, layer.g1.rows);
            // -------- time mixing --------
            let mut ln1 = vec![0f32; c];
            layer_norm(&x, &layer.attn_norm_w, &layer.attn_norm_b, eps, &mut ln1);
            // xr, xw, xk, xv, xa, xg = ln1 + w * (prev - ln1)
            let mut x6 = vec![0f32; 6 * c];
            for k in 0..6 {
                let wr = &layer.lerp_fused[k * c..(k + 1) * c];
                for j in 0..c {
                    let v = ln1[j];
                    x6[k * c + j] = v + wr[j] * (st.tmix_x[j] - v);
                }
            }
            st.tmix_x.copy_from_slice(&ln1);
            let mut x3 = Vec::with_capacity(3 * c);
            x3.extend_from_slice(&x6[0..c]); // xr
            x3.extend_from_slice(&x6[2 * c..3 * c]); // xk
            x3.extend_from_slice(&x6[3 * c..4 * c]); // xv
            let rkv = matvec_many(&[layer.receptance, layer.key, layer.value], &x3, c);
            let r = &rkv[0..c];
            let k0 = &rkv[c..2 * c];
            let v0 = &rkv[2 * c..3 * c];

            // First stages of the four low-rank paths, in one batch.
            let mut x4 = Vec::with_capacity(4 * c);
            x4.extend_from_slice(&x6[c..2 * c]); // xw
            x4.extend_from_slice(&x6[4 * c..5 * c]); // xa
            x4.extend_from_slice(&x6[3 * c..4 * c]); // xv
            x4.extend_from_slice(&x6[5 * c..6 * c]); // xg
            let lo = matvec_many(&[layer.w1, layer.a1, layer.v1, layer.g1], &x4, c);
            let (o_w, o_a) = (0usize, wm);
            let (o_v, o_g) = (wm + am, wm + am + vm);
            let w_mid_v = &lo[o_w..o_w + wm];
            let a_mid_v = &lo[o_a..o_a + am];
            let v_mid_v = &lo[o_v..o_v + vm];
            let g_mid_v = &lo[o_g..o_g + gm];

            let mut tmp = vec![0f32; wm];
            for j in 0..wm {
                tmp[j] = w_mid_v[j].tanh();
            }
            let mut w_out = vec![0f32; c];
            layer.w2.matvec(&tmp, &mut w_out);
            let mut w = vec![0f32; c];
            const DECAY: f32 = -0.606_530_66; // -1/sqrt(e)
            for j in 0..c {
                let sig = 1.0 / (1.0 + (-(layer.w0[j] + w_out[j])).exp());
                w[j] = (DECAY * sig).exp();
            }

            let mut a_out = vec![0f32; c];
            layer.a2.matvec(a_mid_v, &mut a_out);
            let mut a = vec![0f32; c];
            for j in 0..c {
                a[j] = 1.0 / (1.0 + (-(layer.a0[j] + a_out[j])).exp());
            }

            // v residual with the first layer's value
            let v = if li == 0 {
                v_first = Some(v0.to_vec());
                v0.to_vec()
            } else {
                let mut v_out = vec![0f32; c];
                layer.v2.matvec(v_mid_v, &mut v_out);
                let vf = v_first.as_ref().expect("v_first set by layer 0");
                let mut v = vec![0f32; c];
                for j in 0..c {
                    let gate = 1.0 / (1.0 + (-(layer.v0[j] + v_out[j])).exp());
                    v[j] = v0[j] + (vf[j] - v0[j]) * gate;
                }
                v
            };

            // kk = k * k_k, L2-normalised per head; k = lerp(k, k * a, k_a)
            let kk_raw: Vec<f32> = (0..c).map(|j| k0[j] * layer.k_k[j]).collect();
            let kk_l2 = l2_norm_groups(&kk_raw, h, n);
            let mut k_mod = vec![0f32; c];
            for j in 0..c {
                let ka = k0[j] * layer.k_a[j];
                k_mod[j] = k0[j] + (a[j] * ka - ka);
            }
            let b_vec: Vec<f32> = (0..c).map(|j| -kk_l2[j] * a[j]).collect();
            dplr_update(&mut st.tmix_rnn, &k_mod, &v, &w, &kk_l2, &b_vec, h, n);
            let y0 = dplr_matvec(&st.tmix_rnn, r, h, n);
            let y_norm = group_norm(&y0, &layer.time_mix_ln_w, &layer.time_mix_ln_b, h, n, GN_EPS);
            let mut y = Vec::with_capacity(c);
            for hi in 0..h {
                let mut s = 0f32;
                for j in 0..n {
                    let idx = hi * n + j;
                    s += r[idx] * k_mod[idx] * layer.r_k[idx];
                }
                for j in 0..n {
                    let idx = hi * n + j;
                    y.push(y_norm[idx] + s * v[idx]);
                }
            }

            // gate g = sigmoid(g1(xg)) @ g2
            let g_sig: Vec<f32> = g_mid_v.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut g = vec![0f32; c];
            layer.g2.matvec(&g_sig, &mut g);
            for j in 0..c {
                y[j] *= g[j];
            }
            let mut y_out = vec![0f32; c];
            layer.output.matvec(&y, &mut y_out);
            for j in 0..c {
                x[j] += y_out[j];
            }

            // -------- channel mixing --------
            let mut ln2 = vec![0f32; c];
            layer_norm(&x, &layer.attn_norm_2_w, &layer.attn_norm_2_b, eps, &mut ln2);
            let mut xb = vec![0f32; c];
            for j in 0..c {
                let v = ln2[j];
                xb[j] = v + layer.channel_mix_lerp_k[j] * (st.cmix_x[j] - v);
            }
            st.cmix_x.copy_from_slice(&ln2);
            let mut ff_pre = vec![0f32; cfg.n_ff];
            layer.channel_mix_key.matvec(&xb, &mut ff_pre);
            for v in ff_pre.iter_mut() {
                let r = v.max(0.0);
                *v = r * r;
            }
            let mut ff_out = vec![0f32; c];
            layer.channel_mix_value.matvec(&ff_pre, &mut ff_out);
            for j in 0..c {
                x[j] += ff_out[j];
            }
        }
        self.toks.push(token as u32);
        x
    }

    /// Concurrent sequences the GPU state holds (`1` without the GPU path).
    pub fn slots(&self) -> usize {
        self.gpu.as_ref().map_or(1, |g| g.slots())
    }

    /// Wait for all queued GPU work of this model.
    pub fn sync(&self) -> Result<()> {
        if let Some(g) = &self.gpu {
            g.sync()?;
        }
        Ok(())
    }

    /// Batched decode: one token per slot (`tokens.len() <= slots()`), advancing every slot's state
    /// independently and returning all logits laid out `[tokens.len()][n_vocab]`.
    pub fn slot_step_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let g = self.gpu.as_ref().context("batched RWKV decode needs the CUDA backend")?;
        ensure!(!tokens.is_empty() && tokens.len() <= g.slots(), "rwkv7: {} tokens for {} slots", tokens.len(), g.slots());
        let x = self.embed_rows(tokens);
        g.slot_logits(&self.layers, &self.head, tokens.len(), &x)
    }

    /// Like [`Self::slot_step_logits`] without the host logits copy (throughput measurement).
    pub fn slot_step(&mut self, tokens: &[u32]) -> Result<()> {
        let g = self.gpu.as_ref().context("batched RWKV decode needs the CUDA backend")?;
        ensure!(!tokens.is_empty() && tokens.len() <= g.slots(), "rwkv7: {} tokens for {} slots", tokens.len(), g.slots());
        let x = self.embed_rows(tokens);
        g.slot_step(&self.layers, &self.head, tokens.len(), &x)
    }

    /// Run one token through the network, advance the state, and return the logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        if let Some(g) = &self.gpu {
            let x = self.embed_rows(&[token]);
            let logits = g.logits(&self.layers, &self.head, 1, &x)?;
            self.toks.push(token);
            self.last_logits = logits.clone();
            return Ok(logits);
        }
        let x = self.forward_host(token);
        let cfg = &self.cfg;
        let mut x_norm = vec![0f32; cfg.n_embd];
        layer_norm(&x, &self.out_norm_w, &self.out_norm_b, cfg.eps, &mut x_norm);
        let mut logits = vec![0f32; cfg.n_vocab];
        self.head.matvec(&x_norm, &mut logits);
        self.last_logits = logits.clone();
        Ok(logits)
    }

    /// Mean-pooled final-layer residual `x` over `ids` from a zero state (no output norm or head).
    /// Mirrors rwkv-rsv's `forward_seq_mean_hidden`, the JEV 0.1B intent feature.
    ///
    /// On the GPU path tokens run in chunks of up to 256 through the fused CUDA kernels; on the
    /// host path each chunk projects every token with batched GPU GEMMs while the per-head DPLR
    /// recurrence runs on the CPU in parallel over heads.
    pub fn mean_hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.reset();
        let mut sum = vec![0f32; self.cfg.n_embd];
        if ids.is_empty() {
            return Ok(sum);
        }
        if let Some(g) = &self.gpu {
            for chunk in ids.chunks(gpu::CHUNK) {
                let x = self.embed_rows(chunk);
                g.sum_rows(&self.layers, chunk.len(), &x)?;
            }
            self.toks.extend_from_slice(ids);
            let acc = g.take_acc(self.cfg.n_embd)?;
            let inv = 1.0 / ids.len() as f32;
            for (a, v) in sum.iter_mut().zip(acc) {
                *a = v * inv;
            }
            return Ok(sum);
        }
        for chunk in ids.chunks(256) {
            let part = self.forward_chunk_x_sum(chunk);
            for (acc, v) in sum.iter_mut().zip(&part) {
                *acc += *v;
            }
        }
        let inv = 1.0 / ids.len() as f32;
        for v in &mut sum {
            *v *= inv;
        }
        Ok(sum)
    }

    /// One chunk of the sequence-parallel mean-hidden pass: accumulate the final residual `x` over
    /// the chunk's tokens (the caller averages across chunks).
    fn forward_chunk_x_sum(&mut self, ids: &[u32]) -> Vec<f32> {
        let (c, h, n, eps, n_ff) = (self.cfg.n_embd, self.cfg.n_head, self.cfg.head_size, self.cfg.eps, self.cfg.n_ff);
        let t = ids.len();
        let Self { emb, emb_norm_w, emb_norm_b, layers, state, toks, .. } = self;
        let mut x = vec![0f32; t * c];
        for (ti, &id) in ids.iter().enumerate() {
            let mut row = vec![0f32; c];
            if (id as usize) < emb.rows {
                emb.row_into(id as usize, &mut row);
            }
            layer_norm(&row, emb_norm_w, emb_norm_b, eps, &mut x[ti * c..(ti + 1) * c]);
        }
        toks.extend_from_slice(ids);
        let mut v_first: Option<Vec<f32>> = None;
        for (li, layer) in layers.iter().enumerate() {
            let st = &mut state[li];
            let (wm, am, vm, gm) = (layer.w1.rows, layer.a1.rows, layer.v1.rows, layer.g1.rows);
            // Token shift: x6 = [xr, xw, xk, xv, xa, xg], each [t, c], set after set.
            let mut ln1 = vec![0f32; t * c];
            for ti in 0..t {
                layer_norm(&x[ti * c..(ti + 1) * c], &layer.attn_norm_w, &layer.attn_norm_b, eps, &mut ln1[ti * c..(ti + 1) * c]);
            }
            let mut x6 = vec![0f32; 6 * t * c];
            for ti in 0..t {
                let cur = &ln1[ti * c..(ti + 1) * c];
                let prev: &[f32] = if ti == 0 { &st.tmix_x } else { &ln1[(ti - 1) * c..ti * c] };
                for k in 0..6 {
                    let w = &layer.lerp_fused[k * c..(k + 1) * c];
                    let dst = &mut x6[(k * t + ti) * c..(k * t + ti + 1) * c];
                    for j in 0..c {
                        dst[j] = cur[j] + w[j] * (prev[j] - cur[j]);
                    }
                }
            }
            st.tmix_x.copy_from_slice(&ln1[(t - 1) * c..]);

            // r/k/v and the four low-rank first stages: one batched GPU round trip each.
            let rkv = matvec_rows_sets(
                &[(layer.receptance, 0usize), (layer.key, 2), (layer.value, 3)],
                &x6,
                t,
            );
            let (r_all, k_all, v_raw) = (&rkv[..t * c], &rkv[t * c..2 * t * c], &rkv[2 * t * c..3 * t * c]);
            if li == 0 {
                v_first = Some(v_raw.to_vec());
            }
            let lo = matvec_rows_sets(
                &[(layer.w1, 1usize), (layer.a1, 4), (layer.v1, 3), (layer.g1, 5)],
                &x6,
                t,
            );
            let (o_w, o_a, o_v, o_g) = (0usize, t * wm, t * wm + t * am, t * wm + t * am + t * vm);
            let mut mid_in = vec![0f32; t * (wm + am + vm + gm)];
            for ti in 0..t {
                for j in 0..wm {
                    mid_in[o_w + ti * wm + j] = lo[o_w + ti * wm + j].tanh();
                }
                mid_in[o_a + ti * am..o_a + (ti + 1) * am].copy_from_slice(&lo[o_a + ti * am..o_a + (ti + 1) * am]);
                mid_in[o_v + ti * vm..o_v + (ti + 1) * vm].copy_from_slice(&lo[o_v + ti * vm..o_v + (ti + 1) * vm]);
                for j in 0..gm {
                    let v = lo[o_g + ti * gm + j];
                    mid_in[o_g + ti * gm + j] = 1.0 / (1.0 + (-v).exp());
                }
            }
            let mid_out = matvec_rows_many(
                &[(layer.w2, t), (layer.a2, t), (layer.v2, t), (layer.g2, t)],
                &mid_in,
            );
            let w_out_all = &mid_out[..t * c];
            let a_out_all = &mid_out[t * c..2 * t * c];
            let v_out_all = &mid_out[2 * t * c..3 * t * c];
            let g_all = &mid_out[3 * t * c..4 * t * c];

            // Per-token w/a/v(k)/k_mod/kk/b vectors for the WKV recurrence.
            let mut w_all = vec![0f32; t * c];
            let mut a_all = vec![0f32; t * c];
            let mut v_all = vec![0f32; t * c];
            let mut k_mod_all = vec![0f32; t * c];
            let mut kk_all = vec![0f32; t * c];
            let mut b_all = vec![0f32; t * c];
            const DECAY: f32 = -0.606_530_66;
            for ti in 0..t {
                let row = ti * c;
                let w_out = &w_out_all[row..row + c];
                let a_out = &a_out_all[row..row + c];
                let v_out = &v_out_all[row..row + c];
                for j in 0..c {
                    let a = 1.0 / (1.0 + (-(layer.a0[j] + a_out[j])).exp());
                    a_all[row + j] = a;
                    let sig = 1.0 / (1.0 + (-(layer.w0[j] + w_out[j])).exp());
                    w_all[row + j] = (DECAY * sig).exp();
                    let v0 = v_raw[row + j];
                    let v = if li == 0 {
                        v0
                    } else {
                        let vf = v_first.as_ref().expect("v_first set by layer 0")[row + j];
                        let gate = 1.0 / (1.0 + (-(layer.v0[j] + v_out[j])).exp());
                        v0 + (vf - v0) * gate
                    };
                    v_all[row + j] = v;
                    let k0 = k_all[row + j];
                    let ka = k0 * layer.k_a[j];
                    k_mod_all[row + j] = k0 + (a * ka - ka);
                }
                let mut kk_raw = vec![0f32; c];
                for j in 0..c {
                    kk_raw[j] = k_all[row + j] * layer.k_k[j];
                }
                let kk_l2 = l2_norm_groups(&kk_raw, h, n);
                for j in 0..c {
                    kk_all[row + j] = kk_l2[j];
                    b_all[row + j] = -kk_l2[j] * a_all[row + j];
                }
            }

            // DPLR recurrence per head (heads are independent → parallel), then group norm,
            // the r·k·r_k·v skip and the output gate.
            let (ln_w, ln_b, r_k) = (&layer.time_mix_ln_w, &layer.time_mix_ln_b, &layer.r_k);
            let heads_out: Vec<Vec<f32>> = st
                .tmix_rnn
                .par_chunks_mut(n * n)
                .enumerate()
                .map(|(hi, s)| {
                    let mut out = vec![0f32; t * n];
                    let base = hi * n;
                    let mut sa = vec![0f32; n];
                    let mut y = vec![0f32; n];
                    for ti in 0..t {
                        let row = ti * c + base;
                        let (w, k, v, kk, b, r) = (
                            &w_all[row..row + n],
                            &k_mod_all[row..row + n],
                            &v_all[row..row + n],
                            &kk_all[row..row + n],
                            &b_all[row..row + n],
                            &r_all[row..row + n],
                        );
                        for i in 0..n {
                            let srow = &s[i * n..(i + 1) * n];
                            let mut acc = 0f32;
                            for j in 0..n {
                                acc += kk[j] * srow[j];
                            }
                            sa[i] = acc;
                        }
                        for i in 0..n {
                            let srow = &mut s[i * n..(i + 1) * n];
                            let (si, vi) = (sa[i], v[i]);
                            for j in 0..n {
                                srow[j] = srow[j] * w[j] + vi * k[j] + si * b[j];
                            }
                        }
                        for i in 0..n {
                            let srow = &s[i * n..(i + 1) * n];
                            let mut acc = 0f32;
                            for j in 0..n {
                                acc += srow[j] * r[j];
                            }
                            y[i] = acc;
                        }
                        let mean = y.iter().sum::<f32>() / n as f32;
                        let var = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
                        let inv = 1.0 / (var + GN_EPS).sqrt();
                        let mut skip = 0f32;
                        for j in 0..n {
                            skip += r[j] * k[j] * r_k[base + j];
                        }
                        for j in 0..n {
                            let idx = base + j;
                            let yn = (y[j] - mean) * inv * ln_w[idx] + ln_b[idx];
                            out[ti * n + j] = (yn + skip * v[j]) * g_all[ti * c + idx];
                        }
                    }
                    out
                })
                .collect();
            let mut y_g = vec![0f32; t * c];
            for (hi, head) in heads_out.iter().enumerate() {
                for ti in 0..t {
                    y_g[ti * c + hi * n..ti * c + hi * n + n].copy_from_slice(&head[ti * n..(ti + 1) * n]);
                }
            }
            let y_out = matvec_rows(&layer.output, &y_g.chunks_exact(c).collect::<Vec<_>>());
            for i in 0..t * c {
                x[i] += y_out[i];
            }

            // Channel mixing: token shift on ln2, then batched ffn key/value.
            let mut ln2 = vec![0f32; t * c];
            for ti in 0..t {
                layer_norm(&x[ti * c..(ti + 1) * c], &layer.attn_norm_2_w, &layer.attn_norm_2_b, eps, &mut ln2[ti * c..(ti + 1) * c]);
            }
            let mut xb = vec![0f32; t * c];
            for ti in 0..t {
                let cur = &ln2[ti * c..(ti + 1) * c];
                let prev: &[f32] = if ti == 0 { &st.cmix_x } else { &ln2[(ti - 1) * c..ti * c] };
                let dst = &mut xb[ti * c..(ti + 1) * c];
                for j in 0..c {
                    dst[j] = cur[j] + layer.channel_mix_lerp_k[j] * (prev[j] - cur[j]);
                }
            }
            st.cmix_x.copy_from_slice(&ln2[(t - 1) * c..]);
            let mut ff_pre = matvec_rows(&layer.channel_mix_key, &xb.chunks_exact(c).collect::<Vec<_>>());
            for v in &mut ff_pre {
                let r = v.max(0.0);
                *v = r * r;
            }
            let ff_out = matvec_rows(&layer.channel_mix_value, &ff_pre.chunks_exact(n_ff).collect::<Vec<_>>());
            for i in 0..t * c {
                x[i] += ff_out[i];
            }
        }
        let mut sum = vec![0f32; c];
        for ti in 0..t {
            for j in 0..c {
                sum[j] += x[ti * c + j];
            }
        }
        sum
    }

    /// Feed `ids` (continuing the current state) and return the logits after the last token.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Ok(self.last_logits.clone());
        }
        if let Some(g) = &self.gpu {
            let chunks = ids.len().div_ceil(gpu::CHUNK);
            let mut logits = Vec::new();
            for (ci, chunk) in ids.chunks(gpu::CHUNK).enumerate() {
                let x = self.embed_rows(chunk);
                if ci + 1 == chunks {
                    logits = g.logits(&self.layers, &self.head, chunk.len(), &x)?;
                } else {
                    g.chunk(&self.layers, chunk.len(), &x)?;
                }
            }
            self.toks.extend_from_slice(ids);
            self.last_logits = logits.clone();
            return Ok(logits);
        }
        let mut logits = Vec::new();
        for &id in ids {
            logits = self.step(id)?;
        }
        Ok(logits)
    }
}

/// Aggregate throughput of `batch` concurrent RWKV-7 slots: `steps` batched decode steps per rep,
/// printing the mean step time and tokens/s per width after checking the batched logits against
/// single-stream decode on the first and last slot.
pub fn bench_batch(g: &'static Gguf, batch: &[usize], steps: usize, reps: usize, check: usize) -> Result<()> {
    ensure!(!batch.is_empty() && steps > 0, "bench-rwkv: empty batch or zero steps");
    let max_slots = batch.iter().copied().max().unwrap_or(1).clamp(1, Rwkv7Model::MAX_SLOTS);
    let mut model = Rwkv7Model::new_with_slots(g, max_slots)?;
    ensure!(model.slots() >= max_slots, "bench-rwkv needs the CUDA backend (STRATA_RWKV_GPU=0 or unsupported model)");
    let nv = model.cfg.n_vocab;
    let tok = |slot: usize, step: usize| -> u32 { ((1 + slot * 97 + step * 13) % nv) as u32 };
    crate::say!("rwkv7 batched decode: {max_slots} slots of state, vocab {nv}, {steps} steps x {reps} reps");
    for &b in batch {
        let b = b.clamp(1, max_slots);
        let mut mismatch = 0usize;
        let mut worst = 0f32;
        if check > 0 && b > 1 {
            model.reset();
            let mut batched: Vec<Vec<f32>> = Vec::with_capacity(check);
            for k in 0..check {
                let ids: Vec<u32> = (0..b).map(|s| tok(s, k)).collect();
                let all = model.slot_step_logits(&ids)?;
                ensure!(all.len() == b * nv, "batched logits have {} values, expected {}", all.len(), b * nv);
                batched.push(all);
            }
            for s in [0usize, b - 1] {
                model.reset();
                for (k, all) in batched.iter().enumerate() {
                    let r = model.slot_step_logits(&[tok(s, k)])?;
                    let row = &all[s * nv..(s + 1) * nv];
                    if crate::ops::argmax(&r) != crate::ops::argmax(row) {
                        mismatch += 1;
                    }
                    let d = r.iter().zip(row).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                    worst = worst.max(d);
                }
            }
        }
        // Warm up: the first call runs uncaptured (and allocates GEMM scratch), the second captures.
        model.reset();
        for k in 0..2 {
            let ids: Vec<u32> = (0..b).map(|s| tok(s, k)).collect();
            model.slot_step(&ids)?;
        }
        let (mut tps, mut ms) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
        for _ in 0..reps {
            model.sync()?;
            let t = std::time::Instant::now();
            for k in 0..steps {
                let ids: Vec<u32> = (0..b).map(|s| tok(s, k + 2)).collect();
                model.slot_step(&ids)?;
            }
            model.sync()?;
            let dt = t.elapsed().as_secs_f64();
            tps.push(b as f64 * steps as f64 / dt);
            ms.push(dt * 1e3 / steps as f64);
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let check_msg = if b > 1 && check > 0 {
            format!(" | check: greedy mismatch {mismatch}/{} maxdiff {worst:.2e}", 2 * check)
        } else {
            String::new()
        };
        println!("B={b:3}: step {:.2} ms  aggregate {:.1} tok/s{check_msg}", mean(&ms), mean(&tps));
    }
    Ok(())
}
