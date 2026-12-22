//! RWKV-7 GGUF (`general.architecture = "rwkv7"`), World vocabulary.
//!
//! Math mirrors rwkv-rsv's CPU forward and llama.cpp `src/models/rwkv7.cpp` (DPLR time mixing,
//! channel mixing, token shift, group norm). Matrices reuse `deepseek::mat` so the GEMVs run on
//! the GPU backend when one opens (and on CPU quantized dots otherwise).

use crate::deepseek::mat::{Mat, matvec_many};
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};

pub mod chat;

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

fn load_layer<'a>(g: &'a Gguf, i: usize, cfg: &Config) -> Result<Layer<'a>> {
    let p = |s: &str| format!("blk.{i}.{s}");
    let c = cfg.n_embd;
    let mat = |s: &str| Mat::load(g, &p(s));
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
    /// Tokens whose forward already ran (the state is after them).
    pub toks: Vec<u32>,
    last_logits: Vec<f32>,
}

impl<'a> Rwkv7Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        // Own-forward models opt into `deepseek::mat`'s GPU path through this env default.
        crate::deepseek::chat::gpu_defaults();
        let cfg = Config::from_gguf(g)?;
        let c = cfg.n_embd;
        let emb = Mat::load_host(g, "token_embd.weight")?;
        ensure!(emb.cols == c && emb.rows == cfg.n_vocab, "token_embd.weight: bad shape");
        let head = Mat::load(g, "output.weight")?;
        ensure!(head.cols == c && head.rows == cfg.n_vocab, "output.weight: bad shape");
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            layers.push(load_layer(g, i, &cfg).with_context(|| format!("loading rwkv7 layer {i}"))?);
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
        Ok(Self {
            emb_norm_w: host_vec_n(g, "token_embd_norm.weight", c)?,
            emb_norm_b: host_vec_n(g, "token_embd_norm.bias", c)?,
            out_norm_w: host_vec_n(g, "output_norm.weight", c)?,
            out_norm_b: host_vec_n(g, "output_norm.bias", c)?,
            emb,
            head,
            layers,
            state,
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
    }

    /// Run one token through the network, advance the state, and return the logits.
    pub fn step(&mut self, token: u32) -> Vec<f32> {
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
        let mut x_norm = vec![0f32; c];
        layer_norm(&x, &self.out_norm_w, &self.out_norm_b, eps, &mut x_norm);
        let mut logits = vec![0f32; cfg.n_vocab];
        self.head.matvec(&x_norm, &mut logits);
        self.toks.push(token as u32);
        self.last_logits = logits.clone();
        logits
    }

    /// Feed `ids` (continuing the current state) and return the logits after the last token.
    pub fn prefill(&mut self, ids: &[u32]) -> Vec<f32> {
        if ids.is_empty() {
            return self.last_logits.clone();
        }
        let mut logits = Vec::new();
        for &id in ids {
            logits = self.step(id);
        }
        logits
    }
}
