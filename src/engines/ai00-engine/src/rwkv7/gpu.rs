//! Device-resident RWKV-7 forward. Every matrix lives in the `deepseek::mat` VRAM pool and the
//! whole forward runs as a chain of fused launches on the main stream: the host-only layer norms,
//! token shifts, low-rank activations and the DPLR recurrence are `rwkv_*` kernels, and batched
//! rows go through the backend GEMM instead of per-token matvecs.
//!
//! The floating point reduction order of the fused kernels differs from the CPU reference: the
//! outputs match to within a few ulps, not bit for bit.

use super::{Config, GN_EPS, Layer};
use crate::backend::{Backend, Buf, GpuTensor, upload_type};
use crate::deepseek::mat::{Mat, dev};
use anyhow::{Context, Result, ensure};
use std::sync::atomic::{AtomicU64, Ordering};

/// Tokens per scratch chunk (bounds the activation buffers).
pub(super) const CHUNK: usize = 256;

/// Per-instance graph key salt: keeps a model's captured graphs apart from other models and from
/// the LLM graphs in the same process.
static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

/// Float offsets of the scratch regions inside `Rwkv7Gpu::scratch`.
#[derive(Default, Clone, Copy)]
struct Off {
    x: usize,
    ln: usize,
    x6: usize,
    r: usize,
    k: usize,
    v: usize,
    vfirst: usize,
    lo: usize,
    wout: usize,
    aout: usize,
    vout: usize,
    gout: usize,
    yg: usize,
    yout: usize,
    xb: usize,
    ffpre: usize,
    ffout: usize,
    h: usize,
    logits: usize,
}

pub struct Rwkv7Gpu {
    part: usize,
    c: usize,
    h: usize,
    n: usize,
    eps: f32,
    /// Floats per layer in the packed parameter buffer (19 x C).
    per_layer: usize,
    params: Buf,
    /// Float offset of `output_norm` (weight then bias) inside `params`.
    out_norm: usize,
    /// Per layer: `[tmix_x (C), rnn (h*n*n), cmix_x (C)]`.
    state: Buf,
    scratch: Buf,
    /// Mean-hidden accumulator (`C` floats).
    acc: Buf,
    off: Off,
    /// CUDA graph key prefix for a one-token decode forward of this instance.
    graph_key: u64,
}

fn gpu_tensor<'g>(guard: &'g dev::Dev, part: usize, m: &Mat) -> Result<&'g GpuTensor> {
    let id = m.gpu.context("rwkv7: matrix has no GPU copy")?;
    ensure!(dev::gpu_of(id) == part, "rwkv7: matrix on another GPU");
    Ok(guard.tensor(id))
}

impl Rwkv7Gpu {
    /// Build the device state for `layers` and `head` on the GPU that holds them. `None` when the
    /// path is disabled (`STRATA_RWKV_GPU=0`), the backend has no RWKV kernels, the matrices are
    /// not all on one GPU, or the buffers do not fit: the caller falls back to the CPU forward.
    pub fn new(cfg: &Config, layers: &[Layer], head: &Mat, out_norm_w: &[f32], out_norm_b: &[f32]) -> Option<Self> {
        if std::env::var("STRATA_RWKV_GPU").is_ok_and(|v| v == "0") {
            return None;
        }
        let (c, h, n) = (cfg.n_embd, cfg.n_head, cfg.head_size);
        if n == 0 || n > 64 || h == 0 || layers.is_empty() {
            return None;
        }
        let mut mats: Vec<&Mat> = Vec::with_capacity(layers.len() * 14 + 1);
        mats.push(head);
        for l in layers {
            mats.extend([
                &l.w1, &l.w2, &l.a1, &l.a2, &l.v1, &l.v2, &l.g1, &l.g2, &l.receptance, &l.key, &l.value, &l.output,
                &l.channel_mix_key, &l.channel_mix_value,
            ]);
        }
        let part = dev::gpu_of(mats[0].gpu?);
        for m in &mats {
            let id = m.gpu?;
            if dev::gpu_of(id) != part {
                return None;
            }
            // `gemv`/`gemvn` read whole quantization blocks per column.
            let ty = upload_type(m.ty);
            if m.cols % ty.block_elems().max(32) != 0 {
                return None;
            }
        }
        let mut max_rank_sum = 0usize;
        for l in layers {
            let (wm, am, vm, gm) = (l.w1.rows, l.a1.rows, l.v1.rows, l.g1.rows);
            if l.w1.cols != c || l.a1.cols != c || l.v1.cols != c || l.g1.cols != c {
                return None;
            }
            if l.w2.rows != c || l.w2.cols != wm || l.a2.rows != c || l.a2.cols != am {
                return None;
            }
            if l.v2.rows != c || l.v2.cols != vm || l.g2.rows != c || l.g2.cols != gm {
                return None;
            }
            max_rank_sum = max_rank_sum.max(wm + am + vm + gm);
        }
        let per_layer = 19 * c;
        let total = layers.len() * per_layer + 2 * c;
        let mut host_params = vec![0f32; total];
        for (li, l) in layers.iter().enumerate() {
            let mut o = li * per_layer;
            for v in [
                &l.attn_norm_w,
                &l.attn_norm_b,
                &l.attn_norm_2_w,
                &l.attn_norm_2_b,
                &l.time_mix_ln_w,
                &l.time_mix_ln_b,
                &l.lerp_fused,
                &l.w0,
                &l.r_k,
                &l.k_k,
                &l.k_a,
                &l.a0,
                &l.v0,
                &l.channel_mix_lerp_k,
            ] {
                host_params[o..o + v.len()].copy_from_slice(v);
                o += v.len();
            }
            debug_assert_eq!(o - li * per_layer, per_layer);
        }
        let out_norm = layers.len() * per_layer;
        host_params[out_norm..out_norm + c].copy_from_slice(out_norm_w);
        host_params[out_norm + c..out_norm + 2 * c].copy_from_slice(out_norm_b);

        let rows = CHUNK;
        let mut off = Off::default();
        let mut at = 0usize;
        let mut take = |n: usize| -> usize {
            let o = at;
            at += n.next_multiple_of(4);
            o
        };
        off.x = take(rows * c);
        off.ln = take(rows * c);
        off.x6 = take(6 * rows * c);
        off.r = take(rows * c);
        off.k = take(rows * c);
        off.v = take(rows * c);
        off.vfirst = take(rows * c);
        off.lo = take(rows * max_rank_sum);
        off.wout = take(rows * c);
        off.aout = take(rows * c);
        off.vout = take(rows * c);
        off.gout = take(rows * c);
        off.yg = take(rows * c);
        off.yout = take(rows * c);
        off.xb = take(rows * c);
        off.ffpre = take(rows * cfg.n_ff);
        off.ffout = take(rows * c);
        off.h = take(c);
        off.logits = take(cfg.n_vocab);
        if at > (1 << 30) {
            return None;
        }

        let lock = dev::get()?;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.parts.get(part)?;
        if !p.be.rwkv_supported() {
            return None;
        }
        let be = &*p.be;
        let params = be.alloc(total * 4).ok()?;
        be.put::<f32>(&host_params, &params, 0).ok()?;
        let state = be.alloc(layers.len() * (2 * c + h * n * n) * 4).ok()?;
        be.memset(&state).ok()?;
        let scratch = be.alloc(at * 4).ok()?;
        let acc = be.alloc(c * 4).ok()?;
        be.memset(&acc).ok()?;
        Some(Self {
            part,
            c,
            h,
            n,
            eps: cfg.eps,
            per_layer,
            params,
            out_norm,
            state,
            scratch,
            acc,
            off,
            graph_key: 0x8000_0000_0000_0000 | (NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed) << 16),
        })
    }

    /// Zero the recurrent state and the mean-hidden accumulator.
    pub fn reset(&self) -> Result<()> {
        let lock = dev::get().context("rwkv7: GPU not open")?;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.parts.get(self.part).context("rwkv7: GPU part gone")?;
        p.be.memset(&self.state)?;
        p.be.memset(&self.acc)?;
        Ok(())
    }

    /// Run `rows` embedded tokens ([`Rwkv7Model::embed_rows`]) through the layers, continuing the
    /// state. With `head`, returns the logits of the last row; with `sum_acc`, adds the final
    /// residuals into the accumulator.
    fn forward(&self, layers: &[Layer], head: Option<&Mat>, rows: usize, x_in: &[f32], sum_acc: bool) -> Result<Vec<f32>> {
        let (c, h, n, eps) = (self.c, self.h, self.n, self.eps);
        ensure!(rows > 0 && rows <= CHUNK, "rwkv7: rows {rows} out of range");
        ensure!(x_in.len() == rows * c, "rwkv7: x has {} values, expected {}", x_in.len(), rows * c);
        let lock = dev::get().context("rwkv7: GPU not open")?;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.parts.get(self.part).context("rwkv7: GPU part gone")?;
        let be: &dyn Backend = &*p.be;
        let base = self.scratch.addr();
        let paddr = |f: usize| base + 4 * f as u64;
        let par = self.params.addr();
        let st = self.state.addr();
        let o = &self.off;

        be.put::<f32>(x_in, &self.scratch, o.x)?;
        let ht = match head {
            Some(h) => Some(gpu_tensor(&guard, self.part, h)?),
            None => None,
        };
        let x_addr = paddr(o.x);
        let ln_addr = paddr(o.ln);
        let x6_addr = paddr(o.x6);
        let r_addr = paddr(o.r);
        let k_addr = paddr(o.k);
        let v_addr = paddr(o.v);
        let vfirst_addr = paddr(o.vfirst);
        let lo_addr = paddr(o.lo);
        let wout_addr = paddr(o.wout);
        let aout_addr = paddr(o.aout);
        let vout_addr = paddr(o.vout);
        let gout_addr = paddr(o.gout);
        let yg_addr = paddr(o.yg);
        let yout_addr = paddr(o.yout);
        let xb_addr = paddr(o.xb);
        let ffpre_addr = paddr(o.ffpre);
        let ffout_addr = paddr(o.ffout);
        let h_addr = paddr(o.h);
        let logits_addr = paddr(o.logits);

        // One matrix product for `rows` tokens: GEMV at one row, the multi-row GEMV below four
        // rows or for a column count the GEMM tile cannot take, else the GEMM.
        let mv = |m: &Mat, x: u64, x_stride: usize, y: u64, y_stride: usize| -> Result<()> {
            let t = gpu_tensor(&guard, self.part, m)?;
            if rows == 1 {
                be.gemv(t, x, y)?;
            } else if rows <= 4 || t.cols % 64 != 0 {
                be.gemvn(t, x, x_stride, y, y_stride, rows)?;
            } else {
                be.gemm_dense(t, rows, x, x_stride, y, y_stride, 0)?;
            }
            Ok(())
        };

        let rnn = h * n * n;
        let layer_state = 2 * c + rnn;
        let run = || -> Result<()> {
        for (li, layer) in layers.iter().enumerate() {
            let pb = par + 4 * (li * self.per_layer) as u64;
            let pf = |k: usize| pb + 4 * (k * c) as u64;
            let (pnorm_w, pnorm_b) = (pf(0), pf(1));
            let (pnorm2_w, pnorm2_b) = (pf(2), pf(3));
            let (pln_w, pln_b) = (pf(4), pf(5));
            let plerp = pf(6);
            let (pw0, prk, pkk, pka, pa0, pv0) = (pf(12), pf(13), pf(14), pf(15), pf(16), pf(17));
            let pcmix_lerp = pf(18);
            let sbase = st + 4 * (li * layer_state) as u64;
            let stmix = sbase;
            let srnn = sbase + 4 * c as u64;
            let scmix = sbase + 4 * (c + rnn) as u64;

            // Time mixing: residual add + attn_norm, token shift + lerp.
            let res = if li == 0 { 0 } else { ffout_addr };
            be.rwkv_ln(x_addr, c, res, pnorm_w, pnorm_b, ln_addr, rows, c, eps)?;
            be.rwkv_shift_lerp(ln_addr, stmix, plerp, x6_addr, rows, c, 6)?;
            let xset = |k: usize| x6_addr + 4 * (k * rows * c) as u64;
            if rows == 1 {
                let (tr, tk, tv) = (
                    gpu_tensor(&guard, self.part, &layer.receptance)?,
                    gpu_tensor(&guard, self.part, &layer.key)?,
                    gpu_tensor(&guard, self.part, &layer.value)?,
                );
                if tr.ty == tk.ty && tr.ty == tv.ty && be.rwkv_proj_supported(tr.ty) {
                    be.rwkv_proj3([tr, tk, tv], [xset(0), xset(2), xset(3)], [r_addr, k_addr, v_addr], c, c)?;
                } else {
                    mv(&layer.receptance, xset(0), c, r_addr, c)?;
                    mv(&layer.key, xset(2), c, k_addr, c)?;
                    mv(&layer.value, xset(3), c, v_addr, c)?;
                }
            } else {
                mv(&layer.receptance, xset(0), c, r_addr, c)?;
                mv(&layer.key, xset(2), c, k_addr, c)?;
                mv(&layer.value, xset(3), c, v_addr, c)?;
            }
            if li == 0 {
                be.dtod(&self.scratch, 4 * o.v, &self.scratch, 4 * o.vfirst, 4 * rows * c)?;
            }
            let (wm, am, vm, gm) = (layer.w1.rows, layer.a1.rows, layer.v1.rows, layer.g1.rows);
            let lo_w = lo_addr;
            let lo_a = lo_addr + 4 * (rows * wm) as u64;
            let lo_v = lo_addr + 4 * (rows * (wm + am)) as u64;
            let lo_g = lo_addr + 4 * (rows * (wm + am + vm)) as u64;
            let (tw1, ta1, tv1, tg1) = (
                gpu_tensor(&guard, self.part, &layer.w1)?,
                gpu_tensor(&guard, self.part, &layer.a1)?,
                gpu_tensor(&guard, self.part, &layer.v1)?,
                gpu_tensor(&guard, self.part, &layer.g1)?,
            );
            if rows == 1
                && tw1.ty == ta1.ty && tw1.ty == tv1.ty && tw1.ty == tg1.ty
                && tw1.cols == c && ta1.cols == c && tv1.cols == c && tg1.cols == c
                && tw1.rows == wm && ta1.rows == am && tv1.rows == vm && tg1.rows == gm
                && be.rwkv_proj_supported(tw1.ty)
            {
                be.rwkv_lora1(
                    [tw1, ta1, tv1, tg1],
                    [xset(1), xset(4), xset(3), xset(5)],
                    [lo_w, lo_a, lo_v, lo_g],
                    [wm, am, vm, gm],
                    c,
                )?;
            } else {
                mv(&layer.w1, xset(1), c, lo_w, wm)?;
                mv(&layer.a1, xset(4), c, lo_a, am)?;
                mv(&layer.v1, xset(3), c, lo_v, vm)?;
                mv(&layer.g1, xset(5), c, lo_g, gm)?;
            }
            be.rwkv_mid_act(lo_addr, rows, wm, am, vm, gm)?;
            let (tw2, ta2, tv2, tg2) = (
                gpu_tensor(&guard, self.part, &layer.w2)?,
                gpu_tensor(&guard, self.part, &layer.a2)?,
                gpu_tensor(&guard, self.part, &layer.v2)?,
                gpu_tensor(&guard, self.part, &layer.g2)?,
            );
            if rows == 1
                && tw2.ty == ta2.ty && tw2.ty == tv2.ty && tw2.ty == tg2.ty
                && tw2.rows == c && ta2.rows == c && tv2.rows == c && tg2.rows == c
                && tw2.cols == wm && ta2.cols == am && tv2.cols == vm && tg2.cols == gm
                && be.rwkv_proj_supported(tw2.ty)
            {
                be.rwkv_lora2(
                    [tw2, ta2, tv2, tg2],
                    [lo_w, lo_a, lo_v, lo_g],
                    [wout_addr, aout_addr, vout_addr, gout_addr],
                    c,
                    [wm, am, vm, gm],
                )?;
            } else {
                mv(&layer.w2, lo_w, wm, wout_addr, c)?;
                mv(&layer.a2, lo_a, am, aout_addr, c)?;
                mv(&layer.v2, lo_v, vm, vout_addr, c)?;
                mv(&layer.g2, lo_g, gm, gout_addr, c)?;
            }

            be.rwkv_wkv(
                r_addr, k_addr, v_addr, wout_addr, aout_addr,
                if li == 0 { 0 } else { vout_addr }, vfirst_addr, gout_addr,
                pw0, pa0, pv0, pka, pkk, prk, pln_w, pln_b,
                srnn, yg_addr, rows, c, h, n, li == 0, GN_EPS,
            )?;
            mv(&layer.output, yg_addr, c, yout_addr, c)?;

            // Channel mixing: residual add + attn_norm_2, token shift, key -> relu^2 -> value.
            // The residual is left in `ffout` for the next layer's `rwkv_ln` (or the final add).
            be.rwkv_ln(x_addr, c, yout_addr, pnorm2_w, pnorm2_b, ln_addr, rows, c, eps)?;
            be.rwkv_shift_lerp(ln_addr, scmix, pcmix_lerp, xb_addr, rows, c, 1)?;
            let n_ff = layer.channel_mix_key.rows;
            mv(&layer.channel_mix_key, xb_addr, c, ffpre_addr, n_ff)?;
            be.relu_sqr(ffpre_addr, rows * n_ff, 0.0)?;
            mv(&layer.channel_mix_value, ffpre_addr, n_ff, ffout_addr, c)?;
        }
        be.add(x_addr, ffout_addr, rows * c)?;

        if let Some(ht) = ht {
            let last = x_addr + 4 * ((rows - 1) * c) as u64;
            let ponw = par + 4 * self.out_norm as u64;
            let ponb = ponw + 4 * c as u64;
            be.rwkv_ln(last, c, 0, ponw, ponb, h_addr, 1, c, eps)?;
            be.gemv(ht, h_addr, logits_addr)?;
        }
        if sum_acc {
            be.rwkv_sum_rows(x_addr, self.acc.addr(), rows, c, 1.0)?;
        }
        Ok(())
        };
        // One-token decode repeats the same kernel chain at the same addresses every token: capture it as a
        // CUDA graph (the ~670 launches become one) and keep the variable upload/readback outside.
        if rows == 1 && !sum_acc {
            let key = self.graph_key | rows as u64;
            be.graph(key, &mut || run())?;
        } else {
            run()?;
        }
        let logits = match ht {
            Some(ht) => be.get::<f32>(&self.scratch, o.logits, ht.rows)?,
            None => Vec::new(),
        };
        Ok(logits)
    }

    /// Run `rows` embedded tokens and return the logits of the last row.
    pub fn logits(&self, layers: &[Layer], head: &Mat, rows: usize, x_in: &[f32]) -> Result<Vec<f32>> {
        self.forward(layers, Some(head), rows, x_in, false)
    }

    /// Run `rows` embedded tokens, continuing the state, without a head.
    pub fn chunk(&self, layers: &[Layer], rows: usize, x_in: &[f32]) -> Result<()> {
        self.forward(layers, None, rows, x_in, false).map(|_| ())
    }

    /// Run `rows` embedded tokens and add their final residuals into the accumulator.
    pub fn sum_rows(&self, layers: &[Layer], rows: usize, x_in: &[f32]) -> Result<()> {
        self.forward(layers, None, rows, x_in, true).map(|_| ())
    }

    /// Read `n` floats of the accumulator.
    pub fn take_acc(&self, n: usize) -> Result<Vec<f32>> {
        ensure!(n <= self.c, "rwkv7: acc has {} values, asked {n}", self.c);
        let lock = dev::get().context("rwkv7: GPU not open")?;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.parts.get(self.part).context("rwkv7: GPU part gone")?;
        Ok(p.be.get::<f32>(&self.acc, 0, n)?)
    }
}
