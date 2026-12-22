//! Native audio models: Qwen3-ASR and Qwen3-TTS, without llama.cpp / mtmd.
//!
//! The audio side runs as its own `asr` / `tts` subcommand server (one model per process, like the desk side's
//! separate slots). The text halves reuse the normal CPU `Model` / GPU `GpuModel` forwards with embedding input.

pub mod asr;
pub mod code2wav;
pub mod http;
pub mod llm;
pub mod mel;
pub mod qwen3a;
pub mod tts;

use crate::gguf::Gguf;
use crate::weights::Tensor;
use anyhow::{Context, Result};

/// A GGUF tensor as a dense matrix (`cols` = dims[0], `rows` = dims[1..]).
pub(crate) fn tensor<'a>(g: &'a Gguf, name: &str) -> Result<Tensor<'a>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    let ty = crate::quant::GgmlType::from_u32(t.ty)?;
    let cols = t.dims.first().copied().unwrap_or(0) as usize;
    let rows = t.dims.iter().skip(1).product::<u64>() as usize;
    Ok(Tensor { ty, cols, rows, data: g.bytes(t), scale: 1.0 })
}

/// Fully dequantised tensor values in file order.
pub(crate) fn f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    Ok(tensor(g, name)?.to_f32())
}

/// `GELU(x) = x * Φ(x)` (the erf form, matching llama.cpp `ggml_gelu_erf`).
pub(crate) fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
    fn erf(x: f64) -> f64 {
        let s = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
        s * y
    }
    let x = x as f64;
    (0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// Layer norm over rows of `n` (`y = (x - mean)/sqrt(var + eps) * w + b`), returning a new buffer.
pub(crate) fn layer_norm_rows(x: &[f32], n: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (src, dst) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mean = src.iter().sum::<f32>() / n as f32;
        let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..n {
            dst[i] = (src[i] - mean) * inv * w[i] + b[i];
        }
    }
    out
}

/// `lm_head`-style dense multiplication `y[t][o] = row_o · x[t] + b[o]`, with the matrix read once per batch.
pub(crate) fn linear_batch(t: &Tensor, b: &[f32], x: &[f32], nt: usize) -> Vec<f32> {
    let mut y = vec![0f32; nt * t.rows];
    t.matmul_tiled(x, nt, &mut y);
    if !b.is_empty() {
        for row in y.chunks_exact_mut(t.rows) {
            for (o, &bi) in b.iter().enumerate() {
                row[o] += bi;
            }
        }
    }
    y
}
