//! Native Jev-Tiny audio front-end: Whisper log-mel -> conv encoder -> adaptor.
//!
//! Mirrors `qwen_audio_jev.hf.audio_jev` and `processing_jev` so the same
//! waveform produces the same [audio_tokens, 1024] embeddings as PyTorch.
//! CPU first; the caller decides when to enable the GPU text backbone.

use std::f32::consts::PI;
use std::sync::Arc;

use ndarray::{s, Array1, Array2, Array3, ArrayView2, Axis};
use rayon::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use safetensors::{Dtype, SafeTensors};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_MEL: usize = 128;
pub const WINDOW_FRAMES: usize = 6_000;
pub const ENCODER_DIM: usize = 1536;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const BLOCK_SIZE: usize = 4;
pub const RMS_EPS: f32 = 1e-6;
pub const TEXT_DIM: usize = 1024;
pub const DECISION_ROWS: usize = 75;

const CONV_KERNEL: usize = 3;

struct Layer {
    input_norm: Array1<f32>,
    post_norm: Array1<f32>,
    q: Array2<f32>, // [1536, 2048]
    k: Array2<f32>, // [1536, 1024]
    v: Array2<f32>, // [1536, 1024]
    o: Array2<f32>, // [2048, 1536]
    q_norm: Array1<f32>,
    k_norm: Array1<f32>,
    gate: Array2<f32>, // [1536, 4608]
    up: Array2<f32>,   // [1536, 4608]
    down: Array2<f32>, // [4608, 1536]
}

pub struct IntentHead {
    pub weight: Array2<f32>, // [5, 1024]
    pub bias: Array1<f32>,   // [5]
}

pub fn load_intent_head(path: &std::path::Path) -> Result<IntentHead, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("Failed to open Jev intent head {}: {}", path.display(), e))?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .map_err(|e| format!("Failed to mmap Jev intent head: {}", e))?;
    let tensors = SafeTensors::deserialize(&mmap)
        .map_err(|e| format!("Invalid Jev intent head safetensors: {}", e))?;
    Ok(IntentHead {
        weight: load_matrix(&tensors, "intent_head.weight", (5, TEXT_DIM))?,
        bias: load_vector(&tensors, "intent_head.bias", 5)?,
    })
}

pub struct AudioEncoding {
    pub embeddings: Vec<f32>,
    pub mel: Vec<f32>,
    pub mel_frames: usize,
}

pub struct AudioModel {
    conv1: Array2<f32>, // [384, 1280]
    conv1_b: Array1<f32>,
    conv2: Array2<f32>, // [3840, 1536]
    conv2_b: Array1<f32>,
    layers: Vec<Layer>,
    final_norm: Array1<f32>,
    adaptor1: Array2<f32>, // [6144, 2048]
    adaptor1_b: Array1<f32>,
    adaptor2: Array2<f32>, // [2048, 1024]
    adaptor2_b: Array1<f32>,
    mel_filters: Array2<f32>, // [128, 201]
    pub decision_bias: Array1<f32>,
    fft: Arc<dyn Fft<f32>>,
    rope_cos: Array2<f32>, // [max_pos, 64]
    rope_sin: Array2<f32>,
    threads: usize,
}

impl AudioModel {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open Jev audio weights {}: {}", path.display(), e))?;
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| format!("Failed to mmap Jev audio weights: {}", e))?;
        let tensors = SafeTensors::deserialize(&mmap)
            .map_err(|e| format!("Invalid Jev audio safetensors: {}", e))?;

        let conv1 = transpose(load_matrix_flat(&tensors, "conv1.weight", (1280, 128 * 3))?);
        let conv2 = transpose(load_matrix_flat(
            &tensors,
            "conv2.weight",
            (1536, 1280 * 3),
        )?);
        let mut layers = Vec::with_capacity(5);
        for index in 0..5 {
            let prefix = format!("layer.{}", index);
            layers.push(Layer {
                input_norm: load_vector(&tensors, &format!("{}.input_norm", prefix), ENCODER_DIM)?,
                post_norm: load_vector(&tensors, &format!("{}.post_norm", prefix), ENCODER_DIM)?,
                q: transpose(load_matrix(
                    &tensors,
                    &format!("{}.q", prefix),
                    (2048, ENCODER_DIM),
                )?),
                k: transpose(load_matrix(
                    &tensors,
                    &format!("{}.k", prefix),
                    (1024, ENCODER_DIM),
                )?),
                v: transpose(load_matrix(
                    &tensors,
                    &format!("{}.v", prefix),
                    (1024, ENCODER_DIM),
                )?),
                o: transpose(load_matrix(
                    &tensors,
                    &format!("{}.o", prefix),
                    (ENCODER_DIM, 2048),
                )?),
                q_norm: load_vector(&tensors, &format!("{}.q_norm", prefix), HEAD_DIM)?,
                k_norm: load_vector(&tensors, &format!("{}.k_norm", prefix), HEAD_DIM)?,
                gate: transpose(load_matrix(
                    &tensors,
                    &format!("{}.gate", prefix),
                    (4608, ENCODER_DIM),
                )?),
                up: transpose(load_matrix(
                    &tensors,
                    &format!("{}.up", prefix),
                    (4608, ENCODER_DIM),
                )?),
                down: transpose(load_matrix(
                    &tensors,
                    &format!("{}.down", prefix),
                    (ENCODER_DIM, 4608),
                )?),
            });
        }

        let mel_filters = load_matrix(&tensors, "mel_filters", (N_MEL, N_FFT / 2 + 1))?;
        let decision_bias = load_vector(&tensors, "decision_bias", DECISION_ROWS)?;
        let threads = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(4)
            .clamp(1, 8);

        // RoPE runs on conv output frames, not audio-token frames: two stride-2
        // convs turn 6000 mel frames into 1500 positions.
        let max_pos = WINDOW_FRAMES / 4 + 2;
        let (rope_cos, rope_sin) = rope_tables(max_pos, 1_000_000.0);

        Ok(Self {
            conv1,
            conv1_b: load_vector(&tensors, "conv1.bias", 1280)?,
            conv2,
            conv2_b: load_vector(&tensors, "conv2.bias", ENCODER_DIM)?,
            layers,
            final_norm: load_vector(&tensors, "final_norm", ENCODER_DIM)?,
            adaptor1: transpose(load_matrix(&tensors, "adaptor1.weight", (2048, 6144))?),
            adaptor1_b: load_vector(&tensors, "adaptor1.bias", 2048)?,
            adaptor2: transpose(load_matrix(&tensors, "adaptor2.weight", (TEXT_DIM, 2048))?),
            adaptor2_b: load_vector(&tensors, "adaptor2.bias", TEXT_DIM)?,
            mel_filters,
            decision_bias,
            fft: FftPlanner::<f32>::new().plan_fft_forward(N_FFT),
            rope_cos,
            rope_sin,
            threads,
        })
    }

    /// Encode 16 kHz mono samples into [audio_tokens, 1024] row-major embeddings.
    pub fn encode(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        Ok(self.encode_detailed(samples)?.embeddings)
    }

    /// Alignment entry: also returns the frame-major log-mel tensor.
    pub fn encode_detailed(&self, samples: &[f32]) -> Result<AudioEncoding, String> {
        if samples.len() < HOP * 2 {
            return Err("录音太短，无法进行语音意图判断".to_string());
        }
        let mel = self.log_mel(samples)?;
        let mel_frames = mel.nrows();
        let mel_data: Vec<f32> = mel.iter().copied().collect();
        let mut embeddings = Vec::new();
        let mut start = 0;
        while start < mel.nrows() {
            let end = (start + WINDOW_FRAMES).min(mel.nrows());
            let window = mel.slice(s![start..end, ..]);
            embeddings.extend(self.encode_window(&window.to_owned())?);
            start = end;
        }
        Ok(AudioEncoding {
            embeddings,
            mel: mel_data,
            mel_frames,
        })
    }

    fn log_mel(&self, samples: &[f32]) -> Result<Array2<f32>, String> {
        let pad = N_FFT / 2;
        let n = samples.len();
        let mut padded = vec![0.0f32; n + 2 * pad];
        for (i, value) in padded.iter_mut().take(pad).enumerate() {
            let src = pad - i;
            *value = if src < n { samples[src] } else { 0.0 };
        }
        padded[pad..pad + n].copy_from_slice(samples);
        for (i, value) in padded.iter_mut().skip(n + pad).take(pad).enumerate() {
            let src = n as isize - 2 - i as isize;
            *value = if src >= 0 { samples[src as usize] } else { 0.0 };
        }

        let frames = n / HOP;
        if frames == 0 {
            return Err("录音太短，无法提取音频特征".to_string());
        }
        let hann: Vec<f32> = (0..N_FFT)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos()))
            .collect();

        let spectra: Vec<[f32; N_MEL]> = (0..frames)
            .into_par_iter()
            .map(|frame| {
                let mut buffer: Vec<Complex<f32>> = (0..N_FFT)
                    .map(|k| Complex::new(padded[frame * HOP + k] * hann[k], 0.0))
                    .collect();
                self.fft.process(&mut buffer);
                let mut mel = [0.0f32; N_MEL];
                for (m, value) in mel.iter_mut().enumerate() {
                    let mut sum = 0.0f32;
                    for (k, bin) in buffer.iter().take(N_FFT / 2 + 1).enumerate() {
                        sum += self.mel_filters[[m, k]] * bin.norm_sqr();
                    }
                    *value = sum.max(1e-10).log10();
                }
                mel
            })
            .collect();

        let mut max = f32::NEG_INFINITY;
        for frame in &spectra {
            for value in frame {
                max = max.max(*value);
            }
        }
        let floor = max - 8.0;
        let mut output = Array2::zeros((frames, N_MEL));
        for (t, frame) in spectra.iter().enumerate() {
            for m in 0..N_MEL {
                output[[t, m]] = (frame[m].max(floor) + 4.0) / 4.0;
            }
        }
        Ok(output)
    }

    fn encode_window(&self, mel: &Array2<f32>) -> Result<Vec<f32>, String> {
        let x = self.conv1d(mel, &self.conv1, &self.conv1_b)?;
        let mut x = self.conv1d(&x, &self.conv2, &self.conv2_b)?;

        for layer in &self.layers {
            let norm = self.rms_norm(&x, &layer.input_norm);
            let q = self.matmul(&norm, &layer.q);
            let k = self.matmul(&norm, &layer.k);
            let v = self.matmul(&norm, &layer.v);
            let mut q = self.to_heads(&q, HEADS);
            let mut k = self.to_heads(&k, KV_HEADS);
            self.rms_norm_heads(&mut q, &layer.q_norm);
            self.rms_norm_heads(&mut k, &layer.k_norm);
            self.apply_rope(&mut q);
            self.apply_rope(&mut k);

            let time = x.nrows();
            let attention = self.attention(&q, &k, &v, time);
            let projected = self.matmul(&attention, &layer.o);
            x = &x + &projected;

            let norm = self.rms_norm(&x, &layer.post_norm);
            let gate = self.matmul(&norm, &layer.gate);
            let up = self.matmul(&norm, &layer.up);
            let mut activated = Array2::zeros(gate.raw_dim());
            for ((value, gate), up) in activated.iter_mut().zip(gate.iter()).zip(up.iter()) {
                *value = silu(*gate) * *up;
            }
            let down = self.matmul(&activated, &layer.down);
            x = &x + &down;
        }

        let x = self.rms_norm(&x, &self.final_norm);
        let time = x.nrows();
        let chunks = time.div_ceil(4);
        let mut packed = Array2::zeros((chunks, ENCODER_DIM * 4));
        for chunk in 0..chunks {
            for frame in 0..4 {
                let source = chunk * 4 + frame;
                if source < time {
                    for dim in 0..ENCODER_DIM {
                        packed[[chunk, frame * ENCODER_DIM + dim]] = x[[source, dim]];
                    }
                }
            }
        }
        let hidden = relu(self.linear(&packed, &self.adaptor1, &self.adaptor1_b));
        let adapted = self.linear(&hidden, &self.adaptor2, &self.adaptor2_b);
        Ok(adapted.into_raw_vec_and_offset().0)
    }

    fn conv1d(
        &self,
        x: &Array2<f32>,
        weight: &Array2<f32>,
        bias: &Array1<f32>,
    ) -> Result<Array2<f32>, String> {
        let time = x.nrows();
        let input = x.ncols();
        let output = bias.len();
        let out_time = (time + 2 - CONV_KERNEL) / 2 + 1;
        let mut patches = Array2::zeros((input * CONV_KERNEL, out_time));
        for channel in 0..input {
            for tap in 0..CONV_KERNEL {
                let row = channel * CONV_KERNEL + tap;
                for out in 0..out_time {
                    let source = out * 2 + tap;
                    if source >= 1 && source - 1 < time {
                        patches[[row, out]] = x[[source - 1, channel]];
                    }
                }
            }
        }
        if weight.nrows() != input * CONV_KERNEL || weight.ncols() != output {
            return Err("Jev audio conv weight shape mismatch".to_string());
        }
        let mut result = self.matmul(&patches.t().to_owned(), weight);
        for mut row in result.rows_mut() {
            for (index, value) in row.iter_mut().enumerate() {
                *value = gelu(*value + bias[index]);
            }
        }
        Ok(result)
    }

    fn rms_norm(&self, x: &Array2<f32>, weight: &Array1<f32>) -> Array2<f32> {
        let mut output = x.to_owned();
        for mut row in output.rows_mut() {
            let mean = row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32;
            let scale = 1.0 / (mean + RMS_EPS).sqrt();
            for (index, value) in row.iter_mut().enumerate() {
                *value = *value * scale * weight[index];
            }
        }
        output
    }

    fn rms_norm_heads(&self, x: &mut Array3<f32>, weight: &Array1<f32>) {
        let time = x.shape()[0];
        let heads = x.shape()[1];
        for t in 0..time {
            for head in 0..heads {
                let mut row = x.slice_mut(s![t, head, ..]);
                let mean = row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32;
                let scale = 1.0 / (mean + RMS_EPS).sqrt();
                for (index, value) in row.iter_mut().enumerate() {
                    *value = *value * scale * weight[index];
                }
            }
        }
    }

    fn apply_rope(&self, x: &mut Array3<f32>) {
        let time = x.shape()[0];
        let heads = x.shape()[1];
        let half = HEAD_DIM / 2;
        for t in 0..time {
            for head in 0..heads {
                for i in 0..half {
                    let cos = self.rope_cos[[t, i]];
                    let sin = self.rope_sin[[t, i]];
                    let a = x[[t, head, i]];
                    let b = x[[t, head, i + half]];
                    x[[t, head, i]] = a * cos - b * sin;
                    x[[t, head, i + half]] = b * cos + a * sin;
                }
            }
        }
    }

    fn attention(
        &self,
        q: &Array3<f32>,
        k: &Array3<f32>,
        v: &Array2<f32>,
        time: usize,
    ) -> Array2<f32> {
        let kv_stride = q.shape()[1] / k.shape()[1];
        let outputs: Vec<Vec<f32>> = (0..HEADS)
            .into_par_iter()
            .map(|head| {
                let kv_head = head / kv_stride;
                let mut out = vec![0.0f32; time * HEAD_DIM];
                for t in 0..time {
                    let end = (((t / BLOCK_SIZE) + 1) * BLOCK_SIZE).min(time);
                    let qv: Vec<f32> = (0..HEAD_DIM).map(|d| q[[t, head, d]]).collect();
                    let mut scores = vec![0.0f32; end];
                    let mut max = f32::NEG_INFINITY;
                    for j in 0..end {
                        let mut dot = 0.0f32;
                        for d in 0..HEAD_DIM {
                            dot += qv[d] * k[[j, kv_head, d]];
                        }
                        let score = dot * (1.0 / (HEAD_DIM as f32).sqrt());
                        scores[j] = score;
                        max = max.max(score);
                    }
                    let mut sum = 0.0f32;
                    for score in &mut scores {
                        *score = (*score - max).exp();
                        sum += *score;
                    }
                    for j in 0..end {
                        let weight = scores[j] / sum;
                        for d in 0..HEAD_DIM {
                            out[t * HEAD_DIM + d] += weight * v[[j, kv_head * HEAD_DIM + d]];
                        }
                    }
                }
                out
            })
            .collect();

        let mut output = Array2::zeros((time, HEADS * HEAD_DIM));
        for (head, values) in outputs.iter().enumerate() {
            for t in 0..time {
                for d in 0..HEAD_DIM {
                    output[[t, head * HEAD_DIM + d]] = values[t * HEAD_DIM + d];
                }
            }
        }
        output
    }

    fn to_heads(&self, values: &Array2<f32>, heads: usize) -> Array3<f32> {
        let time = values.nrows();
        let data: Vec<f32> = values.iter().copied().collect();
        Array3::from_shape_vec((time, heads, HEAD_DIM), data).expect("head reshape")
    }

    fn matmul(&self, x: &Array2<f32>, weight: &Array2<f32>) -> Array2<f32> {
        matmul_parallel(&x.view(), weight, self.threads)
    }

    fn linear(&self, x: &Array2<f32>, weight: &Array2<f32>, bias: &Array1<f32>) -> Array2<f32> {
        let mut output = self.matmul(x, weight);
        for mut row in output.rows_mut() {
            for (index, value) in row.iter_mut().enumerate() {
                *value += bias[index];
            }
        }
        output
    }
}

fn matmul_parallel(x: &ArrayView2<f32>, weight: &Array2<f32>, threads: usize) -> Array2<f32> {
    let rows = x.nrows();
    if rows < 64 || threads <= 1 {
        return x.dot(weight);
    }
    let chunk = rows.div_ceil(threads);
    let chunks = rows.div_ceil(chunk);
    let parts: Vec<Array2<f32>> = (0..chunks)
        .into_par_iter()
        .map(|index| {
            let start = index * chunk;
            let end = (start + chunk).min(rows);
            let view = x.slice(s![start..end, ..]);
            let mut output = Array2::zeros((end - start, weight.ncols()));
            ndarray::linalg::general_mat_mul(1.0, &view, weight, 0.0, &mut output);
            output
        })
        .collect();
    let views: Vec<ArrayView2<f32>> = parts.iter().map(|part| part.view()).collect();
    ndarray::concatenate(Axis(0), &views).expect("matmul chunk concatenate")
}

fn rope_tables(max_pos: usize, theta: f32) -> (Array2<f32>, Array2<f32>) {
    let half = HEAD_DIM / 2;
    let mut cos = Array2::zeros((max_pos, half));
    let mut sin = Array2::zeros((max_pos, half));
    let inv_freq: Vec<f32> = (0..half)
        .map(|index| 1.0 / theta.powf((2 * index) as f32 / HEAD_DIM as f32))
        .collect();
    for pos in 0..max_pos {
        for index in 0..half {
            let angle = pos as f32 * inv_freq[index];
            cos[[pos, index]] = angle.cos();
            sin[[pos, index]] = angle.sin();
        }
    }
    (cos, sin)
}

pub(super) fn load_matrix(
    tensors: &SafeTensors<'_>,
    name: &str,
    shape: (usize, usize),
) -> Result<Array2<f32>, String> {
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("Jev audio tensor '{}': {}", name, e))?;
    if view.dtype() != Dtype::F32 {
        return Err(format!("Jev audio tensor '{}' must be F32", name));
    }
    if view.shape() != [shape.0, shape.1].as_slice() {
        return Err(format!(
            "Jev audio tensor '{}' shape {:?}, expected {:?}",
            name,
            view.shape(),
            [shape.0, shape.1]
        ));
    }
    let values = f32_values(view.data());
    Array2::from_shape_vec(shape, values)
        .map_err(|e| format!("Jev audio tensor '{}' reshape: {}", name, e))
}

fn load_matrix_flat(
    tensors: &SafeTensors<'_>,
    name: &str,
    shape: (usize, usize),
) -> Result<Array2<f32>, String> {
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("Jev audio tensor '{}': {}", name, e))?;
    if view.dtype() != Dtype::F32 {
        return Err(format!("Jev audio tensor '{}' must be F32", name));
    }
    if view.shape().iter().product::<usize>() != shape.0 * shape.1 {
        return Err(format!(
            "Jev audio tensor '{}' shape {:?}, expected {}x{}",
            name,
            view.shape(),
            shape.0,
            shape.1
        ));
    }
    Array2::from_shape_vec(shape, f32_values(view.data()))
        .map_err(|e| format!("Jev audio tensor '{}' reshape: {}", name, e))
}

pub(super) fn load_vector(tensors: &SafeTensors<'_>, name: &str, len: usize) -> Result<Array1<f32>, String> {
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("Jev audio tensor '{}': {}", name, e))?;
    if view.dtype() != Dtype::F32 {
        return Err(format!("Jev audio tensor '{}' must be F32", name));
    }
    if view.shape() != [len].as_slice() {
        return Err(format!(
            "Jev audio tensor '{}' shape {:?}, expected [{}]",
            name,
            view.shape(),
            len
        ));
    }
    Ok(Array1::from_vec(f32_values(view.data())))
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn transpose(matrix: Array2<f32>) -> Array2<f32> {
    matrix.t().to_owned()
}

fn relu(mut values: Array2<f32>) -> Array2<f32> {
    for value in values.iter_mut() {
        *value = value.max(0.0);
    }
    values
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + erf(value * std::f32::consts::FRAC_1_SQRT_2))
}

/// Abramowitz-Stegun 7.1.26, max absolute error ~1.5e-7.
fn erf(x: f32) -> f32 {
    let sign = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    sign * y
}
