//! WhisperFeatureExtractor-compatible log-mel front end for Qwen3-ASR (`mtmd_audio_preprocessor_qwen3a`):
//! reflection pad 200, Hann 400 / hop 160, 128 Slaney mel banks, log10 with the Whisper `(max-8)` floor and
//! `(x + 4) / 4` scaling, split into 800-frame inference windows.

/// One inference window: `n_mel` rows of `n_frames` values, mel-major (`mel * n_frames + frame`).
pub struct MelWindow {
    pub n_frames: usize,
    pub data: Vec<f32>,
}

const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MEL: usize = 128;
const WINDOW_FRAMES: usize = 800;

fn hann(len: usize) -> Vec<f32> {
    (0..len).map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / len as f32).cos())).collect()
}

/// Slaney mel filterbank `[N_MEL][N_FFT/2 + 1]`, fmin = 0, fmax = sr/2, area-normalised.
fn mel_filterbank() -> Vec<f32> {
    let hz_to_mel = |f: f64| -> f64 {
        if f < 1000.0 {
            f * 3.0 / 200.0
        } else {
            15.0 + (f / 1000.0).ln() / (6.4_f64.ln() / 27.0)
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        if m < 15.0 {
            m * 200.0 / 3.0
        } else {
            1000.0 * ((m - 15.0) * (6.4_f64.ln() / 27.0)).exp()
        }
    };
    let (m_lo, m_hi) = (hz_to_mel(0.0), hz_to_mel(0.5 * SAMPLE_RATE as f64));
    let mut hz = vec![0f64; N_MEL + 2];
    for (i, h) in hz.iter_mut().enumerate() {
        *h = mel_to_hz(m_lo + (m_hi - m_lo) * i as f64 / (N_MEL + 1) as f64);
    }
    let n_bins = N_FFT / 2 + 1;
    let step = SAMPLE_RATE as f64 / N_FFT as f64;
    let mut out = vec![0f32; N_MEL * n_bins];
    for m in 0..N_MEL {
        let (f_left, f_center, f_right) = (hz[m], hz[m + 1], hz[m + 2]);
        let denom_l = (f_center - f_left).max(1e-30);
        let denom_r = (f_right - f_center).max(1e-30);
        let enorm = 2.0 / (f_right - f_left).max(1e-30);
        for k in 0..n_bins {
            let f = k as f64 * step;
            let w = if f >= f_left && f <= f_center {
                (f - f_left) / denom_l
            } else if f > f_center && f <= f_right {
                (f_right - f) / denom_r
            } else {
                0.0
            };
            out[m * n_bins + k] = (w * enorm) as f32;
        }
    }
    out
}

/// One frame's power spectrum `[N_FFT/2 + 1]` of a Hann-windowed 400-sample frame (direct DFT on precomputed
/// cos/sin tables: 80k multiply-adds per frame, enough for speech lengths).
fn power_spectrum(frame: &[f32], cos_tab: &[f32], sin_tab: &[f32]) -> [f32; N_FFT / 2 + 1] {
    let mut out = [0f32; N_FFT / 2 + 1];
    for (k, o) in out.iter_mut().enumerate() {
        // exp(-i 2pi k j / N): cos - i sin
        let (mut re, mut im) = (0f32, 0f32);
        for (j, &v) in frame.iter().enumerate() {
            let idx = (j * k) % N_FFT;
            re += v * cos_tab[idx];
            im -= v * sin_tab[idx];
        }
        *o = re * re + im * im;
    }
    out
}

/// Raw log-mel of a 16 kHz mono clip (no window splitting).
fn log_mel(samples: &[f32]) -> Vec<f32> {
    let n = samples.len();
    let pad = N_FFT / 2;
    let mut padded = vec![0f32; n + 2 * pad];
    for (i, v) in padded[..pad].iter_mut().enumerate() {
        let src = pad - i;
        *v = if src < n { samples[src] } else { 0.0 };
    }
    padded[pad..pad + n].copy_from_slice(samples);
    for (i, v) in padded[n + pad..n + 2 * pad].iter_mut().enumerate() {
        let src = n as isize - 2 - i as isize;
        *v = if src >= 0 { samples[src as usize] } else { 0.0 };
    }
    let n_eff = (n / HOP).max(1);
    let hann = hann(N_FFT);
    let cos_tab: Vec<f32> = (0..N_FFT).map(|i| (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
    let sin_tab: Vec<f32> = (0..N_FFT).map(|i| (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).sin()).collect();
    let bank = mel_filterbank();
    let n_bins = N_FFT / 2 + 1;
    let mut mel = vec![0f32; N_MEL * n_eff];
    for t in 0..n_eff {
        let mut frame = [0f32; N_FFT];
        for j in 0..N_FFT {
            frame[j] = hann[j] * padded[t * HOP + j];
        }
        let pow = power_spectrum(&frame, &cos_tab, &sin_tab);
        for m in 0..N_MEL {
            let mut sum = 0f64;
            let f = &bank[m * n_bins..(m + 1) * n_bins];
            for k in 0..n_bins {
                sum += pow[k] as f64 * f[k] as f64;
            }
            mel[m * n_eff + t] = (sum.max(1e-10)).log10() as f32;
        }
    }
    // Whisper normalisation over the kept frames.
    let mut mmax = f32::NEG_INFINITY;
    for &v in &mel {
        mmax = mmax.max(v);
    }
    let mmax = mmax - 8.0;
    for v in mel.iter_mut() {
        *v = (v.max(mmax) + 4.0) / 4.0;
    }
    mel
}

/// qwen3a preprocessor: returns the `800`-frame windows of a 16 kHz mono clip.
pub fn qwen3a_windows(samples: &[f32]) -> Vec<MelWindow> {
    if samples.is_empty() {
        return Vec::new();
    }
    let n_eff = (samples.len() / HOP).max(1);
    let mel = log_mel(samples);
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < n_eff {
        let frames = WINDOW_FRAMES.min(n_eff - off);
        let mut data = vec![0f32; N_MEL * frames];
        for m in 0..N_MEL {
            let src = &mel[m * n_eff + off..m * n_eff + off + frames];
            data[m * frames..(m + 1) * frames].copy_from_slice(src);
        }
        out.push(MelWindow { n_frames: frames, data });
        off += frames;
    }
    out
}

/// Tables for the GPU log-mel (`asr_mel_forward`): DFT cos/sin (400), Hann window (400) and the Slaney mel bank (`128 * 201`).
pub(crate) fn gpu_mel_tables() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let cos_tab: Vec<f32> = (0..N_FFT).map(|i| (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
    let sin_tab: Vec<f32> = (0..N_FFT).map(|i| (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).sin()).collect();
    (cos_tab, sin_tab, hann(N_FFT), mel_filterbank())
}

/// Total LLM audio tokens for a clip of `n_samples` 16 kHz samples, without computing mel on the host.
pub fn qwen3a_audio_tokens(n_samples: usize) -> usize {
    if n_samples == 0 { return 0; }
    let n_eff = (n_samples / HOP).max(1);
    let per = |frames: usize| qwen3a_tokens_for_frames(frames).min(frames.div_ceil(100) * 13);
    let full = n_eff / WINDOW_FRAMES;
    let tail = n_eff % WINDOW_FRAMES;
    full * per(WINDOW_FRAMES) + if tail > 0 { per(tail) } else { 0 }
}

/// Number of LLM audio tokens a window of `frames` mel frames produces (`qwen3a_tokens_for_frames`).
pub fn qwen3a_tokens_for_frames(frames: usize) -> usize {
    const CHUNK: usize = 100;
    const PER_CHUNK: usize = 13;
    let full = frames / CHUNK;
    let tail = frames % CHUNK;
    let t = if tail == 0 {
        0
    } else {
        let a = tail.div_ceil(2);
        let b = a.div_ceil(2);
        b.div_ceil(2)
    };
    full * PER_CHUNK + t
}
