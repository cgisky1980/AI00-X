use crate::asr::audio::{load_audio, resample};
use crate::asr::llama::{LlamaContext, LlamaModel, LlamaSampler};
use crate::asr::mtmd::MtmdContext;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct LlamaAsrEngine {
    model: Arc<LlamaModel>,
    context: LlamaContext,
    mtmd: MtmdContext,
    sampler: LlamaSampler,
    n_ctx: usize,
    id_im_end: i32,
}

impl LlamaAsrEngine {
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self, String> {
        let (llm_path, mmproj_path) = Self::resolve_model_paths(model_dir)?;

        log::info!(
            "[ASR] Loading llama model (mtmd): model={} mmproj={}",
            llm_path.display(),
            mmproj_path.display()
        );
        let model = Arc::new(LlamaModel::load(&llm_path, if use_gpu { 99 } else { 0 })?);

        let n_ctx = 4096;
        let context = LlamaContext::new(&model, n_ctx as u32, 4096, 0, -1)?;
        let sampler = LlamaSampler::new(model.n_vocab, 0.0, 0, 1.0, 0.0, 1.15, 0.0, 0.0, 64, 42);

        log::info!("[ASR] Loading mtmd audio projector...");
        let mtmd = MtmdContext::load(&mmproj_path, &model, use_gpu)?;
        if !mtmd.supports_audio() {
            return Err(format!(
                "mmproj does not support audio input: {}",
                mmproj_path.display()
            ));
        }
        if mtmd.sample_rate() != 16000 {
            log::warn!(
                "[ASR] mtmd expects {}Hz audio, pipeline feeds 16000Hz",
                mtmd.sample_rate()
            );
        }

        let id_im_end = Self::resolve_special_token(&model, &["<|im_end|>"])?;

        log::info!("[ASR] Engine loaded (mtmd, marker={})", mtmd.marker());
        Ok(Self {
            model,
            context,
            mtmd,
            sampler,
            n_ctx,
            id_im_end,
        })
    }

    /// Resolve the ASR model pair (text GGUF + mmproj GGUF) inside `model_dir`.
    ///
    /// Pick the ASR text model from known names instead of the first GGUF.
    fn resolve_model_paths(model_dir: &Path) -> Result<(PathBuf, PathBuf), String> {
        const TEXT_CANDIDATES: &[&str] = &[
            "Qwen3-ASR-0.6B-Q8_0.gguf",
            "Qwen3-ASR-0.6B-BF16.gguf",
            "Qwen3-ASR-1.7B-Q8_0.gguf",
        ];
        const MMPROJ_CANDIDATES: &[&str] = &[
            "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
            "mmproj-Qwen3-ASR-0.6B-BF16.gguf",
            "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
        ];

        let text = TEXT_CANDIDATES
            .iter()
            .map(|name| model_dir.join(name))
            .find(|path| path.is_file());
        let mmproj = MMPROJ_CANDIDATES
            .iter()
            .map(|name| model_dir.join(name))
            .find(|path| path.is_file());

        match (text, mmproj) {
            (Some(text), Some(mmproj)) => Ok((text, mmproj)),
            _ => Err(format!(
                "Qwen3-ASR mtmd model not found in {}: expected {} + {}",
                model_dir.display(),
                TEXT_CANDIDATES[0],
                MMPROJ_CANDIDATES[0]
            )),
        }
    }

    pub fn transcribe(
        &mut self,
        audio_path: &Path,
        language: Option<&str>,
    ) -> Result<String, String> {
        let (audio, sample_rate) = load_audio(audio_path)?;

        let audio_16k = if sample_rate != 16000 {
            resample(&audio, sample_rate, 16000)
        } else {
            audio
        };

        self.decode(&audio_16k, language)
    }

    pub fn decode(&mut self, audio_16k: &[f32], language: Option<&str>) -> Result<String, String> {
        {
            let sum_sq: f64 = audio_16k.iter().map(|s| (*s as f64) * (*s as f64)).sum();
            let rms = (sum_sq / audio_16k.len().max(1) as f64).sqrt();
            log::info!(
                "[ASR] decode: samples={} (~{}ms), rms={:.4}",
                audio_16k.len(),
                audio_16k.len() * 1000 / 16000,
                rms
            );
        }

        let prompt = self.build_prompt(language);
        let max_retries = 2;
        let base_temp = 0.0;
        let base_penalty = 1.15;
        let mut output = String::new();

        for attempt in 0..=max_retries {
            let temp = if attempt == 0 {
                0.0
            } else {
                0.2 + attempt as f32 * 0.2
            };
            let penalty = base_penalty + attempt as f32 * 0.1;
            self.sampler.set_temperature(temp);
            self.sampler.set_repeat_penalty(penalty);

            self.context.clear_kv_cache();
            let n_past =
                self.mtmd
                    .eval_prompt(&mut self.context, &prompt, audio_16k, self.n_ctx as i32)?;
            self.context.n_tokens.set(n_past);

            let (chunk, loop_detected) = self.generate_chunk()?;
            output = chunk;

            if !loop_detected {
                break;
            }

            log::warn!(
                "[ASR] Loop detected on attempt {}, retrying with temp={:.2}, penalty={:.2}",
                attempt,
                temp,
                penalty
            );
        }

        self.sampler.set_temperature(base_temp);
        self.sampler.set_repeat_penalty(base_penalty);

        Ok(self.dedup_repetitions(&output))
    }

    fn build_prompt(&self, language: Option<&str>) -> String {
        let mut prompt = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            self.mtmd.marker()
        );
        if let Some(lang) = language {
            prompt.push_str(&format!("language {}", lang));
        }
        prompt
    }

    fn generate_chunk(&mut self) -> Result<(String, bool), String> {
        let mut tokens = Vec::new();
        let mut last_token = -1;
        let mut repeat_count = 0;
        let mut loop_detected = false;

        for _i in 0..512 {
            let token =
                self.sampler
                    .sample_with_allow(&self.context, 0, None, None, None, Some(&tokens));

            if token == self.model.eos_token || token == self.id_im_end {
                break;
            }

            // Single-token rapid repeat detection
            if token == last_token {
                repeat_count += 1;
                if repeat_count > 5 {
                    let keep = tokens.len().saturating_sub(repeat_count);
                    tokens.truncate(keep);
                    loop_detected = true;
                    break;
                }
            } else {
                repeat_count = 0;
            }
            last_token = token;

            // Short-sequence loop detection (2-token or 3-token cycles)
            tokens.push(token);
            if let Some(truncate_at) = Self::detect_short_loop(&tokens) {
                tokens.truncate(truncate_at);
                loop_detected = true;
                break;
            }

            if self.context.decode_token(token).is_err() {
                break;
            }
        }

        let text = self.decode_tokens(&tokens);
        let cleaned = Self::clean_text(&text);
        Ok((cleaned, loop_detected))
    }

    fn detect_short_loop(tokens: &[i32]) -> Option<usize> {
        let n = tokens.len();
        if n < 6 {
            return None;
        }

        for period in [2, 3] {
            if n >= period * 3 {
                let last = &tokens[n - period * 3..];
                let pattern = &last[..period];
                let mut ok = true;
                for chunk in last.chunks(period) {
                    if chunk != pattern {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Some(n - period * 3);
                }
            }
        }
        None
    }

    pub fn decode_tokens(&self, tokens: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &token_id in tokens {
            if let Some(piece) = self.model.token_to_piece_bytes(token_id) {
                bytes.extend_from_slice(&piece);
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let text = text.replace("<|im_start|>", "");
        let text = text.replace("<|im_end|>", "");
        let text = text.replace("<|audio_start|>", "");
        let text = text.replace("<|audio_end|>", "");
        let text = text.replace("<|asr_text|>", "");

        text.trim().to_string()
    }

    fn resolve_special_token(model: &LlamaModel, candidates: &[&str]) -> Result<i32, String> {
        for &token in candidates {
            let tokens = model.tokenize(token, false, true);
            if tokens.len() == 1 {
                return Ok(tokens[0]);
            }
        }

        for token_id in 0..model.n_vocab as i32 {
            if let Some(text) = model.token_to_piece(token_id) {
                let trimmed = text.trim();
                for &candidate in candidates {
                    if trimmed == candidate {
                        return Ok(token_id);
                    }
                }
            }
        }

        Err(format!(
            "Special token not found in vocab: {:?}",
            candidates
        ))
    }

    fn clean_text(text: &str) -> String {
        let mut cleaned = text
            .replace("====解码有误，强制熔断====", "")
            .replace("<|im_start|>", "")
            .replace("<|im_end|>", "")
            .replace("<|audio_start|>", "")
            .replace("<|audio_end|>", "")
            .replace("<|asr_text|>", "")
            .replace("<asr_text>", "");

        let prefixes = [
            "system",
            "user",
            "assistant",
            "language Chinese",
            "language English",
            "You are a helpful assistant.",
        ];

        loop {
            let mut changed = false;
            let trimmed = cleaned.trim_start().to_string();
            for prefix in prefixes {
                if let Some(rest) = trimmed.strip_prefix(prefix) {
                    cleaned = rest.trim_start().to_string();
                    changed = true;
                    break;
                }
            }
            if !changed {
                cleaned = trimmed;
                break;
            }
        }

        cleaned.trim().to_string()
    }

    fn dedup_repetitions(&self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut result = chars.clone();

        for unit_len in (2..=4).rev() {
            let min_repeats = if unit_len >= 3 { 2 } else { 3 };
            result = Self::compress_repeats(&result, unit_len, min_repeats);
        }

        result = Self::compress_single_char_repeats(&result, 4);

        result.into_iter().collect()
    }

    fn compress_repeats(chars: &[char], unit_len: usize, min_repeats: usize) -> Vec<char> {
        if chars.len() < unit_len * min_repeats {
            return chars.to_vec();
        }
        let mut out = Vec::with_capacity(chars.len());
        let mut i = 0;
        while i < chars.len() {
            if i + unit_len * min_repeats <= chars.len() {
                let unit = &chars[i..i + unit_len];
                let mut repeats = 1;
                while i + repeats * unit_len + unit_len <= chars.len()
                    && &chars[i + repeats * unit_len..i + repeats * unit_len + unit_len] == unit
                {
                    repeats += 1;
                }
                if repeats >= min_repeats {
                    out.extend_from_slice(unit);
                    i += repeats * unit_len;
                    continue;
                }
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    }

    fn compress_single_char_repeats(chars: &[char], min_repeats: usize) -> Vec<char> {
        let mut out = Vec::with_capacity(chars.len());
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            let mut count = 1;
            while i + count < chars.len() && chars[i + count] == c {
                count += 1;
            }
            if count >= min_repeats {
                out.push(c);
            } else {
                out.extend(std::iter::repeat_n(c, count));
            }
            i += count;
        }
        out
    }
}

/// ASR engine facade: prefers the native pure-Rust `ai00-engine asr` sidecar and falls back to the old
/// llama.cpp/mtmd implementation when the engine executable or model is unavailable.
pub struct AsrEngine {
    backend: Backend,
}

enum Backend {
    Native(super::native::NativeAsr),
    Llama(Box<LlamaAsrEngine>),
}

impl AsrEngine {
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self, String> {
        match super::native::NativeAsr::load(model_dir, use_gpu) {
            Ok(n) => Ok(Self {
                backend: Backend::Native(n),
            }),
            Err(e) => {
                log::warn!("[ASR] native ai00-engine ASR unavailable ({e}); falling back to llama.cpp/mtmd");
                LlamaAsrEngine::load(model_dir, use_gpu).map(|l| Self {
                    backend: Backend::Llama(Box::new(l)),
                })
            }
        }
    }

    pub fn transcribe(
        &mut self,
        audio_path: &Path,
        language: Option<&str>,
    ) -> Result<String, String> {
        match &mut self.backend {
            Backend::Native(n) => {
                let (audio, sample_rate) = load_audio(audio_path)?;
                let audio_16k = if sample_rate != 16000 {
                    resample(&audio, sample_rate, 16000)
                } else {
                    audio
                };
                n.decode(&audio_16k, language)
            }
            Backend::Llama(l) => l.transcribe(audio_path, language),
        }
    }

    pub fn decode(&mut self, audio_16k: &[f32], language: Option<&str>) -> Result<String, String> {
        match &mut self.backend {
            Backend::Native(n) => n.decode(audio_16k, language),
            Backend::Llama(l) => l.decode(audio_16k, language),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compress_single_char_repeats() {
        let input: Vec<char> = "好好好好好".chars().collect();
        let result = LlamaAsrEngine::compress_single_char_repeats(&input, 4);
        assert_eq!(result.into_iter().collect::<String>(), "好");

        let input2: Vec<char> = "哈哈哈".chars().collect();
        let result2 = LlamaAsrEngine::compress_single_char_repeats(&input2, 4);
        assert_eq!(result2.into_iter().collect::<String>(), "哈哈哈");
    }

    #[test]
    fn test_compress_repeats() {
        let input: Vec<char> = "的是的是的是的是".chars().collect();
        let result = LlamaAsrEngine::compress_repeats(&input, 2, 3);
        assert_eq!(result.into_iter().collect::<String>(), "的是");

        let input2: Vec<char> = "你好你好你好".chars().collect();
        let result2 = LlamaAsrEngine::compress_repeats(&input2, 2, 3);
        assert_eq!(result2.into_iter().collect::<String>(), "你好");
    }

    #[test]
    fn test_detect_short_loop() {
        // Full sequence is a 3-token cycle: ABCABCABC -> truncate at 0
        let tokens = vec![1, 2, 3, 1, 2, 3, 1, 2, 3];
        assert_eq!(LlamaAsrEngine::detect_short_loop(&tokens), Some(0));

        // Prefix is non-loop, then ABABAB cycle -> truncate at 3
        let tokens2 = vec![0, 1, 2, 1, 2, 1, 2, 1, 2];
        assert_eq!(LlamaAsrEngine::detect_short_loop(&tokens2), Some(3));

        // No loop
        let tokens3 = vec![1, 2, 3, 4, 5];
        assert_eq!(LlamaAsrEngine::detect_short_loop(&tokens3), None);
    }
}
