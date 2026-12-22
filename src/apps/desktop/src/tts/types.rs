//! Shared TTS data types and text normalization.

use super::voice_file::VoiceFile;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// 限制重复字符的最大次数
const MAX_CHAR_REPEAT: usize = 3;

fn is_speak_punctuation(ch: char) -> bool {
    matches!(
        ch,
        ',' | '.'
            | '!'
            | '?'
            | ';'
            | ':'
            | '~'
            | '-'
            | '，'
            | '。'
            | '！'
            | '？'
            | '、'
            | '；'
            | '：'
            | '…'
            | '～'
    )
}

fn is_filler_interjection(ch: char) -> bool {
    matches!(
        ch,
        '嗯' | '呃' | '啊' | '哦' | '唔' | '额' | '诶' | '哎' | '喔' | '噢' | '哼'
    )
}

fn is_cjk_char(ch: char) -> bool {
    matches!(ch, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}')
}

/// 文本预处理：
/// - 去掉零宽字符/控制字符，空白归一
/// - 省略号（`...` / `……`）变逗号，连续相同标点折叠为一个
/// - 去掉「嗯，xxxx」这类单字语气词分句 / 开头单字后的标点（避免本地 TTS 开头卡顿）
/// - 限制重复字符次数，并处理单字+中文标点的情况
pub(crate) fn normalize_text(text: &str) -> String {
    // 1. 清理不可见字符并合并空白
    let mut cleaned = String::with_capacity(text.len());
    let mut last_space = false;
    for ch in text.chars() {
        if matches!(
            ch,
            '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}' | '\u{FEFF}'
        ) {
            continue;
        }
        if ch.is_whitespace() {
            if !last_space {
                cleaned.push(' ');
            }
            last_space = true;
            continue;
        }
        if ch.is_control() {
            continue;
        }
        last_space = false;
        cleaned.push(ch);
    }
    let cleaned = cleaned.trim();

    // 2. 标点归一：省略号转停顿，连续相同标点折叠
    let chars: Vec<char> = cleaned.chars().collect();
    let mut punct_norm = String::with_capacity(cleaned.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '.' || ch == '…' {
            let mut j = i;
            while j < chars.len() && (chars[j] == '.' || chars[j] == '…') {
                j += 1;
            }
            if j - i >= 2 {
                punct_norm.push('，');
                i = j;
                continue;
            }
        }
        if is_speak_punctuation(ch) {
            let mut j = i + 1;
            while j < chars.len() && chars[j] == ch {
                j += 1;
            }
            punct_norm.push(ch);
            i = j;
            continue;
        }
        punct_norm.push(ch);
        i += 1;
    }

    // 2.5 单字+标点兜底：
    // 「嗯，xxxx」这类单字语气词分句会让本地 TTS 从一开始就卡顿/读错：
    // 边界处的单字语气词连同标点整段去掉；开头其他单字（如「好，走吧」）去掉标点与后文连读。
    let punct_chars: Vec<char> = punct_norm.chars().collect();
    let mut filtered: Vec<char> = Vec::with_capacity(punct_chars.len());
    let mut idx = 0;
    while idx < punct_chars.len() {
        let ch = punct_chars[idx];
        let at_boundary = idx == 0
            || punct_chars[idx - 1].is_whitespace()
            || is_speak_punctuation(punct_chars[idx - 1]);
        if at_boundary && is_filler_interjection(ch) {
            let mut j = idx + 1;
            while j < punct_chars.len() && punct_chars[j].is_whitespace() {
                j += 1;
            }
            if j < punct_chars.len() && is_speak_punctuation(punct_chars[j]) {
                idx = j + 1;
                while idx < punct_chars.len() && punct_chars[idx].is_whitespace() {
                    idx += 1;
                }
                continue;
            }
        }
        filtered.push(ch);
        idx += 1;
    }
    if filtered.is_empty() {
        // 整句只有「嗯。」之类：退化为去掉标点的单字，避免变成空文本
        filtered = punct_chars
            .iter()
            .copied()
            .filter(|c| !is_speak_punctuation(*c) && !c.is_whitespace())
            .collect();
    } else if filtered.len() >= 2 && is_cjk_char(filtered[0]) && is_speak_punctuation(filtered[1]) {
        filtered.remove(1);
    }
    let punct_norm: String = filtered.into_iter().collect();

    // 3. 限制重复字符次数，并处理单字+标点
    let mut result = String::new();
    let mut prev_char: Option<char> = None;
    let mut repeat_count: usize = 0;

    // 中文标点符号
    let punctuation_chars: Vec<char> = vec!['，', '。', '！', '？', '、', '；', '：', '…', '～'];

    for ch in punct_norm.chars() {
        if Some(ch) == prev_char {
            repeat_count += 1;
            if repeat_count <= MAX_CHAR_REPEAT {
                result.push(ch);
            }
            // 超过重复次数限制，跳过该字符
        } else {
            // 检查是否是"单字+标点"的情况
            // 如果当前字符是标点，且结果中只有一个非标点字符，则跳过标点
            if punctuation_chars.contains(&ch) {
                // 统计结果中非标点字符的数量
                let non_punct_count = result
                    .chars()
                    .filter(|c| !punctuation_chars.contains(c) && !c.is_whitespace())
                    .count();
                if non_punct_count <= 1 {
                    // 单字+标点，跳过这个标点
                    continue;
                }
            }

            prev_char = Some(ch);
            repeat_count = 1;
            result.push(ch);
        }
    }
    result.trim().to_string()
}

pub struct AudioSample {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl AudioSample {
    pub fn load_wav(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
        let spec = reader.spec();
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.unwrap_or(0) as f32 / 32768.0)
            .collect();

        Ok(Self {
            samples,
            sample_rate: spec.sample_rate,
            channels: spec.channels,
        })
    }

    pub fn save_wav(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let spec = hound::WavSpec {
            channels: self.channels,
            sample_rate: self.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;

        for &sample in &self.samples {
            let amp = (sample * 32767.0).clamp(-32768.0, 32767.0) as i16;
            writer.write_sample(amp).map_err(|e| e.to_string())?;
        }
        writer.finalize().map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Sampler configuration for TTS generation
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// Temperature for sampling (higher = more random, 0.0 = greedy)
    pub temperature: f32,
    /// Top-K sampling (0 = disabled)
    pub top_k: i32,
    /// Top-P (nucleus) sampling (1.0 = disabled)
    pub top_p: f32,
    /// Min-P sampling threshold (0.0 = disabled)
    pub min_p: f32,
    /// Repeat penalty (1.0 = disabled)
    pub repeat_penalty: f32,
    /// Frequency penalty (0.0 = disabled)
    pub frequency_penalty: f32,
    /// Presence penalty (0.0 = disabled)
    pub presence_penalty: f32,
    /// Number of recent tokens to consider for penalties
    pub penalty_last_n: usize,
    /// Random seed for Talker (None = use speaker embedding hash)
    pub seed: Option<u64>,
    /// Random seed for Predictor (None = use same as seed)
    pub sub_seed: Option<u64>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.9, // 与原版一致
            top_k: 50,
            top_p: 1.0, // 与原版一致（禁用）
            min_p: 0.0,
            repeat_penalty: 1.05,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_last_n: 128,
            seed: None,
            sub_seed: None,
        }
    }
}

impl SamplerConfig {
    pub fn new(temperature: f32, top_k: i32, top_p: f32, seed: Option<u64>) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            repeat_penalty: 1.05,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_last_n: 128,
            seed,
            sub_seed: None,
        }
    }

    pub fn with_penalties(
        mut self,
        min_p: f32,
        repeat_penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
        penalty_last_n: usize,
    ) -> Self {
        self.min_p = min_p;
        self.repeat_penalty = repeat_penalty;
        self.frequency_penalty = frequency_penalty;
        self.presence_penalty = presence_penalty;
        self.penalty_last_n = penalty_last_n;
        self
    }
}

/// Structured speaker info for API responses
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeakerInfo {
    pub id: String,
    pub name: Option<String>,
    pub gender: Option<String>,
    pub age: Option<String>,
    pub description: Option<String>,
}

/// 扫描 preset_speakers 目录，只读取音色元数据，不加载 TTS 模型。
/// 目录结构与 `TtsEngine::load_speakers` 一致：flat `*.json` 或 `{gender}/*.json`。
pub fn scan_preset_speakers(dir: impl AsRef<Path>) -> Vec<SpeakerInfo> {
    let dir = dir.as_ref();
    let mut list = Vec::new();

    let Ok(entries) = std::fs::read_dir(dir) else {
        return list;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let dir_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");
            let Ok(sub_entries) = std::fs::read_dir(&path) else {
                continue;
            };
            for sub_entry in sub_entries.flatten() {
                let sub_path = sub_entry.path();
                if sub_path.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                let Ok(voice) = VoiceFile::load(&sub_path) else {
                    continue;
                };
                let stem = sub_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown");
                list.push(SpeakerInfo {
                    id: format!("{}/{}", dir_name, stem),
                    name: voice.name,
                    gender: voice.gender,
                    age: voice.age,
                    description: voice.description,
                });
            }
        } else if path.extension().and_then(|s| s.to_str()) == Some("json") {
            if let Ok(voice) = VoiceFile::load(&path) {
                let id = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                list.push(SpeakerInfo {
                    id,
                    name: voice.name,
                    gender: voice.gender,
                    age: voice.age,
                    description: voice.description,
                });
            }
        }
    }
    list.sort_by(|a, b| a.id.cmp(&b.id));
    list
}
