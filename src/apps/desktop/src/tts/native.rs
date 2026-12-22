//! Native TTS via the `ai00-engine tts` sidecar, with the old llama.cpp/mtmd implementation as fallback.
//! Keeps the public `TtsEngine` API used by `model_init` / `tts_queue`.

use super::engine::{normalize_text, AudioSample, LlamaTtsEngine, SamplerConfig, SpeakerInfo};
use super::voice_file::VoiceFile;
use serde_json::json;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct NativeTts {
    child: Child,
    port: u16,
}

fn pick_port() -> Result<u16, String> {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("cannot bind a local port: {e}"))?
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| format!("local_addr: {e}"))
}

fn health(port: u16) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().unwrap(),
        Duration::from_millis(500),
    ) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let req =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::new();
    if s.read_to_end(&mut buf).is_err() {
        return false;
    }
    buf.windows(2).any(|w| w == b"ok")
}

fn parse_pcm(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

impl NativeTts {
    fn start(model_dir: &Path, quant: &str, gpu: bool) -> Result<Self, String> {
        let exe = crate::llama_server_manager::find_engine_exe()
            .ok_or_else(|| "ai00-engine executable not found".to_string())?;
        let port = pick_port()?;
        let quant_dir = match quant {
            "q4km" => "q4_k_m",
            "q5km" => "q5_k_m",
            other => other,
        };
        log::info!(
            "[TTS] starting native ai00-engine: {} tts --model-dir {} --quant {} (gpu={})",
            exe.display(),
            model_dir.display(),
            quant_dir,
            gpu
        );
        let mut cmd = Command::new(&exe);
        cmd.arg("tts")
            .arg("--model-dir")
            .arg(model_dir)
            .arg("--quant")
            .arg(quant_dir)
            .arg("--addr")
            .arg(format!("127.0.0.1:{port}"));
        if gpu {
            cmd.arg("--gpu");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn ai00-engine tts: {e}"))?;
        let deadline = Instant::now() + Duration::from_secs(240);
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("ai00-engine tts exited early: {status}"));
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err("ai00-engine tts not ready after 240s".to_string());
            }
            if health(port) {
                log::info!("[TTS] native engine ready on 127.0.0.1:{port}");
                return Ok(Self { child, port });
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    }

    /// POST `/v1/tts`; when `stream` is true the chunked response is parsed incrementally and every f32 chunk is
    /// forwarded to `on_chunk`. Returns the concatenated samples.
    fn synthesize(
        &mut self,
        req: &serde_json::Value,
        stream: bool,
        mut on_chunk: Option<&mut dyn FnMut(Vec<f32>)>,
    ) -> Result<Vec<f32>, String> {
        let body = req.to_string();
        let mut stream_sock = TcpStream::connect_timeout(
            &format!("127.0.0.1:{}", self.port).parse().unwrap(),
            Duration::from_secs(3),
        )
        .map_err(|e| format!("connect TTS engine: {e}"))?;
        let _ = stream_sock.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = stream_sock.set_read_timeout(None);
        let head = format!(
            "POST /v1/tts HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            body.len()
        );
        stream_sock
            .write_all(head.as_bytes())
            .map_err(|e| format!("TTS request write: {e}"))?;
        stream_sock
            .write_all(body.as_bytes())
            .map_err(|e| format!("TTS request body: {e}"))?;
        stream_sock.flush().ok();
        let mut reader = BufReader::new(stream_sock);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .map_err(|e| format!("TTS response read: {e}"))?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let mut chunked = false;
        loop {
            let mut line = String::new();
            if reader
                .read_line(&mut line)
                .map_err(|e| format!("TTS headers: {e}"))?
                == 0
            {
                break;
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                break;
            }
            if l.to_ascii_lowercase().starts_with("transfer-encoding:")
                && l.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
        if status != 200 {
            let mut rest = Vec::new();
            let _ = reader.read_to_end(&mut rest);
            let msg = serde_json::from_slice::<serde_json::Value>(&rest)
                .ok()
                .and_then(|v| v["error"].as_str().map(str::to_string))
                .unwrap_or_else(|| String::from_utf8_lossy(&rest).into_owned());
            return Err(format!("TTS engine error {status}: {msg}"));
        }
        let mut full: Vec<f32> = Vec::new();
        if stream && chunked {
            loop {
                let mut line = String::new();
                let n = reader
                    .read_line(&mut line)
                    .map_err(|e| format!("TTS chunk header: {e}"))?;
                if n == 0 {
                    break;
                }
                let hex = line.trim();
                if hex.is_empty() {
                    continue;
                }
                let size = usize::from_str_radix(hex, 16)
                    .map_err(|_| format!("bad chunk size {hex:?}"))?;
                if size == 0 {
                    let mut tail = [0u8; 2];
                    let _ = reader.read_exact(&mut tail);
                    break;
                }
                let mut buf = vec![0u8; size];
                reader
                    .read_exact(&mut buf)
                    .map_err(|e| format!("TTS chunk body: {e}"))?;
                let mut crlf = [0u8; 2];
                let _ = reader.read_exact(&mut crlf);
                let samples = parse_pcm(&buf);
                if let Some(cb) = on_chunk.as_deref_mut() {
                    cb(samples.clone());
                }
                full.extend_from_slice(&samples);
            }
        } else {
            let mut rest = Vec::new();
            reader
                .read_to_end(&mut rest)
                .map_err(|e| format!("TTS response body: {e}"))?;
            full = parse_pcm(&rest);
        }
        Ok(full)
    }
}

impl Drop for NativeTts {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum Backend {
    Native(NativeTts),
    Llama(Box<LlamaTtsEngine>),
}

pub struct TtsEngine {
    speakers: HashMap<String, VoiceFile>,
    model_dir: PathBuf,
    max_steps: usize,
    sampler_config: SamplerConfig,
    backend: Backend,
}

impl TtsEngine {
    pub async fn new(
        model_dir: impl AsRef<Path>,
        quant: &str,
        n_threads: i32,
    ) -> Result<Self, String> {
        let model_dir = model_dir.as_ref();
        let backend = match NativeTts::start(model_dir, quant, true) {
            Ok(n) => Backend::Native(n),
            Err(e) => {
                log::warn!("[TTS] native ai00-engine TTS unavailable ({e}); falling back to llama.cpp/mtmd");
                Backend::Llama(Box::new(
                    LlamaTtsEngine::new(model_dir, quant, n_threads).await?,
                ))
            }
        };
        let mut engine = Self {
            speakers: HashMap::new(),
            model_dir: model_dir.to_path_buf(),
            max_steps: 512,
            sampler_config: SamplerConfig::default(),
            backend,
        };
        let speakers_dir = model_dir.join("preset_speakers");
        let speakers_dir = if speakers_dir.exists() {
            speakers_dir
        } else {
            PathBuf::from("speakers")
        };
        if speakers_dir.exists() {
            engine.load_speakers(&speakers_dir)?;
        }
        Ok(engine)
    }

    pub fn set_max_steps(&mut self, steps: usize) {
        self.max_steps = steps;
        if let Backend::Llama(l) = &mut self.backend {
            l.set_max_steps(steps);
        }
    }

    pub fn set_sampler_config(&mut self, config: SamplerConfig) {
        self.sampler_config = config;
        if let Backend::Llama(l) = &mut self.backend {
            l.set_sampler_config(self.sampler_config.clone());
        }
    }

    pub fn get_sampler_config(&self) -> &SamplerConfig {
        &self.sampler_config
    }

    pub fn get_sampler_config_mut(&mut self) -> &mut SamplerConfig {
        &mut self.sampler_config
    }

    pub fn get_speakers_map(&self) -> &HashMap<String, VoiceFile> {
        &self.speakers
    }

    pub fn get_speakers_list(&self) -> Vec<SpeakerInfo> {
        self.speakers
            .iter()
            .map(|(id, v)| SpeakerInfo {
                id: id.clone(),
                name: v.name.clone(),
                gender: v.gender.clone(),
                age: v.age.clone(),
                description: v.description.clone(),
            })
            .collect()
    }

    pub fn delete_speaker(&mut self, speaker_id: &str) -> Result<(), String> {
        let speakers_dir = self.model_dir.join("preset_speakers");
        let path = if speaker_id.contains('/') {
            let parts: Vec<&str> = speaker_id.splitn(2, '/').collect();
            speakers_dir
                .join(parts[0])
                .join(format!("{}.json", parts[1]))
        } else {
            speakers_dir.join(format!("{}.json", speaker_id))
        };
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| e.to_string())?;
        }
        self.speakers.remove(speaker_id);
        Ok(())
    }

    pub fn update_speaker_meta(
        &mut self,
        speaker_id: &str,
        name: Option<String>,
        gender: Option<String>,
        age: Option<String>,
    ) -> Result<String, String> {
        let speakers_dir = self.model_dir.join("preset_speakers");
        let voice = self
            .speakers
            .get_mut(speaker_id)
            .ok_or_else(|| format!("Speaker not found: {}", speaker_id))?;
        if let Some(n) = name {
            voice.name = Some(n);
        }
        if let Some(a) = age {
            voice.age = Some(a);
        }
        let new_gender = gender.as_deref();
        let needs_move = new_gender.is_some() && speaker_id.contains('/');
        let old_dir = if speaker_id.contains('/') {
            speaker_id.split('/').next().unwrap_or("")
        } else {
            ""
        };
        let new_dir = new_gender.unwrap_or(old_dir);
        if needs_move && old_dir != new_dir {
            let stem = speaker_id
                .split_once('/')
                .map(|x| x.1)
                .unwrap_or(speaker_id);
            let old_path = speakers_dir.join(old_dir).join(format!("{}.json", stem));
            let new_dir_path = speakers_dir.join(new_dir);
            std::fs::create_dir_all(&new_dir_path).map_err(|e| e.to_string())?;
            let new_path = new_dir_path.join(format!("{}.json", stem));
            if old_path.exists() {
                std::fs::rename(&old_path, &new_path).map_err(|e| e.to_string())?;
            }
            voice.gender = Some(new_dir.to_string());
            let new_id = format!("{}/{}", new_dir, stem);
            let removed = self.speakers.remove(speaker_id);
            if let Some(v) = removed {
                self.speakers.insert(new_id.clone(), v);
            }
            let voice = self.speakers.get_mut(&new_id).unwrap();
            voice.save(&new_path)?;
            Ok(new_id)
        } else {
            if let Some(g) = gender {
                voice.gender = Some(g);
            }
            let path = if speaker_id.contains('/') {
                let parts: Vec<&str> = speaker_id.splitn(2, '/').collect();
                speakers_dir
                    .join(parts[0])
                    .join(format!("{}.json", parts[1]))
            } else {
                speakers_dir.join(format!("{}.json", speaker_id))
            };
            voice.save(&path)?;
            Ok(speaker_id.to_string())
        }
    }

    pub fn load_speakers(&mut self, speakers_dir: impl AsRef<Path>) -> Result<(), String> {
        let speakers_dir = speakers_dir.as_ref();
        let entries = std::fs::read_dir(speakers_dir).map_err(|e| e.to_string())?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.is_dir() {
                let dir_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown");
                let sub_entries = std::fs::read_dir(&path).map_err(|e| e.to_string())?;
                for sub_entry in sub_entries {
                    let sub_entry = sub_entry.map_err(|e| e.to_string())?;
                    let sub_path = sub_entry.path();
                    if sub_path.extension().and_then(|s| s.to_str()) == Some("json") {
                        if let Ok(voice) = VoiceFile::load(&sub_path) {
                            let stem = sub_path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("unknown");
                            self.speakers
                                .insert(format!("{}/{}", dir_name, stem), voice);
                        }
                    }
                }
            } else if path.extension().and_then(|s| s.to_str()) == Some("json") {
                if let Ok(voice) = VoiceFile::load(&path) {
                    let id = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown")
                        .to_string();
                    self.speakers.insert(id, voice);
                }
            }
        }
        Ok(())
    }

    pub fn get_speaker(&self, id_or_name: &str) -> &VoiceFile {
        if let Some(v) = self.speakers.get(id_or_name) {
            return v;
        }
        for v in self.speakers.values() {
            if let Some(ref name) = v.name {
                if name == id_or_name {
                    return v;
                }
            }
        }
        self.speakers.get("female_youth/0024").unwrap_or_else(|| {
            self.speakers
                .values()
                .next()
                .expect("No speakers loaded in engine!")
        })
    }

    pub fn generate_with_voice(
        &mut self,
        text: &str,
        voice: &VoiceFile,
        instruct: Option<&str>,
    ) -> Result<AudioSample, String> {
        self.generate_with_voice_streaming(text, voice, instruct, None)
    }

    pub fn generate_with_voice_streaming(
        &mut self,
        text: &str,
        voice: &VoiceFile,
        instruct: Option<&str>,
        stream_tx: Option<std::sync::mpsc::Sender<Vec<f32>>>,
    ) -> Result<AudioSample, String> {
        let normalized = normalize_text(text);
        if normalized.is_empty() || !normalized.chars().any(|c| c.is_alphanumeric()) {
            return Err("Text is empty or contains only punctuation".to_string());
        }
        match &mut self.backend {
            Backend::Native(n) => {
                let cfg = &self.sampler_config;
                let req = json!({
                    "text": normalized,
                    "instruct": instruct,
                    "voice": {
                        "ref_text": voice.ref_text,
                        "audio_codes": voice.audio_codes,
                        "speaker_embedding": voice.speaker_embedding,
                    },
                    "seed": cfg.seed,
                    "sub_seed": cfg.sub_seed,
                    "temperature": cfg.temperature,
                    "top_k": cfg.top_k.max(0) as usize,
                    "top_p": cfg.top_p,
                    "min_p": cfg.min_p,
                    "repeat_penalty": cfg.repeat_penalty,
                    "frequency_penalty": cfg.frequency_penalty,
                    "presence_penalty": cfg.presence_penalty,
                    "penalty_last_n": cfg.penalty_last_n as i32,
                    "stream": stream_tx.is_some(),
                });
                let mut cb = |samples: Vec<f32>| {
                    if let Some(tx) = &stream_tx {
                        let _ = tx.send(samples);
                    }
                };
                let samples = n.synthesize(&req, stream_tx.is_some(), Some(&mut cb))?;
                Ok(AudioSample {
                    samples,
                    sample_rate: 24000,
                    channels: 1,
                })
            }
            Backend::Llama(l) => l.generate_with_voice_streaming(text, voice, instruct, stream_tx),
        }
    }
}
