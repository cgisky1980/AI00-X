pub mod audio_buffer;
pub mod audio_player;
mod native;
pub mod tts_queue;
pub mod types;
pub mod voice_file;

pub use audio_buffer::AudioBuffer;
pub use audio_player::AudioPlayer;
pub use native::TtsEngine;
pub use tts_queue::{PlaybackStatus, TtsPlaybackManager, TtsSegment};
pub use types::{scan_preset_speakers, AudioSample, SamplerConfig, SpeakerInfo};
pub use voice_file::VoiceFile;
