use serde::Deserialize;

use crate::jev;

#[derive(Debug, Deserialize)]
pub struct JevAudioRequest {
    pub audio_path: String,
    pub question: Option<String>,
    pub criteria: Option<Vec<String>>,
}

fn inputs(request: JevAudioRequest) -> Result<(String, Vec<String>, Vec<f32>), String> {
    let samples = jev::read_wav_16k(std::path::Path::new(&request.audio_path))?;
    let question = request
        .question
        .unwrap_or_else(|| jev::DEFAULT_QUESTION.to_string());
    let criteria = request.criteria.unwrap_or_else(|| {
        jev::DEFAULT_CRITERIA
            .iter()
            .map(|value| value.to_string())
            .collect()
    });
    Ok((question, criteria, samples))
}

#[tauri::command]
pub fn jev_status() -> jev::JevStatus {
    jev::status()
}

#[derive(Debug, Deserialize)]
pub struct JevIslandRequest {
    pub payload: String,
}

#[tauri::command]
pub async fn jev_classify_island(
    request: JevIslandRequest,
) -> Result<Option<jev::IntentGuess>, String> {
    if std::env::var("AI00_X_JEV_ISLAND").as_deref() == Ok("0") {
        return Ok(None);
    }
    tauri::async_runtime::spawn_blocking(move || {
        jev::text::classify(jev::text::Classifier::Island, &request.payload).map(Some)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn jev_classify_wav(request: JevAudioRequest) -> Result<jev::IntentGuess, String> {
    let (question, criteria, samples) = inputs(request)?;
    let refs: Vec<&str> = criteria.iter().map(String::as_str).collect();
    jev::classify_with(&question, &refs, &samples)
}

#[tauri::command]
pub fn jev_debug_trace(request: JevAudioRequest) -> Result<jev::DebugTrace, String> {
    if std::env::var("AI00_X_JEV_DEBUG").ok().as_deref() != Some("1") {
        return Err("Set AI00_X_JEV_DEBUG=1 to enable the Jev debug trace".to_string());
    }
    let (question, criteria, samples) = inputs(request)?;
    let refs: Vec<&str> = criteria.iter().map(String::as_str).collect();
    jev::debug_trace(&question, &refs, &samples)
}
