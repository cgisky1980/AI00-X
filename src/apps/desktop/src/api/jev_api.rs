use serde::Deserialize;

use crate::jev;

#[derive(Debug, Deserialize)]
pub struct JevIslandRequest {
    pub payload: String,
}

#[tauri::command]
pub fn jev_status() -> jev::JevStatus {
    jev::status()
}

/// 评测/调试：临时覆盖 chat 采样参数（需 `AI00X_SAMPLING_DEBUG=1` 才生效）。
#[tauri::command]
pub fn set_chat_sampling(
    temperature: f32,
    top_p: f32,
    top_k: usize,
    frequency_penalty: f32,
) -> Result<(), String> {
    if std::env::var("AI00X_SAMPLING_DEBUG").as_deref() != Ok("1") {
        return Err("采样调试未开启（AI00X_SAMPLING_DEBUG=1）".to_string());
    }
    crate::rwkv_llm::set_chat_sampling(crate::rwkv_llm::ChatSampling {
        temperature,
        top_p,
        top_k,
        frequency_penalty,
    });
    Ok(())
}

/// 灵动岛可见时的预热入口：只触发后台加载，不等待。
#[tauri::command]
pub fn jev_warmup() {
    jev::warmup();
}

#[tauri::command]
pub async fn jev_classify_emotion(
    request: JevIslandRequest,
) -> Result<Option<jev::emotion::EmotionGuess>, String> {
    if std::env::var("AI00_X_JEV_EMOTION").as_deref() == Ok("0") {
        return Ok(None);
    }
    if !jev::emotion::configured() {
        return Ok(None);
    }
    Ok(Some(jev::emotion::classify_reply(&request.payload).await?))
}

#[tauri::command]
pub async fn jev_classify_island(
    app: tauri::AppHandle,
    request: JevIslandRequest,
) -> Result<Option<jev::IntentGuess>, String> {
    if std::env::var("AI00_X_JEV_ISLAND").as_deref() == Ok("0") {
        return Ok(None);
    }
    let payload = request.payload;
    if !jev::configured() {
        return Ok(None);
    }
    let captured = payload.clone();
    let guess = jev::classify_island(&payload).await?;
    jev::capture::record(
        &app,
        &captured,
        &guess.label,
        &guess.probabilities,
        guess.latency_ms,
        &guess.source,
    );
    Ok(Some(guess))
}
