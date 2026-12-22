use serde::Deserialize;

use crate::jev;

#[derive(Debug, Deserialize)]
pub struct JevIslandRequest {
    pub payload: String,
    pub locale: Option<String>,
}

#[tauri::command]
pub fn jev_status() -> jev::JevStatus {
    jev::status()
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
    let guess = jev::classify_island_for_locale(&payload, request.locale.as_deref()).await?;
    jev::capture::record(&app, &captured, &guess);
    Ok(Some(guess))
}
