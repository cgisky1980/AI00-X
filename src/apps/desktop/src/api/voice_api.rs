use crate::audio_capture::AudioCaptureSession;
use crate::model_init;
use cpal::traits::{DeviceTrait, HostTrait};
use device_query::{DeviceQuery, DeviceState};
use enigo::{Enigo, Keyboard, Settings};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::time::{Duration, Instant};
use tauri::Emitter;

fn f32_to_i32_bits(v: f32) -> i32 {
    v.to_bits() as i32
}

fn i32_bits_to_f32(v: i32) -> f32 {
    f32::from_bits(v as u32)
}

const DEFAULT_TRIGGER_BITS: i32 = (0.8_f32.to_bits()) as i32;
const DEFAULT_CHARGE_DELAY_BITS: i32 = (0.4_f32.to_bits()) as i32;

static GLOBAL_VOICE_INPUT_RUNNING: AtomicBool = AtomicBool::new(false);
static GLOBAL_VOICE_INPUT_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static GLOBAL_VOICE_INPUT_RECORDING: AtomicBool = AtomicBool::new(false);
static ISLAND_VOICE_TARGET: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Serialize)]
struct IslandVoiceEvent {
    request: u32,
    text: Option<String>,
    error: Option<String>,
    intent: Option<crate::jev::IntentGuess>,
    intent_error: Option<String>,
}

/// 转写先到、JEV 后到：让本地启动路由不必等 JEV。
#[derive(Clone, Serialize)]
struct IslandVoiceTranscriptEvent {
    request: u32,
    text: String,
}

type IslandVoiceOutcome = (String, Option<crate::jev::IntentGuess>, Option<String>);

fn finish_island_voice(
    app: &tauri::AppHandle,
    request: u32,
    result: Result<IslandVoiceOutcome, String>,
) {
    let (text, error, intent, intent_error) = match result {
        Ok((text, intent, intent_error)) => (Some(text), None, intent, intent_error),
        Err(error) => (None, Some(error), None, None),
    };
    let _ = app.emit(
        "island_voice_result",
        IslandVoiceEvent {
            request,
            text,
            error,
            intent,
            intent_error,
        },
    );
}

/// ASR and Jev intent both consume the same 16 kHz PCM. Jev is optional:
/// when it is not configured or fails, the transcript alone is returned.
///
/// `on_transcript` 在 ASR 完成、JEV 尚未 join 时立即回调；前端可先用它跑
/// 本地启动路由，迟到的 JEV 结果只用于非启动句子。
fn recognize_island_speech(
    samples: Vec<f32>,
    shadow: impl FnOnce(Vec<f32>, String) + Send + 'static,
    on_transcript: impl FnOnce(&str),
) -> Result<IslandVoiceOutcome, String> {
    if samples.len() <= 1600 {
        return Err("录音太短，请按住后再讲话".to_string());
    }
    let intent_handle = if crate::jev::configured() {
        let samples = samples.clone();
        Some(std::thread::spawn(move || {
            let guess = crate::jev::classify(&samples)?;
            if matches!(guess.label.as_str(), "桌面操作" | "新建委托") {
                shadow(samples, guess.label.clone());
            }
            Ok::<_, String>(guess)
        }))
    } else {
        None
    };

    let transcript = transcribe_pcm_samples(samples).and_then(|text| {
        let text = text.trim().to_string();
        if text.is_empty() {
            Err("没有识别到文字".to_string())
        } else {
            Ok(text)
        }
    });
    if let Ok(text) = &transcript {
        on_transcript(text);
    }

    let (intent, intent_error) = match intent_handle {
        Some(handle) => match handle.join() {
            Ok(Ok(intent)) => (Some(intent), None),
            Ok(Err(error)) => (None, Some(error)),
            Err(_) => (None, Some("语音意图线程异常".to_string())),
        },
        None => (None, None),
    };

    transcript.map(|text| (text, intent, intent_error))
}
static VOICE_TRIGGER_DURATION: AtomicI32 = AtomicI32::new(DEFAULT_TRIGGER_BITS);
static VOICE_CHARGE_DELAY: AtomicI32 = AtomicI32::new(DEFAULT_CHARGE_DELAY_BITS);

#[derive(Clone, Serialize)]
pub struct VoiceInputPositionEvent {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Serialize)]
pub struct VoiceInputStoppedEvent {
    pub x: f64,
    pub y: f64,
    pub duration_ms: u64,
}

#[derive(Clone, Serialize)]
pub struct VoiceInputAsrDoneEvent {
    pub text: String,
}

#[derive(Clone, Serialize)]
pub struct VoiceInputChargingEvent {
    pub x: f64,
    pub y: f64,
    pub progress: f32,
}

#[derive(Clone, Serialize)]
pub struct VoiceInputChargeCancelEvent {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Serialize)]
pub struct VoiceInputErrorEvent {
    pub message: String,
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Serialize)]
pub struct GlobalVoiceInputStatus {
    pub running: bool,
    pub recording: bool,
}

fn transcribe_pcm_samples(samples: Vec<f32>) -> Result<String, String> {
    model_init::transcribe_pcm(samples).map_err(|e| format!("Transcription failed: {}", e))
}

#[tauri::command]
pub fn set_island_voice_target(request: u32, clear: bool) -> Result<(), String> {
    if clear {
        let _ =
            ISLAND_VOICE_TARGET.compare_exchange(request, 0, Ordering::SeqCst, Ordering::SeqCst);
        return Ok(());
    }
    if !GLOBAL_VOICE_INPUT_RUNNING.load(Ordering::SeqCst) {
        return Err("请先在语音设置中开启全局语音输入".into());
    }
    ISLAND_VOICE_TARGET.store(request, Ordering::SeqCst);
    Ok(())
}

fn emit_voice_input_started(app: &tauri::AppHandle, screen_x: i32, screen_y: i32) {
    let payload = VoiceInputPositionEvent {
        x: screen_x as f64,
        y: screen_y as f64,
    };
    let _ = app.emit("voice_input_started", payload);
}

fn emit_voice_input_charging(app: &tauri::AppHandle, screen_x: i32, screen_y: i32, progress: f32) {
    let payload = VoiceInputChargingEvent {
        x: screen_x as f64,
        y: screen_y as f64,
        progress,
    };
    let _ = app.emit("voice_input_charging", payload);
}

fn emit_voice_input_charge_cancel(app: &tauri::AppHandle, screen_x: i32, screen_y: i32) {
    let payload = VoiceInputChargeCancelEvent {
        x: screen_x as f64,
        y: screen_y as f64,
    };
    let _ = app.emit("voice_input_charge_cancel", payload);
}

fn emit_voice_input_stopped(
    app: &tauri::AppHandle,
    screen_x: i32,
    screen_y: i32,
    duration_ms: u64,
) {
    let payload = VoiceInputStoppedEvent {
        x: screen_x as f64,
        y: screen_y as f64,
        duration_ms,
    };
    let _ = app.emit("voice_input_stopped", payload);
}

fn emit_voice_input_asr_done(app: &tauri::AppHandle, payload: VoiceInputAsrDoneEvent) {
    let _ = app.emit("voice_input_asr_done", payload);
}

fn emit_voice_input_error(app: &tauri::AppHandle, message: String, screen_x: i32, screen_y: i32) {
    let payload = VoiceInputErrorEvent {
        message,
        x: screen_x as f64,
        y: screen_y as f64,
    };
    let _ = app.emit("voice_input_error", payload);
}

fn is_left_button_pressed(button_pressed: &[bool]) -> bool {
    button_pressed.get(1).copied().unwrap_or(false)
        || button_pressed.first().copied().unwrap_or(false)
}

fn inject_text_with_enigo(text: &str) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo.text(text).map_err(|e| e.to_string())
}

fn run_global_voice_input_loop(app: tauri::AppHandle) {
    let device_state = DeviceState::new();
    let mut press_started_at: Option<Instant> = None;
    let mut press_origin: Option<(i32, i32)> = None;
    let mut moved = false;
    let mut charge_active = false;
    let mut charge_visual_started = false;
    let mut last_charge_emit = Instant::now() - Duration::from_secs(1);
    let mut capture_session: Option<AudioCaptureSession> = None;
    let mut recording_started_at: Option<Instant> = None;
    let mut island_request = 0;
    let mut last_level = Instant::now();

    let record_trigger_secs: f32 = i32_bits_to_f32(VOICE_TRIGGER_DURATION.load(Ordering::SeqCst));
    let charge_show_delay_secs: f32 = i32_bits_to_f32(VOICE_CHARGE_DELAY.load(Ordering::SeqCst));
    let charge_fill_secs = record_trigger_secs - charge_show_delay_secs;

    while !GLOBAL_VOICE_INPUT_SHUTDOWN.load(Ordering::SeqCst) {
        let mouse = device_state.get_mouse();
        let left_pressed = is_left_button_pressed(&mouse.button_pressed);
        let (x, y) = mouse.coords;

        if left_pressed {
            if island_request != 0 && last_level.elapsed() >= Duration::from_millis(50) {
                if let Some(session) = &capture_session {
                    let _ = app.emit_to("overlay", "island_voice_level", (island_request, session.recent_level()));
                    last_level = Instant::now();
                }
            }
            let global_feedback =
                island_request == 0 && ISLAND_VOICE_TARGET.load(Ordering::SeqCst) == 0;
            if press_started_at.is_none() {
                press_started_at = Some(Instant::now());
                press_origin = Some((x, y));
                moved = false;
                charge_active = true;
                charge_visual_started = false;
                last_charge_emit = Instant::now() - Duration::from_secs(1);
            } else if let Some((ox, oy)) = press_origin {
                let dx = x - ox;
                let dy = y - oy;
                if dx * dx + dy * dy > 25 {
                    if !moved && charge_active && charge_visual_started && capture_session.is_none()
                    {
                        emit_voice_input_charge_cancel(&app, x, y);
                        charge_active = false;
                        charge_visual_started = false;
                    }
                    moved = true;
                }
            }

            if !moved && capture_session.is_none() {
                if let Some(started) = press_started_at {
                    let elapsed_secs = started.elapsed().as_secs_f32();
                    if charge_active
                        && !charge_visual_started
                        && elapsed_secs >= charge_show_delay_secs
                        && global_feedback
                    {
                        emit_voice_input_charging(&app, x, y, 0.0);
                        charge_visual_started = true;
                        last_charge_emit = Instant::now();
                    }
                    if charge_active
                        && last_charge_emit.elapsed() >= Duration::from_millis(50)
                        && charge_visual_started
                    {
                        let progress = ((elapsed_secs - charge_show_delay_secs) / charge_fill_secs)
                            .clamp(0.0, 1.0);
                        emit_voice_input_charging(&app, x, y, progress);
                        last_charge_emit = Instant::now();
                    }
                    if elapsed_secs >= record_trigger_secs {
                        island_request = ISLAND_VOICE_TARGET.swap(0, Ordering::SeqCst);
                        match AudioCaptureSession::start_default_input() {
                            Ok(session) => {
                                charge_active = false;
                                charge_visual_started = false;
                                if island_request == 0 {
                                    emit_voice_input_started(&app, x, y);
                                } else {
                                    let _ = app.emit("island_voice_started", island_request);
                                }
                                GLOBAL_VOICE_INPUT_RECORDING.store(true, Ordering::SeqCst);
                                recording_started_at = Some(Instant::now());
                                capture_session = Some(session);
                            }
                            Err(e) => {
                                // 麦克风启动失败：必须先结束充电态，否则 charge_active/
                                // charge_visual_started 仍为 true，下一帧会继续发 charging，
                                // 覆盖前端的 error 状态导致「充电中」蓝环永久残留。
                                if charge_visual_started {
                                    emit_voice_input_charge_cancel(&app, x, y);
                                }
                                charge_active = false;
                                charge_visual_started = false;
                                moved = true;
                                if island_request == 0 {
                                    emit_voice_input_error(&app, e, x, y);
                                } else {
                                    finish_island_voice(&app, island_request, Err(e));
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if let Some(mut session) = capture_session.take() {
                let elapsed = recording_started_at
                    .map(|start| start.elapsed().as_millis() as u64)
                    .unwrap_or(0);
                if island_request == 0 {
                    emit_voice_input_stopped(&app, x, y, elapsed);
                }
                GLOBAL_VOICE_INPUT_RECORDING.store(false, Ordering::SeqCst);
                recording_started_at = None;

                let samples = session.stop_and_take_samples();
                if island_request != 0 {
                    let result = samples.and_then(|samples| {
                        let shadow_app = app.clone();
                        recognize_island_speech(
                            samples,
                            move |samples, label| {
                                std::thread::spawn(move || {
                                    let choices: &[&str] = match label.as_str() {
                                        "桌面操作" => &[
                                            "打开应用",
                                            "访问网页",
                                            "读取画面",
                                            "操作界面",
                                            "其他",
                                        ],
                                        "新建委托" => &["小说", "演示文稿", "通用交付", "其他"],
                                        _ => return,
                                    };
                                    if let Ok(guess) = crate::jev::classify_with(
                                        "整句话最接近哪一种需求？",
                                        choices,
                                        &samples,
                                    ) {
                                        let _ = shadow_app.emit("island_jev_shadow", guess);
                                    }
                                });
                            },
                            |text| {
                                let _ = app.emit(
                                    "island_voice_transcript",
                                    IslandVoiceTranscriptEvent {
                                        request: island_request,
                                        text: text.to_string(),
                                    },
                                );
                            },
                        )
                    });
                    finish_island_voice(&app, island_request, result);
                } else {
                    match samples {
                        Ok(samples) => {
                            if samples.len() > 1600 {
                                match transcribe_pcm_samples(samples) {
                                    Ok(text) => {
                                        let normalized = text.trim().to_string();
                                        if !normalized.is_empty() {
                                            match inject_text_with_enigo(&normalized) {
                                                Ok(_) => emit_voice_input_asr_done(
                                                    &app,
                                                    VoiceInputAsrDoneEvent { text: normalized },
                                                ),
                                                Err(e) => emit_voice_input_error(&app, e, x, y),
                                            }
                                        }
                                    }
                                    Err(e) => emit_voice_input_error(&app, e, x, y),
                                }
                            }
                        }
                        Err(e) => emit_voice_input_error(&app, e, x, y),
                    }
                }
            }
            if charge_active && charge_visual_started {
                emit_voice_input_charge_cancel(&app, x, y);
            }
            charge_active = false;
            charge_visual_started = false;
            press_started_at = None;
            press_origin = None;
            moved = false;
            island_request = 0;
        }

        std::thread::sleep(Duration::from_millis(20));
    }

    // 服务停止（页面切换/设置关闭/退出）时若正处于充电中，补发 cancel，
    // 否则 charging 已发但没有任何结束事件，前端蓝环会永久残留。
    if charge_active && charge_visual_started {
        let (cx, cy) = press_origin.unwrap_or((0, 0));
        emit_voice_input_charge_cancel(&app, cx, cy);
    }
    if let Some(mut session) = capture_session {
        let _ = session.stop_and_take_samples();
    }
    GLOBAL_VOICE_INPUT_RECORDING.store(false, Ordering::SeqCst);
    GLOBAL_VOICE_INPUT_RUNNING.store(false, Ordering::SeqCst);
}

#[tauri::command]
pub async fn start_global_voice_input_service(app: tauri::AppHandle) -> Result<(), String> {
    if GLOBAL_VOICE_INPUT_RUNNING.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    GLOBAL_VOICE_INPUT_RECORDING.store(false, Ordering::SeqCst);
    GLOBAL_VOICE_INPUT_SHUTDOWN.store(false, Ordering::SeqCst);

    let config_service = ai00_x_core::service::config::get_global_config_service();
    if let Ok(svc) = config_service {
        if let Ok(voice_input) = svc
            .get_config::<ai00_x_core::service::config::types::VoiceInputConfig>(Some(
                "voice_input",
            ))
            .await
        {
            if voice_input.trigger_duration_secs > 0.0 {
                VOICE_TRIGGER_DURATION.store(
                    f32_to_i32_bits(voice_input.trigger_duration_secs),
                    Ordering::SeqCst,
                );
            }
            if voice_input.charge_show_delay_secs >= 0.0 {
                VOICE_CHARGE_DELAY.store(
                    f32_to_i32_bits(voice_input.charge_show_delay_secs),
                    Ordering::SeqCst,
                );
            }
        }
    }

    std::thread::spawn(move || run_global_voice_input_loop(app));
    Ok(())
}

#[tauri::command]
pub fn stop_global_voice_input_service() -> Result<(), String> {
    GLOBAL_VOICE_INPUT_SHUTDOWN.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
pub fn get_global_voice_input_status() -> GlobalVoiceInputStatus {
    GlobalVoiceInputStatus {
        running: GLOBAL_VOICE_INPUT_RUNNING.load(Ordering::SeqCst),
        recording: GLOBAL_VOICE_INPUT_RECORDING.load(Ordering::SeqCst),
    }
}

#[derive(Clone, Serialize)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub device_id: String,
    pub is_default: bool,
}

#[tauri::command]
pub fn get_audio_input_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok())
        .map(|desc| desc.name().to_string());

    let mut devices = Vec::new();
    match host.input_devices() {
        Ok(device_iter) => {
            for device in device_iter {
                let desc = match device.description() {
                    Ok(d) => d,
                    Err(_) => continue,
                };
                let name = desc.name().to_string();
                let device_id = name.clone();
                let is_default = default_name.as_ref() == Some(&name);
                devices.push(AudioDeviceInfo {
                    name,
                    device_id,
                    is_default,
                });
            }
        }
        Err(e) => return Err(format!("Failed to enumerate input devices: {}", e)),
    }

    Ok(devices)
}

#[tauri::command]
pub fn get_audio_output_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    let host = cpal::default_host();
    let default_name = host
        .default_output_device()
        .and_then(|d| d.description().ok())
        .map(|desc| desc.name().to_string());

    let mut devices = Vec::new();
    match host.output_devices() {
        Ok(device_iter) => {
            for device in device_iter {
                let desc = match device.description() {
                    Ok(d) => d,
                    Err(_) => continue,
                };
                let name = desc.name().to_string();
                let device_id = name.clone();
                let is_default = default_name.as_ref() == Some(&name);
                devices.push(AudioDeviceInfo {
                    name,
                    device_id,
                    is_default,
                });
            }
        }
        Err(e) => return Err(format!("Failed to enumerate output devices: {}", e)),
    }

    Ok(devices)
}
