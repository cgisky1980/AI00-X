use device_query::{DeviceQuery, DeviceState};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::Emitter;
use tauri::Manager;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, serde::Serialize)]
pub struct GlobalClickEvent {
    pub x: i32,
    pub y: i32,
}

/// 全局鼠标位置（供灵动岛眼睛跟随用）。
/// 岛窗口是鼠标穿透的（set_ignore_cursor_events），网页收不到 pointermove，
/// 所以由这个 Rust 循环（已在 60Hz 采 device_query 坐标）节流后 emit 给前端。
#[derive(Clone, serde::Serialize)]
pub struct GlobalPointerEvent {
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, serde::Serialize)]
pub struct UnderlayMouseEvent {
    pub event_type: String,
    pub x: i32,
    pub y: i32,
    pub buttons: u32,
    pub button: u32,
    pub delta_x: i32,
    pub delta_y: i32,
}

pub struct OverlayState {
    pub no_penetrate_regions: Mutex<Vec<Rect>>,
    pub last_penetrate: Mutex<Option<bool>>,
    pub overlay_thread_running: AtomicBool,
    pub regions_initialized: AtomicBool,
    pub underlay_visible: AtomicBool,
    /// overlay 页面最近一次心跳（Unix 毫秒；0 = 本次窗口实例尚未上报）。
    pub last_heartbeat_ms: AtomicU64,
    /// overlay 看门狗是否已在运行（保证只启动一个）。
    pub watchdog_running: AtomicBool,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            no_penetrate_regions: Mutex::new(Vec::new()),
            last_penetrate: Mutex::new(None),
            overlay_thread_running: AtomicBool::new(false),
            regions_initialized: AtomicBool::new(false),
            underlay_visible: AtomicBool::new(false),
            last_heartbeat_ms: AtomicU64::new(0),
            watchdog_running: AtomicBool::new(false),
        }
    }
}

pub fn fit_overlay_to_monitor(window: &tauri::WebviewWindow) {
    if let Ok(Some(monitor)) = window.current_monitor() {
        let size = monitor.size();
        let position = monitor.position();
        let _ = window.set_size(tauri::Size::Physical(*size));
        let _ = window.set_position(tauri::Position::Physical(*position));
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// overlay 窗口应始终铺满当前显示器；尺寸/位置漂移（分辨率/DPI 变化、换屏）
/// 时返回 false，由看门狗重新贴合。
fn overlay_geometry_matches_monitor(window: &tauri::WebviewWindow) -> bool {
    let (Ok(pos), Ok(size), Ok(Some(monitor))) = (
        window.outer_position(),
        window.outer_size(),
        window.current_monitor(),
    ) else {
        return true;
    };
    let mp = monitor.position();
    let ms = monitor.size();
    pos.x == mp.x && pos.y == mp.y && size.width == ms.width && size.height == ms.height
}

/// 重建 overlay 窗口前清空命中区：新页面挂载前保持鼠标穿透，
/// 避免旧页面残留的命中区吞掉点击。
fn reset_overlay_penetration(app: &tauri::AppHandle) {
    let state = app.state::<OverlayState>();
    if let Ok(mut regions) = state.no_penetrate_regions.try_lock() {
        regions.clear();
    }
    if let Ok(mut last) = state.last_penetrate.try_lock() {
        *last = None;
    }
    state.regions_initialized.store(false, Ordering::SeqCst);
}

const OVERLAY_WATCHDOG_INTERVAL: Duration = Duration::from_secs(2);
const OVERLAY_WATCHDOG_RECREATE_COOLDOWN: Duration = Duration::from_secs(3);
/// 页面每 2s 上报心跳，连续 5 次未上报（>10s）判定为页面卡死/渲染进程异常。
/// overlay 是全屏置顶透明窗口，webview 卡死时整层会变成黑屏遮住整个桌面，
/// 因此超时必须压到秒级，不能等几十秒。
const OVERLAY_HEARTBEAT_STALE_MS: u64 = 10_000;
const OVERLAY_RESTORE_HEARTBEAT_GRACE: Duration = Duration::from_secs(15);
/// 看门狗自身单次循环耗时超过该值，视为系统休眠/挂起后恢复（页面定时器与心跳
/// 同时被暂停），给一个宽限期避免醒来立刻重建 overlay。
const OVERLAY_SUSPEND_GAP: Duration = Duration::from_secs(8);

/// overlay 窗口看门狗：overlay 是常驻透明置顶层，不显示 = 灵动岛/工灵/歌词/提醒
/// 全部消失。每 2s 检查一次，异常时自动恢复：
/// 1. 窗口被销毁/丢失 → 按标准属性重建（新页面挂载后会自行 show_main_window）
/// 2. 窗口被隐藏/最小化/脱离显示器 → 还原显示并重新贴合当前显示器
/// 3. 页面心跳超时（webview 渲染进程崩溃/卡死）→ 销毁后重建
///
/// 退出流程（`shutdown::shutdown_app`）开始后自动停止，不会在退出时复活窗口。
pub fn spawn_overlay_watchdog(app: tauri::AppHandle) {
    let state = app.state::<OverlayState>();
    if state.watchdog_running.swap(true, Ordering::SeqCst) {
        return;
    }

    tauri::async_runtime::spawn(async move {
        // 观察到窗口曾经可见后，才把「不可见」当异常：
        // 初始建窗 .visible(false) → 页面挂载后 show_main_window 是正常流程。
        let mut seen_visible = false;
        let mut last_recreate: Option<Instant> = None;
        let mut heartbeat_grace_until: Option<Instant> = None;
        let mut last_tick = Instant::now();

        loop {
            tokio::time::sleep(OVERLAY_WATCHDOG_INTERVAL).await;
            if crate::shutdown::is_shutting_down() {
                break;
            }

            let now = Instant::now();
            if now.duration_since(last_tick) > OVERLAY_SUSPEND_GAP {
                heartbeat_grace_until = Some(now + OVERLAY_RESTORE_HEARTBEAT_GRACE);
            }
            last_tick = now;

            if let Some(win) = app.get_webview_window("overlay") {
                let visible = win.is_visible().unwrap_or(true);
                let minimized = win.is_minimized().unwrap_or(false);

                if visible && !minimized {
                    seen_visible = true;
                } else if seen_visible {
                    log::warn!(
                        "[overlay-watchdog] overlay window not visible (visible={visible}, minimized={minimized}), restoring"
                    );
                    let _ = win.unminimize();
                    let _ = win.show();
                    fit_overlay_to_monitor(&win);
                    // 隐藏期间页面定时器可能被节流，给心跳一个恢复宽限期，
                    // 避免刚还原就被误判超时重建。
                    heartbeat_grace_until = Some(Instant::now() + OVERLAY_RESTORE_HEARTBEAT_GRACE);
                    continue;
                }

                if seen_visible && !overlay_geometry_matches_monitor(&win) {
                    log::warn!(
                        "[overlay-watchdog] overlay geometry drifted from monitor, refitting"
                    );
                    fit_overlay_to_monitor(&win);
                }

                let state = app.state::<OverlayState>();
                let last = state.last_heartbeat_ms.load(Ordering::SeqCst);
                let in_grace = heartbeat_grace_until.is_some_and(|until| Instant::now() < until);
                let stale = last != 0
                    && !in_grace
                    && now_ms().saturating_sub(last) > OVERLAY_HEARTBEAT_STALE_MS;
                if stale
                    && last_recreate
                        .is_none_or(|t| t.elapsed() >= OVERLAY_WATCHDOG_RECREATE_COOLDOWN)
                {
                    log::warn!(
                        "[overlay-watchdog] overlay page heartbeat stale ({}ms), recreating window",
                        now_ms().saturating_sub(last)
                    );
                    reset_overlay_penetration(&app);
                    match win.destroy() {
                        Ok(()) => {
                            state.last_heartbeat_ms.store(0, Ordering::SeqCst);
                            // 销毁成功后下一轮（2s 内）立刻重建，不等冷却。
                            last_recreate = None;
                            seen_visible = false;
                        }
                        Err(e) => {
                            log::error!("[overlay-watchdog] destroy overlay failed: {e}");
                        }
                    }
                }
            } else if last_recreate
                .is_none_or(|t| t.elapsed() >= OVERLAY_WATCHDOG_RECREATE_COOLDOWN)
            {
                last_recreate = Some(Instant::now());
                log::warn!("[overlay-watchdog] overlay window missing, recreating");
                let state = app.state::<OverlayState>();
                state.last_heartbeat_ms.store(0, Ordering::SeqCst);
                reset_overlay_penetration(&app);
                match crate::theme::build_overlay_window(&app) {
                    Ok(_) => {
                        seen_visible = false;
                        heartbeat_grace_until = None;
                        spawn_overlay_thread(app.clone());
                    }
                    Err(e) => log::error!("[overlay-watchdog] recreate overlay failed: {e}"),
                }
            }
        }

        app.state::<OverlayState>()
            .watchdog_running
            .store(false, Ordering::SeqCst);
    });
}

pub fn spawn_overlay_thread(app_handle: tauri::AppHandle) {
    let state = app_handle.state::<OverlayState>();

    if state.overlay_thread_running.swap(true, Ordering::SeqCst) {
        return;
    }

    let app_handle = app_handle.clone();
    thread::spawn(move || {
        let device_state = DeviceState::new();
        let mut last_left_pressed = false;
        let mut pointer_tick: u32 = 0;

        loop {
            let state = app_handle.state::<OverlayState>();
            if !state.overlay_thread_running.load(Ordering::SeqCst) {
                break;
            }

            let mouse = device_state.get_mouse();
            let left_pressed = mouse.button_pressed.get(1).copied().unwrap_or(false)
                || mouse.button_pressed.first().copied().unwrap_or(false);
            let (mx, my) = mouse.coords;

            if left_pressed && !last_left_pressed {
                let _ = app_handle.emit("global_click", GlobalClickEvent { x: mx, y: my });
            }
            last_left_pressed = left_pressed;

            // 每 2 帧（~30Hz）发射全局鼠标位置：岛窗口鼠标穿透，网页无法自己获取坐标。
            // 眼睛跟随只需 30Hz，节流避免 60Hz emit 的事件洪泛。
            pointer_tick = pointer_tick.wrapping_add(1);
            if pointer_tick.is_multiple_of(2) {
                let _ = app_handle.emit("global_pointer", GlobalPointerEvent { x: mx, y: my });
            }

            let (should_penetrate, last_val) = {
                let state = app_handle.state::<OverlayState>();
                let regions = match state.no_penetrate_regions.try_lock() {
                    Ok(r) => r,
                    Err(_) => {
                        thread::sleep(Duration::from_millis(16));
                        continue;
                    }
                };

                let last_val = match state.last_penetrate.try_lock() {
                    Ok(l) => *l,
                    Err(_) => {
                        thread::sleep(Duration::from_millis(16));
                        continue;
                    }
                };

                if !state.regions_initialized.load(Ordering::SeqCst) {
                    thread::sleep(Duration::from_millis(16));
                    continue;
                }

                let should_penetrate = if regions.is_empty() {
                    true
                } else {
                    let win = match app_handle.get_webview_window("overlay") {
                        Some(w) => w,
                        None => {
                            thread::sleep(Duration::from_millis(16));
                            continue;
                        }
                    };

                    let pos = match win.inner_position() {
                        Ok(p) => p,
                        Err(_) => {
                            thread::sleep(Duration::from_millis(16));
                            continue;
                        }
                    };

                    let scale = win.scale_factor().unwrap_or(1.0);

                    // 复用上方 device_query 已取到的坐标：既避免 60Hz 反复调
                    // enigo.location()（Windows 上每次都会开显示上下文并打 DEBUG
                    // 日志，曾把 app.log 刷爆），也保证命中判定与点击事件同源。
                    let window_x = ((mx - pos.x) as f64) / scale;
                    let window_y = ((my - pos.y) as f64) / scale;

                    let mut should_penetrate = true;
                    for r in regions.iter() {
                        if window_x >= r.x
                            && window_x <= r.x + r.width
                            && window_y >= r.y
                            && window_y <= r.y + r.height
                        {
                            should_penetrate = false;
                            break;
                        }
                    }
                    should_penetrate
                };

                (should_penetrate, last_val)
            };

            let needs_update = last_val != Some(should_penetrate);

            if needs_update {
                if let Some(win) = app_handle.get_webview_window("overlay") {
                    let _ = win.set_ignore_cursor_events(should_penetrate);
                }

                // NOTE: Removed set_focus() here. Stealing focus when the cursor
                // enters a no-penetrate region interferes with the gesture system
                // (device_query can lose button state on focus change) and causes
                // click effects to stop working. The overlay window receives mouse
                // events via set_ignore_cursor_events(false) without needing focus.

                let state = app_handle.state::<OverlayState>();
                if let Ok(mut last) = state.last_penetrate.try_lock() {
                    *last = Some(should_penetrate);
                };
            }

            thread::sleep(Duration::from_millis(16));
        }

        let state = app_handle.state::<OverlayState>();
        state.overlay_thread_running.store(false, Ordering::SeqCst);
    });
}

#[tauri::command]
pub fn set_no_penetrate_regions(app: tauri::AppHandle, regions: Vec<Rect>) -> Result<(), String> {
    let state = app.state::<OverlayState>();
    if let Ok(mut r) = state.no_penetrate_regions.try_lock() {
        *r = regions;
    }
    if let Ok(mut last) = state.last_penetrate.try_lock() {
        *last = None;
    }
    state.regions_initialized.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
pub fn init_overlay(app: tauri::AppHandle) -> Result<(), String> {
    spawn_overlay_thread(app.clone());
    spawn_overlay_watchdog(app);
    Ok(())
}

/// overlay 页面心跳：页面存活时每 5s 上报一次，看门狗据此发现 webview
/// 渲染进程崩溃/卡死（窗口句柄可能还在，但页面已经不工作）。
#[tauri::command]
pub fn overlay_heartbeat(app: tauri::AppHandle) {
    let state = app.state::<OverlayState>();
    state.last_heartbeat_ms.store(now_ms(), Ordering::SeqCst);
}
