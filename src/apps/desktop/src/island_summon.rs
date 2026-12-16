#[cfg(windows)]
pub fn start(app: tauri::AppHandle) {
    native::start(app);
}

#[cfg(not(windows))]
pub fn start(_: tauri::AppHandle) {}

#[tauri::command]
pub async fn island_capture_region(
    left: i32,
    top: i32,
    width: i32,
    height: i32,
) -> Result<String, String> {
    #[cfg(windows)]
    {
        tokio::task::spawn_blocking(move || {
            crate::island_cua::region_image(crate::island_cua::WindowRect {
                left,
                top,
                width,
                height,
            })
        })
        .await
        .map_err(|error| error.to_string())?
    }
    #[cfg(not(windows))]
    {
        let _ = (left, top, width, height);
        Err("截图仅支持 Windows".into())
    }
}

#[tauri::command]
pub async fn island_read_attachments(paths: Vec<String>) -> Result<Vec<String>, String> {
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut remaining = 48_000u64;
        paths
            .into_iter()
            .take(20)
            .map(|path| {
                let file = std::path::Path::new(&path);
                let extension = file
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !file.is_absolute()
                    || !matches!(
                        extension.as_str(),
                        "txt" | "md" | "csv" | "tsv" | "json" | "xml" | "log" | "yaml" | "yml"
                    )
                    || remaining == 0
                {
                    return format!("{path}：仅提供路径");
                }
                let mut bytes = Vec::new();
                match std::fs::File::open(file)
                    .and_then(|f| f.take(remaining.min(16_000)).read_to_end(&mut bytes))
                {
                    Ok(size) => {
                        remaining -= size as u64;
                        format!(
                            "{path}（最多 16 KB）：\n{}",
                            String::from_utf8_lossy(&bytes)
                        )
                    }
                    Err(_) => format!("{path}：无法读取"),
                }
            })
            .collect()
    })
    .await
    .map_err(|error| error.to_string())
}

/// 把图片文件读成 data URL，供灵动岛作为图片附件发给远端视觉模型。
/// 只接受常见位图格式并限制大小；失败时前端仍按普通文件路径处理。
#[tauri::command]
pub async fn island_read_image(path: String) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        use base64::{engine::general_purpose::STANDARD, Engine};
        const MAX_BYTES: u64 = 24 * 1024 * 1024;
        let file = std::path::Path::new(&path);
        if !file.is_absolute() {
            return Err("仅支持绝对路径图片".to_string());
        }
        let extension = file
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime = match extension.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            "gif" => "image/gif",
            "bmp" => "image/bmp",
            _ => return Err("仅支持 png/jpg/jpeg/webp/gif/bmp 图片".to_string()),
        };
        let metadata = std::fs::metadata(file).map_err(|error| format!("无法读取图片：{error}"))?;
        if !metadata.is_file() {
            return Err("不是有效的图片文件".to_string());
        }
        if metadata.len() > MAX_BYTES {
            return Err(format!("图片过大（最大 {} MB）", MAX_BYTES / 1024 / 1024));
        }
        let bytes = std::fs::read(file).map_err(|error| format!("无法读取图片：{error}"))?;
        Ok(format!("data:{mime};base64,{}", STANDARD.encode(bytes)))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
pub async fn island_read_document(
    window_id: String,
    process_id: u32,
) -> Result<Option<String>, String> {
    #[cfg(windows)]
    {
        tokio::task::spawn_blocking(move || native::read_document(&window_id, process_id))
            .await
            .map_err(|error| error.to_string())
    }
    #[cfg(not(windows))]
    {
        let _ = (window_id, process_id);
        Ok(None)
    }
}

#[cfg(windows)]
mod native {
    use serde::Serialize;
    use std::{cell::RefCell, sync::mpsc};
    use tauri::Emitter;
    use windows::{
        core::Interface,
        Win32::{
            Foundation::{LPARAM, LRESULT, POINT, WPARAM},
            System::{
                Com::{
                    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL,
                    COINIT_APARTMENTTHREADED,
                },
                Variant::VARIANT,
            },
            UI::{
                Accessibility::{
                    CUIAutomation, IUIAutomation, IUIAutomationTextPattern, UIA_TextPatternId,
                },
                Input::KeyboardAndMouse::{
                    GetDoubleClickTime, SendInput, INPUT, INPUT_0, INPUT_MOUSE,
                    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEINPUT, MOUSE_EVENT_FLAGS,
                    VK_CONTROL, VK_LCONTROL, VK_RCONTROL,
                },
                Shell::{IShellFolderViewDual, IShellWindows, IWebBrowser2, ShellWindows},
                WindowsAndMessaging::*,
            },
        },
    };

    /// 单个节点的文本字符上限（防止一个超大 Text 节点挤满整份附件）。
    const ELEMENT_TEXT_CAP: usize = 1_200;
    /// 整份窗口附件的字符上限。
    const DOCUMENT_TEXT_CAP: usize = 12_000;
    /// UIA 树遍历的节点 / 深度 / 时间预算（弱 UIA 提供者与超大页面不能拖死附件读取）。
    const UIA_MAX_NODES: usize = 600;
    const UIA_MAX_DEPTH: usize = 14;
    const UIA_TIME_BUDGET: std::time::Duration = std::time::Duration::from_millis(1_500);

    /// 读取窗口正文：先走 Document + TextPattern 快速通道（记事本 / Office / 多数
    /// 浏览器页面一次取全）；读不到时遍历控制视图树，收集可见文本元素（Text /
    /// ListItem / Edit / Hyperlink 等）的 Name、ValuePattern 与文本模式内容——
    /// QQ 等没有文档正文的窗口靠这条路读取列表与消息摘要。
    pub(super) fn read_document(window_id: &str, process_id: u32) -> Option<String> {
        use std::time::Instant;
        use windows::Win32::{
            Foundation::HWND,
            UI::Accessibility::{
                IUIAutomationElement, TreeScope_Descendants, UIA_ControlTypePropertyId,
                UIA_DocumentControlTypeId,
            },
        };
        let handle = usize::from_str_radix(window_id.strip_prefix("0x")?, 16).ok()?;
        let hwnd = HWND(handle as *mut _);
        unsafe {
            let mut current_pid = 0;
            if GetWindowThreadProcessId(hwnd, Some(&mut current_pid)) == 0
                || current_pid != process_id
            {
                return None;
            }
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok().ok()?;
            let result = (|| {
                let automation: IUIAutomation =
                    CoCreateInstance(&CUIAutomation, None, CLSCTX_ALL).ok()?;
                let root = automation.ElementFromHandle(hwnd).ok()?;

                // 1) 文档正文快速通道：Document + TextPattern.GetText。
                if let Ok(condition) = automation.CreatePropertyCondition(
                    UIA_ControlTypePropertyId,
                    &VARIANT::from(UIA_DocumentControlTypeId.0),
                ) {
                    if let Ok(document) = root.FindFirst(TreeScope_Descendants, &condition) {
                        if let Ok(text) = document_text(&document) {
                            let cleaned = clean_document(&text);
                            if !cleaned.is_empty() {
                                return Some(clip_chars(&cleaned, DOCUMENT_TEXT_CAP));
                            }
                        }
                    }
                }

                // 2) 控制视图树遍历：按界面顺序收集可见文本元素。
                let walker = automation.ControlViewWalker().ok()?;
                let started = Instant::now();
                let mut out = String::new();
                let mut last = String::new();
                let mut visited = 0usize;
                let mut stack: Vec<(IUIAutomationElement, usize)> = vec![(root, 0)];
                while let Some((element, depth)) = stack.pop() {
                    if visited >= UIA_MAX_NODES
                        || started.elapsed() > UIA_TIME_BUDGET
                        || out.chars().count() >= DOCUMENT_TEXT_CAP
                    {
                        break;
                    }
                    visited += 1;
                    let offscreen = element
                        .CurrentIsOffscreen()
                        .map(|value| value.as_bool())
                        .unwrap_or(false);
                    if !offscreen {
                        if let Some(text) = element_text(&element) {
                            if text != last {
                                let trimmed = clip_chars(&text, ELEMENT_TEXT_CAP);
                                let remaining =
                                    DOCUMENT_TEXT_CAP.saturating_sub(out.chars().count());
                                if remaining > 0 {
                                    if !out.is_empty() {
                                        out.push('\n');
                                    }
                                    out.extend(trimmed.chars().take(remaining));
                                }
                                last = text;
                            }
                        }
                    }
                    if depth >= UIA_MAX_DEPTH {
                        continue;
                    }
                    // 子节点逆序压栈：出栈即按界面从左到右的顺序。
                    let mut children = Vec::new();
                    let mut child = walker.GetFirstChildElement(&element).ok();
                    while let Some(node) = child {
                        children.push(node);
                        child = walker.GetNextSiblingElement(children.last().unwrap()).ok();
                    }
                    for node in children.into_iter().rev() {
                        stack.push((node, depth + 1));
                    }
                }
                (!out.trim().is_empty()).then_some(out)
            })();
            CoUninitialize();
            result
        }
    }

    /// 文档 / 编辑控件的文本模式全文（失败返回 Err，由调用方决定回退）。
    unsafe fn document_text(
        element: &windows::Win32::UI::Accessibility::IUIAutomationElement,
    ) -> Result<String, ()> {
        let pattern = element
            .GetCurrentPattern(UIA_TextPatternId)
            .map_err(|_| ())?
            .cast::<IUIAutomationTextPattern>()
            .map_err(|_| ())?;
        let range = pattern.DocumentRange().map_err(|_| ())?;
        Ok(range.GetText(24_000).map_err(|_| ())?.to_string())
    }

    /// 提取单个 UIA 元素的可见文本：Name / ValuePattern / 文本模式（Edit·Document）。
    unsafe fn element_text(
        element: &windows::Win32::UI::Accessibility::IUIAutomationElement,
    ) -> Option<String> {
        use windows::Win32::UI::Accessibility::{
            IUIAutomationValuePattern, UIA_ComboBoxControlTypeId, UIA_DataItemControlTypeId,
            UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_HyperlinkControlTypeId,
            UIA_ListItemControlTypeId, UIA_TextControlTypeId, UIA_TreeItemControlTypeId,
            UIA_ValuePatternId,
        };
        let control_type = element.CurrentControlType().map(|kind| kind.0).unwrap_or(0);
        let text_like = [
            UIA_TextControlTypeId.0,
            UIA_EditControlTypeId.0,
            UIA_DocumentControlTypeId.0,
            UIA_ListItemControlTypeId.0,
            UIA_DataItemControlTypeId.0,
            UIA_TreeItemControlTypeId.0,
            UIA_HyperlinkControlTypeId.0,
            UIA_ComboBoxControlTypeId.0,
        ]
        .contains(&control_type);
        if !text_like {
            return None;
        }
        let mut parts: Vec<String> = Vec::new();
        let mut push = |value: String| {
            let cleaned = clean_text(&value);
            if !cleaned.is_empty() && !parts.contains(&cleaned) {
                parts.push(cleaned);
            }
        };
        if let Ok(name) = element.CurrentName() {
            push(name.to_string());
        }
        if let Ok(pattern) = element
            .GetCurrentPattern(UIA_ValuePatternId)
            .and_then(|raw| raw.cast::<IUIAutomationValuePattern>())
        {
            if let Ok(value) = pattern.CurrentValue() {
                push(value.to_string());
            }
        }
        if control_type == UIA_EditControlTypeId.0 || control_type == UIA_DocumentControlTypeId.0 {
            if let Ok(text) = document_text(element) {
                push(text);
            }
        }
        (!parts.is_empty()).then(|| parts.join(" "))
    }

    /// 清理元素文本：去掉对象替换符，压缩空白（保留可读的单行内容）。
    fn clean_text(raw: &str) -> String {
        let replaced = raw.replace('\u{FFFC}', " ");
        replaced.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// 清理文档正文：逐行去掉对象替换符与多余空白，丢弃空行（保留原有换行结构）。
    fn clean_document(raw: &str) -> String {
        raw.lines()
            .map(clean_text)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn clip_chars(text: &str, max: usize) -> String {
        if text.chars().count() <= max {
            text.to_string()
        } else {
            text.chars().take(max).collect()
        }
    }

    #[derive(Default)]
    struct Chord {
        /// 已按下但尚未交付给目标应用的右键起点（候选召唤手势）。
        origin: Option<POINT>,
        first: Option<(POINT, u32)>,
        left_down: bool,
        ready: bool,
        /// 右键拖动/长按已补发右键按下：后续移动与右键抬起正常放行。
        right_forwarded: bool,
        drag: Option<POINT>,
        selection: Option<POINT>,
        ctrl: bool,
    }

    /// 钩子线程派发给工作线程的事件。
    enum HookEvent {
        /// 召唤手势完成（右键按下位置用于取窗口，release 用于岛落点）。
        Summon { origin: POINT, release: POINT },
        /// Ctrl 松开时提交划词选区。
        Selection { point: POINT },
        /// 非召唤手势的普通右键：补发一次右键单击。
        ReplayRightClick,
        /// 右键拖动/长按：补发右键按下，后续事件交还目标应用。
        ForwardRightDown,
    }

    /// 手势状态与完成回调通道：鼠标/键盘钩子在同一线程本地共享。
    type HookState = Option<(Chord, mpsc::Sender<HookEvent>)>;

    thread_local! {
        static HOOK_STATE: RefCell<HookState> = const { RefCell::new(None) };
    }

    /// 补发鼠标按键（带 LLMHF_INJECTED 标记，本钩子会忽略，不会再次进入手势状态机）。
    unsafe fn inject_mouse(flags: &[MOUSE_EVENT_FLAGS]) {
        let inputs: Vec<INPUT> = flags
            .iter()
            .map(|flag| INPUT {
                r#type: INPUT_MOUSE,
                Anonymous: INPUT_0 {
                    mi: MOUSEINPUT {
                        dx: 0,
                        dy: 0,
                        mouseData: 0,
                        dwFlags: *flag,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            })
            .collect();
        SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
    }

    unsafe extern "system" fn mouse(n: i32, w: WPARAM, l: LPARAM) -> LRESULT {
        if n >= 0 {
            let event = unsafe { &*(l.0 as *const MSLLHOOKSTRUCT) };
            if event.flags & LLMHF_INJECTED == 0
                && HOOK_STATE.with(|state| {
                    let mut state = state.borrow_mut();
                    let Some((chord, sender)) = state.as_mut() else {
                        return false;
                    };
                    match w.0 as u32 {
                        // 右键按住后先移动鼠标（且还没按左键）：按右键拖动/长按处理，
                        // 补发右键按下并把后续事件交还应用，避免影响游戏/拖拽。
                        WM_MOUSEMOVE => {
                            if let Some(origin) = chord.origin {
                                if !chord.right_forwarded
                                    && !chord.left_down
                                    && chord.first.is_none()
                                    && origin
                                        .x
                                        .abs_diff(event.pt.x)
                                        .max(origin.y.abs_diff(event.pt.y))
                                        >= 16
                                {
                                    chord.right_forwarded = true;
                                    let _ = sender.send(HookEvent::ForwardRightDown);
                                }
                            }
                        }
                        // 右键先扣住不交给目标应用：手势成功时应用完全收不到右键，
                        // 不会出现「右键按下一直没抬起」；普通右键在抬起时补发一次完整点击。
                        WM_RBUTTONDOWN => {
                            if chord.right_forwarded {
                                chord.origin = None;
                                chord.first = None;
                                chord.ready = false;
                                chord.left_down = false;
                                chord.right_forwarded = false;
                                return false;
                            }
                            chord.origin = Some(event.pt);
                            chord.first = None;
                            chord.ready = false;
                            chord.left_down = false;
                            return true;
                        }
                        WM_RBUTTONUP => {
                            if chord.right_forwarded {
                                chord.origin = None;
                                chord.first = None;
                                chord.ready = false;
                                chord.left_down = false;
                                chord.right_forwarded = false;
                                return false;
                            }
                            let Some(origin) = chord.origin.take() else {
                                return false;
                            };
                            let summon = chord.ready && !chord.left_down;
                            chord.first = None;
                            chord.ready = false;
                            chord.left_down = false;
                            if summon {
                                let _ = sender.send(HookEvent::Summon {
                                    origin,
                                    release: event.pt,
                                });
                            } else {
                                let _ = sender.send(HookEvent::ReplayRightClick);
                            }
                            return true;
                        }
                        WM_LBUTTONDOWN if chord.origin.is_some() && !chord.right_forwarded => {
                            if !chord.left_down && !chord.ready {
                                let second = chord.first.is_some_and(|(first, time)| unsafe {
                                    event.time.wrapping_sub(time) <= GetDoubleClickTime()
                                        && first.x.abs_diff(event.pt.x)
                                            <= GetSystemMetrics(SM_CXDOUBLECLK).max(1) as u32
                                        && first.y.abs_diff(event.pt.y)
                                            <= GetSystemMetrics(SM_CYDOUBLECLK).max(1) as u32
                                });
                                chord.ready = second;
                                chord.first = Some((event.pt, event.time));
                            }
                            chord.left_down = true;
                            return true;
                        }
                        WM_LBUTTONUP
                            if chord.left_down
                                && chord.origin.is_some()
                                && !chord.right_forwarded =>
                        {
                            chord.left_down = false;
                            return true;
                        }
                        WM_LBUTTONDOWN => {
                            chord.drag = Some(event.pt);
                            chord.selection = None;
                        }
                        WM_LBUTTONUP => {
                            if let Some(start) = chord.drag.take() {
                                if start
                                    .x
                                    .abs_diff(event.pt.x)
                                    .max(start.y.abs_diff(event.pt.y))
                                    >= 12
                                {
                                    chord.selection = Some(event.pt);
                                }
                            }
                        }
                        _ => {}
                    }
                    false
                })
            {
                return LRESULT(1);
            }
        }
        unsafe { CallNextHookEx(None, n, w, l) }
    }

    unsafe extern "system" fn keyboard(n: i32, w: WPARAM, l: LPARAM) -> LRESULT {
        if n >= 0 {
            let event = unsafe { &*(l.0 as *const KBDLLHOOKSTRUCT) };
            if event.flags.0 & LLKHF_INJECTED.0 == 0 {
                HOOK_STATE.with(|state| {
                    let mut state = state.borrow_mut();
                    let Some((chord, sender)) = state.as_mut() else {
                        return;
                    };
                    let ctrl = [VK_CONTROL, VK_LCONTROL, VK_RCONTROL]
                        .iter()
                        .any(|key| u32::from(key.0) == event.vkCode);
                    match w.0 as u32 {
                        WM_KEYDOWN | WM_SYSKEYDOWN if ctrl => chord.ctrl = true,
                        WM_KEYDOWN | WM_SYSKEYDOWN if chord.ctrl => {
                            chord.ctrl = false;
                            chord.selection = None;
                        }
                        WM_KEYUP | WM_SYSKEYUP if ctrl && chord.ctrl => {
                            chord.ctrl = false;
                            if let Some(point) = chord.selection.take() {
                                let _ = sender.send(HookEvent::Selection { point });
                            }
                        }
                        _ => {}
                    }
                });
            }
        }
        unsafe { CallNextHookEx(None, n, w, l) }
    }

    #[derive(Serialize, Clone)]
    #[serde(rename_all = "camelCase")]
    struct Summon {
        x: i32,
        y: i32,
        window: Option<crate::island_cua::WindowContext>,
        files: Vec<String>,
        folder: Option<String>,
        selection: Option<String>,
    }

    unsafe fn explorer(window_id: &str) -> Option<(Vec<String>, Option<String>)> {
        let wanted = usize::from_str_radix(window_id.trim_start_matches("0x"), 16).ok()?;
        let windows: IShellWindows = CoCreateInstance(&ShellWindows, None, CLSCTX_ALL).ok()?;
        for index in 0..windows.Count().ok()? {
            let Ok(dispatch) = windows.Item(&VARIANT::from(index)) else {
                continue;
            };
            let Ok(browser) = dispatch.cast::<IWebBrowser2>() else {
                continue;
            };
            if browser.HWND().ok().map(|h| h.0 as usize) != Some(wanted) {
                continue;
            }
            let view = browser
                .Document()
                .ok()?
                .cast::<IShellFolderViewDual>()
                .ok()?;
            let items = view.SelectedItems().ok()?;
            let paths = (0..items.Count().ok()?.min(100))
                .filter_map(|i| {
                    items
                        .Item(&VARIANT::from(i))
                        .ok()?
                        .Path()
                        .ok()
                        .map(|s| s.to_string())
                })
                .filter(|s| std::path::Path::new(s).is_absolute())
                .collect();
            let folder = view
                .Folder()
                .ok()?
                .cast::<windows::Win32::UI::Shell::Folder2>()
                .ok()
                .and_then(|f| f.Self_().ok()?.Path().ok())
                .map(|s| s.to_string())
                .filter(|s| std::path::Path::new(s).is_absolute());
            return Some((paths, folder));
        }
        None
    }

    unsafe fn selected_text(point: POINT) -> Option<String> {
        let automation: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_ALL).ok()?;
        let element = automation.GetFocusedElement().ok()?;
        let under = automation.ElementFromPoint(point).ok()?;
        if element.CurrentProcessId().ok()? != under.CurrentProcessId().ok()? {
            return None;
        }
        let pattern = element
            .GetCurrentPattern(UIA_TextPatternId)
            .ok()?
            .cast::<IUIAutomationTextPattern>()
            .ok()?;
        let ranges = pattern.GetSelection().ok()?;
        let mut text = String::new();
        for index in 0..ranges.Length().ok()?.min(8) {
            let range = ranges.GetElement(index).ok()?;
            let part = range.GetText(8000).ok()?.to_string();
            if !part.trim().is_empty() {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&part);
            }
        }
        (!text.is_empty()).then(|| text.chars().take(8000).collect())
    }

    pub fn start(app: tauri::AppHandle) {
        let (sender, receiver) = mpsc::channel::<HookEvent>();
        std::thread::spawn(move || unsafe {
            if CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_err() {
                return;
            }
            while let Ok(event) = receiver.recv() {
                let (origin, release, selection_only) = match event {
                    HookEvent::ReplayRightClick => {
                        inject_mouse(&[MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP]);
                        continue;
                    }
                    HookEvent::ForwardRightDown => {
                        inject_mouse(&[MOUSEEVENTF_RIGHTDOWN]);
                        continue;
                    }
                    HookEvent::Summon { origin, release } => (origin, release, false),
                    HookEvent::Selection { point } => (point, point, true),
                };
                let window = crate::island_cua::reference_at(origin.x, origin.y);
                let (mut files, mut folder, mut selection) = (Vec::new(), None, None);
                if let Some(target) = &window {
                    if matches!(
                        target.class_name.as_str(),
                        "CabinetWClass" | "ExploreWClass"
                    ) {
                        (files, folder) = explorer(&target.window_id).unwrap_or_default();
                    } else {
                        selection = selected_text(origin);
                    }
                }
                if selection_only && files.is_empty() && selection.is_none() {
                    continue;
                }
                let _ = app.emit(
                    "island_summon",
                    Summon {
                        x: release.x,
                        y: release.y,
                        window,
                        files,
                        folder,
                        selection,
                    },
                );
            }
            CoUninitialize();
        });
        std::thread::spawn(move || unsafe {
            HOOK_STATE.with(|state| *state.borrow_mut() = Some((Chord::default(), sender)));
            match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse), None, 0) {
                Ok(hook) => {
                    let keyboard_hook = SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard), None, 0);
                    let mut message = MSG::default();
                    while GetMessageW(&mut message, None, 0, 0).0 > 0 {
                        let _ = TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                    let _ = UnhookWindowsHookEx(hook);
                    if let Ok(hook) = keyboard_hook {
                        let _ = UnhookWindowsHookEx(hook);
                    }
                }
                Err(error) => log::warn!("Island summon mouse hook: {error}"),
            }
            HOOK_STATE.with(|state| state.borrow_mut().take());
        });
    }
}
