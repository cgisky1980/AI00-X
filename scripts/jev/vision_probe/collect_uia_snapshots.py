"""Part B：采集真实窗口的 UIA 元素树 + 截图（只读：恢复/激活窗口、抓窗口位图、枚举控件，不点击不输入）。

截图用 PrintWindow(hwnd, hdc, PW_RENDERFULLCONTENT=2) 抓窗口自身像素（不受其他窗口遮挡/前台失败影响）；
早期版本用 ImageGrab 抓屏幕区域，窗口被遮挡时会截到别的前台窗口（像素与 UIA 元素树错位）。
输出 <out>/snapshots/<snap_id>.png + <snap_id>.json：
  {snap_id, app, window_title, class_name, size:[w,h],
   elements:[{name, control_type, bbox:[x0,y0,x1,y1] 归一化, enabled}]}

用法（在 client/ 下）：
  uv run --no-project --with uiautomation --with pillow --with numpy python \
    scripts/jev/vision_probe/collect_uia_snapshots.py --out .ai00-x-dev/eval/vision-probe/uia/raw3 \
    --include "计算器,设置,文件资源管理器,Free Download Manager,Google Chrome,Notepad,记事本,画图"
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

# 显式声明 64 位句柄参数类型，避免大 HWND 触发 c_int OverflowError
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetWindowDC.argtypes = [wintypes.HWND]
user32.GetWindowDC.restype = wintypes.HDC
user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
user32.PrintWindow.restype = wintypes.BOOL
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.ReleaseDC.restype = ctypes.c_int
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
gdi32.GetDIBits.restype = ctypes.c_int


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def set_dpi_aware() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def get_window_rect(hwnd: int) -> wintypes.RECT | None:
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    if rect.right <= rect.left or rect.bottom <= rect.top:
        return None
    return rect


def capture_window(hwnd: int) -> tuple[Image.Image, wintypes.RECT] | None:
    """PrintWindow(PW_RENDERFULLCONTENT) 抓窗口自身位图，返回 (RGB image, window rect)。"""
    rect = get_window_rect(hwnd)
    if rect is None:
        return None
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 100 or h < 100:
        return None
    hwnd_dc = user32.GetWindowDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old = gdi32.SelectObject(mem_dc, bmp)
    try:
        if not user32.PrintWindow(hwnd, mem_dc, 2):
            return None
        bmi = _BitmapInfoHeader()
        bmi.biSize = ctypes.sizeof(_BitmapInfoHeader)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0
        buf = ctypes.create_string_buffer(w * h * 4)
        if not gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0):
            return None
        img = Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).copy()
    finally:
        gdi32.SelectObject(mem_dc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)
    return img, rect

ACTIONABLE = {
    "ButtonControl", "CheckBoxControl", "RadioButtonControl", "TabItemControl", "ListItemControl",
    "MenuItemControl", "HyperlinkControl", "EditControl", "ComboBoxControl", "TreeItemControl",
    "SplitButtonControl", "ToggleButtonControl", "SliderControl", "DataItemControl",
}
MAX_NODES = 900
MAX_DEPTH = 12
MAX_NAME_LEN = 32


def activate(hwnd: int) -> bool:
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    ok = user32.SetForegroundWindow(hwnd)
    time.sleep(0.6)
    return bool(ok)


def collect_window(control, app_label: str, snap_id: str, out_dir: Path) -> dict | None:
    hwnd = control.NativeWindowHandle
    if not hwnd:
        print(f"  {snap_id} skip: no hwnd", flush=True)
        return None
    try:
        activate(hwnd)
    except Exception:
        pass
    captured = capture_window(hwnd)
    if captured is None:
        print(f"  {snap_id} skip: capture failed", flush=True)
        return None
    img, rect = captured
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 300 or h < 200 or w > 5000 or h > 3000:
        return None
    if float(np.asarray(img).std()) < 3.0:  # 纯白/纯黑：窗口未渲染或抓取失败
        print(f"  {snap_id} skip: blank capture (std<3)", flush=True)
        return None
    elements = []
    count = 0
    stack = [(control, 0)]
    seen_boxes = set()
    while stack and count < MAX_NODES:
        node, depth = stack.pop()
        if depth > MAX_DEPTH:
            continue
        try:
            ctype = node.ControlTypeName
            name = (node.Name or "").strip()
            br = node.BoundingRectangle
            if ctype in ACTIONABLE and 2 <= len(name) <= MAX_NAME_LEN and "\n" not in name:
                if (br.width() > 0 and br.height() > 0):
                    x0, y0 = br.left - rect.left, br.top - rect.top
                    x1, y1 = br.right - rect.left, br.bottom - rect.top
                    if x0 >= -2 and y0 >= -2 and x1 <= w + 2 and y1 <= h + 2:
                        x0, y0 = max(0, x0), max(0, y0)
                        x1, y1 = min(w, x1), min(h, y1)
                        area = (x1 - x0) * (y1 - y0) / float(w * h)
                        if area >= 0.00015 and area <= 0.20 and (x1 - x0) >= 10 and (y1 - y0) >= 8:
                            key = (round(x0 / w, 3), round(y0 / h, 3), round(x1 / w, 3), round(y1 / h, 3))
                            if key not in seen_boxes:
                                seen_boxes.add(key)
                                enabled = True
                                try:
                                    enabled = bool(node.IsEnabled)
                                except Exception:
                                    pass
                                elements.append({
                                    "name": name,
                                    "control_type": ctype.replace("Control", ""),
                                    "bbox": [round(x0 / w, 5), round(y0 / h, 5), round(x1 / w, 5), round(y1 / h, 5)],
                                    "enabled": enabled,
                                })
            children = node.GetChildren()
            count += 1
            for child in reversed(children):
                stack.append((child, depth + 1))
        except Exception:
            continue
    if len(elements) < 8:
        print(f"  {snap_id} skip: only {len(elements)} elements", flush=True)
        return None
    png = out_dir / f"{snap_id}.png"
    img.save(png)
    info = {
        "snap_id": snap_id,
        "app": app_label,
        "window_title": control.Name,
        "class_name": control.ClassName,
        "size": [w, h],
        "elements": elements,
    }
    (out_dir / f"{snap_id}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {snap_id}: {len(elements)} elements, {w}x{h}, '{control.Name[:40]}'", flush=True)
    return info


def restore_if_minimized(hwnd: int) -> None:
    if hwnd and user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        time.sleep(0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include", default="计算器,设置,文件资源管理器,Free Download Manager,Google Chrome",
                        help="窗口标题/类名包含的任一关键字的逗号列表")
    parser.add_argument("--exclude", default="微信,工作台")
    args = parser.parse_args()
    set_dpi_aware()
    import uiautomation as auto

    auto.SetGlobalSearchTimeout(1.5)
    out_dir = args.out / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    include = [x.strip() for x in args.include.split(",") if x.strip()]
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    root = auto.GetRootControl()
    windows = []
    for w in root.GetChildren():
        try:
            if w.ControlTypeName != "WindowControl" or not w.Name.strip():
                continue
            title = w.Name.strip()
            clue = title + "|" + (w.ClassName or "")
            if any(x in clue for x in exclude):
                continue
            if not any(k in clue for k in include):
                continue
            restore_if_minimized(w.NativeWindowHandle)
            rect = w.BoundingRectangle
            if rect.width() < 300 or rect.height() < 200:
                continue
            windows.append(w)
        except Exception:
            continue
    print(f"matched windows: {len(windows)}", flush=True)
    saved = 0
    for i, w in enumerate(windows):
        clue_all = f"{w.Name}|{w.ClassName or ''}"
        if "Chrome" in (w.ClassName or ""):
            app = "chrome"
        elif "CabinetWClass" in (w.ClassName or ""):
            app = "explorer"
        elif "计算器" in w.Name:
            app = "calc"
        elif "设置" in w.Name:
            app = "settings"
        elif "Notepad" in clue_all or "记事本" in clue_all:
            app = "notepad"
        elif "Paint" in clue_all or "画图" in clue_all:
            app = "mspaint"
        else:
            app = "other"
        snap_id = f"{app}-{i:02d}"
        try:
            info = collect_window(w, app, snap_id, out_dir)
            if info:
                saved += 1
        except Exception as error:
            print(f"  {snap_id} failed: {type(error).__name__}: {str(error)[:120]}", flush=True)
    print(json.dumps({"snapshots_saved": saved}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
