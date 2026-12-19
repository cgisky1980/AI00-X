/**
 * Desktop insets reserved by the Windows taskbar (or the WinRust topbar).
 *
 * Reads each monitor's work area (`rcWork`) from the desktop `get_monitors`
 * command and turns the difference between monitor bounds and work area into
 * CSS-pixel insets. The underlay spans the virtual screen, so the insets are
 * computed against the virtual-screen edges (union of monitor work areas).
 *
 * When the work area is unavailable (non-Tauri preview, non-Windows), callers
 * fall back to the legacy hard-coded offsets (60px top/bottom).
 */

import { useEffect, useState } from 'react';

export interface DesktopInsets {
  /** True when the values came from the real monitor work areas. */
  available: boolean;
  top: number;
  right: number;
  bottom: number;
  left: number;
}

interface MonitorInfo {
  id: number;
  x: number;
  y: number;
  width: number;
  height: number;
  isPrimary: boolean;
  workX?: number;
  workY?: number;
  workWidth?: number;
  workHeight?: number;
}

const FALLBACK: DesktopInsets = {
  available: false,
  top: 0,
  right: 0,
  bottom: 60,
  left: 0,
};

let current: DesktopInsets = FALLBACK;
const listeners = new Set<(value: DesktopInsets) => void>();
let started = false;
let refreshing = false;

function isTauriEnv(): boolean {
  return (
    typeof window !== 'undefined' &&
    ('__TAURI__' in window || '__TAURI_INTERNALS__' in window)
  );
}

function sameInsets(a: DesktopInsets, b: DesktopInsets): boolean {
  return (
    a.available === b.available &&
    a.top === b.top &&
    a.right === b.right &&
    a.bottom === b.bottom &&
    a.left === b.left
  );
}

function roundCss(value: number): number {
  return Math.max(0, Math.round(value * 100) / 100);
}

function computeInsets(monitors: MonitorInfo[], dpr: number): DesktopInsets | null {
  if (!monitors.length || !Number.isFinite(dpr) || dpr <= 0) return null;
  const hasWorkArea = monitors.every(
    (m) =>
      typeof m.workX === 'number' &&
      typeof m.workY === 'number' &&
      typeof m.workWidth === 'number' &&
      typeof m.workHeight === 'number'
  );
  if (!hasWorkArea) return null;

  const minX = Math.min(...monitors.map((m) => m.x));
  const minY = Math.min(...monitors.map((m) => m.y));
  const maxX = Math.max(...monitors.map((m) => m.x + m.width));
  const maxY = Math.max(...monitors.map((m) => m.y + m.height));
  const workMinX = Math.min(...monitors.map((m) => m.workX as number));
  const workMinY = Math.min(...monitors.map((m) => m.workY as number));
  const workMaxX = Math.max(...monitors.map((m) => (m.workX as number) + (m.workWidth as number)));
  const workMaxY = Math.max(...monitors.map((m) => (m.workY as number) + (m.workHeight as number)));

  return {
    available: true,
    top: roundCss((workMinY - minY) / dpr),
    left: roundCss((workMinX - minX) / dpr),
    right: roundCss((maxX - workMaxX) / dpr),
    bottom: roundCss((maxY - workMaxY) / dpr),
  };
}

function publish(next: DesktopInsets): void {
  if (sameInsets(current, next)) return;
  current = next;
  listeners.forEach((listener) => listener(next));
  // Let window-resize listeners (grid rows, garden platforms, physics) re-measure.
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new Event('resize'));
  }
}

async function refreshInsets(): Promise<void> {
  if (!isTauriEnv() || refreshing) return;
  refreshing = true;
  try {
    const { invoke } = await import('@tauri-apps/api/core');
    const monitors = await invoke<MonitorInfo[]>('get_monitors');
    const dpr = window.devicePixelRatio || 1;
    const next = computeInsets(monitors, dpr);
    publish(next ?? FALLBACK);
  } catch {
    publish(FALLBACK);
  } finally {
    refreshing = false;
  }
}

function ensureStarted(): void {
  if (started) return;
  started = true;
  void refreshInsets();
  window.setInterval(() => {
    void refreshInsets();
  }, 3000);
  window.addEventListener('focus', () => {
    void refreshInsets();
  });
  window.addEventListener('resize', () => {
    void refreshInsets();
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) void refreshInsets();
  });
}

/** Latest insets for callbacks that prefer fresh values over React state. */
export function getDesktopInsets(): DesktopInsets {
  return current;
}

/** Subscribes to desktop inset changes (loading the work areas on first use). */
export function useDesktopInsets(): DesktopInsets {
  const [insets, setInsets] = useState<DesktopInsets>(current);
  useEffect(() => {
    listeners.add(setInsets);
    ensureStarted();
    setInsets(current);
    return () => {
      listeners.delete(setInsets);
    };
  }, []);
  return insets;
}
