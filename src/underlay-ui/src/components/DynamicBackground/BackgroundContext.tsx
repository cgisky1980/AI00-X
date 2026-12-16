import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type { BackgroundConfig, BackgroundSlot, BackgroundType, MonitorInfo } from './types';
import { DEFAULT_BACKGROUND_CONFIG } from './types';

interface BackgroundContextType {
  cliff: boolean;
  selectCliff: (enabled: boolean) => void;
  config: BackgroundConfig;
  monitors: MonitorInfo[];
  setConfig: (config: BackgroundConfig) => void;
}

const Ctx = createContext<BackgroundContextType | null>(null);

const VALID_TYPES = new Set<string>(['default', 'transparent', 'video', 'shader', 'image', 'web']);

function isLegacyRwkvHome(src: string): boolean {
  try {
    const host = new URL(src).hostname.toLowerCase();
    return host === 'rwkv.cn' || host.endsWith('.rwkv.cn');
  } catch {
    return false;
  }
}

/** Normalize a persisted slot; invalid slots return null so callers fall back to the built-in default. */
function normalizeSlot(input: unknown): BackgroundSlot | null {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
  const raw = input as Record<string, unknown>;
  const type = typeof raw.type === 'string' ? raw.type : '';
  const config =
    raw.config && typeof raw.config === 'object' && !Array.isArray(raw.config)
      ? (raw.config as Record<string, unknown>)
      : {};

  // Legacy defaults (gradient / rwkv.cn homepage) are retired -> built-in default background.
  if (type === 'gradient' || type === 'default') {
    return { type: 'default', config: {} };
  }
  if (!VALID_TYPES.has(type)) return null;
  if (type === 'web') {
    const src = typeof config.src === 'string' ? config.src.trim() : '';
    if (!src) return null;
    if (isLegacyRwkvHome(src)) return { type: 'default', config: {} };
    return { type: 'web', config: { ...config, src } };
  }
  return { type: type as BackgroundType, config };
}

function normalizeConfig(input: unknown): BackgroundConfig | null {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
  const raw = input as Record<string, unknown>;
  const def = normalizeSlot(raw.default);
  if (!def) return null;

  const mode = raw.mode === 'per-monitor' ? 'per-monitor' : 'single';
  let monitors: Record<number, BackgroundSlot> | undefined;
  if (raw.monitors && typeof raw.monitors === 'object' && !Array.isArray(raw.monitors)) {
    for (const [idStr, slot] of Object.entries(raw.monitors as Record<string, unknown>)) {
      const normalized = normalizeSlot(slot);
      if (normalized) {
        monitors ??= {};
        monitors[Number(idStr)] = normalized;
      }
    }
  }
  return {
    mode,
    default: def,
    ...(monitors ? { monitors } : {}),
  };
}

/** Accept either a raw background config or a host config wrapper containing `background`. */
function extractBackground(payload: unknown): BackgroundConfig | null {
  const direct = normalizeConfig(payload);
  if (direct) return direct;
  if (payload && typeof payload === 'object' && !Array.isArray(payload)) {
    return normalizeConfig((payload as Record<string, unknown>).background);
  }
  return null;
}

async function loadSavedConfig(): Promise<BackgroundConfig | null> {
  try {
    const { invoke } = await import('@tauri-apps/api/core');
    const raw = await invoke<Record<string, unknown>>('get_config', {
      request: { path: 'underlay' },
    });
    return extractBackground(raw);
  } catch {
    // No background persisted yet (fresh install / first launch) -> built-in default.
    return null;
  }
}

async function loadMonitors(): Promise<MonitorInfo[]> {
  try {
    const { invoke } = await import('@tauri-apps/api/core');
    if (!invoke) return [];
    const monitors = await invoke<MonitorInfo[]>('get_monitors');
    return monitors ?? [];
  } catch {
    // Fallback: estimate monitors from window dimensions
    const w = window.innerWidth;
    const h = window.innerHeight;
    return [{ id: 0, x: 0, y: 0, width: w, height: h, isPrimary: true }];
  }
}

export function BackgroundProvider({ children }: { children: React.ReactNode }) {
  const [cliff, setCliff] = useState(() => localStorage.getItem('ai00-x:valley') === 'cliff');
  const selectCliff = useCallback((enabled: boolean) => {
    localStorage.setItem('ai00-x:valley', enabled ? 'cliff' : 'river');
    setCliff(enabled);
  }, []);
  // 首帧就用内置默认背景（本地组件，无网络/文件依赖），避免先加载外部页面或白屏。
  const [config, setConfigState] = useState<BackgroundConfig>(DEFAULT_BACKGROUND_CONFIG);
  const [monitors, setMonitors] = useState<MonitorInfo[]>([]);

  useEffect(() => {
    let cancelled = false;
    loadSavedConfig().then((saved) => {
      if (!cancelled && saved) setConfigState(saved);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    loadMonitors().then(setMonitors);
  }, []);

  const setConfig = useCallback((newConfig: BackgroundConfig) => {
    const normalized = extractBackground(newConfig);
    if (normalized) setConfigState(normalized);
  }, []);

  // Listen for background changes emitted by host commands / settings page.
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let cancelled = false;
    import('@tauri-apps/api/event').then(({ listen }) => {
      listen<BackgroundConfig>('underlay_background_change', (event) => {
        // 空/非法配置（例如 web src 为空）直接忽略，保持当前背景，绝不落入白屏。
        const normalized = extractBackground(event.payload);
        if (normalized) setConfigState(normalized);
      }).then((fn) => {
        if (cancelled) fn();
        else unlisten = fn;
      });
    }).catch(() => {
      // not in Tauri context
    });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, []);

  const value = useMemo<BackgroundContextType>(
    () => ({ config, monitors, setConfig, cliff, selectCliff }),
    [config, monitors, setConfig, cliff, selectCliff],
  );

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useBackground(): BackgroundContextType {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error('BackgroundProvider missing');
  return ctx;
}
