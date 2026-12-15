import { invoke } from "@tauri-apps/api/core";
import {
  builtinSkins,
  DEFAULT_SKIN_ID,
  parseSkin,
  resolveTemplateAsset,
  skinAttributes,
  skinCss,
  type Skin,
  type SkinMode,
} from "@ai00-x/design-system/skin";

const SKIN_STORAGE_KEY = "ai00-x:skin";
const SKIN_MODE_STORAGE_KEY = "ai00-x:skin-mode";
const THEME_SELECTION_STORAGE_KEY = "ai00-x:theme-selection";
const USER_SKIN_STYLE_ID = "ai00-skin";
const SETTINGS_SYNC_CHANNEL = "ai00-x-settings-sync";
export const SKIN_CHANGED_EVENT = "ai00x-skin-changed";

const LEGACY_SKIN_ALIAS: Record<string, string> = {
  "soot-lime": "obsidian-atelier",
  "graphite-orange": "obsidian-atelier",
  "teal-paper": "alabaster-studio",
};

interface SettingsSyncMessage {
  type?: string;
  payload?: unknown;
}

let initialized = false;

export function isTauriEnv(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* localStorage 不可用时跳过镜像写入 */
  }
}

function systemPreferredMode(): SkinMode {
  return typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

function readMirrorMode(): SkinMode | null {
  const mode = readStorage(SKIN_MODE_STORAGE_KEY);
  if (mode === "dark" || mode === "light") return mode;
  const sel = readStorage(THEME_SELECTION_STORAGE_KEY);
  if (sel === "ai00-x-light") return "light";
  if (sel === "ai00-x-dark") return "dark";
  return null;
}

function defaultSkinForMode(mode: SkinMode): string {
  return builtinSkins.find((s) => s.mode === mode)?.id ?? DEFAULT_SKIN_ID;
}

async function getConfigValue(path: string): Promise<unknown> {
  if (!isTauriEnv()) return undefined;
  try {
    return await invoke("get_config", { request: { path } });
  } catch {
    return undefined;
  }
}

async function loadAvailableSkins(fallbackMode: SkinMode): Promise<{
  skins: Skin[];
  builtinIds: Set<string>;
}> {
  const builtinIds = new Set(builtinSkins.map((s) => s.id));
  const rawList = await getConfigValue("themes.skins");
  const userSkins = Array.isArray(rawList)
    ? rawList.flatMap((item) => {
        const { skin } = parseSkin(item, { legacyMode: fallbackMode });
        return skin && !builtinIds.has(skin.id) ? [skin] : [];
      })
    : [];
  return {
    skins: [...builtinSkins, ...userSkins],
    builtinIds,
  };
}

function applySkinToDocument(skin: Skin, isBuiltin: boolean): void {
  const root = document.documentElement;
  if (!root) return;

  const themeId = skin.mode === "light" ? "ai00-x-light" : "ai00-x-dark";
  root.setAttribute("data-theme", themeId);
  root.setAttribute("data-theme-type", skin.mode);
  for (const [attr, val] of Object.entries(skinAttributes(skin))) {
    root.setAttribute(attr, val);
  }

  let style = document.getElementById(USER_SKIN_STYLE_ID) as HTMLStyleElement | null;
  if (!isBuiltin) {
    if (!style) {
      style = document.createElement("style");
      style.id = USER_SKIN_STYLE_ID;
      document.head.appendChild(style);
    }
    style.textContent = skinCss(skin, `html[data-skin='${skin.id}']`, {
      resolveAsset: resolveTemplateAsset,
    });
  } else if (style) {
    style.remove();
  }

  writeStorage(SKIN_STORAGE_KEY, skin.id);
  writeStorage(SKIN_MODE_STORAGE_KEY, skin.mode);
  writeStorage(THEME_SELECTION_STORAGE_KEY, themeId);
  try {
    window.dispatchEvent(new CustomEvent(SKIN_CHANGED_EVENT, { detail: skin.id }));
  } catch {
    /* 事件派发失败不影响皮肤应用 */
  }
}

/** 可用皮肤列表（内置 + 后端保存的用户皮肤），供标题栏皮肤菜单使用。 */
export async function getLoaderSkins(): Promise<Skin[]> {
  const fallbackMode = readMirrorMode() ?? systemPreferredMode();
  const { skins } = await loadAvailableSkins(fallbackMode);
  return skins;
}

/**
 * 切换 loader 皮肤：本地立即生效 → 写回后端 themes.skin（与 web-ui ThemeService
 * 同一持久化键）→ 广播给已打开的其他窗口（与 SettingsSyncService 同频道同消息格式）。
 */
export async function setLoaderSkin(id: string): Promise<void> {
  await syncLoaderTheme({ explicitSkinId: id });
  if (isTauriEnv()) {
    try {
      await invoke("set_config", { request: { path: "themes.skin", value: id } });
    } catch (error) {
      console.warn("[theme] persist skin selection failed:", error);
    }
  }
  try {
    const channel = new BroadcastChannel(SETTINGS_SYNC_CHANNEL);
    channel.postMessage({ type: "skin:changed", source: "loader", payload: id });
    channel.close();
  } catch {
    /* BroadcastChannel 不可用时依赖 storage / focus 同步 */
  }
}

export async function syncLoaderTheme(options?: {
  preferStorage?: boolean;
  explicitSkinId?: string;
}): Promise<void> {
  const fallbackMode = readMirrorMode() ?? systemPreferredMode();
  const { skins, builtinIds } = await loadAvailableSkins(fallbackMode);

  const normalize = (raw: unknown): Skin | undefined => {
    if (typeof raw !== "string" || !raw) return undefined;
    const id = LEGACY_SKIN_ALIAS[raw] ?? raw;
    return skins.find((s) => s.id === id);
  };

  const explicit = normalize(options?.explicitSkinId);
  const fromStorage = normalize(readStorage(SKIN_STORAGE_KEY));
  const fromConfig = normalize(await getConfigValue("themes.skin"));

  const resolved =
    explicit ??
    (options?.preferStorage ? fromStorage ?? fromConfig : fromConfig ?? fromStorage) ??
    skins.find((s) => s.id === defaultSkinForMode(fallbackMode)) ??
    builtinSkins[0];

  if (resolved) {
    applySkinToDocument(resolved, builtinIds.has(resolved.id));
  }
}

export function initLoaderTheme(): void {
  if (initialized || typeof document === "undefined") return;
  initialized = true;

  // 首帧同步补齐内置皮肤的形态/动效属性（data-buttons / data-radius / data-motion）
  const fallbackMode = readMirrorMode() ?? systemPreferredMode();
  const rawMirror = readStorage(SKIN_STORAGE_KEY);
  const mappedMirror = rawMirror ? LEGACY_SKIN_ALIAS[rawMirror] ?? rawMirror : null;
  const initialBuiltin =
    (mappedMirror ? builtinSkins.find((s) => s.id === mappedMirror) : undefined) ??
    (!mappedMirror
      ? builtinSkins.find((s) => s.id === defaultSkinForMode(fallbackMode))
      : undefined);
  if (initialBuiltin) {
    applySkinToDocument(initialBuiltin, true);
  }

  // 异步对齐后端持久化配置与用户自定义皮肤
  void syncLoaderTheme();

  try {
    const channel = new BroadcastChannel(SETTINGS_SYNC_CHANNEL);
    channel.onmessage = (event: MessageEvent<SettingsSyncMessage>) => {
      const msg = event.data;
      if (msg?.type === "skin:changed" || msg?.type === "skins:changed") {
        const nextId = typeof msg.payload === "string" ? msg.payload : undefined;
        void syncLoaderTheme({ explicitSkinId: nextId });
      }
    };
  } catch {
    /* BroadcastChannel 不可用时退化为 storage / focus 同步 */
  }

  window.addEventListener("storage", (event) => {
    if (event.key === SKIN_STORAGE_KEY && event.newValue) {
      void syncLoaderTheme({ preferStorage: true, explicitSkinId: event.newValue });
    }
  });

  const resyncOnVisible = () => {
    if (document.visibilityState === "hidden") return;
    void syncLoaderTheme({ preferStorage: true });
  };
  window.addEventListener("focus", resyncOnVisible);
  document.addEventListener("visibilitychange", resyncOnVisible);
}
