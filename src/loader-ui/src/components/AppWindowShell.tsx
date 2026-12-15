/**
 * AppWindowShell — loader 窗口的统一自绘标题栏外壳。
 *
 * 与 web-ui 标准应用窗口的 WindowTitleBar 同构（无边框窗口 decorations:false）：
 *
 *   ┌─ 窗口（直角矩形，DWM 系统阴影由 builder 默认 shadow(true) 提供）
 *   │ [灵印(动态)][标题][spacer 拖拽区，双击最大化][语言切换][钉住][皮肤][三键]
 *   │ [内容区：children]
 *
 * 窗口默认不置顶（钉住按钮才开启 alwaysOnTop）；皮肤切换与 web-ui ThemeService
 * 共用 themes.skin 持久化键与 BroadcastChannel 广播。
 */
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Palette, Pin } from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  BrandMark,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@ai00-x/design-system";
import type { Skin } from "@ai00-x/design-system/skin";
import { getLoaderSkins, isTauriEnv, setLoaderSkin, SKIN_CHANGED_EVENT } from "@/lib/theme";
import { useI18n } from "@/lib/i18n";

export interface AppWindowShellProps {
  children: ReactNode;
}

export function AppWindowShell({ children }: AppWindowShellProps) {
  const { t, locale, setLocale } = useI18n();
  const [pinned, setPinned] = useState(false);
  const [isMaximized, setIsMaximized] = useState(false);
  const [skins, setSkins] = useState<Skin[]>([]);
  const [skinId, setSkinId] = useState(
    () => document.documentElement.getAttribute("data-skin") ?? "",
  );
  const maximizeLock = useRef(false);

  // 同步窗口初始状态（最大化 / 置顶）并监听尺寸变化
  useEffect(() => {
    if (!isTauriEnv()) return undefined;
    let disposed = false;
    let unlisten: (() => void) | undefined;
    let timer: number | undefined;
    const appWindow = getCurrentWindow();

    const sync = async () => {
      try {
        const [maximized, alwaysOnTop] = await Promise.all([
          appWindow.isMaximized(),
          appWindow.isAlwaysOnTop(),
        ]);
        if (disposed) return;
        setIsMaximized(maximized);
        setPinned(alwaysOnTop);
      } catch {
        /* 窗口 API 不可用时保持默认态 */
      }
    };

    void sync();
    appWindow
      .onResized(() => {
        if (timer !== undefined) window.clearTimeout(timer);
        timer = window.setTimeout(() => {
          void sync();
        }, 120);
      })
      .then((stop) => {
        if (disposed) stop();
        else unlisten = stop;
      })
      .catch(() => {
        /* ignore */
      });

    return () => {
      disposed = true;
      if (timer !== undefined) window.clearTimeout(timer);
      unlisten?.();
    };
  }, []);

  // 加载可用皮肤列表（内置 + 用户皮肤）
  useEffect(() => {
    let disposed = false;
    getLoaderSkins()
      .then((list) => {
        if (!disposed) setSkins(list);
      })
      .catch((error) => {
        console.warn("[AppWindowShell] load skins failed:", error);
      });
    return () => {
      disposed = true;
    };
  }, []);

  // 跟随跨窗口/后端同步的皮肤变化（含本窗口切换后的事件）
  useEffect(() => {
    const onSkinChanged = (event: Event) => {
      const next = (event as CustomEvent<string>).detail;
      if (typeof next === "string" && next) setSkinId(next);
    };
    window.addEventListener(SKIN_CHANGED_EVENT, onSkinChanged);
    return () => window.removeEventListener(SKIN_CHANGED_EVENT, onSkinChanged);
  }, []);

  const handleMinimize = useCallback(() => {
    if (!isTauriEnv()) return;
    void getCurrentWindow().minimize().catch(() => {});
  }, []);

  const handleToggleMaximize = useCallback(async () => {
    if (!isTauriEnv() || maximizeLock.current) return;
    maximizeLock.current = true;
    try {
      const appWindow = getCurrentWindow();
      const maximized = await appWindow.isMaximized();
      if (maximized) {
        await appWindow.unmaximize();
      } else {
        await appWindow.maximize();
      }
      setIsMaximized(!maximized);
    } catch (error) {
      console.warn("[AppWindowShell] toggle maximize failed:", error);
    } finally {
      window.setTimeout(() => {
        maximizeLock.current = false;
      }, 200);
    }
  }, []);

  const handleClose = useCallback(() => {
    if (!isTauriEnv()) return;
    void getCurrentWindow().close().catch(() => {});
  }, []);

  const handleTogglePin = useCallback(async () => {
    if (!isTauriEnv()) return;
    const next = !pinned;
    try {
      await getCurrentWindow().setAlwaysOnTop(next);
      setPinned(next);
    } catch (error) {
      console.warn("[AppWindowShell] toggle always-on-top failed:", error);
    }
  }, [pinned]);

  const handleSelectSkin = useCallback(async (value: string) => {
    setSkinId(value);
    try {
      await setLoaderSkin(value);
    } catch (error) {
      console.warn("[AppWindowShell] switch skin failed:", error);
    }
  }, []);

  return (
    <div className="app-window-shell">
      <div className="app-window-titlebar">
        <BrandMark variant="seal" size={24} animated className="app-window-titlebar__brand" />
        <span className="app-window-titlebar__title">{t("appName")}</span>
        <div
          className="app-window-titlebar__spacer"
          data-tauri-drag-region
          onDoubleClick={() => void handleToggleMaximize()}
        />
        <div className="app-window-titlebar__actions">
          <button
            type="button"
            className="app-window-titlebar__lang-btn"
            onClick={() => setLocale(locale === "zh" ? "en" : "zh")}
            aria-label={t("switchLanguage")}
            title={t("switchLanguage")}
          >
            {locale === "zh" ? "EN" : "中"}
          </button>
        </div>
        <div className="app-window-titlebar__tools">
          <button
            type="button"
            className={`app-window-titlebar__tool-btn${pinned ? " is-active" : ""}`}
            title={pinned ? t("unpinWindow") : t("pinWindow")}
            aria-label={pinned ? t("unpinWindow") : t("pinWindow")}
            aria-pressed={pinned}
            onClick={() => void handleTogglePin()}
          >
            <Pin size={16} />
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <button
                type="button"
                className="app-window-titlebar__tool-btn"
                title={t("skinTooltip")}
                aria-label={t("skinTooltip")}
              >
                <Palette size={16} />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuLabel>{t("skin")}</DropdownMenuLabel>
              <DropdownMenuRadioGroup
                value={skinId}
                onValueChange={(value) => void handleSelectSkin(value)}
              >
                {skins.map((skin) => (
                  <DropdownMenuRadioItem key={skin.id} value={skin.id}>
                    {skin.name}
                  </DropdownMenuRadioItem>
                ))}
              </DropdownMenuRadioGroup>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
        <div className="app-window-controls">
          <button
            type="button"
            className="app-window-controls__btn"
            aria-label={t("minimize")}
            title={t("minimize")}
            onClick={handleMinimize}
          >
            <svg width="10" height="10" viewBox="0 0 14 14" fill="none" aria-hidden="true">
              <line x1="3" y1="7" x2="11" y2="7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>
          <button
            type="button"
            className="app-window-controls__btn"
            aria-label={isMaximized ? t("restore") : t("maximize")}
            title={isMaximized ? t("restore") : t("maximize")}
            onClick={() => void handleToggleMaximize()}
          >
            {isMaximized ? (
              <svg width="10" height="10" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                <path
                  d="M4 4 L4 1.5 Q4 1 4.5 1 L10.5 1 Q11 1 11 1.5 L11 7.5 Q11 8 10.5 8 L8 8"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <rect
                  x="1"
                  y="4"
                  width="7"
                  height="7"
                  rx="0.5"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            ) : (
              <svg width="10" height="10" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                <rect
                  x="2"
                  y="2"
                  width="8"
                  height="8"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </button>
          <button
            type="button"
            className="app-window-controls__btn app-window-controls__btn--close"
            aria-label={t("close")}
            title={t("close")}
            onClick={handleClose}
          >
            <svg width="10" height="10" viewBox="0 0 14 14" fill="none" aria-hidden="true">
              <line x1="3" y1="3" x2="11" y2="11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
              <line x1="11" y1="3" x2="3" y2="11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>
        </div>
      </div>
      <div className="app-window-shell__content">{children}</div>
    </div>
  );
}
