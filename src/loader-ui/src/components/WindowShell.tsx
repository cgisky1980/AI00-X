/**
 * WindowShell — loader 窗口的统一框架。
 *
 * 与其他窗口（web-ui `infrastructure/windows/WindowTitleBar`）共用同一套 chrome：
 *   标题栏（灵印 + 标题 + 拖拽区 + 右侧工具 + 窗口三键）+ 内容区
 *
 * 对应窗口参数（`src/apps/desktop/tauri.conf.json` 的 loader 窗口）已与
 * `packages/shared/app-windows.json` 的标准应用窗口对齐：无边框、不透明、
 * 系统阴影（DWM）、默认不置顶。因此页面不再自绘「悬浮卡 + 透明 gutter」，
 * 框架统一由本组件提供。
 *
 * 置顶改为显式操作（与标准窗口标题栏的钉住按钮同义），不再默认常驻顶层。
 */
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { BrandMark } from '@ai00-x/design-system/react';
import { WindowControls, setComponentLabels } from '@ai00-x/design-system/web';
import { i18n, useI18n } from '@/lib/i18n';
import './WindowShell.css';

// 包组件文案接入 loader 自己的 i18n（动态 getter：切语言后重新取值）
setComponentLabels({
  'windowControls.minimize': () => i18n.t('windowMinimize'),
  'windowControls.maximize': () => i18n.t('windowMaximize'),
  'windowControls.restore': () => i18n.t('windowRestore'),
  'windowControls.close': () => i18n.t('windowClose'),
});

export interface WindowShellProps {
  children: ReactNode;
}

/** 纯浏览器预览（`pnpm dev:loader`）没有 Tauri 窗口 API，控件降级为无操作。 */
const isTauriRuntime = (): boolean =>
  typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;

export function WindowShell({ children }: WindowShellProps) {
  const { t, locale, setLocale } = useI18n();
  const [isMaximized, setIsMaximized] = useState(false);

  // 最大化态跟随窗口尺寸变化（双击标题栏 / 三键 / 系统贴边都能同步图标）
  useEffect(() => {
    if (!isTauriRuntime()) return;
    const appWindow = getCurrentWindow();
    let unlisten: (() => void) | undefined;
    let disposed = false;

    const sync = () => {
      void appWindow.isMaximized().then(setIsMaximized).catch(() => undefined);
    };

    sync();
    void appWindow
      .onResized(sync)
      .then((fn) => {
        if (disposed) fn();
        else unlisten = fn;
      })
      .catch(() => undefined);

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const handleMinimize = useCallback(() => {
    if (!isTauriRuntime()) return;
    void getCurrentWindow().minimize().catch(() => undefined);
  }, []);

  const handleMaximize = useCallback(() => {
    if (!isTauriRuntime()) return;
    void getCurrentWindow().toggleMaximize().catch(() => undefined);
  }, []);

  const handleClose = useCallback(() => {
    if (!isTauriRuntime()) return;
    void getCurrentWindow().close().catch(() => undefined);
  }, []);

  return (
    <div className="loader-window-shell">
      <div className="loader-window-shell__titlebar">
        <BrandMark variant="seal" size={24} animated className="loader-window-shell__brand" />
        <span className="loader-window-shell__title">{t('appName')}</span>
        <div
          className="loader-window-shell__drag"
          data-tauri-drag-region
          onDoubleClick={handleMaximize}
        />
        <div className="loader-window-shell__actions">
          <button
            type="button"
            onClick={() => setLocale(locale === 'zh' ? 'en' : 'zh')}
            className="loader-window-shell__lang"
            aria-label={t('languageSwitch')}
            title={t('languageSwitch')}
          >
            {locale === 'zh' ? 'EN' : '中'}
          </button>
        </div>
        <div className="loader-window-shell__window-controls">
          <WindowControls
            onMinimize={handleMinimize}
            onMaximize={handleMaximize}
            onClose={handleClose}
            isMaximized={isMaximized}
          />
        </div>
      </div>
      <div className="loader-window-shell__content">{children}</div>
    </div>
  );
}
