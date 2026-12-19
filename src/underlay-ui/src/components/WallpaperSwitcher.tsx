import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Check, Palette, X } from 'lucide-react';
import { Button } from '@ai00-x/design-system/react';
import { useBackground } from './DynamicBackground';
import { storage } from '../lib/storage';
import { useDesktopInsets } from '../desktop/useDesktopInsets';
import './WallpaperSwitcher.css';

interface WallpaperProjectItem {
  id: string;
  name: string;
  projectPath?: string;
}

const LABELS = {
  zh: {
    trigger: '切换壁纸',
    title: '切换壁纸',
    close: '关闭',
    defaultBackground: '晴岚河谷',
    cliffBackground: '云崖飞瀑',
    defaultHint: '内置 · 不可编辑',
    projects: '动态背景工程',
    loading: '正在读取壁纸列表…',
    empty: '还没有自定义壁纸，去动态背景工作台创建一个吧。',
    openWorkbench: '打开动态背景工作台…',
    applyFailed: '切换壁纸失败',
    listFailed: '读取壁纸列表失败',
    openFailed: '打开工作台失败',
  },
  en: {
    trigger: 'Wallpaper',
    title: 'Switch wallpaper',
    close: 'Close',
    defaultBackground: 'Sunlit Valley',
    cliffBackground: 'Misty Falls',
    defaultHint: 'Built-in · not editable',
    projects: 'Wallpaper projects',
    loading: 'Loading wallpapers…',
    empty: 'No custom wallpapers yet. Create one in the Dynamic Backgrounds workbench.',
    openWorkbench: 'Open Dynamic Backgrounds workbench…',
    applyFailed: 'Failed to switch wallpaper',
    listFailed: 'Failed to load wallpapers',
    openFailed: 'Failed to open workbench',
  },
} as const;

const DEFAULT_ID = '__default__';

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return typeof error === 'string' ? error : String(error);
}

export function WallpaperSwitcher() {
  const { config, cliff, selectCliff } = useBackground();
  const insets = useDesktopInsets();
  const bottomClearance = insets.available ? insets.bottom : 0;
  const rootRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [projects, setProjects] = useState<WallpaperProjectItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [english, setEnglish] = useState(() => document.documentElement.lang.startsWith('en'));

  const t = LABELS[english ? 'en' : 'zh'];

  useEffect(() => {
    let mounted = true;
    const apply = (value: string | null) => {
      if (mounted && value) setEnglish(value.startsWith('en'));
    };
    void storage.get('ai00-x-locale').then(apply).catch(() => {});
    const unlisten = storage.onChanged((e) => {
      if (e.key === 'ai00-x-locale') apply(e.value);
    });
    return () => {
      mounted = false;
      void unlisten.then((fn) => fn()).catch(() => {});
    };
  }, []);

  const activeProjectId = useMemo(() => {
    const slot = config.default;
    if (slot.type !== 'web') return null;
    const src = typeof slot.config?.src === 'string' ? slot.config.src : '';
    const match = /\/wallpaper\/projects\/([^/?#]+)\/index\.html/.exec(src);
    return match ? decodeURIComponent(match[1]) : null;
  }, [config.default]);

  const isDefaultActive = config.default.type === 'default' || !activeProjectId;

  const loadProjects = useCallback(async () => {
    setLoading(true);
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      const list = await invoke<WallpaperProjectItem[]>('list_workspace_wallpaper_projects');
      setProjects(Array.isArray(list) ? list : []);
    } catch (err) {
      setProjects([]);
      setError(`${t.listFailed}: ${errorMessage(err)}`);
    } finally {
      setLoading(false);
    }
  }, [t.listFailed]);

  useEffect(() => {
    if (!open) return;
    setError('');
    void loadProjects();
  }, [open, loadProjects]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: Event) => {
      const target = event.target as Node | null;
      if (target && rootRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const switchToDefault = useCallback(async (useCliff: boolean) => {
    if (busyId) return;
    setBusyId(DEFAULT_ID);
    setError('');
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      await invoke('clear_workspace_wallpaper_from_desktop');
      selectCliff(useCliff);
      setOpen(false);
    } catch (err) {
      setError(`${t.applyFailed}: ${errorMessage(err)}`);
    } finally {
      setBusyId(null);
    }
  }, [busyId, t.applyFailed, selectCliff]);

  const switchToProject = useCallback(
    async (project: WallpaperProjectItem) => {
      if (busyId) return;
      if (!project.projectPath) {
        setError(`${t.applyFailed}: missing project path`);
        return;
      }
      setBusyId(project.id);
      setError('');
      try {
        const { invoke } = await import('@tauri-apps/api/core');
        await invoke('apply_wallpaper_to_desktop', {
          request: { projectPath: project.projectPath, mode: null, monitorId: null },
        });
        setOpen(false);
      } catch (err) {
        setError(`${t.applyFailed}: ${errorMessage(err)}`);
      } finally {
        setBusyId(null);
      }
    },
    [busyId, t.applyFailed],
  );

  const openWorkbench = useCallback(async () => {
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      await invoke('open_app_window', { id: 'workbench' });
      setOpen(false);
    } catch (err) {
      setError(`${t.openFailed}: ${errorMessage(err)}`);
    }
  }, [t.openFailed]);

  return (
    <div ref={rootRef} className="wallpaper-switcher">
      <Button
        className="wallpaper-switch-button"
        style={bottomClearance > 0 ? { bottom: `calc(var(--size-gap-16) + var(--size-gap-10) + ${bottomClearance}px)` } : undefined}
        onClick={() => setOpen((prev) => !prev)}
        aria-label={t.trigger}
        aria-expanded={open}
        title={t.trigger}
      >
        <Palette aria-hidden="true" strokeWidth={1.5} />
        <span>{t.trigger}</span>
      </Button>

      {open && (
        <div
          className="wallpaper-switch-panel"
          style={bottomClearance > 0 ? { bottom: `calc(var(--size-gap-16) + var(--size-gap-16) + ${bottomClearance}px)` } : undefined}
          role="dialog"
          aria-label={t.title}
        >
          <div className="wallpaper-switch-panel__head">
            <span className="wallpaper-switch-panel__title">{t.title}</span>
            <button
              type="button"
              className="wallpaper-switch-panel__close"
              onClick={() => setOpen(false)}
              aria-label={t.close}
              title={t.close}
            >
              <X aria-hidden="true" strokeWidth={1.5} />
            </button>
          </div>

          <div className="wallpaper-switch-panel__list" role="listbox" aria-label={t.projects}>
            {[false, true].map(useCliff => {
              const active = isDefaultActive && cliff === useCliff;
              return (
                <button
                  key={useCliff ? 'cliff' : 'river'}
                  type="button"
                  className={`wallpaper-switch-panel__item${active ? ' is-active' : ''}`}
                  onClick={() => { void switchToDefault(useCliff); }}
                  disabled={busyId !== null}
                  role="option"
                  aria-selected={active}
                >
                  <span className="wallpaper-switch-panel__item-main">
                    <span className="wallpaper-switch-panel__item-name">{useCliff ? t.cliffBackground : t.defaultBackground}</span>
                    <span className="wallpaper-switch-panel__item-hint">{t.defaultHint}</span>
                  </span>
                  {active && <Check className="wallpaper-switch-panel__check" aria-hidden="true" strokeWidth={1.75} />}
                </button>
              );
            })}

            {loading && <p className="wallpaper-switch-panel__note">{t.loading}</p>}
            {!loading && projects.length === 0 && !error && (
              <p className="wallpaper-switch-panel__note">{t.empty}</p>
            )}
            {!loading &&
              projects.map((project) => {
                const active = project.id === activeProjectId;
                return (
                  <button
                    key={project.id}
                    type="button"
                    className={`wallpaper-switch-panel__item${active ? ' is-active' : ''}`}
                    onClick={() => { void switchToProject(project); }}
                    disabled={busyId !== null}
                    role="option"
                    aria-selected={active}
                  >
                    <span className="wallpaper-switch-panel__item-main">
                      <span className="wallpaper-switch-panel__item-name">{project.name || project.id}</span>
                    </span>
                    {active && <Check className="wallpaper-switch-panel__check" aria-hidden="true" strokeWidth={1.75} />}
                  </button>
                );
              })}
          </div>

          {error && <p className="wallpaper-switch-panel__error">{error}</p>}

          <div className="wallpaper-switch-panel__foot">
            <button type="button" className="wallpaper-switch-panel__link" onClick={() => { void openWorkbench(); }}>
              {t.openWorkbench}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
