/**
 * 皮肤编辑器（规范 v1.2 第四节）：调单档种子色 → 界面实时预览 → 对比度体检通过才可保存。
 * 一份皮肤 = 单档（暗或亮）种子 + 字体 + 圆角/按钮/动效档；其余 token 全部自动派生。
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ImagePlus, Trash2 } from 'lucide-react';
import { Button, Input, Modal } from '@/component-library';
import { themeService } from '@/infrastructure/theme';
import {
  BUTTON_SHAPES,
  checkSkin,
  FONT_CATALOG,
  MOTION_LEVELS,
  OPTIONAL_SEEDS,
  RADIUS_PRESETS,
  REQUIRED_SEEDS,
  SURFACE_SLOTS,
  completeSeeds,
  type FontId,
  type SeedKey,
  type Skin,
  type SurfaceLayerConfig,
  type SurfaceSlot,
} from '@ai00-x/design-system/skin';

const SEED_LABEL: Record<SeedKey, string> = {
  bg: '底色',
  surface: '面板',
  ink: '正文',
  muted: '次要文字',
  accent: '交互色',
  accentInk: '交互色上的字',
  mark: '高亮笔',
  markInk: '高亮笔上的字',
  success: '成功',
  warning: '警告',
  error: '错误',
  info: '提示',
};
const RADIUS_LABEL = { sharp: '利落', soft: '柔和', round: '圆润' } as const;
const BUTTON_LABEL = { solid: '实心', pill: '药丸', tonal: '浅底' } as const;
const MOTION_LABEL = { full: '完整', reduced: '只变色' } as const;
const SLOT_LABEL: Record<SurfaceSlot, string> = {
  welcome: '欢迎舞台',
  app: '应用主背景',
  shell: '标题栏外壳',
  nav: '导航侧栏',
  composer: '对话输入区',
  card: '卡片表面',
  modal: '弹窗浮层',
};

export interface SkinEditorProps {
  /** 以此为起点（内置皮肤会被复制为新 id） */
  base: Skin;
  isOpen: boolean;
  onClose: () => void;
  onSaved: (skin: Skin) => void;
}

function slug(name: string): string {
  const s = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return s.length >= 2 ? s.slice(0, 40) : `skin-${Date.now().toString(36)}`;
}

export function SkinEditor({ base, isOpen, onClose, onSaved }: SkinEditorProps) {
  const { t } = useTranslation('settings/basics');
  const forking = themeService.isBuiltinSkin(base.id);
  const [draft, setDraft] = useState<Skin>(() => fork(base, forking));
  const [tab, setTab] = useState<'palette' | 'surfaces'>('palette');
  const [activeSlot, setActiveSlot] = useState<SurfaceSlot>('welcome');
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const imageInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (isOpen) {
      setDraft(fork(base, forking));
      setTab('palette');
      setActiveSlot('welcome');
      setError(null);
    }
  }, [isOpen, base, forking]);

  // 实时预览：编辑期间整个界面套用草稿；关闭即恢复
  useEffect(() => {
    if (!isOpen) return;
    themeService.previewSkin(draft);
    return () => themeService.previewSkin(null);
  }, [isOpen, draft]);

  const issues = useMemo(() => checkSkin(draft), [draft]);
  const errors = issues.filter((i) => i.level === 'error');
  const seeds = completeSeeds(draft.seeds, draft.mode);

  const setSeed = (key: SeedKey, value: string) =>
    setDraft((d) => ({ ...d, seeds: { ...d.seeds, [key]: value } }));
  const patch = (p: Partial<Skin>) => setDraft((d) => ({ ...d, ...p }));
  const patchSurface = (slot: SurfaceSlot, next: Partial<SurfaceLayerConfig> | null) => {
    setDraft((d) => {
      const surfaces = { ...(d.surfaces ?? {}) };
      if (next === null) {
        delete surfaces[slot];
      } else {
        const merged: SurfaceLayerConfig = { ...(surfaces[slot] ?? {}), ...next };
        if (!merged.image && !merged.gradient) delete surfaces[slot];
        else surfaces[slot] = merged;
      }
      return { ...d, surfaces: Object.keys(surfaces).length ? surfaces : undefined };
    });
  };
  const handlePickSlotImage = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        const current = draft.surfaces?.[activeSlot];
        patchSurface(activeSlot, {
          image: reader.result,
          size: current?.size ?? 'cover',
          repeat: current?.repeat ?? 'no-repeat',
          opacity: current?.opacity ?? 0.25,
        });
      }
    };
    reader.readAsDataURL(file);
  };

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const saved = await themeService.saveUserSkin(draft);
      onSaved(saved);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title={forking ? t('skins.editor.newTitle', { defaultValue: '新建皮肤' }) : t('skins.editor.editTitle', { defaultValue: '编辑皮肤' })}
      size="large"
      closeOnOverlayClick={false}
    >
      <div className="skin-editor">
        <div className="skin-editor__meta">
          <Input
            label={t('skins.editor.name', { defaultValue: '名称' })}
            value={draft.name}
            onChange={(e) => patch({ name: e.target.value, id: forking ? slug(e.target.value) : draft.id })}
          />
          <Input
            label={t('skins.editor.author', { defaultValue: '作者' })}
            value={draft.author ?? ''}
            onChange={(e) => patch({ author: e.target.value || undefined })}
          />
        </div>

        <div className="skin-editor__tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'palette'}
            className={`skin-editor__option${tab === 'palette' ? ' is-active' : ''}`}
            onClick={() => setTab('palette')}
          >
            {t('skins.editor.tabPalette', { defaultValue: '色彩与形态' })}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'surfaces'}
            className={`skin-editor__option${tab === 'surfaces' ? ' is-active' : ''}`}
            onClick={() => setTab('surfaces')}
          >
            {t('skins.editor.tabSurfaces', { defaultValue: '部件背景与材质' })}
          </button>
        </div>

        {tab === 'palette' ? (
          <>
            <div className="skin-editor__seeds">
              {[...REQUIRED_SEEDS, ...OPTIONAL_SEEDS].map((key) => (
                <label key={key} className="skin-editor__seed">
                  <input
                    type="color"
                    value={seeds[key]}
                    onChange={(e) => setSeed(key, e.target.value)}
                    aria-label={SEED_LABEL[key]}
                  />
                  <span className="skin-editor__seed-label">{SEED_LABEL[key]}</span>
                  <span className="skin-editor__seed-hex">{seeds[key]}</span>
                </label>
              ))}
            </div>

            <div className="skin-editor__shape">
              <Segmented
                label={t('skins.editor.mode', { defaultValue: '档位' })}
                value={draft.mode}
                options={['dark', 'light'] as const}
                labels={{
                  dark: t('appearance.darkMode', { defaultValue: '暗色' }),
                  light: t('appearance.lightMode', { defaultValue: '亮色' }),
                }}
                onChange={(mode) => patch({ mode })}
              />
              <Segmented
                label={t('skins.editor.radius', { defaultValue: '圆角' })}
                value={draft.shape.radius}
                options={Object.keys(RADIUS_PRESETS) as Array<keyof typeof RADIUS_PRESETS>}
                labels={RADIUS_LABEL}
                onChange={(radius) => patch({ shape: { ...draft.shape, radius } })}
              />
              <Segmented
                label={t('skins.editor.buttons', { defaultValue: '按钮' })}
                value={draft.shape.buttons}
                options={[...BUTTON_SHAPES]}
                labels={BUTTON_LABEL}
                onChange={(buttons) => patch({ shape: { ...draft.shape, buttons } })}
              />
              <Segmented
                label={t('skins.editor.motion', { defaultValue: '动效' })}
                value={draft.motion}
                options={[...MOTION_LEVELS]}
                labels={MOTION_LABEL}
                onChange={(motion) => patch({ motion })}
              />
              {(['display', 'text', 'mono'] as const).map((k) => (
                <Segmented
                  key={k}
                  label={{ display: '标题字体', text: '正文字体', mono: '等宽字体' }[k]}
                  value={draft.type[k]}
                  options={(Object.keys(FONT_CATALOG) as FontId[]).filter((id) =>
                    k === 'mono' ? FONT_CATALOG[id].role === 'mono' : FONT_CATALOG[id].role !== 'mono',
                  )}
                  labels={Object.fromEntries(Object.entries(FONT_CATALOG).map(([id, f]) => [id, f.name])) as Record<FontId, string>}
                  onChange={(v) => patch({ type: { ...draft.type, [k]: v } })}
                />
              ))}
            </div>
          </>
        ) : (
          <div className="skin-editor__surfaces">
            <div className="skin-editor__segmented" role="radiogroup" aria-label="部件槽位">
              <span className="skin-editor__segmented-label">部件</span>
              <div className="skin-editor__segmented-options">
                {SURFACE_SLOTS.map((slot) => (
                  <button
                    key={slot}
                    type="button"
                    role="radio"
                    aria-checked={activeSlot === slot}
                    className={`skin-editor__option${activeSlot === slot ? ' is-active' : ''}`}
                    onClick={() => setActiveSlot(slot)}
                  >
                    {SLOT_LABEL[slot]}
                  </button>
                ))}
              </div>
            </div>

            {(() => {
              const cfg = draft.surfaces?.[activeSlot] ?? {};
              const op = cfg.opacity ?? (cfg.image || cfg.gradient ? 0.25 : 0);
              return (
                <div className="skin-editor__surface-panel">
                  <div className="skin-editor__surface-actions">
                    <Button variant="secondary" size="small" onClick={() => imageInputRef.current?.click()}>
                      <ImagePlus size={14} />
                      {cfg.image ? '更换背景图片' : '上传背景图片'}
                    </Button>
                    {cfg.image || cfg.gradient ? (
                      <Button variant="ghost" size="small" onClick={() => patchSurface(activeSlot, null)}>
                        <Trash2 size={14} />
                        清除此部件材质
                      </Button>
                    ) : null}
                    <input
                      ref={imageInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp,image/svg+xml,image/avif"
                      hidden
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) handlePickSlotImage(file);
                        e.target.value = '';
                      }}
                    />
                  </div>

                  <div className="skin-editor__surface-row">
                    <label className="skin-editor__segmented-label" htmlFor="skin-surface-opacity">
                      透明度 ({Math.round(op * 100)}%)
                    </label>
                    <input
                      id="skin-surface-opacity"
                      type="range"
                      min={0}
                      max={100}
                      value={Math.round(op * 100)}
                      onChange={(e) => patchSurface(activeSlot, { opacity: Number(e.target.value) / 100 })}
                    />
                  </div>

                  <Segmented
                    label="填充方式"
                    value={cfg.repeat === 'repeat' ? 'repeat' : cfg.size === 'contain' ? 'contain' : 'cover'}
                    options={['cover', 'contain', 'repeat'] as const}
                    labels={{ cover: '铺满裁切', contain: '完整适配', repeat: '纹理平铺' }}
                    onChange={(mode) => {
                      if (mode === 'repeat') patchSurface(activeSlot, { repeat: 'repeat', size: '160px 160px' });
                      else patchSurface(activeSlot, { repeat: 'no-repeat', size: mode });
                    }}
                  />

                  <Input
                    label="保护遮罩 (Scrim，可选 CSS 颜色或渐变)"
                    value={cfg.scrim ?? ''}
                    placeholder="例如 rgba(14, 15, 18, 0.55)"
                    onChange={(e) => patchSurface(activeSlot, { scrim: e.target.value || undefined })}
                  />
                </div>
              );
            })()}
          </div>
        )}

        <ul className="skin-editor__issues" aria-live="polite">
          {issues.length === 0 ? (
            <li className="skin-editor__issue skin-editor__issue--ok">{t('skins.editor.ok', { defaultValue: '对比度全部合格' })}</li>
          ) : (
            issues.map((i) => (
              <li key={`${i.mode}-${i.label}`} className={`skin-editor__issue skin-editor__issue--${i.level}`}>
                {i.mode === 'dark' ? t('appearance.darkMode') : t('appearance.lightMode')} · {i.label}{' '}
                <span className="skin-editor__ratio">{i.ratio.toFixed(2)} / {i.min}</span>
              </li>
            ))
          )}
        </ul>
        {error ? <p className="skin-editor__error">{error}</p> : null}

        <div className="skin-editor__actions">
          <Button variant="ghost" onClick={onClose}>
            {t('skins.editor.cancel', { defaultValue: '取消' })}
          </Button>
          <Button variant="primary" disabled={errors.length > 0 || !draft.name.trim()} isLoading={saving} onClick={() => void save()}>
            {t('skins.editor.save', { defaultValue: '保存皮肤' })}
          </Button>
        </div>
      </div>
    </Modal>
  );
}

function fork(base: Skin, asNew: boolean): Skin {
  const copy: Skin = JSON.parse(JSON.stringify(base));
  if (!asNew) return copy;
  return {
    ...copy,
    id: `${base.id}-copy-${Date.now().toString(36).slice(-4)}`,
    name: `${base.name}（我的）`,
    source: `基于 ${base.id}`,
    author: undefined,
  };
}

interface SegmentedProps<T extends string> {
  label: string;
  value: T;
  options: readonly T[];
  labels: Record<T, string>;
  onChange: (v: T) => void;
}

function Segmented<T extends string>({ label, value, options, labels, onChange }: SegmentedProps<T>) {
  return (
    <div className="skin-editor__segmented" role="radiogroup" aria-label={label}>
      <span className="skin-editor__segmented-label">{label}</span>
      <div className="skin-editor__segmented-options">
        {options.map((o) => (
          <button
            key={o}
            type="button"
            role="radio"
            aria-checked={value === o}
            className={`skin-editor__option${value === o ? ' is-active' : ''}`}
            onClick={() => onChange(o)}
          >
            {labels[o]}
          </button>
        ))}
      </div>
    </div>
  );
}

export default SkinEditor;
