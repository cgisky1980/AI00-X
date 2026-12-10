/**
 * IslandAssistantConfig — 设置 → 灵动岛（助手 / 诊断）。
 *
 * 助手页：岛开关、人设、播报偏好、四类模板、试听、恢复默认、个人叫法、
 * 学习记录与灵动岛来源的长期偏好。
 * 诊断页：只读展示 JEV、TTS、麦克风与最近语音意图。
 */
import { ModelSelector } from '@/shared/components/ModelSelector';
import { islandModelKey } from '@/tools/island/store/islandDispatch';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { Edit2, Eye, EyeOff, Play, RefreshCw, Square, Trash2 } from 'lucide-react';
import { Alert, Button, IconButton, Input, Select, Switch, Textarea } from '@/component-library';
import {
  ConfigPageContent,
  ConfigPageHeader,
  ConfigPageLayout,
  ConfigPageRow,
  ConfigPageSection,
} from './common';
import {
  setIslandEnabled,
  useIslandEnabled,
} from '../../../tools/island/store/islandSettings';
import {
  DEFAULT_ISLAND_PERSONA,
  resetIslandPersona,
  saveIslandPersona,
  useIslandPersona,
  type IslandPersonaConfig,
  type IslandPersonaKind,
} from '../../../tools/island/store/islandPersona';
import {
  clearLearningEvents,
  forgetAlias,
  learningLabels,
  listAliases,
  listLearningEvents,
  type AliasEntry,
  type LearningEvent,
} from '../../../tools/island/store/desktop';
import {
  addMemory,
  deleteMemory,
  getAllMemories,
  toggleMemory,
  updateMemory,
  type AIMemory,
} from '../../api/aiMemoryApi';
import { playReply } from '../../../tools/island/hooks/localVoice';
import { readIslandDiagnostics, type IslandIntentDiagnostic } from '../../../tools/island/store/islandDiagnostics';
import type { SpeakerInfo } from '../../../tools/vrm/types';
import './IslandAssistantConfig.scss';

const FALLBACK_SPEAKERS: SpeakerInfo[] = [{ id: 'female/0024', name: '云静姝', gender: 'female', age: 'thirties' }];

// 与 chat state 训练口径一致：14 种性格（默认=简洁）。旧值「温和/干练」
// 由 islandPersona 的 normalizeChatTone 迁移到「温柔/简洁」。
const TONE_VALUES = ['简洁', '傲娇', '温柔', '活泼', '高冷', '腹黑', '天然呆', '毒舌', '元气', '慵懒', '调皮', '忠诚', '知性', '治愈'] as const;
const TONE_LABEL_KEYS: Record<(typeof TONE_VALUES)[number], string> = {
  简洁: 'concise',
  傲娇: 'tsundere',
  温柔: 'gentle',
  活泼: 'lively',
  高冷: 'aloof',
  腹黑: 'scheming',
  天然呆: 'airhead',
  毒舌: 'sharpTongue',
  元气: 'energetic',
  慵懒: 'lazy',
  调皮: 'playful',
  忠诚: 'loyal',
  知性: 'intellectual',
  治愈: 'healing',
};

type TemplateKind = IslandPersonaKind;

// ----- 助手页 -----

export const IslandAssistantPage: React.FC = () => {
  const { t } = useTranslation('settings');
  const enabled = useIslandEnabled();
  const persona = useIslandPersona();
  const [model, setModel] = useState(() => localStorage.getItem(islandModelKey) ?? undefined);
  function chooseModel(value?: string) {
    if (value) localStorage.setItem(islandModelKey, value);
    else localStorage.removeItem(islandModelKey);
    setModel(value);
  }
  const [speakers, setSpeakers] = useState<SpeakerInfo[]>(FALLBACK_SPEAKERS);
  const [flash, setFlashState] = useState('');
  const flashMessage = (text: string) => {
    setFlashState(text);
    window.setTimeout(() => setFlashState(''), 2500);
  };
  const [resetConfirm, setResetConfirm] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const previewRef = useRef<AbortController | null>(null);
  const [aliases, setAliases] = useState<AliasEntry[]>([]);
  const [learning, setLearning] = useState<LearningEvent[]>([]);
  const [clearLearningConfirm, setClearLearningConfirm] = useState(false);
  const [memories, setMemories] = useState<AIMemory[]>([]);
  const [memoryLoading, setMemoryLoading] = useState(true);
  const [memoryError, setMemoryError] = useState('');
  const [editingMemoryId, setEditingMemoryId] = useState<string>();
  const [editingContent, setEditingContent] = useState('');
  const [undoMemory, setUndoMemory] = useState<AIMemory>();

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const list = isTauri() ? await invoke<SpeakerInfo[]>('get_speakers') : [];
        if (!cancelled) setSpeakers(list.length ? list : FALLBACK_SPEAKERS);
      } catch {
        if (!cancelled) setSpeakers(FALLBACK_SPEAKERS);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadAliases = useCallback(async () => {
    try {
      setAliases(await listAliases());
    } catch {
      setAliases([]);
    }
  }, []);

  const loadLearning = useCallback(async () => {
    try {
      setLearning(await listLearningEvents());
    } catch {
      setLearning([]);
    }
  }, []);

  const loadMemories = useCallback(async () => {
    setMemoryLoading(true);
    setMemoryError('');
    try {
      const all = await getAllMemories();
      setMemories(all.filter(memory => memory.tags?.includes('island')));
    } catch (error) {
      setMemoryError(t('islandAssistant.memory.loadFailed', { error: String(error) }));
    } finally {
      setMemoryLoading(false);
    }
  }, [t]);

  useEffect(() => {
    void loadAliases();
    void loadLearning();
    void loadMemories();
  }, [loadAliases, loadLearning, loadMemories]);

  useEffect(() => () => previewRef.current?.abort(), []);

  const updatePersona = (patch: Partial<IslandPersonaConfig>) => {
    saveIslandPersona({ ...persona, ...patch });
  };

  const updateTemplate = (kind: TemplateKind, value: string) => {
    saveIslandPersona({
      ...persona,
      templates: { ...persona.templates, [kind]: value },
    });
  };

  const handleReset = () => {
    if (!resetConfirm) {
      setResetConfirm(true);
      return;
    }
    resetIslandPersona();
    setResetConfirm(false);
    flashMessage(t('islandAssistant.actions.resetDone'));
  };

  const previewSpeaker = (speaker: string) => {
    if (!isTauri()) {
      flashMessage(t('islandAssistant.speech.desktopOnly'));
      return;
    }
    previewRef.current?.abort();
    const controller = new AbortController();
    previewRef.current = controller;
    setPreviewing(true);
    const text = t('islandAssistant.speech.previewText', {
      name: persona.name || DEFAULT_ISLAND_PERSONA.name,
      address: persona.address || DEFAULT_ISLAND_PERSONA.address,
    });
    void playReply(text, controller.signal, { speaker })
      .catch(() => undefined)
      .finally(() => {
        if (previewRef.current === controller) setPreviewing(false);
      });
  };

  const handlePreview = () => previewSpeaker(persona.speaker);

  const handleStopPreview = () => {
    previewRef.current?.abort();
    setPreviewing(false);
  };

  const handleForgetAlias = async (alias: AliasEntry) => {
    try {
      await forgetAlias(alias.phrase);
      await loadAliases();
      flashMessage(t('islandAssistant.aliases.forgot', { phrase: alias.phrase }));
    } catch (error) {
      flashMessage(t('islandAssistant.actions.saveFailed', { error: String(error) }));
    }
  };

  const handleClearLearning = async () => {
    if (!clearLearningConfirm) {
      setClearLearningConfirm(true);
      return;
    }
    try {
      await clearLearningEvents();
      setClearLearningConfirm(false);
      await loadLearning();
      flashMessage(t('islandAssistant.learning.cleared'));
    } catch (error) {
      flashMessage(t('islandAssistant.actions.saveFailed', { error: String(error) }));
    }
  };

  const handleToggleMemory = async (memory: AIMemory) => {
    try {
      await toggleMemory(memory.id);
      await loadMemories();
    } catch (error) {
      flashMessage(t('islandAssistant.memory.saveFailed', { error: String(error) }));
    }
  };

  const startEditMemory = (memory: AIMemory) => {
    setEditingMemoryId(memory.id);
    setEditingContent(memory.content);
  };

  const saveMemory = async (memory: AIMemory) => {
    try {
      await updateMemory({
        id: memory.id,
        title: memory.title,
        content: editingContent,
        type: memory.type,
        importance: memory.importance,
        tags: memory.tags,
        enabled: memory.enabled,
      });
      setEditingMemoryId(undefined);
      await loadMemories();
      flashMessage(t('islandAssistant.memory.saved'));
    } catch (error) {
      flashMessage(t('islandAssistant.memory.saveFailed', { error: String(error) }));
    }
  };

  const handleDeleteMemory = async (memory: AIMemory) => {
    if (!window.confirm(t('islandAssistant.memory.confirmDelete'))) return;
    try {
      await deleteMemory(memory.id);
      setUndoMemory(memory);
      await loadMemories();
      flashMessage(t('islandAssistant.memory.deleted'));
    } catch (error) {
      flashMessage(t('islandAssistant.memory.saveFailed', { error: String(error) }));
    }
  };

  const handleUndoDelete = async () => {
    if (!undoMemory) return;
    try {
      await addMemory({
        title: undoMemory.title,
        content: undoMemory.content,
        type: undoMemory.type,
        importance: undoMemory.importance,
        tags: undoMemory.tags,
      });
      setUndoMemory(undefined);
      await loadMemories();
      flashMessage(t('islandAssistant.memory.undone'));
    } catch (error) {
      flashMessage(t('islandAssistant.memory.saveFailed', { error: String(error) }));
    }
  };

  const toneOptions = TONE_VALUES.map((value) => ({
    value,
    label: t(`islandAssistant.persona.tones.${TONE_LABEL_KEYS[value]}`),
  }));
  // 音色按 preset_speakers 目录分组：female / male / unknown，组标题可折叠。
  const speakerOptions = useMemo(() => {
    const dirs = [
      { dir: 'female', label: t('islandAssistant.speech.groups.female') },
      { dir: 'male', label: t('islandAssistant.speech.groups.male') },
      { dir: 'unknown', label: t('islandAssistant.speech.groups.unknown') },
      { dir: 'dialect', label: t('islandAssistant.speech.groups.dialect') },
    ];
    const byDir = new Map<string, SpeakerInfo[]>();
    for (const speaker of speakers) {
      const dir = speaker.id.includes('/') ? speaker.id.split('/')[0] : 'unknown';
      const list = byDir.get(dir) ?? [];
      list.push(speaker);
      byDir.set(dir, list);
    }
    const options: Array<{ value: string; label: string; group?: string }> = [];
    for (const { dir, label } of dirs) {
      const list = byDir.get(dir);
      if (!list?.length) continue;
      const group = `${label} · ${list.length}`;
      for (const speaker of list) {
        options.push({ value: speaker.id, label: speaker.name || speaker.id, group });
      }
    }
    for (const [dir, list] of byDir) {
      if (dirs.some((item) => item.dir === dir)) continue;
      const group = `${dir} · ${list.length}`;
      for (const speaker of list) {
        options.push({ value: speaker.id, label: speaker.name || speaker.id, group });
      }
    }
    return options;
  }, [speakers, t]);
  const recentLearning = [...learning].sort((a, b) => b.at - a.at).slice(0, 10);

  return (
    <ConfigPageLayout className="ai00-x-island-assistant-config">
      <ConfigPageHeader
        title={t('islandAssistant.title')}
        subtitle={t('islandAssistant.subtitle')}
        extra={
          <Button
            variant={resetConfirm ? 'danger' : 'secondary'}
            size="small"
            onClick={handleReset}
          >
            {resetConfirm ? t('islandAssistant.actions.resetConfirm') : t('islandAssistant.actions.reset')}
          </Button>
        }
      />
      <ConfigPageContent>
        {flash && (
          <div className="ai00-x-island-assistant-config__flash">
            <Alert type="success" message={flash} />
          </div>
        )}

        <ConfigPageSection title={t('islandAssistant.enable.title')} description={t('islandAssistant.enable.description')}>
          <ConfigPageRow label={t('islandAssistant.enable.label')} align="center">
            <Switch
              checked={enabled}
              onChange={(event) => setIslandEnabled(event.currentTarget.checked)}
              aria-label={t('islandAssistant.enable.label')}
            />
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('islandAssistant.model.title')}>
          <ConfigPageRow label={t('islandAssistant.model.label')}>
            <ModelSelector currentMode="agent" controlledValue={model ?? ''}
              displayLabel={model || t('islandAssistant.model.follow')}
              onControlledSelect={chooseModel} />
            <Button size="small" onClick={() => chooseModel()}>{t('islandAssistant.model.follow')}</Button>
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('islandAssistant.persona.title')} description={t('islandAssistant.persona.description')}>
          <ConfigPageRow label={t('islandAssistant.persona.name')}>
            <Input
              value={persona.name}
              onChange={(event) => updatePersona({ name: event.target.value })}
              placeholder={t('islandAssistant.persona.namePlaceholder')}
              aria-label={t('islandAssistant.persona.name')}
            />
          </ConfigPageRow>
          <ConfigPageRow label={t('islandAssistant.persona.address')}>
            <Input
              value={persona.address}
              onChange={(event) => updatePersona({ address: event.target.value })}
              placeholder={t('islandAssistant.persona.addressPlaceholder')}
              aria-label={t('islandAssistant.persona.address')}
            />
          </ConfigPageRow>
          <ConfigPageRow label={t('islandAssistant.persona.tone')}>
            <Select
              options={toneOptions}
              value={persona.tone}
              onChange={(value) => updatePersona({ tone: String(value) })}
            />
          </ConfigPageRow>
          <ConfigPageRow label={t('islandAssistant.persona.custom')} multiline>
            <Textarea
              value={persona.customPersona}
              onChange={(event) => updatePersona({ customPersona: event.target.value })}
              placeholder={t('islandAssistant.persona.customPlaceholder')}
              rows={3}
              aria-label={t('islandAssistant.persona.custom')}
            />
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('islandAssistant.speech.title')} description={t('islandAssistant.speech.description')}>
          <ConfigPageRow label={t('islandAssistant.speech.speak')} align="center">
            <Switch
              checked={persona.speak}
              onChange={(event) => updatePersona({ speak: event.currentTarget.checked })}
              aria-label={t('islandAssistant.speech.speak')}
            />
          </ConfigPageRow>
          <ConfigPageRow label={t('islandAssistant.speech.speaker')}>
            <div className="ai00-x-island-assistant-config__inline">
              <Select
                options={speakerOptions}
                value={persona.speaker}
                searchable
                collapsibleGroups
                keepOpenOnSelect
                onChange={(value) => {
                  const speaker = String(value);
                  updatePersona({ speaker });
                  previewSpeaker(speaker);
                }}
              />
              {previewing ? (
                <Button variant="secondary" size="small" onClick={handleStopPreview}>
                  <Square size={14} /> {t('islandAssistant.speech.stop')}
                </Button>
              ) : (
                <Button variant="secondary" size="small" onClick={handlePreview}>
                  <Play size={14} /> {t('islandAssistant.speech.preview')}
                </Button>
              )}
            </div>
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('islandAssistant.templates.title')} description={t('islandAssistant.templates.description')}>
          {(['chat', 'question', 'progress', 'action'] as TemplateKind[]).map((kind) => (
            <ConfigPageRow key={kind} label={t(`islandAssistant.templates.${kind}`)} multiline>
              <Textarea
                value={persona.templates[kind]}
                onChange={(event) => updateTemplate(kind, event.target.value)}
                rows={2}
                aria-label={t(`islandAssistant.templates.${kind}`)}
              />
            </ConfigPageRow>
          ))}
        </ConfigPageSection>

        <ConfigPageSection
          title={t('islandAssistant.aliases.title')}
          description={t('islandAssistant.aliases.description')}
        >
          {aliases.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandAssistant.aliases.empty')}</div>
          ) : (
            <div className="ai00-x-island-assistant-config__list">
              {aliases.map((alias) => (
                <div className="ai00-x-island-assistant-config__item" key={alias.phrase}>
                  <div className="ai00-x-island-assistant-config__item-main">
                    <span className="ai00-x-island-assistant-config__item-title">{alias.phrase}</span>
                    <span className="ai00-x-island-assistant-config__meta">
                      → {alias.target.label}
                    </span>
                  </div>
                  <IconButton
                    variant="ghost"
                    size="small"
                    tooltip={t('islandAssistant.aliases.forget')}
                    onClick={() => void handleForgetAlias(alias)}
                  >
                    <Trash2 size={14} />
                  </IconButton>
                </div>
              ))}
            </div>
          )}
        </ConfigPageSection>

        <ConfigPageSection
          title={t('islandAssistant.learning.title')}
          description={t('islandAssistant.learning.description')}
          extra={
            learning.length > 0 ? (
              <>
                <Button
                  variant={clearLearningConfirm ? 'danger' : 'secondary'}
                  size="small"
                  onClick={() => void handleClearLearning()}
                >
                  {clearLearningConfirm ? t('islandAssistant.learning.clearConfirm') : t('islandAssistant.learning.clear')}
                </Button>
                {clearLearningConfirm && (
                  <Button variant="ghost" size="small" onClick={() => setClearLearningConfirm(false)}>
                    {t('islandAssistant.learning.cancel')}
                  </Button>
                )}
              </>
            ) : null
          }
        >
          {learning.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandAssistant.learning.empty')}</div>
          ) : (
            <div className="ai00-x-island-assistant-config__list">
              {recentLearning.map((event, index) => (
                <div className="ai00-x-island-assistant-config__item" key={`${event.at}-${index}`}>
                  <div className="ai00-x-island-assistant-config__item-main">
                    <span className="ai00-x-island-assistant-config__item-title">
                      {learningLabels[event.kind] ?? event.kind} · {event.query}
                    </span>
                    <span className="ai00-x-island-assistant-config__meta">
                      {event.target ? t('islandAssistant.learning.target', { target: event.target }) : ''}
                      {' · '}
                      {t('islandAssistant.learning.count', { count: event.count })}
                      {' · '}
                      {new Date(event.at).toLocaleString()}
                    </span>
                    {event.message && <span className="ai00-x-island-assistant-config__meta">{event.message}</span>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </ConfigPageSection>

        <ConfigPageSection title={t('islandAssistant.memory.title')} description={t('islandAssistant.memory.description')}>
          {undoMemory && (
            <div className="ai00-x-island-assistant-config__undo" role="status">
              <span>{t('islandAssistant.memory.deleted')}</span>
              <Button variant="ghost" size="small" onClick={() => void handleUndoDelete()}>
                {t('islandAssistant.memory.undo')}
              </Button>
            </div>
          )}
          {memoryError && <Alert type="error" message={memoryError} />}
          {memoryLoading ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandAssistant.memory.loading')}</div>
          ) : memories.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandAssistant.memory.empty')}</div>
          ) : (
            <div className="ai00-x-island-assistant-config__list">
              {memories.map((memory) => (
                <div
                  className={`ai00-x-island-assistant-config__item${memory.enabled ? '' : ' is-disabled'}`}
                  key={memory.id}
                >
                  <div className="ai00-x-island-assistant-config__item-main">
                    <span className="ai00-x-island-assistant-config__item-title">{memory.title}</span>
                    {editingMemoryId === memory.id ? (
                      <div className="ai00-x-island-assistant-config__editor">
                        <Textarea
                          value={editingContent}
                          onChange={(event) => setEditingContent(event.target.value)}
                          rows={3}
                          aria-label={t('islandAssistant.memory.edit')}
                        />
                        <div className="ai00-x-island-assistant-config__editor-actions">
                          <Button variant="primary" size="small" onClick={() => void saveMemory(memory)}>
                            {t('islandAssistant.memory.save')}
                          </Button>
                          <Button variant="ghost" size="small" onClick={() => setEditingMemoryId(undefined)}>
                            {t('islandAssistant.memory.cancel')}
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <span className="ai00-x-island-assistant-config__content">{memory.content}</span>
                    )}
                    <span className="ai00-x-island-assistant-config__badges">
                      <span className="ai00-x-island-assistant-config__badge">
                        {memory.enabled ? t('islandAssistant.memory.enabled') : t('islandAssistant.memory.disabled')}
                      </span>
                      <span className="ai00-x-island-assistant-config__badge">
                        {t('islandAssistant.memory.source', { source: memory.source })}
                      </span>
                      {memory.tags.map((tag) => (
                        <span className="ai00-x-island-assistant-config__badge" key={tag}>{tag}</span>
                      ))}
                    </span>
                  </div>
                  <div className="ai00-x-island-assistant-config__controls">
                    <IconButton
                      variant="ghost"
                      size="small"
                      tooltip={memory.enabled ? t('islandAssistant.memory.disable') : t('islandAssistant.memory.enable')}
                      onClick={() => void handleToggleMemory(memory)}
                    >
                      {memory.enabled ? <Eye size={14} /> : <EyeOff size={14} />}
                    </IconButton>
                    <IconButton
                      variant="ghost"
                      size="small"
                      tooltip={t('islandAssistant.memory.edit')}
                      onClick={() => startEditMemory(memory)}
                    >
                      <Edit2 size={14} />
                    </IconButton>
                    <IconButton
                      variant="danger"
                      size="small"
                      tooltip={t('islandAssistant.memory.delete')}
                      onClick={() => void handleDeleteMemory(memory)}
                    >
                      <Trash2 size={14} />
                    </IconButton>
                  </div>
                </div>
              ))}
            </div>
          )}
        </ConfigPageSection>
      </ConfigPageContent>
    </ConfigPageLayout>
  );
};

// ----- 诊断页 -----

interface JevStatus {
  configured: boolean;
  loaded: boolean;
  model?: string | null;
  head?: string | null;
  error?: string | null;
}

type Availability = 'checking' | 'available' | 'unavailable';

export const IslandDiagnosticsPage: React.FC = () => {
  const { t } = useTranslation('settings');
  const [jev, setJev] = useState<JevStatus | null>(null);
  const [tts, setTts] = useState<Availability>('checking');
  const [mic, setMic] = useState<Availability>('checking');
  const [intents, setIntents] = useState<IslandIntentDiagnostic[]>([]);
  const [refreshing, setRefreshing] = useState(false);

  const refresh = useCallback(async () => {
    setRefreshing(true);
    setIntents(readIslandDiagnostics());

    try {
      setJev(isTauri() ? await invoke<JevStatus>('jev_status') : null);
    } catch {
      setJev(null);
    }

    try {
      const speakers = isTauri() ? await invoke<SpeakerInfo[]>('get_speakers') : [];
      setTts(speakers.length > 0 ? 'available' : 'unavailable');
    } catch {
      setTts('unavailable');
    }

    try {
      const devices = navigator.mediaDevices?.enumerateDevices
        ? await navigator.mediaDevices.enumerateDevices()
        : [];
      setMic(devices.some((device) => device.kind === 'audioinput') ? 'available' : 'unavailable');
    } catch {
      setMic('unavailable');
    }

    setRefreshing(false);
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const availabilityText = (value: Availability, key: 'tts' | 'mic') => (
    value === 'checking'
      ? t('islandDiagnostics.checking')
      : t(`islandDiagnostics.${key}.${value}`)
  );
  return (
    <ConfigPageLayout className="ai00-x-island-assistant-config ai00-x-island-assistant-config--diagnostics">
      <ConfigPageHeader
        title={t('islandDiagnostics.title')}
        subtitle={t('islandDiagnostics.subtitle')}
        extra={
          <Button variant="secondary" size="small" onClick={() => void refresh()} disabled={refreshing}>
            <RefreshCw size={14} /> {t('islandDiagnostics.refresh')}
          </Button>
        }
      />
      <ConfigPageContent>
        <ConfigPageSection title={t('islandDiagnostics.jev.title')} description={t('islandDiagnostics.jev.description')}>
          <ConfigPageRow label={t('islandDiagnostics.jev.configured')} align="center">
            <span className="ai00-x-island-assistant-config__status" data-ok={jev?.configured ? 'true' : 'false'}>
              {jev?.configured ? t('islandDiagnostics.yes') : t('islandDiagnostics.no')}
            </span>
          </ConfigPageRow>
          <ConfigPageRow label={t('islandDiagnostics.jev.loaded')} align="center">
            <span className="ai00-x-island-assistant-config__status" data-ok={jev?.loaded ? 'true' : 'false'}>
              {jev?.loaded ? t('islandDiagnostics.yes') : t('islandDiagnostics.no')}
            </span>
          </ConfigPageRow>
          {jev?.model && (
            <ConfigPageRow label={t('islandDiagnostics.jev.model')} align="center">
              <span className="ai00-x-island-assistant-config__mono">{jev.model}</span>
            </ConfigPageRow>
          )}
          {jev?.head && (
            <ConfigPageRow label={t('islandDiagnostics.jev.head')} align="center">
              <span className="ai00-x-island-assistant-config__mono">{jev.head}</span>
            </ConfigPageRow>
          )}
          {jev?.error && <Alert type="error" message={jev.error} />}
        </ConfigPageSection>

        <ConfigPageSection title={t('islandDiagnostics.tts.title')} description={t('islandDiagnostics.tts.description')}>
          <ConfigPageRow label={t('islandDiagnostics.tts.label')} align="center">
            <span className="ai00-x-island-assistant-config__status" data-ok={tts === 'available' ? 'true' : 'false'}>
              {availabilityText(tts, 'tts')}
            </span>
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('islandDiagnostics.mic.title')} description={t('islandDiagnostics.mic.description')}>
          <ConfigPageRow label={t('islandDiagnostics.mic.label')} align="center">
            <span className="ai00-x-island-assistant-config__status" data-ok={mic === 'available' ? 'true' : 'false'}>
              {availabilityText(mic, 'mic')}
            </span>
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('islandDiagnostics.intents.title')} description={t('islandDiagnostics.intents.description')}>
          {intents.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandDiagnostics.intents.empty')}</div>
          ) : (
            <div className="ai00-x-island-assistant-config__diagnostics-list">
              {intents.slice().reverse().map((intent, index) => (
                <div className="ai00-x-island-assistant-config__diagnostics-row" key={`${intent.at}-${index}`}>
                  <span className="ai00-x-island-assistant-config__mono">
                    {new Date(intent.at).toLocaleTimeString()}
                  </span>
                  <span>{intent.source}</span>
                  <span className="ai00-x-island-assistant-config__item-title">{intent.label}</span>
                  <span className="ai00-x-island-assistant-config__mono">
                    {Math.round(intent.confidence * 100)}%
                  </span>
                  <span className="ai00-x-island-assistant-config__mono">
                    {typeof intent.latencyMs === 'number' ? `${Math.round(intent.latencyMs)} ms` : '—'}
                  </span>
                </div>
              ))}
            </div>
          )}
        </ConfigPageSection>
      </ConfigPageContent>
    </ConfigPageLayout>
  );
};

export default IslandAssistantPage;
