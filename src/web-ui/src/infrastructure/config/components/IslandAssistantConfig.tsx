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
import { Edit2, Eye, EyeOff, Heart, Play, RefreshCw, Square, Trash2 } from 'lucide-react';
import { Alert, Button, IconButton, Input, Select, Switch, Textarea, Tooltip } from '@/component-library';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from '@ai00-x/design-system/web';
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
import { readContextLog, type IslandContextLogEntry } from '../../../tools/island/store/islandContextLog';
import { formatSupervisorAverage, formatSupervisorDuration, formatSupervisorRate, isSafetyGap, readSupervisorState, summarizeAcceptanceAudit, summarizeSupervisorBreakdowns, summarizeSupervisorLatency, summarizeSupervisorRates, summarizeSupervisorTemperature, summarizeTeachingBudget, summarizeTeachingCost, summarizeVersionRollbackGuard, summarizeWarmSessions, type SupervisorState } from '../../../tools/island/store/islandCuaSupervisor';
import { readDeclarativeSkills, summarizeDeclarativeCapability, type DeclarativeSkill } from '../../../tools/island/store/islandDeclarativeSkills';
import { clearAutoInstallFreezeForUser, type TeacherLesson } from '../../../tools/island/store/islandCua';
import { syncWindowCliOverrides, type WindowCliAppInfo } from '../../../tools/island/store/windowCliCatalog';
import type { SpeakerInfo } from '../../../tools/vrm/types';
import './IslandAssistantConfig.scss';

const FALLBACK_SPEAKERS: SpeakerInfo[] = [{ id: 'female_youth/0024', name: '0024', gender: 'female', age: 'youth' }];

type VoiceAgeKey = 'child' | 'youth' | 'mid' | 'old';

const VOICE_AGES: VoiceAgeKey[] = ['child', 'youth', 'mid', 'old'];
const VOICE_GENDERS = ['female', 'male', 'unknown', 'dialect'] as const;
const VOICE_FAVORITES_KEY = 'ai00-x:voice-favorites';

function normalizeVoiceAge(age: string | null): VoiceAgeKey | null {
  if (age === 'teens') return 'youth';
  return age === 'child' || age === 'youth' || age === 'mid' || age === 'old' ? age : null;
}

function voiceNumber(id: string): string {
  const stem = id.split('/')[1] ?? id;
  const parts = stem.split('__');
  return parts[parts.length - 1] ?? stem;
}

function readVoiceFavorites(): Set<string> {
  try {
    const raw = localStorage.getItem(VOICE_FAVORITES_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((item): item is string => typeof item === 'string'));
  } catch {
    return new Set();
  }
}

interface VoiceSubgroup {
  key: string;
  label: string;
  voices: SpeakerInfo[];
}

interface VoiceGroup {
  gender: (typeof VOICE_GENDERS)[number];
  label: string;
  count: number;
  subgroups: VoiceSubgroup[];
}

function buildVoiceGroups(speakers: SpeakerInfo[], t: (key: string) => string): VoiceGroup[] {
  const map = new Map<string, Map<string, SpeakerInfo[]>>();
  for (const speaker of speakers) {
    const dir = speaker.id.includes('/') ? speaker.id.split('/')[0] : 'unknown';
    let gender = 'unknown';
    let subKey = 'unknown';
    if (dir === 'dialect') {
      gender = 'dialect';
      subKey = speaker.name?.includes('-') ? speaker.name.split('-')[0] : 'dialect';
    } else {
      const split = dir.indexOf('_');
      if (split > 0) {
        gender = dir.slice(0, split);
        subKey = dir.slice(split + 1);
      } else {
        gender = dir;
      }
    }
    subKey = subKey === 'teens' ? 'youth' : subKey;
    if (!map.has(gender)) map.set(gender, new Map());
    const ageMap = map.get(gender);
    if (!ageMap) continue;
    if (!ageMap.has(subKey)) ageMap.set(subKey, []);
    ageMap.get(subKey)?.push(speaker);
  }

  const groups: VoiceGroup[] = [];
  for (const gender of VOICE_GENDERS) {
    const ageMap = map.get(gender);
    if (!ageMap) continue;
    const subgroups: VoiceSubgroup[] = [];
    for (const [key, voices] of ageMap) {
      const age = normalizeVoiceAge(key);
      const label =
        gender === 'dialect'
          ? key === 'dialect'
            ? t('islandAssistant.speech.groups.dialect')
            : key
          : age
            ? t(`islandAssistant.speech.ages.${age}`)
            : t('islandAssistant.speech.groups.unknown');
      voices.sort((a, b) => {
        const na = Number(voiceNumber(a.id));
        const nb = Number(voiceNumber(b.id));
        if (Number.isFinite(na) && Number.isFinite(nb) && na !== nb) return na - nb;
        return (a.name || a.id).localeCompare(b.name || b.id);
      });
      subgroups.push({ key, label, voices });
    }
    if (gender === 'dialect') {
      subgroups.sort((a, b) => b.voices.length - a.voices.length || a.label.localeCompare(b.label));
    } else {
      subgroups.sort((a, b) => {
        const ia = VOICE_AGES.indexOf(normalizeVoiceAge(a.key) ?? 'mid');
        const ib = VOICE_AGES.indexOf(normalizeVoiceAge(b.key) ?? 'mid');
        return ia - ib;
      });
    }
    groups.push({
      gender,
      label: t(`islandAssistant.speech.groups.${gender}`),
      count: subgroups.reduce((sum, group) => sum + group.voices.length, 0),
      subgroups,
    });
  }
  return groups;
}

const SpeakerPicker: React.FC<{
  speakers: SpeakerInfo[];
  value: string;
  playingId?: string | null;
  onChange: (id: string) => void;
  onPreview: (id: string) => void;
  onStopPreview: () => void;
}> = ({ speakers, value, playingId, onChange, onPreview, onStopPreview }) => {
  const { t } = useTranslation('settings');
  const [favorites, setFavorites] = useState<Set<string>>(readVoiceFavorites);
  const [query, setQuery] = useState('');
  const current = speakers.find((speaker) => speaker.id === value);

  const toggleFavorite = (id: string) => {
    setFavorites((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      try {
        localStorage.setItem(VOICE_FAVORITES_KEY, JSON.stringify([...next]));
      } catch {
        // localStorage 不可用时仅保留当前会话内的收藏。
      }
      return next;
    });
  };

  const groups = useMemo(() => buildVoiceGroups(speakers, t), [speakers, t]);
  const favoriteVoices = useMemo(
    () => speakers.filter((speaker) => favorites.has(speaker.id)),
    [speakers, favorites],
  );
  const normalizedQuery = query.trim().toLowerCase();
  const results = useMemo(() => {
    if (!normalizedQuery) return [];
    return speakers
      .filter((speaker) =>
        `${speaker.name ?? ''} ${speaker.id}`.toLowerCase().includes(normalizedQuery),
      )
      .slice(0, 120);
  }, [speakers, normalizedQuery]);

  const groupHint = (speaker: SpeakerInfo) => {
    const dir = speaker.id.split('/')[0] ?? '';
    if (dir === 'dialect') return `#${voiceNumber(speaker.id)}`;
    const split = dir.indexOf('_');
    const gender = split > 0 ? dir.slice(0, split) : 'unknown';
    const age = normalizeVoiceAge(split > 0 ? dir.slice(split + 1) : null);
    const genderLabel = t(`islandAssistant.speech.groups.${gender}`);
    return age ? `${genderLabel}·${t(`islandAssistant.speech.ages.${age}`)}` : genderLabel;
  };

  const renderVoice = (speaker: SpeakerInfo, hint?: string) => {
    const favorite = favorites.has(speaker.id);
    const playing = playingId === speaker.id;
    const label = speaker.name || speaker.id;
    const description = speaker.description?.trim();
    return (
      <DropdownMenuItem
        key={speaker.id}
        className={`voice-picker__item${speaker.id === value ? ' voice-picker__item--active' : ''}`}
        onSelect={(event) => {
          if ((event.target as HTMLElement).closest('[data-voice-favorite], [data-voice-play]')) return;
          event.preventDefault();
          onChange(speaker.id);
        }}
      >
        <button
          type="button"
          data-voice-play
          className={`voice-picker__play${playing ? ' voice-picker__play--active' : ''}`}
          aria-label={t(
            playing ? 'islandAssistant.speech.stop' : 'islandAssistant.speech.preview',
          )}
          onPointerDown={(event) => event.stopPropagation()}
          onPointerUp={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            if (playing) onStopPreview();
            else onPreview(speaker.id);
          }}
        >
          {playing ? (
            <span className="voice-picker__eq" aria-hidden>
              <i />
              <i />
              <i />
            </span>
          ) : (
            <Play size={12} />
          )}
        </button>
        {description ? (
          <Tooltip content={description} placement="right" followCursor>
            <span className="voice-picker__label">{label}</span>
          </Tooltip>
        ) : (
          <span className="voice-picker__label">{label}</span>
        )}
        {hint && <span className="voice-picker__hint">{hint}</span>}
        <button
          type="button"
          data-voice-favorite
          className={`voice-picker__fav${favorite ? ' voice-picker__fav--active' : ''}`}
          aria-label={t(
            favorite ? 'islandAssistant.speech.unfavorite' : 'islandAssistant.speech.favorite',
          )}
          onPointerDown={(event) => event.stopPropagation()}
          onPointerUp={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            toggleFavorite(speaker.id);
          }}
        >
          <Heart size={13} fill={favorite ? 'currentColor' : 'none'} />
        </button>
      </DropdownMenuItem>
    );
  };

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="secondary" size="small" className="voice-picker__trigger">
          <span className="voice-picker__current">
            {current?.name || value || t('islandAssistant.speech.select')}
            {current?.id.startsWith('dialect/') ? ` #${voiceNumber(current.id)}` : ''}
          </span>
          <span className="voice-picker__chevron">▾</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent className="voice-picker__menu" align="start" sideOffset={4}>
        <div className="voice-picker__search" onKeyDown={(event) => event.stopPropagation()}>
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t('islandAssistant.speech.searchPlaceholder')}
            aria-label={t('islandAssistant.speech.searchPlaceholder')}
          />
        </div>
        <DropdownMenuSeparator />
        {normalizedQuery ? (
          results.length > 0 ? (
            results.map((speaker) => renderVoice(speaker, groupHint(speaker)))
          ) : (
            <DropdownMenuLabel>{t('islandAssistant.speech.noResults')}</DropdownMenuLabel>
          )
        ) : (
          <>
            {favoriteVoices.length > 0 && (
              <>
                <DropdownMenuSub>
                  <DropdownMenuSubTrigger>
                    ♥ {t('islandAssistant.speech.favorites')} · {favoriteVoices.length}
                  </DropdownMenuSubTrigger>
                  <DropdownMenuSubContent className="voice-picker__menu">
                    {favoriteVoices.map((speaker) => renderVoice(speaker, groupHint(speaker)))}
                  </DropdownMenuSubContent>
                </DropdownMenuSub>
                <DropdownMenuSeparator />
              </>
            )}
            {groups.map((group) => (
              <DropdownMenuSub key={group.gender}>
                <DropdownMenuSubTrigger>
                  {group.label} · {group.count}
                </DropdownMenuSubTrigger>
                <DropdownMenuSubContent className="voice-picker__menu">
                  {group.subgroups.map((subgroup) => (
                    <DropdownMenuSub key={subgroup.key}>
                      <DropdownMenuSubTrigger>
                        {subgroup.label} · {subgroup.voices.length}
                      </DropdownMenuSubTrigger>
                      <DropdownMenuSubContent className="voice-picker__menu">
                        {subgroup.voices.map((speaker) =>
                          renderVoice(
                            speaker,
                            group.gender === 'dialect' ? `#${voiceNumber(speaker.id)}` : undefined,
                          ),
                        )}
                      </DropdownMenuSubContent>
                    </DropdownMenuSub>
                  ))}
                </DropdownMenuSubContent>
              </DropdownMenuSub>
            ))}
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
};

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
  const [previewingSpeaker, setPreviewingSpeaker] = useState<string | null>(null);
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
    setPreviewingSpeaker(speaker);
    const text = t('islandAssistant.speech.previewText', {
      name: persona.name || DEFAULT_ISLAND_PERSONA.name,
      address: persona.address || DEFAULT_ISLAND_PERSONA.address,
    });
    void playReply(text, controller.signal, { speaker })
      .catch(() => undefined)
      .finally(() => {
        if (previewRef.current === controller) {
          setPreviewing(false);
          setPreviewingSpeaker(null);
        }
      });
  };

  const handlePreview = () => previewSpeaker(persona.speaker);

  const handleStopPreview = () => {
    previewRef.current?.abort();
    setPreviewing(false);
    setPreviewingSpeaker(null);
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
              <SpeakerPicker
                speakers={speakers}
                value={persona.speaker}
                playingId={previewingSpeaker}
                onChange={(speaker) => {
                  updatePersona({ speaker });
                  previewSpeaker(speaker);
                }}
                onPreview={previewSpeaker}
                onStopPreview={handleStopPreview}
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
  workbench_head?: string | null;
  legacy_head?: string | null;
  manifest?: string | null;
  model_version?: string | null;
  feature_version?: string | null;
  locale?: string | null;
  governance_validator?: string | null;
  governance_combined_sha256?: string | null;
  governance_files?: number | null;
  app_isolation?: {
    excluded_app?: string | null;
    train_rows?: number | null;
    eval_rows?: number | null;
    candidate?: { task_acc90?: number | null; route_mean?: number | null } | null;
    production?: { task_acc90?: number | null; route_mean?: number | null } | null;
  } | null;
  last_install_blocked?: string | null;
  evolve_sample_count?: number | null;
  evolve_untrained_samples?: number | null;
  evolve_last_trained?: string | null;
  evolve_last_skipped?: string | null;
  real_eval?: {
    holdout_n?: number | null;
    chosen?: string | null;
    chosen_version?: string | null;
    candidates?: Record<string, {
      tag?: string | null;
      real?: {
        task_acc90?: number | null;
        route_fpr90?: number | null;
        by_app?: Record<string, {
          n?: number | null;
          task_acc90?: number | null;
          action_acc?: number | null;
          route_mean?: number | null;
        }> | null;
        by_action?: Record<string, {
          n?: number | null;
          task_acc90?: number | null;
          action_acc?: number | null;
          route_mean?: number | null;
        }> | null;
      } | null;
    }> | null;
    production?: {
      version?: string | null;
      real?: { task_acc90?: number | null; route_fpr90?: number | null } | null;
    } | null;
    action_gate?: {
      candidate?: string | null;
      blocking?: string[] | null;
      observed?: string[] | null;
    } | null;
  } | null;
  error?: string | null;
}

const formatRatioPercent = (value?: number | null): string =>
  typeof value === 'number' && Number.isFinite(value) ? `${Math.round(value * 100)}%` : '—';

type Availability = 'checking' | 'available' | 'unavailable';

interface CuaLearningSample {
  taskId: string;
  at?: string | null;
  text: string;
  appId: string;
  action: string;
  skillId?: string | null;
  jevVersion?: string | null;
}

export const IslandDiagnosticsPage: React.FC = () => {
  const { t } = useTranslation('settings');
  const [jev, setJev] = useState<JevStatus | null>(null);
  const [tts, setTts] = useState<Availability>('checking');
  const [mic, setMic] = useState<Availability>('checking');
  const [intents, setIntents] = useState<IslandIntentDiagnostic[]>([]);
  const [contextLog, setContextLog] = useState<IslandContextLogEntry[]>([]);
  const [supervisor, setSupervisor] = useState<SupervisorState | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [rollbackConfirm, setRollbackConfirm] = useState(false);
  const [releaseVerify, setReleaseVerify] = useState<{ ok: boolean; version?: string; files?: number; error?: string } | null>(null);
  const [rollingBack, setRollingBack] = useState(false);
  const [rollbackResult, setRollbackResult] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
  const [samples, setSamples] = useState<CuaLearningSample[]>([]);
  const [declarativeSkills, setDeclarativeSkills] = useState<DeclarativeSkill[]>([]);
  const [teacherLessons, setTeacherLessons] = useState<TeacherLesson[]>([]);
  const [revokeConfirmTaskId, setRevokeConfirmTaskId] = useState<string>();
  const [revokeBusyTaskId, setRevokeBusyTaskId] = useState<string>();
  const [miswriteConfirmTaskId, setMiswriteConfirmTaskId] = useState<string>();
  const [sampleNote, setSampleNote] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  const refresh = useCallback(async () => {
    setRefreshing(true);
    setIntents(readIslandDiagnostics());
    setContextLog(readContextLog());
    setSupervisor(readSupervisorState() ?? null);
    // 诊断刷新时同步窗口 CLI 目录与教师卡 → 声明式契约，存量教师卡无需等待下一次直连即可在诊断可见。
    let declarativeLoaded = false;
    if (isTauri()) {
      try {
        const apps = await invoke<WindowCliAppInfo[]>('window_cli_list_apps');
        if (Array.isArray(apps)) syncWindowCliOverrides(apps);
      } catch {
        // 目录不可用时仍按本地登记表展示。
      }
      try {
        const {
          syncDeclarativeSkillsFromTeacherLessons,
          readFreshTeacherLessons,
          readFreshDeclarativeSkills,
        } = await import('../../../tools/island/store/islandCua');
        syncDeclarativeSkillsFromTeacherLessons();
        setTeacherLessons(readFreshTeacherLessons());
        setDeclarativeSkills(readFreshDeclarativeSkills());
        declarativeLoaded = true;
      } catch {
        // 同步失败不阻断诊断刷新。
      }
    }
    if (!declarativeLoaded) setDeclarativeSkills(readDeclarativeSkills());
    try {
      const result = isTauri()
        ? await invoke<{ samples?: CuaLearningSample[] }>('island_cua_recent_samples', { limit: 8 })
        : { samples: [] };
      setSamples(Array.isArray(result?.samples) ? result.samples : []);
    } catch {
      setSamples([]);
    }

    try {
      setJev(isTauri() ? await invoke<JevStatus>('jev_status') : null);
    } catch {
      setJev(null);
    }

    try {
      if (isTauri()) {
        const verified = await invoke<{ ok?: boolean; version?: string; files?: number }>('island_cua_verify_release');
        setReleaseVerify({ ok: verified?.ok === true, version: verified?.version, files: verified?.files });
      } else {
        setReleaseVerify(null);
      }
    } catch (error) {
      setReleaseVerify({ ok: false, error: String(error) });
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

  const handleRollback = async () => {
    if (!rollbackConfirm) {
      setRollbackConfirm(true);
      return;
    }
    if (!isTauri() || rollingBack) return;
    setRollingBack(true);
    setRollbackResult(null);
    try {
      const result = await invoke<{
        ok?: boolean;
        from_version?: string | null;
        rolled_back_to?: string | null;
        active_version?: string | null;
      }>('island_cua_rollback');
      const from = result?.from_version ?? '—';
      const to = result?.active_version ?? result?.rolled_back_to ?? '—';
      setRollbackConfirm(false);
      setRollbackResult({ type: 'success', text: t('islandDiagnostics.jev.rollbackDone', { from, to }) });
      await refresh();
    } catch (error) {
      setRollbackResult({ type: 'error', text: t('islandDiagnostics.jev.rollbackFailed', { error: String(error) }) });
    } finally {
      setRollingBack(false);
    }
  };

  const handleRevokeSample = async (taskId: string) => {
    if (revokeConfirmTaskId !== taskId) {
      setRevokeConfirmTaskId(taskId);
      setMiswriteConfirmTaskId(undefined);
      return;
    }
    if (!isTauri() || revokeBusyTaskId) return;
    setRevokeBusyTaskId(taskId);
    setSampleNote(null);
    const affectedVersion = samples.find(item => item.taskId === taskId)?.jevVersion ?? null;
    try {
      await invoke('island_cua_revoke_sample', { taskId, reason: 'user-correction' });
      let derived = { lessons: 0, declarative: 0 };
      let retrainTriggered = false;
      try {
        const { revokeDerivedTeachingArtifacts, triggerCuaEvolveForRevocation } = await import('../../../tools/island/store/islandCua');
        derived = revokeDerivedTeachingArtifacts(taskId);
        retrainTriggered = triggerCuaEvolveForRevocation();
      } catch {
        // 派生教学项清理/重评触发失败不阻断样本撤销结果。
      }
      setRevokeConfirmTaskId(undefined);
      const baseNote = derived.lessons + derived.declarative > 0
        ? t('islandDiagnostics.samples.revokedDerived', {
            taskId: taskId.slice(0, 8),
            lessons: derived.lessons,
            declarative: derived.declarative,
          })
        : t('islandDiagnostics.samples.revoked', { taskId: taskId.slice(0, 8) });
      const notes = [
        baseNote,
        affectedVersion ? t('islandDiagnostics.samples.affectedVersion', { version: affectedVersion }) : '',
        retrainTriggered ? t('islandDiagnostics.samples.retrainTriggered') : '',
      ].filter(Boolean);
      setSampleNote({ type: 'success', text: notes.join(' · ') });
      await refresh();
    } catch (error) {
      setSampleNote({ type: 'error', text: t('islandDiagnostics.samples.revokeFailed', { error: String(error) }) });
    } finally {
      setRevokeBusyTaskId(undefined);
    }
  };

  /**
   * 误写纠错（方案 §4.2「已上线版本若涉及误写立即回退」）：
   * 用户确认误写后撤销样本、清理派生教学项并触发重评；若受影响版本正是当前活动版本，立即回退到上一兼容版本。
   */
  const handleMiswriteRevoke = async (taskId: string) => {
    if (miswriteConfirmTaskId !== taskId) {
      setMiswriteConfirmTaskId(taskId);
      setRevokeConfirmTaskId(undefined);
      return;
    }
    if (!isTauri() || revokeBusyTaskId) return;
    setRevokeBusyTaskId(taskId);
    setSampleNote(null);
    const sample = samples.find(item => item.taskId === taskId);
    const affectedVersion = sample?.jevVersion ?? null;
    const activeVersion = jev?.model_version ?? null;
    const affectsActive = Boolean(affectedVersion && activeVersion && affectedVersion === activeVersion);
    try {
      await invoke('island_cua_revoke_sample', { taskId, reason: 'miswrite-correction' });
      let triggerEvolve: (() => boolean) | undefined;
      try {
        const mod = await import('../../../tools/island/store/islandCua');
        mod.revokeDerivedTeachingArtifacts(taskId);
        triggerEvolve = mod.triggerCuaEvolveForRevocation;
      } catch {
        // 派生项清理失败不阻断误写撤销与回退。
      }
      setMiswriteConfirmTaskId(undefined);
      setRevokeConfirmTaskId(undefined);
      if (!affectsActive) {
        const retrainTriggered = triggerEvolve?.() ?? false;
        setSampleNote({
          type: 'success',
          text: [
            t('islandDiagnostics.samples.revokedMiswriteNoRollback', {
              taskId: taskId.slice(0, 8),
              version: affectedVersion ?? '—',
            }),
            retrainTriggered ? t('islandDiagnostics.samples.retrainTriggered') : '',
          ].filter(Boolean).join(' · '),
        });
      } else {
        try {
          const result = await invoke<{
            ok?: boolean;
            from_version?: string | null;
            rolled_back_to?: string | null;
            active_version?: string | null;
          }>('island_cua_rollback');
          const from = result?.from_version ?? activeVersion ?? '—';
          const to = result?.active_version ?? result?.rolled_back_to ?? '—';
          // 先完成版本回退（释放发布锁）再触发重评，避免训练锁占用导致回退被跳过。
          const retrainTriggered = triggerEvolve?.() ?? false;
          setSampleNote({
            type: 'success',
            text: [
              t('islandDiagnostics.samples.revokedMiswriteRolledBack', {
                taskId: taskId.slice(0, 8),
                version: affectedVersion,
                from,
                to,
              }),
              retrainTriggered ? t('islandDiagnostics.samples.retrainTriggered') : '',
            ].filter(Boolean).join(' · '),
          });
        } catch (error) {
          setSampleNote({
            type: 'error',
            text: t('islandDiagnostics.samples.revokedMiswriteRollbackFailed', {
              taskId: taskId.slice(0, 8),
              error: String(error),
            }),
          });
        }
      }
      await refresh();
    } catch (error) {
      setSampleNote({ type: 'error', text: t('islandDiagnostics.samples.revokeFailed', { error: String(error) }) });
    } finally {
      setRevokeBusyTaskId(undefined);
    }
  };

  const availabilityText = (value: Availability, key: 'tts' | 'mic') => (
    value === 'checking'
      ? t('islandDiagnostics.checking')
      : t(`islandDiagnostics.${key}.${value}`)
  );
  const teachingGaps = supervisor
    ? Object.values(supervisor.teaching ?? {})
        .slice()
        .sort((a, b) => (b.distinctTasks ?? b.count) - (a.distinctTasks ?? a.count) || b.lastAt - a.lastAt)
        .slice(0, 5)
    : [];
  const coverageReasons = supervisor
    ? [
        ...Object.entries(supervisor.totals.coverage?.abstainReasons ?? {}).map(([reason, count]) => ({
          kind: 'abstain' as const,
          reason,
          count,
        })),
        ...Object.entries(supervisor.totals.coverage?.unsupportedReasons ?? {}).map(([reason, count]) => ({
          kind: 'unsupported' as const,
          reason,
          count,
        })),
      ].sort((a, b) => b.count - a.count).slice(0, 6)
    : [];
  const directSources = supervisor
    ? Object.entries(supervisor.totals.coverage?.directSources ?? {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6)
    : [];
  const declarativeCapability = summarizeDeclarativeCapability(declarativeSkills);
  const supervisorRates = supervisor ? summarizeSupervisorRates(supervisor) : null;
  const supervisorAudit = supervisor ? summarizeAcceptanceAudit(supervisor) : null;
  const supervisorLatency = supervisor ? summarizeSupervisorLatency(supervisor) : null;
  const supervisorReadySkills = supervisor
    ? Object.values(supervisor.skills).filter(skill => skill.stage === 'ready').length
    : 0;
  const supervisorTeachingCost = supervisor
    ? summarizeTeachingCost(supervisor, supervisorReadySkills + declarativeCapability.byStage.ready)
    : null;
  const supervisorWarm = supervisor ? summarizeWarmSessions(supervisor) : null;
  const supervisorTemperature = supervisor ? summarizeSupervisorTemperature(supervisor) : null;
  const supervisorBreakdowns = supervisor ? summarizeSupervisorBreakdowns(supervisor) : null;
  const versionRollbackGuard = summarizeVersionRollbackGuard(supervisor ?? undefined);
  const teachingBudget = summarizeTeachingBudget(supervisor ?? undefined);
  const versionDriftLatest = versionRollbackGuard.windows[versionRollbackGuard.windows.length - 1];
  const versionDriftBaseline = versionRollbackGuard.baseline;
  const versionDriftTriggers = versionRollbackGuard.triggers
    .map(trigger => trigger === 'success-drop'
      ? t('islandDiagnostics.jev.versionDriftTriggerSuccess')
      : t('islandDiagnostics.jev.versionDriftTriggerP95'))
    .join(' / ');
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
        <ConfigPageSection
          title={t('islandDiagnostics.jev.title')}
          description={t('islandDiagnostics.jev.description')}
          extra={jev?.model_version || supervisor?.autoInstallFrozen ? (
            <>
              {supervisor?.autoInstallFrozen && (
                <Button
                  variant="secondary"
                  size="small"
                  onClick={() => {
                    if (clearAutoInstallFreezeForUser()) void refresh()
                  }}
                >
                  {t('islandDiagnostics.jev.unfreezeAutoInstall')}
                </Button>
              )}
              {jev?.model_version && (
                <>
                  <Button
                    variant={rollbackConfirm ? 'danger' : 'secondary'}
                    size="small"
                    disabled={rollingBack}
                    onClick={() => void handleRollback()}
                  >
                    {rollbackConfirm ? t('islandDiagnostics.jev.rollbackConfirm') : t('islandDiagnostics.jev.rollback')}
                  </Button>
                  {rollbackConfirm && (
                    <Button variant="ghost" size="small" onClick={() => setRollbackConfirm(false)}>
                      {t('islandDiagnostics.jev.rollbackCancel')}
                    </Button>
                  )}
                </>
              )}
            </>
          ) : undefined}
        >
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
          {jev?.model_version && (
            <ConfigPageRow label={t('islandDiagnostics.jev.modelVersion')} align="center">
              <span className="ai00-x-island-assistant-config__mono">{jev.model_version}</span>
            </ConfigPageRow>
          )}
          {jev?.feature_version && (
            <ConfigPageRow label={t('islandDiagnostics.jev.featureVersion')} align="center">
              <span className="ai00-x-island-assistant-config__mono">{jev.feature_version}</span>
            </ConfigPageRow>
          )}
          {jev?.manifest && (
            <ConfigPageRow label={t('islandDiagnostics.jev.manifest')} align="center">
              <span className="ai00-x-island-assistant-config__mono">{jev.manifest}</span>
            </ConfigPageRow>
          )}
          {(jev?.governance_validator || jev?.governance_combined_sha256) && (
            <ConfigPageRow label={t('islandDiagnostics.jev.governance')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.jev.governanceValue', {
                  validator: jev.governance_validator || '—',
                  files: jev.governance_files ?? 0,
                  sha: (jev.governance_combined_sha256 || '—').slice(0, 12),
                })}
              </span>
            </ConfigPageRow>
          )}
          {releaseVerify && (
            <ConfigPageRow label={t('islandDiagnostics.jev.verifyRelease')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {releaseVerify.ok
                  ? (jev?.model_version && releaseVerify.version && releaseVerify.version !== jev.model_version)
                    ? t('islandDiagnostics.jev.verifyReleaseMismatch', {
                        manifest: releaseVerify.version,
                        loaded: jev.model_version,
                      })
                    : t('islandDiagnostics.jev.verifyReleaseOk', {
                        version: releaseVerify.version ?? '—',
                        files: releaseVerify.files ?? 0,
                      })
                  : t('islandDiagnostics.jev.verifyReleaseFailed', { error: releaseVerify.error ?? '—' })}
              </span>
            </ConfigPageRow>
          )}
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
          {jev?.workbench_head && (
            <ConfigPageRow label={t('islandDiagnostics.jev.workbenchHead')} align="center">
              <span className="ai00-x-island-assistant-config__mono">{jev.workbench_head}</span>
            </ConfigPageRow>
          )}
          {jev?.app_isolation?.excluded_app && (
            <ConfigPageRow label={t('islandDiagnostics.jev.appIsolation')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.jev.appIsolationStats', {
                  app: jev.app_isolation.excluded_app,
                  train: jev.app_isolation.train_rows ?? 0,
                  eval: jev.app_isolation.eval_rows ?? 0,
                  candidateTask: formatRatioPercent(jev.app_isolation.candidate?.task_acc90),
                  candidateRoute: formatRatioPercent(jev.app_isolation.candidate?.route_mean),
                  productionTask: formatRatioPercent(jev.app_isolation.production?.task_acc90),
                  productionRoute: formatRatioPercent(jev.app_isolation.production?.route_mean),
                })}
              </span>
            </ConfigPageRow>
          )}
          {jev?.real_eval?.chosen_version && (() => {
            const evalDetail = jev.real_eval.candidates?.[jev.real_eval.chosen_version]
            const chosenReal = evalDetail?.real
            const productionReal = jev.real_eval.production?.real
            return (
              <ConfigPageRow label={t('islandDiagnostics.jev.realEval')} align="center">
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.jev.realEvalStats', {
                    holdout: jev.real_eval.holdout_n ?? 0,
                    chosen: jev.real_eval.chosen_version,
                    candidateTask: formatRatioPercent(chosenReal?.task_acc90),
                    candidateFpr: formatRatioPercent(chosenReal?.route_fpr90),
                    productionVersion: jev.real_eval.production?.version ?? '—',
                    productionTask: formatRatioPercent(productionReal?.task_acc90),
                    productionFpr: formatRatioPercent(productionReal?.route_fpr90),
                  })}
                </span>
              </ConfigPageRow>
            )
          })()}
          {jev?.real_eval?.chosen_version && (() => {
            const chosenReal = jev.real_eval?.candidates?.[jev.real_eval.chosen_version]?.real
            const appRows = Object.entries(chosenReal?.by_app ?? {})
              .sort((a, b) => (b[1]?.n ?? 0) - (a[1]?.n ?? 0))
              .slice(0, 4)
            return appRows.map(([appId, metrics]) => (
              <ConfigPageRow key={`real-by-app:${appId}`} label={`${t('islandDiagnostics.jev.realEvalByApp')} · ${appId}`}>
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.jev.realEvalByAppStats', {
                    n: metrics?.n ?? 0,
                    task: formatRatioPercent(metrics?.task_acc90),
                    action: formatRatioPercent(metrics?.action_acc),
                    route: formatRatioPercent(metrics?.route_mean),
                  })}
                </span>
              </ConfigPageRow>
            ))
          })()}
          {jev?.real_eval?.chosen_version && (() => {
            const observed = jev.real_eval?.action_gate?.observed ?? []
            if (!observed.length) return null
            return (
              <ConfigPageRow label={t('islandDiagnostics.jev.realEvalActionGate')} align="center">
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.jev.realEvalActionGateObserved', {
                    items: observed.slice(0, 3).join('；'),
                  })}
                </span>
              </ConfigPageRow>
            )
          })()}
          {jev?.real_eval?.chosen_version && (() => {
            const chosenReal = jev.real_eval?.candidates?.[jev.real_eval.chosen_version]?.real
            const actionRows = Object.entries(chosenReal?.by_action ?? {})
              .sort((a, b) => (b[1]?.n ?? 0) - (a[1]?.n ?? 0))
              .slice(0, 4)
            return actionRows.map(([action, metrics]) => (
              <ConfigPageRow key={`real-by-action:${action}`} label={`${t('islandDiagnostics.jev.realEvalByAction')} · ${action}`}>
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.jev.realEvalByAppStats', {
                    n: metrics?.n ?? 0,
                    task: formatRatioPercent(metrics?.task_acc90),
                    action: formatRatioPercent(metrics?.action_acc),
                    route: formatRatioPercent(metrics?.route_mean),
                  })}
                </span>
              </ConfigPageRow>
            ))
          })()}
          {versionRollbackGuard.activeVersion && (
            <ConfigPageRow label={t('islandDiagnostics.jev.versionDrift')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {versionRollbackGuard.status === 'insufficient' || !versionDriftLatest || !versionDriftBaseline
                  ? t('islandDiagnostics.jev.versionDriftInsufficient', {
                      active: versionRollbackGuard.activeVersion,
                      activeRuns: versionRollbackGuard.activeRuns,
                      previous: versionRollbackGuard.previousVersion ?? '—',
                      previousRuns: versionRollbackGuard.previousRuns,
                      window: versionRollbackGuard.windowSize,
                    })
                  : t('islandDiagnostics.jev.versionDriftStats', {
                      active: versionRollbackGuard.activeVersion,
                      previous: versionRollbackGuard.previousVersion ?? '—',
                      activeRate: formatSupervisorRate({
                        numerator: versionDriftLatest.verified,
                        denominator: versionDriftLatest.runs,
                        rate: versionDriftLatest.successRate,
                      }),
                      previousRate: formatSupervisorRate({
                        numerator: Math.round(versionDriftBaseline.successRate * versionDriftBaseline.runs),
                        denominator: versionDriftBaseline.runs,
                        rate: versionDriftBaseline.successRate,
                      }),
                      activeP95: formatSupervisorDuration(versionDriftLatest.p95Ms),
                      previousP95: formatSupervisorDuration(versionDriftBaseline.p95Ms),
                    })}
              </span>
            </ConfigPageRow>
          )}
          {versionRollbackGuard.status === 'rollback-recommended' && (
            <Alert
              type="warning"
              message={t('islandDiagnostics.jev.versionDriftRollbackAlert', {
                active: versionRollbackGuard.activeVersion ?? '—',
                previous: versionRollbackGuard.previousVersion ?? '—',
                triggers: versionDriftTriggers || '—',
              })}
            />
          )}
          {supervisor?.autoInstallFrozen && (
            <ConfigPageRow label={t('islandDiagnostics.jev.autoInstall')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.jev.autoInstallFrozenValue', { version: supervisor.autoInstallFrozen.version })}
              </span>
            </ConfigPageRow>
          )}
          {supervisor?.rollbackGuard && (
            <ConfigPageRow label={t('islandDiagnostics.jev.versionDriftAutoRollback')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {supervisor.rollbackGuard.status === 'pending'
                  ? t('islandDiagnostics.jev.rollbackGuardPending', { version: supervisor.rollbackGuard.version })
                  : supervisor.rollbackGuard.status === 'rolled-back'
                    ? t('islandDiagnostics.jev.rollbackGuardDone', {
                        version: supervisor.rollbackGuard.version,
                        to: supervisor.rollbackGuard.toVersion ?? '—',
                      })
                    : supervisor.rollbackGuard.status === 'skipped'
                      ? t('islandDiagnostics.jev.rollbackGuardSkipped', {
                          version: supervisor.rollbackGuard.version,
                          error: supervisor.rollbackGuard.error ?? '—',
                        })
                      : t('islandDiagnostics.jev.rollbackGuardFailed', {
                          version: supervisor.rollbackGuard.version,
                          error: supervisor.rollbackGuard.error ?? '—',
                        })}
              </span>
            </ConfigPageRow>
          )}
          {(jev?.evolve_sample_count != null || jev?.evolve_untrained_samples != null) && (
            <ConfigPageRow label={t('islandDiagnostics.jev.evolvePool')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.jev.evolvePoolStats', {
                  total: jev.evolve_sample_count ?? 0,
                  untrained: jev.evolve_untrained_samples ?? 0,
                  trainedAt: jev.evolve_last_trained ?? '—',
                })}
              </span>
            </ConfigPageRow>
          )}
          {jev?.evolve_last_skipped && (
            <ConfigPageRow label={t('islandDiagnostics.jev.evolveLastSkipped')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {jev.evolve_last_skipped}
              </span>
            </ConfigPageRow>
          )}
          {jev?.last_install_blocked && (
            <Alert
              type="warning"
              message={t('islandDiagnostics.jev.lastInstallBlocked', { reason: jev.last_install_blocked })}
            />
          )}
          {jev?.error && <Alert type="error" message={jev.error} />}
          {rollbackResult && <Alert type={rollbackResult.type} message={rollbackResult.text} />}
        </ConfigPageSection>

        <ConfigPageSection
          title={t('islandDiagnostics.supervisor.title')}
          description={t('islandDiagnostics.supervisor.description')}
        >
          {!supervisor || supervisor.totals.runs === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandDiagnostics.supervisor.empty')}</div>
          ) : (
            <>
              <ConfigPageRow label={t('islandDiagnostics.supervisor.runs')} align="center">
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.supervisor.runStats', {
                    runs: supervisor.totals.runs,
                    verified: supervisor.totals.verified,
                    zeroGeneration: supervisor.totals.zeroGeneration ?? 0,
                    localIndependent: supervisor.totals.localIndependent ?? 0,
                    remoteInterventions: supervisor.totals.remoteInterventions ?? 0,
                    retries: supervisor.totals.retries ?? 0,
                    preCancel: supervisor.totals.preExecutionCancels ?? 0,
                  })}
                </span>
              </ConfigPageRow>
              {supervisorRates && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.metrics')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.metricsStats', {
                      success: formatSupervisorRate(supervisorRates.endToEndSuccess),
                      zero: formatSupervisorRate(supervisorRates.zeroGeneration),
                      local: formatSupervisorRate(supervisorRates.localIndependent),
                      remote: formatSupervisorRate(supervisorRates.remoteIntervention),
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorAudit && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.acceptanceAudit')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.acceptanceAuditStats', {
                      wrong: supervisorAudit.wrong,
                      audited: supervisorAudit.audited,
                      misaccept: formatSupervisorRate(supervisorAudit.misacceptance),
                      coverage: formatSupervisorRate(supervisorAudit.auditCoverage),
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorRates && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.remotePhases')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.remotePhasesStats', {
                      explore: formatSupervisorRate(supervisorRates.remoteExplore),
                      repair: formatSupervisorRate(supervisorRates.remoteRepair),
                      verify: formatSupervisorRate(supervisorRates.remoteVerify),
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorTeachingCost && supervisorTeachingCost.runs > 0 && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.teachingCost')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.teachingCostStats', {
                      runs: supervisorTeachingCost.runs,
                      remoteRuns: supervisorTeachingCost.remoteRuns,
                      avgCalls: formatSupervisorAverage(supervisorTeachingCost.avgToolCalls),
                      avgMs: formatSupervisorDuration(supervisorTeachingCost.avgDurationMs),
                      approved: supervisorTeachingCost.approvedSkills,
                      perSkillCalls: formatSupervisorAverage(supervisorTeachingCost.toolCallsPerApprovedSkill),
                      perSkillMs: formatSupervisorDuration(supervisorTeachingCost.durationMsPerApprovedSkill),
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorTemperature && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.temperature')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.temperatureStats', {
                      warmSuccess: formatSupervisorRate(supervisorTemperature.warm.success),
                      warmZero: formatSupervisorRate(supervisorTemperature.warm.zeroGeneration),
                      coldSuccess: formatSupervisorRate(supervisorTemperature.cold.success),
                      coldZero: formatSupervisorRate(supervisorTemperature.cold.zeroGeneration),
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorWarm && supervisorWarm.scheduled > 0 && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.warmSessions')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.warmSessionsStats', {
                      scheduled: supervisorWarm.scheduled,
                      created: supervisorWarm.created,
                      adopted: supervisorWarm.adopted,
                      expired: supervisorWarm.expired,
                      failed: supervisorWarm.failed,
                      hitRate: formatSupervisorRate(supervisorWarm.hitRate),
                      avgCreateMs: formatSupervisorDuration(supervisorWarm.avgCreateMs),
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorLatency && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.latency')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.latencyStats', {
                      wallP50: formatSupervisorDuration(supervisorLatency.wall.p50),
                      wallP95: formatSupervisorDuration(supervisorLatency.wall.p95),
                      activeP50: formatSupervisorDuration(supervisorLatency.active.p50),
                      activeP95: formatSupervisorDuration(supervisorLatency.active.p95),
                      waitP50: formatSupervisorDuration(supervisorLatency.approvalWait.p50),
                      waitP95: formatSupervisorDuration(supervisorLatency.approvalWait.p95),
                      samples: supervisorLatency.wall.samples,
                    })}
                  </span>
                </ConfigPageRow>
              )}
              {supervisorAudit?.byRisk.map(row => (
                <ConfigPageRow
                  key={`audit:${row.risk}`}
                  label={`${t('islandDiagnostics.supervisor.acceptanceRisk')} · ${row.risk}`}
                >
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.acceptanceRiskStats', {
                      wrong: row.wrong,
                      audited: row.audited,
                      rate: formatSupervisorRate(row.misacceptance),
                    })}
                  </span>
                </ConfigPageRow>
              ))}
              {supervisorBreakdowns && (
                ['versions', 'apps', 'actions'] as const
              ).flatMap(kind => supervisorBreakdowns[kind].map(row => (
                <ConfigPageRow key={`${kind}:${row.key}`} label={`${t(`islandDiagnostics.supervisor.${kind}`)} · ${row.key}`}>
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.breakdownStats', { runs: row.runs, verified: row.verified })}
                    {row.eligibleForTraining !== undefined
                      ? ` · ${t('islandDiagnostics.supervisor.eligible', { eligible: row.eligibleForTraining })}`
                      : ''}
                  </span>
                </ConfigPageRow>
              )))}
              {(supervisor.totals.teachingHints?.runs ?? 0) > 0 && (
                <ConfigPageRow label={t('islandDiagnostics.supervisor.teachingHints')} align="center">
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.hintStats', {
                      runs: supervisor.totals.teachingHints.runs,
                      saved: supervisor.totals.teachingHints.saved,
                    })}
                  </span>
                </ConfigPageRow>
              )}
              <ConfigPageRow label={t('islandDiagnostics.supervisor.coverage')} align="center">
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.supervisor.coverageStats', {
                    direct: supervisor.totals.coverage?.predictedDirect ?? 0,
                    notDirect: supervisor.totals.coverage?.predictedNotDirect ?? 0,
                    abstain: supervisor.totals.predictions?.abstained ?? 0,
                    unsupported: supervisor.totals.predictions?.unsupported ?? 0,
                  })}
                </span>
              </ConfigPageRow>
              {directSources.map(([reason, count]) => (
                <ConfigPageRow key={`direct:${reason}`} label={`${t('islandDiagnostics.supervisor.directSource')} · ${reason}`}>
                  <span className="ai00-x-island-assistant-config__mono">{count}</span>
                </ConfigPageRow>
              ))}
              {coverageReasons.map(item => (
                <ConfigPageRow
                  key={`${item.kind}:${item.reason}`}
                  label={`${item.kind === 'abstain'
                    ? t('islandDiagnostics.supervisor.abstain')
                    : t('islandDiagnostics.supervisor.unsupported')} · ${item.reason}`}
                >
                  <span className="ai00-x-island-assistant-config__mono">{item.count}</span>
                </ConfigPageRow>
              ))}
              {Object.values(supervisor.skills).map(skill => (
                <ConfigPageRow
                  key={`${skill.skillId}@${skill.skillVersion}`}
                  label={`${skill.skillId}@${skill.skillVersion}`}
                >
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.skillStats', {
                      stage: t(`islandDiagnostics.supervisor.stages.${skill.stage}`),
                      wouldBind: skill.wouldBind,
                      passes: skill.independentPass,
                      runs: skill.runs,
                    })}
                    {skill.lastAdapterFailure ? ` · ${skill.lastAdapterFailure}` : ''}
                  </span>
                </ConfigPageRow>
              ))}
              {teachingGaps.map(gap => (
                <ConfigPageRow key={gap.key} label={`${gap.appId} · ${gap.action}`}>
                  <span className="ai00-x-island-assistant-config__mono">
                    {t('islandDiagnostics.supervisor.teachingGap', {
                      stage: gap.failureStage,
                      reason: gap.reason,
                      count: gap.distinctTasks ?? gap.count,
                    })}
                    {isSafetyGap(gap) ? ` · ${t('islandDiagnostics.supervisor.safetyIsolated')}` : ''}
                    {typeof gap.pausedUntil === 'number' && gap.pausedUntil > Date.now()
                      ? ` · ${t('islandDiagnostics.supervisor.gapPaused')}`
                      : ''}
                    {(gap.ineffectiveRepairs ?? 0) > 0
                      ? ` · ${t('islandDiagnostics.supervisor.gapIneffective', { count: gap.ineffectiveRepairs })}`
                      : ''}
                  </span>
                </ConfigPageRow>
              ))}
              <ConfigPageRow label={t('islandDiagnostics.supervisor.teachingBudget')} align="center">
                <span className="ai00-x-island-assistant-config__mono">
                  {t('islandDiagnostics.supervisor.teachingBudgetStats', {
                    total: teachingBudget.total,
                    actionable: teachingBudget.actionable,
                    paused: teachingBudget.paused,
                    ineffective: teachingBudget.ineffective,
                  })}
                </span>
              </ConfigPageRow>
            </>
          )}
        </ConfigPageSection>

        <ConfigPageSection
          title={t('islandDiagnostics.declarative.title')}
          description={t('islandDiagnostics.declarative.description')}
        >
          {declarativeSkills.length > 0 && (
            <ConfigPageRow label={t('islandDiagnostics.declarative.capability')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.declarative.capabilityStats', {
                  total: declarativeCapability.total,
                  ready: declarativeCapability.byStage.ready,
                  shadow: declarativeCapability.byStage.shadow,
                  paused: declarativeCapability.byStage.paused,
                  transfer: declarativeCapability.transfer,
                  composite: declarativeCapability.composite,
                  parameterized: declarativeCapability.parameterized,
                  rate: Math.round(declarativeCapability.passRate * 100),
                })}
              </span>
            </ConfigPageRow>
          )}
          {declarativeSkills.length > 0 && declarativeCapability.firstReuse && (
            <ConfigPageRow label={t('islandDiagnostics.declarative.firstReuse')} align="center">
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.declarative.firstReuseStats', {
                  success: declarativeCapability.firstReuse.success,
                  observed: declarativeCapability.firstReuse.observed,
                  pending: declarativeCapability.firstReuse.pending,
                  rate: declarativeCapability.firstReuse.rate === null
                    ? '—'
                    : `${Math.round(declarativeCapability.firstReuse.rate * 100)}%`,
                })}
              </span>
            </ConfigPageRow>
          )}
          {declarativeSkills.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandDiagnostics.declarative.empty')}</div>
          ) : declarativeSkills.slice().reverse().slice(0, 8).map(skill => (
            <ConfigPageRow
              key={skill.id}
              label={`${skill.appId} · ${skill.command}${skill.steps?.length
                ? `（${t('islandDiagnostics.declarative.composition', { count: skill.steps.length })}）`
                : ''}${skill.transferredFromAppId
                ? ` · ${t('islandDiagnostics.declarative.transferredFrom', { app: skill.transferredFromAppId })}`
                : ''}${skill.slots && Object.keys(skill.slots).length
                ? ` · ${t('islandDiagnostics.declarative.slots', { count: Object.keys(skill.slots).length })}`
                : ''}`}
            >
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.declarative.stats', {
                  stage: t(`islandDiagnostics.supervisor.stages.${skill.stage}`),
                  risk: skill.risk,
                  verifier: skill.verifier.id,
                  passes: skill.independentPass,
                  runs: skill.runs,
                })}
                {skill.lastFailReason
                  ? ` · ${t('islandDiagnostics.declarative.lastFailure', { reason: skill.lastFailReason })}`
                  : ''}
                {skill.slotTemplate
                  ? ` · ${t('islandDiagnostics.declarative.slotTemplate', { template: skill.slotTemplate })}`
                  : ''}
              </span>
            </ConfigPageRow>
          ))}
        </ConfigPageSection>

        <ConfigPageSection
          title={t('islandDiagnostics.teacherLessons.title')}
          description={t('islandDiagnostics.teacherLessons.description')}
        >
          {teacherLessons.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandDiagnostics.teacherLessons.empty')}</div>
          ) : teacherLessons.slice().sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0)).slice(0, 8).map(lesson => (
            <ConfigPageRow
              key={lesson.id}
              label={`${lesson.appId} · ${lesson.command}${lesson.canonicalChat ? ` · 「${lesson.canonicalChat}」` : ''}`}
            >
              <span className="ai00-x-island-assistant-config__mono">
                {t('islandDiagnostics.teacherLessons.stats', {
                  uses: lesson.uses ?? 0,
                  fastHits: lesson.fastHits ?? 0,
                  studentHits: lesson.studentHits ?? 0,
                  studentFails: lesson.studentFails ?? 0,
                  directFails: lesson.directFails ?? 0,
                })}
                {lesson.sourceTaskId
                  ? ` · ${t('islandDiagnostics.teacherLessons.source', { task: lesson.sourceTaskId.slice(0, 8) })}`
                  : ''}
              </span>
            </ConfigPageRow>
          ))}
        </ConfigPageSection>

        <ConfigPageSection
          title={t('islandDiagnostics.samples.title')}
          description={t('islandDiagnostics.samples.description')}
        >
          {sampleNote && <Alert type={sampleNote.type} message={sampleNote.text} />}
          {samples.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandDiagnostics.samples.empty')}</div>
          ) : samples.map(sample => (
            <ConfigPageRow
              key={sample.taskId}
              label={`${sample.appId} · ${sample.action}${sample.skillId ? ` · ${sample.skillId}` : ''}${sample.jevVersion ? ` · ${sample.jevVersion}` : ''}`}
            >
              <div className="ai00-x-island-assistant-config__inline">
                <span className="ai00-x-island-assistant-config__mono">{sample.text}</span>
                <Button
                  variant={revokeConfirmTaskId === sample.taskId ? 'danger' : 'secondary'}
                  size="small"
                  disabled={revokeBusyTaskId === sample.taskId}
                  onClick={() => void handleRevokeSample(sample.taskId)}
                >
                  {revokeConfirmTaskId === sample.taskId
                    ? t('islandDiagnostics.samples.confirmRevoke')
                    : t('islandDiagnostics.samples.revoke')}
                </Button>
                <Button
                  variant={miswriteConfirmTaskId === sample.taskId ? 'danger' : 'secondary'}
                  size="small"
                  disabled={revokeBusyTaskId === sample.taskId}
                  onClick={() => void handleMiswriteRevoke(sample.taskId)}
                >
                  {miswriteConfirmTaskId === sample.taskId
                    ? t('islandDiagnostics.samples.confirmMiswrite')
                    : t('islandDiagnostics.samples.miswriteRevoke')}
                </Button>
                {(revokeConfirmTaskId === sample.taskId || miswriteConfirmTaskId === sample.taskId) && (
                  <Button
                    variant="ghost"
                    size="small"
                    onClick={() => { setRevokeConfirmTaskId(undefined); setMiswriteConfirmTaskId(undefined) }}
                  >
                    {t('islandDiagnostics.samples.cancel')}
                  </Button>
                )}
              </div>
            </ConfigPageRow>
          ))}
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

        <ConfigPageSection title={t('islandDiagnostics.context.title')} description={t('islandDiagnostics.context.description')}>
          {contextLog.length === 0 ? (
            <div className="ai00-x-island-assistant-config__empty">{t('islandDiagnostics.context.empty')}</div>
          ) : (
            <div className="ai00-x-island-assistant-config__diagnostics-list">
              {contextLog.slice().reverse().map((entry, index) => (
                <div className="ai00-x-island-assistant-config__diagnostics-row" key={`${entry.at}-${index}`}>
                  <span className="ai00-x-island-assistant-config__mono">
                    {new Date(entry.at).toLocaleTimeString()}
                  </span>
                  <span className="ai00-x-island-assistant-config__mono">
                    P0 {entry.p0} · P1 {entry.p1} · P2 {entry.p2} · P3 {entry.p3}
                  </span>
                  <span>{t('islandDiagnostics.context.memories', { count: entry.memories.length })}</span>
                  <span className="ai00-x-island-assistant-config__mono">{entry.total}/{entry.budget}</span>
                  <span className="ai00-x-island-assistant-config__item-title">
                    {entry.truncated.length
                      ? t('islandDiagnostics.context.truncated', { tiers: entry.truncated.join('/') })
                      : ''}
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
