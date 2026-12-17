/**
 * LocalGgufContextConfig — 本地 GGUF 模型的上下文长度设置（按模型记忆）。
 *
 * 自动档位：按显卡总显存固定预算（75%）扣除权重、固定开销与 ASR/TTS/意图路由
 * 预留后，从 4K~1M 档位里选不超过训练上下文的最大可行值。
 * 手动档位：覆盖并存到 `ai.local_gguf_context`（key = GGUF 绝对路径）；
 * 保存后下次加载模型时生效。
 */
import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { Select, type SelectOption } from '@/component-library';
import { notificationService } from '@/shared/notification-system';
import { createLogger } from '@/shared/utils/logger';
import { configManager } from '../services/ConfigManager';
import { ConfigPageRow } from './common';

const log = createLogger('LocalGgufContextConfig');

interface GgufContextRow {
  ggufPath: string;
  display: string;
  trainedContext: number;
  autoContext: number;
  manualContext?: number | null;
  effectiveContext: number;
  kvBytesPerToken: number;
  kvBytes: number;
  weightBytes: number;
  estimatedVramBytes: number;
  totalVramBytes?: number | null;
  overrideRaw?: string | null;
  autoBudgetPercent: number;
  auxEngineReserveBytes: number;
  overBudget: boolean;
}

const CONTEXT_LADDER = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

const formatTokens = (tokens: number): string => {
  if (tokens >= 1048576) {
    const m = tokens / 1048576;
    return `${Number.isInteger(m) ? m : m.toFixed(1)}M`;
  }
  if (tokens >= 1024) return `${Math.round(tokens / 1024)}K`;
  return String(tokens);
};

const formatBytes = (bytes: number): string => `${(bytes / 1024 ** 3).toFixed(1)} GB`;

export const LocalGgufContextConfig: React.FC = () => {
  const { t } = useTranslation('settings/ai-model');
  const [rows, setRows] = useState<GgufContextRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [savingKey, setSavingKey] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const list = await invoke<GgufContextRow[]>('gguf_context_infos');
      setRows(list);
    } catch (error) {
      log.warn('Failed to load local GGUF context infos', error);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleSelect = useCallback(
    async (row: GgufContextRow, value: string | number | Array<string | number>) => {
      const raw = Array.isArray(value) ? value[0] : value;
      const selected = String(raw);
      setSavingKey(row.ggufPath);
      try {
        const stored = await configManager.getConfig<Record<string, string>>('ai.local_gguf_context');
        const next: Record<string, string> = { ...(stored ?? {}) };
        if (selected === 'auto') {
          delete next[row.ggufPath];
        } else {
          next[row.ggufPath] = selected;
        }
        await configManager.setConfig('ai.local_gguf_context', next);
        await refresh();
        notificationService.success(t('localGgufContext.saved'));
      } catch (error) {
        log.error('Failed to save local GGUF context override', error);
        notificationService.error(
          t('localGgufContext.saveFailed', {
            error: error instanceof Error ? error.message : String(error),
          }),
        );
        await refresh();
      } finally {
        setSavingKey(null);
      }
    },
    [refresh, t],
  );

  if (loading) {
    return (
      <ConfigPageRow label={t('localGgufContext.loading')} align="center">
        <span />
      </ConfigPageRow>
    );
  }

  if (rows.length === 0) {
    return (
      <ConfigPageRow
        label={t('localGgufContext.empty.label')}
        description={t('localGgufContext.empty.description')}
        align="center"
      >
        <span />
      </ConfigPageRow>
    );
  }

  return (
    <>
      {rows.map((row) => {
        const options: SelectOption[] = [
          {
            value: 'auto',
            label: t('localGgufContext.autoOption', { value: formatTokens(row.autoContext) }),
          },
        ];
        for (const tokens of CONTEXT_LADDER) {
          if (tokens > row.trainedContext) break;
          options.push({ value: String(tokens), label: formatTokens(tokens) });
        }
        if (row.manualContext != null) {
          const manualValue = String(row.manualContext);
          if (!options.some((option) => String(option.value) === manualValue)) {
            options.push({ value: manualValue, label: formatTokens(row.manualContext) });
          }
        }
        const selected = row.manualContext != null ? String(row.manualContext) : 'auto';
        const meta = t('localGgufContext.modelMeta', {
          trained: formatTokens(row.trainedContext),
          auto: formatTokens(row.autoContext),
          effective: formatTokens(row.effectiveContext),
          vram: formatBytes(row.estimatedVramBytes),
          kv: formatBytes(row.kvBytes),
        });
        const description = row.overBudget ? `${meta} · ${t('localGgufContext.overBudget')}` : meta;
        return (
          <ConfigPageRow key={row.ggufPath} label={row.display} description={description} align="center">
            <Select
              value={selected}
              onChange={(value) => void handleSelect(row, value)}
              options={options}
              size="small"
              disabled={savingKey === row.ggufPath}
            />
          </ConfigPageRow>
        );
      })}
    </>
  );
};

export default LocalGgufContextConfig;
