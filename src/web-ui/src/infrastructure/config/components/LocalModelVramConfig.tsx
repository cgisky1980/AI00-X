/**
 * LocalModelVramConfig — 本地模型（RWKV）显存策略。
 *
 * 背景：RWKV 是常驻引擎（智能路由分类 / 本地工具轮），Rust 侧默认
 * `keep_alive_secs = -1`（永不卸载）。只用云端模型时用户会希望把这块
 * 显存让出来；推理池本身已支持按策略闲置卸载：
 *   -1 常驻 / 0 用完即卸 / >0 秒后卸载（下次真正调用时懒加载重载）。
 *
 * 这里只读写 `vram_manager` 配置并提供手动释放，不改引擎实现。
 * 保存后调用一次 `vram_list_engines`：该命令内部会 refresh Rust 侧
 * vram_manager 的静态配置副本，策略在下一个空闲轮询周期（≤500ms）生效。
 */
import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button, Select, Switch, type SelectOption } from '@/component-library';
import { vramAPI } from '@/infrastructure/api/service-api/VramAPI';
import { notificationService } from '@/shared/notification-system';
import { useVramStatus } from '@/shared/vram/useVramStatus';
import { createLogger } from '@/shared/utils/logger';
import { configManager } from '../services/ConfigManager';
import { ConfigPageRow } from './common';

const log = createLogger('LocalModelVramConfig');

const ENGINE_ID = 'rwkv-llm';

/**
 * 与 Rust `VramManagerConfig::default()` 对齐：配置里还没有 `vram_manager`
 * （Option::None 不序列化）时，写回不能把其它字段变成缺省以外的值。
 */
const DEFAULT_VRAM_CONFIG = {
  enabled: true,
  vram_reserve_mb: 1024,
  enable_pressure_eviction: true,
  eviction_cooldown_secs: 60,
  enable_vram_tiers: true,
  enable_predictive_warmup: true,
  engine_policies: {} as Record<string, Record<string, unknown>>,
};

type VramConfig = typeof DEFAULT_VRAM_CONFIG;

/**
 * keep_alive 选项（秒）。Rust 把 180 当「用内置默认」的哨兵值，
 * 因此这里不能提供 180 这个选项。
 */
const KEEP_ALIVE_VALUES = [-1, 600, 300, 60, 0] as const;

const readVramConfig = async (): Promise<VramConfig> => {
  try {
    const stored = await configManager.getConfig<Partial<VramConfig>>('vram_manager');
    return {
      ...DEFAULT_VRAM_CONFIG,
      ...stored,
      engine_policies: {
        ...DEFAULT_VRAM_CONFIG.engine_policies,
        ...(stored?.engine_policies ?? {}),
      },
    };
  } catch {
    return { ...DEFAULT_VRAM_CONFIG, engine_policies: {} };
  }
};

const errorText = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

export const LocalModelVramConfig: React.FC = () => {
  const { t } = useTranslation('settings/ai-model');
  const { engines, releaseEngine } = useVramStatus();
  const [config, setConfig] = useState<VramConfig>(DEFAULT_VRAM_CONFIG);
  const [saving, setSaving] = useState(false);
  const [releasing, setReleasing] = useState(false);

  const refresh = useCallback(async () => {
    setConfig(await readVramConfig());
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const policy = config.engine_policies[ENGINE_ID] ?? {};
  const keepAlive = typeof policy.keep_alive_secs === 'number' ? policy.keep_alive_secs : -1;
  const engine = engines.find((item) => item.engineId === ENGINE_ID) ?? null;

  const persist = useCallback(
    async (next: VramConfig) => {
      setConfig(next);
      setSaving(true);
      try {
        await configManager.setConfig('vram_manager', next);
        // 刷新 Rust 侧静态配置副本（策略在空闲轮询下一轮生效）
        await vramAPI.listEngines().catch(() => undefined);
        notificationService.success(t('localModelVram.saved'));
      } catch (error) {
        log.error('Failed to save local model VRAM policy', error);
        notificationService.error(
          t('localModelVram.saveFailed', { error: errorText(error) }),
        );
        await refresh();
      } finally {
        setSaving(false);
      }
    },
    [refresh, t],
  );

  const handleKeepAliveChange = useCallback(
    (value: string | number | Array<string | number>) => {
      const raw = Array.isArray(value) ? value[0] : value;
      const secs = Number(raw);
      if (!Number.isFinite(secs)) return;
      void persist({
        ...config,
        engine_policies: {
          ...config.engine_policies,
          [ENGINE_ID]: {
            ...(config.engine_policies[ENGINE_ID] ?? {}),
            keep_alive_secs: secs,
          },
        },
      });
    },
    [config, persist],
  );

  const handleWarmupChange = useCallback(
    (checked: boolean) => {
      void persist({ ...config, enable_predictive_warmup: checked });
    },
    [config, persist],
  );

  const handleRelease = useCallback(async () => {
    setReleasing(true);
    try {
      await releaseEngine(ENGINE_ID);
      notificationService.success(t('localModelVram.released'));
    } catch (error) {
      notificationService.error(
        t('localModelVram.releaseFailed', { error: errorText(error) }),
      );
    } finally {
      setReleasing(false);
    }
  }, [releaseEngine, t]);

  const keepAliveOptions: SelectOption[] = KEEP_ALIVE_VALUES.map((value) => ({
    value: String(value),
    label: t(
      value === -1
        ? 'localModelVram.keepAlive.forever'
        : value === 600
          ? 'localModelVram.keepAlive.tenMinutes'
          : value === 300
            ? 'localModelVram.keepAlive.fiveMinutes'
            : value === 60
              ? 'localModelVram.keepAlive.oneMinute'
              : 'localModelVram.keepAlive.immediate',
    ),
  }));

  const statusText = !engine
    ? t('localModelVram.status.unknown')
    : engine.busy
      ? t('localModelVram.status.busy')
      : engine.resident
        ? t('localModelVram.status.resident', {
            size: engine.estimateVramMb ? ` · ${engine.estimateVramMb} MB` : '',
          })
        : t('localModelVram.status.idle');

  return (
    <>
      <ConfigPageRow
        label={t('localModelVram.status.label')}
        description={statusText}
        align="center"
      >
        {engine?.resident && (
          <Button
            variant="secondary"
            size="small"
            disabled={engine.busy || releasing}
            onClick={() => void handleRelease()}
          >
            {releasing ? t('localModelVram.releasing') : t('localModelVram.release')}
          </Button>
        )}
      </ConfigPageRow>

      <ConfigPageRow
        label={t('localModelVram.keepAlive.label')}
        description={t('localModelVram.keepAlive.description')}
        align="center"
      >
        <Select
          value={String(keepAlive)}
          onChange={handleKeepAliveChange}
          options={keepAliveOptions}
          size="small"
          disabled={saving}
        />
      </ConfigPageRow>

      <ConfigPageRow
        label={t('localModelVram.predictiveWarmup.label')}
        description={t('localModelVram.predictiveWarmup.description')}
        align="center"
      >
        <Switch
          checked={config.enable_predictive_warmup}
          onChange={(event) => handleWarmupChange(event.target.checked)}
          size="small"
          disabled={saving}
        />
      </ConfigPageRow>
    </>
  );
};

export default LocalModelVramConfig;
