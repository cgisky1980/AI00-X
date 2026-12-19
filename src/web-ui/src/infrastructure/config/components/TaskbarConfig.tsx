import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { RefreshCw } from 'lucide-react';
import { Alert, Button } from '@/component-library';
import {
  ConfigPageContent,
  ConfigPageHeader,
  ConfigPageLayout,
  ConfigPageSection,
  ConfigPageRow,
} from './common';
import { createLogger } from '@/shared/utils/logger';
import './TaskbarConfig.scss';

const log = createLogger('TaskbarConfig');

interface WinrustStatus {
  supported: boolean;
  installed: boolean;
  running: boolean;
  version: string | null;
  style: string | null;
  explorerReplaced: boolean;
  configWritable: boolean;
  followsWindows: boolean;
}

const TaskbarConfig: React.FC = () => {
  const { t } = useTranslation('settings');
  const isTauri =
    typeof window !== 'undefined' &&
    ('__TAURI__' in window || '__TAURI_INTERNALS__' in window);
  const [status, setStatus] = useState<WinrustStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const loadStatus = useCallback(async () => {
    if (!isTauri) {
      setStatus(null);
      return;
    }
    setLoading(true);
    setError('');
    try {
      const next = await invoke<WinrustStatus>('winrust_status');
      setStatus(next);
    } catch (e) {
      log.error('Failed to query WinRust status', e);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [isTauri]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const valueClass = (ok: boolean) =>
    `ai00-x-taskbar-config__value ${
      ok ? 'ai00-x-taskbar-config__value--ok' : 'ai00-x-taskbar-config__value--muted'
    }`;

  return (
    <ConfigPageLayout className="ai00-x-taskbar-config">
      <ConfigPageHeader title={t('taskbar.title')} subtitle={t('taskbar.subtitle')} />
      <ConfigPageContent className="ai00-x-taskbar-config__content">
        <ConfigPageSection
          title={t('taskbar.statusSection')}
          description={t('taskbar.statusDescription')}
          extra={
            <Button
              variant="ghost"
              size="small"
              onClick={() => void loadStatus()}
              disabled={loading || !isTauri}
            >
              <RefreshCw
                size={14}
                className={loading ? 'ai00-x-taskbar-config__spin' : undefined}
              />
              {t('taskbar.refresh')}
            </Button>
          }
        >
          <div className="ai00-x-taskbar-config__alerts">
            {!isTauri && <Alert type="info" message={t('taskbar.alerts.notTauri')} />}
            {error && (
              <Alert
                type="error"
                message={t('taskbar.alerts.queryFailed', { message: error })}
              />
            )}
            {status && !status.supported && (
              <Alert type="info" message={t('taskbar.alerts.unsupported')} />
            )}
            {status?.supported && status.explorerReplaced && (
              <Alert type="warning" message={t('taskbar.alerts.conflict')} />
            )}
            {status?.supported && status.followsWindows && (
              <Alert type="warning" message={t('taskbar.alerts.followsWindows')} />
            )}
            {status?.supported && status.installed && !status.configWritable && (
              <Alert type="warning" message={t('taskbar.alerts.notWritable')} />
            )}
          </div>

          <ConfigPageRow label={t('taskbar.rows.platform')} align="center">
            <span
              className={valueClass(Boolean(status?.supported))}
            >
              {status?.supported
                ? t('taskbar.values.supported')
                : t('taskbar.values.unsupported')}
            </span>
          </ConfigPageRow>

          {status?.supported && (
            <>
              <ConfigPageRow label={t('taskbar.rows.installed')} align="center">
                <span className={valueClass(status.installed)}>
                  {status.installed
                    ? t('taskbar.values.installed')
                    : t('taskbar.values.notInstalled')}
                </span>
              </ConfigPageRow>
              <ConfigPageRow label={t('taskbar.rows.running')} align="center">
                <span className={valueClass(status.running)}>
                  {status.running
                    ? t('taskbar.values.running')
                    : t('taskbar.values.notRunning')}
                </span>
              </ConfigPageRow>
              <ConfigPageRow label={t('taskbar.rows.version')} align="center">
                <span className={valueClass(true)}>
                  {status.version ?? t('taskbar.values.none')}
                </span>
              </ConfigPageRow>
              <ConfigPageRow label={t('taskbar.rows.style')} align="center">
                <span className={valueClass(true)}>
                  {status.style ?? t('taskbar.values.none')}
                </span>
              </ConfigPageRow>
              <ConfigPageRow label={t('taskbar.rows.writable')} align="center">
                <span className={valueClass(status.configWritable)}>
                  {status.configWritable
                    ? t('taskbar.values.writable')
                    : t('taskbar.values.notWritable')}
                </span>
              </ConfigPageRow>
            </>
          )}
        </ConfigPageSection>

        <ConfigPageSection title={t('taskbar.aboutSection')}>
          <Alert type="info" message={t('taskbar.alerts.about')} />
        </ConfigPageSection>
      </ConfigPageContent>
    </ConfigPageLayout>
  );
};

export default TaskbarConfig;
