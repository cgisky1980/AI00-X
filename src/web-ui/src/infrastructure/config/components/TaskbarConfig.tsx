import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import {
  Download,
  FolderOpen,
  Loader2,
  PlayCircle,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import { Alert, Button } from '@/component-library';
import {
  ConfigPageContent,
  ConfigPageHeader,
  ConfigPageLayout,
  ConfigPageSection,
  ConfigPageRow,
} from './common';
import { createLogger } from '@/shared/utils/logger';
import { syncWinrustSkin } from '@/infrastructure/theme/integrations/WinrustSkinSync';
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

interface WinrustInstaller {
  path: string;
  version: string | null;
  sha256: string;
  cached: boolean;
}

type BusyAction = 'install' | 'uninstall' | 'try' | null;

interface Notice {
  type: 'success' | 'error' | 'info' | 'warning';
  text: string;
}

function errorMessage(error: unknown): string {
  if (typeof error === 'string') return error;
  if (error instanceof Error) return error.message;
  return String(error);
}

const TaskbarConfig: React.FC = () => {
  const { t } = useTranslation('settings');
  const isTauri =
    typeof window !== 'undefined' &&
    ('__TAURI__' in window || '__TAURI_INTERNALS__' in window);
  const [status, setStatus] = useState<WinrustStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState<BusyAction>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [confirmUninstall, setConfirmUninstall] = useState(false);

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
      setError(errorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [isTauri]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const runInstall = useCallback(
    async (localPath?: string) => {
      if (!isTauri) return;
      setBusy('install');
      setNotice(null);
      try {
        let exePath = localPath;
        let version: string | null = null;
        if (!exePath) {
          const installer = await invoke<WinrustInstaller>('winrust_fetch_installer');
          exePath = installer.path;
          version = installer.version;
        }
        const next = await invoke<WinrustStatus>('winrust_install', {
          request: { exePath },
        });
        setStatus(next);
        setNotice({
          type: 'success',
          text: version
            ? t('taskbar.messages.installSuccess', { version })
            : t('taskbar.messages.installSuccessLocal'),
        });
        void syncWinrustSkin();
      } catch (e) {
        log.error('WinRust install failed', e);
        setNotice({
          type: 'error',
          text: t('taskbar.messages.installFailed', { message: errorMessage(e) }),
        });
      } finally {
        setBusy(null);
      }
    },
    [isTauri, t]
  );

  const handlePickLocal = useCallback(async () => {
    if (!isTauri) return;
    try {
      const selected = await open({
        multiple: false,
        directory: false,
        filters: [{ name: 'WinRust.exe', extensions: ['exe'] }],
      });
      if (typeof selected === 'string' && selected) {
        await runInstall(selected);
      }
    } catch (e) {
      log.error('WinRust installer picker failed', e);
      setNotice({
        type: 'error',
        text: t('taskbar.messages.pickFailed', { message: errorMessage(e) }),
      });
    }
  }, [isTauri, runInstall, t]);

  const runUninstall = useCallback(async () => {
    if (!isTauri) return;
    setConfirmUninstall(false);
    setBusy('uninstall');
    setNotice(null);
    try {
      const next = await invoke<WinrustStatus>('winrust_uninstall');
      setStatus(next);
      setNotice({ type: 'success', text: t('taskbar.messages.uninstallSuccess') });
    } catch (e) {
      log.error('WinRust uninstall failed', e);
      setNotice({
        type: 'error',
        text: t('taskbar.messages.uninstallFailed', { message: errorMessage(e) }),
      });
    } finally {
      setBusy(null);
    }
  }, [isTauri, t]);

  const runTry = useCallback(async () => {
    if (!isTauri) return;
    setBusy('try');
    setNotice(null);
    try {
      const installer = await invoke<WinrustInstaller>('winrust_fetch_installer');
      await invoke('winrust_try', { request: { exePath: installer.path } });
      setNotice({ type: 'info', text: t('taskbar.messages.tryStarted') });
    } catch (e) {
      log.error('WinRust trial failed', e);
      setNotice({
        type: 'error',
        text: t('taskbar.messages.tryFailed', { message: errorMessage(e) }),
      });
    } finally {
      setBusy(null);
    }
  }, [isTauri, t]);

  const valueClass = (ok: boolean) =>
    `ai00-x-taskbar-config__value ${
      ok ? 'ai00-x-taskbar-config__value--ok' : 'ai00-x-taskbar-config__value--muted'
    }`;

  const actionsDisabled = busy !== null;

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
            {notice && <Alert type={notice.type} message={notice.text} />}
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
            <span className={valueClass(Boolean(status?.supported))}>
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

        {status?.supported && (
          <ConfigPageSection
            title={t('taskbar.actionsSection')}
            description={t('taskbar.actions.hint')}
          >
            {confirmUninstall ? (
              <div className="ai00-x-taskbar-config__confirm">
                <Alert type="warning" message={t('taskbar.actions.confirmUninstall')} />
                <div className="ai00-x-taskbar-config__actions">
                  <Button
                    variant="secondary"
                    onClick={() => void runUninstall()}
                    disabled={actionsDisabled}
                  >
                    {busy === 'uninstall' ? (
                      <Loader2 size={14} className="ai00-x-taskbar-config__spin" />
                    ) : (
                      <Trash2 size={14} />
                    )}
                    {busy === 'uninstall'
                      ? t('taskbar.actions.uninstalling')
                      : t('taskbar.actions.confirm')}
                  </Button>
                  <Button
                    variant="ghost"
                    onClick={() => setConfirmUninstall(false)}
                    disabled={actionsDisabled}
                  >
                    {t('taskbar.actions.cancel')}
                  </Button>
                </div>
              </div>
            ) : (
              <div className="ai00-x-taskbar-config__actions">
                {status.installed ? (
                  <Button
                    variant="secondary"
                    onClick={() => setConfirmUninstall(true)}
                    disabled={actionsDisabled}
                  >
                    <Trash2 size={14} />
                    {t('taskbar.actions.uninstall')}
                  </Button>
                ) : (
                  <>
                    <Button
                      variant="primary"
                      onClick={() => void runInstall()}
                      disabled={actionsDisabled || status.explorerReplaced}
                    >
                      {busy === 'install' ? (
                        <Loader2 size={14} className="ai00-x-taskbar-config__spin" />
                      ) : (
                        <Download size={14} />
                      )}
                      {busy === 'install'
                        ? t('taskbar.actions.installing')
                        : t('taskbar.actions.install')}
                    </Button>
                    <Button
                      variant="secondary"
                      onClick={() => void runTry()}
                      disabled={actionsDisabled || status.explorerReplaced}
                    >
                      {busy === 'try' ? (
                        <Loader2 size={14} className="ai00-x-taskbar-config__spin" />
                      ) : (
                        <PlayCircle size={14} />
                      )}
                      {busy === 'try'
                        ? t('taskbar.actions.trying')
                        : t('taskbar.actions.try')}
                    </Button>
                    <Button
                      variant="ghost"
                      onClick={() => void handlePickLocal()}
                      disabled={actionsDisabled || status.explorerReplaced}
                    >
                      <FolderOpen size={14} />
                      {t('taskbar.actions.pickLocal')}
                    </Button>
                  </>
                )}
              </div>
            )}
          </ConfigPageSection>
        )}

        <ConfigPageSection title={t('taskbar.aboutSection')}>
          <Alert type="info" message={t('taskbar.alerts.about')} />
        </ConfigPageSection>
      </ConfigPageContent>
    </ConfigPageLayout>
  );
};

export default TaskbarConfig;
