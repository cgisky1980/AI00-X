/**
 * SettingsPage — 个人设置页（工作台侧栏头像 →「我的账号」场景整页）
 *
 * 2026-12-03 从社区窗口 rail 搬入工作台，并合并原「设置 · 账户/关于」两页签：
 * - 账号资料：资料编辑（昵称/签名/联系方式）+ 账号信息/积分入口 + Ai00-S 用量
 * - 个人形象：形象编辑器从账号资料拆出，单独一页
 * - 安全：修改密码 / 退出登录
 * - 数据与设备：设备绑定、聊天记录备份
 * - 通知与隐私 / 关于（含检查更新与许可证）；外观只在「设置」里维护
 *
 * 工作台用 memberChatStore.initAccount() 轻量装数据（不建 WS）。
 */
import React, { useCallback, useEffect, useState } from 'react';
import { useI18n } from '@/infrastructure/i18n';
import {
  Button,
  confirmDialog,
  Input,
  Switch,
  Tag,
  toastError,
  toastSuccess,
} from '@/component-library';
import {
  Bell,
  Coins,
  Crown,
  Database,
  Gift,
  Info,
  LogOut,
  RefreshCw,
  ShieldCheck,
  Smile,
  User,
} from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { formatVersion, getVersionInfo } from '@/shared/utils/version';
import { tokenManager } from '@/infrastructure/auth/TokenManager';
import { AvatarProfileEditor } from '@/infrastructure/config/components/AvatarProfileEditor';
import { ProfileEditSection } from '@/infrastructure/config/components/ProfileEditSection';
import DeviceBindingSection from '@/infrastructure/config/components/DeviceBindingSection';
import ChatHistoryBackupSection from '@/infrastructure/config/components/ChatHistoryBackupSection';
import { getMemberProfile } from '@/infrastructure/account/api';
import { requestCreditsTab } from '@/app/scenes/credits/creditsSceneEvents';
import { changeMemberPassword, memberLogout } from '../chatApi';
import { MemberAvatar } from '../components/MemberAvatar';
import { NOTIFY_DESKTOP_KEY, useMemberChatStore } from '../store/memberChatStore';
import './SettingsPage.scss';

type SettingsSection =
  | 'profile'
  | 'avatar'
  | 'security'
  | 'data'
  | 'notifications'
  | 'about';

interface UsageWindow {
  used: number;
  limit: number;
}

interface AccountRateLimits {
  window_5h: UsageWindow;
  weekly: UsageWindow;
  monthly: UsageWindow;
}

/** /ai00-s/api/ai/me 的扩展资料字段（旧版接口，仅本页展示/编辑用）。 */
interface AccountDetails {
  phone?: string | null;
  location?: string | null;
  website?: string | null;
  birthdate?: string | null;
  gender?: string | null;
  preferred_language?: string | null;
}

interface AccountMe {
  email?: string | null;
  rateLimits?: AccountRateLimits | null;
  details?: AccountDetails;
}

interface AppUpdateInfo {
  version: string;
  current_version: string;
  notes: string | null;
}

interface AppUpdateStatus {
  update_available: boolean;
  info: AppUpdateInfo | null;
}

const renderUsageBar = (used: number, limit: number, unlimitedText: string): React.ReactNode => {
  if (limit <= 0) return <span className="ai00-x-account-config__unlimited">{unlimitedText}</span>;
  const pct = Math.min((used / limit) * 100, 100);
  return (
    <div className="ai00-x-account-config__usage">
      <div className="ai00-x-account-config__usage-bar">
        <div
          className={`ai00-x-account-config__usage-fill${pct > 80 ? ' ai00-x-account-config__usage-fill--high' : ''}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="ai00-x-account-config__usage-text">
        {used} / {limit}
      </span>
    </div>
  );
};

/* ===== 账号资料 ===== */
const ProfileSection: React.FC<{
  me: AccountMe | null;
  refreshing: boolean;
  onRefresh: () => void;
}> = ({ me, refreshing, onRefresh }) => {
  const { t } = useI18n();
  const myProfile = useMemberChatStore((s) => s.myProfile);
  const loadMyProfile = useMemberChatStore((s) => s.loadMyProfile);

  const refreshAll = async (): Promise<void> => {
    await loadMyProfile();
    onRefresh();
  };

  return (
    <div className="member-chat__settings-content">
      {myProfile ? (
        <ProfileEditSection
          key={myProfile.avatarRevision}
          profile={myProfile}
          details={me?.details}
          onUpdated={refreshAll}
        />
      ) : (
        <p className="member-chat__settings-hint">
          {t('memberChat.profileLoading', { defaultValue: '资料加载中…' })}
        </p>
      )}

      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.accountInfo', { defaultValue: '账号信息' })}
        </span>
        <dl className="member-chat__kv-grid">
          <div className="member-chat__kv-item">
            <dt>{t('memberChat.username', { defaultValue: '用户名' })}</dt>
            <dd>{myProfile?.username || '—'}</dd>
          </div>
          <div className="member-chat__kv-item">
            <dt>{t('memberChat.memberId', { defaultValue: '会员 ID' })}</dt>
            <dd className="ds-data">{myProfile?.memberId ?? '—'}</dd>
          </div>
          <div className="member-chat__kv-item">
            <dt>{t('memberChat.planTier', { defaultValue: '套餐' })}</dt>
            <dd>
              <Tag color="blue">{myProfile?.planTier || 'free'}</Tag>
            </dd>
          </div>
          <div className="member-chat__kv-item">
            <dt>{t('memberChat.email', { defaultValue: '邮箱' })}</dt>
            <dd>{myProfile?.email || me?.email || '—'}</dd>
          </div>
        </dl>
      </div>

      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.creditsGroup', { defaultValue: '积分与会员' })}
        </span>
        <div className="member-chat__settings-actions">
          <Button variant="secondary" size="small" onClick={() => requestCreditsTab('recharge')}>
            <Coins size={14} aria-hidden />
            {t('memberChat.creditsRecharge', { defaultValue: '积分包' })}
          </Button>
          <Button variant="secondary" size="small" onClick={() => requestCreditsTab('membership')}>
            <Crown size={14} aria-hidden />
            {t('memberChat.creditsMembership', { defaultValue: '会员' })}
          </Button>
          <Button variant="secondary" size="small" onClick={() => requestCreditsTab('invite')}>
            <Gift size={14} aria-hidden />
            {t('memberChat.creditsInvite', { defaultValue: '邀请好友' })}
          </Button>
        </div>
      </div>

      <div className="member-chat__settings-group">
        <div className="member-chat__settings-group-head">
          <span className="member-chat__settings-label">
            {t('memberChat.usageTitle', { defaultValue: 'Ai00-S 用量' })}
          </span>
          <button
            type="button"
            className="ai00-x-account-config__refresh-btn"
            onClick={onRefresh}
            disabled={refreshing}
            aria-label={t('memberChat.usageRefresh', { defaultValue: '刷新用量' })}
          >
            <RefreshCw
              size={14}
              className={refreshing ? 'ai00-x-account-config__spin' : undefined}
            />
          </button>
        </div>
        {me?.rateLimits ? (
          <div className="member-chat__settings-stack">
            <div className="member-chat__usage-row">
              <span>{t('memberChat.usage5h', { defaultValue: '5 小时' })}</span>
              {renderUsageBar(
                me.rateLimits.window_5h.used,
                me.rateLimits.window_5h.limit,
                t('memberChat.usageUnlimited', { defaultValue: '不限额' }),
              )}
            </div>
            <div className="member-chat__usage-row">
              <span>{t('memberChat.usageWeekly', { defaultValue: '本周' })}</span>
              {renderUsageBar(
                me.rateLimits.weekly.used,
                me.rateLimits.weekly.limit,
                t('memberChat.usageUnlimited', { defaultValue: '不限额' }),
              )}
            </div>
            <div className="member-chat__usage-row">
              <span>{t('memberChat.usageMonthly', { defaultValue: '本月' })}</span>
              {renderUsageBar(
                me.rateLimits.monthly.used,
                me.rateLimits.monthly.limit,
                t('memberChat.usageUnlimited', { defaultValue: '不限额' }),
              )}
            </div>
          </div>
        ) : (
          <p className="member-chat__settings-hint">
            {t('memberChat.usageEmpty', { defaultValue: '暂无用量数据（未登录或接口不可用）。' })}
          </p>
        )}
      </div>
    </div>
  );
};

/* ===== 个人形象（从账号资料拆出，单独一页） ===== */
const AvatarSection: React.FC = () => {
  const { t } = useI18n();
  const myProfile = useMemberChatStore((s) => s.myProfile);
  const loadMyProfile = useMemberChatStore((s) => s.loadMyProfile);

  return (
    <div className="member-chat__settings-content">
      <div className="member-chat__settings-group member-chat__settings-group--avatar">
        <span className="member-chat__settings-label">
          {t('memberChat.avatar', { defaultValue: '头像' })}
        </span>
        <div className="member-chat__avatar-row">
          <MemberAvatar
            name={myProfile?.username || '?'}
            size="xl"
            snapshot={myProfile?.avatarSnapshot}
          />
        </div>
        {myProfile ? (
          <AvatarProfileEditor
            key={myProfile.avatarRevision}
            profile={myProfile}
            onUpdated={loadMyProfile}
          />
        ) : (
          <p className="member-chat__settings-hint">
            {t('memberChat.avatarLoading', { defaultValue: '形象资料加载中…' })}
          </p>
        )}
      </div>
    </div>
  );
};

/* ===== 安全 ===== */
const SecuritySection: React.FC = () => {
  const { t } = useI18n();
  const [oldPwd, setOldPwd] = useState('');
  const [newPwd, setNewPwd] = useState('');
  const [confirmPwd, setConfirmPwd] = useState('');
  const [busy, setBusy] = useState(false);

  const canSubmit = oldPwd && newPwd.length >= 8 && newPwd === confirmPwd && !busy;

  const changePassword = async () => {
    setBusy(true);
    try {
      await changeMemberPassword(oldPwd, newPwd);
      toastSuccess(
        t('memberChat.passwordChanged', { defaultValue: '密码已修改，请重新登录' }),
      );
      // 服务端已吊销 token；清本机会话并刷新 → 回到未登录引导态
      await memberLogout();
      await useMemberChatStore.getState().initSession();
    } catch (e) {
      toastError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const logout = async () => {
    const ok = await confirmDialog({
      title: t('memberChat.logoutTitle', { defaultValue: '退出登录' }),
      message: t('memberChat.logoutConfirm', {
        defaultValue: '将登出当前会员账号（本机聊天记录保留）。确认？',
      }),
      confirmDanger: true,
    });
    if (!ok) return;
    try {
      await memberLogout();
      await useMemberChatStore.getState().initSession();
    } catch (e) {
      toastError((e as Error).message);
    }
  };

  return (
    <div className="member-chat__settings-content">
      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.changePassword', { defaultValue: '修改密码' })}
        </span>
        <div className="member-chat__settings-stack">
          <Input
            type="password"
            value={oldPwd}
            onChange={(e) => setOldPwd(e.target.value)}
            placeholder={t('memberChat.oldPassword', { defaultValue: '当前密码' })}
            autoComplete="current-password"
          />
          <Input
            type="password"
            value={newPwd}
            onChange={(e) => setNewPwd(e.target.value)}
            placeholder={t('memberChat.newPassword', {
              defaultValue: '新密码（至少 8 位，含字母和数字）',
            })}
            autoComplete="new-password"
          />
          <Input
            type="password"
            value={confirmPwd}
            onChange={(e) => setConfirmPwd(e.target.value)}
            placeholder={t('memberChat.confirmPassword', { defaultValue: '确认新密码' })}
            autoComplete="new-password"
          />
          {confirmPwd && newPwd !== confirmPwd && (
            <p className="member-chat__settings-error">
              {t('memberChat.passwordMismatch', { defaultValue: '两次输入的新密码不一致' })}
            </p>
          )}
          <div>
            <Button
              variant="primary"
              size="small"
              disabled={!canSubmit}
              onClick={() => void changePassword()}
            >
              {t('memberChat.changePasswordAction', { defaultValue: '修改密码' })}
            </Button>
          </div>
          <p className="member-chat__settings-hint">
            {t('memberChat.passwordChangedHint', {
              defaultValue: '修改成功后会登出当前会话，需用新密码重新登录。',
            })}
          </p>
        </div>
      </div>

      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.session', { defaultValue: '会话' })}
        </span>
        <div>
          <Button variant="danger" size="small" onClick={() => void logout()}>
            <LogOut size={14} aria-hidden />
            {t('memberChat.logout', { defaultValue: '退出登录' })}
          </Button>
        </div>
      </div>
    </div>
  );
};

/* ===== 数据与设备（原设置·账户：设备绑定 + 聊天记录备份） ===== */
const DataSection: React.FC = () => {
  const { t } = useI18n();
  return (
    <div className="member-chat__settings-content">
      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.deviceGroup', { defaultValue: '设备管理' })}
        </span>
        <DeviceBindingSection />
      </div>
      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.chatHistoryGroup', { defaultValue: '聊天记录' })}
        </span>
        <ChatHistoryBackupSection />
      </div>
    </div>
  );
};

/* ===== 通知与隐私 ===== */
const NotificationsSection: React.FC = () => {
  const { t } = useI18n();
  const [notify, setNotify] = useState(
    () => localStorage.getItem(NOTIFY_DESKTOP_KEY) === '1',
  );

  const toggle = (on: boolean) => {
    setNotify(on);
    localStorage.setItem(NOTIFY_DESKTOP_KEY, on ? '1' : '0');
  };

  return (
    <div className="member-chat__settings-content">
      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.notifyGroup', { defaultValue: '通知' })}
        </span>
        <Switch
          label={t('memberChat.notifyDesktop', { defaultValue: '桌面通知' })}
          description={t('memberChat.notifyDesktopDesc', {
            defaultValue: '收到非当前会话的新消息时弹出系统通知。',
          })}
          checked={notify}
          onChange={(e) => toggle(e.target.checked)}
        />
      </div>

      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.privacyGroup', { defaultValue: '隐私' })}
        </span>
        <p className="member-chat__settings-hint">
          {t('memberChat.privacyHint', {
            defaultValue:
              '私聊消息仅保存在本机（服务器不落库、不暂存），不参与任何云端同步；官方频道消息存储在服务器，仅频道成员可见。',
          })}
        </p>
      </div>
    </div>
  );
};

/* ===== 关于（原设置·关于：应用信息 + 检查更新 + 许可证） ===== */
const AboutSection: React.FC<{ serverUrl: string }> = ({ serverUrl }) => {
  const { t } = useI18n();
  const version = getVersionInfo();
  const [checking, setChecking] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [newVersion, setNewVersion] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const check = async (): Promise<void> => {
    setChecking(true);
    setMessage(null);
    setNewVersion(null);
    try {
      const status = await invoke<AppUpdateStatus>('check_app_update');
      if (status.update_available && status.info) {
        setNewVersion(status.info.version);
      } else {
        setMessage(t('memberChat.updateUpToDate', { defaultValue: '已是最新版本' }));
      }
    } catch (e) {
      setMessage(`${t('memberChat.updateFailed', { defaultValue: '检查更新失败' })}: ${e}`);
    } finally {
      setChecking(false);
    }
  };

  const install = async (): Promise<void> => {
    setInstalling(true);
    setMessage(null);
    try {
      await invoke('install_app_update');
    } catch (e) {
      setMessage(`${t('memberChat.updateFailed', { defaultValue: '检查更新失败' })}: ${e}`);
      setInstalling(false);
    }
  };

  return (
    <div className="member-chat__settings-content">
      <div className="member-chat__settings-group">
        <dl className="member-chat__kv-list">
          <div className="member-chat__kv-row">
            <dt>{t('memberChat.appName', { defaultValue: '应用' })}</dt>
            <dd>{version.name}</dd>
          </div>
          <div className="member-chat__kv-row">
            <dt>{t('memberChat.appVersion', { defaultValue: '版本' })}</dt>
            <dd className="ds-data">{formatVersion(version.version, version.isDev)}</dd>
          </div>
          <div className="member-chat__kv-row">
            <dt>{t('memberChat.server', { defaultValue: '服务器' })}</dt>
            <dd className="ds-data">{serverUrl}</dd>
          </div>
          <div className="member-chat__kv-row">
            <dt>{t('memberChat.license', { defaultValue: '许可证' })}</dt>
            <dd>MIT License</dd>
          </div>
        </dl>
        <p className="member-chat__settings-hint">
          {t('memberChat.serverHint', {
            defaultValue: '服务器地址在主窗口「设置 → 服务器」中切换。',
          })}
        </p>
      </div>

      <div className="member-chat__settings-group">
        <span className="member-chat__settings-label">
          {t('memberChat.updateGroup', { defaultValue: '更新' })}
        </span>
        <div className="member-chat__settings-actions">
          {newVersion ? (
            <Button variant="primary" size="small" disabled={installing} onClick={() => void install()}>
              {installing
                ? t('memberChat.updateInstalling', { defaultValue: '下载安装中…' })
                : t('memberChat.updateInstall', {
                    defaultValue: `下载并安装 v${newVersion}`,
                    version: newVersion,
                  })}
            </Button>
          ) : (
            <Button
              variant="secondary"
              size="small"
              disabled={checking || installing}
              onClick={() => void check()}
            >
              {checking
                ? t('memberChat.updateChecking', { defaultValue: '检查中…' })
                : t('memberChat.updateCheck', { defaultValue: '检查更新' })}
            </Button>
          )}
        </div>
        {message && <p className="member-chat__settings-hint">{message}</p>}
      </div>
    </div>
  );
};

/* ===== 页面壳：左分类导航 + 右内容 ===== */
export const SettingsPage: React.FC = () => {
  const { t } = useI18n();
  const myProfile = useMemberChatStore((s) => s.myProfile);
  const [section, setSection] = useState<SettingsSection>('profile');
  const [serverUrl, setServerUrl] = useState('');
  const [me, setMe] = useState<AccountMe | null>(null);
  const [meRefreshing, setMeRefreshing] = useState(false);

  const refreshMe = useCallback(async (): Promise<void> => {
    setMeRefreshing(true);
    try {
      const profile = await getMemberProfile();
      const m = profile.member;
      // 与旧「设置·账户」一致：接口未给 rate_limits 时按不限额度显示
      const rateLimits =
        ((m as Record<string, unknown>).rate_limits as AccountRateLimits | undefined) ?? {
          window_5h: { used: 0, limit: 0 },
          weekly: { used: 0, limit: 0 },
          monthly: { used: 0, limit: 0 },
        };
      setMe({
        email: m.email,
        rateLimits,
        details: {
          phone: m.phone,
          location: m.location,
          website: m.website,
          birthdate: m.birthdate,
          gender: m.gender,
          preferred_language: m.preferred_language,
        },
      });
    } catch {
      // 未登录/接口失败：保留空数据，页面其余部分照常
    } finally {
      setMeRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void refreshMe();
  }, [refreshMe]);

  useEffect(() => {
    let alive = true;
    tokenManager
      .getBaseUrl()
      .then((u) => {
        if (alive) setServerUrl(u);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  const sections: { key: SettingsSection; label: string; icon: React.ReactNode }[] = [
    {
      key: 'profile',
      label: t('memberChat.settingsProfile', { defaultValue: '账号资料' }),
      icon: <User size={16} strokeWidth={1.8} aria-hidden />,
    },
    {
      key: 'avatar',
      label: t('memberChat.settingsAvatar', { defaultValue: '个人形象' }),
      icon: <Smile size={16} strokeWidth={1.8} aria-hidden />,
    },
    {
      key: 'security',
      label: t('memberChat.settingsSecurity', { defaultValue: '安全' }),
      icon: <ShieldCheck size={16} strokeWidth={1.8} aria-hidden />,
    },
    {
      key: 'data',
      label: t('memberChat.settingsData', { defaultValue: '数据与设备' }),
      icon: <Database size={16} strokeWidth={1.8} aria-hidden />,
    },
    {
      key: 'notifications',
      label: t('memberChat.settingsNotifications', { defaultValue: '通知与隐私' }),
      icon: <Bell size={16} strokeWidth={1.8} aria-hidden />,
    },
    {
      key: 'about',
      label: t('memberChat.settingsAbout', { defaultValue: '关于' }),
      icon: <Info size={16} strokeWidth={1.8} aria-hidden />,
    },
  ];

  return (
    <div className="member-chat__settings" data-profile-hydrated={myProfile ? 'yes' : 'no'}>
      <nav className="member-chat__settings-nav" aria-label={t('memberChat.settingsNav', { defaultValue: '设置分类' })}>
        {sections.map((s) => (
          <button
            key={s.key}
            type="button"
            className={`member-chat__settings-nav-item ${section === s.key ? 'is-active' : ''}`}
            onClick={() => setSection(s.key)}
            aria-current={section === s.key ? 'page' : undefined}
          >
            {s.icon}
            <span>{s.label}</span>
          </button>
        ))}
      </nav>
      <div className="member-chat__settings-main">
        {section === 'profile' && (
          <ProfileSection me={me} refreshing={meRefreshing} onRefresh={() => void refreshMe()} />
        )}
        {section === 'avatar' && <AvatarSection />}
        {section === 'security' && <SecuritySection />}
        {section === 'data' && <DataSection />}
        {section === 'notifications' && <NotificationsSection />}
        {section === 'about' && <AboutSection serverUrl={serverUrl} />}
      </div>
    </div>
  );
};
