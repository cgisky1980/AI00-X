/**
 * WorkbenchAccountMenu — 工作台侧栏底部账号头像的账户面板（参照 Trae 的账号弹出层）。
 *
 * 头像向上弹出：积分概览 / 升级权益 / 每日签到 / 邀请好友；
 * 我的账户、消息、语言、主题、显示桌宠、设置、报告问题、退出登录。
 */
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import {
  Bell,
  Check,
  CircleHelp,
  Gift,
  Globe,
  LogOut,
  PawPrint,
  Settings,
  Sparkles,
  Sun,
  User,
} from 'lucide-react';
import {
  confirmDialog,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
  toastError,
  toastSuccess,
} from '@/component-library';
import { useI18n } from '@/infrastructure/i18n';
import type { LocaleId } from '@/infrastructure/i18n/types';
import { useTheme } from '@/infrastructure/theme';
import { configAPI, systemAPI } from '@/infrastructure/api';
import { WindowAPI } from '@/infrastructure/windows/WindowAPI';
import {
  publishWindowMessage,
  queueWindowIntent,
} from '@/infrastructure/windows/windowBus';
import { useCreditsStore } from './scenes/credits/creditsStore';
import { requestCreditsTab } from './scenes/credits/creditsSceneEvents';
import CreditsDrawModal from './scenes/credits/CreditsDrawModal';
import { MemberAvatar } from './member-chat/components/MemberAvatar';
import { memberLogout } from './member-chat/chatApi';
import { useMemberChatStore } from './member-chat/store/memberChatStore';
import { COMMUNITY_OPEN_RAIL } from './member-chat/railIntents';
import './WorkbenchAccountMenu.scss';

interface WorkbenchAccountMenuProps {
  /** 显示名：优先昵称，其次账号名（与社区 Feed 的取名规则一致）。 */
  displayName: string;
  avatarSnapshot?: string | null;
  /** 当前是否停在「我的账号」场景（头像高亮）。 */
  active?: boolean;
  onOpenAccount: () => void;
  onOpenSettings: () => void;
}

/** 外部问题反馈入口（公开仓库 Issues）。 */
const ISSUES_URL = 'https://github.com/cgisky1980/AI00-X/issues/new/choose';

/** 套餐 tier → 账号菜单里的本地化名称 key。 */
const PLAN_NAME_KEYS: Record<string, string> = {
  free: 'memberChat.planFree',
  basic: 'memberChat.planBasic',
  pro: 'memberChat.planPro',
  flagship: 'memberChat.planFlagship',
};

export const WorkbenchAccountMenu: React.FC<WorkbenchAccountMenuProps> = ({
  displayName,
  avatarSnapshot,
  active = false,
  onOpenAccount,
  onOpenSettings,
}) => {
  const { t, currentLanguage, supportedLocales, changeLanguage } = useI18n('common');
  const { skinId, skins, setSkin } = useTheme();

  const [open, setOpen] = useState(false);
  const [drawOpen, setDrawOpen] = useState(false);
  const [petOn, setPetOn] = useState(false);

  // 悬停开菜单：短暂延迟避免划过触发；离开后留时间移到菜单内容。
  const hoverTimer = useRef<number | null>(null);
  const clearHoverTimer = useCallback(() => {
    if (hoverTimer.current !== null) {
      window.clearTimeout(hoverTimer.current);
      hoverTimer.current = null;
    }
  }, []);
  const scheduleOpen = useCallback(() => {
    clearHoverTimer();
    hoverTimer.current = window.setTimeout(() => setOpen(true), 80);
  }, [clearHoverTimer]);
  useEffect(() => () => clearHoverTimer(), [clearHoverTimer]);

  // 触发器用原生监听：只负责悬停打开；关闭由全局指针位置判断，避免菜单盖住触发器时 enter/leave 抖动。
  const accountButtonRef = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    const el = accountButtonRef.current;
    if (!el) return;
    const handleEnter = () => scheduleOpen();
    el.addEventListener('pointerenter', handleEnter);
    return () => el.removeEventListener('pointerenter', handleEnter);
  }, [scheduleOpen]);

  const handleOpenChange = useCallback((next: boolean) => {
    // 鼠标点触发器时 Radix 会请求关闭；悬停在触发器上时忽略，避免悬停打开后被点击关掉。
    if (!next && accountButtonRef.current?.matches(':hover')) return;
    setOpen(next);
  }, []);

  // 菜单打开后按指针几何位置决定是否收起：指针在触发器或菜单内容内保持，离开 200ms 后关闭。
  useEffect(() => {
    if (!open) return;
    const handleMove = (event: PointerEvent) => {
      clearHoverTimer();
      const { clientX: x, clientY: y } = event;
      const insideRect = (rect: DOMRect) =>
        x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
      const triggerRect = accountButtonRef.current?.getBoundingClientRect();
      if (triggerRect && insideRect(triggerRect)) return;
      const menus = Array.from(
        document.querySelectorAll<HTMLElement>(
          '.ai00-x-account-menu, .ai00-x-account-menu__sub'
        )
      );
      if (menus.some(menu => insideRect(menu.getBoundingClientRect()))) return;
      hoverTimer.current = window.setTimeout(() => setOpen(false), 200);
    };
    window.addEventListener('pointermove', handleMove, true);
    return () => window.removeEventListener('pointermove', handleMove, true);
  }, [open, clearHoverTimer]);

  const summary = useCreditsStore((s) => s.summary);
  const signinStatus = useCreditsStore((s) => s.signinStatus);
  const loadSummary = useCreditsStore((s) => s.loadSummary);
  const loadSignin = useCreditsStore((s) => s.loadSignin);

  const loadPetState = useCallback(async (): Promise<void> => {
    try {
      const raw = await configAPI.getConfig('underlay');
      const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
      setPetOn(Boolean((parsed as { enabled?: boolean } | null)?.enabled));
    } catch {
      // 读取失败按未开启处理
    }
  }, []);

  // 展开时拉一次账号数据（积分/签到/桌宠开关）
  useEffect(() => {
    if (!open) return;
    void loadSummary().catch(() => {});
    void loadSignin().catch(() => {});
    void loadPetState();
  }, [open, loadSummary, loadSignin, loadPetState]);

  const closeThen = useCallback((action: () => void): void => {
    setOpen(false);
    action();
  }, []);

  const openCredits = useCallback(
    (tab: 'membership' | 'invite'): void => {
      closeThen(() => requestCreditsTab(tab));
    },
    [closeThen],
  );

  /** 消息 → 社区窗口并落到「消息」页签（跨窗口双时序）。 */
  const openMessages = useCallback((): void => {
    closeThen(() => {
      const payload = { tab: 'chats' as const };
      queueWindowIntent(COMMUNITY_OPEN_RAIL, payload, 120_000);
      publishWindowMessage(COMMUNITY_OPEN_RAIL, payload);
      WindowAPI.open('community').catch((e) => {
        console.error('open_app_window(community) failed', e);
      });
    });
  }, [closeThen]);

  /** 会员走签到有奖（plan_return），免费走每日签到（free_reward）。 */
  const isPlanDraw = signinStatus?.source === 'plan_return';
  const drawMin = signinStatus?.today_min_credits;
  const drawMax = signinStatus?.today_max_credits;
  const drawRange = drawMin != null && drawMax != null ? `${drawMin}–${drawMax}` : null;
  const checkinReady = drawMin != null && drawMax != null;

  /** 显示/隐藏桌面宠物（underlay 层）：持久化开关 + 开/关桌宠窗口。 */
  const togglePet = async (): Promise<void> => {
    const next = !petOn;
    try {
      const raw = await configAPI.getConfig('underlay');
      const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
      const base = (parsed && typeof parsed === 'object' ? parsed : {}) as Record<string, unknown>;
      await configAPI.setConfig('underlay', {
        mode: 'default',
        grid_columns: 6,
        grid_rows: 4,
        ...base,
        enabled: next,
      });
      if (next) await invoke('open_underlay_force');
      else await invoke('close_underlay');
      setPetOn(next);
      toastSuccess(
        next
          ? t('memberChat.petShown', { defaultValue: '桌宠已显示' })
          : t('memberChat.petHidden', { defaultValue: '桌宠已隐藏' }),
      );
    } catch {
      toastError(t('memberChat.petToggleFailed', { defaultValue: '桌宠开关失败' }));
    }
  };

  const handleLogout = async (): Promise<void> => {
    setOpen(false);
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
      await useMemberChatStore.getState().initAccount();
      toastSuccess(t('memberChat.loggedOut', { defaultValue: '已退出登录' }));
    } catch (e) {
      toastError((e as Error).message);
    }
  };

  const planNameKey = summary?.plan_tier
    ? PLAN_NAME_KEYS[summary.plan_tier]
    : undefined;
  const planLabel = summary
    ? planNameKey
      ? t(planNameKey, { defaultValue: summary.plan_display_name ?? null })
      : summary.plan_display_name ?? null
    : null;
  const credits = summary?.total ?? null;
  const todaySigned = signinStatus?.today_signed ?? false;
  const languageLabel =
    supportedLocales.find((l) => l.id === currentLanguage)?.nativeName ?? currentLanguage;
  const currentSkin = skins.find((s) => s.id === skinId);
  const skinLabel = currentSkin
    ? t(`memberChat.skins.${currentSkin.id}`, { defaultValue: currentSkin.name })
    : '';

  return (
    <>
    <DropdownMenu open={open} onOpenChange={handleOpenChange}>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          className={`ai00-x-workbench-window__account${active ? ' is-active' : ''}`}
          aria-current={active ? 'page' : undefined}
          title={displayName || t('memberChat.railMyAccount', { defaultValue: '我的账号与设置' })}
          aria-label={t('memberChat.railMyAccount', { defaultValue: '我的账号与设置' })}
          ref={accountButtonRef}
        >
          <MemberAvatar name={displayName} size="sm" snapshot={avatarSnapshot} />
          {displayName && (
            <span className="ai00-x-workbench-window__account-label">{displayName}</span>
          )}
        </button>
      </DropdownMenuTrigger>

      <DropdownMenuContent
        side="top"
        align="start"
        sideOffset={8}
        className="ai00-x-account-menu"
      >
        {/* 账号概览：头像 + 昵称 + 套餐 + 积分 */}
        <div className="ai00-x-account-menu__header">
          <MemberAvatar name={displayName} size="base" snapshot={avatarSnapshot} />
          <div className="ai00-x-account-menu__identity">
            <span className="ai00-x-account-menu__name">
              {displayName || t('memberChat.notLoggedInShort', { defaultValue: '未登录' })}
            </span>
            {planLabel && <span className="ai00-x-account-menu__plan">{planLabel}</span>}
          </div>
          <span
            className="ai00-x-account-menu__credits"
            title={t('memberChat.creditsRemaining', { defaultValue: '剩余积分' })}
          >
            <Sparkles size={13} aria-hidden />
            <span>{credits === null ? '—' : credits.toLocaleString()}</span>
          </span>
        </div>

        <button
          type="button"
          className="ai00-x-account-menu__upgrade"
          onClick={() => openCredits('membership')}
        >
          {t('memberChat.upgradeBenefits', { defaultValue: '升级权益' })}
        </button>

        {/* 会员签到有奖 / 免费每日签到 */}
        <div className="ai00-x-account-menu__checkin">
          <div className="ai00-x-account-menu__checkin-info">
            <strong>
              {isPlanDraw
                ? t('memberChat.dailyDraw', { defaultValue: '签到有奖' })
                : t('memberChat.dailySignin', { defaultValue: '每日签到' })}
            </strong>
            <span>
              {!checkinReady
                ? t('memberChat.dailyLoading', { defaultValue: '奖励加载中…' })
                : isPlanDraw
                  ? drawRange
                    ? t('memberChat.dailyDrawHint', { range: drawRange })
                    : t('memberChat.dailyDrawHintNoRange')
                  : drawRange
                    ? t('memberChat.dailySigninHint', { range: drawRange })
                    : t('memberChat.dailySigninHintNoRange')}
            </span>
          </div>
          <button
            type="button"
            className="ai00-x-account-menu__checkin-btn"
            disabled={todaySigned}
            onClick={() => {
              if (!checkinReady) {
                void loadSignin().catch(() => {});
                return;
              }
              setOpen(false);
              setDrawOpen(true);
            }}
          >
            {!checkinReady
              ? t('memberChat.dailyLoading', { defaultValue: '奖励加载中…' })
              : todaySigned
                ? isPlanDraw
                  ? t('memberChat.drawDone', { defaultValue: '今日已签' })
                  : t('memberChat.signedIn', { defaultValue: '已签到' })
                : isPlanDraw
                ? t('memberChat.drawOnce', { defaultValue: '去签到' })
                : t('memberChat.signin', { defaultValue: '签到' })}
          </button>
        </div>

        <DropdownMenuItem
          className="ai00-x-account-menu__item"
          onSelect={() => openCredits('invite')}
        >
          <Gift size={16} aria-hidden />
          <span>{t('memberChat.inviteFriends', { defaultValue: '邀请好友' })}</span>
        </DropdownMenuItem>

        <DropdownMenuSeparator />

        <DropdownMenuItem
          className="ai00-x-account-menu__item"
          onSelect={() => closeThen(onOpenAccount)}
        >
          <User size={16} aria-hidden />
          <span>{t('memberChat.menuAccount', { defaultValue: '我的账户' })}</span>
        </DropdownMenuItem>
        <DropdownMenuItem className="ai00-x-account-menu__item" onSelect={openMessages}>
          <Bell size={16} aria-hidden />
          <span>{t('memberChat.menuMessages', { defaultValue: '消息' })}</span>
        </DropdownMenuItem>

        {/* 语言 */}
        <DropdownMenuSub>
          <DropdownMenuSubTrigger className="ai00-x-account-menu__item">
            <Globe size={16} aria-hidden />
            <span>{t('memberChat.menuLanguage', { defaultValue: '语言' })}</span>
            <span className="ai00-x-account-menu__value">{languageLabel}</span>
          </DropdownMenuSubTrigger>
          <DropdownMenuSubContent className="ai00-x-account-menu__sub">
            <DropdownMenuRadioGroup
              value={currentLanguage}
              onValueChange={(value) => void changeLanguage(value as LocaleId)}
            >
              {supportedLocales.map((locale) => (
                <DropdownMenuRadioItem key={locale.id} value={locale.id}>
                  {locale.nativeName}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuSubContent>
        </DropdownMenuSub>

        {/* 主题（皮肤） */}
        <DropdownMenuSub>
          <DropdownMenuSubTrigger className="ai00-x-account-menu__item">
            <Sun size={16} aria-hidden />
            <span>{t('memberChat.menuTheme', { defaultValue: '主题' })}</span>
            <span className="ai00-x-account-menu__value">{skinLabel}</span>
          </DropdownMenuSubTrigger>
          <DropdownMenuSubContent className="ai00-x-account-menu__sub">
            <DropdownMenuRadioGroup
              value={skinId ?? ''}
              onValueChange={(value) => void setSkin(value)}
            >
              {skins.map((skin) => (
                <DropdownMenuRadioItem key={skin.id} value={skin.id}>
                  {t(`memberChat.skins.${skin.id}`, { defaultValue: skin.name })}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuSubContent>
        </DropdownMenuSub>

        <DropdownMenuItem
          className="ai00-x-account-menu__item"
          onSelect={(event) => {
            event.preventDefault();
            void togglePet();
          }}
        >
          <PawPrint size={16} aria-hidden />
          <span>{t('memberChat.menuPet', { defaultValue: '显示桌宠' })}</span>
          {petOn && <Check size={14} className="ai00-x-account-menu__check" aria-hidden />}
        </DropdownMenuItem>

        <DropdownMenuItem
          className="ai00-x-account-menu__item"
          onSelect={() => closeThen(onOpenSettings)}
        >
          <Settings size={16} aria-hidden />
          <span>{t('memberChat.menuSettings', { defaultValue: '设置' })}</span>
        </DropdownMenuItem>
        <DropdownMenuItem
          className="ai00-x-account-menu__item"
          onSelect={() =>
            closeThen(() => {
              void systemAPI.openExternal(ISSUES_URL).catch(() => {
                toastError(t('memberChat.reportFailed', { defaultValue: '无法打开反馈页面' }));
              });
            })
          }
        >
          <CircleHelp size={16} aria-hidden />
          <span>{t('memberChat.menuReport', { defaultValue: '报告问题' })}</span>
        </DropdownMenuItem>

        <DropdownMenuSeparator />

        <DropdownMenuItem
          className="ai00-x-account-menu__item"
          destructive
          onSelect={() => void handleLogout()}
        >
          <LogOut size={16} aria-hidden />
          <span>{t('memberChat.logout', { defaultValue: '退出登录' })}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>

    <CreditsDrawModal
      isOpen={drawOpen}
      onClose={() => setDrawOpen(false)}
      source={isPlanDraw ? 'plan_return' : 'free_reward'}
      min={drawMin ?? 0}
      max={drawMax ?? 0}
      todaySigned={todaySigned}
    />
    </>
  );
};

export default WorkbenchAccountMenu;
