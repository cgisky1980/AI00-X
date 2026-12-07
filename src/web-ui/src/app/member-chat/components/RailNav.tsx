/**
 * RailNav — 最左功能导航栏（QQ9 结构：icon-only rail）
 *
 * 功能图标列（广场/消息/联系人/频道，广场为社区主入口居首）。
 * 账号头像与个人设置已移到工作台侧栏（2026-12-03），本栏不再有头像/设置入口。
 * 选中态黛青 + 左指示条微动效。
 */
import React from 'react';
import { useI18n } from '@/infrastructure/i18n';
import { Globe, Hash, MessageCircle, Users } from 'lucide-react';

export type RailTab = 'chats' | 'contacts' | 'channels' | 'community';

export const RailNav: React.FC<{
  tab: RailTab;
  onTabChange: (t: RailTab) => void;
  /** 消息态角标：DM + 房间未读合计 */
  unreadChats: number;
  /** 联系人态角标：好友申请数 */
  friendReqCount: number;
  /** 广场态角标：社区通知未读数 */
  communityUnread?: number;
}> = ({
  tab,
  onTabChange,
  unreadChats,
  friendReqCount,
  communityUnread,
}) => {
  const { t } = useI18n();

  const items: { key: RailTab; label: string; icon: React.ReactNode; badge?: number }[] = [
    {
      key: 'community',
      label: t('memberChat.tabCommunity', { defaultValue: '广场' }),
      icon: <Globe size={20} strokeWidth={1.8} />,
      badge: communityUnread,
    },
    {
      key: 'chats',
      label: t('memberChat.tabChats', { defaultValue: '消息' }),
      icon: <MessageCircle size={20} strokeWidth={1.8} />,
      badge: unreadChats,
    },
    {
      key: 'contacts',
      label: t('memberChat.tabContacts', { defaultValue: '联系人' }),
      icon: <Users size={20} strokeWidth={1.8} />,
      badge: friendReqCount,
    },
    {
      key: 'channels',
      label: t('memberChat.tabChannels', { defaultValue: '频道' }),
      icon: <Hash size={20} strokeWidth={1.8} />,
    },
  ];

  return (
    <aside className="member-chat__rail">
      <nav className="member-chat__rail-nav" aria-label={t('memberChat.railNav', { defaultValue: '功能导航' })}>
        {items.map((it) => (
          <button
            key={it.key}
            type="button"
            className={`member-chat__rail-item ${tab === it.key ? 'is-active' : ''}`}
            onClick={() => onTabChange(it.key)}
            title={it.label}
            aria-label={it.label}
            aria-current={tab === it.key ? 'page' : undefined}
          >
            {it.icon}
            {!!it.badge && it.badge > 0 && (
              <span className="member-chat__rail-badge">{it.badge > 99 ? '99+' : it.badge}</span>
            )}
          </button>
        ))}
      </nav>
    </aside>
  );
};
