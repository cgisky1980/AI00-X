/**
 * CreditsScene — 积分中心场景。
 *
 * 内含三个页面（Tabs 切换）：
 * - 积分充值（RechargeView）：手游九宫格风格档位卡片
 * - 会员套餐（MembershipView）：套餐对比 + 每日签到
 * - 邀请好友（InviteView）：按名额生成邀请码 + 持续积分奖励 + 邀请记录
 */

import React, { useEffect, useState } from 'react';
import { Tabs, TabPane } from '@/component-library';
import { useI18n } from '@/infrastructure/i18n';
import { getMemberProfile } from '@/infrastructure/account/api';
import UsageView from './UsageView';
import RechargeView from './RechargeView';
import MembershipView from './MembershipView';
import InviteView from './InviteView';
import {
  consumePendingCreditsTab,
  onCreditsTabRequest,
  type CreditsTabKey,
} from './creditsSceneEvents';
import './CreditsScene.scss';

const CreditsScene: React.FC = () => {
  const { t } = useI18n('scenes/credits');
  const [activeKey, setActiveKey] = useState<CreditsTabKey>('usage');
  /** 被邀请注册的用户展示新人权益卡片（invite_by 非空；接口失败静默跳过） */
  const [isNewcomer, setIsNewcomer] = useState(false);

  // 响应外部入口的页签定位请求（如账户设置页的"会员套餐"按钮）；
  // 首次打开时事件早于挂载，先消费 pending 再订阅后续请求。
  useEffect(() => {
    const pending = consumePendingCreditsTab();
    if (pending) setActiveKey(pending);
    return onCreditsTabRequest(setActiveKey);
  }, []);

  useEffect(() => {
    let cancelled = false;
    getMemberProfile()
      .then(profile => {
        if (!cancelled && profile.member.invite_by != null) setIsNewcomer(true);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="ai00-x-credits-scene">
      <div className="ai00-x-credits-scene__inner">
        <header className="ai00-x-credits-scene__header">
          <div className="ai00-x-credits-scene__heading">
            <h1 className="ai00-x-credits-scene__title">{t('title')}</h1>
            <p className="ai00-x-credits-scene__subtitle">{t('subtitle')}</p>
          </div>
          <Tabs
            type="pill"
            className="ai00-x-credits-scene__tabs"
            activeKey={activeKey}
            onChange={key => setActiveKey(key as CreditsTabKey)}
          >
            <TabPane tabKey="usage" label={t('tabs.usage')} />
            <TabPane tabKey="recharge" label={t('tabs.recharge')} />
            <TabPane tabKey="membership" label={t('tabs.membership')} />
            <TabPane tabKey="invite" label={t('tabs.invite')} />
          </Tabs>
        </header>
        {isNewcomer && (
          <section className="ai00-x-credits-scene__newcomer" aria-label={t('newcomer.aria')}>
            <span className="ai00-x-credits-scene__newcomer-badge">{t('newcomer.badge')}</span>
            <span className="ai00-x-credits-scene__newcomer-text">{t('newcomer.text')}</span>
          </section>
        )}
        {activeKey === 'usage' && <UsageView />}
        {activeKey === 'recharge' && <RechargeView />}
        {activeKey === 'membership' && <MembershipView />}
        {activeKey === 'invite' && <InviteView />}
      </div>
    </div>
  );
};

export default CreditsScene;
