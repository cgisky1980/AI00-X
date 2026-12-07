/**
 * 积分中心场景入口事件。
 *
 * 入口处（如 AccountConfig）不能直接依赖 app 层 sceneStore，
 * 走 window 事件解耦：先指定目标页签，再打开 credits 场景
 * （sceneStore 内建监听 'scene:open'）。
 */

export type CreditsTabKey = 'usage' | 'recharge' | 'membership' | 'invite';

const CREDITS_TAB_EVENT = 'credits:open-tab';

const isCreditsTabKey = (value: unknown): value is CreditsTabKey =>
  value === 'usage' || value === 'recharge' || value === 'membership' || value === 'invite';

/**
 * 最近一次页签请求。事件先于场景挂载派发时（首次打开积分中心），
 * CreditsScene 挂载后用它补位，避免永远落到默认「积分消耗」。
 */
let pendingTab: CreditsTabKey | null = null;

/** 打开积分中心并定位到指定页签 */
export function requestCreditsTab(tab: CreditsTabKey): void {
  pendingTab = tab;
  window.dispatchEvent(new CustomEvent(CREDITS_TAB_EVENT, { detail: { tab } }));
  window.dispatchEvent(
    new CustomEvent('scene:open', { detail: { sceneId: 'credits' } })
  );
}

/** 取走待消费的页签请求（CreditsScene 挂载时调用）。 */
export function consumePendingCreditsTab(): CreditsTabKey | null {
  const tab = pendingTab;
  pendingTab = null;
  return tab;
}

/** 供 CreditsScene 订阅页签切换请求 */
export function onCreditsTabRequest(handler: (tab: CreditsTabKey) => void): () => void {
  const listener = (e: Event) => {
    const tab = (e as CustomEvent<{ tab?: CreditsTabKey }>).detail?.tab;
    if (!isCreditsTabKey(tab)) return;
    // 场景已在运行：即时消费，避免留下陈旧请求
    pendingTab = null;
    handler(tab);
  };
  window.addEventListener(CREDITS_TAB_EVENT, listener);
  return () => window.removeEventListener(CREDITS_TAB_EVENT, listener);
}
