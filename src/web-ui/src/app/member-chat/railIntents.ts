/**
 * 社区窗口（会员聊天）跨窗口意图常量。
 *
 * 工作台账号面板的「消息」入口：先入队 + 广播本意图，再打开社区窗口；
 * 社区窗口无论「已在运行（广播即时到达）」还是「冷启动（取 pending）」
 * 都在挂载时消费，落到指定 rail 页签。
 */
import type { RailTab } from './components/RailNav';

export const COMMUNITY_OPEN_RAIL = 'community:open-rail';

export interface CommunityOpenRailPayload {
  tab: RailTab;
}
