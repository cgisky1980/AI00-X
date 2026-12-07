/**
 * InviteApi — 邀请好友 API。
 *
 * 契约：《参考/邀请码机制-实施方案设计.md》v3.0（统一邀请码 + 持续积分奖励）。
 * 服务端（Salvo）未上线前调用会失败，上层 UI 需优雅降级（空态 + 错误提示）。
 *
 * 口径纪律：
 * - 用户可见概念统一为「邀请奖励 / 奖励积分」，不使用「分红/分成/佣金」。
 * - 积分只以积分数字展示，严禁出现任何"积分↔人民币换算率"。
 */

import { fetchWithAuth } from '@/infrastructure/auth/fetchWithAuth';
import type { ListResponse } from './BillingApi';

/** 与 BillingApi 内部一致的统一响应包裹（该类型未导出，此处本地声明） */
interface ApiResp<T> {
  code: number;
  message?: string;
  data: T;
}

/**
 * 老版本服务端（未部署邀请模块）会把 API 路径回落到 SPA index.html，
 * 返回 200 + HTML：解析出的对象没有数字 code。识别并给出可读报错。
 */
function assertInviteResp<T>(resp: ApiResp<T>, fallback: string): T {
  if (typeof resp.code !== 'number') {
    throw new Error('当前服务器未开放邀请功能（版本过旧），请切换服务器后重试');
  }
  if (resp.code !== 0) {
    throw new Error(resp.message || fallback);
  }
  return resp.data;
}

/** 邀请名额（基础 + 消费解锁 + 激活回补 − 已占用） */
export interface InviteQuota {
  base: number;
  unlocked: number;
  refunded: number;
  total: number;
  /** 已邀请人数 + 未使用且未过期的邀请码数 */
  used: number;
  left: number;
}

/** 邀请总览（GET /me/invites/summary） */
export interface InviteSummary {
  quota: InviteQuota;
  /** 已邀请人数（注册即计） */
  invited_count: number;
  /** 有效邀请数（被邀请人已首充） */
  activated_count: number;
  /** 本月已入账奖励积分（实时入账） */
  month_paid: number;
  /** 累计已入账奖励积分 */
  rewards_total: number;
  /** 当前可用邀请奖励积分余额 */
  reward_available: number;
  /** 邀请奖励到期时间（最后一次获得 + 7 天，签到可续期） */
  reward_expires_at: string | null;
  /** 邀请码有效期天数（0 = 永不过期） */
  code_ttl_days: number;
  /** 生成一个邀请码所需积分（0 = 免费） */
  code_cost_credits: number;
}

/** 邀请码展示状态 */
export type InviteCodeStatus = 'available' | 'using' | 'used' | 'expired' | 'revoked';

/** 我生成的邀请码条目 */
export interface InviteCodeEntry {
  id: number;
  code: string;
  status: InviteCodeStatus;
  created_at: string;
  expires_at: string | null;
  used_at: string | null;
  /** 使用者的打码昵称（仅已使用时） */
  used_by_nickname_masked: string | null;
  share_url: string;
}

/** GET /me/invites/codes 响应 */
export interface InviteCodesPayload {
  items: InviteCodeEntry[];
  total: number;
  quota: InviteQuota;
  code_ttl_days: number;
  /** 生成一个邀请码所需积分（0 = 免费） */
  code_cost_credits: number;
}

/** 邀请记录条目（GET /me/invites/list） */
export interface InviteeEntry {
  id: number;
  /** 昵称打码（好友***n） */
  nickname_masked: string;
  registered_at: string;
  /** pending 未充值 / activated 已首充 */
  status: 'pending' | 'activated';
  /** 历史待结算奖励积分（旧数据；新奖励实时入账） */
  reward_accrued: number;
  /** 已入账奖励积分 */
  reward_paid: number;
}

/** 邀请总览 */
export async function getInviteSummary(): Promise<InviteSummary> {
  const resp = await fetchWithAuth<ApiResp<InviteSummary>>('/api/v1/me/invites/summary');
  return assertInviteResp(resp, 'Failed to fetch invite summary');
}

/** 邀请记录 */
export async function listInvitees(limit = 50, offset = 0): Promise<ListResponse<InviteeEntry>> {
  const resp = await fetchWithAuth<ApiResp<ListResponse<InviteeEntry>>>(
    `/api/v1/me/invites/list?limit=${limit}&offset=${offset}`
  );
  return assertInviteResp(resp, 'Failed to fetch invite list');
}

/** 我生成的邀请码列表 */
export async function listInviteCodes(limit = 50, offset = 0): Promise<InviteCodesPayload> {
  const resp = await fetchWithAuth<ApiResp<InviteCodesPayload>>(
    `/api/v1/me/invites/codes?limit=${limit}&offset=${offset}`
  );
  return assertInviteResp(resp, 'Failed to fetch invite codes');
}

/** 按名额生成一个一次性邀请码 */
export async function createInviteCode(): Promise<{ code: InviteCodeEntry; quota: InviteQuota }> {
  const resp = await fetchWithAuth<ApiResp<{ code: InviteCodeEntry; quota: InviteQuota }>>(
    '/api/v1/me/invites/codes',
    { method: 'POST' }
  );
  return assertInviteResp(resp, '生成邀请码失败');
}

/** 撤销本人未使用的邀请码（名额返还） */
export async function revokeInviteCode(id: number): Promise<{ quota: InviteQuota }> {
  const resp = await fetchWithAuth<ApiResp<{ quota: InviteQuota }>>(
    `/api/v1/me/invites/codes/${id}/revoke`,
    { method: 'POST' }
  );
  return assertInviteResp(resp, '撤销邀请码失败');
}
