/**
 * 能力交换与双向贡献激励 API（web-ui 版）
 *
 * 封装 `/api/v1/cap/*`（N0 免费互助）：
 * - 公开读：catalog / items / revocations / requests / agents
 * - 会员写：profile / contributions / requests / offers / thanks / validation / impact
 *
 * token 与 baseUrl 由 fetchWithAuth 内部处理；公开读使用 noAuth 避免无登录时触发刷新。
 */

import { fetchWithAuth } from '@/infrastructure/auth/fetchWithAuth'
import type {
  AgentCard,
  CapContract,
  CapMarketStatus,
  ContributionItem,
  ContributionKind,
  HelpOfferItem,
  HelpRequestItem,
  HelpResolutionItem,
  HonorEventsResponse,
  MarketDispute,
  MarketLedger,
  MarketMandate,
  MarketOrder,
  MarketOrderDetail,
  MarketPledge,
  MarketPrivateGrant,
  MarketReview,
  MarketRevenueSplit,
  MarketServiceCharge,
  MarketServiceOffer,
  MyImpact,
  MyProfile,
  OrderPreview,
  RevocationItem,
  ValidationBucket,
  ValidationTicketItem,
} from '@/features/capability-exchange/types'
import { DEFAULT_CAPABILITY_TYPE } from '@/features/capability-exchange/types'

interface ApiResp<T> {
  code: number
  message?: string
  data: T
}

function qs(params: Record<string, string | number | undefined>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== '') search.set(key, String(value))
  }
  const text = search.toString()
  return text ? `?${text}` : ''
}

async function getJson<T>(path: string, noAuth = false): Promise<T> {
  const resp = await fetchWithAuth<ApiResp<T>>(`/api/v1/cap${path}`, noAuth ? { noAuth: true } : {})
  if (resp.code !== 0) throw new Error(resp.message || `cap api failed: ${path}`)
  return resp.data
}

async function sendJson<T>(
  path: string,
  method: 'POST' | 'PUT',
  body: unknown,
  idempotencyKey?: string,
): Promise<T> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (idempotencyKey) headers['Idempotency-Key'] = idempotencyKey
  const resp = await fetchWithAuth<ApiResp<T>>(`/api/v1/cap${path}`, {
    method,
    headers,
    body: JSON.stringify(body),
  })
  if (resp.code !== 0) throw new Error(resp.message || `cap api failed: ${path}`)
  return resp.data
}

export interface CatalogQuery {
  family?: string
  compatibility?: string
  cursor?: number
  limit?: number
}

export interface RequestQuery {
  family?: string
  status?: string
  cursor?: number
  limit?: number
}

export interface ContributionSubmission {
  capabilityType?: string
  kind: ContributionKind
  familyId: string
  revision?: number
  payload?: Record<string, unknown>
  item?: {
    appId: string
    compatibility: string
    risk: 'read'
    contract: CapContract
    testSuite: string
    verifierId: string
    verifierVersion: string
    license: { grant: string[] }
  }
  idempotencyKey: string
}

export const CapExchangeApi = {
  // ===== 公开读 =====

  listCatalog(params: CatalogQuery = {}) {
    return getJson<{ items: import('@/features/capability-exchange/types').CatalogItem[]; nextCursor: number | null }>(
      `/catalog${qs({ capabilityType: DEFAULT_CAPABILITY_TYPE, ...params })}`,
      true,
    )
  },

  getItem(publicId: string) {
    return getJson<{
      item: import('@/features/capability-exchange/types').CatalogItem
      revisions: import('@/features/capability-exchange/types').CatalogItem[]
      author: { publicId: string; displayName: string; publishedItems: number; thanksReceived: number; honors: import('@/features/capability-exchange/types').HonorItem[]; points?: number | null } | null
    }>(`/items/${encodeURIComponent(publicId)}`, true)
  },

  listRevocations(since: number) {
    return getJson<{ items: RevocationItem[]; latestSeq: number }>(
      `/revocations${qs({ capabilityType: DEFAULT_CAPABILITY_TYPE, since, limit: 100 })}`,
      true,
    )
  },

  listRequests(params: RequestQuery = {}) {
    return getJson<{ items: HelpRequestItem[]; nextCursor: number | null }>(
      `/requests${qs({ capabilityType: DEFAULT_CAPABILITY_TYPE, ...params })}`,
      true,
    )
  },

  listMyRequests(limit = 50) {
    return getJson<{ items: HelpRequestItem[] }>(`/me/requests${qs({ limit })}`)
  },

  getRequest(publicId: string) {
    return getJson<{ request: HelpRequestItem; offers: HelpOfferItem[]; resolution: HelpResolutionItem | null }>(
      `/requests/${encodeURIComponent(publicId)}`,
      true,
    )
  },

  getAgentCard(publicId: string) {
    return getJson<AgentCard>(`/agents/${encodeURIComponent(publicId)}`, true)
  },

  // ===== 会员读写 =====

  getMyProfile() {
    return getJson<MyProfile>('/me/profile')
  },

  upsertMyProfile(
    displayName: string,
    visibility: 'anonymous' | 'pseudonym' | 'hidden',
    extras?: { showHonors?: boolean; showPoints?: boolean },
  ) {
    return sendJson<MyProfile>('/me/profile', 'PUT', {
      displayName,
      visibility,
      ...(extras?.showHonors !== undefined ? { showHonors: extras.showHonors } : {}),
      ...(extras?.showPoints !== undefined ? { showPoints: extras.showPoints } : {}),
    })
  },

  createContribution(body: ContributionSubmission) {
    return sendJson<{ contribution: ContributionItem; created: boolean }>(
      '/contributions',
      'POST',
      body,
      body.idempotencyKey,
    )
  },

  listMyContributions() {
    return getJson<{ items: ContributionItem[] }>('/me/contributions')
  },

  createRequest(body: {
    familyId: string
    compatibility?: string
    acceptanceSuite?: string
    descriptionCode: string
    kind?: 'free' | 'single' | 'group'
    targetAmount?: number
    fundingMode?: 'simulated' | 'live'
    visibility?: 'public' | 'private'
    acceptance?: Record<string, unknown>
    idempotencyKey: string
  }) {
    return sendJson<{ request: HelpRequestItem; created: boolean }>('/requests', 'POST', {
      capabilityType: DEFAULT_CAPABILITY_TYPE,
      ...body,
    }, body.idempotencyKey)
  },

  createOffer(
    requestPublicId: string,
    body: {
      summaryCode: string
      skillPublicId?: string
      etaHours?: number
      priceCredits?: number
      idempotencyKey: string
    },
  ) {
    return sendJson<{ offer: HelpOfferItem; created: boolean }>(
      `/requests/${encodeURIComponent(requestPublicId)}/offers`,
      'POST',
      body,
      body.idempotencyKey,
    )
  },

  /** 签发一次性验证凭证（H2：help_resolve 绑定提议与条目修订；validation 需指定目录条目） */
  createValidationTicket(body: {
    kind: 'help_resolve' | 'validation'
    requestPublicId?: string
    offerPublicId?: string
    catalogItemPublicId?: string
    testSuite?: string
    idempotencyKey?: string
  }) {
    return sendJson<{ ticket: ValidationTicketItem; created: boolean }>(
      '/validation-tickets',
      'POST',
      body,
      body.idempotencyKey,
    )
  },

  /** 求助者本人确认最终有效提议（H2：可附带绑定本次试用的凭证，由服务端按规则记录/计分） */
  resolveRequest(
    requestPublicId: string,
    body: { offerPublicId: string; receiptDigest: string; trialResult?: 'pass'; ticketPublicId?: string },
  ) {
    return sendJson<{ resolution: HelpResolutionItem; created: boolean }>(
      `/requests/${encodeURIComponent(requestPublicId)}/resolve`,
      'POST',
      {
        offerPublicId: body.offerPublicId,
        receiptDigest: body.receiptDigest,
        trialResult: body.trialResult ?? 'pass',
        ...(body.ticketPublicId ? { ticketPublicId: body.ticketPublicId } : {}),
      },
    )
  },

  sendThanks(targetType: 'item' | 'offer', targetPublicId: string) {
    return sendJson<{ created: boolean }>('/thanks', 'POST', {
      targetType,
      targetPublicId,
    })
  },

  putValidationDay(day: string, buckets: ValidationBucket[]) {
    return sendJson<{ ok: boolean }>(`/validation/${day}`, 'PUT', {
      capabilityType: DEFAULT_CAPABILITY_TYPE,
      buckets,
    })
  },

  getMyImpact() {
    return getJson<MyImpact>('/me/impact')
  },

  /** H3：我的荣誉事件明细与汇总（本人可解释每笔分数） */
  listMyHonorEvents(limit = 50, cursor?: number) {
    return getJson<HonorEventsResponse>(`/me/honor-events${qs({ limit, cursor })}`)
  },

  /** H3：本人以标准原因码申请复核某条荣誉事件 */
  appealHonorEvent(eventId: number, reasonCode: string) {
    return sendJson<{ appeal: unknown; created: boolean }>(
      `/me/honor-events/${eventId}/appeal`,
      'POST',
      { reasonCode },
    )
  },

  // ===== N1 模拟市场（不可消费测试值） =====

  listMandates() {
    return getJson<{ items: MarketMandate[] }>('/me/mandates')
  },

  putMandate(
    id: number,
    body: {
      maxPerOrder?: number
      maxDaily?: number
      maxMonthly?: number
      maxParallel?: number
      allowGroupBuy?: boolean
      autoApprove?: boolean
      validDays?: number
    },
  ) {
    return sendJson<{ mandate: MarketMandate }>(`/me/mandates/${id}`, 'PUT', body)
  },

  revokeMandate(id: number) {
    return fetchWithAuth<ApiResp<{ ok: boolean }>>(`/api/v1/cap/me/mandates/${id}`, {
      method: 'DELETE',
    }).then(resp => resp.data)
  },

  createPledge(
    requestPublicId: string,
    body: { amount: number; autoApprove?: boolean; idempotencyKey: string },
  ) {
    return sendJson<{ pledge: MarketPledge; created: boolean }>(
      `/requests/${encodeURIComponent(requestPublicId)}/pledges`,
      'POST',
      { amount: body.amount, autoApprove: body.autoApprove ?? false },
      body.idempotencyKey,
    )
  },

  listRequestPledges(requestPublicId: string) {
    return getJson<{ pledges: MarketPledge[]; totalAmount: number; funderCount: number }>(
      `/requests/${encodeURIComponent(requestPublicId)}/pledges`,
    )
  },

  previewOrder(body: { requestPublicId: string; offerPublicId?: string }) {
    return sendJson<OrderPreview>('/orders/preview', 'POST', {
      requestPublicId: body.requestPublicId,
      offerPublicId: body.offerPublicId,
    })
  },

  lockOrder(body: { requestPublicId: string; offerPublicId: string; serviceOfferPublicId?: string }) {
    return sendJson<{ order: MarketOrderDetail }>('/orders', 'POST', {
      requestPublicId: body.requestPublicId,
      offerPublicId: body.offerPublicId,
      serviceOfferPublicId: body.serviceOfferPublicId,
    })
  },

  listMyOrders() {
    return getJson<{ items: MarketOrder[] }>('/orders')
  },

  getOrder(publicId: string) {
    return getJson<{ order: MarketOrderDetail }>(`/orders/${encodeURIComponent(publicId)}`)
  },

  submitDelivery(
    orderPublicId: string,
    body: {
      contract: CapContract
      testSuite: string
      verifierVersion?: string
      idempotencyKey: string
    },
  ) {
    return sendJson<{ delivery: unknown }>(
      `/orders/${encodeURIComponent(orderPublicId)}/deliveries`,
      'POST',
      {
        contract: body.contract,
        testSuite: body.testSuite,
        verifierVersion: body.verifierVersion,
      },
      body.idempotencyKey,
    )
  },

  recordReview(
    orderPublicId: string,
    body: {
      result: 'pass' | 'fail' | 'unknown'
      deliveryRevision: number
      failureCode?: string
      evidenceDigest: string
      verifierVersion?: string
      environment?: string
      idempotencyKey: string
    },
  ) {
    return sendJson<{ review: MarketReview }>(
      `/orders/${encodeURIComponent(orderPublicId)}/reviews`,
      'POST',
      {
        result: body.result,
        deliveryRevision: body.deliveryRevision,
        failureCode: body.failureCode,
        evidenceDigest: body.evidenceDigest,
        verifierVersion: body.verifierVersion,
        environment: body.environment,
      },
      body.idempotencyKey,
    )
  },

  openDispute(
    orderPublicId: string,
    body: { reasonCode: string; evidenceDigest: string; idempotencyKey: string },
  ) {
    return sendJson<{ dispute: MarketDispute }>(
      `/orders/${encodeURIComponent(orderPublicId)}/disputes`,
      'POST',
      {
        reasonCode: body.reasonCode,
        evidenceDigest: body.evidenceDigest,
      },
      body.idempotencyKey,
    )
  },

  appealDispute(
    orderPublicId: string,
    body: {
      disputePublicId: string
      reasonCode: string
      evidenceDigest: string
      idempotencyKey: string
    },
  ) {
    return sendJson<{ dispute: MarketDispute }>(
      `/orders/${encodeURIComponent(orderPublicId)}/appeals`,
      'POST',
      {
        disputePublicId: body.disputePublicId,
        reasonCode: body.reasonCode,
        evidenceDigest: body.evidenceDigest,
      },
      body.idempotencyKey,
    )
  },

  getMarketStatus() {
    return getJson<CapMarketStatus>('/market/status', true)
  },

  getMarketLedger() {
    return getJson<MarketLedger>('/me/market-ledger')
  },

  getOrderReceipt(orderPublicId: string) {
    return getJson<Record<string, unknown>>(`/orders/${encodeURIComponent(orderPublicId)}/receipt`)
  },

  // ===== N4 扩展：服务报价 / 私享授权 / 多维护者分成 / 附加费用 =====

  listServiceOffers(params: { family?: string; limit?: number } = {}) {
    return getJson<{ items: MarketServiceOffer[] }>(`/service-offers${qs(params)}`, true)
  },

  listMyServiceOffers() {
    return getJson<{ items: MarketServiceOffer[] }>('/me/service-offers')
  },

  createServiceOffer(body: {
    familyId: string
    compatibility?: string
    supportedEnvs?: string[]
    etaHours?: number
    priceCredits: number
  }) {
    return sendJson<{ offer: MarketServiceOffer }>('/service-offers', 'POST', body)
  },

  withdrawServiceOffer(publicId: string) {
    return fetchWithAuth<ApiResp<{ offer: MarketServiceOffer }>>(
      `/api/v1/cap/service-offers/${encodeURIComponent(publicId)}`,
      { method: 'DELETE' },
    ).then(resp => {
      if (resp.code !== 0) throw new Error(resp.message || 'cap api failed')
      return resp.data
    })
  },

  listRevenueSplits(orderPublicId: string) {
    return getJson<{ items: MarketRevenueSplit[] }>(
      `/orders/${encodeURIComponent(orderPublicId)}/revenue-splits`,
    )
  },

  putRevenueSplits(
    orderPublicId: string,
    splits: Array<{ beneficiaryMemberId: number; role: string; shareBps: number }>,
  ) {
    return sendJson<{ items: MarketRevenueSplit[] }>(
      `/orders/${encodeURIComponent(orderPublicId)}/revenue-splits`,
      'PUT',
      { splits },
    )
  },

  listGrants(orderPublicId: string) {
    return getJson<{ items: MarketPrivateGrant[] }>(
      `/orders/${encodeURIComponent(orderPublicId)}/grants`,
    )
  },

  addGrant(
    orderPublicId: string,
    body: {
      granteeMemberId: number
      licenseScope?: Record<string, unknown>
      licenseUntil?: string
      storageUntil?: string
    },
  ) {
    return sendJson<{ grant: MarketPrivateGrant }>(
      `/orders/${encodeURIComponent(orderPublicId)}/grants`,
      'POST',
      body,
    )
  },

  publishOrder(orderPublicId: string) {
    return sendJson<{
      published: boolean
      order: MarketOrder
      requiredConsents: number
      consentedConsents: number
    }>(`/orders/${encodeURIComponent(orderPublicId)}/publish`, 'POST', {})
  },

  getMyServiceCharges() {
    return getJson<{ items: MarketServiceCharge[] }>('/me/service-charges')
  },
}
