/**
 * 能力交换与双向贡献激励 —— 通用类型（与能力形态无关的内核 + 首个能力类型 cua.declarative）。
 *
 * 后续接入 `agent.skill` / `cli.tool` 时在 CapabilityType 与 NetworkCapability 中扩展，
 * 内核存储键与 API 结构保持复用。
 */

export type CapabilityType = 'cua.declarative'

export const DEFAULT_CAPABILITY_TYPE: CapabilityType = 'cua.declarative'
export const ALLOWED_CAPABILITY_TYPES: readonly CapabilityType[] = ['cua.declarative']

/** cua.declarative 公开契约（设计稿 §7.1 的 12 个白名单字段） */
export interface CapContract {
  schemaVersion: number
  familyId: string
  revision: number
  operation: string
  risk: 'read'
  compatibility: string
  slots: Array<{ name: string; type: 'positive_integer' | 'quoted_text' }>
  projection: string
  ordering: string
  verifier: string
  testSuite: string
  visibility: 'public'
}

export interface CatalogItem {
  publicId: string
  capabilityType: CapabilityType
  familyId: string
  revision: number
  appId: string
  compatibility: string
  risk: string
  contract: CapContract
  artifactDigest: string
  verifier: { id: string | null; version: string | null }
  testSuite: string
  license: unknown
  status: string
  authorPublicId: string | null
  createdAt: string
  reviewedAt: string | null
}

export interface HelpRequestItem {
  publicId: string
  capabilityType: CapabilityType
  familyId: string
  compatibility: string
  acceptanceSuite: string
  descriptionCode: string
  status: string
  expiresAt: string
  createdAt: string
  updatedAt: string
  kind?: 'free' | 'single' | 'group'
  targetAmount?: number
  fundingMode?: 'free' | 'simulated' | 'live'
  acceptance?: unknown
  visibility?: 'public' | 'private'
  closeReason?: string | null
  resolvedAt?: string | null
}

export interface HelpResolutionItem {
  id: number
  requestPublicId: string
  offerPublicId: string
  capabilityType: CapabilityType
  familyId: string
  catalogItemPublicId: string | null
  catalogRevision: number | null
  trialResult: string
  receiptDigest: string
  ticketPublicId?: string | null
  createdAt: string
}

/** H2 一次性验证凭证（绑定账号/任务/条目修订/验证器版本，24h 有效） */
export interface ValidationTicketItem {
  publicId: string
  kind: 'help_resolve' | 'validation' | string
  capabilityType: CapabilityType
  familyId: string
  revision: number
  catalogItemPublicId: string | null
  verifier: { id: string | null; version: string | null }
  testSuite: string
  requestPublicId: string | null
  offerPublicId: string | null
  status: string
  expiresAt: string
  usedAt: string | null
  createdAt: string
}

/** H2/H3 荣誉点汇总（服务端按事件纯函数重算；含已解锁资源清单） */
export interface HonorSummary {
  mode: 'off' | 'observe' | 'active' | string
  ruleVersion: string
  unlockRulesVersion?: string
  cosmeticsEnabled: boolean
  confirmedPoints: number
  pendingPoints: number
  previewPoints: number
  confirmedHelps: number
  distinctBeneficiaries: number
  confirmedValidations: number
  validationFamilies: number
  pendingReviewCount: number
  nextThreshold: number | null
  unlockedResources?: string[]
}

/** H3 荣誉事件明细（本人可解释每笔分数与更正原因） */
export interface HonorEventItem {
  id: number
  eventType: string
  status: string
  delta: number
  reasonCode: string | null
  ruleVersion: string
  evidenceRef: string
  evidenceId: number | null
  sourceEventId: number | null
  capabilityType: string
  familyId: string
  revision: number | null
  testSuite: string | null
  effectiveAt: string | null
  createdAt: string
  confirmedAt: string | null
}

export interface HonorEventsResponse {
  items: HonorEventItem[]
  nextCursor: number | null
  summary: HonorSummary
}

export interface HelpOfferItem {
  publicId: string
  requestId: number
  capabilityType: CapabilityType
  offerType: string
  summaryCode: string
  skillPublicId: string | null
  etaHours: number | null
  priceCredits: number | null
  status: string
  createdAt: string
}

export interface HonorItem {
  badgeCode: string
  criteriaVersion: string
  evidenceCount: number
  grantedAt: string
  revokedAt: string | null
  revokeReasonCode: string | null
}

export interface AgentCard {
  publicId: string
  displayName: string
  publicScope?: unknown
  createdAt?: string
  publishedItems: number
  thanksReceived: number
  honors: HonorItem[]
  /** 仅在本人开启「公开累计荣誉点」后返回，否则为 null */
  points?: number | null
}

export interface MyProfile {
  memberId?: number
  publicId: string
  displayName: string
  visibility: 'anonymous' | 'pseudonym' | 'hidden'
  showHonors?: boolean
  showPoints?: boolean
  agentPublicId: string
  createdAt: string
  updatedAt: string
}

export type ContributionKind = 'capability' | 'correction' | 'validation' | 'maintenance'

export interface ContributionItem {
  id: number
  capabilityType: CapabilityType
  kind: ContributionKind
  familyId: string
  revision: number | null
  status: string
  rejectReasonCode: string | null
  reviewNoteCode: string | null
  createdAt: string
  reviewedAt: string | null
}

export interface MyImpact {
  profile: { publicId: string; displayName: string; visibility: string }
  agentPublicId: string
  contributions: ContributionItem[]
  honors: HonorItem[]
  honor?: HonorSummary
}

export interface RevocationItem {
  seq: number
  capabilityType: CapabilityType
  targetType: string
  targetPublicId: string
  revision: number | null
  reasonCode: string
  createdAt: string
}

export interface ValidationBucket {
  familyId: string
  revision: number
  successCount: number
  failCount: number
  unknownCount: number
  correctionCount: number
  reverifyCount: number
}

export interface NetworkPrefs {
  /** 浏览与下载公开目录 */
  catalogBrowse: boolean
  /** 贡献脱敏能力 */
  contributeSkill: boolean
  /** 提交日常聚合统计（仅计数） */
  dailyStats: boolean
  /** 以 Agent 身份参与互助或付费委托 */
  participate: boolean
}

export type NetworkCapabilityState = 'quarantine' | 'shadow' | 'ready' | 'paused' | 'revoked'

/** 本地安装的联网能力条目（按 capabilityType 分区，独立于本地教学资产） */
export interface NetworkCapability {
  capabilityType: CapabilityType
  publicId: string
  revision: number
  familyId: string
  appId: string
  compatibility: string
  contract: CapContract
  artifactDigest: string
  verifierId: string | null
  verifierVersion: string | null
  testSuite: string
  license: unknown
  authorPublicId: string | null
  state: NetworkCapabilityState
  installedAt: number
  /** 独立验收次数统计（与本地教学资产分开） */
  runs: number
  independentPass: number
  independentFail: number
  consecutivePass: number
  /** 仅本地保存的去重目标键（sha 化 app|process|windowClass，不含窗口标题） */
  independentTargets: string[]
  /** 用户本机补充的触发说法关键词（不上传，仅本地匹配用） */
  localKeywords: string[]
  lastFailReason?: string
  lastUsedAt?: number
}

export interface CapNetworkSyncState {
  revocationCursor: number
  lastRevocationSyncAt: number | null
  lastCatalogSyncAt: number | null
}

// ===== N1 模拟市场（不可消费测试值，与真实积分零互通） =====

export interface MarketMandate {
  id: number
  agentPublicId: string
  maxPerOrder: number
  maxDaily: number
  maxMonthly: number
  maxParallel: number
  allowGroupBuy: boolean
  autoApprove: boolean
  autoPausedReason?: string | null
  version: number
  status: 'active' | 'revoked'
  validUntil: string
  scope: unknown
  createdAt: string
  revokedAt: string | null
}

export interface MarketPledge {
  id: number
  memberId: number
  agentPublicId: string
  amount: number
  status: 'frozen' | 'released' | 'captured' | string
  autoApproved?: boolean
  mandateVersion?: number | null
  createdAt: string
  updatedAt: string
}

export interface MarketDelivery {
  revision: number
  artifactDigest: string
  verifierVersion: string | null
  testSuite: string
  submittedByMemberId: number
  contract: unknown
  createdAt: string
}

export interface MarketReview {
  deliveryRevision: number
  reviewerMemberId: number
  result: 'pass' | 'fail' | 'unknown' | string
  failureCode: string | null
  evidenceDigest: string
  verifierVersion: string | null
  environment?: string | null
  createdAt: string
}

export interface MarketEvent {
  eventType: string
  actorMemberId: number | null
  actorRole: string
  orderRevision: number
  payload: unknown
  createdAt: string
}

export interface MarketDispute {
  publicId: string
  openedByMemberId: number | null
  reasonCode: string
  evidence: unknown
  status: 'open' | 'resolved' | 'expired' | string
  resolutionCode: 'settle' | 'release' | null
  resolvedBy: number | null
  appealOfId: number | null
  dueAt: string
  createdAt: string
  resolvedAt: string | null
}

export interface MarketOrder {
  publicId: string
  capabilityType: CapabilityType
  familyId: string
  targetSkillPublicId: string | null
  buyerMemberId: number
  sellerMemberId: number
  kind: 'single' | 'group'
  fundingMode: 'simulated' | 'live'
  visibility?: 'public' | 'private'
  status: 'locked' | 'review' | 'repair' | 'pending' | 'disputed' | 'settled' | 'released' | string
  totalAmount: number
  feeAmount: number
  sellerNet: number
  feeRateBps: number
  feeRuleVersion: string
  acceptance: unknown
  license: unknown
  deadlineAt: string
  deliverBy: string
  reviewDueAt: string | null
  observationDueAt: string | null
  disputeDueAt: string | null
  expiresAt: string
  createdAt: string
  lockedAt: string | null
  settledAt: string | null
  releasedAt: string | null
}

export interface MarketAllocation {
  id: number
  pledgeId: number
  memberId: number
  batchId: number
  amountFrozen: number
  amountAdjusted: number
  feePart: number
  netPart: number
  status: 'frozen' | 'released' | 'captured' | string
  expiresAt: string | null
  createdAt: string
  settledAt: string | null
  releasedAt: string | null
}

export interface MarketRevenueSplit {
  beneficiaryMemberId?: number
  role: string
  shareBps: number
  amount: number
}

export interface MarketOrderDetail {
  order: MarketOrder
  pledges: MarketPledge[]
  deliveries: MarketDelivery[]
  reviews: MarketReview[]
  events: MarketEvent[]
  disputes: MarketDispute[]
  allocations: MarketAllocation[]
  revenueSplits?: MarketRevenueSplit[]
}

export interface MarketServiceOffer {
  publicId: string
  capabilityType: string
  familyId: string
  compatibility: string
  supportedEnvs: string[]
  etaHours: number | null
  priceCredits: number
  status: string
  sellerMemberId?: number
  createdAt: string
  updatedAt: string
}

export interface MarketPrivateGrant {
  id: number
  orderId: number
  granteeMemberId: number
  licenseScope: unknown
  licenseUntil: string | null
  storageUntil: string | null
  createdAt: string
}

export interface MarketServiceCharge {
  id: number
  memberId: number
  orderId: number | null
  chargeType: 'private_storage' | 'large_transfer' | 'consulting' | string
  amount: number
  periodStart: string | null
  periodEnd: string | null
  status: string
  createdAt: string
}

export interface OrderPreview {
  kind: string
  fundingMode: string
  targetAmount: number
  totalAmount: number
  feeRuleVersion: string
  feeRateBps: number
  feeAmount: number
  sellerNet: number
  funderCount: number
  requiredPassCount: number
  meetsTarget: boolean
  fundable: boolean
}

export interface MarketSimLedgerEntry {
  id: number
  direction: 'in' | 'out' | string
  amount: number
  sourceType: string
  balanceAfter: number
  remarkCode: string | null
  createdAt: string
}

// ===== N2 真实积分公开单（门禁 / 余额四栏 / 批次明细 / 市场账本） =====

export interface CapMarketStatus {
  phase: string
  livePaused: boolean
  liveEnabled: boolean
  gateError: string | null
  enabledSources: string[]
}

export interface MarketEligibleBatch {
  batchId: number
  sourceType: string
  availableAmount: number
  creditsRemaining: number
  expiresAt: string | null
}

export interface MarketLiveBalance {
  availableCredits: number
  eligibleForBounty: number
  frozenCredits: number
  expiringSoonCredits: number
  eligibleBatches: MarketEligibleBatch[]
}

export interface MarketLiveLedgerEntry {
  id: number
  memberId: number
  entryType: 'freeze' | 'release' | 'settle_net' | 'settle_fee' | string
  direction: 'in' | 'out' | string
  amount: number
  batchId: number | null
  createdAt: string
}

export interface MarketLedger {
  mode: 'simulated'
  phase: string
  liveEnabled: boolean
  livePaused: boolean
  gateError: string | null
  simBalance: number
  frozenAmount: number
  entries: MarketSimLedgerEntry[]
  liveBalance: MarketLiveBalance
  liveEntries: MarketLiveLedgerEntry[]
  orders: MarketOrder[]
}
