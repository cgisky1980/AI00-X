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
  publicScope: unknown
  createdAt: string
  publishedItems: number
  thanksReceived: number
  honors: HonorItem[]
}

export interface MyProfile {
  publicId: string
  displayName: string
  visibility: 'anonymous' | 'pseudonym'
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
