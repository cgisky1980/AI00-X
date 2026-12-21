/**
 * 能力交换通用存储内核（N0 免费互助）。
 *
 * 与能力形态无关：偏好、联网条目存储、隔离/影子/晋级/暂停/撤回状态机、撤回同步、
 * 私人使用报告与日聚合桶。CUA 适配器（`adapters/cuaDeclarative.ts`）负责把本地声明式技能
 * 导出为白名单契约，以及把联网条目转换成可执行技能。
 */

import { CapExchangeApi } from '@/infrastructure/api/service-api/CapExchangeApi'
import { extractDeclarativeKeywords, readDeclarativeSkills } from '@/tools/island/store/islandDeclarativeSkills'
import { listWindowCliApps } from '@/tools/island/store/windowCliCatalog'
import {
  ALLOWED_CAPABILITY_TYPES,
  type CapNetworkSyncState,
  type CapabilityType,
  type CatalogItem,
  type NetworkCapability,
  type NetworkPrefs,
  type ValidationBucket,
} from '../types'

const PREFS_KEY = 'ai00-x:cap-network-prefs'
const ITEMS_KEY = 'ai00-x:cap-network-items'
const SYNC_KEY = 'ai00-x:cap-network-sync'

const DEFAULT_PREFS: NetworkPrefs = {
  catalogBrowse: false,
  contributeSkill: false,
  dailyStats: false,
  participate: false,
}

const DEFAULT_SYNC: CapNetworkSyncState = {
  revocationCursor: 0,
  lastRevocationSyncAt: null,
  lastCatalogSyncAt: null,
}

/** 联网声明式技能晋级门槛：至少两次独立通过、两个不同目标、通过率不低于 0.9。 */
const NETWORK_PROMOTION = {
  minRuns: 2,
  minDistinctTargets: 2,
  maxFail: 0,
  minPassRate: 0.9,
} as const

const REVOCATION_STALE_MS = 24 * 60 * 60 * 1000

function safeParse<T>(raw: string | null, fallback: T): T {
  if (!raw) return fallback
  try {
    return JSON.parse(raw) as T
  } catch {
    return fallback
  }
}

function isAllowedType(value: unknown): value is CapabilityType {
  return typeof value === 'string' && (ALLOWED_CAPABILITY_TYPES as readonly string[]).includes(value)
}

// ============================================================================
// 偏好
// ============================================================================

export function readNetworkPrefs(): NetworkPrefs {
  const raw = safeParse<Partial<NetworkPrefs>>(localStorage.getItem(PREFS_KEY), {})
  return {
    ...DEFAULT_PREFS,
    catalogBrowse: raw.catalogBrowse === true,
    contributeSkill: raw.contributeSkill === true,
    dailyStats: raw.dailyStats === true,
    participate: raw.participate === true,
  }
}

export function writeNetworkPrefs(next: NetworkPrefs): void {
  localStorage.setItem(PREFS_KEY, JSON.stringify(next))
}

export function updateNetworkPrefs(patch: Partial<NetworkPrefs>): NetworkPrefs {
  const next = { ...readNetworkPrefs(), ...patch }
  writeNetworkPrefs(next)
  return next
}

// ============================================================================
// 同步状态
// ============================================================================

export function readSyncState(): CapNetworkSyncState {
  const raw = safeParse<Partial<CapNetworkSyncState>>(localStorage.getItem(SYNC_KEY), {})
  return {
    ...DEFAULT_SYNC,
    revocationCursor: typeof raw.revocationCursor === 'number' ? raw.revocationCursor : 0,
    lastRevocationSyncAt: typeof raw.lastRevocationSyncAt === 'number' ? raw.lastRevocationSyncAt : null,
    lastCatalogSyncAt: typeof raw.lastCatalogSyncAt === 'number' ? raw.lastCatalogSyncAt : null,
  }
}

export function writeSyncState(patch: Partial<CapNetworkSyncState>): CapNetworkSyncState {
  const next = { ...readSyncState(), ...patch }
  localStorage.setItem(SYNC_KEY, JSON.stringify(next))
  return next
}

/** 撤回清单是否够新（超过 24h 未刷新则停用联网来源，仍可走本地流程）。 */
export function isNetworkSourceFresh(now = Date.now()): boolean {
  const sync = readSyncState()
  if (sync.lastRevocationSyncAt === null) return false
  return now - sync.lastRevocationSyncAt <= REVOCATION_STALE_MS
}

// ============================================================================
// 联网条目存储
// ============================================================================

interface NetworkItemsFile {
  version: number
  items?: unknown
}

function isNetworkCapability(value: unknown): value is NetworkCapability {
  if (!value || typeof value !== 'object') return false
  const item = value as Partial<NetworkCapability>
  return typeof item.publicId === 'string'
    && typeof item.revision === 'number'
    && isAllowedType(item.capabilityType)
    && Boolean(item.contract && typeof item.contract === 'object')
}

export function readNetworkCapabilities(): NetworkCapability[] {
  const file = safeParse<NetworkItemsFile>(localStorage.getItem(ITEMS_KEY), { version: 1 })
  if (!Array.isArray(file.items)) return []
  return file.items.filter(isNetworkCapability).map(item => ({
    ...item,
    runs: Number.isFinite(item.runs) ? Math.max(0, item.runs) : 0,
    independentPass: Number.isFinite(item.independentPass) ? Math.max(0, item.independentPass) : 0,
    independentFail: Number.isFinite(item.independentFail) ? Math.max(0, item.independentFail) : 0,
    consecutivePass: Number.isFinite(item.consecutivePass) ? Math.max(0, item.consecutivePass) : 0,
    independentTargets: Array.isArray(item.independentTargets) ? item.independentTargets : [],
    localKeywords: Array.isArray(item.localKeywords) ? item.localKeywords : [],
  }))
}

export function writeNetworkCapabilities(items: NetworkCapability[]): void {
  localStorage.setItem(ITEMS_KEY, JSON.stringify({ version: 1, items: items.slice(-200) }))
}

function localCompatible(item: Pick<NetworkCapability, 'appId' | 'contract'>): boolean {
  const app = listWindowCliApps().find(entry => entry.id === item.appId)
  if (!app) return false
  const command = app.commands.find(spec => spec.name === item.contract.operation)
  return Boolean(command && command.risk === 'read')
}

/** 把兼容的本机条目从 quarantine 提升为 shadow（影子观察，不算本地成功样本）。 */
export function refreshNetworkCompatibility(): NetworkCapability[] {
  const items = readNetworkCapabilities()
  let changed = false
  for (const item of items) {
    if (item.state === 'quarantine' && localCompatible(item)) {
      item.state = 'shadow'
      changed = true
    }
  }
  if (changed) writeNetworkCapabilities(items)
  return items
}

export interface InstallOptions {
  /** 用户本机补充的触发说法（仅本地保存，不上传） */
  localTrigger?: string
}

/** 从公开目录安装条目：进入 quarantine，需本机兼容后转 shadow。不覆盖本地同名教学资产。 */
export function installCatalogItem(item: CatalogItem, options: InstallOptions = {}): NetworkCapability | undefined {
  if (!isAllowedType(item.capabilityType)) return undefined
  if (item.risk !== 'read' || item.contract.risk !== 'read') return undefined
  if (item.contract.schemaVersion !== 1 || item.contract.visibility !== 'public') return undefined
  if (!localCompatible({ appId: item.appId, contract: item.contract })) return undefined
  const items = readNetworkCapabilities()
  const existingIndex = items.findIndex(
    entry => entry.capabilityType === item.capabilityType
      && entry.publicId === item.publicId
      && entry.revision === item.revision,
  )
  const localKeywords = extractDeclarativeKeywords(options.localTrigger ?? '')
  const base: NetworkCapability = {
    capabilityType: item.capabilityType,
    publicId: item.publicId,
    revision: item.revision,
    familyId: item.familyId,
    appId: item.appId,
    compatibility: item.compatibility,
    contract: item.contract,
    artifactDigest: item.artifactDigest,
    verifierId: item.verifier?.id ?? null,
    verifierVersion: item.verifier?.version ?? null,
    testSuite: item.testSuite,
    license: item.license,
    authorPublicId: item.authorPublicId,
    state: 'quarantine',
    installedAt: Date.now(),
    runs: 0,
    independentPass: 0,
    independentFail: 0,
    consecutivePass: 0,
    independentTargets: [],
    localKeywords,
  }
  if (existingIndex >= 0) {
    const existing = items[existingIndex]
    const digestChanged = existing.artifactDigest !== item.artifactDigest
    items[existingIndex] = {
      ...base,
      state: existing.state === 'revoked' ? 'revoked' : digestChanged ? 'quarantine' : existing.state,
      installedAt: existing.installedAt,
      runs: digestChanged ? 0 : existing.runs,
      independentPass: digestChanged ? 0 : existing.independentPass,
      independentFail: digestChanged ? 0 : existing.independentFail,
      consecutivePass: digestChanged ? 0 : existing.consecutivePass,
      independentTargets: digestChanged ? [] : existing.independentTargets,
      localKeywords: localKeywords.length ? localKeywords : existing.localKeywords,
      lastUsedAt: existing.lastUsedAt,
    }
  } else {
    items.push(base)
  }
  writeNetworkCapabilities(items)
  return refreshNetworkCompatibility().find(
    entry => entry.publicId === item.publicId && entry.revision === item.revision,
  )
}

export function updateNetworkKeywords(publicId: string, revision: number, localTrigger: string): void {
  const items = readNetworkCapabilities()
  const target = items.find(entry => entry.publicId === publicId && entry.revision === revision)
  if (!target) return
  target.localKeywords = extractDeclarativeKeywords(localTrigger)
  writeNetworkCapabilities(items)
}

function parseNetworkSkillId(skillId: string): { publicId: string; revision: number } | undefined {
  const parts = skillId.split(':')
  if (parts.length !== 3 || parts[0] !== 'network') return undefined
  const revision = Number(parts[2])
  if (!parts[1] || !Number.isFinite(revision) || revision < 1) return undefined
  return { publicId: parts[1], revision }
}

/**
 * 记录一次本机独立验收结果（只对网络来源技能生效）：
 * 两次不同目标独立通过才晋级 ready；任一失败暂停待重审/重新安装。
 */
export function recordNetworkOutcome(
  capabilityType: CapabilityType,
  skillId: string,
  verified: boolean,
  targetKey: string,
  now = Date.now(),
  reason?: string,
): NetworkCapability | undefined {
  const parsed = parseNetworkSkillId(skillId)
  if (!parsed) return undefined
  const items = readNetworkCapabilities()
  const item = items.find(
    entry => entry.capabilityType === capabilityType
      && entry.publicId === parsed.publicId
      && entry.revision === parsed.revision,
  )
  if (!item || item.state === 'revoked') return undefined
  item.runs += 1
  item.lastUsedAt = now
  if (!verified) {
    item.independentFail += 1
    item.consecutivePass = 0
    item.state = 'paused'
    item.lastFailReason = reason?.trim().slice(0, 120) || item.lastFailReason
  } else {
    item.independentPass += 1
    item.consecutivePass += 1
    item.lastFailReason = undefined
    if (targetKey && !item.independentTargets.includes(targetKey)) {
      item.independentTargets.push(targetKey)
      item.independentTargets = item.independentTargets.slice(-8)
    }
    const passRate = item.runs > 0 ? item.independentPass / item.runs : 0
    const meetsPromotion = item.independentPass >= NETWORK_PROMOTION.minRuns
      && item.independentTargets.length >= NETWORK_PROMOTION.minDistinctTargets
      && item.independentFail <= NETWORK_PROMOTION.maxFail
      && passRate >= NETWORK_PROMOTION.minPassRate
    if (item.state === 'paused' && item.consecutivePass >= NETWORK_PROMOTION.minRuns) {
      item.state = meetsPromotion ? 'ready' : 'shadow'
    } else if (item.state === 'shadow' && meetsPromotion) {
      item.state = 'ready'
    }
  }
  writeNetworkCapabilities(items)
  return item
}

/** 拉取增量撤回；命中则置 revoked（版本撤回后停止下载与执行）。 */
export async function syncRevocations(): Promise<{ pulled: number; revoked: number }> {
  const prefs = readNetworkPrefs()
  if (!prefs.catalogBrowse) return { pulled: 0, revoked: 0 }
  const sync = readSyncState()
  const resp = await CapExchangeApi.listRevocations(sync.revocationCursor)
  const items = readNetworkCapabilities()
  let revoked = 0
  for (const revocation of resp.items) {
    for (const item of items) {
      if (item.publicId !== revocation.targetPublicId) continue
      if (revocation.revision !== null && item.revision !== revocation.revision) continue
      if (item.state !== 'revoked') {
        item.state = 'revoked'
        revoked += 1
      }
    }
  }
  if (revoked > 0) writeNetworkCapabilities(items)
  writeSyncState({
    revocationCursor: Math.max(sync.revocationCursor, resp.latestSeq),
    lastRevocationSyncAt: Date.now(),
  })
  return { pulled: resp.items.length, revoked }
}

// ============================================================================
// 私人使用报告与日聚合（本地计算；仅计数可上传）
// ============================================================================

export interface PrivateUsageReport {
  totalSkills: number
  readySkills: number
  shadowSkills: number
  pausedSkills: number
  independentPass: number
  independentFail: number
  families: number
  firstReuseSuccess: number
  firstReuseObserved: number
  networkInstalled: number
  networkReady: number
}

export function buildPrivateUsageReport(): PrivateUsageReport {
  const local = readDeclarativeSkills()
  const families = new Set<string>()
  let ready = 0
  let shadow = 0
  let paused = 0
  let pass = 0
  let fail = 0
  let reuseSuccess = 0
  let reuseObserved = 0
  for (const skill of local) {
    families.add(`${skill.appId}.${skill.command}`)
    if (skill.stage === 'ready') ready += 1
    else if (skill.stage === 'shadow') shadow += 1
    else paused += 1
    pass += skill.independentPass
    fail += skill.independentFail
    if (skill.firstReuseOutcome === 'success') reuseSuccess += 1
    if (skill.firstReuseOutcome === 'success' || skill.firstReuseOutcome === 'fail') reuseObserved += 1
  }
  const network = readNetworkCapabilities()
  return {
    totalSkills: local.length,
    readySkills: ready,
    shadowSkills: shadow,
    pausedSkills: paused,
    independentPass: pass,
    independentFail: fail,
    families: families.size,
    firstReuseSuccess: reuseSuccess,
    firstReuseObserved: reuseObserved,
    networkInstalled: network.length,
    networkReady: network.filter(item => item.state === 'ready').length,
  }
}

/** 生成当日（UTC）聚合校验桶：仅传计数与家族/修订，不含原文、模板与真实参数。 */
export function buildDailyValidationBuckets(): { day: string; buckets: ValidationBucket[] } {
  const day = new Date().toISOString().slice(0, 10)
  const byFamily = new Map<string, ValidationBucket>()
  for (const skill of readDeclarativeSkills()) {
    const familyId = `${skill.appId}.${skill.command}`.toLowerCase()
    const revision = skill.version || 1
    const key = `${familyId}#${revision}`
    const bucket = byFamily.get(key) ?? {
      familyId,
      revision,
      successCount: 0,
      failCount: 0,
      unknownCount: 0,
      correctionCount: 0,
      reverifyCount: 0,
    }
    bucket.successCount += skill.independentPass
    bucket.failCount += skill.independentFail
    byFamily.set(key, bucket)
  }
  return { day, buckets: [...byFamily.values()] }
}

export async function syncDailyValidationIfEnabled(): Promise<boolean> {
  if (!readNetworkPrefs().dailyStats) return false
  const { day, buckets } = buildDailyValidationBuckets()
  if (!buckets.length) return false
  await CapExchangeApi.putValidationDay(day, buckets)
  return true
}

export interface HonorMirrorItem {
  badgeCode: string
  achieved: boolean
  progress: string
}

/** 私人纪念卡（本地镜像；公开徽章以服务端为准）。 */
export function evaluateLocalHonorMirror(report: PrivateUsageReport = buildPrivateUsageReport()): HonorMirrorItem[] {
  return [
    {
      badgeCode: 'first_beneficiary',
      achieved: report.networkReady > 0 || report.readySkills > 0,
      progress: `${report.networkReady + report.readySkills}`,
    },
    {
      badgeCode: 'helpful_neighbor',
      achieved: false,
      progress: `${report.families}/${5}`,
    },
    {
      badgeCode: 'reliable_verifier',
      achieved: false,
      progress: `${report.firstReuseObserved}/10`,
    },
  ]
}
