/**
 * `cua.declarative` 能力适配器（首个能力类型）。
 *
 * - 导出：把本地已晋级只读声明式技能编译为设计稿 §7.1 的 12 字段白名单契约提交物
 * - 执行接入：把本地 ready 的联网条目转换为 `DeclarativeSkill` 兼容对象（id 前缀 network:）
 * - 晋级：两个不同目标连续独立通过才允许 ready；撤回/过期时停止执行
 *
 * 后续 `agent.skill` / `cli.tool` 各自实现同结构的适配器并注册到 registry.ts。
 */

import { invoke } from '@tauri-apps/api/core'
import {
  DECLARATIVE_VERIFIER_VERSION,
  extractDeclarativeKeywords,
  isParameterizedDeclarativeSkill,
  readDeclarativeSkills,
  verifyDeclarativeSkillReceipt,
  type DeclarativeSkill,
} from '@/tools/island/store/islandDeclarativeSkills'
import { findWindowCliApp, listWindowCliApps } from '@/tools/island/store/windowCliCatalog'
import {
  installCatalogItem,
  isNetworkSourceFresh,
  readNetworkCapabilities,
  readNetworkPrefs,
  recordNetworkOutcome,
  refreshNetworkCompatibility,
  type InstallOptions,
} from '../store/capabilityExchange'
import { ALLOWED_CAPABILITY_TYPES, DEFAULT_CAPABILITY_TYPE, type CapContract, type CatalogItem, type NetworkCapability } from '../types'
import type { ContributionSubmission } from '@/infrastructure/api/service-api/CapExchangeApi'

const LICENSE_GRANT = ['display', 'copy', 'improve', 'attribution', 'share-alike']

let activeTargetKey = ''

/** 记录当前执行目标键（由 islandCua 在执行网络技能前设置，仅本地内存）。 */
export function setActiveTargetKey(key: string): void {
  activeTargetKey = key
}

export function getActiveTargetKey(): string {
  return activeTargetKey
}

function fnv1a(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

/** 去重目标键：appId + 进程名/窗口类哈希（不含窗口标题，仅本地使用）。 */
export function targetKeyFor(appId: string, processName: string, className: string): string {
  return `${appId}:${fnv1a(`${processName}|${className}`)}`
}

function toSlug(value: string, min: number, max: number, fallback: string): string {
  const cleaned = String(value ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '.')
    .replace(/^[^a-z0-9]+/, '')
    .replace(/[._-]+$/g, '')
    .slice(0, max)
  if (cleaned.length < min) return fallback
  return cleaned
}

function selectTestSuite(operation: string): string {
  return /tab/.test(operation) ? 'public.tabs.list.boundaries.v1' : 'public.read.text.basic.v1'
}

/**
 * 把本地已晋级（ready）的只读单步声明式技能编译为可提交的公开契约（白名单字段）。
 * 不可发布的技能（写/控制、组合、会话绑定、参数化、未晋级）返回 undefined。
 */
export function exportLocalSkillContribution(skill: DeclarativeSkill): ContributionSubmission | undefined {
  if (skill.risk !== 'read') return undefined
  if (Array.isArray(skill.steps) && skill.steps.length > 0) return undefined
  if (skill.stage !== 'ready') return undefined
  if (skill.verifier.canonicalChat) return undefined
  if (isParameterizedDeclarativeSkill(skill)) return undefined
  const appId = toSlug(skill.appId, 1, 64, 'unknown')
  const operation = toSlug(skill.command, 2, 64, '')
  if (!operation) return undefined
  const familyId = toSlug(`${appId}.${operation}`, 3, 64, '')
  if (!familyId) return undefined
  const compatibility = toSlug(`local-compat-v${skill.appVersion ?? 1}`, 1, 64, 'local-compat-v1')
  const verifier = toSlug(
    `local.${skill.verifier.id}.${skill.verifier.version ?? DECLARATIVE_VERIFIER_VERSION}`,
    2,
    64,
    'local.teacher-read-contract.verifier-v1',
  )
  const testSuite = selectTestSuite(operation)
  const revision = Math.max(1, Math.floor(skill.version || 1))
  const contract: CapContract = {
    schemaVersion: 1,
    familyId,
    revision,
    operation,
    risk: 'read',
    compatibility,
    slots: [],
    projection: 'verbatim',
    ordering: 'natural',
    verifier,
    testSuite,
    visibility: 'public',
  }
  return {
    capabilityType: DEFAULT_CAPABILITY_TYPE,
    kind: 'capability',
    familyId,
    revision,
    idempotencyKey: `contrib:${skill.id}:${Date.now()}`,
    item: {
      appId,
      compatibility,
      risk: 'read',
      contract,
      testSuite,
      verifierId: skill.verifier.id,
      verifierVersion: skill.verifier.version ?? DECLARATIVE_VERIFIER_VERSION,
      license: { grant: LICENSE_GRANT },
    },
  }
}

/** 把 ready 的联网条目转换为现有执行/预测链路可消费的 DeclarativeSkill（只读单步、无槽位）。 */
export function toDeclarativeSkill(net: NetworkCapability): DeclarativeSkill | undefined {
  if (net.capabilityType !== DEFAULT_CAPABILITY_TYPE) return undefined
  if (net.state !== 'ready') return undefined
  if (net.contract.risk !== 'read' || net.contract.schemaVersion !== 1) return undefined
  if (net.contract.slots.length > 0) return undefined
  if (!net.localKeywords.length) return undefined
  return {
    id: `network:${net.publicId}:${net.revision}`,
    version: net.revision,
    appId: net.appId,
    command: net.contract.operation,
    args: {},
    risk: 'read',
    verifier: {
      id: 'teacher-read-contract',
      version: net.verifierVersion ?? DECLARATIVE_VERIFIER_VERSION,
    },
    keywords: net.localKeywords,
    sourceLessonId: `network:${net.publicId}`,
    createdAt: net.installedAt,
    stage: 'ready',
    runs: net.runs,
    independentPass: net.independentPass,
    independentFail: net.independentFail,
    consecutivePass: net.consecutivePass,
    lastUsedAt: net.lastUsedAt,
    origin: 'network',
    ...(net.lastFailReason ? { lastFailReason: net.lastFailReason } : {}),
  }
}

/**
 * 本地可执行技能全集：本地教学资产在前 + 联网 ready 条目（撤回清单新鲜且在有效期内）。
 * 本地与网络同名冲突时由 predictDeclarativeSkill 的本地优先规则保证本地胜出。
 */
export function readAllExecutableDeclarativeSkills(): DeclarativeSkill[] {
  const local = readDeclarativeSkills()
  if (!isNetworkSourceFresh()) return local
  const network: DeclarativeSkill[] = []
  for (const item of refreshNetworkCompatibility()) {
    if (item.state !== 'ready') continue
    const converted = toDeclarativeSkill(item)
    if (converted) network.push(converted)
  }
  return [...local, ...network]
}

/** 记录一次独立验收结果：本地由原函数处理，网络来源在此回写生命周期。 */
export function recordNetworkSkillOutcome(skillId: string, verified: boolean, reason?: string): void {
  if (!skillId.startsWith('network:')) return
  recordNetworkOutcome(DEFAULT_CAPABILITY_TYPE, skillId, verified, activeTargetKey, Date.now(), reason)
}

/** 从公开目录安装能力（进入 quarantine → 兼容后 shadow）；返回安装后的条目。 */
export function installFromCatalog(item: CatalogItem, options: InstallOptions = {}): NetworkCapability | undefined {
  return installCatalogItem(item, options)
}

/** 本机触发说法关键词（供 UI 显示用户为网络条目补充本地匹配关键词）。 */
export function keywordsForTrigger(localTrigger: string): string[] {
  return extractDeclarativeKeywords(localTrigger)
}

// ============================================================================
// H1 隔离试用：用户主动对公开只读目录条目试用一次，结果进入已有本地观察机制
// ============================================================================

export type CatalogTrialStatus = 'pass' | 'fail' | 'unknown' | 'incompatible' | 'blocked'

export interface CatalogTrialResult {
  status: CatalogTrialStatus
  reasonCode?: string
  receiptDigest?: string
  targetKey?: string
}

export interface TrialWindowBrief {
  windowId: string
  title: string
  processName: string
  className: string
}

interface TrialWindowContext {
  windowId: string
  processId: number
  processName: string
  className: string
}

export interface TrialCatalogOptions {
  /** 关联的求助提议公开号（仅参与本地回执摘要，不上传原始回执） */
  offerPublicId?: string
  /** 指定目标窗口；缺省自动选择第一个兼容窗口 */
  targetWindowId?: string
}

/** 隔离试用前置条件（不产生任何副作用）：供测试/UI 判定第三台不兼容设备应被拒绝。 */
export function checkCatalogTrialCompatibility(
  item: CatalogItem,
  apps: ReturnType<typeof listWindowCliApps>,
  windows: TrialWindowBrief[],
): { ok: boolean; reasonCode?: string; window?: TrialWindowBrief } {
  if (!(ALLOWED_CAPABILITY_TYPES as readonly string[]).includes(item.capabilityType)) {
    return { ok: false, reasonCode: 'unsupported-capability' }
  }
  if (item.risk !== 'read') {
    return { ok: false, reasonCode: 'not-readonly' }
  }
  if (!item.contract || typeof item.contract !== 'object') {
    return { ok: false, reasonCode: 'invalid-contract' }
  }
  if (item.contract.risk !== 'read') {
    return { ok: false, reasonCode: 'not-readonly' }
  }
  if (item.contract.schemaVersion !== 1 || item.contract.visibility !== 'public') {
    return { ok: false, reasonCode: 'invalid-contract' }
  }
  if (!Array.isArray(item.contract.slots)) {
    return { ok: false, reasonCode: 'invalid-contract' }
  }
  if (item.contract.slots.length > 0) {
    return { ok: false, reasonCode: 'parameterized-not-supported' }
  }
  const app = apps.find(entry => entry.id === item.appId)
  const command = app?.commands.find(spec => spec.name === item.contract.operation)
  if (!app || !command || command.risk !== 'read') {
    return { ok: false, reasonCode: 'local-command-unavailable' }
  }
  const matched = windows.filter(window => {
    const resolved = findWindowCliApp(window.processName, window.className)
    return resolved?.id === item.appId
  })
  const window = matched[0]
  if (!window) {
    return { ok: false, reasonCode: 'no-compatible-window' }
  }
  return { ok: true, window }
}

/**
 * 隔离试用一次已审核的只读目录条目（H1）：
 * 1. 确认联网授权、撤回清单新鲜、未被撤回、本机标准命令与目标窗口存在；
 * 2. 以只读直连执行一次并独立核验回执；
 * 3. 结果交给既有本地观察机制（`recordNetworkOutcome`），绝不为荣誉直接把条目置 ready；
 * 4. 返回与提议关联的回执摘要（不上传原始回执）。
 */
export async function trialCatalogItem(
  item: CatalogItem,
  options: TrialCatalogOptions = {},
): Promise<CatalogTrialResult> {
  const prefs = readNetworkPrefs()
  if (!prefs.catalogBrowse || !prefs.participate) {
    return { status: 'blocked', reasonCode: 'network-prefs-disabled' }
  }
  if (!isNetworkSourceFresh()) {
    return { status: 'blocked', reasonCode: 'revocation-stale' }
  }
  const existing = readNetworkCapabilities().find(
    entry => entry.publicId === item.publicId && entry.revision === item.revision,
  )
  if (existing?.state === 'revoked') {
    return { status: 'blocked', reasonCode: 'revoked' }
  }
  let windows: TrialWindowBrief[] = []
  try {
    windows = await invoke<TrialWindowBrief[]>('island_list_windows')
  } catch {
    return { status: 'incompatible', reasonCode: 'window-list-unavailable' }
  }
  const candidateWindows = options.targetWindowId
    ? windows.filter(window => window.windowId === options.targetWindowId)
    : windows
  const compatibility = checkCatalogTrialCompatibility(item, listWindowCliApps(), candidateWindows)
  if (!compatibility.ok || !compatibility.window) {
    return {
      status: 'incompatible',
      reasonCode: compatibility.reasonCode ?? (options.targetWindowId ? 'target-window-not-compatible' : 'incompatible'),
    }
  }
  const target = compatibility.window
  // 安装/更新本地条目进入隔离→影子状态；不直接置 ready
  const installed = installCatalogItem(item, {})
  if (!installed || installed.state === 'revoked') {
    return { status: 'incompatible', reasonCode: 'install-unavailable' }
  }
  let context: TrialWindowContext
  try {
    context = await invoke<TrialWindowContext>('island_capture_window', { windowId: target.windowId })
  } catch {
    return { status: 'incompatible', reasonCode: 'target-context-unavailable' }
  }
  const synthetic: DeclarativeSkill = {
    id: `network:${item.publicId}:${item.revision}`,
    version: item.revision,
    appId: item.appId,
    command: item.contract.operation,
    args: {},
    risk: 'read',
    verifier: {
      id: 'teacher-read-contract',
      version: item.verifier?.version ?? DECLARATIVE_VERIFIER_VERSION,
    },
    keywords: [],
    sourceLessonId: `network:${item.publicId}`,
    createdAt: Date.now(),
    stage: 'shadow',
    runs: 0,
    independentPass: 0,
    independentFail: 0,
    consecutivePass: 0,
    origin: 'network',
  }
  let receipt = ''
  let executed = false
  try {
    receipt = await invoke<string>('island_direct_window_cli_read', {
      request: {
        app: item.appId,
        command: item.contract.operation,
        args: {},
        pid: context.processId,
        windowId: Number(context.windowId),
      },
    })
    executed = true
  } catch {
    executed = false
  }
  let status: CatalogTrialStatus = 'unknown'
  let reasonCode: string | undefined
  if (!executed) {
    status = 'fail'
    reasonCode = 'runner-error'
  } else {
    const verdict = verifyDeclarativeSkillReceipt(synthetic, receipt)
    if (verdict.status === 'pass') {
      status = 'pass'
    } else {
      status = verdict.status === 'fail' ? 'fail' : 'unknown'
      reasonCode = verdict.reason ?? (status === 'fail' ? 'verifier-fail' : 'verifier-unknown')
    }
  }
  const targetKey = targetKeyFor(item.appId, context.processName, context.className)
  recordNetworkOutcome(
    item.capabilityType,
    synthetic.id,
    status === 'pass',
    targetKey,
    Date.now(),
    status === 'pass' ? undefined : `trial-${reasonCode ?? status}`,
  )
  const digestSeed = `${options.offerPublicId ?? ''}|${item.publicId}:${item.revision}|${status}|${receipt.slice(0, 160)}`
  return {
    status,
    ...(reasonCode ? { reasonCode } : {}),
    targetKey,
    receiptDigest: `rcpt-${fnv1a(digestSeed)}`,
  }
}

/** 纯经验提议（无目录条目可试用）的本地手工确认回执摘要。 */
export function manualReceiptDigest(requestPublicId: string, offerPublicId: string): string {
  return `rcpt-manual-${fnv1a(`${requestPublicId}|${offerPublicId}`)}`
}
