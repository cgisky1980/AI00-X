/**
 * `cua.declarative` 能力适配器（首个能力类型）。
 *
 * - 导出：把本地已晋级只读声明式技能编译为设计稿 §7.1 的 12 字段白名单契约提交物
 * - 执行接入：把本地 ready 的联网条目转换为 `DeclarativeSkill` 兼容对象（id 前缀 network:）
 * - 晋级：两个不同目标连续独立通过才允许 ready；撤回/过期时停止执行
 *
 * 后续 `agent.skill` / `cli.tool` 各自实现同结构的适配器并注册到 registry.ts。
 */

import { DECLARATIVE_VERIFIER_VERSION, extractDeclarativeKeywords, isParameterizedDeclarativeSkill, readDeclarativeSkills, type DeclarativeSkill } from '@/tools/island/store/islandDeclarativeSkills'
import {
  installCatalogItem,
  isNetworkSourceFresh,
  recordNetworkOutcome,
  refreshNetworkCompatibility,
  type InstallOptions,
} from '../store/capabilityExchange'
import { DEFAULT_CAPABILITY_TYPE, type CapContract, type CatalogItem, type NetworkCapability } from '../types'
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
