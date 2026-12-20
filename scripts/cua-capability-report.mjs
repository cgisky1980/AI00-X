#!/usr/bin/env node
/**
 * CUA 真实能力周报生成器（方案 §7 统一指标）。
 *
 * 数据源（尽量只读真实产品数据，不虚构分母）：
 * 1. 遥测：target/release/data/data/island_cua/island_cua_telemetry.ndjson（或 --telemetry 指定）
 * 2. 产品内状态：默认从运行中的客户端 CDP（--cdp，默认 http://127.0.0.1:9223）读取 /main/ 页面 localStorage；
 *    也可用 --snapshot-dir 指定包含 supervisor.json / declarative.json / teacher-lessons.json 的目录。
 *
 * 用法：
 *   node scripts/cua-capability-report.mjs [--telemetry <file>] [--snapshot-dir <dir>] [--cdp <url>]
 *     [--since <ISO>] [--out <md file>] [--title <text>]
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const CLIENT_ROOT = path.resolve(__dirname, '..')

function parseArgs(argv) {
  const args = {}
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]
    if (!token.startsWith('--')) continue
    const key = token.slice(2)
    const next = argv[i + 1]
    if (next === undefined || next.startsWith('--')) {
      args[key] = true
    } else {
      args[key] = next
      i += 1
    }
  }
  return args
}

const args = parseArgs(process.argv.slice(2))
const telemetryPath = path.resolve(
  args.telemetry || path.join(CLIENT_ROOT, 'target/release/data/data/island_cua/island_cua_telemetry.ndjson'),
)
const sinceMs = args.since ? Date.parse(args.since) : null
const title = typeof args.title === 'string' ? args.title : 'CUA 真实能力周报'

function parseTelemetryRows(file) {
  const text = fs.readFileSync(file, 'utf8')
  const rows = []
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      rows.push(JSON.parse(trimmed))
    } catch {
      // 忽略损坏行，保持报表可跑。
    }
  }
  return rows
}

function cdpEvaluate(wsUrl, expression) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl)
    const timer = setTimeout(() => {
      try { ws.close() } catch {}
      reject(new Error('cdp evaluate timeout'))
    }, 8000)
    ws.onopen = () => {
      ws.send(JSON.stringify({
        id: 1,
        method: 'Runtime.evaluate',
        params: { expression, returnByValue: true, awaitPromise: true },
      }))
    }
    ws.onmessage = event => {
      const message = JSON.parse(event.data)
      if (message.id !== 1) return
      clearTimeout(timer)
      try { ws.close() } catch {}
      if (message.result?.exceptionDetails) {
        reject(new Error(message.result.exceptionDetails.text || 'cdp exception'))
        return
      }
      resolve(message.result?.result?.value)
    }
    ws.onerror = () => {
      clearTimeout(timer)
      reject(new Error('cdp websocket error'))
    }
  })
}

async function loadSnapshot() {
  if (args['snapshot-dir']) {
    const dir = path.resolve(String(args['snapshot-dir']))
    const read = name => {
      const file = path.join(dir, name)
      if (!fs.existsSync(file)) return null
      try { return JSON.parse(fs.readFileSync(file, 'utf8')) } catch { return null }
    }
    return {
      supervisor: read('supervisor.json'),
      declarative: read('declarative.json'),
      teacherLessons: read('teacher-lessons.json'),
      source: `snapshot:${dir}`,
    }
  }
  const base = String(args.cdp || 'http://127.0.0.1:9223').replace(/\/$/, '')
  try {
    const list = await (await fetch(`${base}/json/list`)).json()
    const target = list.find(item => item.type === 'page' && /\/main\/?($|\?)/.test(item.url))
      || list.find(item => typeof item.url === 'string' && item.url.includes('/main/'))
    if (!target?.webSocketDebuggerUrl) throw new Error('no /main/ page target')
    const value = await cdpEvaluate(target.webSocketDebuggerUrl, `(() => {
      const pick = key => { const raw = localStorage.getItem(key); return raw || null }
      return {
        supervisor: pick('ai00-x:cua-skill-supervisor'),
        declarative: pick('ai00-x:cua-declarative-skills'),
        teacherLessons: pick('ai00-x:cua-teacher-lessons'),
      }
    })()`)
    const parse = raw => { try { return raw ? JSON.parse(raw) : null } catch { return null } }
    return {
      supervisor: parse(value?.supervisor),
      declarative: parse(value?.declarative),
      teacherLessons: parse(value?.teacherLessons),
      source: `cdp:${base}`,
    }
  } catch (error) {
    return { supervisor: null, declarative: null, teacherLessons: null, source: `unavailable:${error.message}` }
  }
}

/** 作品内监督器与声明式/教师卡的统一取数（缺字段返回 undefined，不虚构）。 */
function readProductState(snapshot) {
  const supervisor = snapshot?.supervisor ?? null
  const declarativeSkills = Array.isArray(snapshot?.declarative?.skills) ? snapshot.declarative.skills : []
  const teacherLessons = Array.isArray(snapshot?.teacherLessons?.lessons) ? snapshot.teacherLessons.lessons : []
  return { supervisor, declarativeSkills, teacherLessons }
}

const isRemoteRecord = row => row.fallbackFromLocal === true
  || (typeof row.model === 'string' && row.model.trim() !== '' && row.model !== 'local' && row.model !== 'null')

function goalSummary(key, records) {
  const ordered = [...records].sort((a, b) => String(a.at ?? '').localeCompare(String(b.at ?? '')))
  const verified = records.some(row => row.outcome === 'verified')
  const remote = records.some(isRemoteRecord)
  const directVerified = records.some(row => row.outcome === 'verified' && (row.directSkill || row.directLesson))
  const zeroGeneration = verified && !remote && records.every(row => !(typeof row.model === 'string' && row.model !== 'local'))
    && records.some(row => row.directSkill || row.directLesson)
  const localIndependent = verified && !remote && records.some(row => row.outcome === 'verified'
    && (row.directSkill || row.directLesson || row.model === 'local' || row.localTextOnly === true))
  const covered = records.some(row => Boolean(row.teacher) || Boolean(row.directSkill) || Boolean(row.directLesson)
    || Boolean(row.shadow && row.shadow.wouldBind))
  const teacherCovered = records.some(row => Boolean(row.teacher))
  const directZeroGen = records.some(row => Boolean(row.directSkill) || Boolean(row.directLesson))
  const shadowBound = records.some(row => Boolean(row.shadow && row.shadow.wouldBind))
  const preExecutionCancel = records.every(row => row.outcome === 'stopped'
    && (Number(row.toolCount) || 0) === 0
    && !row.model && !row.teacher && !row.directSkill && !row.directLesson)
  const activeValues = records
    .map(row => row.spans?.total_ms)
    .filter(value => typeof value === 'number' && Number.isFinite(value) && value >= 0)
  const activeMs = activeValues.length ? activeValues.reduce((sum, value) => sum + value, 0) : null
  const approvalValues = records
    .map(row => row.approvalWaitMs)
    .filter(value => typeof value === 'number' && Number.isFinite(value) && value >= 0)
  const approvalWaitMs = approvalValues.length ? approvalValues.reduce((sum, value) => sum + value, 0) : null
  const learningActions = ordered
    .map(row => row.learning?.action)
    .filter(action => action === 'write' || action === 'control')
  const learningAction = learningActions.at(-1)
  const learningVerified = ordered.some(row => (row.learning?.action === 'write' || row.learning?.action === 'control')
    && row.learning?.verified === true)
  return {
    key,
    records,
    verified,
    remote,
    zeroGeneration,
    directVerified,
    localIndependent,
    covered,
    teacherCovered,
    directZeroGen,
    shadowBound,
    preExecutionCancel,
    activeMs,
    approvalWaitMs,
    hasActive: activeValues.length > 0,
    learningAction,
    learningVerified,
  }
}

function ratio(num, den) {
  if (!den) return '— (0/0)'
  return `${(num / den * 100).toFixed(1)}% (${num}/${den})`
}

function count(num, den, unit = '') {
  return den ? `${num}/${den}${unit}` : `0/0${unit}`
}

function nearestRankPercentile(values, p) {
  if (!values.length) return null
  const sorted = [...values].sort((a, b) => a - b)
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))
  return sorted[index]
}

function collectGoalMetrics(rows) {
  const runs = rows.filter(row => row.kind === undefined)
  const goals = new Map()
  for (const row of runs) {
    const key = row.ticketId || row.taskId || ''
    if (!key) continue
    if (!goals.has(key)) goals.set(key, [])
    goals.get(key).push(row)
  }
  const summaries = [...goals.entries()].map(([key, records]) => goalSummary(key, records))
  const preCancels = summaries.filter(goal => goal.preExecutionCancel)
  const evaluated = summaries.filter(goal => !goal.preExecutionCancel)
  return { runs, summaries, preCancels, evaluated }
}

function computeCore(rows) {
  const { summaries, preCancels, evaluated } = collectGoalMetrics(rows)
  const activeSamples = evaluated.filter(goal => goal.hasActive).map(goal => goal.activeMs)
  const wc = evaluated.filter(goal => goal.learningAction === 'write' || goal.learningAction === 'control')
  return {
    allGoals: summaries.length,
    preCancels: preCancels.length,
    N: evaluated.length,
    success: evaluated.filter(goal => goal.verified).length,
    zeroGeneration: evaluated.filter(goal => goal.zeroGeneration).length,
    localIndependent: evaluated.filter(goal => goal.localIndependent).length,
    remote: evaluated.filter(goal => goal.remote).length,
    covered: evaluated.filter(goal => goal.covered).length,
    wcTotal: wc.length,
    wcFailed: wc.length - wc.filter(goal => goal.learningVerified).length,
    activeSamples: activeSamples.length,
    activeP50: nearestRankPercentile(activeSamples, 0.5),
    activeP95: nearestRankPercentile(activeSamples, 0.95),
  }
}

function rowsInRange(rows, startMs, endMs) {
  return rows.filter(row => {
    if (row.kind !== undefined) return true
    const at = Date.parse(row.at)
    return Number.isFinite(at) && at > startMs && at <= endMs
  })
}

function summarizeReuse(rows, snapshot) {
  const { supervisor, declarativeSkills, teacherLessons } = readProductState(snapshot)
  const declSuccess = declarativeSkills.filter(skill => skill.firstReuseOutcome === 'success').length
  const declFailed = declarativeSkills.filter(skill => skill.firstReuseOutcome === 'fail').length
  const declObserved = declSuccess + declFailed
  const declPending = declarativeSkills.length - declObserved
  const teacherRows = rows
    .filter(row => row.kind === undefined && row.teacher && typeof row.teacher.lessonId === 'string')
    .map(row => ({
      at: row.at,
      lessonId: row.teacher.lessonId,
      outcome: row.outcome,
      student: row.teacher.student === true,
      local: row.localTextOnly === true || row.model === 'local',
    }))
    .sort((a, b) => String(a.at ?? '').localeCompare(String(b.at ?? '')))
  let observed = 0
  let success = 0
  let noFollowup = 0
  const unobservedLessons = []
  for (const lesson of teacherLessons) {
    const matches = teacherRows.filter(row => row.lessonId === lesson.id
      && (!lesson.createdAt || !row.at || Date.parse(row.at) >= lesson.createdAt))
    if (!matches.length) {
      noFollowup += 1
      unobservedLessons.push(lesson.id)
      continue
    }
    observed += 1
    const first = matches[0]
    if (first.outcome === 'verified' && (first.student || first.local)) success += 1
  }
  return {
    declarative: { total: declarativeSkills.length, observed: declObserved, success: declSuccess, failed: declFailed, pending: declPending },
    teacher: { total: teacherLessons.length, observed, success, noFollowup, unobservedLessons, everStudentHit: teacherLessons.filter(lesson => (lesson.studentHits ?? 0) > 0).length },
    supervisorTeachingHints: supervisor?.totals?.teachingHints ?? null,
  }
}

function summarizeSkills(rows, snapshot) {
  const { supervisor } = readProductState(snapshot)
  const telemetryShadow = { runs: 0, wouldBind: 0, mismatch: 0, pass: 0, fail: 0, unknown: 0 }
  for (const row of rows) {
    if (row.kind !== undefined || !row.shadow) continue
    const shadow = row.shadow
    telemetryShadow.runs += 1
    if (shadow.wouldBind) telemetryShadow.wouldBind += 1
    if (shadow.bindingMismatch) telemetryShadow.mismatch += 1
    if (shadow.independentVerify === 'pass') telemetryShadow.pass += 1
    else if (shadow.independentVerify === 'fail') telemetryShadow.fail += 1
    else telemetryShadow.unknown += 1
  }
  const skills = supervisor?.skills ?? {}
  const supervisorSkills = { count: 0, wouldBind: 0, mismatch: 0, pass: 0, fail: 0, unknown: 0, ready: 0, shadow: 0, paused: 0 }
  for (const skill of Object.values(skills)) {
    supervisorSkills.count += 1
    supervisorSkills.wouldBind += skill.wouldBind ?? 0
    supervisorSkills.mismatch += skill.bindingMismatch ?? 0
    supervisorSkills.pass += skill.independentPass ?? 0
    supervisorSkills.fail += skill.independentFail ?? 0
    supervisorSkills.unknown += skill.independentUnknown ?? 0
    if (skill.stage === 'ready') supervisorSkills.ready += 1
    else if (skill.stage === 'shadow') supervisorSkills.shadow += 1
    else if (skill.stage === 'paused') supervisorSkills.paused += 1
  }
  return { telemetryShadow, supervisorSkills }
}

function summarizeDriftGuard(supervisor, windowSize = 50) {
  const entries = (supervisor?.recentRuns ?? []).filter(entry => entry
    && typeof entry.version === 'string'
    && entry.version.trim()
    && entry.version !== 'unknown')
  if (entries.length < windowSize * 2) {
    const activeVersion = entries.length ? entries[entries.length - 1].version : null
    let activeStart = entries.length
    while (activeStart > 0 && entries[activeStart - 1].version === activeVersion) activeStart -= 1
    return {
      status: 'insufficient',
      activeVersion,
      previousVersion: null,
      activeRuns: entries.length - activeStart,
      triggers: [],
    }
  }
  const activeVersion = entries[entries.length - 1].version
  let activeStart = entries.length
  while (activeStart > 0 && entries[activeStart - 1].version === activeVersion) activeStart -= 1
  const activeEntries = entries.slice(activeStart)
  const previousVersion = activeStart > 0 ? entries[activeStart - 1].version : null
  let previousStart = activeStart
  while (previousStart > 0 && entries[previousStart - 1].version === previousVersion) previousStart -= 1
  const previousEntries = previousVersion ? entries.slice(previousStart, activeStart) : []
  if (!previousVersion || activeEntries.length < windowSize * 2 || previousEntries.length < windowSize) {
    return {
      status: 'insufficient',
      activeVersion,
      previousVersion,
      activeRuns: activeEntries.length,
      previousRuns: previousEntries.length,
      triggers: [],
    }
  }
  const latencySamples = list => list
    .map(entry => entry.activeMs ?? entry.wallMs)
    .filter(value => typeof value === 'number' && Number.isFinite(value) && value >= 0)
  const baselineEntries = previousEntries.slice(-windowSize)
  const baselineRate = baselineEntries.filter(entry => entry.verified).length / windowSize
  const baselineP95 = nearestRankPercentile(latencySamples(baselineEntries), 0.95)
  const buildWindow = list => {
    const rate = list.filter(entry => entry.verified).length / windowSize
    const p95 = nearestRankPercentile(latencySamples(list), 0.95)
    const successDrop = baselineRate - rate
    const p95Growth = p95 !== null && baselineP95 !== null && baselineP95 > 0 ? (p95 - baselineP95) / baselineP95 : null
    return { successDrop, p95Growth, degraded: successDrop > 0.02 + 1e-9 || (p95Growth !== null && p95Growth > 0.1 + 1e-9) }
  }
  const windows = [buildWindow(activeEntries.slice(-windowSize * 2, -windowSize)), buildWindow(activeEntries.slice(-windowSize))]
  const triggers = []
  if (windows.some(window => window.successDrop > 0.02 + 1e-9)) triggers.push('success-drop')
  if (windows.some(window => window.p95Growth !== null && window.p95Growth > 0.1 + 1e-9)) triggers.push('p95-growth')
  return {
    status: windows.every(window => window.degraded) ? 'rollback-recommended' : 'ok',
    activeVersion,
    previousVersion,
    activeRuns: activeEntries.length,
    previousRuns: previousEntries.length,
    triggers,
  }
}

function summarizeSkillLifecycle(snapshot, supervisor) {
  const declarative = Array.isArray(snapshot?.declarative?.skills) ? snapshot.declarative.skills : []
  const declStages = { shadow: 0, ready: 0, paused: 0 }
  let transfer = 0
  let verifierStale = 0
  const readyItems = []
  const pausedItems = []
  for (const skill of declarative) {
    if (declStages[skill.stage] !== undefined) declStages[skill.stage] += 1
    if (skill.origin === 'transfer') transfer += 1
    const versions = [skill.verifier, ...(skill.steps ?? []).map(step => step.verifier)]
    if (versions.some(verifier => typeof verifier?.version === 'string' && verifier.version !== 'verifier-v1')) verifierStale += 1
    const item = {
      id: skill.id,
      origin: skill.origin ?? 'lesson',
      runs: skill.runs ?? 0,
      pass: skill.independentPass ?? 0,
      fail: skill.independentFail ?? 0,
      consecutivePass: skill.consecutivePass ?? 0,
      firstReuseOutcome: skill.firstReuseOutcome ?? null,
      lastFailReason: typeof skill.lastFailReason === 'string' ? skill.lastFailReason : null,
      lastFailAt: skill.lastFailAt ?? null,
    }
    if (skill.stage === 'ready') readyItems.push(item)
    else if (skill.stage === 'paused') pausedItems.push(item)
  }
  const deterministic = supervisor?.skills ?? {}
  const detStages = { shadow: 0, ready: 0, paused: 0 }
  const readyIds = []
  const pausedIds = []
  for (const skill of Object.values(deterministic)) {
    if (detStages[skill.stage] !== undefined) detStages[skill.stage] += 1
    if (skill.stage === 'ready') readyIds.push(`${skill.skillId}@${skill.skillVersion}`)
    else if (skill.stage === 'paused') pausedIds.push(`${skill.skillId}@${skill.skillVersion}`)
  }
  const lessons = Array.isArray(snapshot?.teacherLessons?.lessons) ? snapshot.teacherLessons.lessons : []
  return {
    declarative: { total: declarative.length, stages: declStages, transfer, verifierStale, readyItems, pausedItems },
    deterministic: { total: Object.keys(deterministic).length, stages: detStages, readyIds, pausedIds },
    teacherLessons: { total: lessons.length },
  }
}

function formatDeclarativeBrief(skill) {
  const parts = [
    skill.origin === 'transfer' ? '迁移' : '教师示范',
    `独立运行 ${skill.runs}`,
    `通过 ${skill.pass}`,
    `失败 ${skill.fail}`,
    `连续通过 ${skill.consecutivePass}`,
  ]
  if (skill.firstReuseOutcome) parts.push(`首次后续复用 ${skill.firstReuseOutcome}`)
  if (skill.lastFailReason) {
    const at = skill.lastFailAt ? ` @ ${new Date(skill.lastFailAt).toISOString()}` : ''
    parts.push(`失败原因 ${skill.lastFailReason}${at}`)
  }
  return `${skill.id}（${parts.join('，')}）`
}

/**
 * 按目标首条记录的本地自然日（UTC+8）分桶，保持与全量报表相同的目标级口径；
 * 同一目标跨日不拆开，避免把一次任务的失败与最终通过分到两天。
 */
function dailySummaries(rows, limitDays = 14) {
  const { summaries } = collectGoalMetrics(rows)
  const dayMs = 8 * 3600_000
  const dayOf = goal => {
    const first = [...goal.records].sort((a, b) => String(a.at ?? '').localeCompare(String(b.at ?? '')))[0]
    const at = Date.parse(first?.at ?? '')
    return Number.isFinite(at) ? new Date(at + dayMs).toISOString().slice(0, 10) : null
  }
  const groups = new Map()
  for (const goal of summaries) {
    const day = dayOf(goal)
    if (!day) continue
    if (!groups.has(day)) groups.set(day, [])
    groups.get(day).push(goal)
  }
  return [...groups.keys()].sort().slice(-limitDays).map(day => {
    const goals = groups.get(day) ?? []
    const preCancels = goals.filter(goal => goal.preExecutionCancel).length
    const evaluated = goals.filter(goal => !goal.preExecutionCancel)
    const activeSamples = evaluated.filter(goal => goal.hasActive).map(goal => goal.activeMs)
    const wc = evaluated.filter(goal => goal.learningAction === 'write' || goal.learningAction === 'control')
    return {
      day,
      allGoals: goals.length,
      preCancels,
      N: evaluated.length,
      success: evaluated.filter(goal => goal.verified).length,
      zeroGeneration: evaluated.filter(goal => goal.zeroGeneration).length,
      localIndependent: evaluated.filter(goal => goal.localIndependent).length,
      remote: evaluated.filter(goal => goal.remote).length,
      covered: evaluated.filter(goal => goal.covered).length,
      wcTotal: wc.length,
      wcFailed: wc.length - wc.filter(goal => goal.learningVerified).length,
      activeSamples: activeSamples.length,
      activeP50: nearestRankPercentile(activeSamples, 0.5),
      activeP95: nearestRankPercentile(activeSamples, 0.95),
    }
  })
}

function formatSupervisorWindow(supervisor, snapshot) {
  if (!supervisor?.totals) return ['- 产品内监督器状态不可用（未连接客户端且未提供 --snapshot-dir）。']
  const totals = supervisor.totals
  const lines = []
  lines.push(`- 运行/通过：${count(totals.verified ?? 0, totals.runs ?? 0)}`)
  lines.push(`- 零生成完成：${ratio(totals.zeroGeneration ?? 0, totals.runs ?? 0)}；本地独立：${ratio(totals.localIndependent ?? 0, totals.runs ?? 0)}；远端介入：${ratio(totals.remoteInterventions ?? 0, totals.runs ?? 0)}`)
  const predictions = totals.predictions ?? {}
  const predictedDen = (predictions.predicted ?? 0) + (predictions.abstained ?? 0) + (predictions.unsupported ?? 0)
  lines.push(`- 技能预测覆盖：${ratio(predictions.predicted ?? 0, predictedDen)}（预测/有预测统计运行；预热采用 ${count(totals.warm?.adopted ?? 0, totals.warm?.scheduled ?? 0)}）`)
  const audit = totals.acceptanceAudit ?? {}
  lines.push(`- 错误验收：${ratio(audit.wrong ?? 0, audit.audited ?? 0)}（判错/已抽查；覆盖率 ${ratio(audit.audited ?? 0, totals.verified ?? 0)}）`)
  lines.push(`- 教学提示有效修补：${ratio(totals.teachingHints?.saved ?? 0, totals.teachingHints?.runs ?? 0)}（提示后保存/提示运行）`)
  const skills = supervisor.skills ?? {}
  const stageCounts = { shadow: 0, ready: 0, paused: 0 }
  let wouldBind = 0
  let mismatch = 0
  for (const skill of Object.values(skills)) {
    if (stageCounts[skill.stage] !== undefined) stageCounts[skill.stage] += 1
    wouldBind += skill.wouldBind ?? 0
    mismatch += skill.bindingMismatch ?? 0
  }
  lines.push(`- 确定性影子技能：${Object.keys(skills).length} 个（ready ${stageCounts.ready} / shadow ${stageCounts.shadow} / paused ${stageCounts.paused}）；绑定 ${wouldBind} 次，误绑定 ${mismatch} 次`)
  const stateSource = snapshot?.source ?? 'unknown'
  lines.push(`- 状态来源：${stateSource}（监督器 updatedAt=${supervisor.updatedAt ?? '—'}）`)
  return lines
}

const rows = parseTelemetryRows(telemetryPath)
const snapshot = await loadSnapshot()
const filteredRows = sinceMs
  ? rows.filter(row => row.kind !== undefined || !row.at || Date.parse(row.at) >= sinceMs)
  : rows
const { runs, summaries, preCancels, evaluated } = collectGoalMetrics(filteredRows)
const N = evaluated.length
const success = evaluated.filter(goal => goal.verified).length
const zeroGeneration = evaluated.filter(goal => goal.zeroGeneration).length
const localIndependent = evaluated.filter(goal => goal.localIndependent).length
const remote = evaluated.filter(goal => goal.remote).length
const covered = evaluated.filter(goal => goal.covered).length
const teacherCovered = evaluated.filter(goal => goal.teacherCovered).length
const directZeroGen = evaluated.filter(goal => goal.directZeroGen).length
const shadowBound = evaluated.filter(goal => goal.shadowBound).length

const activeSamples = evaluated.filter(goal => goal.hasActive).map(goal => goal.activeMs)
const approvalSamples = evaluated.map(goal => goal.approvalWaitMs).filter(value => value !== null)
const activeP50 = nearestRankPercentile(activeSamples, 0.5)
const activeP95 = nearestRankPercentile(activeSamples, 0.95)
const approvalP50 = nearestRankPercentile(approvalSamples, 0.5)
const approvalP95 = nearestRankPercentile(approvalSamples, 0.95)

const wcGoals = evaluated.filter(goal => goal.learningAction === 'write' || goal.learningAction === 'control')
const wcVerified = wcGoals.filter(goal => goal.learningVerified).length
const wcFailed = wcGoals.length - wcVerified

const reuse = summarizeReuse(filteredRows, snapshot)
const skillStats = summarizeSkills(filteredRows, snapshot)
const supervisor = snapshot?.supervisor ?? null

const times = runs.map(row => row.at).filter(Boolean).sort()
const rangeText = times.length ? `${times[0]} ~ ${times[times.length - 1]}` : '—'
const productSource = snapshot?.source ?? 'unknown'

const lines = []
lines.push(`# ${title}`)
lines.push('')
lines.push(`- 生成时间：${new Date().toISOString()}`)
lines.push(`- 遥测文件：\`${telemetryPath.replace(/\\/g, '/')}\``)
lines.push(`- 遥测区间：${rangeText}（CUA 运行记录 ${runs.length} 条 / 非运行记录 ${filteredRows.filter(row => row.kind !== undefined).length} 条）`)
lines.push(`- 产品状态来源：${productSource}`)
lines.push(`- 评估分母 N = ${N}（去重 ticketId 共 ${summaries.length} 个目标；执行前主动取消单列 ${preCancels.length} 个，不计入 N）`)
lines.push('')
lines.push('## 一、核心指标（全量遥测，全部附分子/分母）')
lines.push('')
lines.push('| 指标 | 结果（分子/分母） | 口径 |')
lines.push('| --- | --- | --- |')
lines.push(`| 端到端成功率 | ${ratio(success, N)} | 独立证据通过且在观察期内未被纠错的目标数 / N |`)
lines.push(`| 零生成完成率 | ${ratio(zeroGeneration, N)} | 全程无生成调用且零生成直达通过的目标数 / N |`)
lines.push(`| 本地独立完成率 | ${ratio(localIndependent, N)} | 全程无远端调用的成功目标数 / N |`)
lines.push(`| 远端介入率 | ${ratio(remote, N)} | 任一阶段调用远端模型的目标数 / N |`)
lines.push(`| 一次教学复用率（教师卡） | ${ratio(reuse.teacher.success, reuse.teacher.observed)} | 首次教学后下一次同技能请求即本地独立成功的教师卡 / 有后续请求的教师卡（无后续观测 ${reuse.teacher.noFollowup}；本地计数≥1 次学生成功 ${reuse.teacher.everStudentHit}/${reuse.teacher.total}） |`)
lines.push(`| 一次教学复用率（声明式） | ${ratio(reuse.declarative.success, reuse.declarative.observed)} | firstReuseOutcome 成功 / 有后续观测（无后续 ${reuse.declarative.pending}，共 ${reuse.declarative.total} 条契约） |`)
lines.push(`| 技能覆盖率 | ${ratio(covered, N)} | 至少命中已学技能（教师卡/确定性影子绑定/零生成直达）的目标数 / N |`)
lines.push(`| 技能误绑定率 | ${ratio(skillStats.telemetryShadow.mismatch, skillStats.telemetryShadow.wouldBind)} | 遥测 shadow 误绑定 / wouldBind（监督器窗口 ${ratio(skillStats.supervisorSkills.mismatch, skillStats.supervisorSkills.wouldBind)}） |`)
lines.push(`| 写入与控制独立验收失败率 | ${ratio(wcFailed, wcGoals.length)} | 独立验收未通过的写/控制目标 / 有 action 标注的写/控制目标（覆盖 ${wcGoals.length}/${N}） |`)
lines.push(`| P50 / P95 活跃耗时 | P50 ${activeP50 ?? '—'}ms / P95 ${activeP95 ?? '—'}ms（样本 ${count(activeSamples.length, N)}） | 按目标汇总 spans.total_ms（扣除人工审批等待，含重试与超时）；人工等待 P50 ${approvalP50 ?? '—'}ms / P95 ${approvalP95 ?? '—'}ms（样本 ${count(approvalSamples.length, N)}） |`)
lines.push(`| 教学提示后的有效修补率 | ${supervisor?.totals?.teachingHints ? ratio(supervisor.totals.teachingHints.saved ?? 0, supervisor.totals.teachingHints.runs ?? 0) : '— (0/0)'} | 提示后保存脚本 / 注入教学提示的运行（产品内监督器） |`)
lines.push('')
lines.push('### 分母与拆分说明')
lines.push('')
lines.push(`- 执行前主动取消（不计入 N）：${preCancels.length} 个目标${preCancels.length ? `（${preCancels.map(goal => goal.key.slice(0, 8)).join(', ')}）` : ''}；停止类目标共 ${summaries.filter(goal => goal.records.every(row => row.outcome === 'stopped')).length} 个，仅 toolCount=0 且无模型/教师/直达记录者计入执行前取消。`)
lines.push(`- 技能覆盖拆分（可重叠）：教师卡命中 ${count(teacherCovered, N)}；零生成直达 ${count(directZeroGen, N)}；确定性影子预测绑定 ${count(shadowBound, N)}；并集 ${count(covered, N)}。`)
lines.push(`- 遥测影子记录：wouldBind ${skillStats.telemetryShadow.wouldBind} / 独立通过 ${skillStats.telemetryShadow.pass} / 失败 ${skillStats.telemetryShadow.fail} / 未知 ${skillStats.telemetryShadow.unknown} / 误绑定 ${skillStats.telemetryShadow.mismatch}（共 ${skillStats.telemetryShadow.runs} 条）。`)
lines.push(`- 写/控制独立验收：${wcVerified}/${wcGoals.length} 通过，失败 ${wcFailed}/${wcGoals.length}；仅按 learning.action 标注的写/控制目标统计（${wcGoals.length}/${N} 个目标有标注），未标注动作的目标不混入分母。`)
lines.push(`- 一次教学复用（教师卡）：有后续遥测请求的教师卡 ${reuse.teacher.observed}/${reuse.teacher.total}，其中首次后续请求本地独立成功 ${reuse.teacher.success}/${reuse.teacher.observed}；无后续观测 ${reuse.teacher.noFollowup}（${reuse.teacher.unobservedLessons.slice(0, 4).join('；') || '—'}）。声明式契约 firstReuse：观测 ${reuse.declarative.observed}/${reuse.declarative.total}，成功 ${reuse.declarative.success}，失败 ${reuse.declarative.failed}，尚无后续 ${reuse.declarative.pending}。`)
lines.push('')
const compareDays = Number(args['compare-days'] || 7)
if (Number.isFinite(compareDays) && compareDays > 0) {
  const runTimes = runs.map(row => Date.parse(row.at)).filter(Number.isFinite)
  if (runTimes.length) {
    const anchor = Math.max(...runTimes)
    const dayMs = 86_400_000
    const currentStart = anchor - compareDays * dayMs
    const previousStart = anchor - 2 * compareDays * dayMs
    const current = computeCore(rowsInRange(rows, currentStart, anchor))
    const previous = computeCore(rowsInRange(rows, previousStart, currentStart))
    const deltaPP = (a, b) => (a === null || b === null ? '—' : `${a - b >= 0 ? '+' : ''}${((a - b) * 100).toFixed(1)}pp`)
    const rateOf = (num, den) => (den > 0 ? num / den : null)
    const deltaMs = (a, b) => (a === null || b === null ? '—' : `${a - b >= 0 ? '+' : ''}${a - b}ms`)
    lines.push(`### 周环比：最近 ${compareDays} 天 vs 前 ${compareDays} 天（以最新遥测时间 ${new Date(anchor).toISOString()} 为锚点）`)
    lines.push('')
    lines.push('| 指标 | 前窗口 | 近窗口 | 变化 |')
    lines.push('| --- | --- | --- | --- |')
    lines.push(`| 评估分母 N | ${previous.N}（原始 ${previous.allGoals}，取消 ${previous.preCancels}） | ${current.N}（原始 ${current.allGoals}，取消 ${current.preCancels}） | ${current.N - previous.N} |`)
    lines.push(`| 端到端成功率 | ${ratio(previous.success, previous.N)} | ${ratio(current.success, current.N)} | ${deltaPP(rateOf(current.success, current.N), rateOf(previous.success, previous.N))} |`)
    lines.push(`| 零生成完成率 | ${ratio(previous.zeroGeneration, previous.N)} | ${ratio(current.zeroGeneration, current.N)} | ${deltaPP(rateOf(current.zeroGeneration, current.N), rateOf(previous.zeroGeneration, previous.N))} |`)
    lines.push(`| 本地独立完成率 | ${ratio(previous.localIndependent, previous.N)} | ${ratio(current.localIndependent, current.N)} | ${deltaPP(rateOf(current.localIndependent, current.N), rateOf(previous.localIndependent, previous.N))} |`)
    lines.push(`| 远端介入率 | ${ratio(previous.remote, previous.N)} | ${ratio(current.remote, current.N)} | ${deltaPP(rateOf(current.remote, current.N), rateOf(previous.remote, previous.N))} |`)
    lines.push(`| 技能覆盖率 | ${ratio(previous.covered, previous.N)} | ${ratio(current.covered, current.N)} | ${deltaPP(rateOf(current.covered, current.N), rateOf(previous.covered, previous.N))} |`)
    lines.push(`| 写/控制独立验收失败率 | ${ratio(previous.wcFailed, previous.wcTotal)} | ${ratio(current.wcFailed, current.wcTotal)} | ${deltaPP(rateOf(current.wcFailed, current.wcTotal), rateOf(previous.wcFailed, previous.wcTotal))} |`)
    lines.push(`| 活跃耗时 P50 / P95 | P50 ${previous.activeP50 ?? '—'}ms / P95 ${previous.activeP95 ?? '—'}ms（样本 ${previous.activeSamples}/${previous.N}） | P50 ${current.activeP50 ?? '—'}ms / P95 ${current.activeP95 ?? '—'}ms（样本 ${current.activeSamples}/${current.N}） | P50 ${deltaMs(current.activeP50, previous.activeP50)} / P95 ${deltaMs(current.activeP95, previous.activeP95)} |`)
    lines.push('')
    lines.push('> 样本提示：任一窗口 N < 10 时仅如实列示分子/分母，不据此判断趋势；需累积自然任务后再对比。')
    lines.push('')
  }
}
const daily = dailySummaries(filteredRows)
if (daily.length) {
  lines.push('### 按自然日趋势（本地 UTC+8 日期，最近 14 个有运行的自然日；每个比例附分子/分母）')
  lines.push('')
  lines.push('| 日期 | N（原始/取消） | 端到端成功 | 零生成完成 | 本地独立 | 远端介入 | 技能覆盖 | 写/控制失败 | 活跃耗时 P50 / P95 |')
  lines.push('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
  for (const day of daily) {
    lines.push(`| ${day.day} | ${day.N}（${day.allGoals}/${day.preCancels}） | ${ratio(day.success, day.N)} | ${ratio(day.zeroGeneration, day.N)} | ${ratio(day.localIndependent, day.N)} | ${ratio(day.remote, day.N)} | ${ratio(day.covered, day.N)} | ${ratio(day.wcFailed, day.wcTotal)} | P50 ${day.activeP50 ?? '—'}ms / P95 ${day.activeP95 ?? '—'}ms（样本 ${day.activeSamples}/${day.N}） |`)
  }
  lines.push('')
}
lines.push('## 二、产品内监督器当前窗口（与全量遥测口径分开列示）')
lines.push('')
lines.push(...formatSupervisorWindow(supervisor, snapshot))
lines.push('')
lines.push('## 三、技能生命周期与版本回退观察（冻结观察期重点信号）')
lines.push('')
const lifecycle = summarizeSkillLifecycle(snapshot, supervisor)
const driftGuard = summarizeDriftGuard(supervisor)
const rollbackGuard = supervisor?.rollbackGuard ?? null
const autoInstallFrozen = Boolean(supervisor?.autoInstallFrozen?.version)
lines.push(`- 声明式契约：共 ${lifecycle.declarative.total} 条（ready ${lifecycle.declarative.stages.ready} / shadow ${lifecycle.declarative.stages.shadow} / paused ${lifecycle.declarative.stages.paused}）；迁移副本 ${lifecycle.declarative.transfer}；验证器版本过期 ${lifecycle.declarative.verifierStale}`)
lines.push(`- 声明式自动晋级（ready，${lifecycle.declarative.readyItems.length} 条）：${lifecycle.declarative.readyItems.length ? lifecycle.declarative.readyItems.slice(0, 8).map(formatDeclarativeBrief).join('；') : '无'}`)
lines.push(`- 声明式失败暂停（paused，${lifecycle.declarative.pausedItems.length} 条）：${lifecycle.declarative.pausedItems.length ? lifecycle.declarative.pausedItems.slice(0, 8).map(formatDeclarativeBrief).join('；') : '无'}`)
lines.push(`- 确定性影子技能：共 ${lifecycle.deterministic.total} 个（ready ${lifecycle.deterministic.stages.ready} / shadow ${lifecycle.deterministic.stages.shadow} / paused ${lifecycle.deterministic.stages.paused}）${lifecycle.deterministic.readyIds.length ? `；已就绪：${lifecycle.deterministic.readyIds.join(', ')}` : ''}${lifecycle.deterministic.pausedIds.length ? `；已暂停：${lifecycle.deterministic.pausedIds.join(', ')}` : ''}`)
lines.push(`- 教师示范卡：共 ${lifecycle.teacherLessons.total} 条（遥测首次后续复用 ${reuse.teacher.success}/${reuse.teacher.observed}，无后续观测 ${reuse.teacher.noFollowup}）`)
lines.push(`- 版本漂移守护：${driftGuard.status}${driftGuard.activeVersion ? `（活动 ${driftGuard.activeVersion} / 基线 ${driftGuard.previousVersion ?? '—'}；活动 ${driftGuard.activeRuns} 条）` : ''}${driftGuard.triggers?.length ? `；触发 ${driftGuard.triggers.join('/')}` : ''}`)
lines.push(`- 最近自动回退：${rollbackGuard ? `${rollbackGuard.version} → ${rollbackGuard.toVersion ?? '—'}（${rollbackGuard.status}，${rollbackGuard.at}）` : '无记录'}；自动晋级冻结：${autoInstallFrozen ? `是（起因 ${supervisor.autoInstallFrozen.version}）` : '否'}`)
const versionRows = Object.entries(supervisor?.totals?.versions ?? {})
  .sort((a, b) => (b[1]?.runs ?? 0) - (a[1]?.runs ?? 0))
  .slice(0, 4)
  .map(([version, counts]) => `${version} ${counts.verified ?? 0}/${counts.runs ?? 0}`)
if (versionRows.length) lines.push(`- 监督器窗口按版本（通过/运行）：${versionRows.join('；')}`)
lines.push('')
lines.push('## 四、训练与发布状态')
lines.push('')
lines.push('- 训练池/发布状态请结合诊断页 JEV 区块（生效版本、真实留出评估、动作分层、应用隔离探针、最近安装阻断原因、训练池样本数与上次跳过原因）。')
lines.push('- 本报表只读遥测与产品状态，不修改任何技能、版本或审批策略。')
lines.push('')

const output = lines.join('\n')
if (typeof args.out === 'string') {
  const outPath = path.resolve(args.out)
  fs.mkdirSync(path.dirname(outPath), { recursive: true })
  fs.writeFileSync(outPath, output, 'utf8')
  console.log(`wrote ${outPath}`)
} else {
  process.stdout.write(output)
}
