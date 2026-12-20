/**
 * 确定性技能契约（P1 影子阶段）。
 *
 * 2026-12-20 架构优化方案：把已验证的「教师卡 + 命令」升级为可独立校验的技能契约——
 * 技能声明适用范围、命令、风险与后置条件，由独立验证器只依据命令回执原文判定目标是否达成，
 * 不采信脚本自述成功。当前阶段只做**影子比对**：只记录「本可直达、会省去生成会话」与独立校验结果，
 * 不改变现有执行/审批/验收路径；先以计算器读数为试点，统计可省去生成比例与误绑定/证据缺口数。
 */

import { decide, type DecisionRisk, type DecisionSuggestion } from './islandDecision'
import { isKnowledgeQuestion } from './islandDispatchRules'
import { inferWindowCliIntent, isWindowCliControlInstruction } from './windowCliCatalog'

export type DeterministicSkillRisk = 'read' | 'control' | 'write'

export interface SkillVerifyResult {
  status: 'pass' | 'fail' | 'unknown'
  value?: string
  reason?: string
}

export interface SkillVerifyContext {
  /** 用户原始指令：仅用于核对显式槽位（如写入文本必须与回执正文一致），不参与取数。 */
  instruction: string
  /** 此前成功的 window_cli 观测回执（如写前 inspect），供追加等需要前后比对的验证器取证。 */
  observations?: string[]
  /** 写/控制声明式契约的前后独立观测（通用 inspect 原始树）；缺省时对应验证器报 unknown。 */
  preState?: string
  postState?: string
}

export interface DeterministicSkill {
  id: string
  version: number
  appId: string
  adapter: string
  command: string
  risk: DeterministicSkillRisk
  requires: string[]
  expected: string
  /** 指令适用范围判定：影子绑定前必须命中，避免仅凭命令名把不同意图算成可直达。 */
  matches: (instruction: string) => boolean
  /** 独立验证器：依据命令回执原文验证后置条件；确需槽位比对的技能读取 context.instruction。 */
  verify: (receipt: string, context?: SkillVerifyContext) => SkillVerifyResult
}

export interface SkillShadowRecord {
  skillId: string
  skillVersion: number
  command: string
  /** 技能风险等级（用于方案 §7 错误验收率按风险分层抽查）。 */
  risk: DeterministicSkillRisk
  /** 若开启确定性直达，本任务是否会绑定该技能。 */
  wouldBind: boolean
  /** 绑定成功即意味着可省去生成会话（仍走既有审批/执行/回执链）。 */
  wouldSkipGeneration: boolean
  /** 独立验证器对本次回执的判定。 */
  independentVerify: 'pass' | 'fail' | 'unknown'
  extractedValue?: string
  reason?: string
  /** 绑定会执行且独立验证明确失败（做错对象/动作）。 */
  bindingMismatch: boolean
  /** 绑定会执行且现有 verified 成立，但独立验证证据不足（未知）——需要补独立观测或验证器。 */
  evidenceGap: boolean
  /** P3 影子决策建议：decide(context, candidates) 的独立建议及与规则基线是否一致（只记录，不改变绑定）。 */
  decision?: DecisionSuggestion & { agreed: boolean }
  /** 影子预测会绑定但实际执行未执行该技能命令（预测未命中/被模型绕过，阻断晋级并计入未命中统计）。 */
  predictionMissed: boolean
}

/**
 * 执行前独立预测结果（冻结在 trace 上，不参考模型实际执行了哪条命令）。
 * 只包含技能契约元数据与决策理由，不保存用户原文。
 */
export interface SkillPrediction {
  skillId: string | null
  skillVersion: number | null
  command: string | null
  reason: string
  confidence: number
  abstain: boolean
  candidateIds: string[]
  decision: DecisionSuggestion
}

export interface ShadowObservation {
  id?: string
  text: string
  sample?: { tool: string; ok: boolean; windowCliCommand?: string }
}

export interface ShadowSkillInput {
  instruction: string
  appId?: string
  callLog: Array<{ tool: string; ok: boolean; windowCliCommand?: string }>
  observations: ShadowObservation[]
  verified: boolean
  /** JEV 动作/参数提示（只喂给影子决策接口作为参考，不改变执行路径）。 */
  actionHint?: DecisionRisk
  argsHint?: 'complete' | 'missing'
  /** 执行前冻结的预测；传入 null 表示本轮没有可用预测（不再回退到按已执行命令反推）。 */
  prediction?: SkillPrediction | null
}

const CALCULATOR_APP_ID = 'applicationframehost-3cc345eb'
const CHROME_APP_ID = 'chrome'
const NOTEPAD_APP_ID = 'notepad-type-last'
const ERROR_RECEIPT_RE = /未找到|没有找到|找不到|未识别|未定位|未能|缺少|失败|错误|异常|无法|ambiguous|not found|error/i
/** 通用 inspect 原始 UIA 树被截断的标记（cua-driver 部分树 / 引擎头尾省略）。 */
const RAW_TREE_TRUNCATED_RE = /PARTIAL TREE|\btruncated:\s*true|…（中间省略）…/i

/**
 * 计算器读数独立验证器：解析只读 inspect 回执，要求「唯一结果控件」且显示值格式明确。
 * 兼容专用脚本的紧凑首行（数量：1 个结果控件 … 显示为 X）与通用 inspect 的原始 UIA 行
 * （- [N] Text "显示为 X"）。出现错误提示、多个候选或根本没有显示字段时分别给出 fail/unknown。
 */
export function verifyCalculatorDisplayReceipt(receipt: string): SkillVerifyResult {
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  if (ERROR_RECEIPT_RE.test(text)) return { status: 'fail', reason: 'error-receipt' }
  const rawValues = [...text.matchAll(/^\s*-\s*\[\d+\]\s+Text\s+"显示为\s*([^"]+)"/gm)]
    .map(match => match[1].trim())
    .filter(Boolean)
  const compact = /【只读核验】[^\n]*窗口「[^」]+」[^\n]*数量：1\s*个结果控件[^\n]*显示为\s*([^\n；;]+)/.exec(text)
  if (compact && rawValues.length > 1) return { status: 'fail', reason: 'ambiguous-display' }
  const values = compact ? [compact[1].trim()] : rawValues
  const unique = [...new Set(values.filter(Boolean))]
  if (!unique.length) return { status: 'unknown', reason: 'missing-display' }
  if (unique.length > 1 || (!compact && rawValues.length !== 1)) {
    return { status: 'fail', reason: 'ambiguous-display' }
  }
  const value = unique[0]
  if (value.length > 40 || /[\r\n]/.test(value)) return { status: 'unknown', reason: 'invalid-display' }
  return { status: 'pass', value }
}

/**
 * 计算器清除按钮独立验证器（控制影子）：解析 `clear-calculator` 脚本回执
 * 「已点击「清除」；显示为 0；清除条目」——要求存在唯一「显示为 X」且 X 为 0，
 * 非 0/多候选判 fail，缺显示值记 unknown。与记事本清空全文（删除文档）语义/风险分开。
 */
export function verifyCalculatorClearReceipt(receipt: string): SkillVerifyResult {
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  if (ERROR_RECEIPT_RE.test(text)) return { status: 'fail', reason: 'error-receipt' }
  if (!/已点击「清除」/.test(text)) return { status: 'unknown', reason: 'missing-click-confirmation' }
  const values = [...new Set(
    [...text.matchAll(/显示为\s*(-?[0-9][0-9,.]*)/g)].map(match => match[1].trim()),
  )]
  if (!values.length) return { status: 'unknown', reason: 'missing-display' }
  if (values.length > 1) return { status: 'fail', reason: 'ambiguous-display' }
  if (!/^-?0(?:\.0+)?$/.test(values[0])) return { status: 'fail', reason: 'not-zero' }
  return { status: 'pass', value: values[0] }
}

/**
 * Chrome 标签页列表独立验证器（只读影子）：兼容两种 inspect 回执——
 * 专用脚本的紧凑格式「Chrome 标签页数量：N」+ 每行一个标题（标题行数必须等于 N 且 N≥1）；
 * 通用 inspect 的原始 UIA 树（`- [N] TabItem "标题"` 行，至少 1 个且标题非空）。
 * 紧凑回执数量与标题行不一致判 fail；原始树被截断/标题为空记 unknown；缺列表结构记 unknown，错误回执判 fail。
 */
export function verifyChromeTabListReceipt(receipt: string): SkillVerifyResult {
  const raw = String(receipt ?? '')
  if (!raw.trim()) return { status: 'unknown', reason: 'empty-receipt' }
  const match = /(?:^|\r?\n)Chrome 标签页数量：(\d+)(?:\r?\n([\s\S]*))?$/.exec(raw)
  if (match) {
    const declared = Number(match[1])
    const titles = (match[2] ?? '').split(/\r?\n/).map(line => line.trim()).filter(Boolean)
    if (!Number.isFinite(declared) || declared < 1) return { status: 'fail', reason: 'invalid-tab-count' }
    if (titles.length !== declared) return { status: 'fail', reason: 'tab-count-mismatch' }
    return { status: 'pass', value: `${declared} tabs: ${titles.slice(0, 3).join(' / ')}` }
  }
  // 通用 inspect 原始 UIA 树（引擎总是把 inspect 走通用树，不调用专用脚本）：解析 TabItem 行。
  const rawTitles = [...raw.matchAll(/^\s*-\s+(?:\[\d+\]\s+)?TabItem\s+"((?:[^"\\]|\\.)*)"/gm)]
    .map(item => item[1].replace(/\\"/g, '"').replace(/\\\\/g, '\\').trim())
  if (!rawTitles.length) {
    return ERROR_RECEIPT_RE.test(raw)
      ? { status: 'fail', reason: 'error-receipt' }
      : { status: 'unknown', reason: 'missing-tab-count-header' }
  }
  // 标题本身可能含「错误/无法访问」等字样，解析到 TabItem 后不再做全文错误词判定。
  if (RAW_TREE_TRUNCATED_RE.test(raw)) return { status: 'unknown', reason: 'raw-tree-truncated' }
  if (rawTitles.some(title => !title)) return { status: 'unknown', reason: 'empty-tab-title' }
  return { status: 'pass', value: `${rawTitles.length} tabs: ${rawTitles.slice(0, 3).join(' / ')}` }
}

/**
 * Chrome 下一个标签页独立验证器：只验证窗口 CLI 回执的契约结构——
 * 必须带「切换前：X；切换后：Y」前后读回，X/Y 非空且标题不同（同标题标签无法从标题证明选中位次变化，记 unknown）。
 * 注意：这是回执契约级验证，脚本自述成分仍存；影子阶段用于估计可省去生成的范围与误绑定。
 */
export function verifyChromeNextTabReceipt(receipt: string): SkillVerifyResult {
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  // 原生直连回执（带独立 UIA 位次）：数量前后一致、切换前位次 n 且切换后位次为下一个（末尾回绕到 1）。
  const compact = /【只读核验】Chrome 标签页数量：(\d+)；切换前：(\d+)\/(\d+)\s+(.+?)；切换后：(\d+)\/(\d+)\s+(.+)$/s.exec(text)
  if (compact) {
    const declared = Number(compact[1])
    const beforeIndex = Number(compact[2])
    const beforeTotal = Number(compact[3])
    const afterIndex = Number(compact[5])
    const afterTotal = Number(compact[6])
    if (declared < 2 || beforeTotal !== declared || afterTotal !== declared) {
      return { status: 'fail', reason: 'tab-count-mismatch' }
    }
    if (beforeIndex < 1 || beforeIndex > declared || afterIndex !== (beforeIndex % declared) + 1) {
      return { status: 'fail', reason: 'not-next-tab' }
    }
    return { status: 'pass', value: `${afterIndex}/${declared} ${compact[7]}`.slice(0, 80) }
  }
  if (ERROR_RECEIPT_RE.test(text)) return { status: 'fail', reason: 'error-receipt' }
  const before = /切换前：(.+?)；切换后：/.exec(text)?.[1]?.trim() ?? ''
  const afterRaw = /切换后：(.+)$/s.exec(text)?.[1]?.trim() ?? ''
  if (!before || !afterRaw) return { status: 'unknown', reason: 'missing-before-after' }
  if (before === afterRaw) return { status: 'unknown', reason: 'same-title-ambiguous' }
  return { status: 'pass', value: afterRaw.slice(0, 80) }
}

/**
 * Chrome 刷新标签页独立验证器：目前脚本回执只证明「已向激活标签页发送 Ctrl+R」并读回前后选中标题，
 * 刷新后标题不变可能正常，也缺少加载事件/文档代次等独立证据，因此按方案只报「已发出，结果未确认」。
 */
export function verifyChromeReloadReceipt(receipt: string): SkillVerifyResult {
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  if (ERROR_RECEIPT_RE.test(text)) return { status: 'fail', reason: 'error-receipt' }
  const sent = /已向当前激活标签页发送 Ctrl\+R/.test(text)
  const hasReadback = /刷新前：\s*\S/.test(text) && /刷新后：\s*\S/.test(text)
  if (!sent) return { status: 'unknown', reason: 'missing-send-confirmation' }
  if (!hasReadback) return { status: 'unknown', reason: 'missing-before-after-readback' }
  return { status: 'unknown', reason: 'reload-needs-load-evidence' }
}

/**
 * 解析记事本文档回执（只读/写入回读共用），兼容：
 * - 紧凑格式「记事本只读检查｜文档数量：1｜窗口标题：X」+「文档内容（N 字符）：\n正文」
 *   （声明字符数必须与实际一致，超长/可能被截断记 unknown）；
 * - 通用 inspect/input-text 原始 UIA 树中的唯一 `Document "文本编辑器" [value="正文" …]` 行
 *   （无 value 属性表示编辑区为空；树被截断/多文档控件/超长记 unknown）；
 * 错误回执判 fail。
 */
function parseNotepadDocumentReceipt(receipt: string): { status: SkillVerifyResult['status']; content?: string; reason?: string } {
  const raw = String(receipt ?? '')
  if (!raw.trim()) return { status: 'unknown', reason: 'empty-receipt' }
  if (/记事本只读检查｜文档数量：1｜窗口标题：/.test(raw)) {
    const match = /(?:^|\r?\n)文档内容（(\d+)\s*字符）：\r?\n([\s\S]*)$/.exec(raw)
    if (!match) return { status: 'unknown', reason: 'missing-document-content' }
    const declared = Number(match[1])
    const content = match[2]
    if (!Number.isFinite(declared)) return { status: 'unknown', reason: 'invalid-length' }
    if (declared !== content.length) {
      return declared > 5000
        ? { status: 'unknown', reason: 'content-too-long-or-clipped' }
        : { status: 'fail', reason: 'length-mismatch' }
    }
    if (content.length > 5000) return { status: 'unknown', reason: 'content-too-long' }
    return { status: 'pass', content }
  }
  // 通用 inspect/input-text 原始 UIA 树：要求存在 Window 行，并解析 Document 控件（正文在其 value 属性）。
  const rawTree = /(?:^|\r?\n)\s*-\s+Window\s+"/.test(raw)
  if (rawTree) {
    const docs = [...raw.matchAll(/^\s*-\s+(?:\[\d+\]\s+)?Document\s+"((?:[^"\\]|\\.)*)"(.*)$/gm)]
    if (!docs.length) {
      return ERROR_RECEIPT_RE.test(raw)
        ? { status: 'fail', reason: 'error-receipt' }
        : { status: 'unknown', reason: 'missing-document-control' }
    }
    if (docs.length > 1) return { status: 'unknown', reason: 'ambiguous-document' }
    if (RAW_TREE_TRUNCATED_RE.test(raw)) return { status: 'unknown', reason: 'raw-tree-truncated' }
    const valueMatch = /\bvalue="((?:[^"\\]|\\.)*)"/.exec(docs[0][2])
    const content = (valueMatch?.[1] ?? '').replace(/\\"/g, '"').replace(/\\\\/g, '\\')
    if (content.length > 5000) return { status: 'unknown', reason: 'content-too-long' }
    return { status: 'pass', content }
  }
  return ERROR_RECEIPT_RE.test(raw)
    ? { status: 'fail', reason: 'error-receipt' }
    : { status: 'unknown', reason: 'missing-notepad-header' }
}

/** 记事本只读文档独立验证器：解析正文并只抽取前缀进影子记录（不存整篇文档）。 */
export function verifyNotepadDocumentReceipt(receipt: string): SkillVerifyResult {
  const parsed = parseNotepadDocumentReceipt(receipt)
  if (parsed.status !== 'pass' || parsed.content === undefined) {
    return { status: parsed.status, ...(parsed.reason ? { reason: parsed.reason } : {}) }
  }
  const content = parsed.content
  return { status: 'pass', value: content.length > 80 ? `${content.slice(0, 80)}…` : content }
}

/**
 * 记事本清空文档独立验证器（写/控制影子）：解析专用脚本回执
 * 「窗口：X」+「Document 内容：（空）」。只有明确读到空文档才算通过；
 * 回执声明仍含文字/未作更改判 fail，缺 Document 行且带错误判 fail，其它记 unknown。
 */
export function verifyNotepadClearReceipt(receipt: string): SkillVerifyResult {
  const raw = String(receipt ?? '')
  if (!raw.trim()) return { status: 'unknown', reason: 'empty-receipt' }
  const line = raw.split(/\r?\n/).find(item => /Document\s*内容\s*[：:]/.test(item))
  if (!line) {
    return ERROR_RECEIPT_RE.test(raw)
      ? { status: 'fail', reason: 'error-receipt' }
      : { status: 'unknown', reason: 'missing-document-content' }
  }
  // 只判定正文行后的回执内容，避免窗口标题里含「未找到」等字样把合法空文档误判为失败。
  if (/清空未能核验|仍含文字|未作更改/.test(raw)) {
    return { status: 'fail', reason: 'clear-not-verified' }
  }
  const value = line.replace(/^.*Document\s*内容\s*[：:]\s*/, '').trim()
  if (value !== '（空）' && value !== '') return { status: 'fail', reason: 'document-not-empty' }
  return { status: 'pass', value: 'empty' }
}

/**
 * 记事本写入文本独立验证器（写影子）：解析写入后回读回执的文档正文，
 * 必须与指令显式槽位提取的文本逐字一致（规范化 CRLF）；缺少显式槽位记 unknown；
 * 正文不符判 fail（触发误绑定/暂停），回执错误或缺文档按解析结果判定；不保存正文原文。
 */
export function verifyNotepadWriteReceipt(receipt: string, context?: SkillVerifyContext): SkillVerifyResult {
  const expected = extractNotepadWriteText(context?.instruction ?? '')
  if (!expected) return { status: 'unknown', reason: 'missing-expected-text' }
  const parsed = parseNotepadDocumentReceipt(receipt)
  if (parsed.status !== 'pass' || parsed.content === undefined) {
    return { status: parsed.status, ...(parsed.reason ? { reason: parsed.reason } : {}) }
  }
  const normalize = (value: string) => value.replace(/\r\n/g, '\n')
  if (normalize(parsed.content) !== normalize(expected)) {
    return { status: 'fail', reason: 'content-mismatch' }
  }
  return { status: 'pass', value: `written ${parsed.content.length} chars` }
}

/**
 * 记事本末尾追加独立验证器（写影子）：必须证明「追加后正文 = 写前正文 + 显式追加文本」。
 * 两种证据：
 * - 原生直连紧凑回执「记事本追加检查｜…追加前（M 字符）/追加后（N 字符）」；
 * - 常规路径：此前 window_cli inspect 回执的写前正文 + 本次 input-text 回执的写后正文。
 * 缺写前证据记 unknown（不冒充通过）、正文不符判 fail；抽取成功时只记追加字符数，不存原文。
 */
export function verifyNotepadAppendReceipt(receipt: string, context?: SkillVerifyContext): SkillVerifyResult {
  const expected = extractNotepadAppendText(context?.instruction ?? '')
  if (!expected) return { status: 'unknown', reason: 'missing-expected-text' }
  const normalize = (value: string) => value.replace(/\r\n/g, '\n')
  const compact = /^记事本追加检查｜文档数量：1｜窗口标题：[^\r\n]*\r?\n追加前（(\d+) 字符）：\r?\n([\s\S]*?)\r?\n追加后（(\d+) 字符）：\r?\n([\s\S]*)$/.exec(String(receipt ?? ''))
  if (compact) {
    const before = compact[2]
    const after = compact[4]
    if (before.length !== Number(compact[1]) || after.length !== Number(compact[3])) {
      return { status: 'fail', reason: 'length-mismatch' }
    }
    if (normalize(after) !== normalize(before) + normalize(expected)) {
      return { status: 'fail', reason: 'append-content-mismatch' }
    }
    return { status: 'pass', value: `appended ${expected.length} chars` }
  }
  const parsed = parseNotepadDocumentReceipt(receipt)
  if (parsed.status !== 'pass' || parsed.content === undefined) {
    return { status: parsed.status, ...(parsed.reason ? { reason: parsed.reason } : {}) }
  }
  let before: string | undefined
  for (const observation of [...(context?.observations ?? [])].reverse()) {
    const parsedBefore = parseNotepadDocumentReceipt(observation)
    if (parsedBefore.status === 'pass' && parsedBefore.content !== undefined) {
      before = parsedBefore.content
      break
    }
  }
  if (before === undefined) return { status: 'unknown', reason: 'missing-before-content' }
  if (normalize(parsed.content) !== normalize(before) + normalize(expected)) {
    return { status: 'fail', reason: 'append-content-mismatch' }
  }
  return { status: 'pass', value: `appended ${expected.length} chars` }
}

/**
 * Chrome 新建标签页独立验证器：脚本自述回执（「已在 Chrome 中发送 Ctrl+T」）没有新建前后
 * TabItem 数量/选中读回，按方案报 unknown；原生直连回执带独立 UIA 读取的「标签页数量：N→N+1」
 * 与选中标签页时才视为有状态变化证据并通过。
 */
export function verifyChromeNewTabReceipt(receipt: string): SkillVerifyResult {
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  const counts = /【只读核验】Chrome 标签页数量：(\d+)→(\d+)(?:；新选中：\d+\/\d+\s+(.+))?$/s.exec(text)
  if (counts) {
    const before = Number(counts[1])
    const after = Number(counts[2])
    if (!Number.isFinite(before) || !Number.isFinite(after) || after !== before + 1 || after < 2) {
      return { status: 'fail', reason: 'tab-count-not-incremented' }
    }
    const selected = counts[3]?.trim() ?? ''
    return { status: 'pass', value: (selected ? `${before}→${after} ${selected}` : `${before}→${after}`).slice(0, 80) }
  }
  if (ERROR_RECEIPT_RE.test(text)) return { status: 'fail', reason: 'error-receipt' }
  if (/已在 Chrome 中发送 Ctrl\+T|已向 Chrome 窗口发送 Ctrl\+T/.test(text)) {
    return { status: 'unknown', reason: 'new-tab-needs-tab-count-evidence' }
  }
  return { status: 'unknown', reason: 'missing-send-confirmation' }
}

// 计算器读数：只匹配显示/读数语义；排除历史/记录/按钮数量/内存等非显示值问题（避免零生成误答）。
/**
 * 原始读数/列表不足以完成的加工类请求（翻译、总结、改写、换算等）：
 * 只读技能与只读教师直达只能返回原始窗口状态，不能截胡需要模型再加工的指令。
 */
const READ_TRANSFORM_RE = /翻译|总结|概括|汇总|提炼|改写|润色|校对|解读|转写|转换|换算|整理成|归类|分类|意思|含义|错别字|语法|拼写|乘以|除以|加上|减去|求和|算一下|算算|计算一下|翻倍|一半|百分比|四舍五入|取整|开方|平方|(?:加|减|乘|除)\s*\d/
const CALCULATOR_READ_INTENT_RE = /(?:显示|读数|数值|数字|结果|当前值|现在(?:是)?多少|是多少|多少(?:了)?[？?。!！]*$)/u
const CALCULATOR_READ_EXCLUDE_RE = /历史|记录|条目|内存|存储|按钮|按键|功能|模式|主题|语言|版本|时间|日期|汇率|单位|字体|字号|窗口(?:是否|有没有)?(?:标题|大小|位置|坐标|尺寸|分辨率|句柄|进程|置顶|最大化|最小化|激活|前台)|标题栏|菜单|快捷键|设置/
const CALCULATOR_CLEAR_RE = /清空|清除|清掉|擦掉|擦除|抹掉|抹除|删掉|删除|重置|清零/
const CALCULATOR_CLEAR_NEGATION_RE = /(?:不要|别|不用|禁止|勿)[^，。；,;.\n]*(?:清空|清除|清掉|擦掉|擦除|抹掉|抹除|删掉|删除|重置|清零)/
const CALCULATOR_CLEAR_EXCLUDE_RE = /记录|历史|条目|记忆|最近文件|设置|快捷键|恢复|撤销|找回/
const NOTEPAD_RE = /记事本|notepad/i
const NOTEPAD_READ_INTENT_RE = /(?:写了什么|写的什么|写的是什么|写了哪些|有哪些内容|现在写|当前写|显示|内容|文字|文本|是什么)/u
const NOTEPAD_READ_EXCLUDE_RE = /字体|字号|颜色|主题|背景|保存|路径|文件名|行号|缩放|状态栏|菜单|快捷键|版本|日期|时间|编码|换行|设置|搜索|替换|窗口(?:是否|有没有)?(?:标题|大小|位置|坐标|尺寸|分辨率|句柄|进程|置顶|最大化|最小化|激活|前台)|标题栏/
const CHROME_TAB_STRICT_RE = /标签页|标签|tab/i
const CHROME_NEXT_TAB_RE = /(?:下一个|下个|后一个|切换到下一|切到下一|next)/i
const CHROME_RELOAD_RE = /(?:刷新|重新加载|重新载入|reload)/i
const CHROME_RELOAD_EXCLUDE_RE = /刷新率|刷新频率|设置|配置|缓存|扩展|插件|书签|历史|下载|更新|版本|按钮|快捷键|菜单/
// 标签相关控制/读取排除设置、历史、扩展等非标签页操作语境（避免误绑）。
const CHROME_TAB_EXCLUDE_RE = /历史|设置|配置|书签|扩展|插件|下载|版本|内存|刷新率|刷新频率|缓存|快捷键|菜单/
const CHROME_NEW_TAB_RE = /(?:新建|新开|新加|打开|创建|增加|添加)(?:一个|个)?(?:新的?)?(?:标签页|标签|tab)|new\s*-?\s*tab/i

function matchesCalculatorRead(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text)) return false
  if (READ_TRANSFORM_RE.test(text)) return false
  if (isWindowCliControlInstruction(text) || inferWindowCliIntent(text) === 'write') return false
  if (CALCULATOR_READ_EXCLUDE_RE.test(text)) return false
  return CALCULATOR_READ_INTENT_RE.test(text)
}

/** 计算器清除：与只读读数分开语义（control），否定/知识问法/清除历史条目不匹配。 */
function matchesCalculatorClear(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text)) return false
  if (CALCULATOR_CLEAR_NEGATION_RE.test(text)) return false
  if (CALCULATOR_CLEAR_EXCLUDE_RE.test(text)) return false
  return CALCULATOR_CLEAR_RE.test(text)
}

const CHROME_INSPECT_INTENT_RE = /(?:几个|哪些|多少|数量|列表|标题|当前|现在|全部|所有|有哪些|有什么)/u

/** Chrome 只读标签页列表：只认标签页/tab 语义（页面/网页上的其他统计问题不绑定），排除知识问法/控制指令。 */
function matchesChromeInspectTabs(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text) || READ_TRANSFORM_RE.test(text) || CHROME_TAB_EXCLUDE_RE.test(text)) return false
  if (isWindowCliControlInstruction(text) || inferWindowCliIntent(text) === 'write') return false
  return CHROME_TAB_STRICT_RE.test(text) && CHROME_INSPECT_INTENT_RE.test(text)
}

function matchesChromeNextTab(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text) || READ_TRANSFORM_RE.test(text) || CHROME_TAB_EXCLUDE_RE.test(text)) return false
  return CHROME_NEXT_TAB_RE.test(text) && CHROME_TAB_STRICT_RE.test(text)
}

function matchesChromeReload(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text) || READ_TRANSFORM_RE.test(text)) return false
  if (CHROME_RELOAD_EXCLUDE_RE.test(text)) return false
  return CHROME_RELOAD_RE.test(text)
}

function matchesChromeNewTab(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text) || READ_TRANSFORM_RE.test(text) || CHROME_TAB_EXCLUDE_RE.test(text)) return false
  if (CHROME_NEXT_TAB_RE.test(text) && CHROME_TAB_STRICT_RE.test(text)) return false
  return CHROME_NEW_TAB_RE.test(text)
}

const NOTEPAD_CLEAR_RE = /清空|清除|清掉|删掉|擦掉|擦除|抹掉|抹除/
const NOTEPAD_CLEAR_NEGATION_RE = /(?:不要|别|不用|禁止|勿)[^，。；,;.\n]*(?:清空|清除|清掉|删掉|擦掉|擦除|抹掉|抹除)/
const NOTEPAD_CLEAR_EXCLUDE_RE = /记录|历史|最近文件|设置|菜单|快捷键|字体|恢复|撤销|找回|追加|末尾|最后|添加|加上|补上/

function matchesNotepadRead(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || !NOTEPAD_RE.test(text) || isKnowledgeQuestion(text)) return false
  if (READ_TRANSFORM_RE.test(text)) return false
  if (isWindowCliControlInstruction(text) || inferWindowCliIntent(text) === 'write') return false
  // 未否定的清理动词属于写技能语义，避免“记事本内容删掉”同时命中读数与清空。
  if (NOTEPAD_CLEAR_RE.test(text) && !NOTEPAD_CLEAR_NEGATION_RE.test(text)) return false
  if (NOTEPAD_READ_EXCLUDE_RE.test(text)) return false
  return NOTEPAD_READ_INTENT_RE.test(text)
}

/** 记事本清空文档：与只读技能分开语义和风险（write），否定/知识问法/记录清理不匹配。 */
function matchesNotepadClear(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || !NOTEPAD_RE.test(text) || isKnowledgeQuestion(text)) return false
  if (READ_TRANSFORM_RE.test(text) || NOTEPAD_CLEAR_NEGATION_RE.test(text)) return false
  if (NOTEPAD_CLEAR_EXCLUDE_RE.test(text)) return false
  return NOTEPAD_CLEAR_RE.test(text)
}

const NOTEPAD_WRITE_VERB = '(?:写上|写下|写入|写|输入|打入|改成|改为|替换为|替换成|覆盖为|覆盖成|设为|设置为)'
// 只接受显式槽位：引号内文本，或动词后的冒号正文；未给正文（如「写了什么」）不绑定。
const NOTEPAD_WRITE_QUOTED_RE = new RegExp(
  `${NOTEPAD_WRITE_VERB}\\s*(?:一段)?(?:文字|内容|文本)?\\s*[：:]?\\s*[「『“"']([^」』”"']+)[」』”"']`,
)
const NOTEPAD_WRITE_COLON_RE = new RegExp(
  `${NOTEPAD_WRITE_VERB}\\s*(?:一段)?(?:文字|内容|文本)?\\s*[：:]\\s*([^\\r\\n]+?)\\s*$`,
)
// 追加/恢复/设置类语义不属于「替换写入」：要求显式开头替换，避免误覆盖原文档。
const NOTEPAD_WRITE_EXCLUDE_RE = /追加|添加|加上|补上|末尾|结尾|最后|后面|恢复|撤销|历史|记录|最近文件|设置|字体|字号|颜色|主题|保存|路径|快捷键|菜单|发送|发给|转发|分享|复制|粘贴|打印|导出|上传|打开|启动|运行|浏览器|邮件|微信|QQ/i
const NOTEPAD_WRITE_NEGATION_RE = /(?:不要|别|不用|禁止|勿)[^，。；,;.\n]*(?:写上|写下|写入|写|输入|打入|改成|改为|替换为|替换成|覆盖为|覆盖成|设为|设置为)/

/**
 * 提取记事本显式写入文本槽位（仅引号内或冒号后正文）：
 * 未给正文、追加/末尾语义、控制指令（清空等）、知识问法一律返回 undefined，避免误写。
 */
export function extractNotepadWriteText(instruction: string): string | undefined {
  const text = (instruction ?? '').trim()
  if (!text || !NOTEPAD_RE.test(text) || isKnowledgeQuestion(text)) return undefined
  // 排除判定只看命令部分（去掉引号内/冒号后的正文），避免用户要写入的文本本身含「记录/清空」被误杀。
  const commandOnly = text
    .replace(/[「『“"']([^」』”"']+)[」』”"']/g, ' ')
    .replace(/[：:]\s*[^\r\n]+$/, ' ')
  if (NOTEPAD_WRITE_NEGATION_RE.test(commandOnly)) return undefined
  if (isWindowCliControlInstruction(commandOnly)) return undefined
  if (NOTEPAD_CLEAR_RE.test(commandOnly) && !NOTEPAD_CLEAR_NEGATION_RE.test(commandOnly)) return undefined
  if (NOTEPAD_WRITE_EXCLUDE_RE.test(commandOnly)) return undefined
  const quoted = NOTEPAD_WRITE_QUOTED_RE.exec(text)?.[1]?.trim()
  const colon = quoted ? undefined : NOTEPAD_WRITE_COLON_RE.exec(text)?.[1]?.trim()
  const payload = quoted || colon
  if (!payload || /<[A-Za-z_][\w]*>/.test(payload)) return undefined
  if (payload.length > 2000) return undefined
  return payload
}

/** 记事本替换写入：仅在指令给出显式文本槽位且非追加/清空语义时绑定。 */
function matchesNotepadWrite(instruction: string): boolean {
  return Boolean(extractNotepadWriteText(instruction))
}

const NOTEPAD_APPEND_RE = /追加|末尾(?:添加|加上|写入|写|加)|最后(?:添加|加上|写入|写)|结尾(?:添加|加上|写入|写)/
const NOTEPAD_APPEND_NEGATION_RE = /(?:不要|别|不用|禁止|勿)[^，。；,;.\n]*(?:追加|末尾|最后|结尾|添加|加上)/

/**
 * 记事本末尾追加语义：现有 window-cli `input-text` 是整文档替换不是追加，
 * 这类任务不能套用替换写技能/教师程序，也不能被通用只读 inspect 课程误答；
 * 需要先只读原文再整体写回（或走远端教学），避免只写新增文本覆盖原文档。
 */
export function isNotepadAppendInstruction(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || !NOTEPAD_RE.test(text) || isKnowledgeQuestion(text)) return false
  if (NOTEPAD_APPEND_NEGATION_RE.test(text)) return false
  return NOTEPAD_APPEND_RE.test(text)
}

/** 窗口进程是否记事本（追加安全路由/教师课程跳过共用判定，纯函数可单测）。 */
export function isNotepadAppProcesses(processes: readonly string[] | undefined): boolean {
  return Boolean(processes?.some(proc => /^notepad(?:\.exe)?$/i.test(proc)))
}

/** 记事本追加任务（指令追加语义 + 目标进程为记事本）：未就绪时走远端安全路径，禁止套用替换写课程。 */
export function isNotepadAppendForApp(instruction: string, processes: readonly string[] | undefined): boolean {
  return isNotepadAppendInstruction(instruction) && isNotepadAppProcesses(processes)
}

/** 提取记事本追加的显式文本槽位（引号内/冒号后/唯一引号），缺槽位/占位符/超长返回 undefined。 */
export function extractNotepadAppendText(instruction: string): string | undefined {
  if (!isNotepadAppendInstruction(instruction)) return undefined
  const text = instruction.trim()
  const collect = (value: string | undefined) => {
    const payload = value?.trim()
    if (!payload || /<[A-Za-z_][\w]*>/.test(payload) || payload.length > 2000) return undefined
    return payload
  }
  const verbQuoted = /(?:追加|添加|加上|补上)\s*(?:一段|一些)?(?:文字|内容|文本)?\s*[：:]?\s*[「『“"']([^」』”"']+)[」』”"']/.exec(text)?.[1]
  const fromVerb = collect(verbQuoted)
  if (fromVerb) return fromVerb
  const quoted = [...text.matchAll(/[「『“"']([^」』”"']+)[」』”"']/g)].map(item => item[1])
  if (quoted.length === 1) {
    const single = collect(quoted[0])
    if (single) return single
  }
  const colon = /(?:追加|添加|加上|补上)\s*(?:一段|一些)?(?:文字|内容|文本)?\s*[：:]\s*([^\r\n]+?)\s*$/.exec(text)?.[1]
  return collect(colon)
}

/** 追加技能绑定：必须在追加语义之外提取到显式文本槽位；缺槽位不绑定（避免空跑直达）。 */
function matchesNotepadAppend(instruction: string): boolean {
  return isNotepadAppendInstruction(instruction) && Boolean(extractNotepadAppendText(instruction))
}

const DIRECT_LESSON_READ_EXCLUDE_RE = /历史|内存|缓存|版本|快捷键|字体|字号|主题|颜色|编码|路径|行号|按钮|按键|扩展|插件|书签|下载|刷新率|刷新频率|恢复|撤销|找回|占用|磁盘|网址|URL|地址栏|页面(?:标题|内容|正文)|网页(?:标题|内容|正文)|窗口(?:是否|有没有)?(?:标题|大小|位置|坐标|尺寸|分辨率|句柄|进程|置顶|最大化|最小化|激活|前台)|标题栏|字数|字符数|多少字|几行|行数|段落数|设置(?:里|中|内|页|菜单|面板|选项)|配置(?:里|中|内|页|菜单|面板|选项)|浏览记录|访问记录|搜索记录|最近文件/

/**
 * 只读直达的外发/多动作排除：指令含复制、粘贴、转发、发送、打印、导出、上传、保存等副作用动作，
 * 或命令式打开/启动/运行其他应用时，目标已不只是「读当前窗口内容」；宽松匹配的只读教师卡
 * 若提前命中会漏掉用户真正要求的动作（例如「把记事本里的内容复制到微信」只回了记事本内容）。
 * 「打开了…」等完成态描述不触发，避免误杀「看看 Chrome 当前打开了哪些标签页」这类只读任务。
 */
const DIRECT_LESSON_READ_MUTATION_RE = /复制|剪切|粘贴|转发|分享|打印|导出|上传|发送|发给|另存|保存|移动(?:到|至|给|进)|重命名|压缩|解压|删除|修改|更改|改成|改为|替换|输入(?!框)|填写|提交|发布|回复|撤回|添加|增加|新建|创建|(?:^|[，,。；;：:\s])(?:(?:请|帮我|麻烦|给我|帮忙)\s*)*(?:打开|启动|运行|关闭|关掉|退出)/

/**
 * 教师卡只读零生成直连的指令护栏：
 * 宽松匹配的只读教师卡只应处理「看窗口/读内容」类任务，排除应用元信息、设置、历史记录、恢复等问题，
 * 以及带副作用/外发的多动作指令，避免只读课程提前截胡真实动作。
 */
export function isDirectLessonReadInstruction(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text || isKnowledgeQuestion(text)) return false
  if (isNotepadAppendInstruction(text)) return false
  if (READ_TRANSFORM_RE.test(text)) return false
  if (DIRECT_LESSON_READ_EXCLUDE_RE.test(text)) return false
  if (DIRECT_LESSON_READ_MUTATION_RE.test(text)) return false
  return true
}

export const CALCULATOR_READ_SKILL: DeterministicSkill = {
  id: 'calculator.read-current-value',
  version: 1,
  appId: CALCULATOR_APP_ID,
  adapter: 'uia-calculator-display-v1',
  command: 'inspect',
  risk: 'read',
  requires: ['uniqueDisplayControl', 'readableDisplayValue'],
  expected: 'singleDisplayValue',
  matches: matchesCalculatorRead,
  verify: verifyCalculatorDisplayReceipt,
}

export const CHROME_NEXT_TAB_SKILL: DeterministicSkill = {
  id: 'chrome.next-tab',
  version: 1,
  appId: CHROME_APP_ID,
  adapter: 'chrome-tabs-v1',
  command: 'next-tab',
  risk: 'control',
  requires: ['foregroundTarget', 'stableTabOrder', 'uniqueSelectedTab', 'tabCountAtLeastTwo'],
  expected: 'selectedChangedToNextTab',
  matches: matchesChromeNextTab,
  verify: verifyChromeNextTabReceipt,
}

export const CHROME_RELOAD_SKILL: DeterministicSkill = {
  id: 'chrome.reload-tab',
  version: 1,
  appId: CHROME_APP_ID,
  adapter: 'chrome-tabs-v1',
  command: 'reload-tab',
  risk: 'control',
  requires: ['foregroundTarget', 'uniqueSelectedTab', 'loadEvidence'],
  expected: 'pageReloadedWithLoadEvidence',
  matches: matchesChromeReload,
  verify: verifyChromeReloadReceipt,
}

export const NOTEPAD_READ_SKILL: DeterministicSkill = {
  id: 'notepad.read-document',
  version: 1,
  appId: NOTEPAD_APP_ID,
  adapter: 'notepad-document-v1',
  command: 'inspect',
  risk: 'read',
  requires: ['uniqueDocumentControl', 'readableDocumentValue', 'consistentContentLength'],
  expected: 'singleDocumentContent',
  matches: matchesNotepadRead,
  verify: verifyNotepadDocumentReceipt,
}

export const NOTEPAD_CLEAR_SKILL: DeterministicSkill = {
  id: 'notepad.clear-document',
  version: 1,
  appId: NOTEPAD_APP_ID,
  adapter: 'notepad-document-v1',
  command: 'clear-document',
  risk: 'write',
  requires: ['uniqueDocumentControl', 'editableDocumentValue', 'postClearReadback'],
  expected: 'documentEmptiedWithReadback',
  matches: matchesNotepadClear,
  verify: verifyNotepadClearReceipt,
}

export const NOTEPAD_WRITE_SKILL: DeterministicSkill = {
  id: 'notepad.write-text',
  version: 1,
  appId: NOTEPAD_APP_ID,
  adapter: 'notepad-document-v1',
  command: 'input-text',
  risk: 'write',
  requires: ['uniqueDocumentControl', 'editableDocumentValue', 'explicitTextSlot', 'postWriteReadback'],
  expected: 'documentValueEqualsExplicitText',
  matches: matchesNotepadWrite,
  verify: verifyNotepadWriteReceipt,
}

export const NOTEPAD_APPEND_SKILL: DeterministicSkill = {
  id: 'notepad.append-text',
  version: 1,
  appId: NOTEPAD_APP_ID,
  adapter: 'notepad-document-v1',
  command: 'input-text',
  risk: 'write',
  requires: ['uniqueDocumentControl', 'editableDocumentValue', 'explicitAppendSlot', 'beforeAfterReadback'],
  expected: 'documentValueEqualsBeforePlusAppend',
  matches: matchesNotepadAppend,
  verify: verifyNotepadAppendReceipt,
}

export const CHROME_NEW_TAB_SKILL: DeterministicSkill = {
  id: 'chrome.new-tab',
  version: 1,
  appId: CHROME_APP_ID,
  adapter: 'chrome-tabs-v1',
  command: 'new-tab',
  risk: 'control',
  requires: ['foregroundTarget', 'tabCountBefore', 'tabCountAfter'],
  expected: 'newTabOpenedWithCountEvidence',
  matches: matchesChromeNewTab,
  verify: verifyChromeNewTabReceipt,
}

export const CALCULATOR_CLEAR_SKILL: DeterministicSkill = {
  id: 'calculator.clear-entry',
  version: 1,
  appId: CALCULATOR_APP_ID,
  adapter: 'uia-calculator-display-v1',
  command: 'clear-calculator',
  risk: 'control',
  requires: ['uniqueClearButton', 'readableDisplayValue', 'zeroAfterClear'],
  expected: 'displayZeroAfterClear',
  matches: matchesCalculatorClear,
  verify: verifyCalculatorClearReceipt,
}

export const CHROME_INSPECT_SKILL: DeterministicSkill = {
  id: 'chrome.inspect-tabs',
  version: 1,
  appId: CHROME_APP_ID,
  adapter: 'chrome-tabs-v1',
  command: 'inspect',
  risk: 'read',
  requires: ['uniqueTabItemRows', 'consistentTabCount'],
  expected: 'tabCountAndTitles',
  matches: matchesChromeInspectTabs,
  verify: verifyChromeTabListReceipt,
}

export const DETERMINISTIC_SKILLS: DeterministicSkill[] = [
  CALCULATOR_READ_SKILL,
  CALCULATOR_CLEAR_SKILL,
  CHROME_INSPECT_SKILL,
  CHROME_NEXT_TAB_SKILL,
  CHROME_RELOAD_SKILL,
  CHROME_NEW_TAB_SKILL,
  NOTEPAD_READ_SKILL,
  NOTEPAD_WRITE_SKILL,
  NOTEPAD_APPEND_SKILL,
  NOTEPAD_CLEAR_SKILL,
]

function baseWindowCliCommand(item: { tool: string; ok: boolean; windowCliCommand?: string }): string {
  if (item.tool !== 'window_cli' || !item.ok) return ''
  const raw = (item.windowCliCommand ?? '').trim()
  if (!raw) return ''
  return raw.split(/[\s<]/)[0] ?? ''
}

/** Skill Match 影子决策：候选先按应用作用域过滤，再由通用 decide 做规则匹配与 JEV 提示收窄/弃权。 */
export function decideSkillMatch(context: {
  instruction: string
  appId?: string
  actionHint?: DecisionRisk
  argsHint?: 'complete' | 'missing'
}): DecisionSuggestion {
  return predictSkillBinding(context).decision
}

/**
 * 执行前独立预测：仅依据指令、应用作用域与 JEV 提示，在不知道模型将执行哪条命令的情况下
 * 预测是否绑定某个确定性技能（含技能/命令/理由）。无匹配应用技能时返回 reason='no-app-skills' 的弃权预测。
 */
export function predictSkillBinding(context: {
  instruction: string
  appId?: string
  actionHint?: DecisionRisk
  argsHint?: 'complete' | 'missing'
}): SkillPrediction {
  const appId = (context.appId ?? '').trim()
  const empty: DecisionSuggestion = { choice: null, reason: 'missing-app', confidence: 1, abstain: true }
  if (!appId) {
    return { skillId: null, skillVersion: null, command: null, reason: 'missing-app', confidence: 1, abstain: true, candidateIds: [], decision: empty }
  }
  const skills = DETERMINISTIC_SKILLS.filter(skill => appId === skill.appId || appId === `inspect-${skill.appId}`)
  if (!skills.length) {
    return { skillId: null, skillVersion: null, command: null, reason: 'no-app-skills', confidence: 1, abstain: true, candidateIds: [], decision: { ...empty, reason: 'no-candidates' } }
  }
  const instruction = (context.instruction ?? '').trim()
  const candidateIds = skills.filter(skill => skill.matches(instruction)).map(skill => skill.id)
  const decision = decide({
    instruction,
    ...(context.actionHint ? { actionHint: context.actionHint } : {}),
    ...(context.argsHint ? { argsHint: context.argsHint } : {}),
  }, skills.map(skill => ({ id: skill.id, risk: skill.risk, matches: skill.matches })))
  const chosen = decision.choice ? skills.find(skill => skill.id === decision.choice) : undefined
  return {
    skillId: chosen?.id ?? null,
    skillVersion: chosen?.version ?? null,
    command: chosen?.command ?? null,
    reason: decision.reason,
    confidence: decision.confidence,
    abstain: decision.abstain,
    candidateIds,
    decision,
  }
}

/**
 * 计算一次影子技能评估（P1 修正：先预测、后比对）：
 * - 绑定决策只来自执行前预测（prediction 冻结在 trace 上，不看本轮实际执行了哪条命令）；
 * - 实际执行命令与预测技能命令一致时，才用回执做独立验证并区分 pass/fail/unknown；
 * - 预测绑定但实际没有执行该命令时记 predictionMissed（避免只知道执行答案造成覆盖率偏差）；
 * - 本轮没有预测或预测弃权时返回 undefined（弃权/未覆盖由监督器 predictions 计数统计）。
 */
export function evaluateSkillShadow(input: ShadowSkillInput): SkillShadowRecord | undefined {
  const prediction = input.prediction !== undefined
    ? input.prediction
    : predictSkillBinding({
        instruction: input.instruction,
        ...(input.appId ? { appId: input.appId } : {}),
        ...(input.actionHint ? { actionHint: input.actionHint } : {}),
        ...(input.argsHint ? { argsHint: input.argsHint } : {}),
      })
  if (!prediction || !prediction.skillId) return undefined
  const skill = DETERMINISTIC_SKILLS.find(item => item.id === prediction.skillId)
  if (!skill) return undefined
  const executed = input.callLog
    .filter(item => item.tool === 'window_cli' && item.ok)
    .map(item => baseWindowCliCommand(item))
    .filter(Boolean)
  const selected = executed.at(-1) ?? ''
  const executedPredicted = selected === skill.command
  const receiptObs = executedPredicted
    ? ([...input.observations].reverse().find(obs =>
        obs.sample && obs.sample.ok && (obs.sample.windowCliCommand ?? '').trim().split(/[\s<]/)[0] === selected)
      ?? [...input.observations].reverse().find(obs => obs.sample?.tool === 'window_cli'))
    : undefined
  const receiptIndex = receiptObs ? input.observations.indexOf(receiptObs) : -1
  const priorObservations = receiptObs && receiptIndex > 0
    ? input.observations.slice(0, receiptIndex).map(obs => obs.text).filter(Boolean)
    : []
  const verifyResult: SkillVerifyResult = !executedPredicted
    ? { status: 'unknown', reason: 'prediction-not-executed' }
    : receiptObs && receiptObs.text
      ? skill.verify(receiptObs.text, {
          instruction: input.instruction,
          ...(priorObservations.length ? { observations: priorObservations } : {}),
        })
      : { status: 'unknown', reason: 'no-receipt' }
  const decision = prediction.decision
  return {
    skillId: skill.id,
    skillVersion: skill.version,
    command: skill.command,
    risk: skill.risk,
    wouldBind: true,
    wouldSkipGeneration: true,
    independentVerify: verifyResult.status,
    ...(verifyResult.value ? { extractedValue: verifyResult.value } : {}),
    ...(verifyResult.reason ? { reason: verifyResult.reason } : {}),
    bindingMismatch: executedPredicted && input.verified && verifyResult.status === 'fail',
    evidenceGap: executedPredicted && input.verified && verifyResult.status === 'unknown',
    predictionMissed: !executedPredicted,
    decision: { ...decision, agreed: !decision.abstain && decision.choice === skill.id },
  }
}
