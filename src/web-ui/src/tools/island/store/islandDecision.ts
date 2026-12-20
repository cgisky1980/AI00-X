/**
 * P3 影子决策契约（2026-12-20 架构优化方案 §3）。
 *
 * decide(context, candidates) → {choice, reason, confidence, abstain}：
 * - 候选由目录与策略（应用作用域、风险、前置条件）先筛好，调用方负责过滤；
 * - 界面只给出**建议**并允许弃权，不直接触发动作，宿主保留目标门禁与审批；
 * - JEV 只处理能从输入特征辨别的有限选项：缺参、规则不命中、近义竞争无法区分时一律弃权，
 *   缺少实时状态不做猜测。
 */

export type DecisionRisk = 'read' | 'control' | 'write'

export interface DecisionCandidate {
  id: string
  risk: DecisionRisk
  /** 规则/目录提供的适用范围判定（指令是否落在候选适用场景）。 */
  matches: (instruction: string) => boolean
}

export interface DecisionContext {
  instruction: string
  /** JEV 动作头提示（仅在高置信时传入）；用于在近义候选间收窄或发现冲突。 */
  actionHint?: DecisionRisk
  /** JEV 参数完整性提示；missing 时先追问，不绑定候选。 */
  argsHint?: 'complete' | 'missing'
}

export interface DecisionSuggestion {
  choice: string | null
  reason: string
  confidence: number
  abstain: boolean
}

/**
 * JEV action 头在 write/control 边界不稳定（实测「把记事本当前的内容清空掉」判 control，
 * 而脚本清单按写操作记 write）：两者视为同一「变更类」互不否决；只有读/变更冲突才否决或收窄。
 */
function actionCompatible(hint: DecisionRisk, risk: DecisionRisk): boolean {
  if (hint === 'read' || risk === 'read') return hint === risk
  return true
}

export function decide(
  context: DecisionContext,
  candidates: readonly DecisionCandidate[],
): DecisionSuggestion {
  if (!candidates.length) {
    return { choice: null, reason: 'no-candidates', confidence: 1, abstain: true }
  }
  if (context.argsHint === 'missing') {
    return { choice: null, reason: 'missing-args', confidence: 0.95, abstain: true }
  }
  const instruction = (context.instruction ?? '').trim()
  if (!instruction) {
    return { choice: null, reason: 'empty-instruction', confidence: 1, abstain: true }
  }
  const matched = candidates.filter(candidate => candidate.matches(instruction))
  if (!matched.length) {
    return { choice: null, reason: 'no-rule-match', confidence: 0.9, abstain: true }
  }
  if (matched.length === 1) {
    const only = matched[0]
    if (context.actionHint && !actionCompatible(context.actionHint, only.risk)) {
      return { choice: null, reason: 'action-hint-conflict', confidence: 0.6, abstain: true }
    }
    return {
      choice: only.id,
      reason: context.actionHint ? 'rule-match-and-action-hint' : 'unique-rule-match',
      confidence: context.actionHint ? 0.92 : 0.85,
      abstain: false,
    }
  }
  if (context.actionHint) {
    const compatible = matched.filter(candidate => actionCompatible(context.actionHint!, candidate.risk))
    if (compatible.length === 1) {
      return {
        choice: compatible[0].id,
        reason: 'rule-match-narrowed-by-action-hint',
        confidence: 0.78,
        abstain: false,
      }
    }
    if (!compatible.length) {
      return { choice: null, reason: 'action-hint-conflict', confidence: 0.6, abstain: true }
    }
  }
  return { choice: null, reason: 'ambiguous-candidates', confidence: 0.5, abstain: true }
}
