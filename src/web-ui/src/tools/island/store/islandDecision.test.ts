import { describe, expect, it } from 'vitest'
import { decide, type DecisionCandidate } from './islandDecision'

const candidate = (id: string, risk: DecisionCandidate['risk'], keyword: string): DecisionCandidate => ({
  id,
  risk,
  matches: instruction => instruction.includes(keyword),
})

describe('影子决策契约 decide(context, candidates)', () => {
  const chrome = [
    candidate('chrome.next-tab', 'control', '下一个标签'),
    candidate('chrome.reload-tab', 'control', '刷新'),
  ]

  it('唯一规则命中且与动作提示不冲突时给出建议', () => {
    expect(decide({ instruction: '切到下一个标签', actionHint: 'control' }, chrome)).toEqual({
      choice: 'chrome.next-tab',
      reason: 'rule-match-and-action-hint',
      confidence: 0.92,
      abstain: false,
    })
    expect(decide({ instruction: '刷新页面' }, chrome)).toMatchObject({
      choice: 'chrome.reload-tab',
      reason: 'unique-rule-match',
      abstain: false,
    })
    // write/control 同属变更类：JEV 把「清空文档」判 control 时不与 write 技能冲突。
    const clear = [candidate('notepad.clear-document', 'write', '清空')]
    expect(decide({ instruction: '把记事本清空', actionHint: 'control' }, clear)).toMatchObject({
      choice: 'notepad.clear-document',
      reason: 'rule-match-and-action-hint',
      abstain: false,
    })
  })

  it('缺参、无候选、无规则命中或动作提示冲突时弃权', () => {
    expect(decide({ instruction: '刷新', argsHint: 'missing' }, chrome)).toMatchObject({
      choice: null,
      reason: 'missing-args',
      abstain: true,
    })
    expect(decide({ instruction: '刷新' }, [])).toMatchObject({
      choice: null,
      reason: 'no-candidates',
      abstain: true,
    })
    expect(decide({ instruction: '关闭标签页' }, chrome)).toMatchObject({
      choice: null,
      reason: 'no-rule-match',
      abstain: true,
    })
    expect(decide({ instruction: '刷新', actionHint: 'read' }, chrome)).toMatchObject({
      choice: null,
      reason: 'action-hint-conflict',
      abstain: true,
    })
  })

  it('近义多候选仅由动作提示收窄到唯一，否则弃权不猜', () => {
    const ambiguous = [
      candidate('calc.read', 'read', '计算器'),
      candidate('calc.clear', 'control', '计算器'),
    ]
    expect(decide({ instruction: '计算器里显示什么' }, ambiguous)).toMatchObject({
      choice: null,
      reason: 'ambiguous-candidates',
      abstain: true,
    })
    expect(decide({ instruction: '计算器里显示什么', actionHint: 'control' }, ambiguous)).toMatchObject({
      choice: 'calc.clear',
      reason: 'rule-match-narrowed-by-action-hint',
      abstain: false,
    })
    expect(decide({ instruction: '计算器里显示什么', actionHint: 'write' }, ambiguous)).toMatchObject({
      choice: 'calc.clear',
      reason: 'rule-match-narrowed-by-action-hint',
      abstain: false,
    })
    expect(decide({ instruction: '计算器里显示什么', actionHint: 'read' }, ambiguous)).toMatchObject({
      choice: 'calc.read',
      reason: 'rule-match-narrowed-by-action-hint',
      abstain: false,
    })
  })
})
