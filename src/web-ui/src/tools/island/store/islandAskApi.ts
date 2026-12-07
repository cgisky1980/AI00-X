import {
  dshQuestion,
  type DshQuestion,
  type DshQuestionAnswerItem,
  type DshQuestionItem,
} from '@/infrastructure/api/service-api/DshAPI'
import { useTodoStore } from '../../todo/store/todoStore'
import { askKeyOf, useIslandAskStore } from './islandAskStore'

/** 岛内提交的批次（IslandAsk 结构兼容；title 只用于回执文案）。 */
export type IslandAskBatch = DshQuestion & { title?: string }

export interface IslandAnswerDraft {
  answers: DshQuestionAnswerItem[]
  step: number
}

export type IslandSubmitResult =
  | { ok: true; receipt: string }
  | {
      ok: false
      reason: 'closed' | 'retry' | 'busy' | 'incomplete'
      message: string
    }

/** 草稿键按会话、请求批次、题目 ID 与当前步骤定位。 */
export function islandDraftKey(sessionId: string, rpcId: string, questionIds: string[]) {
  return `ai00-x:island-answer:${sessionId}:${rpcId}:${questionIds.join(',')}`
}

export function draftKeyOf(batch: DshQuestion) {
  return islandDraftKey(batch.sessionId, batch.rpcId, batch.questions.map((q) => q.id))
}

export function readIslandDraft(batch: DshQuestion): IslandAnswerDraft | null {
  try {
    const saved = JSON.parse(localStorage.getItem(draftKeyOf(batch)) || 'null') as IslandAnswerDraft | null
    if (!saved || !Array.isArray(saved.answers)) return null
    const answers = batch.questions.map((q) => {
      const found = saved.answers.find((answer) => answer?.id === q.id)
      return {
        id: q.id,
        selected: Array.isArray(found?.selected) ? found.selected : [],
        ...(typeof found?.custom === 'string' ? { custom: found.custom } : {}),
      }
    })
    return { answers, step: Number.isFinite(saved.step) ? saved.step : 0 }
  } catch {
    return null
  }
}

export function writeIslandDraft(batch: DshQuestion, draft: IslandAnswerDraft) {
  try {
    localStorage.setItem(draftKeyOf(batch), JSON.stringify(draft))
  } catch {
    // localStorage 不可用时不阻断作答。
  }
}

export function clearIslandDraft(batch: DshQuestion) {
  try {
    localStorage.removeItem(draftKeyOf(batch))
  } catch {
    // ignore
  }
}

/** 把 answers 按 batch.questions 的 id/顺序对齐，并收敛为引擎接受的形状。 */
export function alignIslandAnswers(
  batch: DshQuestion,
  answers: DshQuestionAnswerItem[],
): DshQuestionAnswerItem[] {
  const byId = new Map(answers.map((answer) => [answer.id, answer]))
  return batch.questions.map((question) => normalizeAnswer(question, byId.get(question.id)))
}

function normalizeAnswer(question: DshQuestionItem, raw?: DshQuestionAnswerItem): DshQuestionAnswerItem {
  const labels = new Set((question.options ?? []).map((option) => option.label))
  const selected = (raw?.selected ?? []).filter((label) => labels.has(label))
  const custom = raw?.custom?.trim() || undefined
  if (question.multiSelect) {
    return { id: question.id, selected, ...(custom ? { custom } : {}) }
  }
  // 单选：selected 与 custom 互斥，选项优先。
  const first = selected.slice(0, 1)
  return { id: question.id, selected: first, ...(!first.length && custom ? { custom } : {}) }
}

function answered(answer: DshQuestionAnswerItem) {
  return answer.selected.length > 0 || !!answer.custom?.trim()
}

function summarize(answers: DshQuestionAnswerItem[]) {
  return answers
    .map((answer) => answer.selected.join('、') || answer.custom?.trim() || '')
    .filter(Boolean)
    .join('；')
}

const sending = new Set<string>()

/**
 * 岛内（气泡与语音共用）唯一提交入口。
 *
 * 负责：模块级去重、提交前确认请求仍在待处理、answers 对齐、回执文案、
 * 成功后撤下本地待办并清理草稿，失败按 closed / retry 区分保留草稿。
 */
export async function submitIslandAnswer(
  batch: IslandAskBatch,
  answers: DshQuestionAnswerItem[],
): Promise<IslandSubmitResult> {
  const key = askKeyOf(batch.sessionId, batch.rpcId)
  if (sending.has(key)) return { ok: false, reason: 'busy', message: '正在提交，请稍候' }

  const pending = useTodoStore.getState().agentQuestions[batch.sessionId]
    ?.some((item) => item.rpcId === batch.rpcId)
  if (!pending) return { ok: false, reason: 'closed', message: '已在别处回答或已撤回' }

  const aligned = alignIslandAnswers(batch, answers)
  if (!aligned.every(answered)) {
    return { ok: false, reason: 'incomplete', message: '还有问题没有回答' }
  }

  sending.add(key)
  try {
    const receipt = await dshQuestion.respond(batch.rpcId, batch.sessionId, aligned)
    if (receipt.accepted) {
      useTodoStore.getState().removeAgentQuestion(batch.sessionId, batch.rpcId)
      clearIslandDraft(batch)
      useIslandAskStore.getState().markResolved(key)
      return { ok: true, receipt: `已答复${batch.title ?? ''}：${summarize(aligned)}` }
    }
    if (receipt.reason === 'not-pending') {
      // 别处已经作答或撤回：本地也撤下，避免留下点不动的旧条。
      useTodoStore.getState().removeAgentQuestion(batch.sessionId, batch.rpcId)
      useIslandAskStore.getState().markResolved(key)
      return { ok: false, reason: 'closed', message: '已在别处回答或已撤回' }
    }
    return { ok: false, reason: 'retry', message: '提交未确认，草稿已保留' }
  } catch {
    return { ok: false, reason: 'retry', message: '提交失败，草稿已保留' }
  } finally {
    sending.delete(key)
  }
}
