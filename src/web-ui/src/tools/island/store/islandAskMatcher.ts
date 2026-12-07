import type { DshQuestionAnswerItem, DshQuestionItem } from '@/infrastructure/api/service-api/DshAPI'
import { askKeyOf } from './islandAskStore'
import type { IslandAsk } from '../components/IslandQuestion'

export interface IslandAskSubmitMatch {
  kind: 'submit'
  askKey: string
  questionId: string
  answer: DshQuestionAnswerItem
  text: string
}

export interface IslandAskCandidateMatch {
  kind: 'candidates'
  askKey: string
  questionId: string
  text: string
  candidates: string[]
}

export type IslandAskMatch = IslandAskSubmitMatch | IslandAskCandidateMatch | { kind: 'none' }

/** 归一化：去掉空白/标点并转小写，只保留文字与数字。 */
function normalize(text: string) {
  return text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu, '')
}

const SECOND_RE = /第二个|第二项|第2个|第二选项/
const REFERENCE_RE = /刚才|刚刚|那个|上一个/
/** 自由回答只用于聚焦题，且不吞掉桌面命令、批准/验收等明确指令。 */
const COMMAND_RE = /打开|启动|关闭|停止|播放|暂停|继续播放|帮我|批准|验收/

function optionsOf(question: DshQuestionItem) {
  return (question.options ?? []).map((option) => option.label)
}

function askKey(ask: IslandAsk) {
  return askKeyOf(ask.sessionId, ask.rpcId)
}

/**
 * 语音作答匹配。
 *
 * 只在确有把握时返回 submit：明确命中一个选项 label；当前聚焦题存在第二个
 * 选项时说「第二个」；或聚焦题下没有命中选项时把原话作为 custom。
 * 同时命中两个选项返回 candidates，不猜。
 */
export function matchIslandAsk(
  text: string,
  queue: readonly IslandAsk[],
  focusKey?: string,
  focusQuestionId?: string,
): IslandAskMatch {
  const norm = normalize(text)
  if (!norm || !queue.length) return { kind: 'none' }

  // 聚焦批次优先；提到任务标题时只在同名任务里找；「刚才/那个」优先最近一条。
  // 队列本身按「当前话题优先」排序，这里显式按 receivedAt 取最近，避免被话题排序带偏。
  const focusedAsk = focusKey ? queue.find((ask) => askKey(ask) === focusKey) : undefined
  const focusedQuestion = focusedAsk && focusQuestionId
    ? focusedAsk.questions.find((question) => question.id === focusQuestionId)
    : undefined
  const titled = queue.filter((ask) => ask.title && norm.includes(normalize(ask.title)))
  const latest = queue.reduce(
    (best, ask) => ((ask.receivedAt ?? 0) >= (best.receivedAt ?? 0) ? ask : best),
    queue[0],
  )
  const referenced = REFERENCE_RE.test(norm) ? [latest] : []
  const pool = focusedAsk ? [focusedAsk] : titled.length ? titled : referenced.length ? referenced : queue
  // 同一任务有多个待答题时，只靠任务名不猜（必须点开某一题形成焦点）。
  if (!focusedAsk && titled.length > 1) return { kind: 'none' }

  let candidate: IslandAskCandidateMatch | undefined
  for (const ask of pool) {
    // 聚焦题排在该批次的第一位，选项名命中时优先落到用户正看着的题。
    const questions = ask === focusedAsk && focusedQuestion
      ? [focusedQuestion, ...ask.questions.filter((question) => question.id !== focusedQuestion.id)]
      : ask.questions
    for (const question of questions) {
      const labels = optionsOf(question)
      if (!labels.length) continue
      const hits = labels.filter((label) => {
        const target = normalize(label)
        if (!target) return false
        // 单字选项只在整句就是它时命中，避免「不是」误命中「是」。
        return target.length >= 2 ? norm.includes(target) : norm === target
      })
      if (hits.length > 1) {
        candidate ??= {
          kind: 'candidates',
          askKey: askKey(ask),
          questionId: question.id,
          text,
          candidates: hits,
        }
        continue
      }
      if (hits.length === 1) {
        return {
          kind: 'submit',
          askKey: askKey(ask),
          questionId: question.id,
          answer: { id: question.id, selected: [hits[0]] },
          text,
        }
      }
    }
  }
  if (candidate) return candidate

  // 「第二个」只在当前明确聚焦、且该题确有第 2 个选项时生效。
  if (focusedAsk && SECOND_RE.test(norm)) {
    const question = focusedQuestion
      ?? focusedAsk.questions.find((item) => optionsOf(item).length >= 2)
    if (question) {
      const labels = optionsOf(question)
      if (labels.length >= 2) {
        return {
          kind: 'submit',
          askKey: askKey(focusedAsk),
          questionId: question.id,
          answer: { id: question.id, selected: [labels[1]] },
          text,
        }
      }
    }
  }

  // 聚焦题下的自由回答：没有选项（或选项未命中）时，把原话作为 custom 提交；
  // 但桌面命令、批准/验收等明确指令不在这里吞掉。双命中已在上面返回 candidates。
  if (focusedAsk && !COMMAND_RE.test(norm) && !SECOND_RE.test(norm)) {
    const question = focusedQuestion
      ?? focusedAsk.questions.find((item) => !optionsOf(item).length)
      ?? focusedAsk.questions[0]
    const custom = text.trim()
    if (question && custom) {
      return {
        kind: 'submit',
        askKey: askKey(focusedAsk),
        questionId: question.id,
        answer: { id: question.id, selected: [], custom },
        text,
      }
    }
  }

  // 没有明确选项名就不猜（「刚才…那个」只用于收窄到最近一条）。
  return { kind: 'none' }
}
