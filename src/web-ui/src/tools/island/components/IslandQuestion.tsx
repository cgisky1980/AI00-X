import { useMemo } from 'react'
import type { DshQuestion } from '@/infrastructure/api/service-api/DshAPI'
import { useTodoStore } from '../../todo/store/todoStore'
import {
  askKeyOf,
  useIslandAskStore,
  type IslandAskEntry,
  type IslandAskStatus,
} from '../store/islandAskStore'
import { useIslandTopicStore, type IslandTopic } from '../store/islandTopicStore'

export interface IslandAsk extends DshQuestion {
  title: string
  taskId: string
  receivedAt?: number
  status: IslandAskStatus
}

type CurrentTopic = Pick<IslandTopic, 'title' | 'linkedTaskIds' | 'linkedSessionIds'>

function isTopicRelated(ask: IslandAsk, currentTopic?: CurrentTopic) {
  if (!currentTopic) return false
  return currentTopic.title === ask.title
    || currentTopic.linkedSessionIds.includes(ask.sessionId)
    || currentTopic.linkedTaskIds.includes(ask.taskId)
}

function collectIslandAsks(
  agentQuestions: Record<string, { rpcId: string; questions: DshQuestion['questions']; receivedAt?: number }[]>,
  tasks: Array<{
    id: string
    title: string
    agentSessionId?: string
    archivedAt?: number | null
    completedAt?: number | null
  }>,
  entries: Record<string, IslandAskEntry>,
  currentTopic?: CurrentTopic,
): IslandAsk[] {
  const asks: IslandAsk[] = []
  for (const task of tasks) {
    const sessionId = task.agentSessionId
    if (!sessionId || task.archivedAt || task.completedAt) continue
    for (const batch of agentQuestions[sessionId] ?? []) {
      if (!batch.questions.length) continue
      const key = askKeyOf(sessionId, batch.rpcId)
      const status = entries[key]?.status ?? 'new'
      if (status === 'resolved') continue
      asks.push({
        ...batch,
        sessionId,
        title: task.title,
        taskId: task.id,
        receivedAt: batch.receivedAt,
        status,
      })
    }
  }
  // 当前话题相关优先，其余按首次收到时间升序（缺时间视为最早）。
  // 不再按 status 把 new 提前：看过/稍后仍算待答。
  return asks.sort((a, b) =>
    Number(isTopicRelated(b, currentTopic)) - Number(isTopicRelated(a, currentTopic))
    || (a.receivedAt ?? 0) - (b.receivedAt ?? 0))
}

/** 岛内待答队列（响应式）：过滤 resolved，当前话题优先再按等待时间。 */
export function useIslandQuestions(): IslandAsk[] {
  const agentQuestions = useTodoStore((s) => s.agentQuestions)
  const tasks = useTodoStore((s) => s.data.tasks)
  const entries = useIslandAskStore((s) => s.entries)
  const currentTopic = useIslandTopicStore((s) => s.topics.find((topic) => topic.id === s.currentTopicId))
  return useMemo(
    () => collectIslandAsks(agentQuestions, tasks, entries, currentTopic),
    [agentQuestions, tasks, entries, currentTopic],
  )
}

/** 非 hook 版本：供语音分发等同步链路使用。 */
export function getIslandAskQueue(): IslandAsk[] {
  const { agentQuestions, data } = useTodoStore.getState()
  const currentTopic = useIslandTopicStore.getState().getTopic()
  return collectIslandAsks(agentQuestions, data.tasks, useIslandAskStore.getState().entries, currentTopic)
}
