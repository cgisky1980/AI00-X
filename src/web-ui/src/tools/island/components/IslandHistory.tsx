import { useEffect, useLayoutEffect, useMemo, useRef, useState, type UIEvent } from 'react'
import { useTodoStore } from '../../todo/store/todoStore'
import { useIslandTopicStore, type IslandTopic, type IslandTopicMessage } from '../store/islandTopicStore'
import { useIslandQuestions } from './IslandQuestion'
import './IslandHistory.scss'

const PAGE_SIZE = 12
const COLLAPSE_LIMIT = 120
const EMPTY_MESSAGES: IslandTopicMessage[] = []

type View = 'topics' | 'messages'
type Bucket = '今天' | '昨天' | '更早'

function timeOf(at: number) {
  const date = new Date(at)
  const pad = (value: number) => String(value).padStart(2, '0')
  return `${pad(date.getHours())}:${pad(date.getMinutes())}`
}

function bucketOf(at: number, now = Date.now()): Bucket {
  const today = new Date(now)
  today.setHours(0, 0, 0, 0)
  const start = today.getTime()
  if (at >= start) return '今天'
  if (at >= start - 24 * 60 * 60 * 1000) return '昨天'
  return '更早'
}

function roleLabel(role: IslandTopicMessage['role']) {
  return role === 'user' ? '你' : role === 'assistant' ? '助手' : '系统'
}

function snippetOf(text: string, max = 36) {
  const chars = Array.from(text.replace(/\s+/g, ' ').trim())
  return chars.length > max ? `${chars.slice(0, max).join('')}…` : chars.join('')
}

function lastSentence(topic: IslandTopic) {
  return snippetOf(topic.messages.at(-1)?.text ?? '')
}

function lengthOf(text: string) {
  return Array.from(text).length
}

/** 一轮 = 一条用户消息 + 其后的助手/系统消息；首条非用户消息单独成轮。 */
function turnStartsOf(messages: IslandTopicMessage[]): number[] {
  const starts: number[] = []
  messages.forEach((message, index) => {
    if (index === 0 || message.role === 'user') starts.push(index)
  })
  return starts
}

export function IslandHistory({ onClose }: { onClose: () => void }) {
  const topics = useIslandTopicStore((s) => s.topics)
  const switchTopic = useIslandTopicStore((s) => s.switchTopic)
  const asks = useIslandQuestions()
  const tasks = useTodoStore((s) => s.data.tasks)

  const [query, setQuery] = useState('')
  const [view, setView] = useState<View>(() => (useIslandTopicStore.getState().getTopic() ? 'messages' : 'topics'))
  const [selectedId, setSelectedId] = useState<string | undefined>(() => useIslandTopicStore.getState().getTopic()?.id)
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE)
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set())
  const [targetMessageId, setTargetMessageId] = useState<string>()
  const [scrollNonce, setScrollNonce] = useState(0)

  const listRef = useRef<HTMLDivElement>(null)
  const pendingBottom = useRef(true)
  const pendingTop = useRef<number | null>(null)

  const selected = selectedId ? topics.find((topic) => topic.id === selectedId) : undefined
  const messages = selected?.messages ?? EMPTY_MESSAGES
  const turnStarts = useMemo(() => turnStartsOf(messages), [messages])
  const totalTurns = turnStarts.length
  const firstVisibleTurn = Math.max(0, totalTurns - visibleCount)
  const start = turnStarts[firstVisibleTurn] ?? 0
  const visibleMessages = messages.slice(start)

  const taskTitleById = useMemo(
    () => new Map(tasks.map((task) => [task.id, task.title])),
    [tasks],
  )

  const pendingTopics = useMemo(() => {
    const ids = new Set<string>()
    if (!asks.length) return ids
    for (const topic of topics) {
      const linkedTitles = topic.linkedTaskIds
        .map((taskId) => taskTitleById.get(taskId))
        .filter((title): title is string => !!title)
      const hit = asks.some((ask) =>
        ask.title === topic.title
        || linkedTitles.includes(ask.title)
        || topic.linkedSessionIds.includes(ask.sessionId)
        || topic.linkedTaskIds.includes(ask.taskId))
      if (hit) ids.add(topic.id)
    }
    return ids
  }, [asks, topics, taskTitleById])

  const groups = useMemo(() => {
    const ordered = [...topics].sort((a, b) => b.updatedAt - a.updatedAt)
    const buckets: Record<Bucket, IslandTopic[]> = { 今天: [], 昨天: [], 更早: [] }
    for (const topic of ordered) buckets[bucketOf(topic.updatedAt)].push(topic)
    return (['今天', '昨天', '更早'] as Bucket[])
      .map((label) => ({ label, items: buckets[label] }))
      .filter((group) => group.items.length > 0)
  }, [topics])

  const results = useMemo<Array<{ topic: IslandTopic; snippet: string; messageId?: string }>>(() => {
    const keyword = query.trim().toLocaleLowerCase()
    if (!keyword) return []
    return topics.flatMap<{ topic: IslandTopic; snippet: string; messageId?: string }>((topic) => {
      if (topic.title.toLocaleLowerCase().includes(keyword)) {
        return [{ topic, snippet: topic.messages.at(-1)?.text ?? '' }]
      }
      const hit = [...topic.messages].reverse().find((message) => message.text.toLocaleLowerCase().includes(keyword))
      return hit ? [{ topic, snippet: hit.text, messageId: hit.id }] : []
    })
  }, [topics, query])

  function toggleExpanded(id: string) {
    setExpanded((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  function openTopic(topic: IslandTopic, messageId?: string) {
    switchTopic(topic.id)
    setSelectedId(topic.id)
    setView('messages')
    setQuery('')
    setExpanded(new Set())
    setTargetMessageId(messageId)
    setScrollNonce(value => value + 1)
    if (messageId) {
      const index = topic.messages.findIndex((message) => message.id === messageId)
      const starts = turnStartsOf(topic.messages)
      const turnIndex = index >= 0
        ? Math.max(0, starts.filter((value) => value <= index).length - 1)
        : 0
      const needed = Math.max(PAGE_SIZE, starts.length - turnIndex)
      setVisibleCount(needed)
      pendingBottom.current = false
    } else {
      setVisibleCount(PAGE_SIZE)
      pendingBottom.current = true
    }
  }

  useLayoutEffect(() => {
    const element = listRef.current
    if (!element) return
    if (pendingBottom.current) {
      element.scrollTop = element.scrollHeight
      pendingBottom.current = false
      return
    }
    if (pendingTop.current !== null) {
      element.scrollTop = element.scrollHeight - pendingTop.current
      pendingTop.current = null
    }
  }, [view, selectedId, visibleCount, scrollNonce])

  useEffect(() => {
    if (!targetMessageId || view !== 'messages') return
    const frame = requestAnimationFrame(() => {
      const node = document.getElementById(`island-msg-${targetMessageId}`)
      node?.scrollIntoView({ block: 'center' })
      setTargetMessageId(undefined)
    })
    return () => cancelAnimationFrame(frame)
  }, [targetMessageId, view, visibleCount])

  function onScroll(event: UIEvent<HTMLDivElement>) {
    if (view !== 'messages' || start <= 0) return
    const element = event.currentTarget
    if (element.scrollTop > 32) return
    if (visibleCount >= totalTurns) return
    pendingTop.current = element.scrollHeight
    setVisibleCount((count) => Math.min(totalTurns, count + PAGE_SIZE))
  }

  const searching = query.trim().length > 0

  return <section className="island-history" aria-label="话题历史">
    <div className="island-history__head">
      <button type="button" className="island-history__back"
        aria-label={searching ? '清除搜索' : view === 'messages' ? '返回话题列表' : '关闭历史'}
        onClick={() => {
          if (searching) { setQuery(''); return }
          if (view === 'messages') setView('topics')
          else onClose()
        }}>
        {searching ? '返回' : view === 'messages' ? '‹ 话题' : '返回'}
      </button>
      <button type="button" className="island-history__close" aria-label="关闭历史" onClick={onClose}>关闭</button>
    </div>

    <input className="island-history__search" type="search" value={query}
      aria-label="搜索话题或消息" placeholder="搜索话题或消息"
      onChange={(event) => setQuery(event.target.value)} />

    {searching ? (
      <div className="island-history__body">
        {results.length === 0 && <p className="island-history__empty">没有找到匹配的话题或消息。</p>}
        <ul className="island-history__topics" aria-label="搜索结果">
          {results.map(({ topic, snippet, messageId }) => <li key={topic.id}>
            <button type="button" className="island-history__topic" onClick={() => openTopic(topic, messageId)}>
              <span className="island-history__topic-top">
                <strong className="island-history__topic-title">{topic.title}</strong>
                <time className="island-history__topic-time">{timeOf(topic.updatedAt)}</time>
              </span>
              <small className="island-history__topic-last">{snippetOf(snippet) || '暂无消息'}</small>
            </button>
          </li>)}
        </ul>
      </div>
    ) : view === 'topics' || !selected ? (
      <div className="island-history__body">
        {groups.length === 0 && <p className="island-history__empty">还没有话题。先在岛上说一句话。</p>}
        {groups.map((group) => <div key={group.label} className="island-history__group">
          <h3 className="island-history__group-title">{group.label}</h3>
          <ul className="island-history__topics" aria-label={`${group.label}的话题`}>
            {group.items.map((topic) => <li key={topic.id}>
              <button type="button" className="island-history__topic" onClick={() => openTopic(topic)}>
                <span className="island-history__topic-top">
                  <strong className="island-history__topic-title">{topic.title}</strong>
                  {pendingTopics.has(topic.id) && <span className="island-history__pending">待答</span>}
                  <time className="island-history__topic-time">{timeOf(topic.updatedAt)}</time>
                </span>
                <small className="island-history__topic-last">{lastSentence(topic) || '暂无消息'}</small>
              </button>
            </li>)}
          </ul>
        </div>)}
      </div>
    ) : (
      <div className="island-history__body" ref={listRef} onScroll={onScroll} role="log" aria-label={`${selected.title} 的消息`}>
        {visibleMessages.length === 0 && <p className="island-history__empty">这个话题还没有消息。</p>}
        <ol className="island-history__messages">
          {visibleMessages.map((message) => {
            const isExpanded = expanded.has(message.id)
            const long = lengthOf(message.text) > COLLAPSE_LIMIT
            const compact = message.kind === 'action' || message.kind === 'answer'
            return <li key={message.id} id={`island-msg-${message.id}`}>
              {compact && !isExpanded ? (
                <button type="button" className="island-history__compact" aria-expanded={false}
                  onClick={() => toggleExpanded(message.id)}>
                  <span className="island-history__badge">{message.kind === 'answer' ? '已答' : '动作'}</span>
                  <span className="island-history__compact-text">{message.text}</span>
                  <span className="island-history__expand">展开</span>
                </button>
              ) : (
                <article className={`island-history__msg island-history__msg--${message.role}`}>
                  <header className="island-history__msg-head">
                    <span>{roleLabel(message.role)}</span>
                    <span>{message.source}</span>
                    <time>{timeOf(message.at)}</time>
                  </header>
                  <p className={`island-history__msg-text${long && !isExpanded ? ' is-collapsed' : ''}`}>{message.text}</p>
                  {(long || compact) && <button type="button" className="island-history__expand"
                    aria-expanded={isExpanded}
                    onClick={() => toggleExpanded(message.id)}>{isExpanded ? '收起' : '展开'}</button>}
                </article>
              )}
            </li>
          })}
        </ol>
      </div>
    )}
  </section>
}
