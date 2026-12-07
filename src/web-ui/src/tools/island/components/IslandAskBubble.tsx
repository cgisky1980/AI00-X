import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import type { DshQuestionAnswerItem } from '@/infrastructure/api/service-api/DshAPI'
import { refreshRegions } from '../../../infrastructure/overlay'
import { useIslandAskStore, askKeyOf } from '../store/islandAskStore'
import {
  alignIslandAnswers,
  readIslandDraft,
  submitIslandAnswer,
  writeIslandDraft,
} from '../store/islandAskApi'
import { useIslandQuestions, type IslandAsk } from './IslandQuestion'
import { useIslandTopicStore } from '../store/islandTopicStore'
import './IslandAskBubble.scss'

const EDGE = 8
const GAP = 12

function initialAnswers(batch: IslandAsk): DshQuestionAnswerItem[] {
  const draft = readIslandDraft(batch)
  return batch.questions.map((question) => {
    const saved = draft?.answers.find((answer) => answer.id === question.id)
    return {
      id: question.id,
      selected: saved?.selected ?? [],
      ...(saved?.custom ? { custom: saved.custom } : {}),
    }
  })
}

/**
 * 岛身旁的 Ask User 气泡。
 *
 * 由 islandAskStore.openKey 控制；真实提交只走 islandAskApi.submitIslandAnswer
 * （与语音作答共用同一去重/回执/竞态逻辑）。贴岛右侧，空间不足翻左或落岛下方。
 */
export function IslandAskBubble({ anchor, onClosed }: {
  anchor: HTMLElement | null
  onClosed: () => void
}) {
  const openKey = useIslandAskStore((s) => s.openKey)
  const asks = useIslandQuestions()
  const markSeen = useIslandAskStore((s) => s.markSeen)

  const [batch, setBatch] = useState<IslandAsk | null>(null)
  const [answers, setAnswers] = useState<DshQuestionAnswerItem[]>([])
  const [step, setStep] = useState(0)
  const [busy, setBusy] = useState(false)
  const [receipt, setReceipt] = useState('')
  const [notice, setNotice] = useState('')
  const [gone, setGone] = useState(false)
  const [customOpen, setCustomOpen] = useState(false)
  const [pos, setPos] = useState<{ left: number; top: number; side: 'right' | 'left' | 'below' } | null>(null)

  const bubbleRef = useRef<HTMLDivElement>(null)
  const questionRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const submitted = useRef(false)
  const submitting = useRef(false)
  const placed = useRef('')
  const onClosedRef = useRef(onClosed)
  onClosedRef.current = onClosed

  const closeBubble = useCallback(() => {
    useIslandAskStore.getState().setOpen(undefined)
    useIslandAskStore.getState().setFocus(undefined)
    useIslandAskStore.getState().setHover(false)
    onClosedRef.current()
  }, [])

  // 打开/切换气泡：取快照、标记看过、恢复草稿。
  useEffect(() => {
    if (!openKey) {
      setBatch(null)
      return
    }
    const found = asks.find((ask) => askKeyOf(ask.sessionId, ask.rpcId) === openKey) ?? null
    setBatch(found)
    submitted.current = false
    setReceipt('')
    setNotice('')
    setGone(false)
    setBusy(false)
    setCustomOpen(false)
    if (found) {
      markSeen(openKey)
      const draft = readIslandDraft(found)
      setAnswers(initialAnswers(found))
      setStep(Math.max(0, Math.min(found.questions.length - 1, draft?.step ?? 0)))
    } else {
      setAnswers([])
      setStep(0)
      setGone(true)
      setNotice('这个问题已在别处回答或已撤回')
    }
    // asks 是 todo 队列的派生快照；只在 openKey 变化时重建气泡内容。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openKey, markSeen])

  // 别处回答/撤回：batch 从队列消失且不是本窗成功提交 → 关闭输入并提示原因。
  const present = !!openKey && !!batch
    && asks.some((ask) => askKeyOf(ask.sessionId, ask.rpcId) === openKey)
  useEffect(() => {
    if (!openKey || !batch || submitted.current || gone || submitting.current) return
    if (present) return
    setGone(true)
    setNotice('这个问题已在别处回答或已撤回')
  }, [present, openKey, batch, gone])

  useEffect(() => {
    if (!gone) return
    const timer = window.setTimeout(closeBubble, 2500)
    return () => window.clearTimeout(timer)
  }, [gone, closeBubble])

  useEffect(() => {
    if (!receipt) return
    const timer = window.setTimeout(closeBubble, 2500)
    return () => window.clearTimeout(timer)
  }, [receipt, closeBubble])

  // 定位：贴右 → 不足翻左 → 两侧不足落岛下方；窗口尺寸变化重算。
  const place = useCallback(() => {
    const bubble = bubbleRef.current
    const rect = anchor?.getBoundingClientRect()
    if (!bubble || !rect) return
    const width = bubble.offsetWidth
    const height = bubble.offsetHeight
    const vw = window.innerWidth
    const vh = window.innerHeight
    let side: 'right' | 'left' | 'below' = 'right'
    let left = rect.right + GAP
    let top = rect.top + rect.height / 2 - height / 2
    if (left + width > vw - EDGE) {
      side = 'left'
      left = rect.left - GAP - width
    }
    if (left < EDGE) {
      side = 'below'
      left = Math.min(
        Math.max(EDGE, rect.left + rect.width / 2 - width / 2),
        Math.max(EDGE, vw - EDGE - width),
      )
      top = rect.bottom + GAP
      if (top + height > vh - EDGE) top = Math.max(EDGE, rect.top - GAP - height)
    }
    top = Math.max(EDGE, Math.min(vh - EDGE - height, top))
    const key = `${left}:${top}:${side}`
    if (placed.current === key) return
    placed.current = key
    setPos({ left, top, side })
    requestAnimationFrame(refreshRegions)
  }, [anchor])

  useEffect(() => {
    if (!openKey) return
    const raf = requestAnimationFrame(place)
    const onResize = () => place()
    window.addEventListener('resize', onResize)
    const observer = new ResizeObserver(() => place())
    if (bubbleRef.current) observer.observe(bubbleRef.current)
    // 岛在气泡打开期间仍可拖动/切换形态：低频跟随锚点矩形（位置不变时不动 DOM）。
    const follow = window.setInterval(place, 120)
    return () => {
      cancelAnimationFrame(raf)
      window.clearInterval(follow)
      window.removeEventListener('resize', onResize)
      observer.disconnect()
      refreshRegions()
    }
  }, [openKey, place])

  useEffect(() => {
    if (!openKey) return
    const raf = requestAnimationFrame(place)
    return () => cancelAnimationFrame(raf)
  }, [openKey, place, step, customOpen, receipt, notice, answers.length])

  useEffect(() => {
    if (!openKey || !batch) return
    const raf = requestAnimationFrame(() => questionRef.current?.focus())
    return () => cancelAnimationFrame(raf)
  }, [openKey, batch, step])

  // 当前步骤即语音作答的聚焦题：气泡翻页时同步，「第二个」只对这道题生效。
  useEffect(() => {
    if (!batch) return
    const question = batch.questions[step]
    if (!question) return
    useIslandAskStore.getState().setFocus(askKeyOf(batch.sessionId, batch.rpcId), question.id)
  }, [batch, step])

  useEffect(() => {
    if (!openKey) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      event.stopPropagation()
      closeBubble()
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [openKey, closeBubble])

  // 气泡在指针位于其内部时被卸载（如标记已解决）：清掉共享 hover，避免岛永不收起。
  useEffect(() => () => {
    useIslandAskStore.getState().setHover(false)
  }, [])

  if (!openKey) return null

  const question = batch?.questions[step]
  const current = question ? answers[step] ?? { id: question.id, selected: [] } : undefined
  const total = batch?.questions.length ?? 0
  const currentAnswered = !!current && (current.selected.length > 0 || !!current.custom?.trim())
  const allAnswered = !!batch && answers.length === batch.questions.length
    && answers.every((answer) => answer.selected.length > 0 || !!answer.custom?.trim())
  const canAdvance = step + 1 < total ? currentAnswered : allAnswered
  const showActions = !batch || !question
    ? false
    : customOpen || !question.options?.length || !!question.multiSelect || total > 1

  function persist(nextAnswers: DshQuestionAnswerItem[], nextStep: number) {
    if (!batch) return
    writeIslandDraft(batch, { answers: nextAnswers, step: nextStep })
  }

  async function submit(values: DshQuestionAnswerItem[]) {
    if (!batch || busy) return
    setBusy(true)
    submitting.current = true
    setNotice('')
    const aligned = alignIslandAnswers(batch, values)
    const result = await submitIslandAnswer(batch, aligned)
    submitting.current = false
    setBusy(false)
    if (result.ok) {
      submitted.current = true
      setReceipt(result.receipt)
      // 已答问题压成一行进当前话题历史，便于回看核对。
      const topicId = useIslandTopicStore.getState().currentTopicId
      if (topicId) {
        useIslandTopicStore.getState().linkTask(topicId, batch.taskId, batch.sessionId)
        useIslandTopicStore.getState().addDecision(topicId, result.receipt)
        useIslandTopicStore.getState().appendMessage(topicId, {
          id: crypto.randomUUID(),
          role: 'assistant',
          source: '文字',
          text: result.receipt,
          at: Date.now(),
          kind: 'answer',
          sessionId: batch.sessionId,
          taskId: batch.taskId,
          questionRpcId: batch.rpcId,
        })
      }
      return
    }
    setNotice(result.message)
    if (result.reason === 'closed') setGone(true)
  }

  function chooseOption(label: string) {
    if (!batch || !question || !current || busy) return
    const selected = question.multiSelect
      ? (current.selected.includes(label)
          ? current.selected.filter((item) => item !== label)
          : [...current.selected, label])
      : [label]
    const value: DshQuestionAnswerItem = {
      id: question.id,
      selected,
      ...(question.multiSelect && current.custom ? { custom: current.custom } : {}),
    }
    const next = answers.map((answer, index) => (index === step ? value : answer))
    setAnswers(next)
    persist(next, step)
    // 单题单选：点选项立即提交。
    if (!question.multiSelect && batch.questions.length === 1) void submit(next)
  }

  function setCustomText(text: string) {
    if (!batch || !question || !current) return
    const value: DshQuestionAnswerItem = {
      id: question.id,
      selected: question.multiSelect ? current.selected : [],
      custom: text,
    }
    const next = answers.map((answer, index) => (index === step ? value : answer))
    setAnswers(next)
    persist(next, step)
  }

  function advance() {
    if (!batch) return
    if (step + 1 < batch.questions.length) {
      const next = step + 1
      setStep(next)
      persist(answers, next)
      return
    }
    void submit(answers)
  }

  function later() {
    if (!openKey || busy) return
    useIslandAskStore.getState().markLater(openKey)
    closeBubble()
  }

  return createPortal(
    <div
      ref={bubbleRef}
      className="island-ask-bubble no-penetrate"
      data-side={pos?.side ?? 'right'}
      role="dialog"
      aria-modal="false"
      aria-label={batch ? `${batch.title}的提问` : '提问'}
      style={{ left: pos?.left ?? 0, top: pos?.top ?? 0, visibility: pos ? 'visible' : 'hidden' }}
      onPointerEnter={() => useIslandAskStore.getState().setHover(true)}
      onPointerLeave={() => useIslandAskStore.getState().setHover(false)}
    >
      <div className="island-ask-bubble__head">
        <strong className="island-ask-bubble__title">{batch?.title ?? '提问'}</strong>
        {total > 1 && <small className="island-ask-bubble__step">第 {step + 1}/{total} 题</small>}
        <button
          type="button"
          className="island-ask-bubble__later"
          onClick={later}
          disabled={busy}
          aria-label="稍后回答"
        >稍后</button>
      </div>

      {receipt ? (
        <p className="island-ask-bubble__receipt" role="status">{receipt}</p>
      ) : gone ? (
        <div className="island-ask-bubble__gone">
          <p role="status">{notice || '这个问题已在别处回答或已撤回'}</p>
          <button type="button" onClick={closeBubble}>关闭</button>
        </div>
      ) : !batch || !question || !current ? (
        <p role="status">正在读取问题…</p>
      ) : (
        <>
          <div
            ref={questionRef}
            className="island-ask-bubble__question"
            tabIndex={-1}
            aria-live="polite"
          >
            {question.header && <small>{question.header}</small>}
            <h3>{question.question}</h3>
            {question.detail && <p><small>{question.detail}</small></p>}
          </div>

          {!!question.options?.length && (
            <div className="island-ask-bubble__options">
              {question.options.map((option) => (
                <button
                  key={option.label}
                  type="button"
                  className="island-ask-bubble__option"
                  aria-pressed={current.selected.includes(option.label)}
                  title={option.description}
                  disabled={busy}
                  onClick={() => chooseOption(option.label)}
                >{option.label}</button>
              ))}
            </div>
          )}

          {customOpen || !question.options?.length ? (
            <input
              ref={inputRef}
              className="island-ask-bubble__input"
              aria-label="其他回答"
              placeholder="其他回答…"
              value={current.custom ?? ''}
              disabled={busy}
              onChange={(event) => setCustomText(event.target.value)}
            />
          ) : (
            <button
              type="button"
              className="island-ask-bubble__other"
              disabled={busy}
              onClick={() => {
                setCustomOpen(true)
                requestAnimationFrame(() => inputRef.current?.focus())
              }}
            >其他回答…</button>
          )}

          {notice && <small className="island-ask-bubble__notice" role="status">{notice}</small>}

          {showActions && (
            <div className="island-ask-bubble__actions">
              {step > 0 && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    const previous = step - 1
                    setStep(previous)
                    persist(answers, previous)
                  }}
                >上一题</button>
              )}
              <button
                type="button"
                className="island-ask-bubble__primary"
                disabled={busy || !canAdvance}
                onClick={advance}
              >{busy ? '正在提交' : step + 1 < total ? '下一题' : '提交回答'}</button>
            </div>
          )}
        </>
      )}
    </div>,
    document.body,
  )
}
