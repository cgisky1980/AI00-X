import { useEffect, useRef, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'
import { playReply, prepareIslandVoice, prewarmReply } from './localVoice'
import { cleanSpeechText, emotionInstructs, emotionRates, createSpeechChunker, jevEmotion, speechLines, type IslandEmotion, type SpeechSegment } from '../store/islandEmotion'
import { getIslandPersona } from '../store/islandPersona'
import { classifyIslandEmotion } from '../store/islandDispatch'
import { listen as listenEvent } from '@tauri-apps/api/event'
import { type IntentGuess } from '../store/concierge'

export type VoiceReply = string | { text: string; speak?: boolean; handled?: boolean }
export interface VoiceOptions { requestId: string }

interface IslandVoiceResult {
  text: string | null
  error: string | null
  request: number
}

interface IslandVoiceTranscript {
  request: number
  text: string
}

export function useIslandVoice(
  visible: boolean,
  onText: (text: string, intent?: IntentGuess, options?: VoiceOptions) => Promise<VoiceReply>,
) {
  const [recordingStatus, setRecordingStatus] = useState('')
  const [transcript, setTranscript] = useState('')
  const [spokenLine, setSpokenLine] = useState('')
  const [level, setLevel] = useState(0)
  const [error, setError] = useState('')
  const [mode, setMode] = useState<'idle' | 'listening' | 'processing' | 'speaking'>('idle')
  const [emotion, setEmotion] = useState<IslandEmotion>('neutral')
  const session = useRef<AbortController | null>(null)
  const announceQueue = useRef<string[]>([])
  const deferredAnnounce = useRef<string | null>(null)
  const announcing = useRef(false)
  const request = useRef(0)
  const timeout = useRef<number | undefined>(undefined)
  const callback = useRef(onText)
  callback.current = onText
  const modeRef = useRef(mode)
  modeRef.current = mode
  function cancel(keepLine = false) {
    setLevel(0)
    if (request.current) void invoke('set_island_voice_target', { request: request.current, clear: true }).catch(() => {})
    request.current = 0
    window.clearTimeout(timeout.current)
    session.current?.abort()
    session.current = null
    announceQueue.current = []
    deferredAnnounce.current = null
    announcing.current = false
    setRecordingStatus('')
    setTranscript('')
    if (!keepLine) setSpokenLine('')
    setMode('idle')
    setEmotion('neutral')
  }
  useEffect(() => {
    if (!visible) cancel()
    else if (isTauri() && getIslandPersona().speak) {
      void prepareIslandVoice().catch(error => console.warn('灵动岛语音预热失败', error))
    }
    return cancel
  }, [visible])
  const duck = mode !== 'idle'
  const streaming = useRef(false)
  /**
   * 回复情绪：交给 JEV 情绪头（8 类 → TTS 5 类）。
   *
   * 模型已不再输出 `[neutral]` 等标签（旧协议退役），语速和情感指令统一从这里取；
   * 置信度不足或情绪头不可用时退回 neutral。
   */
  async function replyEmotion(text: string, fallback: IslandEmotion = 'neutral'): Promise<IslandEmotion> {
    try {
      const guess = await classifyIslandEmotion(text)
      const label = guess?.label
      const confidence = label ? guess?.probabilities[label] ?? 0 : 0
      return label && confidence >= 0.5 ? jevEmotion(label) : fallback
    } catch {
      return fallback
    }
  }
  async function playLine(line: SpeechSegment, signal: AbortSignal, speaker: string) {
    signal.throwIfAborted()
    // 字幕显示原文；送 TTS 前清掉会影响朗读的符号。
    const spoken = cleanSpeechText(line.text)
    setEmotion(line.emotion)
    setSpokenLine(line.text)
    if (!spoken) return
    await playReply(spoken, signal, {
      speaker,
      rate: emotionRates[line.emotion],
      instruct: emotionInstructs[line.emotion],
      onStart: () => {
        setEmotion(line.emotion)
        setSpokenLine(line.text)
      },
    })
  }
  async function playLines(text: string, signal: AbortSignal, speaker: string, fallback: IslandEmotion = 'neutral') {
    for (const line of speechLines(text, fallback)) await playLine(line, signal, speaker)
  }
  async function speak(text: string) {
    const persona = getIslandPersona()
    if (!persona.speak || !isTauri()) return
    cancel()
    const controller = new AbortController()
    session.current = controller
    setMode('speaking')
    try {
      // 情绪由 JEV 判定；没有标签也要能换语速/语气。
      const emotion = await replyEmotion(text)
      await playLines(text, controller.signal, persona.speaker, emotion)
    }
    catch (e) { if (!controller.signal.aborted) setError(String(e)) }
    finally { if (session.current === controller) cancel(!controller.signal.aborted) }
  }
  async function flushAnnouncements(controller: AbortController, speaker: string) {
    try {
      while (!controller.signal.aborted) {
        const text = announceQueue.current.shift()
        if (text === undefined) break
        await playLine({ text, emotion: 'neutral' }, controller.signal, speaker)
      }
    } catch (e) {
      announceQueue.current = []
      if (!controller.signal.aborted) setError(String(e))
    } finally {
      if (session.current === controller) {
        announcing.current = false
        cancel(!controller.signal.aborted)
      }
    }
  }
  /**
   * 口述一句界面操作进度：排队顺序播报，不打断上一条；
   * `interrupt` 清空队列立即播报（确认、停止、完成、失败必须马上听到）。
   */
  function announce(text: string, options?: { interrupt?: boolean }) {
    const persona = getIslandPersona()
    if (!persona.speak || !isTauri()) return
    const line = text.trim()
    if (!line) return
    // 按句切成 TTS 友好片段：长汇报一句一句播，字幕逐句跟随，不被长度上限截断。
    const parts = speechLines(line, 'neutral').map(segment => segment.text)
    if (!parts.length) return
    // 用户正按住说话/等转写时绝不能 cancel（会把麦克风请求一起取消，导致「停止」说不出去）；
    // 普通步骤播报让路，停止/确认/完成等关键句等这次语音输入结束再补播。
    if (request.current) {
      if (options?.interrupt) deferredAnnounce.current = line
      return
    }
    deferredAnnounce.current = null
    // CUA 跑得比语音快时的平衡：步骤进度不排队堆积。
    // 正在播上一步时，新步骤直接替换掉尚未播出的旧进度（只保留最新一条），
    // 这样最多是「当前正在念的一句 + 最新一步」；如果期间 CUA 已完成，
    // 最终汇报（interrupt）会立刻打断并清空进度队列直接汇报结果。
    const progress = !options?.interrupt
    if (progress && announcing.current) {
      const latest = parts.slice(0, 2)
      if (latest.join('\u0001') !== announceQueue.current.join('\u0001')) {
        announceQueue.current = latest
      }
      return
    }
    if (options?.interrupt || !announcing.current) cancel()
    announceQueue.current.push(...parts)
    // 最终汇报（interrupt）分段较多，放宽上限避免结尾被裁掉；
    // 普通进度最多留当前一句 + 一条待播，防止执行快时播报越积越滞后。
    const cap = options?.interrupt ? 24 : 2
    if (announceQueue.current.length > cap) announceQueue.current.splice(0, announceQueue.current.length - cap)
    if (announcing.current && session.current) return
    const controller = new AbortController()
    session.current = controller
    announcing.current = true
    setMode('speaking')
    void flushAnnouncements(controller, persona.speaker)
  }
  /**
   * 流式播报：生成与播报解耦。
   *
   * 生成侧只做切句入队，绝不等播放——模型这一句生成完立刻继续下一句；
   * 播报侧从生成列表里取句，当前句出声时就把下一句预合成好，句间不留空档。
   * 字幕仍在每句开始播报时替换，保持「说一句显示一句」。
   */
  async function speakStream(tokens: AsyncIterable<string>, speaker: string) {
    const persona = getIslandPersona()
    if (!persona.speak || !isTauri()) return
    cancel()
    const controller = new AbortController()
    session.current = controller
    streaming.current = true
    setMode('speaking')
    const signal = controller.signal
    const list: SpeechSegment[] = []
    let wake: (() => void) | undefined
    let ended = false
    // 整段回复的 JEV 情绪：首句到达时判定一次，后续句子沿用（没有标签可用了）。
    let defaultEmotion: IslandEmotion | undefined
    const notify = () => { const resume = wake; wake = undefined; resume?.() }
    const enqueue = (line: SpeechSegment) => { list.push(line); notify() }
    const onAbort = () => notify()
    signal.addEventListener('abort', onAbort, { once: true })
    // 生成侧：token 到了就切句入队，不等播放，模型可以一直往下生成。
    const produce = (async () => {
      const chunker = createSpeechChunker()
      try {
        for await (const token of tokens) {
          if (signal.aborted) return
          for (const line of chunker.push(token)) enqueue(line)
        }
        for (const line of chunker.flush()) enqueue(line)
      } catch {
        // token 流异常：已经生成的句子照常播完。
      } finally {
        ended = true
        notify()
      }
    })()
    try {
      for (;;) {
        if (signal.aborted) break
        const line = list.shift()
        if (!line) {
          if (ended) break
          await new Promise<void>(resolve => { wake = resolve })
          continue
        }
        // 当前句出声的同时把下一句合成好，播放时直接从缓存取，句间无缝。
        // 预合成必须用与播放相同的清理后文本，才能命中缓存。
        if (!defaultEmotion) defaultEmotion = await replyEmotion(line.text)
        // 旧消息里的显式标签仍然尊重；没有标签的句子用 JEV 判定的情绪。
        const effective: SpeechSegment = line.emotion === 'neutral'
          ? { ...line, emotion: defaultEmotion }
          : line
        const next = list[0]
        if (next) {
          const nextEmotion = next.emotion === 'neutral' ? defaultEmotion : next.emotion
          void prewarmReply(cleanSpeechText(next.text), speaker, emotionInstructs[nextEmotion])
        }
        await playLine(effective, signal, speaker)
      }
    } catch (e) {
      if (!signal.aborted) setError(String(e))
    } finally {
      signal.removeEventListener('abort', onAbort)
      // 播放提前结束时生成侧会自己收尾；它只在 token 到达时工作，不阻塞。
      void produce
      streaming.current = false
      if (session.current === controller) cancel(!signal.aborted)
    }
  }
  useEffect(() => {
    if (!duck) return
    const audio = useAudioPlaybackStore.getState()
    if (!audio.channels.some(c => c.state === 'Playing')) return
    const before = audio.masterVolume
    const reduced = before * 0.35
    let ended = false
    function restore() {
      const current = useAudioPlaybackStore.getState()
      if (current.masterVolume === reduced) void current.setMasterVolume(before)
    }
    void audio.setMasterVolume(reduced).then(() => { if (ended) restore() })
    return () => { ended = true; restore() }
  }, [duck])
  useEffect(() => {
    if (!visible || !isTauri()) return
    let closed = false
    const meter = listenEvent<[number, number]>('island_voice_level', ({ payload: [id, value] }) => {
      if (!closed && request.current === id) setLevel(value)
    })
    async function acceptTranscript(id: number, transcript: string) {
      request.current = 0
      window.clearTimeout(timeout.current)
      const controller = session.current
      if (!controller) return
      setTranscript(transcript)
      setMode('processing')
      try {
        const reply = await callback.current(transcript, undefined, { requestId: 'voice-' + id })
        const text = typeof reply === 'string' ? reply : reply.text
        const speak = typeof reply === 'string' || reply.speak !== false
        const persona = getIslandPersona()
        if (text && speak && persona.speak && !controller.signal.aborted) {
          setMode('speaking')
          if (!controller.signal.aborted) await playLines(text, controller.signal, persona.speaker)
        }
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e))
      } finally {
        const pending = deferredAnnounce.current
        deferredAnnounce.current = null
        if (session.current === controller) cancel(!controller.signal.aborted)
        if (pending) announce(pending, { interrupt: true })
      }
    }
    const transcript = listenEvent<IslandVoiceTranscript>('island_voice_transcript', ({ payload }) => {
      if (closed || !request.current || payload.request !== request.current) return
      void acceptTranscript(payload.request, payload.text)
    })
    const stop = listenEvent<IslandVoiceResult>('island_voice_result', ({ payload }) => {
      if (closed) return
      if (!request.current || payload.request !== request.current) return
      if (payload.error || !payload.text) { cancel(); setError(payload.error ?? '没有识别到文字'); return }
      void acceptTranscript(payload.request, payload.text)
    })
    const started = listenEvent<number>('island_voice_started', ({ payload }) => {
      if (!closed && payload === request.current) setRecordingStatus('正在听')
    })
    for (const subscription of [transcript, stop, started]) {
      void subscription.catch(e => { if (!closed) setError(String(e)) })
    }
    return () => {
      closed = true
      for (const subscription of [transcript, stop, started, meter]) void subscription.then(unlisten => unlisten()).catch(() => {})
    }
  }, [visible])
  async function listen() {
    cancel()
    setError('')
    if (!isTauri()) { setError('请在 Ai00-X 桌面端使用本地语音。'); return }
    const controller = new AbortController()
    session.current = controller
    const id = crypto.getRandomValues(new Uint32Array(1))[0] || 1
    request.current = id
    try {
      setMode('listening')
      setRecordingStatus('继续按住，等待录音开始…')
      await invoke('set_island_voice_target', { request: id, clear: false })
      if (controller.signal.aborted || request.current !== id) {
        await invoke('set_island_voice_target', { request: id, clear: true })
      }
    } catch (e) {
      if (session.current === controller) { cancel(); setError(String(e)) }
    }
  }
  function release() {
    if (!request.current) return
    void invoke('set_island_voice_target', { request: request.current, clear: true }).catch(() => {})
    setMode('processing')
    timeout.current = window.setTimeout(() => { cancel(); setError('没有收到识别结果，请按住至录音提示出现后再讲话。') }, 30000)
  }
  function stopSpeaking() {
    cancel()
    // 生成还在跑就一起停，避免后台继续推理。
    if (streaming.current) void invoke('rwkv_chat_stream_cancel').catch(() => {})
  }
  return { mode, level, emotion, error, recordingStatus, transcript, spokenLine, listen, release, cancel, stopSpeaking, speak, speakStream, announce }
}
