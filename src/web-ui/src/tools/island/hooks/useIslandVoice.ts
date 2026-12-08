import { recordIslandIntent } from '../store/islandDiagnostics'
import { useEffect, useRef, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'
import { playReply, prepareIslandVoice } from './localVoice'
import { emotionRates, speechLines, type IslandEmotion } from '../store/islandEmotion'
import { getIslandPersona } from '../store/islandPersona'
import { listen as listenEvent } from '@tauri-apps/api/event'
import { intentFromVoice, type IntentGuess, type VoiceIntentPayload } from '../store/concierge'

export type VoiceReply = string | { text: string; speak?: boolean; handled?: boolean }
export interface VoiceOptions { localOnly?: boolean; requestId: string }

interface IslandVoiceResult {
  text: string | null
  error: string | null
  request: number
  intent?: VoiceIntentPayload | null
  intent_error?: string | null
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
  const [intentError, setIntentError] = useState('')
  const [mode, setMode] = useState<'idle' | 'listening' | 'processing' | 'speaking'>('idle')
  const [emotion, setEmotion] = useState<IslandEmotion>('neutral')
  const session = useRef<AbortController | null>(null)
  const request = useRef(0)
  const timeout = useRef<number | undefined>(undefined)
  const early = useRef(new Map<number, Promise<boolean>>())
  const callback = useRef(onText)
  callback.current = onText
  function cancel() {
    setLevel(0)
    if (request.current) void invoke('set_island_voice_target', { request: request.current, clear: true }).catch(() => {})
    request.current = 0
    window.clearTimeout(timeout.current)
    early.current.clear()
    session.current?.abort()
    session.current = null
    setRecordingStatus('')
    setTranscript('')
    setSpokenLine('')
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
  async function playLines(text: string, signal: AbortSignal, speaker: string) {
    for (const line of speechLines(text)) {
      signal.throwIfAborted()
      await playReply(line.text, signal, { speaker, rate: emotionRates[line.emotion], onStart: () => {
        setEmotion(line.emotion)
        setSpokenLine(line.text)
      } })
    }
  }
  async function speak(text: string) {
    const persona = getIslandPersona()
    if (!persona.speak || !isTauri()) return
    cancel()
    const controller = new AbortController()
    session.current = controller
    setMode('speaking')
    try { await playLines(text, controller.signal, persona.speaker) }
    catch (e) { if (!controller.signal.aborted) setError(String(e)) }
    finally { if (session.current === controller) cancel() }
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
    const shadow = listenEvent<VoiceIntentPayload>('island_jev_shadow', ({ payload }) => {
      if (!closed) recordIslandIntent({ source: 'JEV 二级观察', label: payload.label,
        confidence: payload.probabilities[payload.label] ?? 0, latencyMs: payload.latency_ms })
    })
    const transcript = listenEvent<IslandVoiceTranscript>('island_voice_transcript', ({ payload }) => {
      if (closed || !request.current || payload.request !== request.current) return
      const controller = session.current
      if (!controller) return
      // 只显示识别器真实返回的转写，不伪造中间文字。
      setTranscript(payload.text)
      setMode(current => current === 'speaking' ? current : 'processing')
      const task = (async () => {
        try {
          const reply = await callback.current(payload.text, undefined, { localOnly: true, requestId: 'voice-' + payload.request })
          const text = typeof reply === 'string' ? reply : reply.text
          const handled = typeof reply !== 'string' && reply.handled === true
          const speak = typeof reply === 'string' || reply.speak !== false
          const persona = getIslandPersona()
          if (handled && text && speak && persona.speak && !controller.signal.aborted) {
            setMode('speaking')
            await playLines(text, controller.signal, persona.speaker)
          }
          if (handled && !controller.signal.aborted && session.current === controller) {
            cancel()
          }
          return handled
        } catch (e) {
          if (!controller.signal.aborted) setError(String(e))
          return false
        }
      })()
      early.current.set(payload.request, task)
    })
    const stop = listenEvent<IslandVoiceResult>('island_voice_result', async ({ payload }) => {
      if (closed || !request.current || payload.request !== request.current) return
      const earlyTask = early.current.get(payload.request)
      if (earlyTask) {
        const handled = await earlyTask
        early.current.delete(payload.request)
        // 本地启动/守卫已经处理并播报；迟到的 JEV 结果不再分发。
        if (handled) return
      }
      if (closed || !request.current || payload.request !== request.current) return
      request.current = 0
      window.clearTimeout(timeout.current)
      if (payload.intent_error) setIntentError(payload.intent_error)
      if (payload.error || !payload.text) { cancel(); setError(payload.error ?? '没有识别到文字'); return }
      const controller = session.current
      if (!controller) return
      setTranscript(payload.text)
      try {
        const reply = await callback.current(payload.text, intentFromVoice(payload.intent), { requestId: 'voice-' + payload.request })
        const text = typeof reply === 'string' ? reply : reply.text
        const speak = typeof reply === 'string' || reply.speak !== false
        const persona = getIslandPersona()
        if (text && speak && persona.speak && !controller.signal.aborted) {
          setMode('speaking')
          await playLines(text, controller.signal, persona.speaker)
        }
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e))
      } finally { if (session.current === controller) cancel() }
    })
    const started = listenEvent<number>('island_voice_started', ({ payload }) => {
      if (!closed && payload === request.current) setRecordingStatus('正在听')
    })
    for (const subscription of [transcript, stop, started, shadow]) {
      void subscription.catch(e => { if (!closed) setError(String(e)) })
    }
    return () => {
      closed = true
      for (const subscription of [transcript, stop, started, shadow, meter]) void subscription.then(unlisten => unlisten()).catch(() => {})
    }
  }, [visible])
  async function listen() {
    cancel()
    setError('')
    setIntentError('')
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
  }
  return { mode, level, emotion, error, intentError, recordingStatus, transcript, spokenLine, listen, release, cancel, stopSpeaking, speak }
}
