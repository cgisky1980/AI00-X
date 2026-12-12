import { useEffect, useRef, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'
import { playReply, prepareIslandVoice } from './localVoice'
import { emotionInstructs, emotionRates, speechLines, type IslandEmotion } from '../store/islandEmotion'
import { getIslandPersona } from '../store/islandPersona'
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
  const ackSession = useRef<AbortController | null>(null)
  const ackDone = useRef<Promise<void> | null>(null)
  const request = useRef(0)
  const timeout = useRef<number | undefined>(undefined)
  const callback = useRef(onText)
  callback.current = onText
  const modeRef = useRef(mode)
  modeRef.current = mode
  function cancel() {
    setLevel(0)
    if (request.current) void invoke('set_island_voice_target', { request: request.current, clear: true }).catch(() => {})
    request.current = 0
    window.clearTimeout(timeout.current)
    session.current?.abort()
    session.current = null
    ackSession.current?.abort()
    ackSession.current = null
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
  async function playLines(text: string, signal: AbortSignal, speaker: string, fallback: IslandEmotion = 'neutral') {
    for (const line of speechLines(text, fallback)) {
      signal.throwIfAborted()
      await playReply(line.text, signal, {
        speaker,
        rate: emotionRates[line.emotion],
        instruct: emotionInstructs[line.emotion],
        onStart: () => {
          setEmotion(line.emotion)
          setSpokenLine(line.text)
        },
      })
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
  /**
   * 语音转写后先播一句承接短句，不打断当前处理会话。
   * 只做填充静默，不承诺结果；失败静默忽略。
   */
  async function speakAck(text: string) {
    const persona = getIslandPersona()
    if (!persona.speak || !isTauri() || modeRef.current === 'listening' || modeRef.current === 'speaking') return
    ackSession.current?.abort()
    const controller = new AbortController()
    ackSession.current = controller
    const task = (async () => {
      try { await playLines(text, controller.signal, persona.speaker, 'happy') }
      catch { /* filler is best-effort */ }
      finally { if (ackSession.current === controller) ackSession.current = null }
    })()
    ackDone.current = task
    await task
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
          // 先让承接短句播完，避免与最终回答叠音。
          await ackDone.current?.catch(() => {})
          if (!controller.signal.aborted) await playLines(text, controller.signal, persona.speaker)
        }
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e))
      } finally { if (session.current === controller) cancel() }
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
  }
  return { mode, level, emotion, error, recordingStatus, transcript, spokenLine, listen, release, cancel, stopSpeaking, speak, speakAck }
}
