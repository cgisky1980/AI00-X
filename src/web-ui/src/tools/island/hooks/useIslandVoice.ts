import { useEffect, useRef, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'
import { playReply } from './localVoice'
import { listen as listenEvent } from '@tauri-apps/api/event'

export function useIslandVoice(visible: boolean, onText: (text: string) => Promise<string>) {
  const [caption, setCaption] = useState('')
  const [error, setError] = useState('')
  const [mode, setMode] = useState<'idle' | 'listening' | 'processing' | 'speaking'>('idle')
  const session = useRef<AbortController | null>(null)
  const request = useRef(0)
  const timeout = useRef<number | undefined>(undefined)
  const callback = useRef(onText)
  callback.current = onText
  function cancel() {
    if (request.current) void invoke('set_island_voice_target', { request: request.current, clear: true }).catch(() => {})
    request.current = 0
    window.clearTimeout(timeout.current)
    session.current?.abort()
    session.current = null
    setCaption('')
    setMode('idle')
  }
  useEffect(() => { if (!visible) cancel(); return cancel }, [visible])
  const duck = mode !== 'idle'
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
    const stop = listenEvent<{ text: string | null; error: string | null; request: number }>('island_voice_result', async ({ payload }) => {
      if (closed || !request.current || payload.request !== request.current) return
      request.current = 0
      window.clearTimeout(timeout.current)
      if (payload.error || !payload.text) { cancel(); setError(payload.error ?? '没有识别到文字'); return }
      const controller = session.current
      if (!controller) return
      setCaption(payload.text)
      try {
        const reply = await callback.current(payload.text)
        if (reply && !controller.signal.aborted) { setMode('speaking'); await playReply(reply, controller.signal) }
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e))
      } finally { if (session.current === controller) cancel() }
    })
    const started = listenEvent<number>('island_voice_started', ({ payload }) => {
      if (!closed && payload === request.current) setCaption('正在收音…')
    })
    for (const subscription of [stop, started]) {
      void subscription.catch(e => { if (!closed) setError(String(e)) })
    }
    return () => {
      closed = true
      for (const subscription of [stop, started]) void subscription.then(unlisten => unlisten()).catch(() => {})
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
      setCaption('继续按住，等待录音开始…')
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
    setCaption('正在等待语音识别…')
    timeout.current = window.setTimeout(() => { cancel(); setError('没有收到识别结果，请按住至录音提示出现后再讲话。') }, 30000)
  }
  return { mode, error, caption, listen, release, cancel }
}
