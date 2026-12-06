import { useEffect, useRef, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'
import { playReply, recordUtterance } from './localVoice'

export function useIslandVoice(visible: boolean, onText: (text: string) => Promise<string>) {
  const [caption, setCaption] = useState('')
  const [error, setError] = useState('')
  const [mode, setMode] = useState<'idle' | 'listening' | 'processing' | 'speaking'>('idle')
  const session = useRef<AbortController | null>(null)
  const callback = useRef(onText)
  callback.current = onText
  function cancel() {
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
  const held = useRef<AbortController | null>(null)
  async function listen() {
    if (held.current && !held.current.signal.aborted) return
    cancel()
    setError('')
    if (!isTauri()) { setError('请在 Ai00-X 桌面端使用本地语音。'); return }
    const controller = new AbortController()
    const release = new AbortController()
    session.current = controller
    held.current = release
    const signal = controller.signal
    try {
      setMode('listening')
      const pcm = await recordUtterance(signal, release.signal)
      signal.throwIfAborted()
      setMode('processing')
      setCaption('正在识别…')
      const text = (await invoke<string>('transcribe_voice_pcm', pcm.buffer as ArrayBuffer)).trim()
      signal.throwIfAborted()
      if (!text) throw new Error('没有识别到文字')
      setCaption(text)
      const reply = await callback.current(text)
      signal.throwIfAborted()
      if (reply) { setMode('speaking'); await playReply(reply, signal) }
    } catch (e) {
      if (!signal.aborted) setError(e instanceof Error ? e.message : String(e))
    } finally {
      if (held.current === release) held.current = null
      if (session.current === controller) cancel()
    }
  }
  return { mode, error, caption, listen, release: () => held.current?.abort(), cancel }
}
