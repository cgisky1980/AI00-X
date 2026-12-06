import { useEffect, useRef, useState } from 'react'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'

interface Recognition {
  lang: string; interimResults: boolean
  onresult: ((event: { results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null
  onerror: ((event: { error: string }) => void) | null
  onend: (() => void) | null
  start(): void; abort(): void
}
type VoiceWindow = Window & { SpeechRecognition?: new () => Recognition; webkitSpeechRecognition?: new () => Recognition }

export function useIslandVoice(visible: boolean, onText: (text: string) => Promise<string>) {
  const [caption, setCaption] = useState('')
  const [error, setError] = useState('')
  const [mode, setMode] = useState<'idle' | 'listening' | 'speaking'>('idle')
  const recognition = useRef<Recognition | null>(null)
  const utterance = useRef<SpeechSynthesisUtterance | null>(null)
  const callback = useRef(onText)
  const generation = useRef(0)
  callback.current = onText
  function cancel() {
    generation.current++
    const r = recognition.current
    recognition.current = null
    if (r) { r.onend = null; r.onresult = null; r.onerror = null; r.abort() }
    if (utterance.current) { utterance.current = null; window.speechSynthesis?.cancel() }
    setMode('idle')
    setCaption('')
  }
  useEffect(() => { if (!visible) cancel(); return cancel }, [visible])
  useEffect(() => {
    if (mode === 'idle') return
    const audio = useAudioPlaybackStore.getState()
    if (!audio.channels.some(c => c.state === 'Playing')) return
    const before = audio.masterVolume
    const ducked = before * 0.35
    let ended = false
    function restore() {
      const current = useAudioPlaybackStore.getState()
      if (current.masterVolume === ducked) void current.setMasterVolume(before)
    }
    void audio.setMasterVolume(ducked).then(() => { if (ended) restore() })
    return () => { ended = true; restore() }
  }, [mode !== 'idle'])
  function speak(text: string) {
    if (!window.speechSynthesis || !text) return
    const u = new SpeechSynthesisUtterance(text)
    utterance.current = u
    u.lang = 'zh-CN'
    u.onend = u.onerror = () => { if (utterance.current === u) { utterance.current = null; setMode(recognition.current ? 'listening' : 'idle') } }
    setMode('speaking')
    window.speechSynthesis.speak(u)
    startListening(true)
  }
  function listen() {
    cancel()
    startListening(false)
  }
  function startListening(duringReply: boolean) {
    setError('')
    const host = window as VoiceWindow
    const Engine = host.SpeechRecognition ?? host.webkitSpeechRecognition
    if (!Engine) { setError('当前窗口不支持系统语音识别，可以继续打字。'); return }
    const r = new Engine()
    recognition.current = r
    r.lang = 'zh-CN'
    r.interimResults = true
    r.onresult = event => {
      if (recognition.current !== r) return
      const results = Array.from(event.results)
      const text = results.map(x => x[0].transcript).join('').trim()
      const spoken = utterance.current
      if (spoken && text) {
        const normalize = (s: string) => s.replace(/[\s\p{P}]/gu, '').toLowerCase()
        if (normalize(spoken.text).includes(normalize(text))) return
        utterance.current = null
        window.speechSynthesis.cancel()
        setMode('listening')
      }
      setCaption(text)
      if (text && results.every(x => x.isFinal)) {
        cancel()
        const turn = generation.current
        void callback.current(text).then(reply => { if (generation.current === turn) speak(reply) })
      }
    }
    r.onend = () => { if (recognition.current === r) { recognition.current = null; setMode(utterance.current ? 'speaking' : 'idle') } }
    r.onerror = event => { cancel(); setError(event.error === 'not-allowed' ? '麦克风权限未开启，可以继续打字。' : '未能识别本句，请重试或打字。') }
    try { if (!duringReply) setMode('listening'); r.start() } catch { cancel(); setError('麦克风不可用，可以继续打字。') }
  }
  return { mode, error, caption, listen, cancel }
}
