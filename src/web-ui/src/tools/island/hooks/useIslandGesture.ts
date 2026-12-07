import { useCallback, useEffect, useRef, useState } from 'react'
import { compactGestures, gestureById, islandGestureRequest, islandGestures, type IslandGesture } from '../store/islandGestures'
import { useConcierge } from '../store/conciergeStore'
import type { IslandVoiceMode } from '../components/IslandChat'

export function useReducedGestureMotion() {
  const [reduced, setReduced] = useState(() => {
    return document.documentElement.dataset.motion === 'reduced' || matchMedia('(prefers-reduced-motion: reduce)').matches
  })
  useEffect(() => {
    const media = matchMedia('(prefers-reduced-motion: reduce)')
    const sync = () => setReduced(media.matches || document.documentElement.dataset.motion === 'reduced')
    const observer = new MutationObserver(sync)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-motion'] })
    media.addEventListener('change', sync)
    return () => { observer.disconnect(); media.removeEventListener('change', sync) }
  }, [])
  return reduced
}

export interface GesturePlayback { action: IslandGesture; source: 'idle' | 'voice' | 'event' | 'manual'; sequence: number }

export function useIslandGesture(level: number, enabled: boolean, attention: boolean, voice: IslandVoiceMode, speakingGesture: string) {
  const reduced = useReducedGestureMotion()
  const [playback, setPlayback] = useState<GesturePlayback>()
  const [hovered, setHovered] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [hidden, setHidden] = useState(document.hidden)
  const blocked = !enabled || level === 2 || hidden || dragging
  const listening = voice === 'listening' || voice === 'processing'
  const idleEligible = !blocked && (level !== 1 || !hovered) && !attention && voice === 'idle' && !reduced
  const active = blocked || (playback?.source === 'idle' && !idleEligible) ? undefined : playback
  const recent = useRef<string[]>([])
  const sequence = useRef(0)
  const lastProp = useRef(-Infinity)
  const stop = useCallback(() => setPlayback(undefined), [])

  const play = useCallback((id: string, source: GesturePlayback['source']) => {
    const action = gestureById.get(id)
    if (!action || level === 2 || (level === 1) !== id.startsWith('L1-')) return
    const next = { action, source, sequence: ++sequence.current }
    setPlayback(current => {
      const priority = { idle: 0, voice: 1, event: 2, manual: 3 }
      return current && priority[current.source] > priority[source] ? current : next
    })
  }, [level])

  useEffect(() => {
    const sync = () => { setHidden(document.hidden); if (document.hidden) stop() }
    document.addEventListener('visibilitychange', sync)
    return () => document.removeEventListener('visibilitychange', sync)
  }, [stop])
  useEffect(() => { stop() }, [level, blocked, stop])
  useEffect(() => {
    if (!active) return
    const timer = setTimeout(stop, active.action.duration)
    return () => clearTimeout(timer)
  }, [active, stop])

  useEffect(() => {
    if (!idleEligible) {
      setPlayback(current => current?.source === 'idle' ? undefined : current)
      return
    }
    let timer: ReturnType<typeof setTimeout>
    function schedule(delay: number) {
      timer = setTimeout(() => {
        const now = performance.now()
        const pool = level === 1 ? compactGestures : islandGestures.filter(action => action.id >= '071' && action.id <= '080')
        const candidates = pool.filter(action => !recent.current.includes(action.id)
          && (now - lastProp.current >= 60_000 || !action.frames.some(frame => frame.prop)))
        const action = candidates[Math.floor(Math.random() * candidates.length)]
        if (action) {
          recent.current = [...recent.current.slice(-1), action.id]
          if (action.frames.some(frame => frame.prop)) lastProp.current = now
          play(action.id, 'idle')
        }
        schedule(18_000 + Math.random() * 18_000)
      }, delay)
    }
    schedule(level === 1 ? 3_500 : 7_000)
    return () => clearTimeout(timer)
  }, [idleEligible, level, play])

  useEffect(() => {
    if (blocked || level !== 3) return
    if (listening) {
      stop()
      play(voice === 'listening' ? '011' : '021', 'voice')
    } else if (voice === 'speaking') play(speakingGesture, 'voice')
    else setPlayback(current => current?.source === 'voice' ? undefined : current)
    // Select one emphasis gesture when entering speaking, rather than one per TTS sentence.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voice, level, blocked, listening, play, stop])

  useEffect(() => {
    if (blocked || listening || level === 1) return
    if (attention) play('063', 'event')
    return useConcierge.subscribe((state, previous) => {
      if (state.desk.tickets === previous.desk.tickets) return
      const changed = state.desk.tickets.find(ticket => !ticket.dismissed &&
        ['done', 'failed', 'stopped'].includes(ticket.phase) &&
        previous.desk.tickets.some(old => old.id === ticket.id && old.phase !== ticket.phase))
      if (changed) play(changed.phase === 'done' ? '031' : changed.phase === 'failed' ? '067' : '069', 'event')
    })
  }, [attention, blocked, level, listening, play])

  useEffect(() => {
    const request = (event: Event) => {
      const id = (event as CustomEvent<string>).detail
      if (!blocked && level === 3 && voice !== 'listening') play(id, 'manual')
    }
    window.addEventListener(islandGestureRequest, request)
    return () => window.removeEventListener(islandGestureRequest, request)
  }, [blocked, level, play, voice])

  return { active, reduced, setHovered, setDragging }
}
