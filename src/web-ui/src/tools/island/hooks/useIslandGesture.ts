import { useCallback, useEffect, useRef, useState } from 'react'
import {
  compactGestures,
  gestureById,
  islandGestureRequest,
  L3_DRAGGING_POOL,
  L3_IDLE_POOL,
  L3_LISTENING_POOL,
  L3_PROCESSING_POOL,
  L3_SPEAKING_POOLS,
  type IslandGesture,
} from '../store/islandGestures'
import type { IslandEmotion } from '../store/islandEmotion'
import { getTimelineTotalDuration } from '../store/islandGestureTimeline'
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

export interface GesturePlayback {
  action: IslandGesture
  source: 'idle' | 'voice' | 'event' | 'drag' | 'manual'
  sequence: number
  releasing?: boolean
}

export function useIslandGesture(
  level: number,
  enabled: boolean,
  attention: boolean,
  voice: IslandVoiceMode,
  voiceEmotion: IslandEmotion,
) {
  const reduced = useReducedGestureMotion()
  const [playback, setPlayback] = useState<GesturePlayback>()
  const [hovered, setHovered] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [hidden, setHidden] = useState(document.hidden)
  // 拖拽不再屏蔽动作，而是走专属拖拽池 + suppressBodyMotion（保持壳体坐标不冲突）
  const blocked = !enabled || level === 2 || hidden
  const listening = voice === 'listening' || voice === 'processing'
  const idleEligible = !blocked && !dragging && (level !== 1 || !hovered) && !attention && voice === 'idle' && !reduced
  const active = blocked || (playback?.source === 'idle' && !idleEligible) ? undefined : playback
  const suppressBodyMotion = hovered || dragging || level === 2
  const recent = useRef<string[]>([])
  const sequence = useRef(0)
  const lastProp = useRef(-Infinity)

  const pickFromPool = useCallback((pool: readonly string[]) => {
    const candidates = pool.filter(id => !recent.current.includes(id))
    const list = candidates.length > 0 ? candidates : pool
    const picked = list[Math.floor(Math.random() * list.length)]
    if (picked) recent.current = [...recent.current.slice(-2), picked]
    return picked
  }, [])

  const stop = useCallback(() => setPlayback(undefined), [])
  const release = useCallback(() => {
    setPlayback(current => {
      if (!current) return undefined
      if (current.action.tailLoop?.sustain && !current.releasing) {
        return { ...current, releasing: true }
      }
      return current
    })
  }, [])

  const play = useCallback((id: string, source: GesturePlayback['source']) => {
    const action = gestureById.get(id)
    if (!action || level === 2 || (level === 1) !== id.startsWith('L1-')) return
    const next: GesturePlayback = { action, source, sequence: ++sequence.current, releasing: false }
    setPlayback(current => {
      const priority = { idle: 0, voice: 1, event: 2, drag: 3, manual: 4 }
      if (current && !current.releasing && priority[current.source] > priority[source]) {
        return current
      }
      return next
    })
  }, [level])

  useEffect(() => {
    const sync = () => { setHidden(document.hidden); if (document.hidden) stop() }
    document.addEventListener('visibilitychange', sync)
    return () => document.removeEventListener('visibilitychange', sync)
  }, [stop])
  useEffect(() => { stop() }, [level, blocked, stop])

  // Determine whether current playback should stay in its tailLoop sustain
  const activeSustain = Boolean(
    active
    && !active.releasing
    && active.action.tailLoop?.sustain
    && (
      (active.source === 'drag' && dragging && level === 3)
      || (active.source === 'voice' && voice !== 'idle')
      || (active.source === 'event' && attention && active.action.id === '063')
    ),
  )

  // Safety fallback timer when not sustaining indefinitely (layer also calls onComplete)
  useEffect(() => {
    if (!active || activeSustain) return
    const totalMs = getTimelineTotalDuration(active.action)
    const delay = active.releasing ? 900 : totalMs + 350
    const timer = setTimeout(stop, delay)
    return () => clearTimeout(timer)
  }, [active, activeSustain, stop])

  // 1. L1 / L3 待机动作池
  useEffect(() => {
    if (!idleEligible) {
      setPlayback(current => current?.source === 'idle' ? undefined : current)
      return
    }
    let timer: ReturnType<typeof setTimeout>
    function schedule(delay: number) {
      timer = setTimeout(() => {
        const now = performance.now()
        const pool = level === 1
          ? compactGestures
          : L3_IDLE_POOL.map(id => gestureById.get(id)).filter((item): item is IslandGesture => Boolean(item))
        const candidates = pool.filter(action => !recent.current.includes(action.id)
          && (now - lastProp.current >= 60_000 || !action.frames.some(frame => frame.prop)))
        const action = candidates[Math.floor(Math.random() * candidates.length)]
        let actionMs = 0
        if (action) {
          recent.current = [...recent.current.slice(-2), action.id]
          if (action.frames.some(frame => frame.prop)) lastProp.current = now
          actionMs = getTimelineTotalDuration(action)
          play(action.id, 'idle')
        }
        schedule(actionMs + 16_000 + Math.random() * 16_000)
      }, delay)
    }
    schedule(level === 1 ? 3_500 : 7_000)
    return () => clearTimeout(timer)
  }, [idleEligible, level, play])

  // 2. L3 被拖动专属动作池
  useEffect(() => {
    if (blocked || level !== 3) return
    if (dragging) {
      play(pickFromPool(L3_DRAGGING_POOL), 'drag')
    } else {
      setPlayback(current => {
        if (current?.source !== 'drag') return current
        if (current.action.tailLoop?.sustain && !current.releasing) return { ...current, releasing: true }
        return current.releasing ? current : undefined
      })
    }
  }, [blocked, dragging, level, pickFromPool, play])

  // 3. L3 录音倾听 / 思考处理 / TTS 情绪说话动作池
  const lastEmotionRef = useRef<IslandEmotion>(voiceEmotion)
  useEffect(() => {
    if (blocked || dragging || level !== 3) return
    if (voice === 'listening') {
      play(pickFromPool(L3_LISTENING_POOL), 'voice')
    } else if (voice === 'processing') {
      play(pickFromPool(L3_PROCESSING_POOL), 'voice')
    } else if (voice === 'speaking') {
      const emotionChanged = lastEmotionRef.current !== voiceEmotion
      lastEmotionRef.current = voiceEmotion
      setPlayback(current => {
        if (current?.source === 'voice' && !current.releasing && !emotionChanged) {
          return current
        }
        const pool = L3_SPEAKING_POOLS[voiceEmotion] ?? L3_SPEAKING_POOLS.neutral
        const nextId = pickFromPool(pool)
        const action = gestureById.get(nextId)
        return action ? { action, source: 'voice', sequence: ++sequence.current, releasing: false } : current
      })
    } else {
      setPlayback(current => {
        if (current?.source !== 'voice') return current
        if (current.action.tailLoop?.sustain && !current.releasing) return { ...current, releasing: true }
        return current.releasing ? current : undefined
      })
    }
  }, [blocked, dragging, level, pickFromPool, play, voice, voiceEmotion])

  useEffect(() => {
    if (blocked || listening || level === 1) return
    if (attention) play('063', 'event')
    else release()
    return useConcierge.subscribe((state, previous) => {
      if (state.desk.tickets === previous.desk.tickets) return
      const changed = state.desk.tickets.find(ticket => !ticket.dismissed &&
        ['done', 'failed', 'stopped'].includes(ticket.phase) &&
        previous.desk.tickets.some(old => old.id === ticket.id && old.phase !== ticket.phase))
      if (changed) play(changed.phase === 'done' ? '031' : changed.phase === 'failed' ? '067' : '069', 'event')
    })
  }, [attention, blocked, level, listening, play, release])

  useEffect(() => {
    const request = (event: Event) => {
      const id = (event as CustomEvent<string>).detail
      if (!blocked && level === 3 && voice !== 'listening') play(id, 'manual')
    }
    window.addEventListener(islandGestureRequest, request)
    return () => window.removeEventListener(islandGestureRequest, request)
  }, [blocked, level, play, voice])

  return {
    active,
    sustain: activeSustain,
    releasing: Boolean(active?.releasing),
    suppressBodyMotion,
    reduced,
    stop,
    setHovered,
    setDragging,
  }
}
