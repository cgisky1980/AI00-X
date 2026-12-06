import React, { useEffect, useRef, useCallback } from 'react'
import { createPortal } from 'react-dom'
import { emit } from '@tauri-apps/api/event'
import { useIslandStore } from '../store/islandStore'
import { useAudioPlaybackStore } from '../../vrm/store/audioPlaybackStore'
import { MusicActivity } from './activities/MusicActivity'
import { NetworkRadio, RadioIslandRow, useRadioState } from '../../music-window/NetworkRadio'
import { useI18n } from '@/infrastructure/i18n'
import { ToolsActivity } from './activities/ToolsActivity'
import { AudioLines, Volume2, VolumeX } from 'lucide-react'
import { useHorizontalScroll } from '../hooks/useHorizontalScroll'
import { SoundIcon, soundIdFromPath } from '../../music-window/SoundIcon'
import { SfxSection } from '../../music-window/SfxSection'
import { WindowAPI } from '@/infrastructure/windows/WindowAPI'
import { refreshRegions } from '../../../infrastructure/overlay'
import { IslandEyes } from './activities/IslandEyes'
import { IslandChat } from './IslandChat'
import { attention } from '../store/concierge'
import { useConcierge } from '../store/conciergeStore'
import './DynamicIsland.scss'

export const DynamicIsland: React.FC = () => {
  const { t } = useI18n('vrm')
  const radio = useRadioState()
  const tickets = useConcierge(s => s.desk.tickets)
  const pending = tickets.filter(attention)
  const [target, select] = React.useState<string>()
  const eyes = useRef<HTMLButtonElement>(null)
  const hasOtherBgm = useAudioPlaybackStore((s) => s.channels.some((channel) => channel.kind === 'Bgm' && channel.state !== 'Stopped' && channel.duration_secs > 0))
  const channels = useAudioPlaybackStore((s) => s.channels)
  const scroll = useHorizontalScroll()
  const sfxVolume = useAudioPlaybackStore((s) => s.sfxVolume)
  const setSfxVolume = useAudioPlaybackStore((s) => s.setSfxVolume)
  const toggleSfxMute = useAudioPlaybackStore((s) => s.toggleSfxMute)
  const stopSound = useAudioPlaybackStore((s) => s.stopChannel)
  const playingSounds = channels.filter((channel) => channel.kind === 'Sfx' && channel.state === 'Playing')
  const state = useIslandStore((s) => s.state)
  const setState = useIslandStore((s) => s.setState)
  const setOverlayExpanded = useAudioPlaybackStore(
    (s) => s.setOverlayExpanded
  )
  const isPlaying = useAudioPlaybackStore((s) =>
    s.channels.some((c) => c.state === 'Playing')
  )

  const hoverTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const expansionTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const islandRef = useRef<HTMLDivElement>(null)
  const centerRef = useRef(0.5)
  const dragRef = useRef<{ id: number; startX: number; center: number; moved: boolean } | null>(null)
  const suppressClick = useRef(false)

  useEffect(() => {
    const island = islandRef.current
    if (!island) return
    const position = () => {
      const half = island.offsetWidth / 2
      const left = Math.max(half, Math.min(window.innerWidth - half, centerRef.current * window.innerWidth))
      island.style.left = `${left}px`
      refreshRegions()
    }
    const observer = new ResizeObserver(position)
    observer.observe(island)
    window.addEventListener('resize', position)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', position)
    }
  }, [])

  function startDrag(event: React.PointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || !event.isPrimary || !islandRef.current) return
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current)
    if (expansionTimerRef.current) clearTimeout(expansionTimerRef.current)
    suppressClick.current = false
    const rect = islandRef.current.getBoundingClientRect()
    dragRef.current = { id: event.pointerId, startX: event.clientX, center: rect.left + rect.width / 2, moved: false }
    if (event.target instanceof Element) event.target.setPointerCapture(event.pointerId)
  }

  function moveDrag(event: React.PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current
    const island = islandRef.current
    if (!drag || drag.id !== event.pointerId || !island) return
    const dx = event.clientX - drag.startX
    if (!drag.moved && Math.abs(dx) < 6) return
    drag.moved = true
    suppressClick.current = true
    const half = island.offsetWidth / 2
    const center = Math.max(half, Math.min(window.innerWidth - half, drag.center + dx))
    centerRef.current = center / window.innerWidth
    island.style.left = `${center}px`
    refreshRegions()
  }

  function endDrag(event: React.PointerEvent<HTMLDivElement>) {
    if (dragRef.current?.id === event.pointerId) dragRef.current = null
  }

  // Sync island expanded state with audioPlaybackStore for polling
  useEffect(() => {
    setOverlayExpanded(state !== 'compact')
  }, [state, setOverlayExpanded])

  // Refresh no-penetrate regions after the 0.45s CSS transition completes.
  useEffect(() => {
    const timer = setTimeout(() => refreshRegions(), 500)
    return () => clearTimeout(timer)
  }, [state])

  useEffect(() => () => {
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current)
    if (expansionTimerRef.current) clearTimeout(expansionTimerRef.current)
  }, [])

  const onMouseEnter = () => {
    if (dragRef.current) return
    if (expansionTimerRef.current) clearTimeout(expansionTimerRef.current)
    if (state === 'compact') hoverTimerRef.current = setTimeout(() => setState('expanded'), 300)
  }

  const onMouseLeave = (event: React.MouseEvent<HTMLDivElement>) => {
    if (dragRef.current) return
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current)
    const island = event.currentTarget
    if (state === 'expanded') expansionTimerRef.current = setTimeout(() => {
      if (island.dataset.panel === 'chat') return
      if (island.querySelector('.network-radio__search-form :is(input, select):focus')) return
      setState('compact')
    }, 300)
  }

  const openMusicWindow = useCallback(() => {
    WindowAPI.open('music')
      .then(() => new Promise((resolve) => setTimeout(resolve, 800)))
      .then(() => emit('music://navigate', { section: 'online' })).catch((e) =>
      console.error('[DynamicIsland] open music window failed:', e),
    )
  }, [])
  const [panel, setPanel] = React.useState<'sounds' | 'radio' | 'tools' | 'chat' | null>(null)
  const overview = state === 'expanded' && !panel
  const soundsOpen = panel === 'sounds'
  function openPanel(next: NonNullable<typeof panel>) {
    if (expansionTimerRef.current) clearTimeout(expansionTimerRef.current)
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current)
    setState('expanded')
    setSoundsTouched(true)
    setPanel(next)
  }
  const [soundsTouched, setSoundsTouched] = React.useState(false)
  useEffect(() => {
    if (state !== 'expanded') { setPanel(null); setSoundsTouched(false) }
    const timer = setTimeout(refreshRegions, 500)
    return () => clearTimeout(timer)
  }, [state, panel])

  const stateClass = `dynamic-island--${state}`
  const playingClass = isPlaying ? ' dynamic-island--playing' : ''

  return createPortal(
    <>
      <div
        ref={islandRef}
        className={`dynamic-island no-penetrate ${stateClass}${playingClass}`}
        data-sounds-open={state === 'expanded' && panel !== null}
        data-sounds-touched={soundsTouched}
        onMouseEnter={onMouseEnter}
        onMouseLeave={onMouseLeave}
        data-level={state === 'compact' ? 1 : panel ? 3 : 2}
        data-panel={panel}
        onKeyDown={e => { if (e.key === 'Escape') { if (panel) { setPanel(null); requestAnimationFrame(() => eyes.current?.focus()) } else setState('compact') } }}
      >
        {/* Single-page three-row layout: music / sfx / tools dock all
            rendered at once in the expanded panel. The Tools row hosts
            the plugin extension slot #ai00-island-slot, which stays in
            the DOM permanently — the plugin runtime discovers it once
            at startup and must not lose it. */}
        <div className="dynamic-island__content">
          <div className="dynamic-island__rows">
            <div className="island-level-head" onPointerDown={startDrag} onPointerMove={moveDrag}
              onPointerUp={endDrag} onPointerCancel={endDrag} onLostPointerCapture={endDrag}
              onClickCapture={event => {
                if (event.detail && suppressClick.current) {
                  suppressClick.current = false
                  event.stopPropagation()
                }
              }}>
              {panel === 'chat' ? <><IslandEyes playing={isPlaying}/><button className="island-chat-exit" type="button"
                onPointerDown={e => e.stopPropagation()} onClick={() => { setPanel(null); requestAnimationFrame(() => eyes.current?.focus()) }}>退出</button></> :
              <button ref={eyes} type="button" className="island-eyes-action" aria-label={panel ? '返回功能组' : '开启总管家'}
                onFocus={() => { if (state === 'compact' && !dragRef.current) setState('expanded') }}
                onClick={() => panel ? setPanel(null) : openPanel('chat')}><IslandEyes playing={isPlaying} /></button>}
              {panel && panel !== 'chat' && <strong>{{radio:'音乐电台', sounds:'环境音效', tools:'工具'}[panel]}</strong>}
              {!panel && pending.length > 0 && <button className="island-alert" onClick={() => { select(pending[0].id); openPanel('chat') }}>需要你 · {pending.length}</button>}
            </div>
            {(overview || panel === 'radio') && <div className="dynamic-island__row dynamic-island__row--music">
              {hasOtherBgm && radio.status === 'idle' ? <MusicActivity onOpenWindow={openMusicWindow} /> : <RadioIslandRow onBrowse={overview ? () => openPanel('radio') : undefined} />}
            </div>}
            {state === 'expanded' && panel === 'radio' && <section id="island-radio-cards" className="island-sound-panel" aria-label={t('networkRadio.title')} onClick={event => event.stopPropagation()}>
              <NetworkRadio island />
            </section>}
            <div hidden={!overview && !soundsOpen} className="dynamic-island__row dynamic-island__row--sfx">
              {state === 'expanded' && <div className="dynamic-island__shortcuts" onClick={(event) => event.stopPropagation()}>
                <button type="button" className="dynamic-island__sounds-button" aria-label={t('networkRadio.effects')} aria-expanded={soundsOpen} onClick={() => soundsOpen ? setPanel(null) : openPanel('sounds')}><AudioLines size={20} aria-hidden="true" /></button>
                <div className="dynamic-island__playing-sounds" ref={scroll.ref} onMouseDown={scroll.onMouseDown}
                  onMouseMove={scroll.onMouseMove} onMouseUp={scroll.onMouseUp} onMouseLeave={scroll.onMouseLeave}
                  onWheel={scroll.onWheel}>{playingSounds.length === 0 && <small className="dynamic-island__sounds-empty">{t('networkRadio.noAmbient')}</small>}{playingSounds.map((channel) => (
                  <button key={channel.id} type="button" title={t('audio.list.stop') + ' · ' + soundIdFromPath(channel.source_path)} aria-label={t('audio.list.stop') + ' · ' + soundIdFromPath(channel.source_path)}
                    onClick={(event) => { if (!event.detail || !scroll.didDrag.current) void stopSound(channel.id) }}>
                    <SoundIcon soundId={soundIdFromPath(channel.source_path)} size={20} />
                  </button>
                ))}</div>
                <div className="dynamic-island__sound-level">
                  <button type="button" onClick={toggleSfxMute} aria-pressed={sfxVolume === 0} aria-label={t(sfxVolume > 0 ? 'audio.nowPlaying.mute' : 'audio.nowPlaying.unmute')}>
                    {sfxVolume > 0 ? <Volume2 size={16} /> : <VolumeX size={16} />}
                  </button>
                  <input type="range" min={0} max={1} step={0.01} value={sfxVolume}
                    aria-label={t('networkRadio.effects') + ' · ' + t('audio.list.volume')}
                    onChange={(event) => void setSfxVolume(event.currentTarget.valueAsNumber)} />
                </div>

              </div>}
            </div>
            {state === 'expanded' && soundsOpen && <section id="island-sound-cards" className="island-sound-panel" aria-label={t('networkRadio.effects')} onClick={(event) => event.stopPropagation()}>
              <SfxSection />
            </section>}
            <IslandChat visible={panel === 'chat'} target={target} select={select} />
            <div hidden={!overview && panel !== 'tools'} className="dynamic-island__row dynamic-island__row--tools">
              <ToolsActivity />
            </div>
          </div>
        </div>
      </div>
    </>,
    document.body
  )
}
