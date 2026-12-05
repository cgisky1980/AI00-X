import { useRef, useEffect, useState, type FormEvent } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { create } from 'zustand'
import { Volume2, VolumeX, Heart, Pause, Play, Radio, RotateCw, Search } from 'lucide-react'
import { useI18n } from '@/infrastructure/i18n'
import './NetworkRadio.scss'
import { radioRegions as directoryRegions, radioGenres } from './radioFilters'
import { useAudioSpectrum, sampleSpectrum } from '../vrm/hooks/useAudioSpectrum'

interface Station {
  id: string
  name: string
  url: string
  genre: string
  country: string
}

interface RadioState {
  station: Station | null
  status: 'idle' | 'connecting' | 'reconnecting' | 'live' | 'paused' | 'error'
  volume: number
}

const featured: Station[] = [
  { id: 'ef52b56c-6830-4346-b4d3-e42e5ae5d928', name: 'laut.fm / lofi', url: 'https://stream.laut.fm/lofi', genre: 'Lo-Fi · Hip Hop', country: 'Germany' },
  { id: 'groove-salad', name: 'Groove Salad', url: 'https://ice2.somafm.com/groovesalad-128-mp3', genre: 'Ambient · Downtempo', country: 'United States' },
  { id: 'sonic-universe', name: 'Sonic Universe', url: 'https://ice2.somafm.com/sonicuniverse-128-mp3', genre: 'Jazz · Experimental', country: 'United States' },
  ...[
    ['dronezone', 'Drone Zone', 'Ambient · Space'],
    ['folkfwd', 'Folk Forward', 'Folk · Acoustic'],
    ['indiepop', 'Indie Pop Rocks!', 'Indie · Pop'],
    ['secretagent', 'Secret Agent', 'Lounge · Cinematic'],
    ['beatblender', 'Beat Blender', 'Deep House · Downtempo'],
    ['lush', 'Lush', 'Electronic · Vocals'],
    ['spacestation', 'Space Station Soma', 'Space · Electronica'],
    ['defcon', 'DEF CON Radio', 'Electronic · Underground'],
  ].map(([id, name, genre]) => ({ id, name, genre, country: 'United States', url: `https://ice2.somafm.com/${id}-128-mp3` })),
]

const lastStationKey = 'ai00-x:radio-last-station'

function readLastStation(): Station | null {
  try {
    const station = JSON.parse(localStorage.getItem(lastStationKey) ?? 'null')
    return station && ['id', 'name', 'url', 'genre', 'country'].every(key => typeof station[key] === 'string') ? station : null
  } catch {
    return null
  }
}

const useRadio = create<RadioState>(() => ({ station: null, status: 'idle', volume: 1 }))
let lastStation = readLastStation()

function syncRadioState(state: RadioState) {
  if (state.status === 'live' && state.station) {
    lastStation = state.station
    try {
      localStorage.setItem(lastStationKey, JSON.stringify(state.station))
    } catch (error) {
      console.warn('[Radio] Failed to remember station', error)
    }
  }
  useRadio.setState(state)
}
let initialized = false

const radioRegions: Record<string, string> = {
  CN: 'China', TW: 'Taiwan', HK: 'Hong Kong', JP: 'Japan',
  US: 'United States', GB: 'United Kingdom', CA: 'Canada', AU: 'Australia',
}

function stationRegion(locale: string) {
  const { region, language } = new Intl.Locale(locale).maximize()
  return radioRegions[region ?? ''] ?? ({ zh: 'China', en: 'United States', ja: 'Japan' } as Record<string, string>)[language] ?? ''
}

function directoryStations(country: string, genre = '', name = '') {
  return invoke<Station[]>('radio_directory', { name, country, genre })
}

function uniqueStations(items: Station[], limit: number) {
  const urls = new Set<string>()
  return items.filter(item => {
    if (item.id === 'e35e3676-58e2-48ba-94bf-e32cc024b7cb' || item.url.startsWith('https://radio.plaza.one/') || item.name.trim().toLowerCase() === 'nightwave plaza') return false
    if (urls.has(item.url)) return false
    urls.add(item.url)
    return true
  }).slice(0, limit)
}

export function useRadioState() {
  useEffect(() => {
    if (initialized) return
    initialized = true
    let received = false
    void listen<RadioState>('radio://state', ({ payload }) => {
      received = true
      syncRadioState(payload)
    }).then(async () => {
      const state = await invoke<RadioState>('radio_state')
      if (!received) syncRadioState(state)
    }).catch(console.error)
  }, [])
  return useRadio()
}

export function toggleStation(station: Station) {
  const current = useRadio.getState()
  const active = radioRunning(current.status)
  const request = active && current.station?.id === station.id
    ? invoke('radio_pause')
    : invoke('radio_play', { station })
  void request.catch((error) => {
    console.error(error)
    useRadio.setState({ station, status: 'error' })
  })
}

export function RadioIslandRow({ onBrowse }: { onBrowse?: () => void }) {
  const StationControl = onBrowse ? 'button' : 'div'
  const { t } = useI18n('vrm')
  const { station, status, volume } = useRadioState()
  const lastVolume = useRef(1)
  const adjust = (next: number) => void invoke('radio_volume', { volume: next }).catch(console.error)
  const selected = station ?? lastStation ?? featured[0]
  const active = radioRunning(status)
  const label = t(`networkRadio.${status}`, { defaultValue: status })
  return (
    <div className="island-radio" onClick={(event) => event.stopPropagation()}>
      <StationControl className="island-radio__station" onClick={onBrowse}>
        <span className="island-radio__art"><Radio size={22} /></span>
        <span className="island-radio__copy" aria-live="polite">
          <small>{label}</small>
          <strong title={selected.name}>{selected.name}</strong>
        </span>
      </StationControl>
      {status === 'live' && <RadioWave playing />}
      <button type="button" className="island-radio__play" aria-label={t(active ? 'networkRadio.pause' : status === 'error' ? 'networkRadio.retry' : 'networkRadio.play')} onClick={() => toggleStation(selected)}>
        {active ? <Pause size={18} /> : status === 'error' ? <RotateCw size={18} /> : <Play size={18} />}
      </button>
      <div className="island-radio-volume">
        <button type="button" aria-label={t('networkRadio.volume')} aria-pressed={!volume} onClick={() => {
          if (volume) lastVolume.current = volume
          adjust(volume ? 0 : lastVolume.current)
        }}>{volume ? <Volume2 size={17} /> : <VolumeX size={17} />}</button>
        <input type="range" min="0" max="1" step=".01" value={volume} aria-label={t('networkRadio.volume')} onChange={e => adjust(e.currentTarget.valueAsNumber)} />
      </div>
    </div>
  )
}

function radioRunning(status: RadioState['status']) {
  return status === 'live' || status === 'connecting' || status === 'reconnecting'
}

function RadioWave({ playing }: { playing: boolean }) {
  const bands = sampleSpectrum(useAudioSpectrum(playing), 16)
  return <span className="radio-footer__wave" aria-hidden="true">{bands.map((v, i) => <i key={i} style={{ transform: `scaleY(${0.12 + v * 0.88})` }} />)}</span>
}

export function RadioFooter() {
  const { t } = useI18n('vrm')
  const { station, status, volume } = useRadioState()
  if (!station) return null
  const active = radioRunning(status)
  return <div className="music-popup__footer radio-footer">
    <div className="music-popup__footer-left"><Radio size={24} /><div>
      <strong>{station.name}</strong><small aria-live="polite">{t(`networkRadio.${status}`)}</small>
    </div></div>
    <div className="music-popup__footer-center">
      <button type="button" className="island-radio__transport" onClick={() => toggleStation(station)}
        aria-label={t(active ? 'networkRadio.pause' : status === 'error' ? 'networkRadio.retry' : 'networkRadio.play')}>
        {active ? <Pause /> : <Play />}
      </button>
      <RadioWave playing={status === 'live'} />
    </div>
    <label className="music-popup__footer-right">{t('networkRadio.volume')}
      <input type="range" min="0" max="1" step="0.01" value={volume} aria-label={t('networkRadio.volume')}
        onChange={(event) => void invoke('radio_volume', { volume: event.currentTarget.valueAsNumber }).catch(console.error)} />
    </label>
  </div>
}

export function NetworkRadio({ island = false }: { island?: boolean }) {
  const { t, currentLanguage } = useI18n('vrm')
  const regionNames = new Intl.DisplayNames(currentLanguage, { type: 'region' })
  const regions = directoryRegions.map(([code, name]) => ({
    name,
    label: code === 'TW'
      ? (currentLanguage === 'zh-CN' ? '中国台湾' : 'Taiwan of China')
      : regionNames.of(code) ?? name,
  }))
    .sort((a, b) => a.label.localeCompare(b.label, currentLanguage))
  const country = stationRegion(currentLanguage)
  const { station, status, volume } = useRadioState()
  const [recommendations, setRecommendations] = useState<{
    country: string
    local: Station[] | null
    music: Station[] | null
    news: Station[] | null
  }>()
  const [directory, setDirectory] = useState<Station[] | null>(null)
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState(false)
  const [page, setPage] = useState<'featured' | 'search' | 'saved'>('featured')
  useEffect(() => {
    if (page !== 'featured') return
    let active = true
    void Promise.all([
      country ? directoryStations(country).catch(() => null) : Promise.resolve([]),
      directoryStations(country, 'music').catch(() => null),
      directoryStations(country, 'news').catch(() => null),
    ]).then(([local, music, news]) => {
      if (active) setRecommendations({ country, local, music, news })
    })
    return () => { active = false }
  }, [country, page])
  const savedKey = 'ai00-x:radio-favorites'
  function readSaved(): Station[] {
    try {
      const items = JSON.parse(localStorage.getItem(savedKey) ?? '[]')
      return Array.isArray(items) ? items.filter(item => item && typeof item.id === 'string' && typeof item.url === 'string') : []
    } catch { return [] }
  }
  const [saved, setSaved] = useState(readSaved)
  useEffect(() => {
    const sync = (event: StorageEvent) => { if (event.key === savedKey) setSaved(readSaved()) }
    window.addEventListener('storage', sync)
    return () => window.removeEventListener('storage', sync)
  }, [])
  function toggleSaved(item: Station) {
    const items = readSaved()
    const next = items.some(x => x.id === item.id) ? items.filter(x => x.id !== item.id) : [...items, item]
    localStorage.setItem(savedKey, JSON.stringify(next))
    setSaved(next)
  }

  async function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    setLoading(true)
    setFailed(false)
    try {
      setDirectory(await directoryStations(String(data.get('country') ?? ''), String(data.get('genre') ?? ''), String(data.get('name') ?? '')))
    } catch {
      setFailed(true)
    } finally {
      setLoading(false)
    }
  }

  function list(items: Station[]) {
    return items.map((item) => {
      const current = item.id === station?.id
      const active = current && radioRunning(status)
      const favorite = saved.some(x => x.id === item.id)
      const failed = current && status === 'error'
      const action = t(active ? 'networkRadio.pause' : failed ? 'networkRadio.retry' : 'networkRadio.play')
      const ActionIcon = active ? Pause : failed ? RotateCw : Play
      return <div className="network-radio__row" data-current={current || undefined} key={item.id}>
        <span className="network-radio__dial"><Radio size={18} /></span>
        <div className="network-radio__label">
          <strong>{item.name}</strong>
          <small>{[item.genre, item.country, current && t(`networkRadio.${status}`)].filter(Boolean).join(' · ')}</small>
        </div>
        <button type="button" aria-label={t('networkRadio.save') + ' · ' + item.name} aria-pressed={favorite} onClick={() => toggleSaved(item)}><Heart size={16} fill={favorite ? 'currentColor' : 'none'} aria-hidden="true" /></button>
        <button type="button" aria-label={action + ' · ' + item.name} title={action} onClick={() => toggleStation(item)}><ActionIcon size={18} aria-hidden="true" /></button>
      </div>
    })
  }

  const regional = recommendations?.country === country ? recommendations : undefined
  const groups = [
    { key: 'topPicks', items: uniqueStations([...uniqueStations(regional?.local ?? [], 2), ...featured], 4) },
    { key: 'localStations', items: regional ? regional.local : undefined },
    { key: 'musicStations', items: uniqueStations([...(regional?.music ?? []), ...featured], 8) },
    { key: 'newsStations', items: regional ? regional.news : undefined },
  ]

  return <section className="network-radio">
    {!island && <h2>{t('networkRadio.title')}</h2>}
    {!island && <label className="network-radio__search">
      {t('networkRadio.volume')}
      <input type="range" min="0" max="1" step="0.01" value={volume}
        aria-label={t('networkRadio.volume')}
        onChange={(event) => {
          const volume = event.currentTarget.valueAsNumber
          useRadio.setState({ volume })
          void invoke('radio_volume', { volume }).catch(console.error)
        }} />
    </label>}
    <div className="network-radio__browse">
      {(['featured', 'search', 'saved'] as const).map(tab => <button key={tab} aria-pressed={page === tab} onClick={() => setPage(tab)}>{t('networkRadio.' + tab)}</button>)}
    </div>
    {page === 'featured' && <div className="network-radio__recommendations">
      {groups.map(({ key, items }) => <section key={key}>
        <h3>{t('networkRadio.' + key)}</h3>
        {items?.length ? <div className="network-radio__grid">{list(uniqueStations(items, 8))}</div>
          : <small>{t(items === undefined ? 'networkRadio.loadingStations' : items === null ? 'networkRadio.directoryError' : 'networkRadio.empty')}</small>}
      </section>)}
    </div>}
    {page === 'saved' && <div className="network-radio__grid">{list(saved)}{!saved.length && <small>{t('networkRadio.noSaved')}</small>}</div>}
    {page === 'search' && <>
    <form className="network-radio__search network-radio__search-form" autoComplete="off" onSubmit={(event) => void search(event)}>
      <input name="name" autoComplete="off" aria-label={t('networkRadio.name')} placeholder={t('networkRadio.name')} />
      <select name="country" aria-label={t('networkRadio.country')} defaultValue="">
        <option value="">{t('networkRadio.country')}</option>
        {regions.map(({ name, label }) => <option key={name} value={name}>{label}</option>)}
      </select>
      <select name="genre" aria-label={t('networkRadio.genre')} defaultValue="">
        <option value="">{t('networkRadio.genre')}</option>
        {radioGenres.map(([tag, label]) => <option key={tag} value={tag}>{currentLanguage === 'zh-CN' ? label : tag}</option>)}
      </select>
      <button type="submit" disabled={loading} aria-label={t('networkRadio.search')} title={t('networkRadio.search')}><Search size={18} aria-hidden="true" /></button>
    </form>
    {loading && <p role="status">{t('networkRadio.connecting')}</p>}
    {failed && <p role="alert">{t('networkRadio.directoryError')}</p>}
    {directory?.length === 0 && !loading && !failed && <p>{t('networkRadio.empty')}</p>}
    {directory && <div className="network-radio__grid">{list(directory)}</div>}
    </>}
  </section>
}
