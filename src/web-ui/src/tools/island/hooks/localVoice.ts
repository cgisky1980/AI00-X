import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'



interface Chunk { segment_id: number; data: string; sample_rate: number; is_last: boolean }

/**
 * 已生成语音缓存：同一 (speaker, instruct, text) 只合成一次。
 * 灵动岛的应声短句会反复出现，命中缓存后不再经过 TTS 队列。
 */
const replyCache = new Map<string, Chunk[]>()
const REPLY_CACHE_LIMIT = 80

function cacheKey(text: string, speaker?: string, instruct?: string) {
  return `${speaker ?? ''}\u0000${instruct ?? ''}\u0000${text}`
}

function rememberReply(key: string, chunks: Chunk[]) {
  if (!chunks.length || replyCache.has(key)) return
  replyCache.set(key, chunks)
  if (replyCache.size <= REPLY_CACHE_LIMIT) return
  const oldest = replyCache.keys().next().value
  if (oldest !== undefined) replyCache.delete(oldest)
}

export function hasCachedReply(text: string, speaker?: string, instruct?: string): boolean {
  return replyCache.has(cacheKey(text, speaker, instruct))
}

/** 后台预生成一句语音，供后续瞬时播放；失败不影响主流程。 */
export async function prewarmReply(text: string, speaker?: string, instruct?: string): Promise<void> {
  if (!text.trim()) return
  const key = cacheKey(text, speaker, instruct)
  if (replyCache.has(key)) return
  const id = Date.now() * 1024 + crypto.getRandomValues(new Uint16Array(1))[0] % 1024
  const chunks: Chunk[] = []
  let finish: () => void = () => {}
  const done = new Promise<void>(resolve => { finish = resolve })
  let remove: (() => void) | undefined
  const timer = setTimeout(finish, 15000)
  try {
    remove = await listen<Chunk>('tts://audio_chunk', ({ payload: chunk }) => {
      if (chunk.segment_id !== id) return
      if (chunk.is_last) { finish(); return }
      chunks.push(chunk)
    })
    await prepareIslandVoice()
    await invoke('tts_queue_push', {
      segment: { id, text, voice: instruct ?? '', ...(speaker ? { speaker } : {}) },
    })
    await done
  } catch { /* best effort */ }
  finally { clearTimeout(timer); remove?.() }
  rememberReply(key, chunks)
}

let preparing: Promise<void> | undefined
export function prepareIslandVoice(): Promise<void> {
  preparing ??= invoke<void>('tts_queue_start').finally(() => { preparing = undefined })
  return preparing
}

export interface PlayReplyOptions {
  /** 音色 id；缺省时由 Rust 侧回退到默认音色。 */
  speaker?: string
  /** Qwen TTS 情感/风格指令（原生队列 segment.voice → instruct）。 */
  instruct?: string
  rate?: number
  onStart?: () => void
}

// Stop just this segment's audible output. Other clients can share the native synthesis queue.
export async function playReply(text: string, signal: AbortSignal, options?: PlayReplyOptions): Promise<void> {
  const id = Date.now() * 1024 + crypto.getRandomValues(new Uint16Array(1))[0] % 1024
  const key = cacheKey(text, options?.speaker, options?.instruct)
  const cached = replyCache.get(key)
  const context = new AudioContext()
  let remove: (() => void) | undefined
  let abort: (() => void) | undefined
  let timeout: ReturnType<typeof setTimeout> | undefined
  try {
    await context.resume()
    signal.throwIfAborted()
    let end = context.currentTime
    let pending = 0
    let final = false
    let received = false
    let done!: () => void
    let fail!: (error: Error) => void
    const playback = new Promise<void>((resolve, reject) => { done = resolve; fail = reject })
    void playback.catch(() => {})
    const chunks: Chunk[] = []

    const schedule = (chunk: Chunk) => {
      const bytes = atob(chunk.data)
      const buffer = context.createBuffer(1, bytes.length / 2, chunk.sample_rate)
      const samples = buffer.getChannelData(0)
      for (let i = 0; i < samples.length; i++) {
        const value = bytes.charCodeAt(i * 2) | (bytes.charCodeAt(i * 2 + 1) << 8)
        samples[i] = (value << 16 >> 16) / 32768
      }
      if (!received) options?.onStart?.()
      received = true
      const source = context.createBufferSource()
      source.buffer = buffer
      const rate = options?.rate ?? 1
      source.playbackRate.value = rate
      source.connect(context.destination)
      end = Math.max(context.currentTime, end)
      pending++
      source.onended = () => { pending--; if (final && !pending) done() }
      source.start(end)
      end += buffer.duration / rate
    }

    if (cached) {
      for (const chunk of cached) schedule(chunk)
      final = true
      if (!pending) done()
    } else {
      remove = await listen<Chunk>('tts://audio_chunk', ({ payload: chunk }) => {
        if (chunk.segment_id !== id || signal.aborted) return
        if (chunk.is_last) {
          final = true
          if (!received) fail(new Error('本地 TTS 没有生成音频'))
          else if (!pending) done()
          return
        }
        chunks.push(chunk)
        schedule(chunk)
      })
      signal.throwIfAborted()
    }
    abort = () => { void context.suspend().catch(() => {}); fail(new Error('已取消')) }
    signal.addEventListener('abort', abort, { once: true })
    timeout = setTimeout(() => fail(new Error('本地 TTS 响应超时')), 180000)
    if (!cached) {
      await prepareIslandVoice()
      signal.throwIfAborted()
      await invoke('tts_queue_push', {
        segment: { id, text, voice: options?.instruct ?? '', ...(options?.speaker ? { speaker: options.speaker } : {}) },
      })
    }
    await playback
    if (!cached) rememberReply(key, chunks)
  } finally {
    remove?.()
    if (abort) signal.removeEventListener('abort', abort)
    clearTimeout(timeout)
    void context.close()
  }
}
