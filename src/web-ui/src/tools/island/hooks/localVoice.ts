import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'



interface Chunk { segment_id: number; data: string; sample_rate: number; is_last: boolean }

let preparing: Promise<void> | undefined
export function prepareIslandVoice(): Promise<void> {
  preparing ??= invoke<void>('tts_queue_start').finally(() => { preparing = undefined })
  return preparing
}

export interface PlayReplyOptions {
  /** 音色 id；缺省时由 Rust 侧回退到默认音色。 */
  speaker?: string
  rate?: number
  onStart?: () => void
}

// Stop just this segment's audible output. Other clients can share the native synthesis queue.
export async function playReply(text: string, signal: AbortSignal, options?: PlayReplyOptions): Promise<void> {
  const id = Date.now() * 1024 + crypto.getRandomValues(new Uint16Array(1))[0] % 1024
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
    remove = await listen<Chunk>('tts://audio_chunk', ({ payload: chunk }) => {
      if (chunk.segment_id !== id || signal.aborted) return
      if (chunk.is_last) {
        final = true
        if (!received) fail(new Error('本地 TTS 没有生成音频'))
        else if (!pending) done()
        return
      }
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
    })
    signal.throwIfAborted()
    abort = () => { void context.suspend().catch(() => {}); fail(new Error('已取消')) }
    signal.addEventListener('abort', abort, { once: true })
    timeout = setTimeout(() => fail(new Error('本地 TTS 响应超时')), 180000)
    await prepareIslandVoice()
    signal.throwIfAborted()
    await invoke('tts_queue_push', {
      segment: { id, text, voice: '', ...(options?.speaker ? { speaker: options.speaker } : {}) },
    })
    await playback
  } finally {
    remove?.()
    if (abort) signal.removeEventListener('abort', abort)
    clearTimeout(timeout)
    void context.close()
  }
}
