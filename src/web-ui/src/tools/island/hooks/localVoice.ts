import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'

// The button release ends capture, including while the permission prompt is open.
export async function recordUtterance(signal: AbortSignal, release: AbortSignal): Promise<Int16Array> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } })
  let context: AudioContext | undefined
  let cleanup: (() => void) | undefined
  try {
    signal.throwIfAborted()
    if (release.aborted) throw new Error('请按住说话键再开始讲话')
    context = new AudioContext({ sampleRate: 16000 })
    const mic = context.createMediaStreamSource(stream)
    const processor = context.createScriptProcessor(1024, 1, 1)
    mic.connect(processor)
    processor.connect(context.destination)
    await context.resume()
    signal.throwIfAborted()
    if (release.aborted) throw new Error('按住时间太短，请重试')
    return await new Promise<Int16Array>((resolve, reject) => {
      const frames: Float32Array[] = []
      const abort = () => reject(new Error('已取消'))
      const finish = () => {
        if (!frames.length) { reject(new Error('按住时间太短，请重试')); return }
        const pcm = new Int16Array(frames.length * 1024)
        let index = 0
        for (const frame of frames) for (const sample of frame) {
          pcm[index++] = Math.max(-32768, Math.min(32767, Math.round(sample * 32768)))
        }
        resolve(pcm)
      }
      release.addEventListener('abort', finish, { once: true })
      signal.addEventListener('abort', abort, { once: true })
      processor.onaudioprocess = e => {
        if (frames.length >= 468) { reject(new Error('单次录音限 30 秒，请分段讲话')); return }
        frames.push(e.inputBuffer.getChannelData(0).slice())
      }
      stream.getAudioTracks()[0].onended = () => reject(new Error('麦克风已断开'))
      cleanup = () => {
        signal.removeEventListener('abort', abort)
        release.removeEventListener('abort', finish)
        processor.onaudioprocess = null
        processor.disconnect()
        mic.disconnect()
      }
    })
  } finally {
    cleanup?.()
    stream.getTracks().forEach(track => track.stop())
    if (context && context.state !== 'closed') void context.close()
  }
}

interface Chunk { segment_id: number; data: string; sample_rate: number; is_last: boolean }

// Stop just this segment's audible output. Other clients can share the native synthesis queue.
export async function playReply(text: string, signal: AbortSignal): Promise<void> {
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
      received = true
      const source = context.createBufferSource()
      source.buffer = buffer
      source.connect(context.destination)
      end = Math.max(context.currentTime, end)
      pending++
      source.onended = () => { pending--; if (final && !pending) done() }
      source.start(end)
      end += buffer.duration
    })
    signal.throwIfAborted()
    abort = () => { void context.suspend().catch(() => {}); fail(new Error('已取消')) }
    signal.addEventListener('abort', abort, { once: true })
    timeout = setTimeout(() => fail(new Error('本地 TTS 响应超时')), 180000)
    await invoke('tts_queue_start')
    signal.throwIfAborted()
    await invoke('tts_queue_push', { segment: { id, text, voice: '' } })
    await playback
  } finally {
    remove?.()
    if (abort) signal.removeEventListener('abort', abort)
    clearTimeout(timeout)
    void context.close()
  }
}
