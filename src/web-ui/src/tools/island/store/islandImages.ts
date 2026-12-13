import { invoke } from '@tauri-apps/api/core'
import { isIslandMemoryWithheld, memoryEpoch, sensitiveMemory, skipIslandMemory } from './islandMemory'

export function imageCommand(raw: string) {
  const text = raw.trim().replace(/[。！!]+$/, '')
  if (/^(?:清空|忘掉|删除)(?:当前|这个|本)话题的?截图记忆$/.test(text)) return { kind: 'clear' as const }
  if (/^(?:找|查找|搜索)(?:和这张图)?相似(?:的)?截图$/.test(text)) return { kind: 'similar' as const }
  const save = text.match(/^(?:请)?(?:记住|保存到记忆)(?:这张|这个)(?:截图|图片|图)(?:[，,：:\s]+(?:叫做|叫|命名为)?(.+))?$/)
  if (save) return { kind: 'save' as const, title: save[1]?.trim() }
  const query = text.match(/^(?:请)?(?:找|查找|搜索)(?:一下)?(?:之前的|记忆中的)?截图[，,：:\s]+(.+)$/)
  if (query) return { kind: 'text' as const, title: query[1].trim() }
}

type Result = { saved: boolean; title_only: boolean; matches: { title: string; at: number; score: number }[] }

async function thumbnail(data: string) {
  if (!/^data:image\/(?:png|jpeg|webp);base64,/.test(data)) throw new Error('仅支持 PNG、JPEG 和 WebP')
  const image = new Image()
  image.src = data
  await image.decode()
  const scale = Math.min(1, 480 / Math.max(image.naturalWidth, image.naturalHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale))
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale))
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('无法生成缩略图')
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
  return canvas.toDataURL('image/png').split(',')[1]
}

export async function runImageCommand(command: NonNullable<ReturnType<typeof imageCommand>>,
  topic: string, images: string[], current: () => boolean) {
  const epoch = memoryEpoch()
  const valid = () => current() && !isIslandMemoryWithheld() && memoryEpoch() === epoch
  if (!valid()) return ''
  if (command.kind === 'clear') {
    const count = await invoke<number>('island_images_clear', { topic })
    return '已清除本话题的 ' + count + ' 条截图索引。'
  }
  const save = command.kind === 'save'
  const needsImage = save || command.kind === 'similar'
  if (needsImage && images.length !== 1) return '请只附上一张要处理的截图。'
  const text = command.title || (save ? '截图 ' + new Date().toLocaleString() : '')
  if (sensitiveMemory(text) || skipIslandMemory(text) || Array.from(text).length > 100) throw new Error('请用不含敏感信息的简短描述。')
  const image = needsImage ? await thumbnail(images[0]) : null
  if (!valid()) return ''
  const result = await invoke<Result>('island_images_query', { topic, text, image, save })
  if (!valid()) return ''
  if (result.saved) return '已记住「' + text + '」的视觉特征和标题，未保存原图。'
  const prefix = result.title_only ? '视觉包不可用，仅按标题搜索。' : ''
  if (!result.matches.length) return prefix + '本话题没有匹配的截图记录。'
  return prefix + '本话题的候选截图（仅索引）\n' + result.matches.map(m =>
    m.title + ' · ' + new Date(m.at * 1000).toLocaleString() + ' · ' + m.score.toFixed(2)).join('\n')
}
