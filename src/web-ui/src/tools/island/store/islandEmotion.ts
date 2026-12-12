export const emotionRates = { neutral: 1, happy: 1.08, concerned: 0.92, curious: 1.04, calm: 0.96 }
export type IslandEmotion = keyof typeof emotionRates
/**
 * 灵动岛情绪 → Qwen TTS 可理解的情感指令。
 *
 * Qwen 官方支持的情感值：neutral / happy / sad / surprised / angry / fearful /
 * disgusted；关切、好奇没有同名值，用最接近的 sad / surprised 加中文语气说明。
 * 该文本作为 TTS 的 instruct（原生 tts 队列的 segment.voice）发送。
 */
export const emotionInstructs: Record<IslandEmotion, string> = {
  neutral: '你说话的情感是neutral，用平静自然的语气说。',
  happy: '你说话的情感是happy，用开心轻快的语气说。',
  concerned: '你说话的情感是sad，用关切温柔的语气说。',
  curious: '你说话的情感是surprised，用好奇疑问的语气说。',
  calm: '你说话的情感是neutral，用平静温和的语气说。',
}
export const emotionPrompt = '每句话单独一行，句子结束后使用一个情绪标签：[neutral]、[happy]、[concerned]、[curious] 或 [calm]。使用自然口语。'

const EMOTIONS = 'neutral|happy|concerned|curious|calm'

/** 模型偶尔输出中文情绪标签（如 `[恭敬]`）：映射回契约里的英文标签。 */
const CN_EMOTIONS: Record<string, IslandEmotion> = {
  平静: 'neutral', 普通: 'neutral', 自然: 'neutral',
  开心: 'happy', 高兴: 'happy', 愉快: 'happy', 兴奋: 'happy',
  关切: 'concerned', 担心: 'concerned', 难过: 'concerned', 心疼: 'concerned',
  好奇: 'curious', 疑问: 'curious',
  冷静: 'calm', 温和: 'calm', 温柔: 'calm', 恭敬: 'calm',
}

/**
 * 归一化模型偶发的畸形情绪标签：
 * `[calm:calm:0815]` / `[happy Cal. happy]` / `[calm　neutral]` / `[calm］` / `<calm>` → `[calm]`；
 * 常见中文情绪（如 `[恭敬]`）映射回英文契约标签。
 * 不归一的话 speechLines 认不出，标签会原样念出来并留在聊天记录里。
 */
export function normalizeEmotionTags(text: string): string {
  const normalize = (_match: string, emotion: string) => `[${emotion.toLowerCase()}]`
  return text
    .replace(new RegExp(`</?\\s*(${EMOTIONS})\\s*>`, 'gi'), normalize)
    .replace(new RegExp(`[\\[［]\\s*(${EMOTIONS})\\b[^\\]］]*[\\]］]`, 'gi'), normalize)
    .replace(/[\[［]\s*([\u4e00-\u9fff]{2,4})\s*[\]］]/g, (match, word: string) =>
      CN_EMOTIONS[word] ? `[${CN_EMOTIONS[word]}]` : match)
}

export function stripIslandToolCalls(text: string): string {
  return text.replace(/<tool_call\b[^>]*>[\s\S]*?(?:<\/tool_call\s*>|$)/gi, '').trim()
}

/**
 * 把播报文本切成逐句 `{ text, emotion }`。
 *
 * 训练/推理契约是「句子[emotion]」句末标签；这里按情绪标签流式切分：
 * 一看到 `[emotion]` 就把标签前的文本作为一个播报段交给 TTS，不等整段/整行
 * 结束。同时兼容历史消息里的行首标签和无标签文本。
 */
export function speechLines(text: string, fallback: IslandEmotion = 'neutral') {
  text = normalizeEmotionTags(text)
  const segments: { text: string; emotion: IslandEmotion }[] = []
  const tag = new RegExp(`\\[(${EMOTIONS})\\]`, 'gi')
  const clean = (raw: string) => raw.replace(/\r?\n+/g, ' ').replace(/\s+/g, ' ').trim()
  const push = (raw: string, emotion: IslandEmotion) => {
    const value = clean(raw)
    if (value) segments.push({ text: value, emotion })
  }
  let cursor = 0
  let pending: IslandEmotion | undefined
  let matched = false
  let hit: RegExpExecArray | null
  while ((hit = tag.exec(text))) {
    matched = true
    const emotion = hit[1].toLowerCase() as IslandEmotion
    const before = text.slice(cursor, hit.index)
    cursor = hit.index + hit[0].length
    if (!before.trim()) {
      // 行首/连续标签：留给后面的文本使用。
      pending = emotion
      continue
    }
    push(before, pending ?? emotion)
    pending = undefined
  }
  if (matched) {
    const tail = text.slice(cursor)
    if (tail.trim()) push(tail, pending ?? fallback)
    return segments
  }
  // 无标签文本（提问朗读、历史消息等）沿用逐行解析。
  return text.split(/\r?\n/).flatMap(line => {
    let rest = line.trim()
    if (!rest) return []
    let emotion: IslandEmotion = fallback
    const suffix = rest.match(new RegExp(`\\s*\\[(${EMOTIONS})\\]\\s*$`, 'i'))
    if (suffix) {
      emotion = suffix[1].toLowerCase() as IslandEmotion
      rest = rest.slice(0, suffix.index ?? 0).trim()
    }
    const prefix = rest.match(new RegExp(`^\\[(${EMOTIONS})\\]\\s*`, 'i'))
    if (prefix) {
      if (!suffix) emotion = prefix[1].toLowerCase() as IslandEmotion
      rest = rest.slice(prefix[0].length).trim()
    }
    return rest ? [{ text: rest, emotion }] : []
  })
}
