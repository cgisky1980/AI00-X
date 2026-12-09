export const emotionRates = { neutral: 1, happy: 1.08, concerned: 0.92, curious: 1.04, calm: 0.96 }
export type IslandEmotion = keyof typeof emotionRates
export const emotionPrompt = '每句话单独一行，句子结束后使用一个情绪标签：[neutral]、[happy]、[concerned]、[curious] 或 [calm]。使用自然口语。'

const EMOTIONS = 'neutral|happy|concerned|curious|calm'

export function stripIslandToolCalls(text: string): string {
  return text.replace(/<tool_call\b[^>]*>[\s\S]*?(?:<\/tool_call\s*>|$)/gi, '').trim()
}

/**
 * 把播报文本切成逐句 `{ text, emotion }`。
 *
 * 训练/推理契约是「句子[emotion]」句末标签；同时兼容历史消息里的行首标签。
 * 没有标签的句子（提问朗读、承接语等宿主文本）使用 fallback，保证每句都有情绪。
 */
export function speechLines(text: string, fallback: IslandEmotion = 'neutral') {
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
