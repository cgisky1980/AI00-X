export const emotionRates = { neutral: 1, happy: 1.08, concerned: 0.92, curious: 1.04, calm: 0.96 }
export type IslandEmotion = keyof typeof emotionRates
export const emotionPrompt = '每句话单独一行，开头使用一个情绪标签：[neutral]、[happy]、[concerned]、[curious] 或 [calm]。使用自然口语。'

export function stripIslandToolCalls(text: string): string {
  return text.replace(/<tool_call\b[^>]*>[\s\S]*?(?:<\/tool_call\s*>|$)/gi, '').trim()
}

export function speechLines(text: string) {
  return text.split(/(?=\[(?:neutral|happy|concerned|curious|calm)\])/i).flatMap(part => {
    const tag = part.match(/^\[(neutral|happy|concerned|curious|calm)\]/i)
    const emotion = (tag?.[1].toLowerCase() ?? 'neutral') as IslandEmotion
    const sentence = part.slice(tag?.[0].length ?? 0).trim()
    return sentence ? [{ text: sentence, emotion }] : []
  })
}
