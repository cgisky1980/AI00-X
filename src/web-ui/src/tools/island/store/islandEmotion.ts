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
/**
 * 岛上「说话」的提示词契约：纯口语文本，明确这段文字直接进 TTS。
 *
 * 情绪不再由模型输出标签（旧协议 `[neutral]` 已退役）：灵动岛的表情、语速和
 * 情感指令统一由 JEV 情绪头（`jev_classify_emotion`，8 类）判定，
 * 见 `jevEmotion()` 与 `useIslandVoice`。模型只负责把话说清楚。
 */
export const emotionPrompt = [
  '你的回复会直接送进语音合成（TTS）朗读给用户听，所以只写能自然朗读的口语文本。',
  '回答要简要扣题：先给结论，最多补充一两句关键信息，整体不超过三句话（约 80 字）；不要分段、不要列清单、不要展开背景或举例，需要长内容时用一句话说明可以到工作台继续。',
  // 旧协议让模型在句末输出 [neutral] 等标签；现在情绪由宿主分类器判定，
  // 再让模型输出标签会漏进字幕并被 TTS 念出来。
  '不要输出情绪标签、方括号标记或动作描述，情绪由宿主判断。',
  '不要写括号注释、引号、书名号、斜杠、省略号、波浪号和 emoji；需要停顿时用逗号或句号，转述别人的话用「说」引出，不要加引号。',
  '整段写成一段口语，不要用回车换行分行，不要写 Markdown 标题或列表符号。',
  // 实测「嗯，xxxx」这类「单字+标点」开头会让本地 TTS 从一开始就卡顿/读错；
  // 生成侧直接规避，播报前 cleanSpeechText 还会再兜底清理一次。
  '不要用单个字加标点开头或单独成句（例如「嗯，」「啊，」「哦，」），直接写完整的口语分句。',
  '网址、文件名、代码、公式这类读不出来的内容不要念，用自然语言说明即可。',
  '数字、金额、比例按能直接读的形式写（例如「百分之四十」「六十七点五元」），不要写百分比符号或纯符号缩写。',
].join('\n')

/**
 * JEV 情绪头（8 类）→ 岛上 TTS 的 5 类情绪。
 *
 * 只采用可表达的正/负向情绪：实测情绪头对纯事实回复（天气、时间、股价）一律给
 * `concerned`（置信度 0.94~1.0），若直接映射会把正常播报读成关切语气。
 * 眼睛/表情仍用完整 8 类（DynamicIsland 自己判），这里只决定语速与情感指令。
 */
export function jevEmotion(label: string | undefined): IslandEmotion {
  switch (label) {
    case 'happy':
    case 'excited':
      return 'happy'
    case 'curious':
    case 'surprised':
      // 好奇/惊讶共用 surprised 的 TTS 情感指令。
      return 'curious'
    default:
      return 'neutral'
  }
}

const EMOTIONS = 'neutral|happy|concerned|curious|calm'

/** TTS 分片：短句并入下一句，长句在逗号/分号处封顶（空格不算分句点）。 */
const MIN_SPEECH_CHARS = 8
const MAX_SPEECH_CHARS = 60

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
    return chunkSpeechSegments(segments)
  }
  // 无标签文本（提问朗读、历史消息等）沿用逐行解析。
  return chunkSpeechSegments(text.split(/\r?\n/).flatMap(line => {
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
  }))
}

const speechLength = (text: string) => Array.from(text).length
/** 判定复读用的归一化：忽略空白、标点与大小写。 */
const speechCanonical = (text: string) => text.replace(/[\s，,。.！!？?；;：:、'"“”‘’]/g, '').toLowerCase()

/** 英文短句合并时补空格，中文直接拼接。 */
const joinSpeech = (left: string, right: string) => /[\p{L}\p{N}]$/u.test(left) && /^[\p{L}\p{N}]/u.test(right)
  ? `${left} ${right}`
  : `${left}${right}`

/** 超长段在逗号、分号处切开，避免一次 TTS 等太久；空格不算分句点。 */
function splitLongSpeech(segment: { text: string; emotion: IslandEmotion }) {
  if (speechLength(segment.text) <= MAX_SPEECH_CHARS) return [segment]
  const parts: string[] = []
  let rest = segment.text
  while (speechLength(rest) > MAX_SPEECH_CHARS) {
    const window = Array.from(rest).slice(0, MAX_SPEECH_CHARS)
    let cut = -1
    for (let index = window.length - 1; index >= Math.floor(MAX_SPEECH_CHARS / 2); index--) {
      if ('，,、：:；;'.includes(window[index])) {
        cut = index + 1
        break
      }
    }
    if (cut <= 0) cut = MAX_SPEECH_CHARS
    const head = window.slice(0, cut).join('').trim()
    if (head) parts.push(head)
    rest = Array.from(rest).slice(cut).join('').trim()
  }
  if (rest) parts.push(rest)
  return parts.map(text => ({ text, emotion: segment.emotion }))
}

export interface SpeechSegment {
  text: string
  emotion: IslandEmotion
}

/**
 * 短句并入下一句，结尾短句向前并，最后再给长句封顶。
 * 情绪取合并后最后一句的标签，和「句子[emotion]」的训练口径一致。
 */
function chunkSpeechSegments(segments: { text: string; emotion: IslandEmotion }[]) {
  // 模型偶尔把同一句翻译/短答重复两遍（常带不同情绪标签）：连续重复句只播一次。
  const unique: { text: string; emotion: IslandEmotion }[] = []
  for (const segment of segments) {
    const text = segment.text.trim()
    if (!text) continue
    const prev = unique.at(-1)
    if (prev && speechCanonical(prev.text) && speechCanonical(prev.text) === speechCanonical(text)) continue
    unique.push({ text, emotion: segment.emotion })
  }
  const merged: { text: string; emotion: IslandEmotion }[] = []
  for (const segment of unique) {
    const text = segment.text.trim()
    if (!text) continue
    const last = merged.at(-1)
    if (last && speechLength(last.text) < MIN_SPEECH_CHARS) {
      const combined = joinSpeech(last.text, text)
      if (speechLength(combined) <= MAX_SPEECH_CHARS) {
        last.text = combined
        last.emotion = segment.emotion
        continue
      }
    }
    merged.push({ text, emotion: segment.emotion })
  }
  if (merged.length > 1) {
    const last = merged.at(-1)!
    if (speechLength(last.text) < MIN_SPEECH_CHARS) {
      const prev = merged.at(-2)!
      const combined = joinSpeech(prev.text, last.text)
      if (speechLength(combined) <= MAX_SPEECH_CHARS) {
        prev.text = combined
        prev.emotion = last.emotion
        merged.pop()
      }
    }
  }
  return merged.flatMap(splitLongSpeech)
}

/** 句末边界：中英文句末标点、分号和换行（逗号留给长句封顶时切）。 */
const SPEECH_BOUNDARY = /[。！？!?；;\n]/

/** 标点后是否可能紧跟情绪标签：是的话先别切，等标签到齐再用对情绪。 */
function tagAhead(rest: string) {
  if (!rest.startsWith('[')) return false
  if (/^\[[a-z\u4e00-\u9fff]{0,4}\]?$/i.test(rest)) return true
  return new RegExp(`^\\[(${EMOTIONS})\\]`, 'i').test(rest)
}

/** 无标点长文本的强制切点：优先逗号/分号，且不切开未完成的情绪标签；空格不算分句点。 */
function safeCut(text: string, limit: number) {
  const chars = Array.from(text)
  let cut = Math.min(chars.length, limit)
  for (let index = cut - 1; index >= Math.floor(limit / 2); index--) {
    if ('，,、：:；;'.includes(chars[index])) {
      cut = index + 1
      break
    }
  }
  const head = chars.slice(0, cut).join('')
  const open = head.lastIndexOf('[')
  if (open >= 0 && !head.slice(open).includes(']')) {
    cut = Array.from(head.slice(0, open)).length
  }
  return cut
}

/**
 * 把模型偶尔带出的 Markdown 还原成纯文本（落库、字幕、播报共用一份）。
 *
 * 提示词已经写明「不要 Markdown」，但 4B 遇到「列一下」仍会加 `**加粗**`、`#` 标题、
 * `1.`/`-` 列表（实测 React 19 特性回答）。cleanSpeechText 只在播报前删符号，
 * 聊天记录里还是带星号；这里在成文后统一清洗，只去标记、保留文字和换行。
 * 情绪标签 `[neutral]` 等原样保留：TTS 分句契约依赖它。
 */
export function plainIslandText(text: string) {
  return text
    .replace(/```[a-zA-Z0-9_+-]*\n?/g, '')            // 代码围栏标记
    .replace(/^ {0,3}#{1,6}\s+/gm, '')                // # 标题
    .replace(/^ {0,3}>\s?/gm, '')                     // > 引用
    .replace(/^ {0,3}(?:[-*+]|\d+[.)])\s+/gm, '')     // - / 1. 列表符号
    // 模型常把编号和情绪标签写在同一行（「…[neutral] 1. 并发渲染 2. Compiler」），
    // 只去行首编号会让 TTS 把「1.」念出来：标签/句末标点后的编号直接去掉，
    // 句中其余编号改逗号（「并发渲染，Compiler」），保持停顿但不念数字。
    .replace(/(\[(?:neutral|happy|concerned|curious|calm)\][ \t]*)\d{1,2}[.)、]\s+/gi, '$1')
    .replace(/([。；;！!？?][ \t]*)\d{1,2}[.)、]\s+/g, '$1')
    .replace(/([ \t])\d{1,2}[.)、]\s+/g, '$1，')
    .replace(/^ {0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/gm, '') // 分隔线
    .replace(/\*\*([^*\n]+)\*\*/g, '$1')              // **加粗**
    .replace(/__([^_\n]+)__/g, '$1')
    .replace(/~~([^~\n]+)~~/g, '$1')
    .replace(/`([^`\n]+)`/g, '$1')                    // 行内代码
    .replace(/\[([^\]\n]+)\]\([^)\n]*\)/g, '$1')      // [文字](链接)
    .replace(/^\s*\|(.+)\|\s*$/gm, (_line, cells: string) => cells.replace(/\|/g, ' ').trim()) // 表格行
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\s+，/g, '，')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

/**
 * 从界面代理最终答复里提取给用户看的正文（去掉「已核验」引文段）。
 * 兼容小模型把「已核验：」误加在正文开头，或正文前后各带一段「已核验」的情况，
 * 避免正文被整段丢掉后只剩回执引文。
 */
/**
 * 去掉小模型从 UIA 回执头部误抄进正文/引文的元数据行（window_id=/snapshot_id=/ui_tree_revision= 等）。
 * 只删「整行都是元数据、不含中文」的行与只含这类行的代码块，正文结论不受影响。
 */
function stripVerificationMetadata(text: string): string {
  const isMeta = (line: string) => {
    const trimmed = line.trim()
    if (!trimmed || /[\u4e00-\u9fff]/.test(trimmed)) return false
    return /^(?:window_id|snapshot_id|ui_tree_revision|elements|pid|revision)\s*[=:]/.test(trimmed)
  }
  const out: string[] = []
  let fenced = false
  let block: string[] = []
  for (const line of text.split(/\r?\n/)) {
    if (/^\s*```/.test(line)) {
      if (fenced) {
        const kept = block.filter(item => !isMeta(item))
        if (kept.some(item => item.trim())) out.push(...kept)
        block = []
        fenced = false
      } else {
        fenced = true
      }
      continue
    }
    if (fenced) { block.push(line); continue }
    if (isMeta(line)) continue
    out.push(line)
  }
  if (fenced && block.length) out.push(...block.filter(item => !isMeta(item)))
  return out.join('\n').trim()
}

/** 正文段落清理：先去元数据行，清空时保留原文避免整段丢失。 */
function readableSection(raw: string): string {
  const cleaned = stripVerificationMetadata(raw)
  return plainIslandText(cleaned || raw)
}

export function extractAssistantReport(output: string): string {
  const text = String(output ?? '').trim()
  if (!text) return ''
  const marker = /(?:^|\n)\s*已核验[:：]/g
  const hits = [...text.matchAll(marker)]
  if (!hits.length) return plainIslandText(text)
  const first = hits[0]
  if ((first.index ?? 0) > 0) {
    const before = text.slice(0, first.index).trim()
    if (before) return readableSection(before)
  }
  if (hits.length > 1) {
    const last = hits[hits.length - 1]
    const between = text.slice((first.index ?? 0) + first[0].length, last.index).trim()
    if (between) return readableSection(between)
  }
  return readableSection(text.slice((first.index ?? 0) + first[0].length).trim())
}

/**
 * 送入 TTS 前清理不适合朗读的符号（字幕仍用原文）。
 *
 * 引号、括号、Markdown 标记、斜杠、省略号和 emoji 会让本地 TTS 读错或卡顿，
 * 这里统一去掉；省略号换成逗号保留停顿感。
 */
const TTS_STRIP = /["「」『』“”‘’《》〈〉【】［］\[\]（）(){}<>*#`~_|\\/^•·]/g
// 「单字 + 标点」会让本地 TTS 一开始就卡顿/读错：
// - 语气词分句（「嗯，」「啊，」）整段去掉；
// - 开头其他单字（「好，走吧」）去掉后面的标点并与后文连读。
const TTS_FILLER_CLAUSE = /(^|[，,。.!！?？；;：:、\s])(?:嗯|呃|啊|哦|唔|额|诶|哎|喔|噢|哼)\s*[，,、；;：:。.!！?？]+[ \t]*/g
const LEADING_SINGLE_CHAR_PUNCT = /^(\s*[\u3400-\u9fff])[，,、；;：:。.!！?？]+\s*/

function stripFillerClauses(text: string) {
  let current = text
  for (let i = 0; i < 8; i++) {
    const next = current.replace(TTS_FILLER_CLAUSE, '$1')
    if (next === current) break
    current = next
  }
  return current
}

export function cleanSpeechText(text: string) {
  const cleaned = text
    .replace(/https?:\/\/\S+/gi, '')
    .replace(/\.{3,}|…+/g, '，')
    .replace(TTS_STRIP, '')
    .replace(/\p{Extended_Pictographic}/gu, '')
    .replace(/\s+/g, ' ')
    .trim()
  const noFiller = stripFillerClauses(cleaned)
    .trim()
    .replace(LEADING_SINGLE_CHAR_PUNCT, '$1')
    .trim()
  // 送 TTS 前再去掉所有标点与回车换行：本地 TTS 遇到部分标点/换行会读错或卡顿；
  // 先保住数字语义（范围/负数/百分比转成可读口语），其余标点统一换空格保留停顿，再折叠空白。
  const spoken = noFiller
    .replace(/(\d)\s*[-—–~]\s*(\d)/g, '$1到$2')
    .replace(/(^|\s)[-—–](\d)/g, '$1负$2')
    .replace(/(\d+(?:\.\d+)?)\s*%/g, '百分之$1')
    .replace(/([A-Za-z])['’]([A-Za-z])/g, '$1$2')
  return spoken
    .replace(/[，。！？；：、,.!?;:"'“”‘’\-—–_+/\\|@#$%^&*()\[\]{}<>《》〈〉「」『』【】…·~`]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

/**
 * 流式播报分片：模型边生成边喂 token，这里按句交出可播段。
 *
 * 规则与 speechLines 一致（短句并入下一句、长句在逗号处封顶），只是把
 * 「整段一次性切」改成有状态：凑不够最短长度的句子先留在缓冲里，等下一句
 * 一起播；情绪标签可能被 token 拆开（`[ha` + `ppy]`），只在标签完整后切。
 * `flush()` 交出模型结束时的尾段。
 */
export function createSpeechChunker(fallback: IslandEmotion = 'neutral') {
  let buffer = ''
  const tag = new RegExp(`\\[(${EMOTIONS})\\]`, 'i')

  /** `from` 之后的可切边界（截到边界字符/标签之后），没有返回 -1。 */
  function boundary(from = 0) {
    for (let index = from; index < buffer.length; index++) {
      if (SPEECH_BOUNDARY.test(buffer[index])) {
        // 句末标点可能只是句子的一半：标签还没到就多等一个 token。
        if (index + 1 >= buffer.length || tagAhead(buffer.slice(index + 1))) continue
        return index + 1
      }
      if (buffer[index] === '[') {
        const hit = tag.exec(buffer.slice(index))
        if (hit?.index === 0) return index + hit[0].length
      }
    }
    return -1
  }

  /** 切下头部；整段还不够最短播报长度时原样留在缓冲里等后续 token。 */
  function take(cut: number): SpeechSegment[] {
    const head = buffer.slice(0, cut)
    const lines = speechLines(head, fallback)
    if (!lines.length) return []
    if (lines.reduce((sum, line) => sum + speechLength(line.text), 0) < MIN_SPEECH_CHARS) return []
    buffer = buffer.slice(cut)
    return lines
  }

  function push(token: string): SpeechSegment[] {
    if (!token) return []
    buffer += token
    const segments: SpeechSegment[] = []
    // 上一处边界太短就继续找下一处，让短句和后一句一起交出去。
    let from = 0
    for (;;) {
      const cut = boundary(from)
      if (cut < 0) break
      const lines = take(cut)
      if (!lines.length) {
        from = cut
        continue
      }
      segments.push(...lines)
      from = 0
    }
    // 长时间没有标点也要及时开口，避免等整段生成完。
    if (!segments.length && speechLength(buffer) > MAX_SPEECH_CHARS) {
      const head = safeCut(buffer, MAX_SPEECH_CHARS)
      if (head > 0) segments.push(...take(head))
    }
    return segments
  }

  function flush(): SpeechSegment[] {
    const head = buffer
    buffer = ''
    return head.trim() ? speechLines(head, fallback) : []
  }

  return { push, flush }
}
