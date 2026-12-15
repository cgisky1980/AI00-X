import { describe, expect, it } from 'vitest'
import { cleanSpeechText, createSpeechChunker, plainIslandText, speechLines } from './islandEmotion'

describe('speechLines emotion contract', () => {
  it('parses sentence-end emotion tags', () => {
    expect(speechLines('今天大家真的辛苦了。[calm]\n明天早上我们再见面。[happy]')).toEqual([
      { text: '今天大家真的辛苦了。', emotion: 'calm' },
      { text: '明天早上我们再见面。', emotion: 'happy' },
    ])
  })

  it('strips legacy leading tags from history', () => {
    expect(speechLines('[curious] 你想查哪个城市？')).toEqual([
      { text: '你想查哪个城市？', emotion: 'curious' },
    ])
  })

  it('uses fallback emotion for host-generated speech', () => {
    expect(speechLines('好，我查一下。', 'happy')).toEqual([
      { text: '好，我查一下。', emotion: 'happy' },
    ])
  })
})

describe('createSpeechChunker streamed speech', () => {
  it('merges short sentences across tokens', () => {
    const chunker = createSpeechChunker()
    expect(chunker.push('你好。')).toEqual([])
    expect(chunker.push('今天天气不错。')).toEqual([])
    expect(chunker.push('那走吧。')).toEqual([
      { text: '你好。今天天气不错。', emotion: 'neutral' },
    ])
    expect(chunker.flush()).toEqual([{ text: '那走吧。', emotion: 'neutral' }])
  })

  it('waits for an emotion tag split across tokens', () => {
    const chunker = createSpeechChunker()
    expect(chunker.push('今天天气真不错啊[ha')).toEqual([])
    expect(chunker.push('ppy]')).toEqual([
      { text: '今天天气真不错啊', emotion: 'happy' },
    ])
  })

  it('caps long punctuation-free text before the stream ends', () => {
    const chunker = createSpeechChunker()
    const segments = chunker.push('很长的句子'.repeat(16))
    expect(segments.length).toBe(1)
    expect(Array.from(segments[0].text).length).toBe(60)
    expect(chunker.flush()).toEqual([{ text: '很长的句子'.repeat(4), emotion: 'neutral' }])
  })
})

describe('cleanSpeechText TTS input', () => {
  it('drops quotes, brackets, markdown and ellipsis that break TTS', () => {
    expect(cleanSpeechText('「你好」（微笑）**加粗**…再见！')).toBe('你好微笑加粗，再见！')
  })

  it('keeps normal sentence punctuation and English words intact', () => {
    expect(cleanSpeechText('今天 3-6℃，有小雨。')).toBe('今天 3-6℃，有小雨。')
    expect(cleanSpeechText("It's fine, thanks.")).toBe("It's fine, thanks.")
  })
})

describe('plainIslandText markdown cleanup', () => {
  it('unwraps bold, list markers and headings from a numbered answer', () => {
    expect(plainIslandText([
      '### React 19 的主要特性',
      '1. **React Compiler**：自动优化渲染。',
      '2. **Actions**：表单提交更简单。',
      '- `useOptimistic` 处理乐观更新。',
    ].join('\n'))).toBe([
      'React 19 的主要特性',
      'React Compiler：自动优化渲染。',
      'Actions：表单提交更简单。',
      'useOptimistic 处理乐观更新。',
    ].join('\n'))
  })

  it('keeps emotion tags and normal punctuation untouched', () => {
    expect(plainIslandText('今天北京晴，-5℃。[neutral]\n明天多云。[calm]'))
      .toBe('今天北京晴，-5℃。[neutral]\n明天多云。[calm]')
  })

  it('turns links and tables into readable text', () => {
    expect(plainIslandText('详见[官方文档](https://react.dev)。'))
      .toBe('详见官方文档。')
    expect(plainIslandText('| 项目 | 值 |\n| --- | --- |\n| 气温 | -5℃ |'))
      .toBe('项目 值\n--- ---\n气温 -5℃')
  })

  it('does not touch decimals or times that merely start with digits', () => {
    expect(plainIslandText('3.5 元一斤，7:00 开门。')).toBe('3.5 元一斤，7:00 开门。')
  })
})
