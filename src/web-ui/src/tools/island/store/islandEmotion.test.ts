import { describe, expect, it } from 'vitest'
import { cleanSpeechText, createSpeechChunker, extractAssistantReport, jevEmotion, plainIslandText, speechLines } from './islandEmotion'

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

describe('jevEmotion TTS mapping', () => {
  it('maps the 8-class JEV labels onto the 5 TTS emotions', () => {
    expect(jevEmotion('happy')).toBe('happy')
    expect(jevEmotion('excited')).toBe('happy')
    expect(jevEmotion('curious')).toBe('curious')
    expect(jevEmotion('surprised')).toBe('curious')
    // 情绪头对事实类回复过度预测 concerned，TTS 侧一律回中性。
    expect(jevEmotion('concerned')).toBe('neutral')
    expect(jevEmotion('sad')).toBe('neutral')
    expect(jevEmotion('thinking')).toBe('neutral')
    expect(jevEmotion('neutral')).toBe('neutral')
    expect(jevEmotion(undefined)).toBe('neutral')
  })
})

describe('cleanSpeechText TTS input', () => {
  it('drops quotes, brackets, markdown and ellipsis that break TTS', () => {
    expect(cleanSpeechText('「你好」（微笑）**加粗**…再见！')).toBe('你好微笑加粗 再见')
  })

  it('strips punctuation and line breaks from TTS input while keeping number meaning', () => {
    expect(cleanSpeechText('今天 3-6℃，有小雨。')).toBe('今天 3到6℃ 有小雨')
    expect(cleanSpeechText("It's fine, thanks.")).toBe('Its fine thanks')
    expect(cleanSpeechText('第一行，有标点：\n第二行（括号）；第三行！')).toBe('第一行 有标点 第二行括号 第三行')
    expect(cleanSpeechText('温度 -5℃，涨幅 40%。')).toBe('温度 负5℃ 涨幅 百分之40')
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

  it('drops inline numbering that follows an emotion tag or sentence end', () => {
    expect(plainIslandText('React 19 主要有三点： [neutral] 1. 并发渲染 2. Compiler 3. Actions'))
      .toBe('React 19 主要有三点： [neutral] 并发渲染，Compiler，Actions')
    expect(plainIslandText('先处理五花肉。[neutral] 1. 焯水'))
      .toBe('先处理五花肉。[neutral] 焯水')
    expect(plainIslandText('结论如下： [calm] 1. 天气晴 2. 气温五度'))
      .toBe('结论如下： [calm] 天气晴，气温五度')
  })
})

describe('extractAssistantReport 正文提取', () => {
  it('保留正文并去掉结尾的已核验引文段', () => {
    expect(extractAssistantReport('Chrome 当前标签页标题是「DeepSeek」。\n\n已核验：`TabItem "DeepSeek"`'))
      .toBe('Chrome 当前标签页标题是「DeepSeek」。')
  })

  it('兼容模型在正文前误加「已核验：」开场且结尾再附一段引文', () => {
    const reply = [
      '已核验：通过 `inspect` 返回的 TabItem 列表如下：',
      '',
      '- `TabItem "DeepSeek | 深度求索" [selected=false]`',
      '- `TabItem "南通建行" [selected=true]`',
      '',
      '即 Chrome 当前共 **2** 个标签页。',
      '',
      '已核验：`TabItem "DeepSeek | 深度求索" [selected=false]`',
    ].join('\n')
    const report = extractAssistantReport(reply)
    expect(report).toContain('TabItem "DeepSeek | 深度求索"')
    expect(report).toContain('即 Chrome 当前共 2 个标签页。')
    expect(report).not.toContain('已核验')
  })

  it('只有一段已核验引文时也保留引文内容', () => {
    expect(extractAssistantReport('已核验：`TabItem "DeepSeek"`')).toBe('TabItem "DeepSeek"')
  })

  it('已核验引文误抄 UIA 元数据时去掉元数据行、保留正文结论', () => {
    const reply = [
      '已核验：',
      '```',
      'window_id=4393820 pid=30380 elements=26 snapshot_id=s00000004 ui_tree_revision=1797727521578528',
      '```',
      '',
      '已写入「第四十四轮测试」到记事本文档。',
    ].join('\n')
    const report = extractAssistantReport(reply)
    expect(report).toContain('第四十四轮测试')
    expect(report).not.toContain('window_id=')
    expect(report).not.toContain('snapshot_id=')
  })
})
