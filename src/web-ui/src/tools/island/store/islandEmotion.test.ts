import { describe, expect, it } from 'vitest'
import { speechLines } from './islandEmotion'

describe('speechLines emotion contract', () => {
  it('parses sentence-end emotion tags', () => {
    expect(speechLines('今天辛苦了。[calm]\n明天见。[happy]')).toEqual([
      { text: '今天辛苦了。', emotion: 'calm' },
      { text: '明天见。', emotion: 'happy' },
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
