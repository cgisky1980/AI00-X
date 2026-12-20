import { describe, expect, it } from 'vitest'
import {
  CALCULATOR_CLEAR_SKILL,
  CALCULATOR_READ_SKILL,
  CHROME_INSPECT_SKILL,
  CHROME_NEW_TAB_SKILL,
  CHROME_NEXT_TAB_SKILL,
  CHROME_RELOAD_SKILL,
  NOTEPAD_APPEND_SKILL,
  NOTEPAD_CLEAR_SKILL,
  NOTEPAD_READ_SKILL,
  NOTEPAD_WRITE_SKILL,
  verifyCalculatorClearReceipt,
  verifyCalculatorDisplayReceipt,
  verifyChromeNextTabReceipt,
  verifyChromeNewTabReceipt,
  verifyChromeReloadReceipt,
  verifyChromeTabListReceipt,
  verifyNotepadClearReceipt,
  verifyNotepadDocumentReceipt,
  verifyNotepadWriteReceipt,
  verifyNotepadAppendReceipt,
  extractNotepadWriteText,
  extractNotepadAppendText,
  decideSkillMatch,
  evaluateSkillShadow,
  isDirectLessonReadInstruction,
  isNotepadAppendForApp,
  isNotepadAppendInstruction,
  predictSkillBinding,
} from './islandCuaSkills'

describe('计算器读数确定性技能验证器', () => {
  it('识别专用脚本紧凑回执里的唯一显示值，保留负号、小数与千分位', () => {
    expect(verifyCalculatorDisplayReceipt('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 0')).toEqual({ status: 'pass', value: '0' })
    expect(verifyCalculatorDisplayReceipt('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 -12.5')).toEqual({ status: 'pass', value: '-12.5' })
    expect(verifyCalculatorDisplayReceipt('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 1,234.50')).toEqual({ status: 'pass', value: '1,234.50' })
  })

  it('识别通用 inspect 原始 UIA 里唯一的「显示为」结果行', () => {
    const raw = '- Window "计算器"\n  - [27] Text "显示为 42" [id=display actions=[text]]\n  - [28] Button "清除"'
    expect(verifyCalculatorDisplayReceipt(raw)).toEqual({ status: 'pass', value: '42' })
  })

  it('多个候选显示或错误回执判 fail，缺显示字段判 unknown', () => {
    const two = '  - [1] Text "显示为 1"\n  - [2] Text "显示为 2"'
    expect(verifyCalculatorDisplayReceipt(two)).toMatchObject({ status: 'fail', reason: 'ambiguous-display' })
    expect(verifyCalculatorDisplayReceipt('未找到唯一格式的「显示为 …」结果控件')).toMatchObject({ status: 'fail', reason: 'error-receipt' })
    expect(verifyCalculatorDisplayReceipt('  - Window "计算器"')).toMatchObject({ status: 'unknown', reason: 'missing-display' })
    expect(verifyCalculatorDisplayReceipt('')).toMatchObject({ status: 'unknown', reason: 'empty-receipt' })
  })
})

describe('计算器清除按钮技能验证器（控制影子）', () => {
  it('点击清除且显示为 0 通过；非 0/多候选判 fail；缺显示值或错误回执分别 unknown/fail', () => {
    expect(verifyCalculatorClearReceipt('已点击「清除」；显示为 0；清除条目')).toEqual({ status: 'pass', value: '0' })
    expect(verifyCalculatorClearReceipt('已点击「清除」；显示为 5')).toMatchObject({ status: 'fail', reason: 'not-zero' })
    expect(verifyCalculatorClearReceipt('已点击「清除」；显示为 0；显示为 5')).toMatchObject({ status: 'fail', reason: 'ambiguous-display' })
    expect(verifyCalculatorClearReceipt('已点击「清除」按钮，未读取到明确的显示值')).toMatchObject({ status: 'unknown', reason: 'missing-display' })
    expect(verifyCalculatorClearReceipt('计算器未找到目标控件：清除')).toMatchObject({ status: 'fail', reason: 'error-receipt' })
  })

  it('计算器清除影子绑定，读数/历史条目/否定/知识问法不误绑', () => {
    const clearObs = {
      text: '已点击「清除」；显示为 0；清除条目',
      sample: { tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' },
    }
    const shadow = evaluateSkillShadow({
      instruction: '把计算器上的结果显示清除掉',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' }],
      observations: [clearObs],
      verified: true,
      actionHint: 'control',
    })
    expect(shadow).toMatchObject({
      skillId: CALCULATOR_CLEAR_SKILL.id,
      command: 'clear-calculator',
      risk: 'control',
      independentVerify: 'pass',
      extractedValue: '0',
      bindingMismatch: false,
      evidenceGap: false,
      decision: { choice: CALCULATOR_CLEAR_SKILL.id, abstain: false, agreed: true },
    })
    expect(evaluateSkillShadow({
      instruction: '计算器现在显示多少',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' }],
      observations: [clearObs],
      verified: true,
    })).toMatchObject({
      skillId: CALCULATOR_READ_SKILL.id,
      predictionMissed: true,
      reason: 'prediction-not-executed',
      independentVerify: 'unknown',
    })
    expect(evaluateSkillShadow({
      instruction: '计算器里清除历史记录',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' }],
      observations: [clearObs],
      verified: true,
    })).toBeUndefined()
    expect(evaluateSkillShadow({
      instruction: '不要清空计算器，显示多少',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' }],
      observations: [clearObs],
      verified: true,
    })).toMatchObject({ skillId: CALCULATOR_READ_SKILL.id, predictionMissed: true })
    expect(evaluateSkillShadow({
      instruction: '计算器怎么清空',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' }],
      observations: [clearObs],
      verified: true,
    })).toBeUndefined()
  })
})

describe('Chrome 控制技能验证器（影子）', () => {
  it('下一个标签页回执要求前后选中标题非空且不同', () => {
    expect(verifyChromeNextTabReceipt('切换前：百度一下，你就知道；切换后：GitHub')).toEqual({ status: 'pass', value: 'GitHub' })
    expect(verifyChromeNextTabReceipt('切换前：新标签页；切换后：新标签页')).toMatchObject({ status: 'unknown', reason: 'same-title-ambiguous' })
    expect(verifyChromeNextTabReceipt('未识别到当前选中的 Chrome 标签页')).toMatchObject({ status: 'fail', reason: 'error-receipt' })
    expect(verifyChromeNextTabReceipt('随便什么输出')).toMatchObject({ status: 'unknown', reason: 'missing-before-after' })
  })

  it('原生直连下一标签页回执：按位次+数量核验（同标题可判定、越界/非下一位/数量不符判 fail）', () => {
    expect(verifyChromeNextTabReceipt('【只读核验】Chrome 标签页数量：5；切换前：3/5 TabC；切换后：4/5 TabD'))
      .toEqual({ status: 'pass', value: '4/5 TabD' })
    expect(verifyChromeNextTabReceipt('【只读核验】Chrome 标签页数量：2；切换前：1/2 新标签页；切换后：2/2 新标签页'))
      .toEqual({ status: 'pass', value: '2/2 新标签页' })
    expect(verifyChromeNextTabReceipt('【只读核验】Chrome 标签页数量：5；切换前：5/5 E；切换后：1/5 A'))
      .toEqual({ status: 'pass', value: '1/5 A' })
    expect(verifyChromeNextTabReceipt('【只读核验】Chrome 标签页数量：5；切换前：3/5 404 错误；切换后：4/5 无法访问'))
      .toMatchObject({ status: 'pass' })
    expect(verifyChromeNextTabReceipt('【只读核验】Chrome 标签页数量：5；切换前：3/5 C；切换后：5/5 E'))
      .toMatchObject({ status: 'fail', reason: 'not-next-tab' })
    expect(verifyChromeNextTabReceipt('【只读核验】Chrome 标签页数量：5；切换前：2/5 B；切换后：3/4 C'))
      .toMatchObject({ status: 'fail', reason: 'tab-count-mismatch' })
  })

  it('刷新标签页只发送 Ctrl+R 且标题不变时缺独立加载证据，记 unknown', () => {
    const receipt = '已向当前激活标签页发送 Ctrl+R；刷新前：Tailscale；刷新后：Tailscale'
    expect(verifyChromeReloadReceipt(receipt)).toMatchObject({ status: 'unknown', reason: 'reload-needs-load-evidence' })
    expect(verifyChromeReloadReceipt('已向当前激活标签页发送 Ctrl+R')).toMatchObject({ status: 'unknown', reason: 'missing-before-after-readback' })
    expect(verifyChromeReloadReceipt('刷新失败：无法连接')).toMatchObject({ status: 'fail', reason: 'error-receipt' })
  })

  it('标签页列表验证器：数量与标题行一致通过，不一致/错误/缺头分别判定', () => {
    expect(verifyChromeTabListReceipt('Chrome 标签页数量：2\nGitHub\n百度一下，你就知道'))
      .toEqual({ status: 'pass', value: '2 tabs: GitHub / 百度一下，你就知道' })
    expect(verifyChromeTabListReceipt('Chrome 标签页数量：2\n404 错误\n无法访问此网站'))
      .toMatchObject({ status: 'pass' })
    expect(verifyChromeTabListReceipt('Chrome 标签页数量：2\nGitHub'))
      .toMatchObject({ status: 'fail', reason: 'tab-count-mismatch' })
    expect(verifyChromeTabListReceipt('Chrome 标签页数量：0\n'))
      .toMatchObject({ status: 'fail', reason: 'invalid-tab-count' })
    expect(verifyChromeTabListReceipt('未定位到 TabItem，请核实窗口状态。'))
      .toMatchObject({ status: 'fail', reason: 'error-receipt' })
    expect(verifyChromeTabListReceipt('随便什么输出'))
      .toMatchObject({ status: 'unknown', reason: 'missing-tab-count-header' })
  })

  it('标签页列表验证器兼容通用 inspect 原始 UIA 树：解析 TabItem、反转义并识别截断', () => {
    const raw = [
      'window_id=922178 pid=40716 elements=534 snapshot_id=s00000001',
      '',
      '- Window "Chrome"',
      '  - Pane "Chrome"',
      '    - [511] TabItem "DeepSeek | 深度求索" [id=view_20 selected=false actions=[select]]',
      '    - [513] TabItem "含 \\"引用\\" 的标签" [id=view_20 selected=true actions=[select]]',
    ].join('\n')
    expect(verifyChromeTabListReceipt(raw))
      .toEqual({ status: 'pass', value: '2 tabs: DeepSeek | 深度求索 / 含 "引用" 的标签' })
    expect(verifyChromeTabListReceipt(`${raw}\n…（中间省略）…`))
      .toMatchObject({ status: 'unknown', reason: 'raw-tree-truncated' })
    expect(verifyChromeTabListReceipt(`${raw}\nPARTIAL TREE`))
      .toMatchObject({ status: 'unknown', reason: 'raw-tree-truncated' })
    expect(verifyChromeTabListReceipt('- Window "Chrome"\n  - [510] Button "标签页搜索" [actions=[expand]]'))
      .toMatchObject({ status: 'unknown', reason: 'missing-tab-count-header' })
    expect(verifyChromeTabListReceipt('- Window "Chrome"\n  - [511] TabItem "" [actions=[select]]'))
      .toMatchObject({ status: 'unknown', reason: 'empty-tab-title' })
  })

  it('新建标签页只发送 Ctrl+T 且无标签计数读回时记 unknown', () => {
    expect(verifyChromeNewTabReceipt('已在 Chrome 中发送 Ctrl+T'))
      .toMatchObject({ status: 'unknown', reason: 'new-tab-needs-tab-count-evidence' })
    expect(verifyChromeNewTabReceipt('')).toMatchObject({ status: 'unknown', reason: 'empty-receipt' })
    expect(verifyChromeNewTabReceipt('新建标签页失败：无法连接'))
      .toMatchObject({ status: 'fail', reason: 'error-receipt' })
  })

  it('原生直连新建标签页回执：标签数量恰好 +1 且选中新标签才通过', () => {
    expect(verifyChromeNewTabReceipt('【只读核验】Chrome 标签页数量：5→6；新选中：6/6 新标签页'))
      .toEqual({ status: 'pass', value: '5→6 新标签页' })
    expect(verifyChromeNewTabReceipt('【只读核验】Chrome 标签页数量：5→5；新选中：5/5 新标签页'))
      .toMatchObject({ status: 'fail', reason: 'tab-count-not-incremented' })
    expect(verifyChromeNewTabReceipt('【只读核验】Chrome 标签页数量：0→1'))
      .toMatchObject({ status: 'fail', reason: 'tab-count-not-incremented' })
  })
})

describe('记事本只读文档技能验证器（影子）', () => {
  const receipt = (content: string, declared = content.length, title = '无标题 - 记事本') =>
    `记事本只读检查｜文档数量：1｜窗口标题：${title}\n文档内容（${declared} 字符）：\n${content}`

  it('声明字符数与正文一致时通过并抽取正文前缀', () => {
    expect(verifyNotepadDocumentReceipt(receipt('你好abc'))).toEqual({ status: 'pass', value: '你好abc' })
    expect(verifyNotepadDocumentReceipt(receipt(''))).toEqual({ status: 'pass', value: '' })
    const long = '一'.repeat(100)
    expect(verifyNotepadDocumentReceipt(receipt(long))).toEqual({ status: 'pass', value: `${'一'.repeat(80)}…` })
  })

  it('字符数不符判 fail；缺标题/正文或超长判 unknown；错误回执判 fail', () => {
    expect(verifyNotepadDocumentReceipt(receipt('abcdef', 5))).toMatchObject({ status: 'fail', reason: 'length-mismatch' })
    expect(verifyNotepadDocumentReceipt(receipt('abcdef', 6000))).toMatchObject({ status: 'unknown', reason: 'content-too-long-or-clipped' })
    expect(verifyNotepadDocumentReceipt('记事本只读检查｜文档数量：1｜窗口标题：X')).toMatchObject({ status: 'unknown', reason: 'missing-document-content' })
    expect(verifyNotepadDocumentReceipt('随便什么输出')).toMatchObject({ status: 'unknown', reason: 'missing-notepad-header' })
    expect(verifyNotepadDocumentReceipt('未找到可读的记事本文档（X）')).toMatchObject({ status: 'fail', reason: 'error-receipt' })
    expect(verifyNotepadDocumentReceipt(receipt('这里有错误和无法识别的文字'))).toMatchObject({ status: 'pass' })
  })

  it('兼容通用 inspect 原始 UIA 树：Document value 正文/空文档/转义/截断/多控件', () => {
    const raw = (line: string) => `window_id=4393820 pid=30380 elements=27 snapshot_id=s00000001\n\n- Window "无标题 - Notepad"\n${line}`
    expect(verifyNotepadDocumentReceipt(raw('    - [0] Document "文本编辑器" [actions=[set_value,text,scroll]]')))
      .toEqual({ status: 'pass', value: '' })
    expect(verifyNotepadDocumentReceipt(raw('    - [0] Document "文本编辑器" [value="明天开会" actions=[set_value,text]]')))
      .toEqual({ status: 'pass', value: '明天开会' })
    expect(verifyNotepadDocumentReceipt(raw('    - [0] Document "文本编辑器" [value="他说\\"你好\\"" actions=[set_value,text]]')))
      .toEqual({ status: 'pass', value: '他说"你好"' })
    expect(verifyNotepadDocumentReceipt(raw(`    - [0] Document "文本编辑器" [value="${'a'.repeat(5001)}" actions=[set_value,text]]`)))
      .toMatchObject({ status: 'unknown', reason: 'content-too-long' })
    expect(verifyNotepadDocumentReceipt(`${raw('    - [0] Document "文本编辑器" [value="明天开会"]')}\n…（中间省略）…`))
      .toMatchObject({ status: 'unknown', reason: 'raw-tree-truncated' })
    expect(verifyNotepadDocumentReceipt(raw('    - [0] Document "文本编辑器" [value="一"]\n    - [1] Document "文本编辑器" [value="二"]')))
      .toMatchObject({ status: 'unknown', reason: 'ambiguous-document' })
    expect(verifyNotepadDocumentReceipt(raw('    - [1] Pane "编辑区"')))
      .toMatchObject({ status: 'unknown', reason: 'missing-document-control' })
  })

  it('记事本读数影子绑定；清空/知识问法不绑定', () => {
    const obs = (text: string) => ({
      text,
      sample: { tool: 'window_cli', ok: true, windowCliCommand: 'inspect' },
    })
    const shadow = evaluateSkillShadow({
      instruction: '记事本里现在写的是什么文字',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs(receipt('明天开会'))],
      verified: true,
      actionHint: 'read',
    })
    expect(shadow).toMatchObject({
      skillId: NOTEPAD_READ_SKILL.id,
      skillVersion: NOTEPAD_READ_SKILL.version,
      command: 'inspect',
      independentVerify: 'pass',
      extractedValue: '明天开会',
      bindingMismatch: false,
      evidenceGap: false,
      decision: { choice: NOTEPAD_READ_SKILL.id, abstain: false, agreed: true },
    })
    const rawShadow = evaluateSkillShadow({
      instruction: '记事本里现在写的是什么文字',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('- Window "无标题 - Notepad"\n  - [0] Document "文本编辑器" [value="明天开会" actions=[set_value,text]]')],
      verified: true,
    })
    expect(rawShadow).toMatchObject({
      skillId: NOTEPAD_READ_SKILL.id,
      independentVerify: 'pass',
      extractedValue: '明天开会',
      bindingMismatch: false,
      evidenceGap: false,
    })
    expect(evaluateSkillShadow({
      instruction: '把记事本里的内容清空',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs(receipt('明天开会'))],
      verified: true,
    })).toMatchObject({
      skillId: NOTEPAD_CLEAR_SKILL.id,
      predictionMissed: true,
      reason: 'prediction-not-executed',
    })
    expect(evaluateSkillShadow({
      instruction: '记事本怎么查看内容',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs(receipt('明天开会'))],
      verified: true,
    })).toBeUndefined()
  })

  it('写入验证器：回执正文与显式槽位一致通过，不符判 fail，缺槽位/错误回执分别显示 unknown/fail', () => {
    const instruction = '把记事本里的内容改成「明天开会」'
    expect(extractNotepadWriteText(instruction)).toBe('明天开会')
    expect(verifyNotepadWriteReceipt(receipt('明天开会'), { instruction })).toEqual({ status: 'pass', value: 'written 4 chars' })
    expect(verifyNotepadWriteReceipt(receipt('别的文字'), { instruction })).toMatchObject({ status: 'fail', reason: 'content-mismatch' })
    expect(verifyNotepadWriteReceipt(receipt('明天开会'))).toMatchObject({ status: 'unknown', reason: 'missing-expected-text' })
    expect(verifyNotepadWriteReceipt('未找到可写的记事本文档', { instruction })).toMatchObject({ status: 'fail', reason: 'error-receipt' })
    const raw = `window_id=4393820 pid=30380 elements=26 snapshot_id=s00000001\n\n- Window "*明天开会 - Notepad"\n    - [0] Document "文本编辑器" [value="明天开会" actions=[set_value,text,scroll]]`
    expect(verifyNotepadWriteReceipt(raw, { instruction })).toEqual({ status: 'pass', value: 'written 4 chars' })
  })

  it('写入槽位提取：只认显式引号/冒号正文，追加/读取/清空/否定/缺槽位不绑定', () => {
    for (const [instruction, expected] of [
      ['把记事本里的内容改成「明天开会」', '明天开会'],
      ['在记事本里写上“你好”', '你好'],
      ['在记事本里输入：abc123', 'abc123'],
      ['把记事本内容替换为「会议记录」', '会议记录'],
    ] as const) {
      expect(extractNotepadWriteText(instruction), instruction).toBe(expected)
    }
    for (const instruction of [
      '在记事本末尾追加「明天开会」',
      '记事本里现在写的是什么文字',
      '把记事本里的内容清空',
      '不要往记事本里写入「x」',
      '记事本怎么写入文字',
      '把记事本内容改成',
      '把记事本内容改成<文本>',
      '把记事本内容改成「x」然后发给微信',
      '把记事本内容改成「x」然后打开浏览器',
      '把记事本内容改成「x」打印出来',
    ]) {
      expect(extractNotepadWriteText(instruction), instruction).toBeUndefined()
    }
  })

  it('追加槽位与前后比对验证器：紧凑回执/写前写后原 UIA 通过，缺写前未知、正文不符失败', () => {
    expect(extractNotepadAppendText('在记事本末尾追加「明天开会」')).toBe('明天开会')
    expect(extractNotepadAppendText('把「你好」追加到记事本末尾')).toBe('你好')
    expect(extractNotepadAppendText('记事本最后加上：abc')).toBe('abc')
    expect(extractNotepadAppendText('在记事本末尾追加')).toBeUndefined()
    expect(extractNotepadAppendText('记事本怎么追加内容')).toBeUndefined()
    expect(extractNotepadAppendText('在记事本末尾追加<文本>')).toBeUndefined()
    const instruction = '在记事本末尾追加「明天开会」'
    const compact = '记事本追加检查｜文档数量：1｜窗口标题：无标题 - Notepad\n追加前（4 字符）：\n原有内容\n追加后（8 字符）：\n原有内容明天开会'
    expect(verifyNotepadAppendReceipt(compact, { instruction })).toEqual({ status: 'pass', value: 'appended 4 chars' })
    const emptyCompact = '记事本追加检查｜文档数量：1｜窗口标题：无标题 - Notepad\n追加前（0 字符）：\n\n追加后（4 字符）：\n明天开会'
    expect(verifyNotepadAppendReceipt(emptyCompact, { instruction })).toEqual({ status: 'pass', value: 'appended 4 chars' })
    const badLength = '记事本追加检查｜文档数量：1｜窗口标题：X\n追加前（5 字符）：\n原有内容\n追加后（8 字符）：\n原有内容明天开会'
    expect(verifyNotepadAppendReceipt(badLength, { instruction })).toMatchObject({ status: 'fail', reason: 'length-mismatch' })
    const before = '- Window "无标题 - Notepad"\n  - [0] Document "文本编辑器" [value="原有内容" actions=[set_value,text]]'
    const after = '- Window "无标题 - Notepad"\n  - [0] Document "文本编辑器" [value="原有内容明天开会" actions=[set_value,text]]'
    expect(verifyNotepadAppendReceipt(after, { instruction, observations: [before] })).toEqual({ status: 'pass', value: 'appended 4 chars' })
    expect(verifyNotepadAppendReceipt(after, { instruction })).toMatchObject({ status: 'unknown', reason: 'missing-before-content' })
    const wrongAfter = '- Window "无标题 - Notepad"\n  - [0] Document "文本编辑器" [value="原有内容明天" actions=[set_value,text]]'
    expect(verifyNotepadAppendReceipt(wrongAfter, { instruction, observations: [before] })).toMatchObject({ status: 'fail', reason: 'append-content-mismatch' })
  })

  it('追加影子绑定：写前 inspect + 写后 input-text 前后比对通过', () => {
    const before = '- Window "无标题 - Notepad"\n  - [0] Document "文本编辑器" [value="原有内容" actions=[set_value,text]]'
    const after = '- Window "无标题 - Notepad"\n  - [0] Document "文本编辑器" [value="原有内容明天开会" actions=[set_value,text]]'
    const shadow = evaluateSkillShadow({
      instruction: '在记事本末尾追加「明天开会」',
      appId: 'notepad-type-last',
      callLog: [
        { tool: 'window_cli', ok: true, windowCliCommand: 'inspect' },
        { tool: 'window_cli', ok: true, windowCliCommand: 'input-text' },
      ],
      observations: [
        { text: before, sample: { tool: 'window_cli', ok: true, windowCliCommand: 'inspect' } },
        { text: after, sample: { tool: 'window_cli', ok: true, windowCliCommand: 'input-text' } },
      ],
      verified: true,
      actionHint: 'write',
    })
    expect(shadow).toMatchObject({
      skillId: NOTEPAD_APPEND_SKILL.id,
      command: 'input-text',
      independentVerify: 'pass',
      extractedValue: 'appended 4 chars',
      bindingMismatch: false,
      evidenceGap: false,
      decision: { choice: NOTEPAD_APPEND_SKILL.id, abstain: false, agreed: true },
    })
  })

  it('清空文档验证器：空文档通过，仍含文字/未核验失败，缺回执字段未知', () => {
    expect(verifyNotepadClearReceipt('窗口：无标题 - Notepad\nDocument 内容：（空）')).toEqual({ status: 'pass', value: 'empty' })
    expect(verifyNotepadClearReceipt('窗口：未找到.txt - Notepad\nDocument 内容：（空）')).toEqual({ status: 'pass', value: 'empty' })
    expect(verifyNotepadClearReceipt('窗口：无标题 - Notepad\nDocument 内容：（空）\n清空未能核验，文档仍含文字。'))
      .toMatchObject({ status: 'fail', reason: 'clear-not-verified' })
    expect(verifyNotepadClearReceipt('窗口：无标题 - Notepad\nDocument 内容：旧文字'))
      .toMatchObject({ status: 'fail', reason: 'document-not-empty' })
    expect(verifyNotepadClearReceipt('未找到可设置值的记事本文档编辑区；未作更改。'))
      .toMatchObject({ status: 'fail', reason: 'error-receipt' })
    expect(verifyNotepadClearReceipt('窗口：无标题 - Notepad')).toMatchObject({ status: 'unknown', reason: 'missing-document-content' })
  })

  it('记事本清空影子绑定与误绑定/未命中判定', () => {
    const clearObs = (text: string) => ({
      text,
      sample: { tool: 'window_cli', ok: true, windowCliCommand: 'clear-document' },
    })
    const pass = evaluateSkillShadow({
      instruction: '把记事本当前的内容清空掉',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-document' }],
      observations: [clearObs('窗口：无标题 - Notepad\nDocument 内容：（空）')],
      verified: true,
      actionHint: 'write',
    })
    expect(pass).toMatchObject({
      skillId: NOTEPAD_CLEAR_SKILL.id,
      command: 'clear-document',
      independentVerify: 'pass',
      extractedValue: 'empty',
      bindingMismatch: false,
      evidenceGap: false,
      decision: { choice: NOTEPAD_CLEAR_SKILL.id, abstain: false, agreed: true },
    })
    const mismatch = evaluateSkillShadow({
      instruction: '把记事本当前的内容清空掉',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-document' }],
      observations: [clearObs('窗口：无标题 - Notepad\nDocument 内容：还没清掉')],
      verified: true,
    })
    expect(mismatch).toMatchObject({ independentVerify: 'fail', bindingMismatch: true, evidenceGap: false })
    expect(evaluateSkillShadow({
      instruction: '记事本里写了什么',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-document' }],
      observations: [clearObs('窗口：X\nDocument 内容：（空）')],
      verified: true,
    })).toMatchObject({ skillId: NOTEPAD_READ_SKILL.id, predictionMissed: true })
    expect(evaluateSkillShadow({
      instruction: '不要清空记事本，只看看内容',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-document' }],
      observations: [clearObs('窗口：X\nDocument 内容：（空）')],
      verified: true,
    })).toMatchObject({ skillId: NOTEPAD_READ_SKILL.id, predictionMissed: true })
  })
})

describe('确定性技能影子评估（只记录不改变执行）', () => {
  const obs = (text: string, command = 'inspect') => ({
    text,
    sample: { tool: 'window_cli', ok: true, windowCliCommand: command },
  })

  it('计算器 inspect 成功且独立验证通过时标记可直达/省去生成', () => {
    const shadow = evaluateSkillShadow({
      instruction: '计算器屏幕上当前的读数是什么',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 42')],
      verified: true,
    })
    expect(shadow).toMatchObject({
      skillId: CALCULATOR_READ_SKILL.id,
      skillVersion: CALCULATOR_READ_SKILL.version,
      command: 'inspect',
      wouldBind: true,
      wouldSkipGeneration: true,
      independentVerify: 'pass',
      extractedValue: '42',
      bindingMismatch: false,
      evidenceGap: false,
    })
  })

  it('现有 verified 但独立验证无法确认时记证据缺口而非误绑定', () => {
    const shadow = evaluateSkillShadow({
      instruction: '计算器现在显示多少',
      appId: 'inspect-applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('  - Window "计算器"')],
      verified: true,
    })
    expect(shadow).toMatchObject({
      wouldBind: true,
      independentVerify: 'unknown',
      bindingMismatch: false,
      evidenceGap: true,
    })
  })

  it('Chrome next-tab 回执通过；刷新回执缺加载证据记证据缺口；错误回执记误绑定', () => {
    const next = evaluateSkillShadow({
      instruction: 'Chrome里切到下一个标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'next-tab' }],
      observations: [obs('切换前：百度一下，你就知道；切换后：GitHub', 'next-tab')],
      verified: true,
    })
    expect(next).toMatchObject({
      skillId: 'chrome.next-tab',
      independentVerify: 'pass',
      extractedValue: 'GitHub',
      bindingMismatch: false,
      evidenceGap: false,
    })

    const reload = evaluateSkillShadow({
      instruction: 'Chrome里刷新当前标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'reload-tab' }],
      observations: [obs('已向当前激活标签页发送 Ctrl+R；刷新前：A；刷新后：A', 'reload-tab')],
      verified: true,
    })
    expect(reload).toMatchObject({
      skillId: 'chrome.reload-tab',
      independentVerify: 'unknown',
      reason: 'reload-needs-load-evidence',
      bindingMismatch: false,
      evidenceGap: true,
    })

    const broken = evaluateSkillShadow({
      instruction: 'Chrome里切到下一个标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'next-tab' }],
      observations: [obs('未识别到当前选中的 Chrome 标签页', 'next-tab')],
      verified: true,
    })
    expect(broken).toMatchObject({ independentVerify: 'fail', bindingMismatch: true, evidenceGap: false })
  })

  it('Chrome 只读标签页列表影子绑定，控制指令/知识问法不误绑', () => {
    const shadow = evaluateSkillShadow({
      instruction: 'Chrome窗口现在一共几个标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('Chrome 标签页数量：2\nGitHub\n百度一下，你就知道', 'inspect')],
      verified: true,
      actionHint: 'read',
    })
    expect(shadow).toMatchObject({
      skillId: CHROME_INSPECT_SKILL.id,
      command: 'inspect',
      independentVerify: 'pass',
      extractedValue: '2 tabs: GitHub / 百度一下，你就知道',
      bindingMismatch: false,
      evidenceGap: false,
      decision: { choice: CHROME_INSPECT_SKILL.id, abstain: false, agreed: true },
    })
    const rawShadow = evaluateSkillShadow({
      instruction: '看看Chrome当前打开了哪些标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('- Window "Chrome"\n  - [511] TabItem "GitHub" [selected=true]\n  - [513] TabItem "百度一下，你就知道"', 'inspect')],
      verified: true,
    })
    expect(rawShadow).toMatchObject({
      skillId: CHROME_INSPECT_SKILL.id,
      independentVerify: 'pass',
      extractedValue: '2 tabs: GitHub / 百度一下，你就知道',
      evidenceGap: false,
    })
    expect(evaluateSkillShadow({
      instruction: 'Chrome里切到下一个标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('Chrome 标签页数量：2\nA\nB', 'inspect')],
      verified: true,
    })).toMatchObject({ skillId: 'chrome.next-tab', predictionMissed: true })
    expect(evaluateSkillShadow({
      instruction: 'Chrome怎么查看标签页数量',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('Chrome 标签页数量：2\nA\nB', 'inspect')],
      verified: true,
    })).toBeUndefined()
  })

  it('Chrome 新建标签页影子绑定记证据缺口，不与下一标签页技能混淆', () => {
    const shadow = evaluateSkillShadow({
      instruction: 'Chrome里新建一个标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'new-tab' }],
      observations: [obs('已在 Chrome 中发送 Ctrl+T', 'new-tab')],
      verified: true,
      actionHint: 'control',
    })
    expect(shadow).toMatchObject({
      skillId: CHROME_NEW_TAB_SKILL.id,
      command: 'new-tab',
      independentVerify: 'unknown',
      reason: 'new-tab-needs-tab-count-evidence',
      bindingMismatch: false,
      evidenceGap: true,
      decision: { choice: CHROME_NEW_TAB_SKILL.id, abstain: false, agreed: true },
    })
    expect(evaluateSkillShadow({
      instruction: 'Chrome里切到下一个标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'new-tab' }],
      observations: [obs('已在 Chrome 中发送 Ctrl+T', 'new-tab')],
      verified: true,
    })).toMatchObject({ skillId: 'chrome.next-tab', predictionMissed: true })
  })

  it('指令不匹配技能适用范围时不产生影子绑定（知识问法/其他控制动作）', () => {
    expect(evaluateSkillShadow({
      instruction: '计算器怎么用',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 1')],
      verified: true,
    })).toBeUndefined()
    expect(evaluateSkillShadow({
      instruction: 'Chrome里关闭当前标签页',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'next-tab' }],
      observations: [obs('切换前：A；切换后：B', 'next-tab')],
      verified: true,
    })).toBeUndefined()
    expect(evaluateSkillShadow({
      instruction: 'Chrome怎么刷新页面',
      appId: 'chrome',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'reload-tab' }],
      observations: [obs('已向当前激活标签页发送 Ctrl+R；刷新前：A；刷新后：A', 'reload-tab')],
      verified: true,
    })).toBeUndefined()
  })

  it('影子记录附带 P3 决策建议（与规则基线一致/缺参弃权）', () => {
    const agreed = evaluateSkillShadow({
      instruction: '计算器屏幕上当前的读数是什么',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 42')],
      verified: true,
      actionHint: 'read',
    })
    expect(agreed?.decision).toMatchObject({
      choice: CALCULATOR_READ_SKILL.id,
      reason: 'rule-match-and-action-hint',
      abstain: false,
      agreed: true,
    })
    const missing = evaluateSkillShadow({
      instruction: '计算器屏幕上当前的读数是什么',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 42')],
      verified: true,
      actionHint: 'read',
      argsHint: 'missing',
    })
    expect(missing).toBeUndefined()
    expect(decideSkillMatch({
      instruction: '计算器屏幕上当前的读数是什么',
      appId: 'applicationframehost-3cc345eb',
      actionHint: 'read',
      argsHint: 'missing',
    })).toMatchObject({ choice: null, reason: 'missing-args', abstain: true })
    expect(decideSkillMatch({ instruction: 'Chrome里切到下一个标签页', appId: 'chrome' })).toMatchObject({
      choice: 'chrome.next-tab',
      abstain: false,
    })
  })

  it('未覆盖的命令或应用不产生影子记录', () => {
    expect(evaluateSkillShadow({
      instruction: '打开计算器设置',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-history' }],
      observations: [obs('已打开设置', 'clear-history')],
      verified: true,
    })).toBeUndefined()
    // 显式传入 prediction=null（执行前未预测/预测不可用）时不回退到按已执行命令反推绑定。
    expect(evaluateSkillShadow({
      instruction: '计算器屏幕上当前的读数是什么',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('【只读核验】窗口「计算器」· 数量：1 个结果控件 — 显示为 42')],
      verified: true,
      prediction: null,
    })).toBeUndefined()
    expect(evaluateSkillShadow({
      instruction: 'Chrome当前有哪些标签页',
      appId: 'chrome-canary',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('TabItem x')],
      verified: true,
    })).toBeUndefined()
    expect(evaluateSkillShadow({
      instruction: '记事本里写了什么',
      appId: 'notepad-classic',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('x')],
      verified: true,
    })).toBeUndefined()
  })
})

describe('技能绑定多样化指令矩阵（防零生成误绑）', () => {
  it('计算器读数只命中显示/读数语义，历史/按钮数量/设置类问题不绑定', () => {
    const appId = 'applicationframehost-3cc345eb'
    for (const instruction of [
      '计算器现在显示多少',
      '计算器屏幕上当前的读数是什么',
      '看看计算器显示的数字',
      '计算器当前值是多少',
      '计算器上显示的结果',
      '帮我看下计算器现在是多少',
      '计算器显示的数值是多少？',
      '计算器结果是多少',
      '读一下计算器当前的读数',
      '计算器现在是多少了？',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(CALCULATOR_READ_SKILL.id)
    }
    for (const instruction of [
      '计算器历史记录里有多少条',
      '计算器上有多少个按钮',
      '计算器用了多少内存',
      '计算器怎么用',
      '计算器是什么时候发布的',
      '计算器现在是什么模式',
      '计算器字体大小是多少',
      '计算器版本号是多少',
      '计算器时间日期显示在哪',
      '计算器上显示的是哪个主题',
      '计算器窗口标题是多少',
      '计算器窗口大小是多少',
      '把计算器显示的数字换算成十六进制',
      '计算器显示的数值翻译成英文',
      '总结一下计算器现在显示的数字',
      '计算器显示的数字加1是多少',
      '把计算器显示的值乘以2是多少',
      '把计算器显示的数字除以2是多少',
      '计算器显示的结果四舍五入是多少',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBeNull()
    }
  })

  it('计算器/记事本清除只命中明确清理指令，否定/历史记录/恢复类问题不绑定', () => {
    const calcApp = 'applicationframehost-3cc345eb'
    for (const instruction of ['清空计算器', '清除当前计算', '把计算器清零', '重置计算器', '把计算器显示清掉']) {
      expect(predictSkillBinding({ instruction, appId: calcApp }).skillId, instruction).toBe(CALCULATOR_CLEAR_SKILL.id)
    }
    for (const instruction of [
      '不要清空计算器',
      '清除计算器历史记录',
      '清空计算器记忆',
      '计算器清空后还能恢复吗',
      '计算器怎么清零',
    ]) {
      expect(predictSkillBinding({ instruction, appId: calcApp }).skillId, instruction).not.toBe(CALCULATOR_CLEAR_SKILL.id)
    }
    const noteApp = 'notepad-type-last'
    for (const instruction of [
      '把记事本当前的内容清空掉',
      '清空记事本',
      '把记事本清空',
      '清除记事本里的全部文字',
      '记事本内容删掉',
      '把记事本里的内容擦掉',
    ]) {
      expect(predictSkillBinding({ instruction, appId: noteApp }).skillId, instruction).toBe(NOTEPAD_CLEAR_SKILL.id)
    }
    for (const instruction of [
      '不要清空记事本',
      '记事本怎么清空内容啊',
      '清空记事本最近文件记录',
      '清除记事本历史记录',
      '记事本清空后还能恢复吗',
      '在记事本末尾追加「x」然后清空',
    ]) {
      expect(predictSkillBinding({ instruction, appId: noteApp }).skillId, instruction).not.toBe(NOTEPAD_CLEAR_SKILL.id)
    }
  })

  it('Chrome 标签/控制技能只认标签页语义，页面统计/历史设置类问题不误绑', () => {
    const appId = 'chrome'
    for (const instruction of [
      'Chrome窗口现在一共几个标签页',
      '看看Chrome当前打开了哪些标签页',
      'Chrome标签页列表',
      'Chrome现在有哪些标签页',
      'Chrome有多少个标签页',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(CHROME_INSPECT_SKILL.id)
    }
    for (const instruction of [
      'Chrome里切换到下一个标签页',
      '在Chrome里切到下一个标签',
      '帮我切到下一个tab',
      'Chrome下一个标签页',
      '切换到Chrome的下一个标签页',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(CHROME_NEXT_TAB_SKILL.id)
    }
    for (const instruction of [
      'Chrome里新建一个标签页',
      '在Chrome里新开标签页',
      'Chrome打开一个新标签',
      '帮我新建一个tab',
      'Chrome窗口里按下Ctrl+T新建一个标签页',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(CHROME_NEW_TAB_SKILL.id)
    }
    for (const instruction of [
      'Chrome里刷新当前标签页',
      '刷新一下Chrome页面',
      '在Chrome里重新加载当前页面',
      'Chrome重新载入网页',
      'reload Chrome tab',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(CHROME_RELOAD_SKILL.id)
    }
    for (const instruction of [
      'Chrome当前页面有多少个按钮',
      'Chrome网页里有几张图片',
      'Chrome历史记录里有哪些标签',
      'Chrome设置里有哪些标签页选项',
      'Chrome刷新率设置是多少',
      'Chrome缓存占了多少磁盘',
      'Chrome打开下一个网页',
      'Chrome窗口大小是多少',
      '把Chrome当前标签页标题翻译成中文',
      '总结一下Chrome当前打开的标签页',
      'Chrome标签页标题整理成表格',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).not.toBe(CHROME_INSPECT_SKILL.id)
    }
    expect(predictSkillBinding({ instruction: 'Chrome历史记录里有哪些标签', appId }).skillId).toBeNull()
    expect(predictSkillBinding({ instruction: 'Chrome设置里有哪些标签页选项', appId }).skillId).toBeNull()
    expect(predictSkillBinding({ instruction: 'Chrome刷新率设置是多少', appId }).skillId).toBeNull()
    expect(predictSkillBinding({ instruction: '把Chrome当前标签页标题翻译成中文', appId }).skillId).toBeNull()
    expect(predictSkillBinding({ instruction: '总结一下Chrome当前打开的标签页', appId }).skillId).toBeNull()
    expect(predictSkillBinding({ instruction: 'Chrome里切换到下一个标签页并总结一下', appId }).skillId).toBeNull()
  })

  it('记事本写入影子绑定：显式替换写入且回读一致通过；正文不符记误绑定，追加/读取不绑定', () => {
    const writeObs = (text: string) => ({
      text,
      sample: { tool: 'window_cli', ok: true, windowCliCommand: 'input-text' },
    })
    const raw = '- Window "*明天开会 - Notepad"\n  - [0] Document "文本编辑器" [value="明天开会" actions=[set_value,text]]'
    const shadow = evaluateSkillShadow({
      instruction: '把记事本里的内容改成「明天开会」',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'input-text' }],
      observations: [writeObs(raw)],
      verified: true,
      actionHint: 'write',
    })
    expect(shadow).toMatchObject({
      skillId: NOTEPAD_WRITE_SKILL.id,
      command: 'input-text',
      independentVerify: 'pass',
      extractedValue: 'written 4 chars',
      bindingMismatch: false,
      evidenceGap: false,
      decision: { choice: NOTEPAD_WRITE_SKILL.id, abstain: false, agreed: true },
    })
    const mismatch = evaluateSkillShadow({
      instruction: '把记事本里的内容改成「明天开会」',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'input-text' }],
      observations: [writeObs('- Window "X"\n  - [0] Document "文本编辑器" [value="别的文字" actions=[set_value,text]]')],
      verified: true,
    })
    expect(mismatch).toMatchObject({ independentVerify: 'fail', bindingMismatch: true, evidenceGap: false, reason: 'content-mismatch' })
    expect(evaluateSkillShadow({
      instruction: '在记事本末尾追加「明天开会」',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'input-text' }],
      observations: [writeObs(raw)],
      verified: true,
    })).toMatchObject({
      skillId: NOTEPAD_APPEND_SKILL.id,
      independentVerify: 'unknown',
      reason: 'missing-before-content',
      evidenceGap: true,
      bindingMismatch: false,
    })
  })

  it('记事本写入技能绑定矩阵：只认显式替换写入，追加/清空/否定/缺槽位不误绑', () => {
    const appId = 'notepad-type-last'
    for (const instruction of [
      '把记事本里的内容改成「明天开会」',
      '在记事本里写上“你好”',
      '在记事本里输入：abc123',
      '把记事本内容替换为「会议记录」',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(NOTEPAD_WRITE_SKILL.id)
    }
    for (const instruction of [
      '在记事本末尾追加「明天开会」',
      '记事本里现在写的是什么文字',
      '把记事本里的内容清空',
      '不要往记事本里写入「x」',
      '记事本怎么写入文字',
      '把记事本内容改成',
      '把记事本内容改成<文本>',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).not.toBe(NOTEPAD_WRITE_SKILL.id)
    }
  })

  it('记事本读数只认文档内容语义，字体/行号/设置类问题不绑定', () => {
    const appId = 'notepad-type-last'
    for (const instruction of [
      '记事本里现在写的是什么文字',
      '记事本里写了什么',
      '记事本当前内容是什么',
      '看看记事本里有哪些内容',
      '记事本现在写的文字',
      '记事本里是什么内容',
      '读一下记事本里的文本',
      '记事本当前显示的内容',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBe(NOTEPAD_READ_SKILL.id)
    }
    for (const instruction of [
      '记事本字体是什么',
      '记事本字号是多少',
      '记事本保存路径是什么',
      '记事本有没有显示行号',
      '记事本主题颜色是什么',
      '记事本快捷键是什么',
      '记事本编码格式是什么',
      '记事本怎么清空内容啊',
      '记事本窗口标题是什么',
      '记事本窗口大小是多少',
      '把记事本里的内容翻译成英文',
      '总结一下记事本里的内容',
      '帮我检查记事本里的文字有没有错别字',
      '记事本里写的这句话是什么意思',
      '把记事本里的内容整理成表格',
    ]) {
      expect(predictSkillBinding({ instruction, appId }).skillId, instruction).toBeNull()
    }
  })

  it('教师脚本只读直达护栏：仅放行看界面/读内容任务，元信息/设置/历史类问题不直连', () => {
    for (const instruction of [
      '设置窗口里都有哪些项目',
      '资源管理器窗口里目前有什么',
      '计算器现在显示多少',
      '记事本里现在写的是什么文字',
      '看看Chrome当前打开了哪些标签页',
      '看看群里最近聊天记录',
    ]) {
      expect(isDirectLessonReadInstruction(instruction), instruction).toBe(true)
    }
    for (const instruction of [
      '计算器历史记录里有多少条',
      '计算器上有多少个按钮',
      '计算器用了多少内存',
      '计算器字体大小是多少',
      'Chrome设置里有哪些标签页选项',
      'Chrome缓存占了多少磁盘',
      '记事本字体是什么',
      '记事本有没有显示行号',
      '记事本清空后还能恢复吗',
      '设置里有哪些辅助功能',
      '看看这个软件版本号是多少',
      '记事本怎么清空内容啊',
      'Chrome窗口标题是什么',
      'Chrome窗口大小是多少',
      '记事本窗口位置在哪',
      '记事本里有多少字',
      '记事本一共几行',
      'Chrome窗口是否置顶',
      'Chrome当前页面的网址是什么',
      'Chrome地址栏里是什么',
      'Chrome当前页面内容是什么',
      'Chrome网页标题是什么',
      '在记事本末尾追加「明天开会」',
      '把记事本里的内容复制到微信',
      '把记事本内容粘贴到另一个窗口',
      '把记事本内容发送给张三',
      '把记事本内容转发给好友',
      '把记事本内容分享出去',
      '把记事本内容打印出来',
      '把记事本内容导出成文件',
      '把记事本内容上传到网盘',
      '把记事本内容保存到桌面',
      '把记事本内容移动到另一个文件夹',
      '把记事本内容重命名为总结',
      '在记事本里输入一段话',
      '打开计算器',
      '请帮我打开记事本看看内容',
      '启动设置窗口',
      '运行一下计算器窗口',
      '把记事本里的内容翻译成英文',
      '总结一下记事本里的内容',
      '把Chrome当前标签页标题翻译成中文',
      '把资源管理器里的文件列表整理成表格',
      '解释一下记事本里写的这句话是什么意思',
      '把计算器显示的数字加1是多少',
      '把Chrome当前标签页数量乘以2是多少',
    ]) {
      expect(isDirectLessonReadInstruction(instruction), instruction).toBe(false)
    }
    // 输入框只是读取目标，不因“输入”二字被误排除。
    expect(isDirectLessonReadInstruction('看看输入框里是什么内容')).toBe(true)
  })

  it('记事本追加语义识别：阻止误套整文档替换写技能/只读课程', () => {
    for (const instruction of [
      '在记事本末尾追加「明天开会」',
      '在Notepad最后加上「你好」',
    ]) {
      expect(isNotepadAppendInstruction(instruction), instruction).toBe(true)
      expect(predictSkillBinding({ instruction, appId: 'notepad-type-last' }).skillId, instruction).toBe(NOTEPAD_APPEND_SKILL.id)
    }
    // 追加语义但未用引号/冒号给显式文本槽位：识别为追加（走远端安全路径），不绑定直达技能。
    expect(isNotepadAppendInstruction('把明天开会追加到记事本末尾')).toBe(true)
    expect(predictSkillBinding({ instruction: '把明天开会追加到记事本末尾', appId: 'notepad-type-last' }).skillId)
      .not.toBe(NOTEPAD_APPEND_SKILL.id)
    for (const instruction of [
      '记事本怎么追加内容',
      '不要追加到记事本',
      '记事本里现在写的是什么文字',
      '把记事本内容改成「明天开会」',
      'Chrome标签页列表',
    ]) {
      expect(isNotepadAppendInstruction(instruction), instruction).toBe(false)
    }
    // 追加意图但缺显式文本槽位：仍识别为追加（安全路由远端），但不绑定追加直达技能。
    expect(isNotepadAppendInstruction('在记事本末尾追加')).toBe(true)
    expect(predictSkillBinding({ instruction: '在记事本末尾追加', appId: 'notepad-type-last' }).skillId)
      .not.toBe(NOTEPAD_APPEND_SKILL.id)
    // 追加安全路由只在目标进程确为记事本时生效，跨应用不误伤。
    expect(isNotepadAppendForApp('在记事本末尾追加「明天开会」', ['Notepad.exe'])).toBe(true)
    expect(isNotepadAppendForApp('在记事本末尾追加「明天开会」', ['chrome.exe'])).toBe(false)
    expect(isNotepadAppendForApp('在记事本末尾追加「明天开会」', undefined)).toBe(false)
  })
})
