import { describe, expect, it } from 'vitest'
import { CALCULATOR_READ_SKILL, evaluateSkillShadow, verifyCalculatorDisplayReceipt } from './islandCuaSkills'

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
    })
  })

  it('现有 verified 但独立验证不通过时记为误绑定', () => {
    const shadow = evaluateSkillShadow({
      instruction: '计算器现在显示多少',
      appId: 'inspect-applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('  - Window "计算器"')],
      verified: true,
    })
    expect(shadow).toMatchObject({ wouldBind: true, independentVerify: 'unknown', bindingMismatch: true })
  })

  it('命令不匹配或应用不匹配时不绑定', () => {
    const otherCommand = evaluateSkillShadow({
      instruction: '把计算器清空',
      appId: 'applicationframehost-3cc345eb',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'clear-calculator' }],
      observations: [obs('已点击「清除」；显示为 0；清除条目', 'clear-calculator')],
      verified: true,
    })
    expect(otherCommand).toMatchObject({ wouldBind: false, wouldSkipGeneration: false, bindingMismatch: false })
    expect(evaluateSkillShadow({
      instruction: '记事本里写了什么',
      appId: 'notepad-type-last',
      callLog: [{ tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }],
      observations: [obs('x')],
      verified: true,
    })).toBeUndefined()
  })
})
