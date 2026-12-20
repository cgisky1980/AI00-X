import { describe, expect, it } from 'vitest'
import {
  applyDeclarativeOutcome,
  compileDeclarativeSkillFromLesson,
  extractDeclarativeKeywords,
  matchesDeclarativeSkill,
  predictDeclarativeSkill,
  verifyDeclarativeSkillReceipt,
  type DeclarativeLessonSource,
  type DeclarativeSkill,
} from './islandDeclarativeSkills'

const app = {
  id: 'inspect-settings',
  commands: [
    { name: 'inspect', risk: 'read' as const, usage: 'inspect (query)', description: '读取设置项' },
    { name: 'toggle', risk: 'write' as const, usage: 'toggle <name>', description: '切换开关' },
    { name: 'chat-inspect', risk: 'read' as const, usage: 'chat-inspect (chat)', description: '带会话名读取' },
  ],
}

const lesson: DeclarativeLessonSource = {
  id: 'inspect-settings|inspect|项目',
  appId: 'inspect-settings',
  command: 'inspect',
  risk: 'read',
  instruction: '设置窗口里都有哪些项目',
  args: { query: '项目' },
}

describe('声明式技能契约：从教师卡自动编译', () => {
  it('只读教师卡编译为声明式契约，风险由命令目录解析', () => {
    const { skill, rejected } = compileDeclarativeSkillFromLesson(lesson, app, 1000)
    expect(rejected).toBeUndefined()
    expect(skill).toMatchObject({
      appId: 'inspect-settings',
      command: 'inspect',
      risk: 'read',
      args: { query: '项目' },
      verifier: { id: 'teacher-read-contract' },
      sourceLessonId: lesson.id,
      createdAt: 1000,
    })
    expect(skill?.id).toMatch(/^declarative:inspect-settings:inspect:[0-9a-f]{8}$/)
    expect(skill?.keywords.length).toBeGreaterThan(0)
  })

  it('写/控制命令由前后状态变化验证器编译，风险不采信教师卡自述且占位符仍拒绝', () => {
    const write = compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'toggle', risk: 'read', args: { name: '飞行模式' }, instruction: '把设置里的飞行模式打开' },
      app,
    )
    expect(write.rejected).toBeUndefined()
    expect(write.skill).toMatchObject({
      command: 'toggle',
      risk: 'write',
      verifier: { id: 'pre-post-state-changed' },
      stage: 'shadow',
    })
    expect(compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'toggle', args: { name: '<开关名>' }, instruction: '把设置里的飞行模式打开' },
      app,
    ).rejected).toBe('invalid-args')
    expect(compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'toggle', args: { name: '飞行模式' }, instruction: '为什么飞行模式连不上网' },
      app,
    ).rejected).toBe('knowledge-question-rejected')
  })

  it('拒绝未知命令、占位符参数、空指令、应用错配及缺规范会话名', () => {
    expect(compileDeclarativeSkillFromLesson({ ...lesson, command: 'missing' }, app).rejected).toBe('unknown-command')
    expect(compileDeclarativeSkillFromLesson({ ...lesson, instruction: '' }, app).rejected).toBe('empty-instruction')
    expect(compileDeclarativeSkillFromLesson({ ...lesson, appId: 'other' }, app).rejected).toBe('app-mismatch')
    expect(compileDeclarativeSkillFromLesson({ ...lesson, args: { query: '<文本>' } }, app).rejected).toBe('invalid-args')
    expect(compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'chat-inspect', args: { chat: '工作群' } },
      app,
    ).rejected).toBe('missing-canonical-chat')
    const withChat = compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'chat-inspect', args: { chat: '工作群' }, canonicalChat: '工作群' },
      app,
    )
    expect(withChat.skill?.verifier).toEqual({ id: 'teacher-read-contract', canonicalChat: '工作群' })
  })
})

describe('声明式技能验证器与匹配', () => {
  const skill = compileDeclarativeSkillFromLesson(lesson, app).skill as DeclarativeSkill

  it('只读取登记验证器：首行错误判 fail，空回执 unknown，正常回执 pass', () => {
    expect(verifyDeclarativeSkillReceipt(skill, '')).toMatchObject({ status: 'unknown', reason: 'empty-receipt' })
    expect(verifyDeclarativeSkillReceipt(skill, '未找到设置项')).toMatchObject({ status: 'fail', reason: 'error-or-empty-header' })
    expect(verifyDeclarativeSkillReceipt(skill, '设置项：显示、声音')).toMatchObject({ status: 'pass' })
    expect(verifyDeclarativeSkillReceipt(
      { ...skill, verifier: { id: 'teacher-read-contract', canonicalChat: '设置' } },
      '微信「聊天」\n消息列表',
    )).toMatchObject({ status: 'fail', reason: 'canonical-chat-mismatch' })
  })

  it('同义指令命中、跨应用与加工/写指令不命中；多候选时预测弃权', () => {
    expect(matchesDeclarativeSkill('设置窗口里目前有哪些项目', skill)).toBe(true)
    expect(matchesDeclarativeSkill('记事本里写了什么', skill)).toBe(false)
    expect(matchesDeclarativeSkill('把设置窗口的项目翻译成英文', skill)).toBe(false)
    expect(predictDeclarativeSkill('设置窗口里目前有哪些项目', 'settings', [skill])?.id).toBe(skill.id)
    expect(predictDeclarativeSkill('设置窗口里目前有哪些项目', 'notepad', [skill])).toBeUndefined()
    expect(predictDeclarativeSkill('设置窗口里目前有哪些项目', 'settings', [skill, skill])).toBeUndefined()
    // 独立执行要求 ready：shadow 阶段不接管教师卡缺失时的回退执行。
    expect(predictDeclarativeSkill('设置窗口里目前有哪些项目', 'settings', [skill], { requireReady: true })).toBeUndefined()
    const ready = { ...skill, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0 }
    expect(predictDeclarativeSkill('设置窗口里目前有哪些项目', 'settings', [ready], { requireReady: true })?.id).toBe(skill.id)
  })

  it('声明式技能生命周期：两次独立通过晋级 ready，失败暂停后需连续两次通过恢复', () => {
    const skill = compileDeclarativeSkillFromLesson(lesson, app).skill as DeclarativeSkill
    expect(skill.stage).toBe('shadow')
    const first = applyDeclarativeOutcome(skill, true, 100)
    expect(first).toMatchObject({ stage: 'shadow', runs: 1, independentPass: 1, independentFail: 0, consecutivePass: 1, lastUsedAt: 100 })
    const second = applyDeclarativeOutcome(first, true, 200)
    expect(second).toMatchObject({ stage: 'ready', runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 })
    const failed = applyDeclarativeOutcome(second, false, 300)
    expect(failed).toMatchObject({ stage: 'paused', runs: 3, independentPass: 2, independentFail: 1, consecutivePass: 0 })
    const recoverOne = applyDeclarativeOutcome(failed, true, 400)
    expect(recoverOne).toMatchObject({ stage: 'paused', runs: 4, consecutivePass: 1 })
    const recoverTwo = applyDeclarativeOutcome(recoverOne, true, 500)
    expect(recoverTwo).toMatchObject({ stage: 'ready', runs: 5, consecutivePass: 2 })
  })

  it('写/控制契约独立验收：前后状态均成功读取且确有变化才通过', () => {
    const writeSkill = compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'toggle', args: { name: '飞行模式' }, instruction: '把设置里的飞行模式打开' },
      app,
    ).skill as DeclarativeSkill
    const receipt = '已切换设置里的飞行模式'
    expect(verifyDeclarativeSkillReceipt(writeSkill, receipt, {})).toMatchObject({ status: 'unknown', reason: 'missing-pre-post-state' })
    expect(verifyDeclarativeSkillReceipt(writeSkill, receipt, {
      preState: '- Window "设置"\n- Toggle "飞行模式" [off]',
      postState: '- Window "设置"\n- Toggle "飞行模式" [on]',
    })).toMatchObject({ status: 'pass', value: 'state-changed' })
    expect(verifyDeclarativeSkillReceipt(writeSkill, receipt, {
      preState: '- Window "设置"\n- Toggle "飞行模式" [off]',
      postState: '  - Window "设置"  \n  - Toggle "飞行模式" [off] ',
    })).toMatchObject({ status: 'fail', reason: 'state-unchanged' })
    expect(verifyDeclarativeSkillReceipt(writeSkill, '未找到开关', {
      preState: 'a', postState: 'b',
    })).toMatchObject({ status: 'fail', reason: 'error-or-empty-header' })
    expect(verifyDeclarativeSkillReceipt(writeSkill, receipt, {
      preState: '未找到控件', postState: 'b',
    })).toMatchObject({ status: 'unknown', reason: 'state-read-error' })
    expect(matchesDeclarativeSkill('把设置里的飞行模式打开', writeSkill)).toBe(true)
    expect(matchesDeclarativeSkill('记事本里写了什么', writeSkill)).toBe(false)
    expect(matchesDeclarativeSkill('设置里的飞行模式打开了吗', writeSkill)).toBe(false)
  })

  it('关键词提取去除口语停用词并保留稳定二字/英文特征', () => {
    const grams = extractDeclarativeKeywords('看看 Chrome 当前打开了哪些标签页')
    expect(grams).toContain('chrome')
    expect(grams).toEqual(expect.arrayContaining(['打开', '标签']))
    expect(grams).not.toContain('看看')
  })
})
