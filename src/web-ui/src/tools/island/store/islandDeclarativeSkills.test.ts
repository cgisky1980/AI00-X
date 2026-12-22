import { describe, expect, it } from 'vitest'
import {
  DECLARATIVE_VERIFIER_VERSION,
  applyDeclarativeOutcome,
  bindDeclarativeCompositionSlots,
  bindDeclarativeSlots,
  blockedDeclarativeComposition,
  compileDeclarativeCompositionFromSteps,
  compileDeclarativeSkillFromLesson,
  extractDeclarativeKeywords,
  findTransferSource,
  isCompositeDeclarativeSkill,
  isDeclarativeExecutable,
  isDeclarativeVerifierStale,
  isDeclarativeVersionStale,
  isParameterizedDeclarativeSkill,
  isTransferableDeclarativeSkill,
  matchesDeclarativeSkill,
  normalizeDeclarativeSynonyms,
  predictDeclarativeComposition,
  predictDeclarativeSkill,
  readDeclarativeSkills,
  recordDeclarativeOutcomeForSourceLesson,
  recordDeclarativeSkillOutcome,
  registerDeclarativeCompositionFromSteps,
  registerDeclarativeSkillFromLesson,
  registerTransferredDeclarativeSkill,
  removeDeclarativeSkillsForSourceLessons,
  removeDeclarativeSkillsForTask,
  resolveTeacherSlotArgs,
  summarizeDeclarativeCapability,
  transferDeclarativeSkillToApp,
  verifyDeclarativeSkillReceipt,
  writeDeclarativeSkills,
  type DeclarativeLessonSource,
  type DeclarativeSkill,
} from './islandDeclarativeSkills'

const app = {
  id: 'inspect-settings',
  name: '系统设置只读摘要',
  windowApp: '设置',
  processes: ['applicationframehost.exe'],
  commands: [
    { name: 'inspect', risk: 'read' as const, usage: 'inspect (query)', description: '读取设置项' },
    { name: 'toggle', risk: 'write' as const, usage: 'toggle <name>', description: '打开或关闭设置里的开关' },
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

  it('长期契约不保存原始写入文本：写/控制契约与组合步骤携带字面自由文本参数即拒绝', () => {
    const noteApp = {
      id: 'note-text',
      commands: [
        { name: 'write-note', risk: 'write' as const, usage: 'write-note <text>', description: '写入文本' },
        { name: 'clear-note', risk: 'write' as const, usage: 'clear-note', description: '清空文本' },
        { name: 'read-note', risk: 'read' as const, usage: 'read-note (query)', description: '读取文本' },
      ],
    }
    expect(compileDeclarativeSkillFromLesson({
      id: 'note-text|write-note|',
      appId: 'note-text',
      command: 'write-note',
      risk: 'write',
      instruction: '在便签里写入「明天开会」',
      args: { text: '明天开会' },
    }, noteApp).rejected).toBe('free-text-arg')
    expect(compileDeclarativeSkillFromLesson({
      id: 'note-text|clear-note|',
      appId: 'note-text',
      command: 'clear-note',
      risk: 'write',
      instruction: '把便签内容清空',
      args: {},
    }, noteApp).skill).toMatchObject({ command: 'clear-note', risk: 'write' })
    expect(compileDeclarativeCompositionFromSteps({
      appId: 'note-text',
      instruction: '清空便签再写入「明天开会」',
      sourceLessonId: 'note-text|clear-note+write-note',
      steps: [{ command: 'clear-note' }, { command: 'write-note', args: { text: '明天开会' } }],
    }, noteApp).rejected).toBe('free-text-arg')
  })

  it('读取旧登记表时丢弃携带原始写入文本的写/控制契约与组合', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const goodRead = compileDeclarativeSkillFromLesson(lesson, app, 100).skill as DeclarativeSkill
      const legacyWrite: DeclarativeSkill = {
        ...goodRead,
        id: 'declarative:legacy:write',
        command: 'write-note',
        risk: 'write',
        args: { text: '原始写入文本' },
        verifier: { id: 'pre-post-state-changed' },
      }
      const legacyComposite: DeclarativeSkill = {
        ...goodRead,
        id: 'declarative:legacy:composite',
        command: 'clear-note+write-note',
        risk: 'write',
        verifier: { id: 'composite-steps' },
        steps: [
          { command: 'clear-note', args: {}, risk: 'write', verifier: { id: 'pre-post-state-changed' } },
          { command: 'write-note', args: { text: '新文本' }, risk: 'write', verifier: { id: 'pre-post-state-changed' } },
        ],
      }
      writeDeclarativeSkills([goodRead, legacyWrite, legacyComposite])
      expect(readDeclarativeSkills().map(skill => skill.id)).toEqual([goodRead.id])
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('来源教师卡过期清理：移除本地派生契约但保留迁移副本，空参幂等', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const local = compileDeclarativeSkillFromLesson(lesson, app, 100).skill as DeclarativeSkill
      const transferred: DeclarativeSkill = { ...local, id: 'declarative:transfer:otherapp', appId: 'otherapp', origin: 'transfer' }
      const other: DeclarativeSkill = { ...local, id: 'declarative:other:keep', sourceLessonId: 'other-lesson' }
      writeDeclarativeSkills([local, transferred, other])
      expect(removeDeclarativeSkillsForSourceLessons([])).toBe(0)
      expect(removeDeclarativeSkillsForSourceLessons([lesson.id])).toBe(1)
      expect(readDeclarativeSkills().map(skill => skill.id)).toEqual([transferred.id, other.id])
      expect(removeDeclarativeSkillsForSourceLessons([lesson.id])).toBe(0)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('组合技能来源步骤教师卡失败同步暂停组合，单步命中不虚假晋升整条组合', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const compApp = {
        id: 'app',
        commands: [
          { name: 'write-cmd', risk: 'write' as const, usage: 'write-cmd', description: '写' },
          { name: 'read-cmd', risk: 'read' as const, usage: 'read-cmd', description: '读' },
        ],
      }
      const compiled = compileDeclarativeCompositionFromSteps({
        appId: 'app',
        instruction: '执行写入并读取结果',
        sourceLessonId: 'app|write-cmd+app|read-cmd',
        steps: [{ command: 'write-cmd', args: {} }, { command: 'read-cmd', args: {} }],
      }, compApp, 100).skill as DeclarativeSkill
      const ready: DeclarativeSkill = { ...compiled, stage: 'ready', runs: 2, independentPass: 2, consecutivePass: 2 }
      writeDeclarativeSkills([ready])
      // 单步教师卡命中（正向）不晋升/不改变组合独立记录。
      expect(recordDeclarativeOutcomeForSourceLesson('app|read-cmd|chat|', true, 110)).toBe(0)
      expect(readDeclarativeSkills()[0]).toMatchObject({ stage: 'ready', runs: 2 })
      // 任一步骤课程复写失败 → 暂停整条派生组合，记录失败原因。
      expect(recordDeclarativeOutcomeForSourceLesson('app|read-cmd|chat|', false, 120, 'student-reuse-failed')).toBe(1)
      const paused = readDeclarativeSkills()[0]
      expect(paused).toMatchObject({ stage: 'paused', lastFailReason: 'student-reuse-failed', consecutivePass: 0 })
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('教师卡脚本版本过期时拒绝编译为新版本契约，同版本与缺版本保持兼容', () => {
    const versioned = (version?: number) => ({ ...app, ...(typeof version === 'number' ? { version } : {}) })
    expect(compileDeclarativeSkillFromLesson({ ...lesson, appVersion: 1 }, versioned(2)).rejected).toBe('stale-lesson-version')
    expect(compileDeclarativeSkillFromLesson({ ...lesson, appVersion: 2 }, versioned(2)).rejected).toBeUndefined()
    // 旧教师卡缺 appVersion 或应用缺版本：保持兼容，不静默丢弃存量课程。
    expect(compileDeclarativeSkillFromLesson(lesson, versioned(2)).rejected).toBeUndefined()
    expect(compileDeclarativeSkillFromLesson({ ...lesson, appVersion: 1 }, versioned(undefined)).rejected).toBeUndefined()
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
    expect(withChat.skill?.verifier).toEqual({
      id: 'teacher-read-contract',
      version: DECLARATIVE_VERIFIER_VERSION,
      canonicalChat: '工作群',
    })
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

  it('失败记录最近原因与时间，恢复通过后清除；无新原因失败保留旧原因', () => {
    const skill = compileDeclarativeSkillFromLesson(lesson, app).skill as DeclarativeSkill
    const failed = applyDeclarativeOutcome(skill, false, 300, '  state-unchanged  ')
    expect(failed).toMatchObject({ stage: 'paused', lastFailReason: 'state-unchanged', lastFailAt: 300 })
    const failedAgain = applyDeclarativeOutcome(failed, false, 400)
    expect(failedAgain.lastFailReason).toBe('state-unchanged')
    expect(failedAgain.lastFailAt).toBe(400)
    const longReason = applyDeclarativeOutcome(skill, false, 500, 'x'.repeat(200))
    expect(longReason.lastFailReason).toHaveLength(120)
    const recovered = applyDeclarativeOutcome(failed, true, 600)
    expect(recovered.lastFailReason).toBeUndefined()
    expect(recovered.lastFailAt).toBeUndefined()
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
    // 界面树未变、仅 cua-driver 每次读取都会变化的 snapshot_id/ui_tree_revision 不同：不得误判为状态已变化。
    expect(verifyDeclarativeSkillReceipt(writeSkill, receipt, {
      preState: 'window_id=1 pid=2 elements=2 snapshot_id=s00000001 ui_tree_revision=111\n- Window "设置"\n- Toggle "飞行模式" [off]',
      postState: 'window_id=1 pid=2 elements=2 snapshot_id=s00000002 ui_tree_revision=222\n- Window "设置"\n- Toggle "飞行模式" [off]',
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

  it('控制契约按命令语义匹配：整句示范提取的 clear-calculator 不套用到算术计算指令', () => {
    const calcApp = {
      id: 'applicationframehost-3cc345eb',
      name: '计算器算术计算 v7：先清除再逐键输入并核验结果',
      windowApp: '计算器',
      processes: ['applicationframehost.exe'],
      commands: [
        { name: 'clear-calculator', risk: 'navigate' as const, usage: 'clear-calculator', description: '点计算器的「清除」（C）按钮，并只读核验显示控件' },
        { name: 'inspect', risk: 'read' as const, usage: 'inspect [query=显示]', description: '只读核验计算器当前显示的1个结果控件，返回带窗口名与数字的紧凑标题' },
        { name: 'calculate', risk: 'write' as const, usage: 'calculate <expression>', description: '先点计算器「清除」（C），再依次按表达式中的数字、运算符和等号，最后只读核验显示值等于计算结果。' },
      ],
    }
    const clear = compileDeclarativeSkillFromLesson({
      id: 'applicationframehost-3cc345eb|clear-calculator|',
      appId: calcApp.id,
      command: 'clear-calculator',
      risk: 'navigate',
      instruction: '在计算器窗口，先清空一下，然后按下七八九乘以四五六。',
      args: {},
    }, calcApp).skill as DeclarativeSkill
    const calc = compileDeclarativeSkillFromLesson({
      id: 'applicationframehost-3cc345eb|calculate|',
      appId: calcApp.id,
      command: 'calculate',
      risk: 'write',
      instruction: '在计算器窗口，先清空一下，然后按下七八九乘以四五六。',
      args: { expression: '789*456' },
    }, calcApp).skill as DeclarativeSkill
    expect(matchesDeclarativeSkill('把计算器清空一下', clear)).toBe(true)
    expect(matchesDeclarativeSkill('打开计算器，然后在计算器上按上七八九乘以四五六等于多少。', clear)).toBe(false)
    expect(matchesDeclarativeSkill('打开计算器，然后在计算器上按上七八九乘以四五六等于多少。', calc)).toBe(true)
  })

  it('关键词提取去除口语停用词并保留稳定二字/英文特征', () => {
    const grams = extractDeclarativeKeywords('看看 Chrome 当前打开了哪些标签页')
    expect(grams).toContain('chrome')
    expect(grams).toEqual(expect.arrayContaining(['打开', '标签']))
    expect(grams).not.toContain('看看')
  })

  it('同义操作词归一提升召回：开启/打开、显示/查看等变体命中同一契约', () => {
    const writeSkill = compileDeclarativeSkillFromLesson(
      { ...lesson, command: 'toggle', args: { name: '飞行模式' }, instruction: '把设置里的飞行模式打开' },
      app,
    ).skill as DeclarativeSkill
    expect(normalizeDeclarativeSynonyms('把设置里的飞行模式开启')).toContain('打开')
    expect(matchesDeclarativeSkill('把设置里的飞行模式开启', writeSkill)).toBe(true)
    const readSkill = compileDeclarativeSkillFromLesson(lesson, app).skill as DeclarativeSkill
    expect(matchesDeclarativeSkill('设置窗口里现在显示了哪些项目', readSkill)).toBe(true)
    expect(matchesDeclarativeSkill('记事本里写了什么', writeSkill)).toBe(false)
  })
})

describe('声明式技能跨应用迁移', () => {
  const chrome = {
    id: 'chrome',
    commands: [
      { name: 'inspect', risk: 'read' as const, usage: 'inspect (query|pane)', description: '读取窗口' },
      { name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' },
      { name: 'list-tabs', risk: 'read' as const, usage: 'list-tabs', description: '列出标签页' },
      { name: 'send-chat', risk: 'write' as const, usage: 'send-chat <text>', description: '发送消息' },
    ],
  }
  const edge = {
    id: 'edge',
    commands: [
      { name: 'inspect', risk: 'read' as const, usage: 'inspect (query|pane)', description: '读取窗口' },
      { name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' },
      { name: 'list-tabs', risk: 'write' as const, usage: 'list-tabs', description: '风险声明不一致' },
    ],
  }
  const readyReadSkill = (): DeclarativeSkill => {
    const compiled = compileDeclarativeSkillFromLesson({
      id: 'chrome|inspect|标签页',
      appId: 'chrome',
      command: 'inspect',
      risk: 'read',
      instruction: '看看 Chrome 当前打开了哪些标签页',
      args: { query: '标签页' },
    }, chrome).skill as DeclarativeSkill
    return {
      ...compiled,
      stage: 'ready',
      runs: 2,
      independentPass: 2,
      independentFail: 0,
      consecutivePass: 2,
    }
  }

  it('迁移要求源 ready、目标同名同风险且非聊天会话类命令', () => {
    const ready = readyReadSkill()
    expect(transferDeclarativeSkillToApp(ready, chrome).rejected).toBe('same-app')
    expect(transferDeclarativeSkillToApp({ ...ready, stage: 'shadow' }, edge).rejected).toBe('source-not-ready')
    expect(transferDeclarativeSkillToApp({ ...ready, stage: 'paused' }, edge).rejected).toBe('source-not-ready')
    expect(transferDeclarativeSkillToApp({ ...ready, command: 'send-chat' }, {
      id: 'edge',
      commands: [{ name: 'send-chat', risk: 'write', usage: 'send-chat <text>', description: '发送' }],
    }).rejected).toBe('app-specific-command')
    expect(transferDeclarativeSkillToApp({
      ...ready,
      args: { chat: '工作群' },
      verifier: { id: 'teacher-read-contract', canonicalChat: '工作群' },
    }, edge).rejected).toBe('app-specific-command')
    expect(transferDeclarativeSkillToApp({ ...ready, command: 'list-tabs' }, edge).rejected).toBe('target-risk-mismatch')
    expect(transferDeclarativeSkillToApp({ ...ready, command: 'missing' }, edge).rejected).toBe('target-command-missing')
    // 内置只读 inspect 对任意窗口可用：目标专用应用即使清单未声明 inspect 也可迁移只读 inspect；其他命令仍需目标登记。
    const noInspect = {
      id: 'edge-ni',
      commands: [{ name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' }],
    }
    const genericMigrated = transferDeclarativeSkillToApp(ready, noInspect, 6000).skill as DeclarativeSkill
    expect(genericMigrated).toMatchObject({
      appId: 'edge-ni',
      command: 'inspect',
      risk: 'read',
      origin: 'transfer',
      stage: 'shadow',
    })
    expect(transferDeclarativeSkillToApp({ ...ready, command: 'list-tabs' }, noInspect).rejected).toBe('target-command-missing')
  })

  it('迁移副本从 shadow 与零独立记录起步，目标应用可试探执行，连续通过后晋级、失败暂停', () => {
    const ready = readyReadSkill()
    const transferred = transferDeclarativeSkillToApp(ready, edge, 5000).skill as DeclarativeSkill
    expect(transferred).toMatchObject({
      appId: 'edge',
      command: 'inspect',
      risk: 'read',
      args: { query: '标签页' },
      stage: 'shadow',
      runs: 0,
      independentPass: 0,
      consecutivePass: 0,
      origin: 'transfer',
      transferredFrom: ready.id,
      transferredFromAppId: 'chrome',
      createdAt: 5000,
    })
    expect(transferred.id).toMatch(/^declarative:transfer:edge:inspect:[0-9a-f]{8}$/)
    expect(isDeclarativeExecutable(transferred, { requireReady: true })).toBe(true)
    expect(isDeclarativeExecutable({ ...transferred, stage: 'paused' }, { requireReady: true })).toBe(false)
    expect(predictDeclarativeSkill('看看 Chrome 当前打开了哪些标签页', 'edge', [transferred], { requireReady: true })?.id).toBe(transferred.id)
    const first = applyDeclarativeOutcome(transferred, true, 6000)
    expect(first).toMatchObject({ stage: 'shadow', runs: 1, consecutivePass: 1 })
    const second = applyDeclarativeOutcome(first, true, 7000)
    expect(second).toMatchObject({ stage: 'ready', runs: 2, consecutivePass: 2 })
    const failed = applyDeclarativeOutcome(second, false, 8000)
    expect(failed.stage).toBe('paused')
    // 目标应用本地教学后同时存在本地契约与迁移副本：本地契约优先；多个本地候选仍弃权。
    const local = readyReadSkill()
    const readyTransfer = { ...transferred, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
    expect(predictDeclarativeSkill('看看 Chrome 当前打开了哪些标签页', 'edge', [
      readyTransfer,
      { ...local, appId: 'edge', origin: 'lesson' },
    ], { requireReady: true })?.origin).toBe('lesson')
    expect(predictDeclarativeSkill('看看 Chrome 当前打开了哪些标签页', 'edge', [
      { ...local, appId: 'edge' },
      { ...local, appId: 'edge', id: `${local.id}-2` },
    ], { requireReady: true })).toBeUndefined()
  })

  it('findTransferSource 唯一候选与多候选弃权；register 幂等并持久化', () => {
    const ready = readyReadSkill()
    expect(findTransferSource('看看 Edge 当前打开了哪些标签页', edge, [ready])?.id).toBe(ready.id)
    expect(findTransferSource('看看 Edge 当前打开了哪些标签页', chrome, [ready])).toBeUndefined()
    expect(findTransferSource('看看 Edge 当前打开了哪些标签页', edge, [{ ...ready, stage: 'shadow' }])).toBeUndefined()
    expect(findTransferSource('看看 Edge 当前打开了哪些标签页', edge, [ready, { ...ready, id: 'declarative:chrome:inspect:other' }])).toBeUndefined()
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const first = registerTransferredDeclarativeSkill(ready, edge, 9000)
      expect(first?.origin).toBe('transfer')
      const again = registerTransferredDeclarativeSkill(ready, edge, 10000)
      expect(again?.id).toBe(first?.id)
      expect(again?.createdAt).toBe(9000)
      expect(readDeclarativeSkills()).toHaveLength(1)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('源应用教师卡命中回写不作用于迁移副本：迁移技能只能在目标应用独立验收晋级', () => {
    const ready = readyReadSkill()
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const source = { ...ready, sourceLessonId: 'lesson-shared' }
      const transferred = transferDeclarativeSkillToApp(source, edge, 1000).skill as DeclarativeSkill
      expect(transferred.origin).toBe('transfer')
      writeDeclarativeSkills([source, transferred])
      expect(recordDeclarativeOutcomeForSourceLesson('lesson-shared', true, 2000)).toBe(1)
      const stored = readDeclarativeSkills()
      expect(stored.find(item => item.id === source.id)).toMatchObject({ runs: 3, independentPass: 3 })
      expect(stored.find(item => item.id === transferred.id)).toMatchObject({
        stage: 'shadow',
        runs: 0,
        independentPass: 0,
      })
      // 目标应用自身执行通过才回写迁移副本，连续两次独立通过后才晋级 ready。
      recordDeclarativeSkillOutcome(transferred.id, true, 3000)
      expect(readDeclarativeSkills().find(item => item.id === transferred.id)).toMatchObject({
        stage: 'shadow',
        runs: 1,
        independentPass: 1,
      })
      recordDeclarativeSkillOutcome(transferred.id, true, 4000)
      expect(readDeclarativeSkills().find(item => item.id === transferred.id)).toMatchObject({
        stage: 'ready',
        runs: 2,
        independentPass: 2,
      })
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('isTransferableDeclarativeSkill 拒绝规范会话名与应用专属参数', () => {
    const ready = readyReadSkill()
    expect(isTransferableDeclarativeSkill(ready)).toBe(true)
    expect(isTransferableDeclarativeSkill({ ...ready, verifier: { id: 'teacher-read-contract', canonicalChat: '工作群' } })).toBe(false)
    expect(isTransferableDeclarativeSkill({ ...ready, args: { Chat: '工作群' } })).toBe(false)
    expect(isTransferableDeclarativeSkill({ ...ready, command: 'send-chat' })).toBe(false)
    // 组合步骤里含目标应用不存在的命令：按缺失命令拒绝迁移。
    expect(transferDeclarativeSkillToApp({
      ...ready,
      steps: [
        { command: 'new-tab', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed' } },
        { command: 'reload', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed' } },
      ],
    }, edge).rejected).toBe('target-command-missing')
  })
})

describe('声明式技能多步骤组合', () => {
  const browser = {
    id: 'chrome',
    commands: [
      { name: 'inspect', risk: 'read' as const, usage: 'inspect (query|pane)', description: '读取窗口' },
      { name: 'list-tabs', risk: 'read' as const, usage: 'list-tabs', description: '列出标签页' },
      { name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' },
      { name: 'reload', risk: 'navigate' as const, usage: 'reload', description: '刷新标签页' },
      { name: 'send-chat', risk: 'write' as const, usage: 'send-chat <chat> <text>', description: '发送' },
    ],
  }
  const compositionSource = {
    appId: 'chrome',
    instruction: '新开一个标签页并刷新一下',
    sourceLessonId: 'chrome|new-tab|chrome|reload',
    steps: [{ command: 'new-tab', args: {} }, { command: 'reload', args: {} }],
  }

  it('连续多步成功调用编译为组合技能，风险与验证器来自目录', () => {
    const { skill, rejected } = compileDeclarativeCompositionFromSteps(compositionSource, browser, 1000)
    expect(rejected).toBeUndefined()
    expect(skill).toMatchObject({
      appId: 'chrome',
      command: 'new-tab+reload',
      risk: 'control',
      verifier: { id: 'composite-steps' },
      stage: 'shadow',
      origin: 'lesson',
      createdAt: 1000,
    })
    expect(skill?.steps).toEqual([
      { command: 'new-tab', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed', version: DECLARATIVE_VERIFIER_VERSION } },
      { command: 'reload', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed', version: DECLARATIVE_VERIFIER_VERSION } },
    ])
    expect(skill?.id).toMatch(/^declarative:composite:chrome:[0-9a-f]{8}$/)
    expect(isCompositeDeclarativeSkill(skill!)).toBe(true)
  })

  it('拒绝过少/过多步骤、重复命令、未知命令、占位符/chat 参数及纯只读组合', () => {
    expect(compileDeclarativeCompositionFromSteps({ ...compositionSource, steps: [{ command: 'new-tab' }] }, browser).rejected).toBe('too-few-steps')
    expect(compileDeclarativeCompositionFromSteps({
      ...compositionSource,
      steps: [{ command: 'new-tab' }, { command: 'reload' }, { command: 'inspect' }, { command: 'list-tabs' }, { command: 'new-tab' }],
    }, browser).rejected).toBe('too-many-steps')
    expect(compileDeclarativeCompositionFromSteps({ ...compositionSource, steps: [{ command: 'new-tab' }, { command: 'new-tab' }] }, browser).rejected).toBe('duplicate-step-command')
    expect(compileDeclarativeCompositionFromSteps({ ...compositionSource, steps: [{ command: 'new-tab' }, { command: 'missing' }] }, browser).rejected).toBe('unknown-command')
    expect(compileDeclarativeCompositionFromSteps({
      ...compositionSource,
      steps: [{ command: 'new-tab' }, { command: 'send-chat', args: { chat: '工作群' } }],
    }, browser).rejected).toBe('chat-step-unsupported')
    expect(compileDeclarativeCompositionFromSteps({
      ...compositionSource,
      steps: [{ command: 'new-tab', args: { url: '<地址>' } }, { command: 'reload' }],
    }, browser).rejected).toBe('invalid-args')
    expect(compileDeclarativeCompositionFromSteps({
      ...compositionSource,
      steps: [{ command: 'inspect', args: { query: '标签' } }, { command: 'list-tabs' }],
    }, browser).rejected).toBe('read-only-composition-unsupported')
    expect(compileDeclarativeCompositionFromSteps({ ...compositionSource, instruction: '' }, browser).rejected).toBe('empty-instruction')
  })

  it('组合预测与单命令预测互不串用；组合 shadow 可试探执行，两次通过晋级、失败暂停', () => {
    const { skill } = compileDeclarativeCompositionFromSteps(compositionSource, browser, 1000)
    const composition = skill as DeclarativeSkill
    expect(isDeclarativeExecutable(composition, { requireReady: true })).toBe(true)
    expect(predictDeclarativeComposition('新开一个标签页并刷新一下', 'chrome', [composition], { requireReady: true })?.id).toBe(composition.id)
    expect(predictDeclarativeComposition('新开一个标签页并刷新一下', 'edge', [composition], { requireReady: true })).toBeUndefined()
    expect(predictDeclarativeSkill('新开一个标签页并刷新一下', 'chrome', [composition], { requireReady: true })).toBeUndefined()
    expect(predictDeclarativeComposition('新开一个标签页并刷新一下', 'chrome', [
      composition,
      { ...composition, id: 'declarative:composite:chrome:other' },
    ], { requireReady: true })).toBeUndefined()
    const passed = applyDeclarativeOutcome(composition, true, 100)
    expect(passed).toMatchObject({ stage: 'shadow', consecutivePass: 1 })
    const ready = applyDeclarativeOutcome(passed, true, 200)
    expect(ready).toMatchObject({ stage: 'ready', consecutivePass: 2 })
    const paused = applyDeclarativeOutcome(ready, false, 300)
    expect(paused.stage).toBe('paused')
    expect(isDeclarativeExecutable(paused, { requireReady: true })).toBe(false)
    // 暂停组合命中时阻止单步直达（交会话重教，避免只执行组合第一步）；非暂停/非本应用/非匹配指令不阻止。
    expect(blockedDeclarativeComposition('新开一个标签页并刷新一下', 'chrome', [paused])?.id).toBe(paused.id)
    expect(blockedDeclarativeComposition('新开一个标签页并刷新一下', 'chrome', [ready])).toBeUndefined()
    expect(blockedDeclarativeComposition('新开一个标签页并刷新一下', 'edge', [paused])).toBeUndefined()
    expect(blockedDeclarativeComposition('记事本里写了什么', 'chrome', [paused])).toBeUndefined()
    expect(verifyDeclarativeSkillReceipt(composition, 'new-tab ok')).toMatchObject({ status: 'unknown', reason: 'composite-verifier-requires-executor' })
  })

  it('组合可跨应用迁移：目标步骤同名同风险时生成 shadow 副本，缺命令/风险不符/聊天步骤拒绝', () => {
    const { skill } = compileDeclarativeCompositionFromSteps(compositionSource, browser, 1000)
    const ready: DeclarativeSkill = {
      ...(skill as DeclarativeSkill),
      stage: 'ready',
      runs: 2,
      independentPass: 2,
      independentFail: 0,
      consecutivePass: 2,
    }
    const targetApp = {
      id: 'edge',
      version: 3,
      commands: [
        { name: 'inspect', risk: 'read' as const, usage: 'inspect (query|pane)', description: '读取窗口' },
        { name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' },
        { name: 'reload', risk: 'navigate' as const, usage: 'reload', description: '刷新标签页' },
      ],
    }
    expect(transferDeclarativeSkillToApp({ ...ready, stage: 'shadow' }, targetApp).rejected).toBe('source-not-ready')
    const transferred = transferDeclarativeSkillToApp(ready, targetApp, 2000)
    expect(transferred.rejected).toBeUndefined()
    expect(transferred.skill).toMatchObject({
      appId: 'edge',
      command: 'new-tab+reload',
      risk: 'control',
      verifier: { id: 'composite-steps' },
      stage: 'shadow',
      origin: 'transfer',
      transferredFrom: ready.id,
      transferredFromAppId: 'chrome',
      appVersion: 3,
      createdAt: 2000,
      runs: 0,
    })
    expect(transferred.skill?.steps).toEqual(ready.steps)
    expect(findTransferSource('新开一个标签页并刷新一下', targetApp, [ready])?.id).toBe(ready.id)
    // 目标目录缺步骤命令 / 步骤风险不一致 / 含聊天步骤 → 拒绝迁移。
    const missing = { ...targetApp, commands: targetApp.commands.filter(command => command.name !== 'reload') }
    expect(transferDeclarativeSkillToApp(ready, missing).rejected).toBe('target-command-missing')
    const wrongRisk = {
      ...targetApp,
      commands: targetApp.commands.map(command => command.name === 'reload'
        ? { ...command, risk: 'read' as const }
        : command),
    }
    expect(transferDeclarativeSkillToApp(ready, wrongRisk).rejected).toBe('target-risk-mismatch')
    const chatSteps: DeclarativeSkill = {
      ...ready,
      steps: [
        ready.steps![0],
        {
          ...ready.steps![1],
          args: { chat: '工作群' },
          verifier: { id: 'teacher-read-contract', canonicalChat: '工作群' },
        },
      ],
    }
    expect(transferDeclarativeSkillToApp(chatSteps, targetApp).rejected).toBe('app-specific-command')
  })

  it('register 组合幂等并保留既有生命周期', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const first = registerDeclarativeCompositionFromSteps(compositionSource, browser, 9000)
      expect(first?.origin).toBe('lesson')
      const passed = applyDeclarativeOutcome(first!, true, 9100)
      const updated = readDeclarativeSkills()
      updated[0] = passed
      writeDeclarativeSkills(updated)
      const again = registerDeclarativeCompositionFromSteps(compositionSource, browser, 10000)
      expect(again?.id).toBe(first?.id)
      expect(again?.createdAt).toBe(9000)
      expect(again?.consecutivePass).toBe(1)
      expect(readDeclarativeSkills()).toHaveLength(1)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('读取存储时丢弃损坏/缺步骤的组合契约，保留正常单步与组合', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const single = compileDeclarativeSkillFromLesson(lesson, app, 100).skill as DeclarativeSkill
      const good = compileDeclarativeCompositionFromSteps(compositionSource, browser, 100).skill as DeclarativeSkill
      const broken = {
        ...good,
        id: 'declarative:composite:broken',
        steps: [
          { command: 'new-tab', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed' } },
          { command: '', args: {}, risk: 'control' },
        ],
      }
      store.set('ai00-x:cua-declarative-skills', JSON.stringify({ version: 1, skills: [single, good, broken] }))
      const loaded = readDeclarativeSkills()
      expect(loaded.map(item => item.id)).toEqual([single.id, good.id])
      expect(loaded.find(item => item.id === single.id)?.steps).toBeUndefined()
      expect(loaded.find(item => item.id === good.id)?.steps).toHaveLength(2)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })
})

describe('声明式技能能力构成摘要', () => {
  it('按阶段/风险/来源/组合与独立通过率汇总并兼容空列表', () => {
    expect(summarizeDeclarativeCapability([])).toMatchObject({
      total: 0,
      byStage: { shadow: 0, ready: 0, paused: 0 },
      byRisk: { read: 0, control: 0, write: 0 },
      lesson: 0,
      transfer: 0,
      composite: 0,
      runs: 0,
      independentPass: 0,
      independentFail: 0,
      passRate: 0,
      parameterized: 0,
    })
    const base: DeclarativeSkill = {
      id: 'declarative:demo:inspect:00000001',
      version: 1,
      appId: 'demo',
      command: 'inspect',
      args: {},
      risk: 'read',
      verifier: { id: 'teacher-read-contract' },
      keywords: ['打开'],
      sourceLessonId: 'lesson-1',
      createdAt: 1,
      stage: 'ready',
      runs: 4,
      independentPass: 3,
      independentFail: 1,
      consecutivePass: 1,
      origin: 'lesson',
    }
    const composite: DeclarativeSkill = {
      ...base,
      id: 'declarative:composite:demo:00000002',
      command: 'new-tab+reload',
      risk: 'control',
      verifier: { id: 'composite-steps' },
      steps: [
        { command: 'new-tab', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed' } },
        { command: 'reload', args: {}, risk: 'control', verifier: { id: 'pre-post-state-changed' } },
      ],
      stage: 'shadow',
      runs: 2,
      independentPass: 2,
      independentFail: 0,
      consecutivePass: 2,
    }
    const transferred: DeclarativeSkill = {
      ...base,
      id: 'declarative:transfer:demo:inspect:00000003',
      risk: 'write',
      verifier: { id: 'pre-post-state-changed' },
      stage: 'paused',
      origin: 'transfer',
      transferredFrom: base.id,
      transferredFromAppId: 'other',
      runs: 1,
      independentPass: 0,
      independentFail: 1,
      consecutivePass: 0,
    }
    const summary = summarizeDeclarativeCapability([base, composite, transferred])
    expect(summary).toMatchObject({
      total: 3,
      byStage: { shadow: 1, ready: 1, paused: 1 },
      byRisk: { read: 1, control: 1, write: 1 },
      lesson: 2,
      transfer: 1,
      composite: 1,
      runs: 7,
      independentPass: 5,
      independentFail: 2,
    })
    expect(summary.passRate).toBeCloseTo(5 / 7)
  })

  it('一次教学复用观测：教学通过不算后续请求，首次非教学结果冻结成功/失败且不覆盖', () => {
    const skill = compileDeclarativeSkillFromLesson(lesson, app, 100).skill as DeclarativeSkill
    const taught = applyDeclarativeOutcome(skill, true, 110, undefined, { teach: true })
    expect(taught.runs).toBe(1)
    expect(taught.firstReuseOutcome).toBeUndefined()
    expect(taught.firstReuseAt).toBeUndefined()
    const reused = applyDeclarativeOutcome(taught, true, 120)
    expect(reused).toMatchObject({ firstReuseOutcome: 'success', firstReuseAt: 120 })
    // 后续失败不覆盖已冻结的首次复用结果。
    const laterFail = applyDeclarativeOutcome(reused, false, 130, 'verify-fail')
    expect(laterFail).toMatchObject({ firstReuseOutcome: 'success', firstReuseAt: 120 })
    // 首次后续请求失败 → fail，后续成功也不覆盖。
    const taughtAgain = applyDeclarativeOutcome(
      compileDeclarativeSkillFromLesson(lesson, app, 100).skill as DeclarativeSkill,
      true,
      110,
      undefined,
      { teach: true },
    )
    const firstFail = applyDeclarativeOutcome(taughtAgain, false, 120, 'runner-error')
    expect(firstFail).toMatchObject({ firstReuseOutcome: 'fail', firstReuseAt: 120 })
    const laterOk = applyDeclarativeOutcome(firstFail, true, 140)
    expect(laterOk).toMatchObject({ firstReuseOutcome: 'fail', firstReuseAt: 120 })
    // 教学回写本身也不覆盖既有首次复用结果。
    const reTaught = applyDeclarativeOutcome(laterOk, true, 150, undefined, { teach: true })
    expect(reTaught).toMatchObject({ firstReuseOutcome: 'fail', firstReuseAt: 120 })
  })

  it('一次教学复用率汇总：observed/success/failed/pending 与空状态 null 比例', () => {
    const base: DeclarativeSkill = compileDeclarativeSkillFromLesson(lesson, app, 100).skill as DeclarativeSkill
    const summary = summarizeDeclarativeCapability([
      { ...base, id: 'd1', firstReuseOutcome: 'success', firstReuseAt: 10 },
      { ...base, id: 'd2', firstReuseOutcome: 'fail', firstReuseAt: 20 },
      { ...base, id: 'd3' },
    ])
    expect(summary.firstReuse).toEqual({ observed: 2, success: 1, failed: 1, pending: 1, rate: 0.5 })
    expect(summarizeDeclarativeCapability([]).firstReuse).toEqual({
      observed: 0,
      success: 0,
      failed: 0,
      pending: 0,
      rate: null,
    })
  })

  it('来源课程回写区分教学与首次复用；损坏的 firstReuseOutcome 读取时清理', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const skill = compileDeclarativeSkillFromLesson({ ...lesson, sourceTaskId: 'task-reuse' }, app, 100).skill as DeclarativeSkill
      writeDeclarativeSkills([skill])
      // 教学回写：不计首次复用。
      expect(recordDeclarativeOutcomeForSourceLesson(skill.sourceLessonId, true, 110, undefined, { teach: true })).toBe(1)
      expect(readDeclarativeSkills()[0].firstReuseOutcome).toBeUndefined()
      // 下一次独立请求通过：记首次复用成功。
      expect(recordDeclarativeOutcomeForSourceLesson(skill.sourceLessonId, true, 120)).toBe(1)
      expect(readDeclarativeSkills()[0]).toMatchObject({ firstReuseOutcome: 'success', firstReuseAt: 120 })
      // 损坏的 firstReuseOutcome 归一化时删除。
      const stored = readDeclarativeSkills()
      stored[0] = { ...stored[0], firstReuseOutcome: 'bogus' as unknown as 'success' }
      writeDeclarativeSkills(stored)
      expect(readDeclarativeSkills()[0].firstReuseOutcome).toBeUndefined()
      expect(readDeclarativeSkills()[0].firstReuseAt).toBeUndefined()
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })
})

describe('声明式技能与脚本版本绑定', () => {
  const versioned = (version?: number) => ({ ...app, ...(typeof version === 'number' ? { version } : {}) })

  it('编译/组合/迁移记录应用脚本版本，版本不同判定过期', () => {
    const v1 = compileDeclarativeSkillFromLesson(lesson, versioned(1), 100).skill as DeclarativeSkill
    expect(v1.appVersion).toBe(1)
    expect(isDeclarativeVersionStale(v1, 1)).toBe(false)
    expect(isDeclarativeVersionStale(v1, 2)).toBe(true)
    expect(isDeclarativeVersionStale(v1, undefined)).toBe(false)
    expect(isDeclarativeVersionStale({ ...v1, appVersion: undefined }, 2)).toBe(false)
    const composed = compileDeclarativeCompositionFromSteps({
      appId: 'inspect-settings',
      instruction: '把设置里的飞行模式打开并查看项目',
      sourceLessonId: 'l1',
      steps: [{ command: 'toggle', args: { name: '飞行模式' } }, { command: 'inspect', args: { query: '项目' } }],
    }, versioned(4), 100).skill as DeclarativeSkill
    expect(composed.appVersion).toBe(4)
    const readySource = {
      ...v1,
      stage: 'ready' as const,
      runs: 2,
      independentPass: 2,
      independentFail: 0,
      consecutivePass: 2,
    }
    const migrated = transferDeclarativeSkillToApp(readySource, { ...app, id: 'edge-settings', version: 7 }, 100).skill as DeclarativeSkill
    expect(migrated.appVersion).toBe(7)
  })

  it('脚本版本变化时登记重置为 shadow；同版本保留生命周期', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const first = registerDeclarativeSkillFromLesson(lesson, versioned(1), 100) as DeclarativeSkill
      expect(first.appVersion).toBe(1)
      const passed = applyDeclarativeOutcome(applyDeclarativeOutcome(first, true, 110), true, 120)
      expect(passed.stage).toBe('ready')
      const stored = readDeclarativeSkills()
      stored[0] = passed
      writeDeclarativeSkills(stored)
      const same = registerDeclarativeSkillFromLesson(lesson, versioned(1), 130) as DeclarativeSkill
      expect(same).toMatchObject({ appVersion: 1, stage: 'ready', runs: 2, independentPass: 2 })
      const changed = registerDeclarativeSkillFromLesson(lesson, versioned(2), 140) as DeclarativeSkill
      expect(changed).toMatchObject({
        appVersion: 2,
        stage: 'shadow',
        runs: 0,
        independentPass: 0,
        independentFail: 0,
        consecutivePass: 0,
      })
      expect(readDeclarativeSkills()).toHaveLength(1)
      expect(readDeclarativeSkills()[0]).toMatchObject({ appVersion: 2, stage: 'shadow' })
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('迁移副本随目标脚本版本变化重新生成并重置 shadow', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const source = {
        ...(compileDeclarativeSkillFromLesson(lesson, versioned(1), 100).skill as DeclarativeSkill),
        stage: 'ready' as const,
        runs: 2,
        independentPass: 2,
        independentFail: 0,
        consecutivePass: 2,
      }
      const target = { ...app, id: 'edge-settings' }
      const first = registerTransferredDeclarativeSkill(source, { ...target, version: 1 }, 100) as DeclarativeSkill
      expect(first).toMatchObject({ appId: 'edge-settings', appVersion: 1, stage: 'shadow' })
      const passed = applyDeclarativeOutcome(applyDeclarativeOutcome(first, true, 110), true, 120)
      const stored = readDeclarativeSkills()
      stored[0] = passed
      writeDeclarativeSkills(stored)
      expect(readDeclarativeSkills()[0].stage).toBe('ready')
      expect(registerTransferredDeclarativeSkill(source, { ...target, version: 1 }, 130)).toMatchObject({ stage: 'ready', runs: 2 })
      const changed = registerTransferredDeclarativeSkill(source, { ...target, version: 2 }, 140) as DeclarativeSkill
      expect(changed).toMatchObject({ appId: 'edge-settings', appVersion: 2, stage: 'shadow', runs: 0, independentPass: 0 })
      expect(readDeclarativeSkills()).toHaveLength(1)
      expect(readDeclarativeSkills()[0]).toMatchObject({ appVersion: 2, stage: 'shadow' })
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })
})

describe('声明式技能参数化槽位 v1（只读）', () => {
  const slotApp = {
    id: 'slotapp',
    commands: [
      { name: 'recent-items', risk: 'read' as const, usage: 'recent-items [limit=3]', description: '列出最近条目' },
      { name: 'search-item', risk: 'read' as const, usage: 'search-item <query>', description: '搜索条目' },
      { name: 'chat-recent', risk: 'read' as const, usage: 'chat-recent (chat) [limit=3]', description: '读取会话最近消息' },
      { name: 'toggle', risk: 'write' as const, usage: 'toggle <name>', description: '切换开关' },
    ],
  }

  it('数字槽位：教「最近3条」后不同数量指令按模板绑定并预测命中，格式不符不猜', () => {
    const { skill } = compileDeclarativeSkillFromLesson({
      id: 'slotapp|recent-items|最近3条',
      appId: 'slotapp',
      command: 'recent-items',
      risk: 'read',
      instruction: '看看最近3条条目',
      args: { limit: 3 },
    }, slotApp, 100)
    const numeric = skill as DeclarativeSkill
    expect(numeric.slots).toEqual({ limit: 'number' })
    expect(numeric.slotTemplate).toBe('看看最近{limit}条条目')
    expect(isParameterizedDeclarativeSkill(numeric)).toBe(true)
    expect(bindDeclarativeSlots(numeric, '看看最近10条条目')).toEqual({
      args: { limit: 10 },
      values: { limit: 10 },
    })
    expect(numeric.args).toEqual({ limit: 3 })
    // 12 条不是槽位：超长数字/非数字/多出文本/关键词被加工都不得命中。
    expect(bindDeclarativeSlots(numeric, '看看最近12345条条目')).toBeUndefined()
    expect(bindDeclarativeSlots(numeric, '看看最近三条条目')).toBeUndefined()
    expect(bindDeclarativeSlots(numeric, '看看最近5条条目吧')).toBeUndefined()
    expect(matchesDeclarativeSkill('看看最近5条条目', numeric)).toBe(true)
    expect(matchesDeclarativeSkill('看看最近三条条目', numeric)).toBe(false)
    expect(matchesDeclarativeSkill('看看最近5条条目并翻译成英文', numeric)).toBe(false)
    const ready = { ...numeric, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
    expect(predictDeclarativeSkill('看看最近5条条目', 'slotapp', [ready], { requireReady: true })?.id).toBe(ready.id)
    // 数字值在指令里出现多次（歧义）或根本没出现（中文数字）时不推断槽位，保持静态参数。
    const ambiguous = compileDeclarativeSkillFromLesson({
      id: 'slotapp|recent-items|重3',
      appId: 'slotapp',
      command: 'recent-items',
      risk: 'read',
      instruction: '看看3条条目，只要3条',
      args: { limit: 3 },
    }, slotApp, 100).skill as DeclarativeSkill
    expect(ambiguous.slots).toBeUndefined()
    expect(ambiguous.slotTemplate).toBeUndefined()
    const chinese = compileDeclarativeSkillFromLesson({
      id: 'slotapp|recent-items|三条',
      appId: 'slotapp',
      command: 'recent-items',
      risk: 'read',
      instruction: '看看最近三条条目',
      args: { limit: 3 },
    }, slotApp, 100).skill as DeclarativeSkill
    expect(chinese.slots).toBeUndefined()
  })

  it('引号槽位：教「会议」后「预算」按模板绑定，值超长或改写成加工指令不命中', () => {
    const { skill } = compileDeclarativeSkillFromLesson({
      id: 'slotapp|search-item|会议',
      appId: 'slotapp',
      command: 'search-item',
      risk: 'read',
      instruction: '看看条目里「会议」相关信息',
      args: { query: '会议' },
    }, slotApp, 100)
    const quoted = skill as DeclarativeSkill
    expect(quoted.slots).toEqual({ query: 'quoted' })
    expect(quoted.slotTemplate).toBe('看看条目里「{query}」相关信息')
    expect(bindDeclarativeSlots(quoted, '看看条目里「预算」相关信息')).toEqual({
      args: { query: '预算' },
      values: { query: '预算' },
    })
    // 即便新指令不含教师原关键词「会议」，模板完整匹配 + 静态回填使关键词覆盖仍然成立。
    expect(matchesDeclarativeSkill('看看条目里「预算」相关信息', quoted)).toBe(true)
    expect(bindDeclarativeSlots(quoted, '看看条目里预算相关信息')).toBeUndefined()
    expect(bindDeclarativeSlots(quoted, '看看条目里「」相关信息')).toBeUndefined()
    expect(bindDeclarativeSlots(quoted, `看看条目里「${'长'.repeat(25)}」相关信息`)).toBeUndefined()
    expect(matchesDeclarativeSkill('看看条目里「预算」相关信息并总结一下', quoted)).toBe(false)
    // 同一引号值重复出现：歧义，不参数化。
    const repeated = compileDeclarativeSkillFromLesson({
      id: 'slotapp|search-item|重复',
      appId: 'slotapp',
      command: 'search-item',
      risk: 'read',
      instruction: '看看「会议」和「会议」',
      args: { query: '会议' },
    }, slotApp, 100).skill as DeclarativeSkill
    expect(repeated.slots).toBeUndefined()
  })

  it('教师卡槽位解析：能绑定时返回本轮参数，无法绑定时显式拒绝（禁止沿用旧静态示范参数）', () => {
    const numericLesson: DeclarativeLessonSource = {
      id: 'slotapp|recent-items|最近3条',
      appId: 'slotapp',
      command: 'recent-items',
      risk: 'read',
      instruction: '看看最近3条条目',
      args: { limit: 3 },
    }
    expect(resolveTeacherSlotArgs(numericLesson, slotApp, '看看最近5条条目')).toEqual({
      bound: true,
      args: { limit: 5 },
    })
    // 换数量但换成中文数字（模板不匹配）：不能沿用示范的 limit=3。
    expect(resolveTeacherSlotArgs(numericLesson, slotApp, '看看最近五条条目')).toEqual({ bound: false })
    expect(resolveTeacherSlotArgs(numericLesson, slotApp, '看看条目列表')).toEqual({ bound: false })
    const quotedLesson: DeclarativeLessonSource = {
      id: 'slotapp|search-item|会议',
      appId: 'slotapp',
      command: 'search-item',
      risk: 'read',
      instruction: '看看条目里「会议」相关信息',
      args: { query: '会议' },
    }
    expect(resolveTeacherSlotArgs(quotedLesson, slotApp, '看看条目里「预算」相关信息')).toEqual({
      bound: true,
      args: { query: '预算' },
    })
    expect(resolveTeacherSlotArgs(quotedLesson, slotApp, '看看条目里预算相关信息')).toEqual({ bound: false })
    // 非参数化教师卡与写命令教师卡返回 undefined，保持原静态参数路径。
    const plainRead: DeclarativeLessonSource = {
      id: 'slotapp|search-item|静态',
      appId: 'slotapp',
      command: 'search-item',
      risk: 'read',
      instruction: '看看条目里有什么',
      args: { query: '条目' },
    }
    expect(resolveTeacherSlotArgs(plainRead, slotApp, '看看条目里有什么')).toBeUndefined()
    expect(resolveTeacherSlotArgs({
      ...numericLesson,
      id: 'slotapp|toggle|飞行模式',
      command: 'toggle',
      risk: 'write',
      instruction: '把设置里的「飞行模式」打开',
      args: { name: '飞行模式' },
    }, slotApp, '把「飞行模式」打开')).toBeUndefined()
  })

  it('槽位模板归一：忽略开头礼貌用语与结尾句读，示范带口语前缀也能匹配简洁后续指令', () => {
    const polite = compileDeclarativeSkillFromLesson({
      id: 'slotapp|recent-items|口语前缀',
      appId: 'slotapp',
      command: 'recent-items',
      risk: 'read',
      instruction: '请帮我看看最近3条条目。',
      args: { limit: 3 },
    }, slotApp, 100).skill as DeclarativeSkill
    expect(polite.slots).toEqual({ limit: 'number' })
    expect(polite.slotTemplate).toBe('看看最近{limit}条条目')
    expect(bindDeclarativeSlots(polite, '看看最近7条条目')).toEqual({ args: { limit: 7 }, values: { limit: 7 } })
    expect(bindDeclarativeSlots(polite, '请帮我看看最近9条条目？')).toEqual({ args: { limit: 9 }, values: { limit: 9 } })
    expect(matchesDeclarativeSkill('帮我看看最近8条条目', polite)).toBe(true)
    expect(bindDeclarativeSlots(polite, '看看最近八条条目')).toBeUndefined()
    // 引号槽位同样享受口语前缀/句读归一，但引号内文本保持精确。
    const politeQuoted = compileDeclarativeSkillFromLesson({
      id: 'slotapp|search-item|口语前缀引号',
      appId: 'slotapp',
      command: 'search-item',
      risk: 'read',
      instruction: '麻烦帮我看看条目里「会议」相关信息。',
      args: { query: '会议' },
    }, slotApp, 100).skill as DeclarativeSkill
    expect(politeQuoted.slots).toEqual({ query: 'quoted' })
    expect(politeQuoted.slotTemplate).toBe('看看条目里「{query}」相关信息')
    expect(bindDeclarativeSlots(politeQuoted, '看看条目里「预算」相关信息')).toEqual({
      args: { query: '预算' },
      values: { query: '预算' },
    })
    expect(bindDeclarativeSlots(politeQuoted, '麻烦看看条目里「预算」相关信息！')).toEqual({
      args: { query: '预算' },
      values: { query: '预算' },
    })
  })

  it('组合只读步骤槽位：教一次后按指令改写只读步骤参数，写步骤保持静态，模板不符不猜', () => {
    const compApp = {
      id: 'slotcomp',
      commands: [
        { name: 'recent-items', risk: 'read' as const, usage: 'recent-items [limit=3]', description: '列出最近条目' },
        { name: 'search-item', risk: 'read' as const, usage: 'search-item <query>', description: '搜索条目' },
        { name: 'toggle', risk: 'write' as const, usage: 'toggle <name>', description: '切换开关' },
      ],
    }
    const compiled = compileDeclarativeCompositionFromSteps({
      appId: 'slotcomp',
      instruction: '打开开关并抓取最近3条条目',
      sourceLessonId: 'slotcomp|toggle+recent-items',
      steps: [
        { command: 'toggle', args: { name: '飞行模式' } },
        { command: 'recent-items', args: { limit: 3 } },
      ],
    }, compApp, 100).skill as DeclarativeSkill
    expect(compiled.slots).toEqual({ s1_limit: 'number' })
    expect(compiled.slotTemplate).toBe('打开开关并抓取最近{s1_limit}条条目')
    expect(isParameterizedDeclarativeSkill(compiled)).toBe(true)
    const ready = { ...compiled, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
    expect(predictDeclarativeComposition('打开开关并抓取最近5条条目', 'slotcomp', [ready], { requireReady: true })?.id).toBe(ready.id)
    expect(predictDeclarativeComposition('打开开关并抓取最近五条条目', 'slotcomp', [ready], { requireReady: true })).toBeUndefined()
    // 绑定后只读步骤参数按本轮指令替换，写步骤参数保持示范静态值。
    const binding = bindDeclarativeCompositionSlots(ready, '请帮我打开开关并抓取最近5条条目！')
    expect(binding?.steps).toEqual([
      { command: 'toggle', args: { name: '飞行模式' }, risk: 'write', verifier: { id: 'pre-post-state-changed', version: DECLARATIVE_VERIFIER_VERSION } },
      { command: 'recent-items', args: { limit: 5 }, risk: 'read', verifier: { id: 'teacher-read-contract', version: DECLARATIVE_VERIFIER_VERSION } },
    ])
    expect(bindDeclarativeCompositionSlots(ready, '打开开关并抓取最近条条目')).toBeUndefined()
    // 组合迁移保留只读槽位与模板：目标应用换参数指令按新值绑定，写步骤仍保持静态。
    const targetApp = { ...compApp, id: 'slotcomp2' }
    const transferred = transferDeclarativeSkillToApp(ready, targetApp, 200).skill as DeclarativeSkill
    expect(transferred.slots).toEqual({ s1_limit: 'number' })
    expect(transferred.slotTemplate).toBe('打开开关并抓取最近{s1_limit}条条目')
    const transferBinding = bindDeclarativeCompositionSlots(transferred, '打开开关并抓取最近9条条目')
    expect(transferBinding?.steps[0].args).toEqual({ name: '飞行模式' })
    expect(transferBinding?.steps[1].args).toEqual({ limit: 9 })
    // 本地重新教学后与迁移副本同义并存：预测优先本地组合，两条本地歧义仍不猜。
    const transferredReady = { ...transferred, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
    const localCopy: DeclarativeSkill = {
      ...transferredReady,
      id: 'declarative:slotcomp2:local',
      origin: 'lesson',
      transferredFrom: undefined,
      transferredFromAppId: undefined,
    }
    expect(predictDeclarativeComposition('打开开关并抓取最近5条条目', 'slotcomp2', [transferredReady, localCopy], { requireReady: true })?.id)
      .toBe(localCopy.id)
    expect(predictDeclarativeComposition('打开开关并抓取最近5条条目', 'slotcomp2', [transferredReady], { requireReady: true })?.id)
      .toBe(transferredReady.id)
    const localCopy2: DeclarativeSkill = { ...localCopy, id: 'declarative:slotcomp2:local2' }
    expect(predictDeclarativeComposition('打开开关并抓取最近5条条目', 'slotcomp2', [localCopy, localCopy2], { requireReady: true }))
      .toBeUndefined()
  })

  it('写命令与 chat 参数不参数化；会话命令仅数字槽位可参数化且规范会话名校验保持不变', () => {
    const write = compileDeclarativeSkillFromLesson({
      id: 'slotapp|toggle|飞行模式',
      appId: 'slotapp',
      command: 'toggle',
      risk: 'read',
      instruction: '把设置里的「飞行模式」打开',
      args: { name: '飞行模式' },
    }, slotApp, 100).skill as DeclarativeSkill
    expect(write.risk).toBe('write')
    expect(write.slots).toBeUndefined()
    const chat = compileDeclarativeSkillFromLesson({
      id: 'slotapp|chat-recent|工作群|3',
      appId: 'slotapp',
      command: 'chat-recent',
      risk: 'read',
      instruction: '看看工作群最近3条消息',
      args: { chat: '工作群', limit: 3 },
      canonicalChat: '工作群',
    }, slotApp, 100).skill as DeclarativeSkill
    expect(chat.slots).toEqual({ limit: 'number' })
    expect(chat.slotTemplate).toBe('看看工作群最近{limit}条消息')
    expect(bindDeclarativeSlots(chat, '看看工作群最近8条消息')).toEqual({
      args: { chat: '工作群', limit: 8 },
      values: { limit: 8 },
    })
    expect(chat.verifier).toEqual({
      id: 'teacher-read-contract',
      version: DECLARATIVE_VERIFIER_VERSION,
      canonicalChat: '工作群',
    })
  })

  it('产出任务归因：单步/组合/迁移继承 sourceTaskId，撤销样本可按任务与来源课程移除派生契约', () => {
    const single = compileDeclarativeSkillFromLesson({
      ...lesson,
      sourceTaskId: 'task-1',
    }, app, 100).skill as DeclarativeSkill
    expect(single.sourceTaskId).toBe('task-1')
    const composed = compileDeclarativeCompositionFromSteps({
      appId: 'chrome',
      instruction: '新开一个标签页并刷新一下',
      sourceLessonId: 'chrome|new-tab+reload',
      sourceTaskId: 'task-1',
      steps: [{ command: 'new-tab', args: {} }, { command: 'reload', args: {} }],
    }, {
      id: 'chrome',
      commands: [
        { name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' },
        { name: 'reload', risk: 'navigate' as const, usage: 'reload', description: '刷新标签页' },
      ],
    }, 100).skill as DeclarativeSkill
    expect(composed.sourceTaskId).toBe('task-1')
    const readySingle = { ...single, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
    const target = {
      id: 'edge-settings',
      commands: [{ name: 'inspect', risk: 'read' as const, usage: 'inspect (query)', description: '读取' }],
    }
    const transferred = transferDeclarativeSkillToApp(readySingle, target, 100).skill as DeclarativeSkill
    expect(transferred.sourceTaskId).toBe('task-1')

    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const unrelated = compileDeclarativeSkillFromLesson({
        ...lesson,
        instruction: '设置窗口里都有哪些项目啊',
        sourceTaskId: 'task-2',
      }, app, 100).skill as DeclarativeSkill
      // 旧版契约没有 sourceTaskId：按其来源教师卡 id 归属到被移除的教师卡。
      const legacy = { ...single, id: 'declarative:legacy:removed', sourceTaskId: undefined, sourceLessonId: 'lesson-removed' }
      writeDeclarativeSkills([single, composed, transferred, unrelated, legacy])
      expect(readDeclarativeSkills().find(item => item.id === single.id)?.sourceTaskId).toBe('task-1')
      expect(removeDeclarativeSkillsForTask('task-1', ['lesson-removed'])).toBe(4)
      expect(readDeclarativeSkills().map(item => item.id)).toEqual([unrelated.id])
      expect(removeDeclarativeSkillsForTask('task-1', ['lesson-removed'])).toBe(0)
      expect(removeDeclarativeSkillsForTask('', [])).toBe(0)
      expect(readDeclarativeSkills()).toHaveLength(1)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('读取存储校验槽位契约完整性：损坏槽位/模板丢弃退回静态技能，能力摘要统计参数化数量', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const good = compileDeclarativeSkillFromLesson({
        id: 'slotapp|recent-items|最近3条',
        appId: 'slotapp',
        command: 'recent-items',
        risk: 'read',
        instruction: '看看最近3条条目',
        args: { limit: 3 },
      }, slotApp, 100).skill as DeclarativeSkill
      const brokenSlot = {
        ...good,
        id: 'declarative:slotapp:recent-items:broken1',
        slots: { missingKey: 'number' },
        slotTemplate: '看看最近{missingKey}条条目',
      }
      const missingTemplate = { ...good, id: 'declarative:slotapp:recent-items:broken2', slotTemplate: undefined }
      const badType = { ...good, id: 'declarative:slotapp:recent-items:broken3', slots: { limit: 'regex' } }
      // 损坏的组合技能即使带槽位也不得保留槽位层（槽位仅允许只读单步技能）。
      const brokenComposite = {
        ...good,
        id: 'declarative:composite:slotapp:broken4',
        command: 'recent-items+recent-items',
        verifier: { id: 'composite-steps' },
        steps: [
          { command: 'recent-items', args: { limit: 3 }, risk: 'read', verifier: { id: 'teacher-read-contract' } },
          { command: 'recent-items', args: { limit: 4 }, risk: 'read', verifier: { id: 'teacher-read-contract' } },
        ],
      }
      writeDeclarativeSkills([
        good,
        brokenSlot as unknown as DeclarativeSkill,
        missingTemplate,
        badType as unknown as DeclarativeSkill,
        brokenComposite as unknown as DeclarativeSkill,
      ])
      const loaded = readDeclarativeSkills()
      expect(loaded).toHaveLength(5)
      expect(loaded.find(item => item.id === good.id)).toMatchObject({
        slots: { limit: 'number' },
        slotTemplate: '看看最近{limit}条条目',
      })
      for (const id of ['broken1', 'broken2', 'broken3', 'broken4']) {
        const item = loaded.find(skill => skill.id.endsWith(id))!
        expect(item.slots, id).toBeUndefined()
        expect(item.slotTemplate, id).toBeUndefined()
      }
      expect(summarizeDeclarativeCapability(loaded).parameterized).toBe(1)
      // 迁移副本保留应用无关的参数槽位与模板（避免把源静态参数带给目标应用），可继续按新指令绑定。
      const ready = { ...good, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
      const target = {
        id: 'otherapp',
        commands: [{ name: 'recent-items', risk: 'read' as const, usage: 'recent-items [limit=3]', description: '列出最近条目' }],
      }
      const transferred = transferDeclarativeSkillToApp(ready, target, 100).skill as DeclarativeSkill
      expect(transferred.slots).toEqual({ limit: 'number' })
      expect(transferred.slotTemplate).toBe('看看最近{limit}条条目')
      expect(transferred.args).toEqual({ limit: 3 })
      expect(bindDeclarativeSlots(transferred, '看看最近5条条目')).toEqual({
        args: { limit: 5 },
        values: { limit: 5 },
      })
      // 组合只读槽位：合法 s{i}_{key}（指向只读步骤）保留；指向写步骤参数的槽位在读取时丢弃。
      const compApp = {
        id: 'slotcomp',
        commands: [
          { name: 'recent-items', risk: 'read' as const, usage: 'recent-items [limit=3]', description: '列出最近条目' },
          { name: 'toggle', risk: 'write' as const, usage: 'toggle <name>', description: '切换开关' },
        ],
      }
      const validComposite = compileDeclarativeCompositionFromSteps({
        appId: 'slotcomp',
        instruction: '打开开关并抓取最近3条条目',
        sourceLessonId: 'slotcomp|toggle+recent-items',
        steps: [
          { command: 'toggle', args: { name: '飞行模式' } },
          { command: 'recent-items', args: { limit: 3 } },
        ],
      }, compApp, 100).skill as DeclarativeSkill
      const badWriteComposite: DeclarativeSkill = {
        ...good,
        id: 'declarative:composite:slotcomp:bad-write',
        command: 'toggle+recent-items',
        risk: 'write',
        verifier: { id: 'composite-steps' },
        steps: [
          { command: 'toggle', args: { name: '飞行模式' }, risk: 'write', verifier: { id: 'pre-post-state-changed' } },
          { command: 'recent-items', args: { limit: 3 }, risk: 'read', verifier: { id: 'teacher-read-contract' } },
        ],
        slots: { s0_name: 'quoted' },
        slotTemplate: '打开开关「{s0_name}」并抓取最近3条条目',
      }
      writeDeclarativeSkills([validComposite, badWriteComposite])
      const withComposite = readDeclarativeSkills()
      expect(withComposite.find(item => item.id === validComposite.id)).toMatchObject({
        slots: { s1_limit: 'number' },
        slotTemplate: '打开开关并抓取最近{s1_limit}条条目',
      })
      const dropped = withComposite.find(item => item.id === badWriteComposite.id)!
      expect(dropped.slots).toBeUndefined()
      expect(dropped.slotTemplate).toBeUndefined()
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })
})

describe('声明式技能同步合并保留观测字段', () => {
  const compositionSource = {
    appId: 'chrome',
    instruction: '新开一个标签页并刷新一下',
    sourceLessonId: 'chrome|new-tab+reload',
    sourceTaskId: 'task-comp',
    steps: [{ command: 'new-tab', args: {} }, { command: 'reload', args: {} }],
  }
  const chrome = {
    id: 'chrome',
    commands: [
      { name: 'new-tab', risk: 'navigate' as const, usage: 'new-tab', description: '新建标签页' },
      { name: 'reload', risk: 'navigate' as const, usage: 'reload', description: '刷新标签页' },
    ],
  }

  it('同版本重复登记（教师卡同步）保留失败归因与一次教学复用观测，组合同样保留', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      // 单步：教学通过 → 首次复用成功 → 之后失败暂停。
      const registered = registerDeclarativeSkillFromLesson({ ...lesson, sourceTaskId: 'task-sync' }, app, 100) as DeclarativeSkill
      recordDeclarativeSkillOutcome(registered.id, true, 110, undefined, { teach: true })
      recordDeclarativeSkillOutcome(registered.id, true, 120)
      recordDeclarativeSkillOutcome(registered.id, false, 130, 'verify-failed')
      const before = readDeclarativeSkills().find(item => item.id === registered.id)!
      expect(before).toMatchObject({
        stage: 'paused',
        runs: 3,
        firstReuseOutcome: 'success',
        firstReuseAt: 120,
        lastFailReason: 'verify-failed',
        lastFailAt: 130,
        sourceTaskId: 'task-sync',
      })
      // 再次同步同一教师卡（同版本）：观测字段与失败归因不得被编译器新对象冲掉。
      const synced = registerDeclarativeSkillFromLesson({ ...lesson, sourceTaskId: 'task-sync' }, app, 200) as DeclarativeSkill
      expect(synced).toMatchObject({
        stage: 'paused',
        runs: 3,
        independentPass: 2,
        independentFail: 1,
        consecutivePass: 0,
        firstReuseOutcome: 'success',
        firstReuseAt: 120,
        lastFailReason: 'verify-failed',
        lastFailAt: 130,
        sourceTaskId: 'task-sync',
      })
      // 新一次教学任务更新 sourceTaskId，但观测字段继续保留。
      const reSynced = registerDeclarativeSkillFromLesson({ ...lesson, sourceTaskId: 'task-new' }, app, 300) as DeclarativeSkill
      expect(reSynced).toMatchObject({
        firstReuseOutcome: 'success',
        firstReuseAt: 120,
        lastFailReason: 'verify-failed',
        sourceTaskId: 'task-new',
      })

      // 组合：教学通过 → 首次复用成功 → 失败暂停，再登记保留 firstReuse 与失败原因。
      const composed = registerDeclarativeCompositionFromSteps(compositionSource, chrome, 100) as DeclarativeSkill
      recordDeclarativeSkillOutcome(composed.id, true, 110, undefined, { teach: true })
      recordDeclarativeSkillOutcome(composed.id, false, 120, 'step2-failed')
      const reComposed = registerDeclarativeCompositionFromSteps(compositionSource, chrome, 200) as DeclarativeSkill
      expect(reComposed).toMatchObject({
        stage: 'paused',
        runs: 2,
        firstReuseOutcome: 'fail',
        firstReuseAt: 120,
        lastFailReason: 'step2-failed',
        lastFailAt: 120,
        sourceTaskId: 'task-comp',
      })
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('验证器版本绑定：编译写入当前版本，过期验证器契约不可执行且不能作为迁移源', () => {
    // 教师卡脚本摘要与当前脚本不一致：按过期课程拒绝编译
    const digestA = 'a'.repeat(64)
    const digestB = 'b'.repeat(64)
    expect(compileDeclarativeSkillFromLesson(
      { ...lesson, scriptSha256: digestA },
      { ...app, version: 2, scriptSha256: digestB },
    ).rejected).toBe('stale-lesson-version')
    expect(compileDeclarativeSkillFromLesson(
      { ...lesson, scriptSha256: digestA },
      { ...app, version: 2, scriptSha256: digestA },
    ).rejected).toBeUndefined()
    // 任一侧缺摘要保持兼容（旧课程不静默丢弃）
    expect(compileDeclarativeSkillFromLesson(lesson, { ...app, version: 2, scriptSha256: digestB }).rejected).toBeUndefined()
    const compiled = compileDeclarativeSkillFromLesson(lesson, app, 1000).skill as DeclarativeSkill
    expect(compiled.verifier).toMatchObject({ id: 'teacher-read-contract', version: DECLARATIVE_VERIFIER_VERSION })
    expect(isDeclarativeVerifierStale(compiled)).toBe(false)
    // 未达门槛的 shadow 单步仍不可执行
    expect(isDeclarativeExecutable(compiled, { requireReady: true })).toBe(false)
    const ready = { ...compiled, stage: 'ready' as const, runs: 2, independentPass: 2, independentFail: 0, consecutivePass: 2 }
    expect(isDeclarativeExecutable(ready, { requireReady: true })).toBe(true)
    // 顶层验证器版本过期 → 即使 ready 也不可执行
    const staleTop = { ...ready, verifier: { ...ready.verifier, version: 'verifier-v0' } }
    expect(isDeclarativeVerifierStale(staleTop)).toBe(true)
    expect(isDeclarativeExecutable(staleTop, { requireReady: true })).toBe(false)
    expect(isDeclarativeExecutable(staleTop)).toBe(false)
    // 组合任一步骤验证器版本过期 → 整体过期不可执行
    const compApp = {
      id: 'combo-app',
      commands: [
        { name: 'read-a', risk: 'read' as const, usage: 'read-a', description: '读' },
        { name: 'write-b', risk: 'write' as const, usage: 'write-b', description: '写' },
      ],
    }
    const comp = compileDeclarativeCompositionFromSteps({
      appId: 'combo-app',
      instruction: '先读取再写入',
      sourceLessonId: 'c1',
      steps: [{ command: 'read-a' }, { command: 'write-b' }],
    }, compApp, 100).skill as DeclarativeSkill
    expect(comp.verifier).toMatchObject({ id: 'composite-steps', version: DECLARATIVE_VERIFIER_VERSION })
    expect(comp.steps?.every(step => step.verifier.version === DECLARATIVE_VERIFIER_VERSION)).toBe(true)
    expect(isDeclarativeVerifierStale(comp)).toBe(false)
    const staleStep = {
      ...comp,
      steps: (comp.steps ?? []).map((step, index) =>
        index === 1 ? { ...step, verifier: { ...step.verifier, version: 'verifier-v0' } } : step),
    }
    expect(isDeclarativeVerifierStale(staleStep)).toBe(true)
    expect(isDeclarativeExecutable(staleStep, { requireReady: true })).toBe(false)
    // 缺版本旧数据保持兼容（不静默作废存量契约）
    const legacy = { ...ready, verifier: { id: 'teacher-read-contract' as const } }
    expect(isDeclarativeVerifierStale(legacy)).toBe(false)
    expect(isDeclarativeExecutable(legacy, { requireReady: true })).toBe(true)
    // 过期验证器源不参与跨应用迁移
    const targetApp = {
      id: 'other-app',
      commands: [{ name: 'inspect', risk: 'read' as const, usage: 'inspect (query)', description: '读' }],
    }
    expect(findTransferSource('设置窗口里都有哪些项目', targetApp, [staleTop])).toBeUndefined()
  })

  it('过期验证器契约重新登记/迁移时不继承旧可信度统计', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      // 单步：先累计 ready 统计，再把存储中的验证器版本改成旧版。
      const registered = registerDeclarativeSkillFromLesson(lesson, app, 100) as DeclarativeSkill
      recordDeclarativeSkillOutcome(registered.id, true, 110, undefined, { teach: true })
      recordDeclarativeSkillOutcome(registered.id, true, 120)
      const readyBefore = readDeclarativeSkills()[0]
      expect(readyBefore).toMatchObject({ stage: 'ready', runs: 2, independentPass: 2 })
      writeDeclarativeSkills([{ ...readyBefore, verifier: { ...readyBefore.verifier, version: 'verifier-v0' } }])
      const reRegistered = registerDeclarativeSkillFromLesson(lesson, app, 200) as DeclarativeSkill
      expect(reRegistered).toMatchObject({
        stage: 'shadow',
        runs: 0,
        independentPass: 0,
        independentFail: 0,
        consecutivePass: 0,
      })
      expect(reRegistered.verifier.version).toBe(DECLARATIVE_VERIFIER_VERSION)
      expect(reRegistered.createdAt).toBe(readyBefore.createdAt)

      // 组合：旧验证器版本（含步骤）重新登记同样重置统计。
      const compApp = {
        id: 'combo-reset',
        commands: [
          { name: 'read-a', risk: 'read' as const, usage: 'read-a', description: '读' },
          { name: 'write-b', risk: 'write' as const, usage: 'write-b', description: '写' },
        ],
      }
      const compSource = {
        appId: 'combo-reset',
        instruction: '先读取再写入',
        sourceLessonId: 'c-reset',
        steps: [{ command: 'read-a' }, { command: 'write-b' }],
      }
      const composed = registerDeclarativeCompositionFromSteps(compSource, compApp, 100) as DeclarativeSkill
      recordDeclarativeSkillOutcome(composed.id, true, 110, undefined, { teach: true })
      recordDeclarativeSkillOutcome(composed.id, true, 120)
      const composedReady = readDeclarativeSkills().find(item => item.id === composed.id)!
      const staleSteps = (composedReady.steps ?? []).map((step, index) =>
        index === 0 ? { ...step, verifier: { ...step.verifier, version: 'verifier-v0' } } : step)
      writeDeclarativeSkills([{ ...composedReady, steps: staleSteps }])
      const recomposed = registerDeclarativeCompositionFromSteps(compSource, compApp, 200) as DeclarativeSkill
      expect(recomposed).toMatchObject({ stage: 'shadow', runs: 0, independentPass: 0 })
      expect(recomposed.steps?.every(step => step.verifier.version === DECLARATIVE_VERIFIER_VERSION)).toBe(true)

      // 迁移副本：目标版本相同但验证器版本过期时重新生成 shadow 副本，不沿用旧通过记录。
      const source = { ...readyBefore, verifier: { ...readyBefore.verifier, version: DECLARATIVE_VERIFIER_VERSION } }
      writeDeclarativeSkills([source])
      const targetApp = {
        id: 'other-app',
        commands: [{ name: 'inspect', risk: 'read' as const, usage: 'inspect (query)', description: '读' }],
      }
      const transferred = registerTransferredDeclarativeSkill(source, targetApp, 100) as DeclarativeSkill
      recordDeclarativeSkillOutcome(transferred.id, true, 110, undefined, { teach: true })
      recordDeclarativeSkillOutcome(transferred.id, true, 120)
      const currentTransfers = readDeclarativeSkills().filter(item => item.origin === 'transfer')
      expect(currentTransfers[0]).toMatchObject({ stage: 'ready', runs: 2 })
      writeDeclarativeSkills([
        source,
        { ...currentTransfers[0], verifier: { ...currentTransfers[0].verifier, version: 'verifier-v0' } },
      ])
      const rewritten = registerTransferredDeclarativeSkill(source, targetApp, 300) as DeclarativeSkill
      expect(rewritten).toMatchObject({ stage: 'shadow', runs: 0, independentPass: 0 })
      expect(rewritten.verifier.version).toBe(DECLARATIVE_VERIFIER_VERSION)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })

  it('契约绑定脚本摘要：同版本号内容变化判定过期且重新登记不继承旧统计', () => {
    const store = new Map<string, string>()
    const previous = (globalThis as { localStorage?: unknown }).localStorage
    ;(globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => { store.set(key, value) },
      removeItem: (key: string) => { store.delete(key) },
      clear: () => { store.clear() },
    }
    try {
      const digestA = 'a'.repeat(64)
      const digestB = 'b'.repeat(64)
      const appA = { ...app, version: 2, scriptSha256: digestA }
      const compiled = compileDeclarativeSkillFromLesson(lesson, appA, 100).skill as DeclarativeSkill
      expect(compiled.scriptSha256).toBe(digestA)
      expect(isDeclarativeVersionStale(compiled, 2, digestA)).toBe(false)
      // 同版本号但脚本摘要变化 → 判定过期
      expect(isDeclarativeVersionStale(compiled, 2, digestB)).toBe(true)
      // 任一侧缺摘要保持兼容（旧数据不静默作废）
      expect(isDeclarativeVersionStale(compiled, 2)).toBe(false)
      expect(isDeclarativeVersionStale({ ...compiled, scriptSha256: undefined }, 2, digestB)).toBe(false)
      // 同版本号摘要变化重新登记：重置生命周期与可信度统计并绑定新摘要
      const registered = registerDeclarativeSkillFromLesson(lesson, appA, 100) as DeclarativeSkill
      recordDeclarativeSkillOutcome(registered.id, true, 110, undefined, { teach: true })
      recordDeclarativeSkillOutcome(registered.id, true, 120)
      expect(readDeclarativeSkills()[0]).toMatchObject({ stage: 'ready', runs: 2, scriptSha256: digestA })
      const rebound = registerDeclarativeSkillFromLesson(lesson, { ...app, version: 2, scriptSha256: digestB }, 200) as DeclarativeSkill
      expect(rebound).toMatchObject({ stage: 'shadow', runs: 0, independentPass: 0, scriptSha256: digestB })
      // 组合也绑定脚本摘要并据此判过期
      const compApp = {
        id: 'combo-digest',
        version: 3,
        scriptSha256: digestA,
        commands: [
          { name: 'read-a', risk: 'read' as const, usage: 'read-a', description: '读' },
          { name: 'write-b', risk: 'write' as const, usage: 'write-b', description: '写' },
        ],
      }
      const comp = compileDeclarativeCompositionFromSteps({
        appId: 'combo-digest',
        instruction: '先读取再写入',
        sourceLessonId: 'c-digest',
        steps: [{ command: 'read-a' }, { command: 'write-b' }],
      }, compApp, 100).skill as DeclarativeSkill
      expect(comp.scriptSha256).toBe(digestA)
      expect(isDeclarativeVersionStale(comp, 3, digestB)).toBe(true)
    } finally {
      if (previous === undefined) delete (globalThis as { localStorage?: unknown }).localStorage
      else (globalThis as { localStorage?: unknown }).localStorage = previous
    }
  })
})
