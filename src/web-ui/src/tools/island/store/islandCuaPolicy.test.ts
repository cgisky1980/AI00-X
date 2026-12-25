import { describe, expect, it } from 'vitest'
import {
  LOCAL_TRIAL_FAIL_LIMIT, MAX_CUA_TOOL_CALLS, TOOL_OCCUPANCY_CAP_MS, approvalRisk, approvalSnapshotChanged, approvalTargetDrift,
  bumpCuaCaseMisses, bumpCuaGuideMisses, bumpCuaSkillMisses, calculateToolTimeout, calculateWorkflowTimeout,
  compileCuaSkill, confirmCuaGuide, cuaBackendPreference, deliveryEventLabel, deliveryForegroundAdvice,
  extractIntentKeywords, findSimilarCuaCases, findSimilarCuaGuide, findSimilarCuaSkills, formatAppProfileNote,
  formatCompositionStepPreview, friendlyTool, hasCuaExperience, isCuaStopCommand, isDeliveryHint,
  isTeacherLessonVersionStale, mergeCuaCase, mergeCuaGuide, mergeCuaSkill,
  mergeProfileLesson, mergeProfileRun, mergeQueryHint, mergeRecipe, parseArgs, parseDeliveryHint, parsedSteps,
  requiresApproval, runStepsOkCount, toolActionLabel, toolNarration, toolSummary, updateVisionInference,
  visionActionRepeatKey,
  type CuaAppProfile,
} from './islandCuaPolicy'

describe('P2.2 工作流总超时表', () => {
  it('Office 窗口拿到 ≥240s 上限', () => {
    for (const process of ['EXCEL.EXE', 'WINWORD.EXE', 'POWERPNT.EXE', 'OUTLOOK.EXE']) {
      expect(calculateWorkflowTimeout('把这一页导出成 PDF', process)).toBeGreaterThanOrEqual(240_000)
    }
  })

  it('简单浏览器导航 ≤160s', () => {
    expect(calculateWorkflowTimeout('打开首页看看', 'chrome.exe')).toBeLessThanOrEqual(160_000)
    expect(calculateWorkflowTimeout('打开首页看看', 'msedge.exe')).toBeLessThanOrEqual(160_000)
  })

  it('启动/安装/下载类指令加权', () => {
    const plain = calculateWorkflowTimeout('看看这个表格', 'notepad.exe')
    const launch = calculateWorkflowTimeout('启动这个程序', 'notepad.exe')
    expect(launch).toBeGreaterThan(plain)
    expect(launch).toBe(Math.round(plain * 1.5))
  })

  it('「搜索全部」加权', () => {
    const plain = calculateWorkflowTimeout('搜索关键词', 'notepad.exe')
    const all = calculateWorkflowTimeout('搜索全部关键词', 'notepad.exe')
    expect(all).toBe(Math.round(plain * 1.4))
  })

  it('超过三步的指令再加 20%', () => {
    const short = calculateWorkflowTimeout('打开，查看', 'notepad.exe')
    const long = calculateWorkflowTimeout('打开，查看，复制，粘贴', 'notepad.exe')
    expect(long).toBe(Math.round(short * 1.2))
  })

  it('任何组合都不超过 5 分钟', () => {
    const worst = calculateWorkflowTimeout('启动并安装，然后搜索全部，再打开，查看，复制', 'EXCEL.EXE')
    expect(worst).toBeLessThanOrEqual(300_000)
  })
})

describe('P2.1 单工具超时预算', () => {
  it('观察类 15s / 交互类 10s / 命令类 30s / 导航类 20s', () => {
    expect(calculateToolTimeout('mcp__cua_driver__get_window_state')).toBe(15_000)
    expect(calculateToolTimeout('mcp__cua_driver__verify_state')).toBe(15_000)
    expect(calculateToolTimeout('mcp__cua_driver__get_desktop_state')).toBe(15_000)
    expect(calculateToolTimeout('mcp__cua_driver__list_windows')).toBe(15_000)
    expect(calculateToolTimeout('mcp__cua_driver__click')).toBe(10_000)
    expect(calculateToolTimeout('mcp__cua_driver__type_text')).toBe(10_000)
    expect(calculateToolTimeout('mcp__cua_driver__hotkey')).toBe(10_000)
    expect(calculateToolTimeout('pwsh')).toBe(30_000)
    expect(calculateToolTimeout('browser_navigate')).toBe(20_000)
  })

  it('未知工具走观察类默认档', () => {
    expect(calculateToolTimeout('some_unknown_tool')).toBe(15_000)
  })

  it('单个调用占用上限恒为 30s', () => {
    expect(TOOL_OCCUPANCY_CAP_MS).toBe(30_000)
    // 命令类预算本身就等于占用上限，超时后没有重试余地。
    expect(calculateToolTimeout('pwsh')).toBeLessThanOrEqual(TOOL_OCCUPANCY_CAP_MS)
  })
})

describe('P2.3 审批分级（默认授权 + 风险分级）', () => {
  it('默认授权：requiresApproval 不再要求逐次确认（含危险点击/敏感输入/高危工具/视觉输入）', () => {
    const gated: Array<[string, Record<string, unknown>]> = [
      ['mcp__cua_driver__click', { name: '删除' }],
      ['mcp__cua_driver__type_text', { fieldType: 'password', text: 'x' }],
      ['pwsh', {}],
      ['mcp__cua_driver__run_script', {}],
      ['mcp__cua_driver__window_vision', { action: 'type_text', text: '小鱼儿' }],
      ['mcp__cua_driver__window_vision', { action: 'press_key', key: 'Enter' }],
      ['mcp__cua_driver__window_cli', { command: 'calculate', args: { expression: '789*123' } }],
    ]
    for (const [tool, args] of gated) expect(requiresApproval(tool, args).required).toBe(false)
  })

  it('点「删除」要确认，点「提交」不要', () => {
    expect(approvalRisk('mcp__cua_driver__click', { name: '删除' }).required).toBe(true)
    expect(approvalRisk('mcp__cua_driver__click', { name: 'Delete' }).required).toBe(true)
    expect(approvalRisk('mcp__cua_driver__click', { name: '卸载' }).required).toBe(true)
    expect(approvalRisk('mcp__cua_driver__click', { name: '提交' }).required).toBe(false)
    expect(approvalRisk('mcp__cua_driver__click', { name: 'Submit' }).required).toBe(false)
  })

  it('密码字段输入要确认，普通文本框不要', () => {
    expect(approvalRisk('mcp__cua_driver__type_text', { fieldType: 'password', text: 'x' }).required).toBe(true)
    expect(approvalRisk('browser_fill', { name: '密码', text: 'x' }).required).toBe(true)
    expect(approvalRisk('mcp__cua_driver__type_text', { fieldType: 'text', text: 'x' }).required).toBe(false)
    expect(approvalRisk('browser_fill', { name: '备注', text: 'x' }).required).toBe(false)
  })

  it('改系统的高危工具一律要确认', () => {
    for (const tool of ['pwsh', 'mcp__cua_driver__run_script', 'tool__cmd', 'tool__file_delete', 'tool__registry', 'browser_eval']) {
      expect(approvalRisk(tool, {}).required).toBe(true)
    }
  })

  it('只读工具自动放行', () => {
    for (const tool of [
      'mcp__cua_driver__get_window_state', 'mcp__cua_driver__verify_state',
      'mcp__cua_driver__get_desktop_state', 'mcp__cua_driver__list_windows',
      'mcp__cua_driver__list_apps',
    ]) {
      expect(approvalRisk(tool, {}).required).toBe(false)
    }
  })

  it('批量 run_steps 按子步骤分级', () => {
    expect(approvalRisk('mcp__cua_driver__run_steps', {
      steps: [{ tool: 'type_text', args: { text: 'hello' } }],
    }).required).toBe(false)
    expect(approvalRisk('mcp__cua_driver__run_steps', {
      steps: [{ tool: 'click', args: { name: '提交' } }],
    }).required).toBe(false)
    const gated = approvalRisk('mcp__cua_driver__run_steps', {
      steps: [{ tool: 'click', args: { name: '删除' } }],
    })
    expect(gated.required).toBe(true)
    expect(gated.reason).toContain('批量操作')
    expect(approvalRisk('mcp__cua_driver__run_steps', {
      steps: [{ click: { name: '卸载' } }],
    }).required).toBe(true)
  })

  it('每个被拦下的动作都带可读原因', () => {
    const gated = [
      approvalRisk('mcp__cua_driver__click', { name: '删除' }),
      approvalRisk('mcp__cua_driver__type_text', { fieldType: 'password', text: 'x' }),
      approvalRisk('pwsh', {}),
      approvalRisk('mcp__cua_driver__run_script', {}),
    ]
    for (const decision of gated) {
      expect(decision.required).toBe(true)
      expect(decision.reason?.trim()).toBeTruthy()
    }
    expect(gated[0].reason).toContain('删除')
  })

  it('引擎自带原因优先于本地推断', () => {
    expect(approvalRisk('pwsh', {}, '需要执行脚本').reason).toBe('需要执行脚本')
  })
})

describe('工具名与参数解析', () => {
  it('mcp 三段名压成「服务 · 工具」，两段名原样保留', () => {
    // 三段名（mcp__服务__工具）丢掉前缀，只留服务与工具。
    expect(friendlyTool('mcp__cua_driver__get_window_state')).toBe('cua_driver · get_window_state')
    // 两段名（服务__工具）本身已可读，不做改写。
    expect(friendlyTool('cua_driver__get_window_state')).toBe('cua_driver__get_window_state')
    expect(friendlyTool('plain_tool')).toBe('plain_tool')
    expect(friendlyTool('')).toBe('工具')
  })

  it('参数既接受对象也接受 JSON 字符串，坏输入退化成空对象', () => {
    expect(parseArgs({ a: 1 })).toEqual({ a: 1 })
    expect(parseArgs('{"a":1}')).toEqual({ a: 1 })
    expect(parseArgs('not json')).toEqual({})
    expect(parseArgs(undefined)).toEqual({})
  })

  it('进度摘要只取关键参数，不回显长文本', () => {
    expect(toolSummary('mcp__cua_driver__click', { name: '提交' })).toBe('已点击「提交」')
    expect(toolSummary('mcp__cua_driver__type_text', { text: 'x'.repeat(100) }).length).toBeLessThan(40)
    expect(toolSummary('mcp__cua_driver__get_desktop_state', {})).toBe('已截图')
    expect(toolSummary('mcp__cua_driver__run_steps', { steps: [{ tool: 'click' }, { tool: 'click' }] })).toBe('已执行 2 步操作')
  })

  it('语音口述自然轮换：先…、接下来…、然后…，不再每步都是正在…', () => {
    expect(toolNarration('mcp__cua_driver__list_windows', {}, 0)).toBe('好，我先找一下窗口。')
    expect(toolNarration('mcp__cua_driver__get_window_state', {}, 1)).toBe('嗯，接下来看一下窗口内容。')
    expect(toolNarration('mcp__cua_driver__click', { name: '发送' }, 2)).toBe('然后点一下「发送」。')
    expect(toolNarration('mcp__cua_driver__type_text', { text: '你好' }, 3)).toBe('好，现在我输入「你好」。')
    expect(toolNarration('mcp__cua_driver__hotkey', { keys: 'ctrl+a' }, 4)).toBe('接着按一下快捷键 ctrl+a。')
    expect(toolNarration('mcp__cua_driver__click', {}, 0)).toBe('好，我先点一下界面上的控件。')
    expect(toolNarration('mcp__cua_driver__run_steps', {
      steps: [{ tool: 'click', args: { name: '输入框' } }, { tool: 'type_text', args: { text: '你好' } }],
    }, 0)).toBe('好，我先点一下「输入框」，然后输入「你好」。')
    expect(toolNarration('mcp__cua_driver__run_steps', {
      steps: [{ tool: 'click', args: { name: '输入框' } }, { tool: 'type_text', args: { text: '你好' } }, { tool: 'press_key', args: { key: 'Enter' } }],
    }, 2)).toBe('嗯，接下来点一下「输入框」，接着输入「你好」，最后按一下 Enter。')
    expect(toolActionLabel('mcp__cua_driver__click', { name: '发送' })).toBe('点一下「发送」')
  })

  it('敏感字段口述不泄露输入内容', () => {
    const line = toolNarration('mcp__cua_driver__type_text', { fieldType: 'password', text: 'secret' })
    expect(line).toBe('好，我先填一下敏感信息。')
    expect(line).not.toContain('secret')
  })

  it('停止口令覆盖常见说法与语音重复强调，不误伤「停止播报」', () => {
    for (const text of ['停', '停止', '停止操作', '操作要停止', '把操作停下来', '取消界面操作', '算了', '别操作了', '停止吧',
      '停停停', '停下停下', '快停下', '别弄了别弄了', '停下，快停下', '先停一下', '可以把界面操作停下来吗', '停止界面操作',
      '停止吧，你不要打开了。']) {
      expect(isCuaStopCommand(text), text).toBe(true)
    }
    for (const text of ['停止播报', '不要停止操作', '继续', '允许', '在微信查找 silent', '停下来看看', '不要停止']) {
      expect(isCuaStopCommand(text), text).toBe(false)
    }
    expect(MAX_CUA_TOOL_CALLS).toBe(30)
  })

  it('后台输入不可用是能力提示，不当作失败', () => {
    expect(isDeliveryHint('Error: run_steps: step 1 of 1 failed\n1. type_text ERROR (action): Background delivery is not available for target window class \'Chrome_WidgetWin_1\' on this event kind (text_input). Retry this action with delivery_mode:"foreground"')).toBe(true)
    expect(isDeliveryHint('background_unavailable')).toBe(true)
    expect(isDeliveryHint('Error: window not found')).toBe(false)
  })

  it('批量步骤部分成功时能识别已执行步数', () => {
    expect(runStepsOkCount('run_steps: 2/3 steps ok\n1. click ok\n2. type_text ok\n3. click ERROR')).toBe(2)
    expect(runStepsOkCount('Error: run_steps: step 2 of 2 failed; 1 step(s) ran before it, 0 not run')).toBe(1)
    expect(runStepsOkCount('Error: run_steps: step 1 of 1 failed; 0 step(s) ran before it, 0 not run')).toBe(0)
    expect(runStepsOkCount('Error: window not found')).toBe(0)
  })
})

describe('审批返回后的目标复核', () => {
  const before = { windowId: '0x430B5C', processName: 'Notepad.exe', processId: 1234, title: '*待办 - 记事本' }

  it('目标窗口与标题未变时批准继续有效', () => {
    expect(approvalTargetDrift(before, { ...before, title: '  *待办 - 记事本 ' })).toEqual({ changed: false, gone: false })
  })

  it('同一窗口标题变化（如编辑产生未保存标记）时原批准失效并给出差异', () => {
    const drift = approvalTargetDrift(before, { ...before, title: '*待办 已修改 - 记事本' })
    expect(drift.changed).toBe(true)
    expect(drift.gone).toBe(false)
    expect(drift.summary).toContain('窗口标题已从')
    expect(drift.summary).toContain('已修改')
  })

  it('窗口句柄/进程变化或无法读取时视为目标不可用，不得继续执行', () => {
    expect(approvalTargetDrift(before, { ...before, windowId: '0x1111' }).gone).toBe(true)
    expect(approvalTargetDrift(before, { ...before, processName: 'chrome.exe' }).gone).toBe(true)
    expect(approvalTargetDrift(before, { ...before, processId: 5678 }).gone).toBe(true)
    const missing = approvalTargetDrift(before, null)
    expect(missing.changed).toBe(true)
    expect(missing.gone).toBe(true)
    expect(missing.summary).toContain('无法读取')
  })

  it('同一窗口标题不变但内容快照变化时原批准同样失效（缺基线也不放行）', () => {
    expect(approvalSnapshotChanged('第一行\n第二行', '第一行\n第二行')).toBe(false)
    expect(approvalSnapshotChanged('第一行\n第二行', '第一行\n第二行\n第三行')).toBe(true)
    expect(approvalSnapshotChanged(undefined, '任意内容')).toBe(true)
  })

  it('界面状态快照只有驱动元数据（snapshot_id/ui_tree_revision/element_token 行）变化时不算状态变化', () => {
    const first = [
      'window_id=67948 pid=17672 elements=3 snapshot_id=s00000001 ui_tree_revision=1797404823832764',
      'element_token for row [N] = s00000001:N (row [1] is "s00000001:1")',
      '- Window "计算器"',
      '  - [0] Text "0"',
      'Invalidated snapshots s00000000: their element_tokens are stale.',
    ].join('\n')
    const second = [
      'window_id=67948 pid=17672 elements=3 snapshot_id=s00000002 ui_tree_revision=1797404823832999',
      'element_token for row [N] = s00000002:N (row [1] is "s00000002:1")',
      '- Window "计算器"',
      '  - [0] Text "0"',
      'Invalidated snapshots s00000001: their element_tokens are stale.',
    ].join('\n')
    expect(approvalSnapshotChanged(first, second)).toBe(false)
    const changedTree = second.replace('Text "0"', 'Text "123"')
    expect(approvalSnapshotChanged(first, changedTree)).toBe(true)
  })
})

describe('软件操作档案（类似 Skill 的经验沉淀）', () => {
  const hint = 'Error: run_steps: step 1 of 1 failed\n1. type_text ERROR (action): Background delivery is not available for target window class \'Chrome_WidgetWin_1\' on this event kind (text_input). Retry this action with delivery_mode:"foreground"'

  it('从后台不可用回执解析窗口类与事件类型', () => {
    expect(parseDeliveryHint(hint)).toEqual({ windowClass: 'Chrome_WidgetWin_1', eventKind: 'text_input' })
    expect(parseDeliveryHint('Error: window not found')).toBeUndefined()
    expect(deliveryEventLabel('mouse_scroll')).toBe('滚动')
    expect(deliveryForegroundAdvice('text_input')).toContain('delivery_mode:"foreground"')
  })

  it('同一经验合并计数，只保留最近 5 条成败记录并压缩成任务书提示', () => {
    const base = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    const lesson = {
      key: 'delivery:chrome_widgetwin_1:text_input',
      kind: 'capability' as const,
      text: `不支持后台 text_input（输入文字）：${deliveryForegroundAdvice('text_input')}`,
    }
    const once = mergeProfileLesson(base, lesson, 10)
    const twice = mergeProfileLesson(once, lesson, 20)
    expect(twice.lessons[0].hits).toBe(2)
    let profile = twice
    for (let index = 0; index < 7; index++) {
      profile = mergeProfileRun(profile, { ok: index % 2 === 0, instruction: `指令 ${index}`, outcome: `结果 ${index}` }, 30 + index)
    }
    expect(profile.runs).toHaveLength(5)
    expect(profile.runs[0].instruction).toBe('指令 2')
    const note = formatAppProfileNote(profile)
    expect(note).toContain('软件操作档案（QQ.exe · Chrome_WidgetWin_1')
    expect(note).toContain('delivery_mode:"foreground"')
    expect(note).toContain('已确认 2 次')
    expect(note).toContain('最近操作记录')
    expect(note).toContain('成功')
    expect(note).toContain('未成功')
    expect(formatAppProfileNote(undefined)).toBe('')
  })
})

describe('CUA 本地/远端路由自学习与配方蒸馏', () => {
  it('本地 UIA-only 屡败且远端成功 → 路由远端并推断需要视觉', () => {
    let profile: CuaAppProfile = {
      processName: 'Weixin.exe', windowClass: 'Qt51514QWindowIcon', updatedAt: 1, lessons: [], runs: [],
      localUia: { attempts: 2, ok: 0, fallback: 2, weak: 0 },
      remote: { attempts: 1, ok: 1 },
    }
    profile = updateVisionInference(profile)
    expect(profile.needsVision).toBe(true)
    expect(cuaBackendPreference(profile)).toBe('remote')
    const note = formatAppProfileNote(profile)
    expect(note).toContain('后端路由建议：优先远端模型')
    expect(note).toContain('视觉依赖')
  })

  it('本地 UIA-only 稳定成功 → 路由本地并取消视觉依赖', () => {
    let profile: CuaAppProfile = {
      processName: 'notepad.exe', windowClass: 'Notepad', updatedAt: 1, lessons: [], runs: [], needsVision: true,
      localUia: { attempts: 3, ok: 3, fallback: 0, weak: 0 },
    }
    profile = updateVisionInference(profile)
    expect(profile.needsVision).toBe(false)
    expect(cuaBackendPreference(profile)).toBe('local')
    expect(formatAppProfileNote(profile)).toContain('后端路由建议：优先本地文本模型')
  })

  it('成功配方与查询词去重累加并注入任务书', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    profile = mergeRecipe(profile, {
      steps: ['get_window_state', 'click', 'type_text'], queries: ['发送'], usedScreenshot: false, delivery: ['type_text:foreground'],
    }, 10)
    profile = mergeQueryHint(profile, '发送', 10)
    profile = mergeRecipe(profile, {
      steps: ['get_window_state', 'click', 'type_text'], queries: ['发送'], usedScreenshot: false, delivery: ['type_text:foreground'],
    }, 20)
    profile = mergeQueryHint(profile, '发送', 20)
    expect(profile.recipes?.[0].hits).toBe(2)
    expect(profile.queryHints?.[0].hits).toBe(2)
    const note = formatAppProfileNote(profile)
    expect(note).toContain('已验证成功配方')
    expect(note).toContain('get_window_state → click → type_text')
    expect(note).toContain('未用截图')
    expect(note).toContain('常用 UIA 查询词：发送')
  })
})

describe('CUA 相似任务案例检索（playbook）', () => {
  const queryInstruction = '到QQ里给RWKV研发群发送消息'

  it('抽取中英文意图关键词并过滤虚词', () => {
    const keywords = extractIntentKeywords('帮我打开 QQ 并发送消息 hello')
    expect(keywords).toContain('qq')
    expect(keywords).toContain('hello')
    expect(keywords.some(keyword => keyword.includes('发送') || keyword.includes('消息'))).toBe(true)
    expect(keywords).not.toContain('帮我')
  })

  it('成功案例按关键词检索并注入任务书，无关指令不命中', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    const keywords = extractIntentKeywords(queryInstruction)
    profile = mergeCuaCase(profile, {
      keywords,
      steps: ['get_window_state(无截图)', 'click(element)', 'type_text(element,前台)', 'click(element)'],
      queries: ['发送'],
      usedScreenshot: false,
      delivery: ['type_text:foreground'],
      evidence: '消息已出现在聊天区',
    }, 100)
    profile = mergeCuaCase(profile, {
      keywords,
      steps: ['get_window_state(无截图)', 'click(element)', 'type_text(element,前台)', 'click(element)'],
      queries: ['发送'],
      usedScreenshot: false,
      delivery: ['type_text:foreground'],
    }, 110)
    expect(profile.cases?.[0].hits).toBe(2)
    const matched = findSimilarCuaCases(profile, '在QQ里给RWKV研发群发一条消息', 2, 200)
    expect(matched.length).toBeGreaterThan(0)
    expect(matched[0].steps.join(' ')).toContain('type_text(element,前台)')
    expect(findSimilarCuaCases(profile, '把计算器打开算乘法', 2, 200)).toHaveLength(0)
    const note = formatAppProfileNote(profile, '在QQ里给RWKV研发群发一条消息', 200)
    expect(note).toContain('相似任务成功案例')
    expect(note).toContain('type_text(element,前台)')
    expect(note).toContain('验收证据「消息已出现在聊天区」')
    expect(note).toContain('已成功 2 次')
    expect(findSimilarCuaCases(profile, '在QQ里给RWKV研发群发一条消息', 2, 100 + 31 * 24 * 3600 * 1000)).toHaveLength(0)
  })

  it('注入后仍失败的案例累加 miss，达到阈值后不再检索', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    profile = mergeCuaCase(profile, {
      keywords: extractIntentKeywords(queryInstruction),
      steps: ['get_window_state(无截图)', 'click(element)'],
      queries: ['发送'],
      usedScreenshot: false,
    }, 100)
    const matched = findSimilarCuaCases(profile, queryInstruction, 2, 200)
    expect(matched).toHaveLength(1)
    for (let index = 0; index < 3; index++) profile = bumpCuaCaseMisses(profile, matched, 200 + index)
    expect(profile.cases?.[0].misses).toBe(3)
    expect(findSimilarCuaCases(profile, queryInstruction, 2, 300)).toHaveLength(0)
  })
})

describe('CUA 已验证技能 playbook（带守卫的可复用技能宏）', () => {
  const sendInstruction = '到QQ里给RWKV研发群发送消息'
  const sendActions = [
    { tool: 'get_window_state', via: 'element' },
    { tool: 'click', role: 'Edit', name: '输入框', via: 'element' },
    { tool: 'type_text', role: 'Edit', name: '输入框', via: 'element' },
    { tool: 'click', role: 'Button', name: '发送', via: 'element' },
    { tool: 'verify_state', via: 'observe' },
  ]

  it('验收通过的语义动作编译成带文本槽与按键的技能步骤', () => {
    const skill = compileCuaSkill(
      [...sendActions, { tool: 'hotkey', key: 'ctrl+a', delivery: 'foreground' }, { tool: 'press_key', key: 'Enter' }],
      extractIntentKeywords(sendInstruction),
      ['发送'],
      '消息已出现在聊天区',
    )
    expect(skill).toBeDefined()
    expect(skill?.steps.map(step => step.tool)).toEqual(['click', 'type_text', 'click', 'hotkey', 'press_key'])
    expect(skill?.steps[0]).toMatchObject({ tool: 'click', role: 'Edit', name: '输入框' })
    expect(skill?.steps[1]).toMatchObject({ tool: 'type_text', role: 'Edit', name: '输入框', needsText: true })
    expect(skill?.steps[3]).toMatchObject({ tool: 'hotkey', key: 'ctrl+a', delivery: 'foreground' })
    expect(skill?.steps[4]).toMatchObject({ tool: 'press_key', key: 'Enter' })
    expect(skill?.queries).toEqual(['发送'])
    expect(skill?.evidence).toBe('消息已出现在聊天区')
  })

  it('坐标定位、缺定位、不支持的动作与纯只读轨迹一律不编译', () => {
    expect(compileCuaSkill([{ tool: 'click', via: 'coords', role: 'Button', name: '发送' }], ['发送消息'], ['发送'])).toBeUndefined()
    expect(compileCuaSkill([{ tool: 'click', via: 'element' }], ['发送消息'], ['发送'])).toBeUndefined()
    expect(compileCuaSkill([{ tool: 'click', role: 'Button', name: '发送' }, { tool: 'drag', role: 'Pane', name: 'x' }], ['发送消息'], ['发送'])).toBeUndefined()
    expect(compileCuaSkill([{ tool: 'get_window_state', via: 'element' }], ['发送消息'], ['发送'])).toBeUndefined()
    expect(compileCuaSkill([{ tool: 'click', role: 'Button', name: '发送' }], [], ['发送'])).toBeUndefined()
  })

  it('技能按 hits>=2 才注入，任务书含 role/name、wait_for 守卫与文本变量槽', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    const skill = compileCuaSkill(sendActions, extractIntentKeywords(sendInstruction), ['发送'], '消息已出现在聊天区')
    expect(skill).toBeDefined()
    if (!skill) return
    profile = mergeCuaSkill(profile, skill, 100)
    expect(profile.skills?.[0].hits).toBe(1)
    // 只成功一次（hits=1）还不算稳定技能，不注入。
    expect(findSimilarCuaSkills(profile, '在QQ里给RWKV研发群发一条消息', 1, 150)).toHaveLength(0)
    expect(formatAppProfileNote(profile, '在QQ里给RWKV研发群发一条消息', 150)).not.toContain('已验证技能 playbook')
    profile = mergeCuaSkill(profile, skill, 110)
    expect(profile.skills?.[0].hits).toBe(2)
    const matched = findSimilarCuaSkills(profile, '在QQ里给RWKV研发群发一条消息', 1, 200)
    expect(matched).toHaveLength(1)
    expect(findSimilarCuaSkills(profile, '把计算器打开算乘法', 1, 200)).toHaveLength(0)
    const note = formatAppProfileNote(profile, '在QQ里给RWKV研发群发一条消息', 200)
    expect(note).toContain('⚡ 已验证技能 playbook')
    expect(note).toContain('已成功 2 次')
    expect(note).toContain('role:"Edit", name:"输入框"')
    expect(note).toContain('"text":"<按当前指令填写>"')
    expect(note).toContain('wait_for:{ role:"Button", name:"发送", timeout_ms:2000 }')
    expect(note).toContain('降级守卫')
    expect(note).toContain('verify_state')
  })

  it('技能 30 天过期，注入后仍失败累加 miss 达到阈值后不再检索', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    const skill = compileCuaSkill(sendActions, extractIntentKeywords(sendInstruction), ['发送'])
    expect(skill).toBeDefined()
    if (!skill) return
    profile = mergeCuaSkill(profile, skill, 100)
    profile = mergeCuaSkill(profile, skill, 110)
    expect(findSimilarCuaSkills(profile, sendInstruction, 1, 110 + 31 * 24 * 3600 * 1000)).toHaveLength(0)
    const matched = findSimilarCuaSkills(profile, sendInstruction, 1, 200)
    expect(matched).toHaveLength(1)
    for (let index = 0; index < 3; index++) profile = bumpCuaSkillMisses(profile, matched, 200 + index)
    expect(profile.skills?.[0].misses).toBe(3)
    expect(findSimilarCuaSkills(profile, sendInstruction, 1, 300)).toHaveLength(0)
  })

  it('run_steps 三种步骤写法都能展开为子步骤（供语义轨迹采样）', () => {
    const steps = parsedSteps({
      steps: [
        { tool: 'click', args: { role: 'Button', name: '发送' } },
        { type_text: { role: 'Edit', name: '输入框', text: 'x' } },
        { tool: 'press_key', key: 'Enter' },
      ],
    })
    expect(steps.map(step => step.tool)).toEqual(['click', 'type_text', 'press_key'])
    expect(steps[0].args).toMatchObject({ role: 'Button', name: '发送' })
    expect(steps[1].args).toMatchObject({ role: 'Edit', name: '输入框' })
    expect(steps[2].args).toMatchObject({ key: 'Enter' })
  })
})

describe('CUA 远端先行与本地经验试用（新流程）', () => {
  const instruction = '到QQ里给RWKV研发群发送消息'
  const keywords = extractIntentKeywords(instruction)

  it('无档案/无远端经验 → 远端先行；有经验 → 本地试用；连续失败 2 次 → 暂回远端', () => {
    expect(cuaBackendPreference(undefined)).toBe('remote')
    const cold: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    expect(hasCuaExperience(cold)).toBe(false)
    expect(cuaBackendPreference(cold)).toBe('remote')
    const experienced: CuaAppProfile = { ...cold, remote: { attempts: 1, ok: 1 } }
    expect(hasCuaExperience(experienced)).toBe(true)
    expect(cuaBackendPreference(experienced)).toBe('local')
    expect(formatAppProfileNote(experienced, instruction, 100)).toContain('带经验试跑')
    const failing: CuaAppProfile = {
      ...experienced,
      localUia: { attempts: 2, ok: 0, fallback: 0, weak: 0, consecutiveFails: LOCAL_TRIAL_FAIL_LIMIT },
    }
    expect(cuaBackendPreference(failing)).toBe('remote')
    expect(formatAppProfileNote(failing, instruction, 100)).toContain('优先远端模型')
  })

  it('远端总结指南合并、按关键词注入、本地复验与 miss 降权', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    profile = mergeCuaGuide(profile, {
      keywords,
      tips: ['先点 role=Edit name=输入框，再输入 <按当前指令填写>', '点击 role=Button name=发送', 'click x=100, y=200 坐标'],
      pitfalls: ['后台输入不可用，直接 delivery_mode:"foreground"'],
      queries: ['发送', '输入框'],
      source: 'remote',
    }, 100)
    expect(profile.guides).toHaveLength(1)
    const guide = profile.guides?.[0]
    expect(guide?.verified).toBe(false)
    expect(guide?.tips).toHaveLength(2)
    expect(guide?.tips.join(' ')).not.toContain('x=100')
    expect(findSimilarCuaGuide(profile, '在QQ里给RWKV研发群发一条消息', 200)).toBeDefined()
    expect(findSimilarCuaGuide(profile, '把计算器打开算乘法', 200)).toBeUndefined()
    const note = formatAppProfileNote(profile, '在QQ里给RWKV研发群发一条消息', 200)
    expect(note).toContain('🧭 本地执行指南')
    expect(note).toContain('候选待本地验证')
    expect(note).toContain('role=Edit name=输入框')
    expect(note).toContain('避坑：后台输入不可用')
    expect(note).toContain('推荐查询词：发送 / 输入框')
    profile = confirmCuaGuide(profile, findSimilarCuaGuide(profile, instruction, 200), 300)
    expect(profile.guides?.[0].verified).toBe(true)
    expect(profile.guides?.[0].hits).toBe(1)
    expect(formatAppProfileNote(profile, instruction, 300)).toContain('本地已复验')
    const matched = findSimilarCuaGuide(profile, instruction, 300)
    for (let index = 0; index < 3; index++) profile = bumpCuaGuideMisses(profile, matched, 300 + index)
    expect(profile.guides?.[0].misses).toBe(3)
    expect(findSimilarCuaGuide(profile, instruction, 400)).toBeUndefined()
    expect(formatAppProfileNote(profile, instruction, 400)).not.toContain('🧭 本地执行指南')
  })

  it('本地失败复盘更新指南：重置 miss、退回候选并改进提示', () => {
    let profile: CuaAppProfile = { processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [] }
    profile = mergeCuaGuide(profile, {
      keywords,
      tips: ['点击 role=Button name=发送'],
      pitfalls: ['后台输入不可用'],
      queries: ['发送'],
      source: 'remote',
    }, 100)
    profile = confirmCuaGuide(profile, findSimilarCuaGuide(profile, instruction, 150), 150)
    profile = bumpCuaGuideMisses(profile, findSimilarCuaGuide(profile, instruction, 160), 160)
    expect(profile.guides?.[0].misses).toBe(1)
    profile = mergeCuaGuide(profile, {
      keywords,
      tips: ['改进提示：先查 query=发送 再点 role=Button name=发送'],
      pitfalls: ['等待 300ms 再读树'],
      queries: ['发送'],
      source: 'review',
    }, 500)
    expect(profile.guides).toHaveLength(1)
    expect(profile.guides?.[0].source).toBe('review')
    expect(profile.guides?.[0].verified).toBe(false)
    expect(profile.guides?.[0].misses).toBe(0)
    expect(profile.guides?.[0].tips[0]).toContain('改进提示')
    const note = formatAppProfileNote(profile, instruction, 600)
    expect(note).toContain('远端复盘本地失败后改进')
    expect(note).toContain('改进提示')
  })

  it('远端验收超时软成功（weak）也视为已有经验，允许本地带经验试跑', () => {
    const profile: CuaAppProfile = {
      processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1, lessons: [], runs: [],
      remote: { attempts: 1, ok: 0, weak: 1 },
    }
    expect(hasCuaExperience(profile)).toBe(true)
    expect(cuaBackendPreference(profile)).toBe('local')
    const note = formatAppProfileNote(profile, instruction, 100)
    expect(note).toContain('未核验完成 1 次')
  })

  it('技能按步骤签名合并：相似任务不同目标词也能累计 hits 并注入', () => {
    let profile: CuaAppProfile = { processName: 'Notepad.exe', windowClass: 'Notepad', updatedAt: 1, lessons: [], runs: [] }
    const first = compileCuaSkill(
      [{ tool: 'set_value', role: 'Document', name: '文本编辑器', via: 'element' }],
      extractIntentKeywords('在记事本窗口 ai00x-cua-exp.txt 里输入 hello-one'),
      ['文档'],
      '第一次证据',
    )
    const second = compileCuaSkill(
      [{ tool: 'set_value', role: 'Document', name: '文本编辑器', via: 'element' }],
      extractIntentKeywords('在记事本窗口 ai00x-cua-exp.txt 里输入 hello-two'),
      [],
    )
    expect(first).toBeDefined()
    expect(second).toBeDefined()
    if (!first || !second) return
    profile = mergeCuaSkill(profile, first, 100)
    profile = mergeCuaSkill(profile, second, 110)
    expect(profile.skills).toHaveLength(1)
    expect(profile.skills?.[0].hits).toBe(2)
    expect(profile.skills?.[0].keywords).toEqual(expect.arrayContaining(['hello-two', '记事']))
    expect(profile.skills?.[0].queries).toEqual(expect.arrayContaining(['文档']))
    expect(findSimilarCuaSkills(profile, '在记事本窗口里输入 hello-three', 1, 200)).toHaveLength(1)
  })
})

describe('组合技能审批预览', () => {
  it('按步骤列出命令与参数摘要并按上限截断', () => {
    expect(formatCompositionStepPreview([
      { command: 'toggle', args: { name: '飞行模式' } },
      { command: 'reload', args: {} },
      { command: 'read-items', args: { limit: 5 } },
    ])).toBe('toggle({"name":"飞行模式"}) → reload → read-items({"limit":5})')
    const clipped = formatCompositionStepPreview([{ command: 'write', args: { text: '长'.repeat(30) } }], 20)
    expect(clipped.startsWith('write({"text":"')).toBe(true)
    expect(clipped.includes('…')).toBe(true)
    expect(clipped.length).toBeLessThan(45)
    expect(formatCompositionStepPreview([])).toBe('')
  })
})

describe('教师示范卡脚本版本过期判定', () => {
  it('卡与当前应用脚本版本不一致视为过期，缺任一侧版本保持兼容', () => {
    expect(isTeacherLessonVersionStale({ appVersion: 1 }, 2)).toBe(true)
    expect(isTeacherLessonVersionStale({ appVersion: 2 }, 2)).toBe(false)
    // 旧教师卡无版本或应用版本缺省：按旧行为继续可用（保守兼容，不静默丢弃存量课程）。
    expect(isTeacherLessonVersionStale({}, 2)).toBe(false)
    expect(isTeacherLessonVersionStale({ appVersion: 1 }, undefined)).toBe(false)
    expect(isTeacherLessonVersionStale(undefined, 2)).toBe(false)
  })

  it('卡与当前脚本摘要不一致视为过期（同版本号内容变化），缺任一侧摘要保持兼容', () => {
    const digestA = 'a'.repeat(64)
    const digestB = 'b'.repeat(64)
    expect(isTeacherLessonVersionStale({ scriptSha256: digestA }, 2, digestB)).toBe(true)
    expect(isTeacherLessonVersionStale({ scriptSha256: digestA }, 2, digestA)).toBe(false)
    expect(isTeacherLessonVersionStale({ scriptSha256: digestA }, 2)).toBe(false)
    expect(isTeacherLessonVersionStale({}, 2, digestB)).toBe(false)
    // 版本一致但摘要不一致同样过期
    expect(isTeacherLessonVersionStale({ appVersion: 2, scriptSha256: digestA }, 2, digestB)).toBe(true)
  })
})

describe('视觉回退重复动作键（防坐标抖动绕过重复检测）', () => {
  it('同一目标坐标轻微抖动归为同一动作，不同按钮/远距离点击不混淆', () => {
    const a = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'click', x: 134.8, y: 78.2 })
    const b = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'click', x: 133.2, y: 76.9 })
    const other = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'click', x: 300, y: 400 })
    expect(a).toBeDefined()
    expect(a).toBe(b)
    expect(a).not.toBe(other)
    // 单击/双击/右键是不同动作
    expect(visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'double_click', x: 134.8, y: 78.2 })).not.toBe(a)
  })

  it('组合键大小写/写法归一，同键重复可检出；输入文字按文本区分', () => {
    const upper = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'hotkey', keys: ['Ctrl', 'A'] })
    const lower = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'hotkey', keys: ['ctrl', 'a'] })
    const pressed = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'press_key', key: 'Ctrl+A' })
    expect(upper).toBe('window_vision:hotkey:ctrl+a')
    expect(upper).toBe(lower)
    expect(pressed).toBe('window_vision:press_key:ctrl+a')
    expect(visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'type_text', text: ' 文件传输助手 ' }))
      .toBe('window_vision:type_text:文件传输助手')
    expect(visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'type_text', text: '小鱼儿' }))
      .not.toBe('window_vision:type_text:文件传输助手')
  })

  it('滚动按方向/数量/网格坐标归一，拖拽按起点终点网格归一', () => {
    const s1 = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'scroll', direction: 'down', amount: 3, x: 100, y: 500 })
    const s2 = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'scroll', direction: 'DOWN', amount: 3, x: 103, y: 498 })
    const up = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'scroll', direction: 'up', amount: 3, x: 100, y: 500 })
    expect(s1).toBe(s2)
    expect(s1).not.toBe(up)
    const d1 = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'drag', from_x: 100, from_y: 196, to_x: 300, to_y: 380 })
    const d2 = visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'drag', from_x: 102, from_y: 194, to_x: 303, to_y: 377 })
    expect(d1).toBe(d2)
  })

  it('观察类动作（screenshot/wait/ground/remember）不计重复，非视觉工具返回 undefined', () => {
    for (const action of ['screenshot', 'wait', 'ground', 'remember']) {
      expect(visionActionRepeatKey('mcp__cua_driver__window_vision', { action })).toBeUndefined()
    }
    expect(visionActionRepeatKey('mcp__cua_driver__click', { x: 10, y: 20 })).toBeUndefined()
    expect(visionActionRepeatKey('mcp__cua_driver__window_vision', { action: 'click' })).toBeUndefined()
  })
})
