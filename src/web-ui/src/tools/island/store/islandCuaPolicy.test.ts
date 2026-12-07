import { describe, expect, it } from 'vitest'
import {
  TOOL_OCCUPANCY_CAP_MS, calculateToolTimeout, calculateWorkflowTimeout,
  friendlyTool, parseArgs, requiresApproval, toolSummary,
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
    expect(calculateToolTimeout('cua_driver_native__get_window_state')).toBe(15_000)
    expect(calculateToolTimeout('windows_mcp__Snapshot')).toBe(15_000)
    expect(calculateToolTimeout('windows_mcp__Screenshot')).toBe(15_000)
    expect(calculateToolTimeout('windows_mcp__Click')).toBe(10_000)
    expect(calculateToolTimeout('windows_mcp__Type')).toBe(10_000)
    expect(calculateToolTimeout('windows_mcp__PowerShell')).toBe(30_000)
    expect(calculateToolTimeout('browser_navigate')).toBe(20_000)
  })

  it('未知工具走观察类默认档', () => {
    expect(calculateToolTimeout('some_unknown_tool')).toBe(15_000)
  })

  it('单个调用占用上限恒为 30s', () => {
    expect(TOOL_OCCUPANCY_CAP_MS).toBe(30_000)
    // 命令类预算本身就等于占用上限，超时后没有重试余地。
    expect(calculateToolTimeout('windows_mcp__PowerShell')).toBeLessThanOrEqual(TOOL_OCCUPANCY_CAP_MS)
  })
})

describe('P2.3 审批分级', () => {
  it('点「删除」要确认，点「提交」不要', () => {
    expect(requiresApproval('windows_mcp__Click', { elementText: '删除' }).required).toBe(true)
    expect(requiresApproval('windows_mcp__Click', { elementText: 'Delete' }).required).toBe(true)
    expect(requiresApproval('windows_mcp__Click', { elementText: '卸载' }).required).toBe(true)
    expect(requiresApproval('windows_mcp__Click', { elementText: '提交' }).required).toBe(false)
    expect(requiresApproval('windows_mcp__Click', { elementText: 'Submit' }).required).toBe(false)
  })

  it('密码字段输入要确认，普通文本框不要', () => {
    expect(requiresApproval('windows_mcp__Type', { fieldType: 'password', text: 'x' }).required).toBe(true)
    expect(requiresApproval('browser_fill', { name: '密码', text: 'x' }).required).toBe(true)
    expect(requiresApproval('windows_mcp__Type', { fieldType: 'text', text: 'x' }).required).toBe(false)
    expect(requiresApproval('browser_fill', { name: '备注', text: 'x' }).required).toBe(false)
  })

  it('改系统的高危工具一律要确认', () => {
    for (const tool of ['windows_mcp__PowerShell', 'tool__cmd', 'tool__file_delete', 'tool__registry', 'browser_eval']) {
      expect(requiresApproval(tool, {}).required).toBe(true)
    }
  })

  it('只读工具自动放行', () => {
    for (const tool of ['cua_driver_native__get_window_state', 'windows_mcp__Snapshot', 'windows_mcp__Screenshot', 'windows_mcp__list_windows']) {
      expect(requiresApproval(tool, {}).required).toBe(false)
    }
  })

  it('每个被拦下的动作都带可读原因', () => {
    const gated = [
      requiresApproval('windows_mcp__Click', { elementText: '删除' }),
      requiresApproval('windows_mcp__Type', { fieldType: 'password', text: 'x' }),
      requiresApproval('windows_mcp__PowerShell', {}),
    ]
    for (const decision of gated) {
      expect(decision.required).toBe(true)
      expect(decision.reason?.trim()).toBeTruthy()
    }
    expect(gated[0].reason).toContain('删除')
  })

  it('引擎自带原因优先于本地推断', () => {
    expect(requiresApproval('windows_mcp__PowerShell', {}, '需要执行脚本').reason).toBe('需要执行脚本')
  })
})

describe('工具名与参数解析', () => {
  it('mcp 三段名压成「服务 · 工具」，两段名原样保留', () => {
    // 三段名（mcp__服务__工具）丢掉前缀，只留服务与工具。
    expect(friendlyTool('mcp__cua_driver_native__get_window_state')).toBe('cua_driver_native · get_window_state')
    // 两段名（服务__工具）本身已可读，不做改写。
    expect(friendlyTool('cua_driver_native__get_window_state')).toBe('cua_driver_native__get_window_state')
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
    expect(toolSummary('windows_mcp__Click', { elementText: '提交' })).toBe('已点击「提交」')
    expect(toolSummary('windows_mcp__Type', { text: 'x'.repeat(100) }).length).toBeLessThan(40)
    expect(toolSummary('windows_mcp__Screenshot', {})).toBe('已截图')
  })
})
