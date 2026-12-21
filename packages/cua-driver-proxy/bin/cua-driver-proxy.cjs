#!/usr/bin/env node
'use strict'

/**
 * cua-driver-proxy 独立 CLI。
 *
 * 用法：
 *   cua-driver-proxy mcp [--driver <cua-driver 可执行文件>] [-- <cua-driver args...>]
 *   cua-driver-proxy direct [--driver <cua-driver 可执行文件>]
 *   cua-driver-proxy --help | --version
 *
 * 驱动解析顺序：--driver → CUA_DRIVER_PATH → AI00X_CUA_DRIVER → PATH 上的 cua-driver。
 * window-cli 数据目录（保存的脚本/清单）：AI00X_WINDOW_CLI_DIR → CUA_WINDOW_CLI_DIR →
 * DSH_HOME/window-cli → 独立运行时默认 ~/.cua/window-cli。
 */
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { spawn } = require('node:child_process')

const PKG_ROOT = path.resolve(__dirname, '..')
const VERSION = require('../package.json').version

const USAGE = `cua-driver-proxy ${VERSION}

桌面操作 MCP 代理：把上游 cua-driver 的工具目录收敛为 window_cli / window_cli_save_script /
window_vision（stdio MCP），也可作为独立 CLI 直接执行已保存的窗口脚本。

用法：
  cua-driver-proxy mcp [--driver <path>] [-- <cua-driver args...>]
      以 stdio 运行 MCP 代理（默认向 cua-driver 传 mcp）。
  cua-driver-proxy direct [--driver <path>]
      从 stdin 读取一行 JSON 请求 { command, args?, pid?, window_id?, app? }，
      用独立 Node 进程执行已保存窗口脚本，stdout 输出一行 JSON { ok, text|error }。
  cua-driver-proxy --help | --version

环境变量：
  CUA_DRIVER_PATH        cua-driver 可执行文件路径（--driver 优先）
  AI00X_CUA_DRIVER       同上（Ai00-X 兼容）
  AI00X_WINDOW_CLI_DIR   window-cli 数据目录（保存的脚本与清单）
  CUA_WINDOW_CLI_DIR     同上（独立运行；未设置时默认 ~/.cua/window-cli）
  AI00_CUA_LOCAL_ONLY=1  只暴露 window_cli（本地小模型模式）
`

function findOnPath(command) {
  const dirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean)
  const win = process.platform === 'win32'
  const exts = win
    ? (process.env.PATHEXT || '.EXE;.CMD;.BAT;.COM').split(';').map(ext => ext.trim()).filter(Boolean)
    : ['']
  for (const dir of dirs) {
    for (const ext of exts) {
      const candidate = win && !path.extname(command) ? path.join(dir, command + ext) : path.join(dir, command)
      try {
        if (fs.statSync(candidate).isFile()) return candidate
      } catch {
        // 继续搜索下一个目录。
      }
    }
  }
  return null
}

function locateDriver(raw) {
  const value = String(raw || '').trim()
  if (!value) return null
  try {
    if (fs.statSync(value).isFile()) return value
  } catch {
    // 不是现成文件路径，按 PATH 命令名解析。
  }
  return findOnPath(value)
}

function resolveDriver(explicit) {
  if (explicit) {
    const found = locateDriver(explicit)
    if (!found) throw new Error(`cua-driver not found: ${explicit}`)
    return found
  }
  for (const envName of ['CUA_DRIVER_PATH', 'AI00X_CUA_DRIVER']) {
    if (!process.env[envName]) continue
    const found = locateDriver(process.env[envName])
    if (found) return found
    throw new Error(`cua-driver not found (from ${envName}): ${process.env[envName]}`)
  }
  const onPath = locateDriver('cua-driver')
  if (onPath) return onPath
  throw new Error(
    '找不到 cua-driver 可执行文件：用 --driver <path> 或环境变量 CUA_DRIVER_PATH 指定（上游 trycua/cua 的 cua-driver 已在 PATH 时可省略）',
  )
}

function parseCommand(argv) {
  const command = argv[0]
  const rest = argv.slice(1)
  let driver = ''
  const trailing = []
  let afterSeparator = false
  for (let i = 0; i < rest.length; i += 1) {
    const token = rest[i]
    if (afterSeparator) {
      trailing.push(token)
      continue
    }
    if (token === '--') {
      afterSeparator = true
      continue
    }
    if (token === '--driver' || token === '-d') {
      const value = rest[i + 1]
      if (!value) throw new Error('--driver 缺少路径参数')
      driver = value
      i += 1
      continue
    }
    if (token.startsWith('--driver=')) {
      driver = token.slice('--driver='.length)
      if (!driver) throw new Error('--driver 缺少路径参数')
      continue
    }
    if (token === '--help' || token === '-h') {
      process.stdout.write(USAGE)
      process.exit(0)
    }
    if (token === '--version' || token === '-V') {
      process.stdout.write(VERSION + '\n')
      process.exit(0)
    }
    trailing.push(token)
  }
  return { command, driver, trailing }
}

function standaloneEnv(base) {
  const env = { ...base }
  if (!env.AI00X_WINDOW_CLI_DIR && !env.CUA_WINDOW_CLI_DIR) {
    env.CUA_WINDOW_CLI_DIR = path.join(os.homedir(), '.cua', 'window-cli')
  }
  return env
}

function runEntry(script, driverArgs, driver, base) {
  const child = spawn(process.execPath, [script, driver, ...driverArgs], {
    stdio: 'inherit',
    windowsHide: true,
    env: standaloneEnv(base),
  })
  child.on('error', error => {
    process.stderr.write(`cua-driver-proxy: ${String(error && error.message ? error.message : error)}\n`)
    process.exit(1)
  })
  child.on('exit', (code, signal) => {
    if (signal) process.exit(1)
    process.exit(code == null ? 1 : code)
  })
}

function main() {
  const argv = process.argv.slice(2)
  if (!argv.length || argv[0] === '--help' || argv[0] === '-h') {
    process.stdout.write(USAGE)
    process.exit(argv.length ? 0 : 1)
  }
  if (argv[0] === '--version' || argv[0] === '-V') {
    process.stdout.write(VERSION + '\n')
    return
  }
  let parsed
  try {
    parsed = parseCommand(argv)
  } catch (error) {
    process.stderr.write(`cua-driver-proxy: ${error.message}\n`)
    process.exit(2)
  }
  const { command, driver: explicitDriver, trailing } = parsed
  if (command !== 'mcp' && command !== 'direct') {
    process.stderr.write(`cua-driver-proxy: unknown command "${command}"\n\n${USAGE}`)
    process.exit(2)
  }
  let driver
  try {
    driver = resolveDriver(explicitDriver)
  } catch (error) {
    process.stderr.write(`cua-driver-proxy: ${error.message}\n`)
    process.exit(2)
  }
  if (command === 'mcp') {
    const driverArgs = trailing.length ? trailing : ['mcp']
    runEntry(path.join(PKG_ROOT, 'index.cjs'), driverArgs, driver, process.env)
    return
  }
  runEntry(path.join(PKG_ROOT, 'window-cli', 'direct-runner.cjs'), trailing.length ? trailing : ['mcp'], driver, process.env)
}

main()
