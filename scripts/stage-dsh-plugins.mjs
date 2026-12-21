#!/usr/bin/env node
/**
 * 把随客户端分发的 dsh 插件与 CUA-RSI 执行器镜像到 <client>/target/release/dsh-plugins/。
 *
 * 解析约定（dsh_manager::bundled_plugin_dir）：release 布局读 <exe_dir>/dsh-plugins/<name>，
 * dev 布局反推 client/dsh-plugins/<name> 与 client/packages/<name>。cua-driver-proxy 已抽为
 * 独立 workspace 子包（client/packages/cua-driver-proxy），因此构建产物里需要把它摊平到
 * dsh-plugins/cua-driver-proxy，保证 exe 旁边的发布布局完整。
 *
 * 用法：node scripts/stage-dsh-plugins.mjs
 *       环境变量 AI00X_DSH_PLUGINS_STAGE_DIR 可覆盖输出目录（默认 target/release/dsh-plugins）
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const CLIENT_ROOT = path.resolve(__dirname, '..')
const DEST_ROOT = path.resolve(
  process.env.AI00X_DSH_PLUGINS_STAGE_DIR || path.join(CLIENT_ROOT, 'target', 'release', 'dsh-plugins'),
)

/** 源目录 → 发布目录名。 */
const SOURCES = [
  { name: 'ai-bridge', dir: path.join(CLIENT_ROOT, 'dsh-plugins', 'ai-bridge') },
  { name: 'browser', dir: path.join(CLIENT_ROOT, 'dsh-plugins', 'browser') },
  { name: 'tools', dir: path.join(CLIENT_ROOT, 'dsh-plugins', 'tools') },
  { name: 'cua-driver-proxy', dir: path.join(CLIENT_ROOT, 'packages', 'cua-driver-proxy') },
]

function countFiles(dir) {
  let total = 0
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) total += countFiles(full)
    else total += 1
  }
  return total
}

function shouldCopy(srcRoot, from) {
  const rel = path.relative(srcRoot, from)
  if (!rel) return true
  return !rel.split(path.sep).some(part => part === 'node_modules' || part === '.git')
}

function stagePlugin({ name, dir }) {
  if (!fs.existsSync(path.join(dir, 'package.json'))) {
    throw new Error(`plugin source missing package.json: ${dir}`)
  }
  const dest = path.join(DEST_ROOT, name)
  fs.rmSync(dest, { recursive: true, force: true })
  fs.mkdirSync(dest, { recursive: true })
  fs.cpSync(dir, dest, {
    recursive: true,
    filter: from => shouldCopy(dir, from),
  })
  const required = ['package.json', ...(name === 'cua-driver-proxy'
    ? ['index.cjs', 'window-cli/engine.cjs', 'window-cli/direct-runner.cjs']
    : [])]
  for (const relative of required) {
    if (!fs.existsSync(path.join(dest, relative))) {
      throw new Error(`staged plugin ${name} is missing ${relative}`)
    }
  }
  return countFiles(dest)
}

try {
  fs.mkdirSync(DEST_ROOT, { recursive: true })
  const staged = SOURCES.map(source => ({ name: source.name, files: stagePlugin(source) }))
  const relDest = path.relative(CLIENT_ROOT, DEST_ROOT).replace(/\\/g, '/')
  console.log(
    `[stage-dsh-plugins] staged ${staged.length} plugins -> ${relDest} (${staged.map(item => `${item.name}:${item.files}`).join(', ')})`,
  )
} catch (error) {
  console.error(`[stage-dsh-plugins] ${error && error.message ? error.message : String(error)}`)
  process.exit(1)
}
