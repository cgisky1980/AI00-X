#!/usr/bin/env node
/**
 * CUA-RSI ↔ Ai00-X 内部库单源同步。
 *
 * 单源（source of truth）：CUA-RSI 仓库的核心执行器文件
 *   https://github.com/cgisky1980/CUA-RSI
 * 内部库（target）：client/packages/cua-driver-proxy/（@ai00-x/cua-driver-proxy）
 *
 * 只同步两边逐字节一致的核心文件；内部 package.json / bin 名称 / 发布布局差异不在此列。
 *
 * 用法：
 *   node scripts/sync-cua-rsi.mjs            # 把源同步到内部库
 *   node scripts/sync-cua-rsi.mjs --check    # 只校验是否漂移（漂移 exit 1；找不到源仓库时提示并 exit 0）
 *   选项：--source <dir> 或环境变量 CUA_RSI_DIR 指定 CUA-RSI 仓库目录（默认 <client>/../CUA-RSI）
 */
import fs from 'node:fs'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const CLIENT_ROOT = path.resolve(__dirname, '..')
const TARGET_ROOT = path.join(CLIENT_ROOT, 'packages', 'cua-driver-proxy')

/** 与 CUA-RSI 仓库保持逐字节一致的核心文件（相对目录）。 */
const CORE_FILES = [
  'index.cjs',
  'lib/visual.cjs',
  'window-cli/engine.cjs',
  'window-cli/direct-runner.cjs',
  'window-cli/lib/tree.cjs',
]

/**
 * Windows 上 client 仓库 core.autocrlf=true 会把检出文件转成 CRLF，而 CUA-RSI 源是 LF；
 * 比较时统一换行，避免「内容一致但行尾不同」被误报为漂移（写回仍用源文件字节）。
 */
function normalizeEol(bytes) {
  return Buffer.from(bytes.toString('utf8').replace(/\r\n/g, '\n'), 'utf8')
}

function parseArgs(argv) {
  const args = { check: false, source: '' }
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]
    if (token === '--check') {
      args.check = true
    } else if (token === '--source') {
      args.source = argv[i + 1] || ''
      i += 1
    } else if (token.startsWith('--source=')) {
      args.source = token.slice('--source='.length)
    }
  }
  return args
}

const args = parseArgs(process.argv.slice(2))
const sourceDir = path.resolve(args.source || process.env.CUA_RSI_DIR || path.join(CLIENT_ROOT, '..', 'CUA-RSI'))
const sourcePkgPath = path.join(sourceDir, 'package.json')

function readJson(file) {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'))
  } catch {
    return null
  }
}

const sourceMeta = readJson(sourcePkgPath)
const validSource = Boolean(sourceMeta && sourceMeta.name === 'cua-rsi')

if (!validSource || !fs.existsSync(path.join(sourceDir, 'index.cjs'))) {
  const message = `[sync-cua-rsi] CUA-RSI source repo not found at ${sourceDir} (set CUA_RSI_DIR or --source <dir>)`
  if (args.check) {
    console.log(`${message} — skip`)
    process.exit(0)
  }
  console.error(message)
  process.exit(2)
}

const changed = []
const missing = []
for (const relative of CORE_FILES) {
  const src = path.join(sourceDir, relative)
  const dst = path.join(TARGET_ROOT, relative)
  if (!fs.existsSync(src)) {
    missing.push(relative)
    continue
  }
  const srcBytes = fs.readFileSync(src)
  const dstBytes = fs.existsSync(dst) ? fs.readFileSync(dst) : null
  if (dstBytes && normalizeEol(srcBytes).equals(normalizeEol(dstBytes))) continue
  changed.push(relative)
  if (!args.check) {
    fs.mkdirSync(path.dirname(dst), { recursive: true })
    fs.writeFileSync(dst, srcBytes)
  }
}

if (missing.length) {
  console.error(`[sync-cua-rsi] source is missing core files: ${missing.join(', ')}`)
  process.exit(2)
}

// 版本对齐：内部包 version 跟随 CUA-RSI（description / 包名保持内部口径）。
const internalPkgPath = path.join(TARGET_ROOT, 'package.json')
const internalPkg = readJson(internalPkgPath)
if (!internalPkg) {
  console.error(`[sync-cua-rsi] internal package.json missing or invalid: ${internalPkgPath}`)
  process.exit(2)
}
const sourceVersion = String(sourceMeta.version || '')
const versionDrift = Boolean(sourceVersion) && internalPkg.version !== sourceVersion
if (!args.check && versionDrift) {
  internalPkg.version = sourceVersion
  fs.writeFileSync(internalPkgPath, `${JSON.stringify(internalPkg, null, 2)}\n`)
}

if (args.check) {
  const drift = [...changed]
  if (versionDrift) drift.push(`package.json.version (CUA-RSI ${sourceVersion} vs internal ${internalPkg.version})`)
  if (drift.length) {
    console.error(`[sync-cua-rsi] drift detected (${drift.length}): ${drift.join(', ')}`)
    console.error('[sync-cua-rsi] run `pnpm run sync:cua-rsi` to sync from the CUA-RSI repo')
    process.exit(1)
  }
  console.log(`[sync-cua-rsi] OK: ${CORE_FILES.length} core files match ${sourceDir} (version ${sourceVersion})`)
} else {
  const versionNote = versionDrift ? `, version → ${sourceVersion}` : ''
  console.log(
    `[sync-cua-rsi] ${CORE_FILES.length} core files: ${changed.length} updated${changed.length ? ` (${changed.join(', ')})` : ''}, ${CORE_FILES.length - changed.length} unchanged${versionNote} ← ${sourceDir}`,
  )
  // 本地若已有 target/release/dsh-plugins（desktop build 产物，dev exe 优先读它），同步后刷新镜像。
  const stagedProxy = path.join(CLIENT_ROOT, 'target', 'release', 'dsh-plugins', 'cua-driver-proxy', 'index.cjs')
  if (fs.existsSync(stagedProxy)) {
    const refresh = spawnSync(process.execPath, [path.join(__dirname, 'stage-dsh-plugins.mjs')], { stdio: 'ignore' })
    if (refresh.status === 0) {
      console.log('[sync-cua-rsi] refreshed staged plugin mirror (target/release/dsh-plugins)')
    }
  }
}
