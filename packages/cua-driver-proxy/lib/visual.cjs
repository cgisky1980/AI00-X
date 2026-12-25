'use strict'

/**
 * 视觉 sidecar 客户端：把本地视觉定位能力接入 CUA-RSI。
 *
 * 两个后端（CUA_RSI_VISUAL_BACKEND，默认 vl）：
 *   vl   DeskForge-Qwen3.5-4B Q4_K_M（默认配置，桌面 GUI grounding，输出 pyautogui 0~1 坐标）
 *        等 llama.cpp GGUF：Node 进程内直接调用 OpenAI 兼容端点（不再启动 Python sidecar）。
 *        - 桌面端：由 dsh_manager 注入 CUA_RSI_VL_GATEWAY + CUA_RSI_VL_GATEWAY_TOKEN + CUA_RSI_VL_MODEL，
 *          请求经桌面 AI 网关（/ai00-internal/llm/v1/chat/completions，model=gguf-local:<路径>）转发到
 *          Rust llama_server_manager 统一管理（自动识别同目录 mmproj*.gguf、独立视觉槽位、VRAM/idle 治理）；
 *        - 独立 CLI：未设置 CUA_RSI_VL_GATEWAY 时直连 CUA_RSI_VL_URL（默认 http://127.0.0.1:18080），
 *          若 /health 不通且配置了 llama_server + model 则按配置自动拉起 llama-server（退出时释放）。
 *        配置可写在 ~/.cua/visual/vl_config.json（CUA_RSI_VL_CONFIG 可覆盖）或用环境变量覆盖：
 *          CUA_RSI_VL_GATEWAY / CUA_RSI_VL_GATEWAY_TOKEN / CUA_RSI_VL_MODEL / CUA_RSI_VL_PROFILE /
 *          CUA_RSI_VL_SYSTEM_PROMPT / CUA_RSI_VL_URL / CUA_RSI_VL_LLAMA_SERVER / CUA_RSI_VL_MMPROJ /
 *          CUA_RSI_VL_PORT / CUA_RSI_VL_NGL / CUA_RSI_VL_CTX / CUA_RSI_VL_NP / CUA_RSI_VL_JINJA /
 *          CUA_RSI_VL_REASONING / CUA_RSI_VL_IMAGE_MIN_TOKENS / CUA_RSI_VL_IMAGE_MAX_TOKENS /
 *          CUA_RSI_VL_MMPROJ_OFFLOAD / CUA_RSI_VL_CONFIDENCE / CUA_RSI_VISUAL_THRESHOLD /
 *          CUA_RSI_VL_TIMEOUT
 *   jev  SigLIP2 + 视觉样例记忆 + OCR + 几何融合头（client/scripts/jev/vision_probe/visual_jev_runtime.py；
 *        CUA_RSI_VISUAL_BACKEND=jev 时启用，保留原 Python JSON-lines 子进程路径）
 *
 * 子进程入口命令解析（仅 jev 或显式设置 CUA_RSI_VISUAL_CMD 的旧自定义 sidecar）：
 *   1. CUA_RSI_VISUAL_CMD（完整命令字符串，支持引号；例如 "uv run ... python visual_jev_runtime.py --serve"）
 *   2. CUA_RSI_VISUAL_PYTHON + CUA_RSI_VISUAL_SCRIPT
 *   3. 仓库相邻的 client/scripts/jev/vision_probe/visual_jev_runtime.py（自动用 uv 启动）
 *
 * 环境变量透传给 Python 运行时：
 *   jev: CUA_RSI_VISUAL_VISION_DIR / CUA_RSI_VISUAL_CHECKPOINT / CUA_RSI_VISUAL_MEMORY /
 *        CUA_RSI_VISUAL_DEVICE / CUA_RSI_VISUAL_THRESHOLD
 */
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { spawn, spawnSync } = require('node:child_process')

const PKG_ROOT = path.resolve(__dirname, '..')

const VISUAL_ACTION_DESCRIPTION = [
  'Vision fallback for a window whose UIA tree is empty/unusable (Qt/QML/custom-rendered windows such as Weixin 4.x; window_cli inspect shows elements=0 or only empty Panes).',
  'Call with { pid, window_id, action, ... }. Start with action:"screenshot": the screenshot image is returned with the tool result — view it and use screenshot pixel coordinates for click x/y. When a control is unclear or needs precise localization, use action:"ground" with instruction/target_text to get center_px:[x,y], then click x/y=center_px. Re-screenshot/re-ground after actions and verify each step. If the window is minimized or hidden (first capture has no image), screenshot/ground/remember automatically bring it to front and retry once.',
  'Actions: screenshot {}; ground {instruction|target_text, candidates?, threshold?}; focus {}; click {x,y, delivery_mode?}; double_click {x,y}; right_click {x,y}; type_text {text, delivery_mode?}; press_key {key}; hotkey {keys:["ctrl","c"]} (Windows uses ctrl, not cmd); scroll {direction, amount?, x?, y?}; drag {from_x,from_y,to_x,to_y}; wait {ms};',
  'ground {instruction, target_text?, candidates?, threshold?, max_candidates?} — LOCAL visual grounding (no remote model), backend selected by CUA_RSI_VISUAL_BACKEND: (default vl) DeskForge-Qwen3.5-4B Q4_K_M via llama.cpp (desktop: local AI gateway -> Rust-managed llama-server with mmproj; standalone: direct llama-server) reads the full screenshot and outputs a pyautogui click (0~1 coordinates converted to bbox/center_px/bbox_px; optional candidates are snapped); (jev) memory+OCR+SigLIP fusion ranks candidate controls (OCR text boxes filtered+line-merged if candidates omitted; candidates > max_candidates default 8 narrowed by target-text relevance) with confidence/needs_teacher. candidates items: {bbox:[x0,y0,x1,y1] normalized | box_px:[x0,y0,x1,y1], text?, source?} — pass UIA element bounds (source:"uia") or OCR text boxes (source:"ocr"); each returned candidate echoes source (uia/ocr/ocr_auto/provided) so UIA candidates can be told apart from OCR boxes. Use when UIA lacks the target; for jev, if needs_teacher is true, take over (vision model clicks, or ask user) and then teach via remember.',
  'remember {target_text, instruction?, bbox? (normalized x0,y0,x1,y1) | box_px? | x,y[,width,height], source?} — store a verified target crop as a visual exemplar for target_text so the local visual JEV recognizes it next time (no script saved, no retrain).',
  'Visual memory management (jev backend only; vl keeps no exemplar memory). Memory entries are scoped by optional app/window (empty = global exemplar usable by any app/window; entries with scope only match the same app/window). Entries expire when last_verified_at is older than TTL (default 30 days, CUA_RSI_VISUAL_MEMORY_TTL_DAYS); stale entries are ignored by ground and removed by prune/remember. list {filter?, limit?, app?, window?, stale?} — list stored targets with scope, exemplar counts, sources, last_verified_at, uses, stale; forget {target_text|key|app|window|all:true} — remove matching entries; prune {ttl_days?, max_per_name?, max_exemplars?, dry_run?} — evict stale/overflow entries (auto-run on remember); export {path} — write a copy of memory.npz; import {path, mode?:"merge"|"replace"} — import exemplars (merge dedupes by crop vector within the same key+scope).',
  'Background delivery is the default; if the driver returns background_unavailable or a verified no-op, retry the same action once with delivery_mode:"foreground". Mutating actions auto-raise the target window first to avoid clicks landing on an overlapping window. Never save a vision flow as a window_cli script.',
].join('\n')

function windowVisionTool() {
  return {
    name: 'window_vision',
    description: VISUAL_ACTION_DESCRIPTION,
    inputSchema: {
      type: 'object',
      properties: {
        pid: { type: 'integer' },
        window_id: { type: 'integer' },
        action: {
          type: 'string',
          enum: ['screenshot', 'focus', 'click', 'double_click', 'right_click', 'type_text', 'press_key',
            'hotkey', 'scroll', 'drag', 'wait', 'ground', 'remember', 'list', 'forget', 'prune', 'export', 'import'],
        },
        x: { type: 'number' },
        y: { type: 'number' },
        from_x: { type: 'number' },
        from_y: { type: 'number' },
        to_x: { type: 'number' },
        to_y: { type: 'number' },
        text: { type: 'string' },
        instruction: { type: 'string' },
        target_text: { type: 'string' },
        candidates: { type: 'array', items: { type: 'object', additionalProperties: true } },
        bbox: { type: 'array', items: { type: 'number' } },
        box_px: { type: 'array', items: { type: 'number' } },
        threshold: { type: 'number' },
        max_candidates: { type: 'integer' },
        width: { type: 'number' },
        height: { type: 'number' },
        source: { type: 'string' },
        path: { type: 'string' },
        mode: { type: 'string', enum: ['merge', 'replace'] },
        all: { type: 'boolean' },
        filter: { type: 'string' },
        limit: { type: 'integer' },
        key: { type: 'string' },
        app: { type: 'string' },
        window: { type: 'string' },
        ttl_days: { type: 'number' },
        max_per_name: { type: 'integer' },
        max_exemplars: { type: 'integer' },
        dry_run: { type: 'boolean' },
        stale: { type: 'boolean' },
        key: { type: 'string' },
        keys: { type: 'array', items: { type: 'string' } },
        direction: { type: 'string' },
        amount: { type: 'number' },
        delivery_mode: { type: 'string', enum: ['background', 'foreground'] },
        ms: { type: 'integer' },
      },
      required: ['action'],
    },
  }
}

/** 归一化视觉动作按键：拆开 "Ctrl+A" 这类连写；Windows 下把模型常写的 cmd/meta 统一成 ctrl。 */
function normalizeVisionKeys(rawKeys) {
  const out = []
  for (const item of rawKeys) {
    for (const piece of String(item ?? '').split('+').map(value => value.trim()).filter(Boolean)) {
      const lower = piece.toLowerCase()
      if (process.platform === 'win32' && ['cmd', 'command', 'meta', 'win', 'super'].includes(lower)) out.push('ctrl')
      else out.push(piece)
    }
  }
  return out
}

function splitCommand(line) {
  const out = []
  const re = /"([^"]*)"|'([^']*)'|([^\s]+)/g
  let m
  while ((m = re.exec(String(line || ''))) !== null) {
    out.push(m[1] !== undefined ? m[1] : (m[2] !== undefined ? m[2] : m[3]))
  }
  return out
}

function findOnPath(command, env) {
  const dirs = String(env.PATH || env.Path || '').split(path.delimiter).filter(Boolean)
  const win = process.platform === 'win32'
  const exts = win ? (env.PATHEXT || '.EXE;.CMD;.BAT;.COM').split(';').map(ext => ext.trim()).filter(Boolean) : ['']
  for (const dir of dirs) {
    for (const ext of exts) {
      const candidate = win && !path.extname(command) ? path.join(dir, command + ext) : path.join(dir, command)
      try {
        if (fs.statSync(candidate).isFile()) return candidate
      } catch {
        // 继续查找。
      }
    }
  }
  return null
}

function visualBackend(env = process.env) {
  return String(env.CUA_RSI_VISUAL_BACKEND || 'vl').trim().toLowerCase() === 'jev' ? 'jev' : 'vl'
}

function useInProcessVl(env = process.env) {
  const customCmd = env.CUA_RSI_VISUAL_CMD && String(env.CUA_RSI_VISUAL_CMD).trim()
  return visualBackend(env) === 'vl' && !customCmd
}

function resolveVisualCommand(env = process.env) {
  if (env.CUA_RSI_VISUAL_CMD && String(env.CUA_RSI_VISUAL_CMD).trim()) {
    const argv = splitCommand(env.CUA_RSI_VISUAL_CMD)
    if (argv.length) return argv
  }
  const backend = visualBackend(env)
  if (backend === 'vl') {
    throw new Error('visual vl backend runs in-process (Node direct OpenAI-compatible call); no subprocess command')
  }
  const defaultScript = path.resolve(PKG_ROOT, '..', 'client', 'scripts', 'jev', 'vision_probe', 'visual_jev_runtime.py')
  const scriptEnv = env.CUA_RSI_VISUAL_SCRIPT
  const script = scriptEnv ? path.resolve(scriptEnv) : defaultScript
  if (!fs.existsSync(script)) {
    throw new Error(
      `visual ${backend} runtime not found at ${script}; set CUA_RSI_VISUAL_CMD (e.g. "python /path/to/${path.basename(script)} --serve") or CUA_RSI_VISUAL_SCRIPT`,
    )
  }
  if (env.CUA_RSI_VISUAL_PYTHON) return [env.CUA_RSI_VISUAL_PYTHON, script, '--serve']
  const uv = findOnPath('uv', env)
  if (uv) {
    return uvRunArgs(uv, script, uvDepsCached(uv, env))
  }
  const py = findOnPath(process.platform === 'win32' ? 'python' : 'python3', env) || (process.platform === 'win32' ? 'python' : 'python3')
  return [py, script, '--serve']
}

const UV_VISUAL_DEPS = ['torch', 'torchvision', 'transformers', 'safetensors', 'pillow', 'numpy', 'rapidocr-onnxruntime']
const UV_OFFLINE_PROBE_TTL_MS = 10 * 60 * 1000
let uvOfflineCache = null

function uvRunArgs(uv, script, offline) {
  return [
    uv, 'run', '--no-project',
    ...(offline ? ['--offline'] : []),
    ...UV_VISUAL_DEPS.flatMap(dep => ['--with', dep]),
    '--default-index', 'https://pypi.org/simple',
    '--index', 'https://download.pytorch.org/whl/cu128',
    'python', script, '--serve',
  ]
}

/**
 * 依赖已缓存时优先 `uv run --offline`：避免每次启动都访问 pypi/download.pytorch.org
 * （网络抖动/TLS 失败会让 JEV 运行时直接启动失败）；探测失败则回退在线解析。
 */
function uvDepsCached(uv, env) {
  if (uvOfflineCache && uvOfflineCache.uv === uv && Date.now() - uvOfflineCache.at < UV_OFFLINE_PROBE_TTL_MS) {
    return uvOfflineCache.cached
  }
  let cached = false
  try {
    const probe = spawnSync(uv, [
      'run', '--offline', '--no-project',
      ...UV_VISUAL_DEPS.flatMap(dep => ['--with', dep]),
      '--default-index', 'https://pypi.org/simple',
      '--index', 'https://download.pytorch.org/whl/cu128',
      'python', '-c', 'import torch, torchvision, transformers, safetensors, PIL, numpy, rapidocr_onnxruntime',
    ], { env, timeout: 30000, stdio: 'ignore', windowsHide: true })
    cached = probe.status === 0
  } catch {
    cached = false
  }
  uvOfflineCache = { uv, at: Date.now(), cached }
  return cached
}

// ---------------------------------------------------------------------------
// VL 后端：Node 直连 OpenAI 兼容端点（网关或 llama-server）
// ---------------------------------------------------------------------------

let vlChild = null

function asBool(value, fallback = false) {
  if (value === undefined || value === null || value === '') return fallback
  if (typeof value === 'boolean') return value
  return ['1', 'true', 'yes', 'on'].includes(String(value).trim().toLowerCase())
}

function asNumber(value, fallback) {
  if (value === undefined || value === null || value === '') return fallback
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : fallback
}

function pick(envValue, cfgValue, fallback = '') {
  const fromEnv = envValue === undefined || envValue === null ? '' : String(envValue).trim()
  if (fromEnv) return fromEnv
  if (cfgValue !== undefined && cfgValue !== null && cfgValue !== '') return cfgValue
  return fallback
}

function readJsonFile(file) {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'))
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

function findSiblingMmproj(modelPath) {
  if (!modelPath) return ''
  try {
    const dir = path.dirname(modelPath)
    const names = fs.readdirSync(dir).filter(name => /^mmproj.*\.gguf$/i.test(name)).sort()
    const preferred = names.find(name => /f16|bf16/i.test(name)) || names[0]
    return preferred ? path.join(dir, preferred) : ''
  } catch {
    return ''
  }
}

function discoverLlamaServer() {
  const exeName = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  const root = path.resolve(PKG_ROOT, '..', 'client', 'target', 'release', 'runtime', 'llama')
  try {
    const hits = fs.readdirSync(root, { withFileTypes: true })
      .filter(entry => entry.isDirectory())
      .map(entry => entry.name)
      .map(name => ({ name, exe: path.join(root, name, exeName), cuda: /cuda/i.test(name) }))
      .filter(item => fs.existsSync(item.exe))
    hits.sort((a, b) => (Number(b.cuda) - Number(a.cuda)) || b.name.localeCompare(a.name))
    return hits.length ? hits[0].exe : ''
  } catch {
    return ''
  }
}

function normalizeGateway(raw) {
  let value = String(raw || '').trim().replace(/\/+$/, '')
  if (!value) return ''
  if (/\/chat\/completions$/i.test(value)) return value
  if (/\/v1$/i.test(value)) return `${value}/chat/completions`
  return `${value}/chat/completions`
}

function directBaseOf(raw) {
  const value = String(raw || '').trim().replace(/\/+$/, '') || 'http://127.0.0.1:18080'
  return value
    .replace(/\/v1\/chat\/completions$/i, '')
    .replace(/\/chat\/completions$/i, '')
    .replace(/\/v1$/i, '')
}

function resolveVlConfig(env = process.env) {
  const configPath = path.resolve(String(env.CUA_RSI_VL_CONFIG || '').trim() || path.join(os.homedir(), '.cua', 'visual', 'vl_config.json'))
  const exists = fs.existsSync(configPath)
  const cfg = exists ? readJsonFile(configPath) : {}
  const gateway = normalizeGateway(pick(env.CUA_RSI_VL_GATEWAY, cfg.gateway, ''))
  const gatewayToken = String(
    pick(env.CUA_RSI_VL_GATEWAY_TOKEN, cfg.gateway_token, '') || env.AI00_S_INTERNAL_TOKEN || '',
  ).trim()
  const rawModel = String(pick(env.CUA_RSI_VL_MODEL, cfg.model, '')).trim()
  let modelPath = rawModel.replace(/^gguf-local:/i, '')
  if (modelPath && !path.isAbsolute(modelPath)) {
    const absolute = path.resolve(modelPath)
    if (fs.existsSync(absolute)) modelPath = absolute
  }
  const explicitSystemPrompt = String(pick(env.CUA_RSI_VL_SYSTEM_PROMPT, cfg.system_prompt, '')).trim()
  const profileSetting = String(pick(env.CUA_RSI_VL_PROFILE, cfg.profile, 'auto')).trim().toLowerCase()
  let profile = profileSetting
  if (profile !== 'deskforge' && profile !== 'generic') {
    const promptReady = explicitSystemPrompt && fs.existsSync(explicitSystemPrompt)
    profile = /deskforge/i.test(modelPath) || promptReady ? 'deskforge' : 'generic'
  }
  let systemPromptPath = explicitSystemPrompt
  if (!systemPromptPath && profile === 'deskforge' && modelPath) {
    const sibling = path.join(path.dirname(modelPath), 'system_prompt.txt')
    if (fs.existsSync(sibling)) systemPromptPath = sibling
  }
  const baseUrl = String(pick(env.CUA_RSI_VL_URL, cfg.url, 'http://127.0.0.1:18080')).trim()
  const directBase = directBaseOf(baseUrl)
  const portMatch = /:(\d+)(?:\/|$)/.exec(directBase)
  const port = asNumber(pick(env.CUA_RSI_VL_PORT, cfg.port, 0), 0) || (portMatch ? Number(portMatch[1]) : 18080)
  const llamaServer = String(
    pick(env.CUA_RSI_VL_LLAMA_SERVER, cfg.llama_server, '') || discoverLlamaServer(),
  ).trim()
  const mmproj = String(
    pick(env.CUA_RSI_VL_MMPROJ, cfg.mmproj, '') || findSiblingMmproj(modelPath),
  ).trim()
  return {
    configPath: exists ? configPath : '',
    gateway,
    gatewayToken,
    baseUrl,
    directBase,
    directEndpoint: `${directBase}/v1/chat/completions`,
    healthUrl: `${directBase}/health`,
    port,
    llamaServer,
    modelPath,
    modelName: path.basename(modelPath || 'qwen3.5'),
    mmproj,
    profile,
    systemPromptPath,
    ngl: asNumber(pick(env.CUA_RSI_VL_NGL, cfg.ngl, 99), 99),
    ctx: asNumber(pick(env.CUA_RSI_VL_CTX, cfg.ctx, 4096), 4096),
    np: asNumber(pick(env.CUA_RSI_VL_NP, cfg.np, 1), 1),
    jinja: asBool(pick(env.CUA_RSI_VL_JINJA, cfg.jinja, true), true),
    reasoning: String(pick(env.CUA_RSI_VL_REASONING, cfg.reasoning, '')).trim(),
    imageMin: asNumber(pick(env.CUA_RSI_VL_IMAGE_MIN_TOKENS, cfg.image_min_tokens, 64), 64),
    imageMax: asNumber(pick(env.CUA_RSI_VL_IMAGE_MAX_TOKENS, cfg.image_max_tokens, 2048), 2048),
    mmprojOffload: asBool(pick(env.CUA_RSI_VL_MMPROJ_OFFLOAD, cfg.mmproj_offload, true), true),
    extraArgs: Array.isArray(cfg.extra_args) ? cfg.extra_args.map(item => String(item)) : [],
    confidence: asNumber(pick(env.CUA_RSI_VL_CONFIDENCE, cfg.confidence, 0.8), 0.8),
    threshold: asNumber(pick(env.CUA_RSI_VISUAL_THRESHOLD, cfg.threshold, 0.6), 0.6),
    requestTimeout: asNumber(pick(env.CUA_RSI_VL_TIMEOUT, cfg.request_timeout, 180), 180),
  }
}

function vlServerArgs(cfg) {
  const argv = ['-m', cfg.modelPath]
  if (cfg.mmproj) argv.push('--mmproj', cfg.mmproj)
  argv.push('-ngl', String(cfg.ngl), '-c', String(cfg.ctx))
  if (cfg.np > 0) argv.push('-np', String(cfg.np))
  if (cfg.jinja) argv.push('--jinja')
  if (cfg.reasoning) argv.push('--reasoning', cfg.reasoning)
  if (cfg.imageMin > 0) argv.push('--image-min-tokens', String(cfg.imageMin))
  if (cfg.imageMax > 0) argv.push('--image-max-tokens', String(cfg.imageMax))
  if (cfg.mmprojOffload) argv.push('--mmproj-offload')
  argv.push('--host', '127.0.0.1', '--port', String(cfg.port))
  argv.push(...cfg.extraArgs)
  return argv
}

function shutdownVlChild() {
  const proc = vlChild
  vlChild = null
  if (proc && proc.exitCode == null) {
    try {
      proc.kill()
    } catch {
      // ignore
    }
  }
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 2000) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    return await fetch(url, { ...options, signal: controller.signal })
  } finally {
    clearTimeout(timer)
  }
}

async function directHealth(cfg) {
  try {
    const res = await fetchWithTimeout(cfg.healthUrl, { method: 'GET' }, 2000)
    return res.ok
  } catch {
    return false
  }
}

async function gatewayHealth(cfg) {
  try {
    const origin = new URL(cfg.gateway).origin
    await fetchWithTimeout(origin, { method: 'GET' }, 2000)
    return true
  } catch {
    return false
  }
}

function waitVlHealth(cfg, timeoutSec, proc) {
  return new Promise((resolve, reject) => {
    const started = Date.now()
    const tick = async () => {
      if (proc && proc.exitCode !== null) {
        reject(new Error(`VL 后端 llama-server 启动后退出，exit=${proc.exitCode}`))
        return
      }
      if (await directHealth(cfg)) {
        resolve()
        return
      }
      if (Date.now() - started >= timeoutSec * 1000) {
        reject(new Error(`VL 后端 llama-server 在 ${timeoutSec}s 内未就绪：${cfg.baseUrl}`))
        return
      }
      setTimeout(tick, 500)
    }
    tick()
  })
}

async function ensureVlServer(cfg) {
  if (await directHealth(cfg)) return
  if (vlChild && vlChild.exitCode == null) {
    await waitVlHealth(cfg, 180, vlChild)
    return
  }
  if (!cfg.llamaServer || !cfg.modelPath) {
    throw new Error(
      `VL 后端不可用：${cfg.healthUrl} 不通，且未解析出 llama_server / model（配置 ${cfg.configPath || '默认'} 或 CUA_RSI_VL_* 环境变量）`,
    )
  }
  if (!fs.existsSync(cfg.llamaServer)) throw new Error(`VL 后端 llama-server 不存在：${cfg.llamaServer}`)
  if (!fs.existsSync(cfg.modelPath)) throw new Error(`VL 后端模型文件不存在：${cfg.modelPath}`)
  if (cfg.mmproj && !fs.existsSync(cfg.mmproj)) throw new Error(`VL 后端 mmproj 文件不存在：${cfg.mmproj}`)
  const argv = vlServerArgs(cfg)
  const proc = spawn(cfg.llamaServer, argv, { stdio: 'ignore', windowsHide: true })
  vlChild = proc
  proc.on('error', () => {
    if (vlChild === proc) vlChild = null
  })
  proc.on('exit', () => {
    if (vlChild === proc) vlChild = null
  })
  await waitVlHealth(cfg, 180, proc)
}

function imageInfo(buffer) {
  if (buffer.length >= 24 && buffer.readUInt32BE(0) === 0x89504e47) {
    return { width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20), mime: 'image/png' }
  }
  if (buffer.length >= 4 && buffer[0] === 0xff && buffer[1] === 0xd8) {
    let offset = 2
    while (offset + 9 < buffer.length) {
      if (buffer[offset] !== 0xff) {
        offset += 1
        continue
      }
      const marker = buffer[offset + 1]
      if (marker === 0xd8 || marker === 0xd9 || (marker >= 0xd0 && marker <= 0xd7)) {
        offset += 2
        continue
      }
      const length = buffer.readUInt16BE(offset + 2)
      if (length < 2) break
      const isSof = (marker >= 0xc0 && marker <= 0xc3)
        || (marker >= 0xc5 && marker <= 0xc7)
        || (marker >= 0xc9 && marker <= 0xcb)
        || (marker >= 0xcd && marker <= 0xcf)
      if (isSof) {
        return { width: buffer.readUInt16BE(offset + 7), height: buffer.readUInt16BE(offset + 5), mime: 'image/jpeg' }
      }
      offset += 2 + length
    }
  }
  if (buffer.length >= 10 && buffer.toString('ascii', 0, 3) === 'GIF') {
    return { width: buffer.readUInt16LE(6), height: buffer.readUInt16LE(8), mime: 'image/gif' }
  }
  if (buffer.length >= 30 && buffer.toString('ascii', 0, 4) === 'RIFF' && buffer.toString('ascii', 8, 12) === 'WEBP') {
    if (buffer.toString('ascii', 12, 16) === 'VP8X') {
      return { width: 1 + buffer.readUIntLE(24, 3), height: 1 + buffer.readUIntLE(27, 3), mime: 'image/webp' }
    }
  }
  return { width: 0, height: 0, mime: 'image/png' }
}

function decodeReqImage(req) {
  let data
  if (req.image_path) {
    data = fs.readFileSync(String(req.image_path))
  } else {
    let raw = req.image_base64
    if (!raw) throw new Error('需要 image_path 或 image_base64')
    if (typeof raw !== 'string') throw new Error('image_base64 必须是字符串')
    if (raw.startsWith('data:')) raw = raw.slice(raw.indexOf(',') + 1)
    data = Buffer.from(raw, 'base64')
  }
  const info = imageInfo(data)
  if (!info.width || !info.height) {
    throw new Error('无法解析截图尺寸（仅支持 PNG/JPEG/GIF/WebP 图片）')
  }
  return { data, ...info }
}

function clamp01(value) {
  return Math.min(Math.max(value, 0), 1)
}

function roundTo(value, digits) {
  const factor = 10 ** digits
  return Math.round(value * factor) / factor
}

function iouOf(a, b) {
  const ix0 = Math.max(a[0], b[0])
  const iy0 = Math.max(a[1], b[1])
  const ix1 = Math.min(a[2], b[2])
  const iy1 = Math.min(a[3], b[3])
  if (ix1 <= ix0 || iy1 <= iy0) return 0
  const inter = (ix1 - ix0) * (iy1 - iy0)
  const areaA = Math.max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
  const areaB = Math.max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
  return inter / Math.max(1e-9, areaA + areaB - inter)
}

function parseBoxOrPoint(resp) {
  const nums = []
  const re = /(?<![A-Za-z0-9_])\d+(?:\.\d+)?/g
  let match
  while ((match = re.exec(resp)) !== null) nums.push(Number(match[0]))
  if (nums.length < 2) return { bbox: null, mode: 'unparsed' }
  const scale = Math.max(...nums.slice(0, 4)) <= 1.5 ? 1 : 1000
  if (nums.length >= 4) {
    const [rx1, ry1, rx2, ry2] = nums.slice(0, 4).map(value => value / scale)
    if (rx2 <= rx1 && ry2 <= ry1 && Math.abs(rx2 - rx1) < 1e-6 && Math.abs(ry2 - ry1) < 1e-6) {
      const px = clamp01(rx1)
      const py = clamp01(ry1)
      return {
        bbox: [Math.max(0, px - 0.01), Math.max(0, py - 0.01), Math.min(1, px + 0.01), Math.min(1, py + 0.01)],
        mode: 'point',
      }
    }
    const x1 = clamp01(Math.min(rx1, rx2))
    const y1 = clamp01(Math.min(ry1, ry2))
    const x2 = clamp01(Math.max(rx1, rx2))
    const y2 = clamp01(Math.max(ry1, ry2))
    if (x2 - x1 < 1e-4 || y2 - y1 < 1e-4) return { bbox: null, mode: 'degenerate' }
    return { bbox: [x1, y1, x2, y2], mode: 'bbox' }
  }
  const px = clamp01(nums[0] / scale)
  const py = clamp01(nums[1] / scale)
  return {
    bbox: [Math.max(0, px - 0.01), Math.max(0, py - 0.01), Math.min(1, px + 0.01), Math.min(1, py + 0.01)],
    mode: 'point',
  }
}

function parseDeskforge(resp) {
  const mx = /(?<![A-Za-z0-9_])x\s*=\s*(-?\d+(?:\.\d+)?)/i.exec(resp)
  const my = /(?<![A-Za-z0-9_])y\s*=\s*(-?\d+(?:\.\d+)?)/i.exec(resp)
  if (mx && my) {
    let x = Number(mx[1])
    let y = Number(my[1])
    if (Math.max(Math.abs(x), Math.abs(y)) > 1.5) {
      x /= 1000
      y /= 1000
    }
    x = clamp01(x)
    y = clamp01(y)
    const act = /^\s*(?:pyautogui|computer)\.(\w+)/.exec(resp)
    return {
      bbox: [Math.max(0, x - 0.01), Math.max(0, y - 0.01), Math.min(1, x + 0.01), Math.min(1, y + 0.01)],
      mode: act ? `deskforge:${act[1]}` : 'deskforge',
    }
  }
  return parseBoxOrPoint(resp)
}

function targetTextOf(req) {
  let raw
  if (req.target_text) {
    raw = String(req.target_text)
  } else {
    const instruction = String(req.instruction || '')
    const match = /「(.+?)」/.exec(instruction)
    raw = match ? match[1] : instruction
  }
  raw = raw.trim()
  return { targetText: raw, targetKey: raw.toLowerCase().replace(/_/g, ' ') }
}

function parseCandidateList(req, W, H) {
  const out = []
  for (const item of Array.isArray(req.candidates) ? req.candidates : []) {
    let bbox
    let text = ''
    let source = ''
    if (Array.isArray(item) && item.length === 4) {
      bbox = item.map(Number)
    } else if (item && typeof item === 'object') {
      if (Array.isArray(item.box_px) && item.box_px.length === 4) {
        const [x0, y0, x1, y1] = item.box_px.map(Number)
        bbox = [x0 / W, y0 / H, x1 / W, y1 / H]
        text = String(item.text || '')
      } else if (Array.isArray(item.bbox) && item.bbox.length === 4) {
        bbox = item.bbox.map(Number)
        text = String(item.text || '')
      } else {
        continue
      }
      // 候选来源（如 uia / ocr / ocr_auto）：原样透传给教师，区分 UIA 控件 bounds 与 OCR 文本框。
      source = String(item.source || item.kind || '').trim().slice(0, 24)
    } else {
      continue
    }
    if (!bbox.every(Number.isFinite)) continue
    if (bbox[2] > bbox[0] && bbox[3] > bbox[1]) {
      out.push({ bbox: bbox.map(value => clamp01(value)), text, source })
    }
  }
  return out
}

function contentToText(content) {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    return content.map(item => (typeof item === 'string' ? item : (item && typeof item.text === 'string' ? item.text : ''))).join('')
  }
  return ''
}

function extractChatContent(raw) {
  const text = String(raw || '').trim()
  if (!text) return ''
  let parsed = null
  if (text.startsWith('{')) {
    try {
      parsed = JSON.parse(text)
    } catch {
      parsed = null
    }
    if (parsed && typeof parsed === 'object') {
      if (parsed.error) {
        const detail = typeof parsed.error === 'string' ? parsed.error : (parsed.error.message || JSON.stringify(parsed.error))
        throw new Error(detail)
      }
      const choice = (parsed.choices || [])[0] || {}
      if (choice.message) return contentToText(choice.message.content)
      if (choice.delta) return contentToText(choice.delta.content)
      return ''
    }
  }
  let out = ''
  let sawData = false
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed.startsWith('data:')) continue
    const data = trimmed.slice(5).trim()
    if (!data) continue
    sawData = true
    if (data === '[DONE]') continue
    let obj
    try {
      obj = JSON.parse(data)
    } catch {
      continue
    }
    if (obj && obj.error) {
      const detail = typeof obj.error === 'string' ? obj.error : (obj.error.message || JSON.stringify(obj.error))
      throw new Error(detail)
    }
    const choice = (obj && obj.choices && obj.choices[0]) || {}
    const delta = choice.delta || {}
    if (delta.content !== undefined && delta.content !== null) {
      out += contentToText(delta.content)
    } else if (choice.message && choice.message.content !== undefined && choice.message.content !== null) {
      out += contentToText(choice.message.content)
    }
  }
  if (sawData) return out
  return text
}

function loadDeskforgeSystemPrompt(cfg) {
  const promptPath = cfg.systemPromptPath
  if (!promptPath || !fs.existsSync(promptPath)) {
    throw new Error(`DeskForge profile 需要 system_prompt.txt（当前：${promptPath || '未指定'}）`)
  }
  return fs.readFileSync(promptPath, 'utf8').trim()
}

async function vlChat(cfg, { prompt, image, maxTokens, systemPrompt = '', disableThinking = true }) {
  let endpoint
  const headers = { 'Content-Type': 'application/json' }
  let modelName
  if (cfg.gateway) {
    if (!cfg.modelPath) {
      throw new Error('VL 网关模式需要视觉模型路径（CUA_RSI_VL_MODEL 或 ~/.cua/visual/vl_config.json 的 model）')
    }
    endpoint = cfg.gateway
    if (cfg.gatewayToken) headers['X-Ai00-Internal-Token'] = cfg.gatewayToken
    modelName = `gguf-local:${cfg.modelPath}`
  } else {
    await ensureVlServer(cfg)
    endpoint = cfg.directEndpoint
    modelName = cfg.modelName || 'qwen3.5'
  }
  const messages = []
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt })
  messages.push({
    role: 'user',
    content: [
      { type: 'image_url', image_url: { url: `data:${image.mime};base64,${image.data.toString('base64')}` } },
      { type: 'text', text: prompt },
    ],
  })
  const payload = {
    model: modelName,
    temperature: 0,
    max_tokens: maxTokens,
    stream: false,
    messages,
  }
  if (disableThinking) payload.chat_template_kwargs = { enable_thinking: false }
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), cfg.requestTimeout * 1000)
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
      signal: controller.signal,
    })
    const raw = await res.text()
    if (!res.ok) throw new Error(`VL 后端 HTTP ${res.status}: ${raw.slice(0, 300)}`)
    return extractChatContent(raw).trim()
  } catch (error) {
    if (error && error.name === 'AbortError') {
      throw new Error(`VL 请求超时（${Math.round(cfg.requestTimeout)}s）`)
    }
    throw error
  } finally {
    clearTimeout(timer)
  }
}

async function vlStatus({ env = process.env } = {}) {
  const cfg = resolveVlConfig(env)
  const healthy = cfg.gateway ? await gatewayHealth(cfg) : await directHealth(cfg)
  return {
    ok: true,
    action: 'status',
    backend: 'vl',
    model: {
      backend: 'llama.cpp llama-server',
      url: cfg.gateway || cfg.baseUrl,
      model: cfg.modelPath,
      mmproj: cfg.mmproj,
      profile: cfg.profile,
      managed: Boolean(vlChild && vlChild.exitCode == null),
      config: cfg.configPath,
      gateway: cfg.gateway || '',
    },
    server_healthy: healthy,
    device: 'llama-server',
    memory_exemplars: 0,
    memory_names: 0,
    memory_path: '',
    ocr_enabled: false,
    default_threshold: cfg.threshold,
    parse_confidence: cfg.confidence,
    profile: cfg.profile,
    system_prompt: cfg.systemPromptPath || '',
    llama_args: cfg.gateway || !(cfg.llamaServer && cfg.modelPath) ? [] : vlServerArgs(cfg),
  }
}

async function vlGround(payload, { env = process.env } = {}) {
  const cfg = resolveVlConfig(env)
  const req = payload || {}
  const image = decodeReqImage(req)
  const W = image.width
  const H = image.height
  const instruction = String(req.instruction || '')
  const { targetText, targetKey } = targetTextOf(req)
  if (!targetText && !instruction) throw new Error('ground 需要 instruction 或 target_text')
  let prompt
  let maxTokens
  let systemPrompt = ''
  let disableThinking = true
  if (cfg.profile === 'deskforge') {
    systemPrompt = loadDeskforgeSystemPrompt(cfg)
    const task = instruction || `点击「${targetText}」`
    prompt = `Task: ${task}\n\nActions already taken:\n(none -- this is the first step)\n\nNext action:`
    maxTokens = 128
    // 服务端不再全局 --reasoning off（同模型兼作助手对话时可开思考）；
    // grounding 按请求关思考，直出 pyautogui 动作并保持低延迟。
    disableThinking = true
  } else {
    const instr = instruction && targetText && !instruction.includes(targetText)
      ? `${instruction}（目标控件：${targetText}）`
      : (instruction || `点击「${targetText}」`)
    prompt = `用户指令：${instr}\n请在截图中找到用户指令要操作的控件，输出该控件的边界框 [x1,y1,x2,y2]，x1,y1,x2,y2 为 0 到 1000 的整数（左上为原点，x 向右，y 向下）。只输出坐标，不要输出其他内容。`
    maxTokens = 64
  }
  const started = Date.now()
  const resp = await vlChat(cfg, { prompt, image, maxTokens, systemPrompt, disableThinking })
  const elapsedMs = Date.now() - started
  const parsedResult = cfg.profile === 'deskforge' ? parseDeskforge(resp) : parseBoxOrPoint(resp)
  const vlBbox = parsedResult.bbox
  const parseMode = parsedResult.mode
  if (!vlBbox) throw new Error(`VL 未返回可解析坐标（${parseMode}）: ${resp.slice(0, 120)}`)
  const candidates = parseCandidateList(req, W, H)
  let selected = -1
  let bbox = vlBbox
  let snapMode = 'vl_direct'
  let indexed = candidates.map((candidate, idx) => ({ candidate, idx }))
  if (candidates.length) {
    const vcx = (vlBbox[0] + vlBbox[2]) / 2
    const vcy = (vlBbox[1] + vlBbox[3]) / 2
    let bestI = -1
    let bestIou = 0
    for (let idx = 0; idx < candidates.length; idx++) {
      const bb = candidates[idx].bbox
      if (bb[0] <= vcx && vcx <= bb[2] && bb[1] <= vcy && vcy <= bb[3]) {
        bestI = idx
        bestIou = 1
        break
      }
      const iou = iouOf(vlBbox, bb)
      if (iou > bestIou) {
        bestI = idx
        bestIou = iou
      }
    }
    if (bestI >= 0 && bestIou > 0) {
      selected = bestI
      bbox = candidates[bestI].bbox
      snapMode = 'vl_direct+snap'
    }
    if (selected < 0) {
      indexed = indexed.slice().sort((a, b) => iouOf(vlBbox, b.candidate.bbox) - iouOf(vlBbox, a.candidate.bbox)).slice(0, 8)
    }
  }
  const outCands = indexed.slice(0, 8).map(({ candidate, idx }) => {
    const [x0, y0, x1, y1] = candidate.bbox
    return {
      index: idx,
      bbox: candidate.bbox.map(value => roundTo(value, 5)),
      center_px: [roundTo(((x0 + x1) / 2) * W, 1), roundTo(((y0 + y1) / 2) * H, 1)],
      bbox_px: [roundTo(x0 * W, 1), roundTo(y0 * H, 1), roundTo(x1 * W, 1), roundTo(y1 * H, 1)],
      prob: idx === selected ? cfg.confidence : 0.0,
      ocr_text: candidate.text.slice(0, 160),
      ...(candidate.source ? { source: candidate.source } : {}),
      evidence: { source: 'vl' },
    }
  })
  const [x0, y0, x1, y1] = bbox
  const centerPx = [roundTo(((x0 + x1) / 2) * W, 1), roundTo(((y0 + y1) / 2) * H, 1)]
  const threshold = Number.isFinite(Number(req.threshold)) && req.threshold !== undefined && req.threshold !== null
    ? Number(req.threshold)
    : cfg.threshold
  const vlBboxRounded = vlBbox.map(value => roundTo(value, 5))
  return {
    ok: true,
    action: 'ground',
    backend: 'vl',
    profile: cfg.profile,
    target_text: targetText || instruction,
    target_key: targetKey,
    selected,
    bbox: bbox.map(value => roundTo(value, 5)),
    center_px: centerPx,
    bbox_px: [roundTo(x0 * W, 1), roundTo(y0 * H, 1), roundTo(x1 * W, 1), roundTo(y1 * H, 1)],
    confidence: roundTo(cfg.confidence, 4),
    margin: 0.0,
    threshold,
    needs_teacher: cfg.confidence < threshold,
    image_size: [W, H],
    num_candidates: candidates.length,
    candidate_info: {
      source: snapMode,
      vl_bbox: vlBboxRounded,
      parse_mode: parseMode,
      raw_response: resp.slice(0, 160),
      elapsed_ms: elapsedMs,
    },
    vl_bbox: vlBboxRounded,
    memory: { seen: false, exemplars: 0, names: 0 },
    candidates: outCands,
    model: {
      backend: 'llama.cpp llama-server',
      url: cfg.gateway || cfg.baseUrl,
      profile: cfg.profile,
      model: cfg.modelPath ? path.basename(cfg.modelPath) : '',
    },
    raw_response: resp.slice(0, 200),
    elapsed_ms: elapsedMs,
  }
}

async function vlRemember(payload, { env = process.env } = {}) {
  const cfg = resolveVlConfig(env)
  const req = payload || {}
  const { targetText, targetKey } = targetTextOf(req)
  if (!targetText) throw new Error('remember 需要 target_text 或 instruction')
  return {
    ok: true,
    action: 'remember',
    backend: 'vl',
    profile: cfg.profile,
    stored: false,
    key: targetKey,
    display: targetText,
    deduplicated: false,
    exemplars_for_name: 0,
    memory_exemplars: 0,
    memory_names: 0,
    memory_path: '',
    note: 'VL 后端无样例记忆（依赖模型本身泛化）；remember 不存储，继续使用 ground 即可。',
  }
}

const VL_MEMORY_NOTE = 'VL 后端无样例记忆（依赖模型本身泛化）；切回 jev 后端（CUA_RSI_VISUAL_BACKEND=jev）才使用记忆管理。'

function vlList() {
  return {
    ok: true, action: 'list', backend: 'vl',
    memory_path: '', memory_exemplars: 0, memory_names: 0, total: 0, items: [],
    note: VL_MEMORY_NOTE,
  }
}

function vlForget() {
  return {
    ok: true, action: 'forget', backend: 'vl', removed: 0,
    memory_exemplars: 0, memory_names: 0, memory_path: '', note: VL_MEMORY_NOTE,
  }
}

function vlPrune() {
  return {
    ok: true, action: 'prune', backend: 'vl', removed: 0, removed_stale: 0, removed_overflow: 0,
    remaining_exemplars: 0, remaining_names: 0, memory_path: '', note: VL_MEMORY_NOTE,
  }
}

function vlMemoryUnsupported(action) {
  throw new Error(`VL 后端无样例记忆，无法 ${action}（${VL_MEMORY_NOTE}）`)
}

// ---------------------------------------------------------------------------
// JEV 后端：Python JSON-lines 子进程
// ---------------------------------------------------------------------------

let child = null
let childKey = ''
let stdoutBuf = ''
let stderrTail = ''
let nextId = 1
const pending = new Map()

function envKey(env) {
  return [
    'CUA_RSI_VISUAL_BACKEND', 'CUA_RSI_VISUAL_CMD', 'CUA_RSI_VISUAL_PYTHON', 'CUA_RSI_VISUAL_SCRIPT',
    'CUA_RSI_VISUAL_VISION_DIR', 'CUA_RSI_VISUAL_CHECKPOINT',
    'CUA_RSI_VISUAL_MEMORY', 'CUA_RSI_VISUAL_DEVICE', 'CUA_RSI_VISUAL_THRESHOLD',
    'CUA_RSI_VL_CONFIG', 'CUA_RSI_VL_URL', 'CUA_RSI_VL_LLAMA_SERVER', 'CUA_RSI_VL_MODEL',
    'CUA_RSI_VL_MMPROJ', 'CUA_RSI_VL_PROFILE', 'CUA_RSI_VL_SYSTEM_PROMPT', 'CUA_RSI_VL_PORT',
    'CUA_RSI_VL_NGL', 'CUA_RSI_VL_CTX', 'CUA_RSI_VL_NP', 'CUA_RSI_VL_JINJA', 'CUA_RSI_VL_REASONING',
    'CUA_RSI_VL_IMAGE_MIN_TOKENS', 'CUA_RSI_VL_IMAGE_MAX_TOKENS', 'CUA_RSI_VL_MMPROJ_OFFLOAD',
    'CUA_RSI_VL_CONFIDENCE', 'CUA_RSI_VL_TIMEOUT', 'CUA_RSI_VL_GATEWAY', 'CUA_RSI_VL_GATEWAY_TOKEN',
  ].map(key => `${key}=${env[key] || ''}`).join('|')
}

function failPending(error) {
  for (const entry of pending.values()) {
    clearTimeout(entry.timer)
    entry.reject(error)
  }
  pending.clear()
}

function shutdown() {
  shutdownVlChild()
  if (!child) return
  const proc = child
  child = null
  childKey = ''
  stdoutBuf = ''
  try {
    proc.stdin.end()
  } catch {
    // ignore
  }
  try {
    proc.kill()
  } catch {
    // ignore
  }
}

function ensureChild(env) {
  const key = envKey(env)
  if (child && childKey === key && !child.killed && child.exitCode == null) return child
  shutdown()
  const argv = resolveVisualCommand(env)
  stderrTail = ''
  childKey = key
  child = spawn(argv[0], argv.slice(1), {
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true,
    env: { ...env, CUA_RSI_VISUAL_MEMORY: env.CUA_RSI_VISUAL_MEMORY || path.join(os.homedir(), '.cua', 'visual', 'memory.npz') },
  })
  child.stderr.on('data', chunk => {
    stderrTail = `${stderrTail}${String(chunk)}`.slice(-2000)
  })
  child.stdout.setEncoding('utf8')
  child.stdout.on('data', chunk => {
    stdoutBuf += chunk
    let idx
    while ((idx = stdoutBuf.indexOf('\n')) >= 0) {
      const line = stdoutBuf.slice(0, idx).trim()
      stdoutBuf = stdoutBuf.slice(idx + 1)
      if (!line) continue
      let message
      try {
        message = JSON.parse(line)
      } catch {
        continue
      }
      if (message && message.id != null && pending.has(message.id)) {
        const entry = pending.get(message.id)
        pending.delete(message.id)
        clearTimeout(entry.timer)
        if (message.ok === false && message.error) entry.reject(new Error(message.error))
        else entry.resolve(message)
      }
    }
  })
  child.on('error', error => {
    failPending(new Error(`cannot start visual JEV runtime (${argv[0]}): ${error.message}`))
  })
  child.on('exit', code => {
    child = null
    const tail = stderrTail.trim() ? `: ${stderrTail.trim().slice(-400)}` : ''
    failPending(new Error(`visual JEV runtime exited (${code})${tail}`))
  })
  return child
}

function request(payload, { env = process.env, timeoutMs = 240000 } = {}) {
  return new Promise((resolve, reject) => {
    let proc
    try {
      proc = ensureChild(env)
    } catch (error) {
      reject(error)
      return
    }
    const id = nextId
    nextId += 1
    const timer = setTimeout(() => {
      pending.delete(id)
      reject(new Error(`visual JEV request timed out after ${timeoutMs}ms${stderrTail.trim() ? `: ${stderrTail.trim().slice(-200)}` : ''}`))
    }, timeoutMs)
    pending.set(id, { resolve, reject, timer })
    try {
      proc.stdin.write(`${JSON.stringify({ ...payload, id })}\n`)
    } catch (error) {
      pending.delete(id)
      clearTimeout(timer)
      reject(error)
    }
  })
}

async function visualStatus(opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlStatus({ env })
  return request({ action: 'status' }, opts)
}

async function visualGround(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlGround(payload, { env })
  return request({ action: 'ground', ...(payload || {}) }, opts)
}

async function visualRemember(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlRemember(payload, { env })
  return request({ action: 'remember', ...(payload || {}) }, opts)
}

/** 视觉记忆管理（P2）：list / forget / export / import；仅 jev 后端有样例记忆。 */
async function visualList(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlList()
  return request({ action: 'list', ...(payload || {}) }, opts)
}

async function visualForget(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlForget()
  return request({ action: 'forget', ...(payload || {}) }, opts)
}

async function visualPrune(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlPrune()
  return request({ action: 'prune', ...(payload || {}) }, opts)
}

async function visualExport(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlMemoryUnsupported('export')
  return request({ action: 'export', ...(payload || {}) }, opts)
}

async function visualImport(payload, opts = {}) {
  const env = (opts && opts.env) || process.env
  if (useInProcessVl(env)) return vlMemoryUnsupported('import')
  return request({ action: 'import', ...(payload || {}) }, opts)
}

process.on('exit', shutdown)

module.exports = {
  windowVisionTool,
  normalizeVisionKeys,
  visualBackend,
  resolveVisualCommand,
  visualStatus,
  visualGround,
  visualRemember,
  visualList,
  visualForget,
  visualPrune,
  visualExport,
  visualImport,
  shutdown,
}
