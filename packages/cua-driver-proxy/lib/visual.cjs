'use strict'

/**
 * 视觉 sidecar 客户端：把本地视觉定位能力接入 CUA-RSI。
 *
 * 两个后端（CUA_RSI_VISUAL_BACKEND，默认 vl）：
 *   vl   DeskForge-Qwen3.5-4B Q4_K_M（默认配置，桌面 GUI grounding，输出 pyautogui 0~1 坐标）
 *        等 llama.cpp GGUF（llama-server OpenAI 兼容端点；client/scripts/jev/vision_probe/visual_vl_runtime.py）
 *        模型/启动参数在 ~/.cua/visual/vl_config.json 中配置（可用 CUA_RSI_VL_CONFIG 覆盖），
 *        也可用环境变量覆盖（见下）
 *   jev  SigLIP2 + 视觉样例记忆 + OCR + 几何融合头（client/scripts/jev/vision_probe/visual_jev_runtime.py；
 *        CUA_RSI_VISUAL_BACKEND=jev 时启用）
 *
 * 入口命令解析优先级：
 *   1. CUA_RSI_VISUAL_CMD（完整命令字符串，支持引号；例如 "uv run ... python visual_jev_runtime.py --serve"）
 *   2. CUA_RSI_VISUAL_PYTHON + CUA_RSI_VISUAL_SCRIPT（vl 后端用 CUA_RSI_VISUAL_VL_SCRIPT）
 *   3. 仓库相邻的 client/scripts/jev/vision_probe/visual_{jev,vl}_runtime.py（自动用 uv 启动）
 *
 * 环境变量透传给 Python 运行时：
 *   jev: CUA_RSI_VISUAL_VISION_DIR / CUA_RSI_VISUAL_CHECKPOINT / CUA_RSI_VISUAL_MEMORY /
 *        CUA_RSI_VISUAL_DEVICE / CUA_RSI_VISUAL_THRESHOLD
 *   vl:  CUA_RSI_VL_CONFIG（默认 ~/.cua/visual/vl_config.json）/ CUA_RSI_VL_URL /
 *        CUA_RSI_VL_LLAMA_SERVER / CUA_RSI_VL_MODEL / CUA_RSI_VL_MMPROJ / CUA_RSI_VL_PROFILE /
 *        CUA_RSI_VL_SYSTEM_PROMPT / CUA_RSI_VL_PORT / CUA_RSI_VL_NGL / CUA_RSI_VL_CTX / CUA_RSI_VL_NP /
 *        CUA_RSI_VL_JINJA / CUA_RSI_VL_REASONING / CUA_RSI_VL_IMAGE_MIN_TOKENS /
 *        CUA_RSI_VL_IMAGE_MAX_TOKENS / CUA_RSI_VL_MMPROJ_OFFLOAD / CUA_RSI_VL_CONFIDENCE /
 *        CUA_RSI_VISUAL_THRESHOLD
 */
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { spawn } = require('node:child_process')

const PKG_ROOT = path.resolve(__dirname, '..')

const VISUAL_ACTION_DESCRIPTION = [
  'Vision fallback for a window whose UIA tree is empty/unusable (Qt/QML/custom-rendered windows such as Weixin 4.x; window_cli inspect shows elements=0 or only empty Panes).',
  'Call with { pid, window_id, action, ... }. Always start with action:"screenshot" (for image-capable models) or action:"ground" (local visual grounding) and use screenshot pixel coordinates for click x/y; re-screenshot/re-ground after actions and verify each step.',
  'Actions: screenshot {}; focus {}; click {x,y, delivery_mode?}; double_click {x,y}; right_click {x,y}; type_text {text, delivery_mode?}; press_key {key}; hotkey {keys:["ctrl","c"]}; scroll {direction, amount?, x?, y?}; drag {from_x,from_y,to_x,to_y}; wait {ms};',
  'ground {instruction, target_text?, candidates?, threshold?, max_candidates?} — LOCAL visual grounding (no remote model), backend selected by CUA_RSI_VISUAL_BACKEND: (default vl) DeskForge-Qwen3.5-4B Q4_K_M via llama.cpp reads the full screenshot and outputs a pyautogui click (0~1 coordinates converted to bbox/center_px/bbox_px; optional candidates are snapped); (jev) memory+OCR+SigLIP fusion ranks candidate controls (OCR text boxes filtered+line-merged if candidates omitted; candidates > max_candidates default 8 narrowed by target-text relevance) with confidence/needs_teacher. Use when UIA lacks the target; for jev, if needs_teacher is true, take over (vision model clicks, or ask user) and then teach via remember.',
  'remember {target_text, instruction?, bbox? (normalized x0,y0,x1,y1) | box_px? | x,y[,width,height], source?} — store a verified target crop as a visual exemplar for target_text so the local visual JEV recognizes it next time (no script saved, no retrain).',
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
            'hotkey', 'scroll', 'drag', 'wait', 'ground', 'remember'],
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
        key: { type: 'string' },
        keys: { type: 'array', items: { type: 'string' } },
        direction: { type: 'string' },
        amount: { type: 'number' },
        delivery_mode: { type: 'string', enum: ['background', 'foreground'] },
        ms: { type: 'integer' },
      },
      required: ['pid', 'window_id', 'action'],
    },
  }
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

function resolveVisualCommand(env = process.env) {
  if (env.CUA_RSI_VISUAL_CMD && String(env.CUA_RSI_VISUAL_CMD).trim()) {
    const argv = splitCommand(env.CUA_RSI_VISUAL_CMD)
    if (argv.length) return argv
  }
  const backend = visualBackend(env)
  const defaultScript = backend === 'vl'
    ? path.resolve(PKG_ROOT, '..', 'client', 'scripts', 'jev', 'vision_probe', 'visual_vl_runtime.py')
    : path.resolve(PKG_ROOT, '..', 'client', 'scripts', 'jev', 'vision_probe', 'visual_jev_runtime.py')
  const scriptEnv = backend === 'vl' ? env.CUA_RSI_VISUAL_VL_SCRIPT : env.CUA_RSI_VISUAL_SCRIPT
  const script = scriptEnv ? path.resolve(scriptEnv) : defaultScript
  if (!fs.existsSync(script)) {
    throw new Error(
      `visual ${backend} runtime not found at ${script}; set CUA_RSI_VISUAL_CMD (e.g. "python /path/to/${path.basename(script)} --serve") or CUA_RSI_VISUAL_${backend === 'vl' ? 'VL_SCRIPT' : 'SCRIPT'}`,
    )
  }
  if (env.CUA_RSI_VISUAL_PYTHON) return [env.CUA_RSI_VISUAL_PYTHON, script, '--serve']
  const uv = findOnPath('uv', env)
  if (uv) {
    if (backend === 'vl') {
      return [
        uv, 'run', '--no-project', '--with', 'pillow',
        '--default-index', 'https://pypi.org/simple',
        'python', script, '--serve',
      ]
    }
    return [
      uv, 'run', '--no-project',
      '--with', 'torch', '--with', 'torchvision', '--with', 'transformers', '--with', 'safetensors',
      '--with', 'pillow', '--with', 'numpy', '--with', 'rapidocr-onnxruntime',
      '--default-index', 'https://pypi.org/simple',
      '--index', 'https://download.pytorch.org/whl/cu128',
      'python', script, '--serve',
    ]
  }
  const py = findOnPath(process.platform === 'win32' ? 'python' : 'python3', env) || (process.platform === 'win32' ? 'python' : 'python3')
  return [py, script, '--serve']
}

let child = null
let childKey = ''
let stdoutBuf = ''
let stderrTail = ''
let nextId = 1
const pending = new Map()

function envKey(env) {
  return [
    'CUA_RSI_VISUAL_BACKEND', 'CUA_RSI_VISUAL_CMD', 'CUA_RSI_VISUAL_PYTHON', 'CUA_RSI_VISUAL_SCRIPT',
    'CUA_RSI_VISUAL_VL_SCRIPT', 'CUA_RSI_VISUAL_VISION_DIR', 'CUA_RSI_VISUAL_CHECKPOINT',
    'CUA_RSI_VISUAL_MEMORY', 'CUA_RSI_VISUAL_DEVICE', 'CUA_RSI_VISUAL_THRESHOLD',
    'CUA_RSI_VL_CONFIG', 'CUA_RSI_VL_URL', 'CUA_RSI_VL_LLAMA_SERVER', 'CUA_RSI_VL_MODEL',
    'CUA_RSI_VL_MMPROJ', 'CUA_RSI_VL_PROFILE', 'CUA_RSI_VL_SYSTEM_PROMPT', 'CUA_RSI_VL_PORT',
    'CUA_RSI_VL_NGL', 'CUA_RSI_VL_CTX', 'CUA_RSI_VL_NP', 'CUA_RSI_VL_JINJA', 'CUA_RSI_VL_REASONING',
    'CUA_RSI_VL_IMAGE_MIN_TOKENS', 'CUA_RSI_VL_IMAGE_MAX_TOKENS', 'CUA_RSI_VL_MMPROJ_OFFLOAD',
    'CUA_RSI_VL_CONFIDENCE', 'CUA_RSI_VL_TIMEOUT',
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
  return request({ action: 'status' }, opts)
}

async function visualGround(payload, opts = {}) {
  return request({ action: 'ground', ...(payload || {}) }, opts)
}

async function visualRemember(payload, opts = {}) {
  return request({ action: 'remember', ...(payload || {}) }, opts)
}

process.on('exit', shutdown)

module.exports = {
  windowVisionTool,
  visualBackend,
  resolveVisualCommand,
  visualStatus,
  visualGround,
  visualRemember,
  shutdown,
}
