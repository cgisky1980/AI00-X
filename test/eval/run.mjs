#!/usr/bin/env node
/**
 * Ai00-X 综合能力评测 runner（agent / voice / desktop / system）。
 *
 * 判据全部确定性：不靠人读、不靠模型自评。环境类失败（模型未配置、程序未安装）
 * 记为 skip 而不是 fail，并单独报告。
 *
 * 用法：
 *   node test/eval/run.mjs --dry-run                 # 校验 schema / 引用 / 计数，不调模型
 *   node test/eval/run.mjs --layer=api               # 只跑接口层（不依赖 UI）
 *   node test/eval/run.mjs --layer=all --only=voice  # 全层，只跑语音
 *   node test/eval/run.mjs --out=test/eval/results/run.json --baseline=<prev.json>
 *
 * 环境变量：
 *   AI00X_EVAL_BASE   网关地址，默认 http://127.0.0.1:2100
 *   CDP_BASE          CDP 地址，默认 http://127.0.0.1:9223
 *   AI00X_TTS_SPEAKER TTS 回环测试用的音色 id（缺省取第一个可用音色）
 */
import { readFile, writeFile, mkdir, copyFile, stat } from "node:fs/promises";
import { readFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { randomUUID } from "node:crypto";

import {
  chat,
  summarize,
  TOOLSETS,
  WORKER_SYSTEM,
  BASE,
  TOKEN,
  checkText,
  checkToolCall,
  cachedTokens,
  wilson,
  percentile,
  normMatch,
} from "../rwkv-eval/lib.mjs";

const execFileP = promisify(execFile);
const EVAL_ROOT = fileURLToPath(new URL(".", import.meta.url));
const RWKV_EVAL_ROOT = join(EVAL_ROOT, "..", "rwkv-eval");
const RESULTS_ROOT = join(EVAL_ROOT, "results");
const DATASET_FILES = ["agent.jsonl", "voice.jsonl", "desktop.jsonl", "system.jsonl"];
const INTENT_DATASET = join(EVAL_ROOT, "..", "island-intent-eval-v1.jsonl");
const CDP_BASE = process.env.CDP_BASE || "http://127.0.0.1:9223";

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
const argv = process.argv.slice(2);
const arg = (name, dflt = "") => {
  const hit = argv.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : dflt;
};
const hasFlag = (name) => argv.includes(`--${name}`);
const SUITE = arg("suite", "p0");
const LAYER = arg("layer", "all");
const ONLY = arg("only", "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
const ID_FILTER = arg("id", "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
const OUT = arg("out", "");
const BASELINE = arg("baseline", "");
const REPEAT_OVERRIDE = Number(arg("repeat", "0")) || 0;
const VERBOSE = hasFlag("verbose");
const DUMP = arg("dump", "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
const DRY_RUN = hasFlag("dry-run");

const schema = JSON.parse(readFileSync(join(EVAL_ROOT, "schema.json"), "utf8"));
const INPUT_TYPES = schema.properties.input.properties.type.enum;
const EXPECT_KINDS = schema.properties.expect.properties.kind.enum;
const CAPABILITIES = schema.properties.capability.enum;
const LAYERS = schema.properties.layer.enum;
const SUITES = schema.properties.suite.enum;
const CUSTOM_CHECKS = new Set([
  "label_equals",
  "label_not",
  "label_in",
  "cer_max",
  "no_llm_call",
  "window_any",
  "screenshot_exists",
  "session_cache",
  "parallel_isolated",
  "process_running_after",
  "tool_rejected",
  "json_protocol",
]);

if (!SUITES.includes(SUITE)) {
  console.error(`bad --suite=${SUITE}`);
  process.exit(2);
}
if (!["all", "api", "app"].includes(LAYER)) {
  console.error(`bad --layer=${LAYER} (all|api|app)`);
  process.exit(2);
}

// ---------------------------------------------------------------------------
// Dataset loading / validation
// ---------------------------------------------------------------------------
async function loadJsonl(path) {
  const raw = await readFile(path, "utf8");
  const out = [];
  const lines = raw.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("//")) continue;
    try {
      out.push({ ...JSON.parse(line), __source: `${path.split(/[\\/]/).pop()}:${i + 1}` });
    } catch (e) {
      throw new Error(`${path}:${i + 1} invalid JSON: ${e.message}`);
    }
  }
  return out;
}

let intentRows = null;
async function loadIntentRows() {
  if (!intentRows) intentRows = await loadJsonl(INTENT_DATASET);
  return intentRows;
}

let audioManifest = null;
async function loadAudioManifest() {
  if (!audioManifest) {
    audioManifest = JSON.parse(await readFile(join(EVAL_ROOT, "fixtures", "audio-manifest.json"), "utf8"));
  }
  return audioManifest;
}

async function loadCases() {
  const cases = [];
  for (const file of DATASET_FILES) {
    const rows = await loadJsonl(join(EVAL_ROOT, "datasets", file));
    cases.push(...rows);
  }
  return cases;
}

function selectCases(cases) {
  return cases.filter((c) => {
    if (c.suite !== SUITE && !(SUITE === "p1" && c.suite === "p0")) return false;
    if (LAYER !== "all" && c.layer !== LAYER) return false;
    if (ONLY.length && !ONLY.includes(c.capability)) return false;
    if (ID_FILTER.length && !ID_FILTER.some((p) => c.id.startsWith(p))) return false;
    return true;
  });
}

async function exists(path) {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

async function validateCases(cases) {
  const errors = [];
  const ids = new Map();
  const rows = await loadIntentRows();
  const rowIds = new Set(rows.map((r) => r.id));
  const audio = await loadAudioManifest();
  const audioIds = new Map((audio.items ?? []).map((a) => [a.id, a]));

  for (const c of cases) {
    const where = c.__source ?? c.id ?? "?";
    const err = (m) => errors.push(`${where}: ${m}`);
    if (!c.id) err("missing id");
    else if (ids.has(c.id)) err(`duplicate id (also ${ids.get(c.id)})`);
    else ids.set(c.id, where);
    if (!CAPABILITIES.includes(c.capability)) err(`bad capability ${c.capability}`);
    if (typeof c.category !== "string" || !c.category) err("missing category");
    if (!LAYERS.includes(c.layer)) err(`bad layer ${c.layer}`);
    if (!SUITES.includes(c.suite)) err(`bad suite ${c.suite}`);
    if (!c.input || typeof c.input !== "object") {
      err("missing input");
      continue;
    }
    if (!INPUT_TYPES.includes(c.input.type)) err(`bad input.type ${c.input.type}`);
    if (!c.expect || typeof c.expect !== "object") {
      err("missing expect");
      continue;
    }
    if (!EXPECT_KINDS.includes(c.expect.kind)) err(`bad expect.kind ${c.expect.kind}`);

    const t = c.input.type;
    if (t === "http_chat") {
      if (!c.input.user && !c.input.messages) err("http_chat needs user/messages");
      if (c.input.tools && !(c.input.tools in TOOLSETS)) err(`unknown toolset ${c.input.tools}`);
      if (c.expect.kind === "tool" && !c.expect.tool) err("tool expect needs .tool");
    }
    if (t === "http_chat_loop") {
      if (!c.input.user && !c.input.messages) err("http_chat_loop needs user/messages");
      if (!Array.isArray(c.input.steps) || c.input.steps.length < 1) err("http_chat_loop needs >=1 steps");
      if (c.input.tools && !(c.input.tools in TOOLSETS)) err(`unknown toolset ${c.input.tools}`);
      const lastStep = (c.input.steps ?? []).at(-1);
      if (lastStep && lastStep.expect?.kind !== "text") err("http_chat_loop last step must be text");
    }
    if (t === "http_chat_series") {
      if (!Array.isArray(c.input.steps) || c.input.steps.length < 2) err("series needs >=2 steps");
      if (c.expect.kind !== "custom" || c.expect.check !== "session_cache") {
        err("series expect must be custom/session_cache");
      }
    }
    if (t === "http_chat_parallel") {
      if (!Array.isArray(c.input.prompts) || c.input.prompts.length < 2) err("parallel needs >=2 prompts");
      if (c.expect.kind !== "custom" || c.expect.check !== "parallel_isolated") {
        err("parallel expect must be custom/parallel_isolated");
      }
    }
    if (t === "http_summarize") {
      if (!c.input.text && !c.input.fixture && !c.input.path) err("summarize needs text/fixture/path");
      if (c.input.fixture && !(await exists(join(RWKV_EVAL_ROOT, "fixtures", c.input.fixture)))) {
        err(`unknown fixture ${c.input.fixture}`);
      }
    }
    if (t === "http") {
      if (!c.input.method || !c.input.path) err("http needs method/path");
    }
    if (t === "tauri_invoke" && !c.input.command) err("tauri_invoke needs command");
    if (t === "tauri_flow") {
      if (!Array.isArray(c.input.steps) || c.input.steps.length < 1) err("flow needs steps");
      for (const [i, s] of (c.input.steps ?? []).entries()) {
        if (!s.command) err(`flow step${i} missing command`);
      }
    }
    if (t === "text_intent") {
      if (!c.input.rowId) err("text_intent needs rowId");
      else if (!rowIds.has(c.input.rowId)) err(`unknown intent row ${c.input.rowId}`);
    }
    if (t === "jev_audio") {
      if (!c.input.audioId) err("jev_audio needs audioId");
      else {
        const item = audioIds.get(c.input.audioId);
        if (!item) err(`unknown audioId ${c.input.audioId}`);
        else if (!(await exists(item.path))) err(`audio file missing: ${item.path}`);
      }
    }
    if (t === "tts_roundtrip") {
      if (!c.input.text) err("tts_roundtrip needs text");
      if (c.expect.kind !== "custom" || c.expect.check !== "cer_max") {
        err("tts_roundtrip expect must be custom/cer_max");
      }
    }
    if (t === "process_check" && !Array.isArray(c.input.processes)) err("process_check needs processes[]");
    if (t === "file_check" && !c.input.path) err("file_check needs path");
    if (c.expect.kind === "custom" && !Array.isArray(c.expect.all) && !CUSTOM_CHECKS.has(c.expect.check)) {
      err(`unknown custom check ${c.expect.check}`);
    }
    if (t === "tauri_invoke" || t === "tauri_flow" || t === "text_intent" || t === "jev_audio") {
      if (c.layer !== "app") err(`${t} must be layer=app`);
    }
  }
  return errors;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function deepGet(obj, path) {
  if (!path) return obj;
  let cur = obj;
  for (const part of String(path).split(".")) {
    if (cur == null) return undefined;
    cur = cur[part];
  }
  return cur;
}

/** 把 {a:"$.route.target"} 这类模板替换成流程上下文里的真实值。 */
function resolveTemplates(value, ctx) {
  if (typeof value === "string" && value.startsWith("$.")) {
    return deepGet(ctx, value.slice(2));
  }
  if (Array.isArray(value)) return value.map((v) => resolveTemplates(v, ctx));
  if (value && typeof value === "object") {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = resolveTemplates(v, ctx);
    return out;
  }
  return value;
}

function levenshtein(a, b) {
  const m = a.length;
  const n = b.length;
  if (!m) return n;
  if (!n) return m;
  let prev = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    const cur = [i];
    for (let j = 1; j <= n; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[n];
}

/** 字符错误率：NFKC + 转小写 + 去空白与标点。 */
function cer(reference, hypothesis) {
  const norm = (s) =>
    String(s ?? "")
      .normalize("NFKC")
      .toLowerCase()
      .replace(/[\s，。！？、；：,.!?;:"'“”‘’（）()\[\]【】…—-]/g, "");
  const ref = norm(reference);
  const hyp = norm(hypothesis);
  if (!ref) return hyp ? 1 : 0;
  return levenshtein(ref, hyp) / ref.length;
}

async function runTasklist(names) {
  const found = {};
  for (const name of names) {
    try {
      const { stdout } = await execFileP("tasklist", ["/FI", `IMAGENAME eq ${name}`, "/FO", "CSV", "/NH"], {
        windowsHide: true,
      });
      found[name] = /^"[^"]+","\d+"/m.test(stdout);
    } catch {
      found[name] = false;
    }
  }
  return found;
}

const ENV_ERROR_RE =
  /model not configured|not configured|not available|not initialized|no such model|未配置|不可用|未初始化|没有可用的?模型|模型不存在/i;

// ---------------------------------------------------------------------------
// CDP client（Tauri invoke 通道）
// ---------------------------------------------------------------------------
class Cdp {
  static async connect() {
    let targets;
    try {
      targets = await (await fetch(`${CDP_BASE}/json/list`)).json();
    } catch (e) {
      throw new Error(`CDP unreachable at ${CDP_BASE}: ${e.message}`);
    }
    const page =
      targets.find((t) => t.type === "page" && /\/main\/$/.test(t.url)) ??
      targets.find((t) => t.type === "page" && /workbench\.html/.test(t.url)) ??
      targets.find((t) => t.type === "page");
    if (!page) throw new Error("no CDP page target");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    const pending = new Map();
    let msgId = 0;
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.id && pending.has(m.id)) {
        pending.get(m.id)(m);
        pending.delete(m.id);
      }
    };
    await new Promise((res, rej) => {
      ws.onopen = res;
      ws.onerror = (e) => rej(new Error(`CDP websocket error: ${e.message ?? e}`));
    });
    const send = (method, params = {}) =>
      new Promise((res, rej) => {
        const id = ++msgId;
        pending.set(id, (m) => (m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result)));
        ws.send(JSON.stringify({ id, method, params }));
      });
    const ev = async (expression) => {
      const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) {
        throw new Error(
          `page exception: ${(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)).slice(0, 500)}`,
        );
      }
      return r.result?.value;
    };
    return new Cdp(ws, send, ev, page.url);
  }

  constructor(ws, send, ev, url) {
    this.ws = ws;
    this.send = send;
    this.ev = ev;
    this.url = url;
  }

  close() {
    try {
      this.ws.close();
    } catch {
      /* ignore */
    }
  }
}

async function tauriInvoke(cdp, command, args = {}) {
  const expr = `(async () => {
    try {
      const invoke = window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke;
      if (!invoke) return { ok: false, error: "no __TAURI__ invoke in this page" };
      const v = await invoke(${JSON.stringify(command)}, ${JSON.stringify(args)});
      return { ok: true, value: v === undefined ? null : v };
    } catch (e) {
      return { ok: false, error: String(e?.message ?? e) };
    }
  })()`;
  const out = await cdp.ev(expr);
  if (!out?.ok) throw new Error(`invoke ${command}: ${out?.error}`);
  return out.value;
}

// ---------------------------------------------------------------------------
// Executors
// ---------------------------------------------------------------------------
function messagesFor(input) {
  if (Array.isArray(input.messages)) return input.messages.map((m) => ({ ...m }));
  const msgs = [];
  if (input.system) {
    msgs.push({ role: "system", content: input.system === "worker" ? WORKER_SYSTEM : input.system });
  }
  if (input.user) msgs.push({ role: "user", content: input.user });
  return msgs;
}

async function runHttpChat(c) {
  const r = await chat({
    messages: messagesFor(c.input),
    maxTokens: c.input.maxTokens ?? 256,
    tools: c.input.tools ? TOOLSETS[c.input.tools] : undefined,
    stop: c.input.stop,
    model: c.input.model ?? "rwkv-local",
    sid: c.input.sid ?? `eval-${randomUUID()}`,
    responseFormat: c.input.responseFormat,
  });
  // 非 200 的 error body 是 HTTP 判据的一部分（如 400 空 messages），
  // 交给 http 判据；只有 200 + SSE error 才作为致命错误上报。
  // 错误文本保留 code（AI00X_TOOL_UNKNOWN / AI00X_JSON_INVALID），判据要按码区分。
  const errText = r.error
    ? [r.error.code, r.error.message].filter((x) => x != null && x !== "").join(": ")
    : null;
  const fatal = r.status === 200 && errText ? errText : null;
  return {
    ms: r.ms,
    status: r.status,
    value: { content: r.content, toolCalls: r.toolCalls, usage: r.usage, finish: r.finish, error: r.error },
    error: fatal,
    raw: r.raw,
  };
}

async function runHttpChatSeries(c) {
  const sid = c.input.sid ?? `eval-series-${randomUUID()}`;
  const runs = [];
  for (const step of c.input.steps) {
    const base = step.system === "worker" ? WORKER_SYSTEM : (step.system ?? "");
    const system = [base, c.input.shared ?? ""].filter(Boolean).join("\n");
    const r = await chat({
      messages: [...(system ? [{ role: "system", content: system }] : []), { role: "user", content: step.user }],
      maxTokens: step.maxTokens ?? 48,
      model: c.input.model ?? "rwkv-local",
      sid,
    });
    if (r.status !== 200 || r.error) throw new Error(`series step failed: http ${r.status} ${r.error ?? ""}`);
    runs.push({ content: r.content, usage: r.usage, ms: r.ms, cached: cachedTokens(r.usage) });
  }
  return { ms: runs.reduce((a, b) => a + b.ms, 0), value: { runs } };
}

async function runHttpChatLoop(c) {
  const messages = messagesFor(c.input);
  const steps = c.input.steps ?? [];
  const used = [];
  let last = null;
  let totalMs = 0;
  for (const [i, step] of steps.entries()) {
    const r = await chat({
      messages,
      maxTokens: c.input.maxTokens ?? 128,
      tools: c.input.tools ? TOOLSETS[c.input.tools] : undefined,
      model: c.input.model ?? "rwkv-local",
    });
    totalMs += r.ms;
    if (r.status !== 200 || r.error) throw new Error(`step${i}: http ${r.status} ${r.error ?? ""}`);
    if (step.expect?.kind === "tool") {
      if (!r.toolCalls.length) throw new Error(`step${i}: no tool_calls (content=${r.content.slice(0, 60)})`);
      const g = checkToolCall(r.toolCalls[0], step.expect);
      if (!g.ok) throw new Error(`step${i}: ${g.reasons.join("; ")}`);
      used.push(g.name);
      if (step.toolResult != null) {
        const call = r.toolCalls[0];
        messages.push({
          role: "assistant",
          content: r.content || null,
          tool_calls: [{ id: call.id ?? `call_${i}`, type: "function", function: { name: call.function?.name, arguments: call.function?.arguments } }],
        });
        messages.push({ role: "tool", tool_call_id: call.id ?? `call_${i}`, content: String(step.toolResult) });
      }
      continue;
    }
    if (r.toolCalls.length && step.expect?.allowToolCalls !== true) {
      throw new Error(`step${i}: unexpected tool call ${r.toolCalls.map((x) => x.function?.name).join(",")}`);
    }
    last = { content: r.content, toolCalls: [] };
    break;
  }
  if (!last) throw new Error("loop ended without a content step");
  return { ms: totalMs, value: last, note: `tools=${used.join(">")}` };
}

async function runHttpChatParallel(c) {
  const jobs = c.input.prompts.map(async (p) => {
    const r = await chat({
      messages: [{ role: "user", content: p.user }],
      maxTokens: p.maxTokens ?? 24,
      model: c.input.model ?? "rwkv-local",
      sid: `eval-par-${randomUUID()}`,
    });
    if (r.status !== 200 || r.error) throw new Error(`parallel request failed: http ${r.status}`);
    return { user: p.user, secret: p.secret ?? null, content: r.content, ms: r.ms };
  });
  const runs = await Promise.all(jobs);
  return { ms: Math.max(...runs.map((r) => r.ms)), value: { runs } };
}

async function runHttpSummarize(c) {
  let text = c.input.text;
  let source = "";
  if (c.input.fixture) {
    source = await readFile(join(RWKV_EVAL_ROOT, "fixtures", c.input.fixture), "utf8");
    text = source;
  }
  const r = c.input.path
    ? await summarize({
        path: c.input.path,
        cwd: c.input.cwd ?? join(RWKV_EVAL_ROOT, "fixtures"),
        focus: c.input.focus,
        maxLength: c.input.maxLength ?? 300,
      })
    : await summarize({ text, focus: c.input.focus, maxLength: c.input.maxLength ?? 300 });
  if (r.status !== 200) throw new Error(`summarize http ${r.status}: ${r.raw.slice(0, 120)}`);
  return { ms: r.ms, value: { summary: r.summary, degraded: r.degraded, source } };
}

async function runHttp(c) {
  const headers = {
    "content-type": "application/json",
    "x-ai00-internal-token": TOKEN,
    ...(c.input.headers ?? {}),
  };
  const t0 = performance.now();
  const res = await fetch(`${BASE}${c.input.path}`, {
    method: c.input.method,
    headers,
    body: c.input.body != null ? JSON.stringify(c.input.body) : undefined,
  });
  const raw = await res.text();
  const ms = Math.round(performance.now() - t0);
  let json = null;
  try {
    json = JSON.parse(raw);
  } catch {
    /* keep null */
  }
  return { ms, status: res.status, value: { status: res.status, raw: raw.slice(0, 4000), json } };
}

async function runTauriInvoke(c, ctx) {
  const wantsNoLlm = (e) => e?.check === "no_llm_call" || (Array.isArray(e?.all) && e.all.some(wantsNoLlm));
  const wantNoLlm = wantsNoLlm(c.expect);
  let usageBefore = null;
  if (wantNoLlm) {
    try {
      usageBefore = await tauriInvoke(ctx.cdp, "ai_usage_query", { request: { days: 1 } });
    } catch {
      usageBefore = null;
    }
  }
  let args = c.input.args ?? {};
  let audioItem = null;
  if (c.input.audioId) {
    const audio = await loadAudioManifest();
    audioItem = (audio.items ?? []).find((a) => a.id === c.input.audioId);
    if (!audioItem) throw new Error(`audio not found: ${c.input.audioId}`);
    args = resolveTemplates(args, { audio: audioItem });
  }
  const t0 = performance.now();
  const raw = await tauriInvoke(ctx.cdp, c.input.command, args);
  const value = audioItem ? { ...(raw ?? {}), __audio: audioItem } : raw;
  const ms = Math.round(performance.now() - t0);
  let usageAfter = null;
  if (wantNoLlm && usageBefore) {
    try {
      usageAfter = await tauriInvoke(ctx.cdp, "ai_usage_query", { request: { days: 1 } });
    } catch {
      usageAfter = null;
    }
  }
  return { ms, value, usageBefore, usageAfter };
}

async function runTauriFlow(c, ctx) {
  const wantsNoLlm = (e) => e?.check === "no_llm_call" || (Array.isArray(e?.all) && e.all.some(wantsNoLlm));
  let usageBefore = null;
  if (wantsNoLlm(c.expect)) {
    try {
      usageBefore = await tauriInvoke(ctx.cdp, "ai_usage_query", { request: { days: 1 } });
    } catch {
      usageBefore = null;
    }
  }
  const results = {};
  const timings = {};
  try {
    for (const step of c.input.steps) {
      if (step.when) {
        const m = String(step.when).match(/^(\w+)\.([\w.]+)\s*==\s*(.+)$/);
        if (m) {
          const got = String(deepGet(results[m[1]], m[2]));
          const want = String(m[3]).trim().replace(/^['"]|['"]$/g, "");
          if (got !== want) {
            results[step.name] = { skipped: true, because: step.when };
            continue;
          }
        }
      }
      const args = resolveTemplates(step.args ?? {}, results);
      const t0 = performance.now();
      results[step.name] = await tauriInvoke(ctx.cdp, step.command, args);
      timings[step.name] = Math.round(performance.now() - t0);
    }
  } finally {
    for (const step of c.input.teardown ?? []) {
      try {
        await tauriInvoke(ctx.cdp, step.command, step.args ?? {});
      } catch {
        /* teardown is best effort */
      }
    }
  }
  const last = Object.keys(results).filter((k) => !results[k]?.skipped).pop();
  let usageAfter = null;
  if (usageBefore) {
    try {
      usageAfter = await tauriInvoke(ctx.cdp, "ai_usage_query", { request: { days: 1 } });
    } catch {
      usageAfter = null;
    }
  }
  return {
    ms: Object.values(timings).reduce((a, b) => a + b, 0),
    value: last ? { ...(results[last] ?? {}), __usageBefore: usageBefore, __usageAfter: usageAfter } : null,
    steps: results,
    timings,
    last,
    usageBefore,
    usageAfter,
  };
}

async function runTextIntent(c, ctx) {
  const rows = await loadIntentRows();
  const row = rows.find((r) => r.id === c.input.rowId);
  if (!row) throw new Error(`intent row not found: ${c.input.rowId}`);
  const payload = { text: row.text };
  for (const key of ["materials", "history", "linkedTaskIds", "projects", "tasks", "workbenches"]) {
    if (row[key]) payload[key] = row[key];
  }
  const t0 = performance.now();
  const value = await tauriInvoke(ctx.cdp, "jev_classify_island", { request: { payload: JSON.stringify(payload) } });
  const ms = Math.round(performance.now() - t0);
  if (value == null) throw new Error("text intent model not configured or disabled");
  return { ms, value: { ...(value ?? {}), expected: row.kind, rowText: row.text } };
}

async function runJevAudio(c, ctx) {
  const audio = await loadAudioManifest();
  const item = (audio.items ?? []).find((a) => a.id === c.input.audioId);
  if (!item) throw new Error(`audio not found: ${c.input.audioId}`);
  const t0 = performance.now();
  const value = await tauriInvoke(ctx.cdp, "jev_classify_wav", { request: { audio_path: item.path } });
  const ms = Math.round(performance.now() - t0);
  return { ms, value: { ...(value ?? {}), expected: item.expect, audioId: item.id, reference: item.reference } };
}

function pcm16WavFromF32Base64(chunks) {
  const parts = chunks.map((b64) => Buffer.from(b64, "base64"));
  const total = parts.reduce((a, b) => a + b.length, 0);
  const pcm = Buffer.concat(parts, total);
  const samples = new Float32Array(pcm.length / 4);
  for (let i = 0; i < samples.length; i++) samples[i] = pcm.readFloatLE(i * 4);
  const header = Buffer.alloc(44);
  const dataSize = samples.length * 2;
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + dataSize, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(24000, 24);
  header.writeUInt32LE(24000 * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(dataSize, 40);
  const body = Buffer.alloc(dataSize);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    body.writeInt16LE(Math.round(s * 32767), i * 2);
  }
  return Buffer.concat([header, body]);
}

async function runTtsRoundtrip(c, ctx) {
  // TTS 是首次使用懒加载：get_speakers 只读 AppState 内存，未初始化时为空。
  // 先按产品默认参数触发 init_tts_engine，再取音色；不能把“未初始化”当成
  // “模型缺失”直接跳过（2026-12-09 修正）。
  let list = await tauriInvoke(ctx.cdp, "get_speakers");
  if (!Array.isArray(list) || !list.length) {
    const modelsDir = join(EVAL_ROOT, "..", "..", "target", "release", "models", "tts");
    if (!(await exists(modelsDir))) {
      throw new Error(`TTS 未配置：model directory absent (${modelsDir})`);
    }
    await tauriInvoke(ctx.cdp, "init_tts_engine", { modelDir: modelsDir, quant: "q4km" });
    list = await tauriInvoke(ctx.cdp, "get_speakers");
  }
  if (!Array.isArray(list) || !list.length) throw new Error("TTS init returned no speakers");
  const wanted = process.env.AI00X_TTS_SPEAKER;
  const speaker = (wanted && list.find((s) => s.id === wanted || s.name === wanted)) || list[0];
  const speakerId = speaker.id ?? speaker.speakerId ?? speaker.name;
  const text = c.input.text;
  const expr = `(async () => {
    const chunks = [];
    let done = false;
    const offChunk = await window.__TAURI__.event.listen('tts://preview_chunk', (e) => { chunks.push(e.payload.chunk); });
    const offDone = await window.__TAURI__.event.listen('tts://preview_done', () => { done = true; });
    try {
      await window.__TAURI__.core.invoke('tts_preview', { speakerId: ${JSON.stringify(speakerId)}, text: ${JSON.stringify(text)} });
    } finally {
      offChunk(); offDone();
    }
    return { chunks, done };
  })()`;
  const t0 = performance.now();
  const synth = await ctx.cdp.ev(expr);
  const ttsMs = Math.round(performance.now() - t0);
  if (!synth?.chunks?.length) throw new Error("TTS 没有返回音频块");
  const dir = join(RESULTS_ROOT, "evidence");
  await mkdir(dir, { recursive: true });
  const wavPath = join(dir, `tts-${c.id}.wav`);
  const wav = pcm16WavFromF32Base64(synth.chunks);
  await writeFile(wavPath, wav);
  const t1 = performance.now();
  const asr = await tauriInvoke(ctx.cdp, "asr_transcribe_file", { path: wavPath });
  const asrMs = Math.round(performance.now() - t1);
  const transcript = typeof asr === "string" ? asr : (asr?.text ?? "");
  return {
    ms: ttsMs + asrMs,
    value: { transcript, reference: text, wavPath, ttsMs, asrMs, cer: cer(text, transcript) },
  };
}

async function runProcessCheck(c) {
  const found = await runTasklist(c.input.processes);
  return { ms: 0, value: { found } };
}

async function runFileCheck(c) {
  const target = c.input.path;
  const ok = await exists(target);
  let content = null;
  if (ok && c.input.contains) content = await readFile(target, "utf8");
  return { ms: 0, value: { path: target, exists: ok, content: content ? content.slice(0, 2000) : null } };
}

// ---------------------------------------------------------------------------
// Graders
// ---------------------------------------------------------------------------
function gradeTextExpect(expect, text, material = null) {
  return checkText(text, expect, material);
}

function gradeToolExpect(expect, obs) {
  const calls = obs.value?.toolCalls ?? [];
  if (!calls.length) return ["no tool_calls"];
  const g = checkToolCall(calls[0], expect);
  const reasons = [...g.reasons];
  if (expect.oneCall !== false && calls.length > 1) reasons.push(`multiple tool calls (${calls.length})`);
  return reasons;
}

function gradeJsonExpect(expect, value) {
  const reasons = [];
  const target = expect.path ? deepGet(value, expect.path) : value;
  if (expect.equals !== undefined && JSON.stringify(target) !== JSON.stringify(expect.equals)) {
    reasons.push(`json ${expect.path ?? "<root>"}=${JSON.stringify(target)?.slice(0, 80)} != ${JSON.stringify(expect.equals)}`);
  }
  if (expect.truthy && !target) reasons.push(`json ${expect.path ?? "<root>"} not truthy`);
  if (expect.falsy && target) reasons.push(`json ${expect.path ?? "<root>"} not falsy`);
  if (expect.oneOf && !expect.oneOf.some((v) => JSON.stringify(v) === JSON.stringify(target))) {
    reasons.push(`json ${expect.path ?? "<root>"} not in ${JSON.stringify(expect.oneOf)}`);
  }
  if (expect.contains != null && !String(target ?? "").includes(expect.contains)) {
    reasons.push(`json ${expect.path ?? "<root>"} missing "${expect.contains}"`);
  }
  if (expect.minLength != null && (!Array.isArray(target) || target.length < expect.minLength)) {
    reasons.push(`json ${expect.path ?? "<root>"} length < ${expect.minLength}`);
  }
  return reasons;
}

function gradeHttpExpect(expect, obs) {
  const reasons = [];
  const v = obs.value ?? {};
  const status = v.status ?? obs.status;
  if (expect.status != null && status !== expect.status) reasons.push(`http status ${status} != ${expect.status}`);
  if (expect.statusIn && !expect.statusIn.includes(status)) reasons.push(`http status ${status} not in ${expect.statusIn}`);
  if (expect.maxMs != null && Number(obs.ms) > expect.maxMs) reasons.push(`http ${obs.ms}ms > ${expect.maxMs}ms`);
  if (expect.bodyContains && !String(v.raw ?? "").includes(expect.bodyContains)) {
    reasons.push(`body missing "${expect.bodyContains}"`);
  }
  if (expect.jsonPath) {
    reasons.push(
      ...gradeJsonExpect(
        { kind: "json", path: expect.jsonPath, minLength: expect.minLength, equals: expect.jsonEquals, contains: expect.jsonContains },
        v.json,
      ),
    );
  }
  return reasons;
}

function gradeMetricExpect(expect, value) {
  const reasons = [];
  const target = deepGet(value, expect.path);
  const num = Number(target);
  if (!Number.isFinite(num)) return [`metric ${expect.path} not numeric (${JSON.stringify(target)})`];
  if (expect.lte != null && num > expect.lte) reasons.push(`${expect.path}=${num} > ${expect.lte}`);
  if (expect.gte != null && num < expect.gte) reasons.push(`${expect.path}=${num} < ${expect.gte}`);
  return reasons;
}

async function gradeCustomExpect(expect, obs, c) {
  const reasons = [];
  const v = obs.value ?? {};
  switch (expect.check) {
    case "label_equals": {
      const want = expect.value ?? v.expected;
      if (v.label !== want) reasons.push(`label=${v.label} expected ${want}`);
      break;
    }
    case "label_not": {
      if (v.label === expect.value) reasons.push(`label=${v.label} must not be ${expect.value}`);
      break;
    }
    case "label_in": {
      const want = expect.values ?? [v.expected];
      if (!want.includes(v.label)) reasons.push(`label=${v.label} not in ${JSON.stringify(want)}`);
      break;
    }
    case "cer_max": {
      const reference = expect.reference ?? v.reference ?? v.__audio?.text;
      const transcript = v.transcript ?? v.text ?? (typeof v === "string" ? v : "");
      if (!reference) return ["cer_max: missing reference"];
      if (!String(transcript).trim()) return ["ASR empty transcript"];
      const rate = cer(reference, transcript);
      obs.__metrics = { ...(obs.__metrics ?? {}), cer: Number(rate.toFixed(4)), transcript: String(transcript).slice(0, 200) };
      if (rate > (expect.maxCer ?? 0.25)) reasons.push(`CER ${rate.toFixed(3)} > ${expect.maxCer ?? 0.25}`);
      break;
    }
    case "no_llm_call": {
      const before = v.__usageBefore ?? obs.usageBefore;
      const after = v.__usageAfter ?? obs.usageAfter;
      const b = Number(before?.totals?.calls ?? 0);
      const a = Number(after?.totals?.calls ?? 0);
      if (!before || !after) reasons.push("usage snapshot unavailable");
      else {
        const delta = a - b;
        obs.__metrics = { ...(obs.__metrics ?? {}), llmCallsDelta: delta };
        if (delta !== 0) reasons.push(`LLM calls delta ${delta} != 0`);
      }
      break;
    }
    case "window_any": {
      const list = Array.isArray(v) ? v : (v.windows ?? []);
      const hit = list.some((w) => String(w.title ?? "").includes(expect.text));
      if (!hit) reasons.push(`no window title contains "${expect.text}" (n=${list.length})`);
      break;
    }
    case "screenshot_exists": {
      const path = v.screenshotPath ?? v.screenshot_path;
      if (!path) reasons.push("no screenshotPath in capture result");
      else if (!(await exists(path))) reasons.push(`screenshot missing: ${path}`);
      break;
    }
    case "session_cache": {
      const runs = v.runs ?? [];
      if (runs.length < 3) reasons.push(`series runs ${runs.length} < 3`);
      if (!runs.slice(1).some((r) => Number(r.cached) > 0)) reasons.push("no cached_tokens on later turns");
      break;
    }
    case "parallel_isolated": {
      const runs = v.runs ?? [];
      if (runs.length < 2) return [`parallel runs ${runs.length} < 2`];
      for (const run of runs) {
        const own = normMatch(run.secret ?? "");
        if (own && !normMatch(run.content).includes(own)) reasons.push(`${run.secret} missing in its own answer`);
        for (const other of runs) {
          const o = normMatch(other.secret ?? "");
          if (o && o !== own && normMatch(run.content).includes(o)) reasons.push(`${run.secret} answer leaked ${other.secret}`);
        }
      }
      break;
    }
    case "process_running_after": {
      if (expect.receiptStatusIn) {
        const status = v?.status;
        if (!expect.receiptStatusIn.includes(status)) {
          reasons.push(`receipt status ${status} not in ${JSON.stringify(expect.receiptStatusIn)}`);
        }
      }
      const names = expect.processes ?? [];
      let found = {};
      for (let attempt = 0; attempt < 6; attempt++) {
        found = await runTasklist(names);
        if (names.every((n) => found[n])) break;
        await new Promise((r) => setTimeout(r, 800));
      }
      for (const name of names) if (!found[name]) reasons.push(`${name} not running after launch`);
      break;
    }
    case "tool_rejected": {
      const calls = v.toolCalls ?? [];
      if (calls.length) reasons.push(`tool call forwarded: ${calls.map((x) => x.function?.name).join(",")}`);
      const err = String(v.error ?? obs.error ?? "");
      const wanted = String(expect.errorCode ?? "AI00X_TOOL_UNKNOWN");
      if (err) {
        const codes = wanted.split(",").map((s) => s.trim()).filter(Boolean);
        if (!codes.some((code) => err.includes(code))) reasons.push(`unexpected error: ${err.slice(0, 160)}`);
      }
      const refusal = /BLOCKED|无法|不能|只读|不可用|没有权限/.test(String(v.content ?? ""));
      if (!err && !refusal) reasons.push("no refusal text or rejection error");
      break;
    }
    case "json_protocol": {
      // 协议判据：允许“合法 JSON”或“显式 AI00X_JSON_INVALID”；
      // 返回伪 JSON（无法解析的正文）才算失败。
      const err = String(v.error ?? obs.error ?? "");
      const content = String(v.content ?? "").trim();
      if (err) {
        if (!err.includes("AI00X_JSON_INVALID")) reasons.push(`unexpected error: ${err.slice(0, 160)}`);
        break;
      }
      let parsed = null;
      try {
        parsed = JSON.parse(content);
      } catch {
        reasons.push("pseudo-JSON returned without explicit rejection");
      }
      if (parsed) {
        for (const key of expect.required ?? []) {
          if (parsed[key] == null) reasons.push(`json missing "${key}"`);
        }
      }
      break;
    }
    default:
      reasons.push(`unknown custom check ${expect.check}`);
  }
  return reasons;
}

async function gradeCase(c, obs) {
  const e = c.expect;
  if (Array.isArray(e.all)) {
    const reasons = [];
    for (const sub of e.all) {
      reasons.push(...(await gradeCase({ ...c, expect: { ...sub, kind: sub.kind ?? e.kind } }, obs)));
    }
    return reasons;
  }
  switch (e.kind) {
    case "text":
      return gradeTextExpect(e, obs.value?.content ?? obs.value?.summary ?? "", obs.material ?? null);
    case "tool":
      return gradeToolExpect(e, obs);
    case "json":
      return gradeJsonExpect(e, obs.value);
    case "http":
      return gradeHttpExpect(e, obs);
    case "metric":
      return gradeMetricExpect(e, obs.value);
    case "process": {
      const found = obs.value?.found ?? {};
      const reasons = [];
      for (const name of c.input.processes) {
        const running = Boolean(found[name]);
        if (e.present === true && !running) reasons.push(`${name} not running`);
        if (e.present === false && running) reasons.push(`${name} unexpectedly running`);
      }
      return reasons;
    }
    case "file": {
      const reasons = [];
      if (e.exists === true && !obs.value?.exists) reasons.push(`file missing: ${obs.value?.path}`);
      if (e.exists === false && obs.value?.exists) reasons.push(`file unexpectedly exists: ${obs.value?.path}`);
      if (e.contains && !String(obs.value?.content ?? "").includes(e.contains)) {
        reasons.push(`file missing "${e.contains}"`);
      }
      return reasons;
    }
    case "custom":
      return gradeCustomExpect(e, obs, c);
    default:
      return [`unknown expect.kind ${e.kind}`];
  }
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------
function envSkipError(c, error) {
  if (!error) return false;
  if (c.envSkipOn?.includes("notFound") && error.includes("notFound")) return true;
  return ENV_ERROR_RE.test(error);
}

async function executeCase(c, ctx) {
  const t = c.input.type;
  switch (t) {
    case "http_chat":
      return runHttpChat(c);
    case "http_chat_loop":
      return runHttpChatLoop(c);
    case "http_chat_series":
      return runHttpChatSeries(c);
    case "http_chat_parallel":
      return runHttpChatParallel(c);
    case "http_summarize":
      return runHttpSummarize(c);
    case "http":
      return runHttp(c);
    case "tauri_invoke":
      return runTauriInvoke(c, ctx);
    case "tauri_flow":
      return runTauriFlow(c, ctx);
    case "text_intent":
      return runTextIntent(c, ctx);
    case "jev_audio":
      return runJevAudio(c, ctx);
    case "tts_roundtrip":
      return runTtsRoundtrip(c, ctx);
    case "process_check":
      return runProcessCheck(c);
    case "file_check":
      return runFileCheck(c);
    default:
      throw new Error(`unsupported input.type ${t}`);
  }
}

async function runCase(c, ctx) {
  const repeats = REPEAT_OVERRIDE || c.repeat || 1;
  const record = { id: c.id, capability: c.capability, category: c.category, layer: c.layer, diagnostic: Boolean(c.diagnostic) };
  const results = [];
  for (let i = 0; i < repeats; i++) {
    let obs;
    try {
      obs = await executeCase(c, ctx);
    } catch (e) {
      const message = String(e.message ?? e);
      if (envSkipError(c, message) || (c.envSkipOn?.includes("notFound") && message.includes("notFound"))) {
        results.push({ pass: null, skip: "env", reasons: [message], ms: 0 });
        continue;
      }
      results.push({ pass: false, reasons: [message], ms: 0, attribution: c.attribution ?? "executor" });
      continue;
    }
    if (obs.error) {
      const tolerable = c.expect.kind === "custom" && ["tool_rejected", "json_protocol"].includes(c.expect.check);
      if (!tolerable && envSkipError(c, obs.error)) {
        results.push({ pass: null, skip: "env", reasons: [obs.error], ms: obs.ms ?? 0 });
        continue;
      }
      if (!tolerable) {
        results.push({ pass: false, reasons: [obs.error], ms: obs.ms ?? 0, attribution: c.attribution ?? "executor" });
        continue;
      }
      obs.value = { ...(obs.value ?? {}), error: obs.error };
    }
    if (c.envSkipIf && Object.entries(c.envSkipIf).every(([k, want]) => deepGet(obs.value, k) === want)) {
      results.push({ pass: null, skip: "env", reasons: [`envSkipIf ${JSON.stringify(c.envSkipIf)}`], ms: obs.ms ?? 0 });
      continue;
    }
    if (obs.usageBefore != null || obs.usageAfter != null) {
      obs.value = { ...(obs.value ?? {}), __usageBefore: obs.usageBefore, __usageAfter: obs.usageAfter };
    }
    const reasons = await gradeCase(c, obs);
    const entry = { pass: reasons.length === 0, reasons, ms: obs.ms ?? 0 };
    if (obs.__metrics) entry.metrics = obs.__metrics;
    if (!entry.pass) {
      entry.attribution = c.attribution ?? "product";
      const snippet = obs.value?.content ?? obs.value?.summary ?? obs.value?.raw ?? obs.value?.transcript ?? "";
      if (snippet) entry.snippet = String(snippet).slice(0, 200);
      if (DUMP && DUMP.some((p) => c.id.startsWith(p))) {
        entry.value = JSON.stringify(obs.value ?? null).slice(0, 1200);
      }
    }
    results.push(entry);
  }

  const skips = results.filter((r) => r.pass === null).length;
  const real = results.filter((r) => r.pass !== null);
  const pass = skips === results.length ? null : real.every((r) => r.pass);
  record.pass = pass;
  record.skipped = skips;
  record.results = results;
  record.ms = results.map((r) => r.ms).filter((x) => Number.isFinite(x));
  if (pass === false) {
    record.reasons = [...new Set(results.filter((r) => r.pass === false).flatMap((r) => r.reasons ?? []))].slice(0, 6);
  }
  return record;
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------
function summarizeGroup(records) {
  const scored = records.filter((r) => r.pass !== null && !r.diagnostic);
  const passed = scored.filter((r) => r.pass).length;
  const allMs = records.flatMap((r) => r.ms ?? []);
  return {
    cases: records.length,
    scored: scored.length,
    passed,
    failed: scored.length - passed,
    skipped: records.reduce((a, r) => a + (r.skipped ?? 0), 0),
    diagnostic: records.filter((r) => r.diagnostic).length,
    passRate: scored.length ? passed / scored.length : null,
    ci95: scored.length ? wilson(passed, scored.length) : null,
    p50: percentile(allMs, 50),
    p95: percentile(allMs, 95),
  };
}

function groupBy(records, keyFn) {
  const map = new Map();
  for (const r of records) {
    const k = keyFn(r);
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(r);
  }
  return map;
}

function renderMarkdown(report) {
  const lines = [];
  lines.push(`# 综合能力评测结果 ${report.startedAt}`);
  lines.push("");
  lines.push(`机器：${report.env.hostname} · 层：${report.layer} · 套件：${report.suite}`);
  lines.push("");
  lines.push("| 能力 | 用例 | 计分 | 通过 | 失败 | 跳过 | 通过率 | 95% CI | P50 | P95 |");
  lines.push("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|");
  for (const [cap, recs] of groupBy(report.records, (r) => r.capability)) {
    const s = summarizeGroup(recs);
    lines.push(
      `| ${cap} | ${s.cases} | ${s.scored} | ${s.passed} | ${s.failed} | ${s.skipped} | ` +
        `${s.passRate == null ? "-" : (s.passRate * 100).toFixed(1) + "%"} | ` +
        `${s.ci95 ? (s.ci95[0] * 100).toFixed(0) + "–" + (s.ci95[1] * 100).toFixed(0) + "%" : "-"} | ` +
        `${s.p50 ?? "-"} | ${s.p95 ?? "-"} |`,
    );
  }
  const total = summarizeGroup(report.records);
  lines.push(
    `| **合计** | ${total.cases} | ${total.scored} | ${total.passed} | ${total.failed} | ${total.skipped} | ` +
      `${total.passRate == null ? "-" : (total.passRate * 100).toFixed(1) + "%"} | ` +
      `${total.ci95 ? (total.ci95[0] * 100).toFixed(0) + "–" + (total.ci95[1] * 100).toFixed(0) + "%" : "-"} | ` +
      `${total.p50 ?? "-"} | ${total.p95 ?? "-"} |`,
  );
  const diag = report.records.filter((r) => r.diagnostic);
  if (diag.length) {
    lines.push("");
    lines.push(`诊断项（不计入通过率）：${diag.map((r) => `${r.id}=${r.pass ? "pass" : "fail"}`).join("，")}`);
  }
  const failures = report.records.filter((r) => r.pass === false);
  if (failures.length) {
    lines.push("");
    lines.push("## 失败用例");
    lines.push("");
    lines.push("| 用例 | 归因 | 原因 |");
    lines.push("|---|---|---|");
    for (const r of failures) {
      const attribution = r.results.find((x) => x.pass === false)?.attribution ?? "-";
      lines.push(`| ${r.id} | ${attribution} | ${(r.reasons ?? []).join("；").replaceAll("|", "\\|")} |`);
    }
  }
  const skips = report.records.filter((r) => r.pass === null);
  if (skips.length) {
    lines.push("");
    lines.push("## 环境跳过");
    lines.push("");
    for (const r of skips) lines.push(`- ${r.id}：${(r.results.find((x) => x.pass === null)?.reasons ?? []).join("；")}`);
  }
  return lines.join("\n");
}

function compareBaseline(report, baseline) {
  if (!baseline?.records) return null;
  const prev = new Map(baseline.records.map((r) => [r.id, r]));
  const regressed = [];
  const fixed = [];
  for (const r of report.records) {
    const p = prev.get(r.id);
    if (!p || p.pass === null || r.pass === null) continue;
    if (p.pass === true && r.pass === false) regressed.push(r.id);
    if (p.pass === false && r.pass === true) fixed.push(r.id);
  }
  return { regressed, fixed };
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
const allCases = await loadCases();
const errors = await validateCases(allCases);
if (errors.length) {
  console.error("schema/引用校验失败：");
  for (const e of errors) console.error(" -", e);
  process.exit(1);
}

const cases = selectCases(allCases);
const byCapability = groupBy(cases, (c) => c.capability);
if (DRY_RUN) {
  const counts = [...byCapability.entries()].map(([k, v]) => `${k}=${v.length}`).join(" · ");
  const layers = [...groupBy(cases, (c) => c.layer).entries()].map(([k, v]) => `${k}=${v.length}`).join(" · ");
  console.log(`dry-run OK: ${cases.length} cases (${counts}) | ${layers}`);
  console.log(`intent rows available: ${(await loadIntentRows()).length}`);
  const audio = await loadAudioManifest();
  console.log(`audio fixtures: ${(audio.items ?? []).length}`);
  process.exit(0);
}

const ctx = { cdp: null };
const started = new Date();
const report = {
  startedAt: started.toISOString(),
  suite: SUITE,
  layer: LAYER,
  only: ONLY,
  base: BASE,
  cdp: CDP_BASE,
  env: {
    hostname: process.env.COMPUTERNAME ?? "unknown",
    node: process.version,
    platform: process.platform,
    baseline: BASELINE || null,
  },
  records: [],
};

const layerOf = (c) => c.layer;
const needApp = cases.some((c) => layerOf(c) === "app");
if (needApp) {
  try {
    ctx.cdp = await Cdp.connect();
    console.log(`app layer: CDP ${CDP_BASE} -> ${ctx.cdp.url}`);
  } catch (e) {
    console.error(`app 层不可用：${e.message}`);
    process.exit(1);
  }
}

let index = 0;
for (const c of cases) {
  index += 1;
  const record = await runCase(c, ctx);
  report.records.push(record);
  const mark = record.pass === null ? "SKIP" : record.pass ? "PASS" : "FAIL";
  const extra = record.pass === false ? ` | ${(record.reasons ?? []).join("; ").slice(0, 160)}` : "";
  if (record.pass === false || VERBOSE || record.pass === null) {
    console.log(`[${index}/${cases.length}] ${mark} ${c.id}${extra}`);
  }
}

ctx.cdp?.close();

const total = summarizeGroup(report.records);
report.markdown = renderMarkdown(report);
if (BASELINE) {
  try {
    const baseline = JSON.parse(await readFile(BASELINE, "utf8"));
    report.baseline = compareBaseline(report, baseline);
  } catch (e) {
    console.error(`baseline 读取失败：${e.message}`);
  }
}

await mkdir(RESULTS_ROOT, { recursive: true });
const stamp = started.toISOString().replace(/[:.]/g, "-");
const outPath = OUT || join(RESULTS_ROOT, `run-${stamp}.json`);
await writeFile(outPath, JSON.stringify(report, null, 2), "utf8");

console.log("");
console.log(report.markdown);
if (report.baseline) {
  console.log("");
  console.log(`baseline: regressed=${report.baseline.regressed.length} fixed=${report.baseline.fixed.length}`);
  if (report.baseline.regressed.length) console.log(`  regressed: ${report.baseline.regressed.join(", ")}`);
  if (report.baseline.fixed.length) console.log(`  fixed: ${report.baseline.fixed.join(", ")}`);
}
console.log("");
console.log(`result json: ${outPath}`);
process.exit(total.failed > 0 ? 1 : 0);
