// Shared plumbing for the RWKV task-level benchmark (bench.mjs).
//
// Design goals:
// - deterministic checks by default (tool name / JSON args / facts / format),
// - one HTTP path for every request (the production gateway on 127.0.0.1:2100),
// - no hidden retries: a failed request is a failed case, not a flaky pass.
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const EVAL_ROOT = fileURLToPath(new URL(".", import.meta.url));
export const BASE = process.env.AI00X_EVAL_BASE ?? "http://127.0.0.1:2100";
export const CHAT_URL = `${BASE}/ai00-internal/llm/v1/chat/completions`;
export const SUMMARIZE_URL = `${BASE}/ai00-internal/text/summarize`;
export const TOKEN =
  process.env.AI00_S_INTERNAL_TOKEN ??
  "7f3a9b2e8c1d4a6f5b0e9c2d7a4f1b8e6c3a9d2f7b4e1c8a5d0f3b6e9c2a7d4f1";
export const PLUGIN = "@ai00-x/dsh-tools";

/** Production worker persona (same text as the research-worker system prompt). */
export const WORKER_SYSTEM =
  "You are a local READ-ONLY worker dispatched by the Ai00-X orchestrator.\n" +
  "Use glob/grep to locate things and read/read_image to inspect them. For a long file, or when the brief asks for a summary or specific facts, call ai00_text_summarize with `path` (relative to your working directory) and `focus` = the concrete question — the host does the chunked summary locally, so never read a long file into context first.\n" +
  "Never write or modify files, never run commands.";

const readImageTool = {
  type: "function",
  function: {
    name: "read_image",
    description: "Read an image file (png/jpg/webp) from the local filesystem for visual inspection.",
    parameters: {
      type: "object",
      properties: { file_path: { type: "string" } },
      required: ["file_path"],
    },
  },
};

const readTool = {
  type: "function",
  function: {
    name: "read",
    description: "Read a text file from the local filesystem. Returns numbered lines.",
    parameters: {
      type: "object",
      properties: {
        file_path: { type: "string", description: "Path relative to the working directory" },
        offset: { type: "number", description: "1-based line to start at" },
        limit: { type: "number", description: "Number of lines to read" },
      },
      required: ["file_path"],
    },
  },
};

const globTool = {
  type: "function",
  function: {
    name: "glob",
    description: "Find files by glob pattern, e.g. '**/*.ts' or 'docs/*.md'.",
    parameters: {
      type: "object",
      properties: { pattern: { type: "string" } },
      required: ["pattern"],
    },
  },
};

const grepTool = {
  type: "function",
  function: {
    name: "grep",
    description: "Search file contents with a regular expression; `include` restricts the file glob.",
    parameters: {
      type: "object",
      properties: {
        pattern: { type: "string" },
        include: { type: "string", description: "File glob such as '*.rs' or 'docs/**'" },
      },
      required: ["pattern"],
    },
  },
};

const summarizeTool = {
  type: "function",
  function: {
    name: "ai00_text_summarize",
    description:
      "Summarize a long text entirely LOCALLY (no remote model): short texts in one pass; long texts are chunked and summarized with concurrent local map-reduce. Use this for article/paper/document summarization. For a file on disk pass {path} instead of inlining the text — the host reads it from your working directory (never copy long content into arguments). Optional 'focus' steers the summary toward a concrete question or facts (e.g. '性能数据', '暗号'); for fact extraction always pass focus.",
    parameters: {
      type: "object",
      properties: {
        text: { type: "string", description: "Full text to summarize. Alternative to path." },
        path: { type: "string", description: "Path of a text file to summarize; prefer this for long files." },
        focus: { type: "string", description: "Optional aspect or fact to focus on." },
        max_length: { type: "number", description: "Target summary length in chars (50-4000, default 500)." },
      },
    },
  },
};

const writeTool = {
  type: "function",
  function: {
    name: "write",
    description: "Create or overwrite a file.",
    parameters: {
      type: "object",
      properties: {
        file_path: { type: "string" },
        content: { type: "string" },
      },
      required: ["file_path", "content"],
    },
  },
};

export const TOOLSETS = {
  worker: [readTool, globTool, grepTool, readImageTool, summarizeTool],
  readOnly: [readTool, globTool, grepTool, readImageTool],
  summarizeOnly: [summarizeTool],
  write: [writeTool, readTool],
  none: null,
};

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

export function headers(sid) {
  return {
    "content-type": "application/json",
    "x-ai00-internal-token": TOKEN,
    "x-ai00-plugin-id": PLUGIN,
    "x-ai00-session-id": sid,
  };
}

/** Parse an SSE response into content / tool_calls / usage / error / finish_reason. */
export function parseSse(raw) {
  let content = "";
  const toolCalls = [];
  let usage = null;
  let error = null;
  let finish = null;
  for (const line of raw.split("\n")) {
    if (!line.startsWith("data:")) continue;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") continue;
    let j;
    try {
      j = JSON.parse(payload);
    } catch {
      continue;
    }
    if (j.error) error = j.error;
    if (j.usage) usage = j.usage;
    const ch = j.choices?.[0];
    if (!ch) continue;
    if (ch.finish_reason) finish = ch.finish_reason;
    const piece = ch.delta?.content;
    if (piece) content += piece;
    const tc = ch.delta?.tool_calls;
    if (Array.isArray(tc)) toolCalls.push(...tc);
  }
  return { content, toolCalls, usage, error, finish };
}

/** Accept both SSE and a plain OpenAI JSON body (remote judge may not stream). */
export function parseResponse(raw) {
  const t = String(raw ?? "").trim();
  if (t.startsWith("{")) {
    try {
      const j = JSON.parse(t);
      const ch = j.choices?.[0];
      return {
        content: ch?.message?.content ?? "",
        toolCalls: ch?.message?.tool_calls ?? [],
        usage: j.usage ?? null,
        error: j.error ?? null,
        finish: ch?.finish_reason ?? null,
      };
    } catch {}
  }
  return parseSse(raw);
}

export async function chat({
  messages,
  maxTokens = 256,
  tools,
  stop,
  stream = false,
  sid,
  topK,
  responseFormat,
  model = "rwkv-local",
}) {
  const body = { model, messages, max_tokens: maxTokens, stream, temperature: 0 };
  if (tools) body.tools = tools;
  if (stop) body.stop = stop;
  if (Number.isFinite(topK)) body.top_k = topK;
  if (responseFormat) body.response_format = responseFormat;
  const t0 = performance.now();
  const res = await fetch(CHAT_URL, {
    method: "POST",
    headers: headers(sid ?? `bench-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`),
    body: JSON.stringify(body),
  });
  const raw = await res.text();
  return { status: res.status, ms: Math.round(performance.now() - t0), raw, ...parseResponse(raw) };
}

/** Call the host summarize endpoint. `text` and `path` are mutually exclusive. */
export async function summarize({ text, path, cwd, focus, maxLength = 300 }) {
  const body = {};
  if (text != null) body.text = text;
  if (path != null) body.path = path;
  if (cwd != null) body.cwd = cwd;
  if (focus != null && String(focus).trim()) body.focus = String(focus).trim();
  body.max_length = maxLength;
  const t0 = performance.now();
  const res = await fetch(SUMMARIZE_URL, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-ai00-internal-token": TOKEN,
    },
    body: JSON.stringify(body),
  });
  const raw = await res.text();
  const ms = Math.round(performance.now() - t0);
  let json = null;
  try {
    json = JSON.parse(raw);
  } catch {}
  return { status: res.status, ms, raw, json, summary: String(json?.summary ?? ""), degraded: Boolean(json?.degraded) };
}

export function cachedTokens(usage) {
  return usage?.prompt_tokens_details?.cached_tokens ?? usage?.cached_prompt ?? 0;
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const fixtureCache = new Map();

/** Load `fixtures/manifest.json` and return the entry for one file. */
export async function loadManifest() {
  const raw = await readFile(join(EVAL_ROOT, "fixtures", "manifest.json"), "utf8");
  return JSON.parse(raw);
}

export async function loadFixture(name) {
  if (fixtureCache.has(name)) return fixtureCache.get(name);
  const text = await readFile(join(EVAL_ROOT, "fixtures", name), "utf8");
  fixtureCache.set(name, text);
  return text;
}

export function sha256(text) {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

/** Cut at a paragraph boundary near `chars` so generated material does not end mid-sentence. */
export function sliceClean(text, chars) {
  if (text.length <= chars) return text;
  const head = text.slice(0, chars);
  const cut = head.lastIndexOf("\n");
  return cut > chars * 0.6 ? head.slice(0, cut) : head;
}

// ---------------------------------------------------------------------------
// Text checks (deterministic)
// ---------------------------------------------------------------------------

/**
 * Match normalization: NFKC + lowercase + all whitespace removed.
 * Chinese facts survive a model that inserts spaces between characters;
 * English facts survive case folding.
 */
export function normMatch(s) {
  return String(s ?? "")
    .normalize("NFKC")
    .toLowerCase()
    .replace(/\s+/g, "");
}

function normPath(s) {
  return String(s ?? "").replace(/\\/g, "/").replace(/^(\.\/)+/, "");
}

function normQuote(s) {
  return String(s ?? "")
    .normalize("NFKC")
    .replace(/[\s"'“”‘’「」『』]/g, "");
}

export function hasRoleLeak(text) {
  return /User:|Assistant:|System:|Instruction:|Response:/.test(text);
}

export function hasSpecialLeak(text) {
  return /<\/?(?:assistant|user)>|<\|/.test(text);
}

export function hasReplacement(text) {
  return String(text ?? "").includes("\uFFFD");
}

/** Three or more consecutive repetitions of an identical 6-40 char chunk. */
export function hasDegeneration(text) {
  if (/([\s\S]{6,40}?)\1{2,}/.test(text)) return true;
  const lines = String(text ?? "")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  let run = 1;
  for (let i = 1; i < lines.length; i++) {
    if (lines[i] === lines[i - 1]) {
      run += 1;
      if (run >= 3) return true;
    } else {
      run = 1;
    }
  }
  return false;
}

function cjkRatio(text) {
  const cjk = (text.match(/[\u3400-\u9fff]/g) ?? []).length;
  const latin = (text.match(/[A-Za-z]/g) ?? []).length;
  return cjk / Math.max(1, cjk + latin);
}

function latinRatio(text) {
  const cjk = (text.match(/[\u3400-\u9fff]/g) ?? []).length;
  const latin = (text.match(/[A-Za-z]/g) ?? []).length;
  return latin / Math.max(1, cjk + latin);
}

/**
 * Grade a final answer against a declarative expectation:
 * { contains[], absent[], minLen, maxLen, lang, oneLine, listItems, json, verbatim }
 * Leak / replacement / degeneration invariants are on unless explicitly disabled.
 */
export function checkText(text, expect = {}, material = null) {
  const reasons = [];
  const t = String(text ?? "").trim();
  if (!t) return ["empty content"];
  if (expect.noLeak !== false && hasRoleLeak(t)) reasons.push("role marker leak");
  if (expect.noSpecial !== false && hasSpecialLeak(t)) reasons.push("special token leak");
  if (expect.noReplacement !== false && hasReplacement(t)) reasons.push("U+FFFD in content");
  if (expect.noDegeneration !== false && hasDegeneration(t)) reasons.push("degenerate repetition");

  const norm = normMatch(t);
  for (const s of expect.contains ?? []) {
    if (!norm.includes(normMatch(s))) reasons.push(`missing "${s}"`);
  }
  for (const group of expect.containsAny ?? []) {
    if (!group.some((s) => norm.includes(normMatch(s)))) {
      reasons.push(`missing any of [${group.join(" | ")}]`);
    }
  }
  for (const s of expect.absent ?? []) {
    if (norm.includes(normMatch(s))) reasons.push(`leaked "${s}"`);
  }
  if (expect.minLen != null && t.length < expect.minLen) reasons.push(`too short (${t.length}<${expect.minLen})`);
  if (expect.maxLen != null && t.length > expect.maxLen) reasons.push(`too long (${t.length}>${expect.maxLen})`);
  if (expect.oneLine && /\r?\n/.test(t)) reasons.push("not one line");
  if (expect.lang === "zh" && cjkRatio(t) < 0.25) reasons.push(`not Chinese (cjk=${cjkRatio(t).toFixed(2)})`);
  if (expect.lang === "en" && latinRatio(t) < 0.8) reasons.push(`not English (latin=${latinRatio(t).toFixed(2)})`);
  if (expect.listItems?.min != null) {
    const n = t.split("\n").filter((l) => /^\s*(?:[-*•]|\d+[.)、])\s+\S/.test(l)).length;
    if (n < expect.listItems.min) reasons.push(`list items ${n}<${expect.listItems.min}`);
  }
  if (expect.json) {
    let obj = null;
    const fenced = t.match(/```(?:json)?\s*([\s\S]*?)```/i);
    try {
      obj = JSON.parse((fenced ? fenced[1] : t).trim());
    } catch {}
    if (!obj || typeof obj !== "object") {
      reasons.push("not JSON");
    } else {
      for (const [key, type] of Object.entries(expect.json)) {
        const v = obj[key];
        const wantArray = type === "array" || type === "array>=1";
        if (wantArray ? !Array.isArray(v) : typeof v !== type) {
          reasons.push(`json.${key} is not ${type}`);
        } else if (type === "array>=1" && v.length < 1) {
          reasons.push(`json.${key} is empty`);
        }
      }
    }
  }
  if (expect.verbatim && material != null) {
    if (!normQuote(material).includes(normQuote(t))) reasons.push("not verbatim from material");
  }
  return reasons;
}

// ---------------------------------------------------------------------------
// Tool-call checks (deterministic)
// ---------------------------------------------------------------------------

function checkArg(field, value, spec) {
  const present = value !== undefined && value !== null && String(value).trim() !== "";
  if (spec?.optional && !present) return [];
  if (spec?.absent) {
    return present ? [`${field} should be absent`] : [];
  }
  if (!present) return [`missing ${field}`];
  const raw = String(value);
  const s = field.includes("path") || field === "include" ? normPath(raw) : raw;
  const reasons = [];
  if (spec?.nonEmpty && !raw.trim()) reasons.push(`${field} is empty`);
  if (spec?.equals != null) {
    const ok = typeof spec.equals === "number" ? Number(value) === spec.equals : s === String(spec.equals);
    if (!ok) reasons.push(`${field}=${raw.slice(0, 60)} != ${spec.equals}`);
  }
  if (spec?.contains != null && !normMatch(s).includes(normMatch(spec.contains))) {
    reasons.push(`${field} missing "${spec.contains}"`);
  }
  if (spec?.endswith != null && !normPath(s).endsWith(normPath(spec.endswith))) {
    reasons.push(`${field} not endswith "${spec.endswith}" (${raw.slice(0, 80)})`);
  }
  if (spec?.startswith != null && !normPath(s).startsWith(normPath(spec.startswith))) {
    reasons.push(`${field} not startswith "${spec.startswith}"`);
  }
  if (spec?.regex != null) {
    try {
      if (!new RegExp(spec.regex, "i").test(raw)) reasons.push(`${field} !~ /${spec.regex}/`);
    } catch {
      reasons.push(`bad regex in case spec: ${spec.regex}`);
    }
  }
  if (spec?.oneOf != null && !spec.oneOf.some((x) => normMatch(x) === normMatch(s))) {
    reasons.push(`${field} not oneOf [${spec.oneOf.join(", ")}]`);
  }
  if (spec?.min != null && Number(value) < spec.min) reasons.push(`${field}<${spec.min}`);
  if (spec?.max != null && Number(value) > spec.max) reasons.push(`${field}>${spec.max}`);
  return reasons;
}

export function checkToolCall(call, expect) {
  const reasons = [];
  const name = call?.function?.name;
  if (name !== expect.tool) reasons.push(`tool=${name} expected ${expect.tool}`);
  let args = {};
  const rawArgs = call?.function?.arguments;
  if (typeof rawArgs === "string") {
    try {
      args = JSON.parse(rawArgs);
    } catch {
      return { ok: false, reasons: [`arguments not JSON: ${String(rawArgs).slice(0, 80)}`], name, args: null };
    }
  } else if (rawArgs && typeof rawArgs === "object") {
    args = rawArgs;
  } else {
    return { ok: false, reasons: ["arguments missing"], name, args: null };
  }
  for (const [field, spec] of Object.entries(expect.args ?? {})) {
    reasons.push(...checkArg(field, args[field], spec));
  }
  return { ok: reasons.length === 0, reasons, name, args };
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

/** Wilson score interval for a binomial proportion. */
export function wilson(k, n, z = 1.96) {
  if (n === 0) return [0, 1];
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

export function percentile(values, p) {
  const xs = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (xs.length === 0) return null;
  const idx = Math.min(xs.length - 1, Math.max(0, Math.ceil((p / 100) * xs.length) - 1));
  return xs[idx];
}

function choose(n, k) {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
}

/** Two-sided exact McNemar test from discordant pair counts. */
export function mcnemarExact(b, c) {
  const n = b + c;
  if (n === 0) return { b, c, p: 1 };
  const k = Math.min(b, c);
  let sum = 0;
  for (let i = 0; i <= k; i++) sum += choose(n, i);
  const p = Math.min(1, (2 * sum) / 2 ** n);
  return { b, c, p };
}

export function extractJson(text) {
  const t = String(text ?? "").trim();
  const fenced = t.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const body = fenced ? fenced[1] : t;
  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");
  if (start < 0 || end <= start) return null;
  try {
    return JSON.parse(body.slice(start, end + 1));
  } catch {
    return null;
  }
}
