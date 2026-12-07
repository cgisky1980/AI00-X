#!/usr/bin/env node
// RWKV task-level benchmark: real production roles, declarative cases, deterministic grading.
//
// Usage:
//   node test/rwkv-eval/bench.mjs --dry-run              # validate datasets/fixtures, no model calls
//   node test/rwkv-eval/bench.mjs --suite=quick          # ~10 min smoke
//   node test/rwkv-eval/bench.mjs --suite=standard       # ~30 min model swap gate
//   node test/rwkv-eval/bench.mjs --suite=full --out=r.json
//   node test/rwkv-eval/bench.mjs --label=g1m-2.9b-1130-int8 --baseline=old.json
//
// Groups (production roles):
//   tools     — worker tool choice + JSON arguments (read/glob/grep/read_image/summarize)
//   summary   — long-doc summarize (single/chunked, focus, facts) + optional model judge
//   generate  — short local generation (expand/title/format/extract/JSON/English)
//   loop      — multi-step tool loop (tool result -> next step -> final answer)
//   systems   — harness invariants (bad input, stop, cache, isolation); excluded from model score
//
// Determinism: temperature=0, greedy tool rounds, no retries. A case passes only if every
// repeat passes. Summary faithfulness (1-5) is reported separately and never decides pass/fail.
import { randomUUID } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import {
  BASE,
  CHAT_URL,
  TOKEN,
  WORKER_SYSTEM,
  TOOLSETS,
  EVAL_ROOT,
  cachedTokens,
  chat,
  checkText,
  checkToolCall,
  hasReplacement,
  hasRoleLeak,
  hasSpecialLeak,
  headers,
  loadFixture,
  loadManifest,
  mcnemarExact,
  normMatch,
  percentile,
  sha256,
  sliceClean,
  summarize,
  wilson,
} from "./lib.mjs";
import { JUDGE_MODEL, judgeSummary } from "./judge.mjs";

const DATASET_FILES = ["tools.jsonl", "summary.jsonl", "generate.jsonl", "loop.jsonl", "systems.jsonl"];
const GROUPS = new Set(["tools", "summary", "generate", "loop", "systems"]);
const SUITE_RANK = { quick: 0, standard: 1, full: 2 };
const ACTION_OF_GROUP = {
  tools: "chat",
  summary: "summarize",
  generate: "chat",
  loop: "loop",
  systems: "custom",
};
const CUSTOM_CHECKS = new Set([
  "bad_json",
  "stop",
  "tools_nonarray",
  "empty_messages",
  "session_cache",
  "parallel",
]);

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

const argv = process.argv.slice(2);
const arg = (name, dflt) => {
  const hit = argv.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : dflt;
};
const hasFlag = (name) => argv.includes(`--${name}`);
const listArg = (name) =>
  arg(name, "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

const SUITE = arg("suite", "standard");
const ONLY = listArg("only");
const ID_PREFIX = listArg("id");
const REPEATS = Math.max(1, Number(arg("repeats", "1")) || 1);
const JUDGE_MODE = arg("judge", "auto"); // auto | on | off
const LABEL = arg("label", "");
const BASELINE = arg("baseline", "");
const OUT = arg("out", "");
const AS_JSON = hasFlag("json");
const DRY_RUN = hasFlag("dry-run");
const LIST = hasFlag("list");
const GATE = Number(arg("gate", ""));

if (!(SUITE in SUITE_RANK)) {
  console.error(`bad --suite=${SUITE} (quick|standard|full)`);
  process.exit(2);
}
if (!["auto", "on", "off"].includes(JUDGE_MODE)) {
  console.error(`bad --judge=${JUDGE_MODE} (auto|on|off)`);
  process.exit(2);
}

// ---------------------------------------------------------------------------
// Dataset loading / validation
// ---------------------------------------------------------------------------

async function loadDataset() {
  const cases = [];
  for (const file of DATASET_FILES) {
    const raw = await readFile(join(EVAL_ROOT, "datasets", file), "utf8");
    const lines = raw.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith("//")) continue;
      let c;
      try {
        c = JSON.parse(line);
      } catch (e) {
        throw new Error(`${file}:${i + 1} invalid JSON: ${e.message}`);
      }
      c.__source = `${file}:${i + 1}`;
      cases.push(c);
    }
  }
  return cases;
}

async function verifyFixtures() {
  const manifest = await loadManifest();
  const names = new Set();
  const errors = [];
  for (const f of manifest.fixtures) {
    const text = await loadFixture(f.file);
    names.add(f.file);
    if (text.length !== f.chars) errors.push(`${f.file}: chars ${text.length} != manifest ${f.chars}`);
    if (sha256(text) !== f.sha256) errors.push(`${f.file}: sha256 mismatch (fixture edited?)`);
  }
  return { names, errors };
}

function validateCase(c, fixtures) {
  const e = [];
  const where = c.__source ?? c.id ?? "?";
  if (!c.id || typeof c.id !== "string") e.push("missing id");
  if (!GROUPS.has(c.group)) e.push(`bad group ${c.group}`);
  if (!(c.suite in SUITE_RANK)) e.push(`bad suite ${c.suite}`);
  if (c.action !== ACTION_OF_GROUP[c.group]) e.push(`action ${c.action} != ${ACTION_OF_GROUP[c.group]}`);
  if (!c.input || typeof c.input !== "object") e.push("missing input");
  if (c.action === "chat") {
    if (!c.input?.user && !c.input?.messages) e.push("chat needs input.user or input.messages");
    if (c.input?.tools && !(c.input.tools in TOOLSETS)) e.push(`unknown toolset ${c.input.tools}`);
    if (c.expect?.kind === "tool" && !c.expect.tool) e.push("tool expect needs .tool");
    const exp = c.expect ?? {};
    const hasCheck =
      Boolean(exp.contains?.length) ||
      Boolean(exp.containsAny?.length) ||
      exp.minLen != null ||
      Boolean(exp.listItems) ||
      Boolean(exp.json) ||
      Boolean(exp.verbatim);
    if (exp.kind === "content" && !hasCheck) {
      e.push("content expect needs contains/containsAny/minLen/listItems/json/verbatim");
    }
    if (!["tool", "content"].includes(exp.kind)) e.push(`bad chat expect.kind ${exp.kind}`);
  }
  if (c.action === "summarize") {
    if (!c.input?.fixture) e.push("summarize needs input.fixture");
    else if (!fixtures.has(c.input.fixture)) e.push(`unknown fixture ${c.input.fixture}`);
    if (!(c.expect?.facts?.length > 0) && !(c.expect?.factsAny?.length > 0)) {
      e.push("summarize needs expect.facts or expect.factsAny");
    }
  }
  if (c.action === "loop") {
    const steps = c.input?.steps;
    if (!Array.isArray(steps) || steps.length < 2) e.push("loop needs >=2 steps");
    else {
      const last = steps[steps.length - 1];
      if (last.expect?.kind !== "content") e.push("loop last step must be content");
      for (const [i, s] of steps.entries()) {
        if (!["tool", "content"].includes(s.expect?.kind)) e.push(`step${i} bad expect.kind`);
        if (s.expect?.kind === "tool" && i === steps.length - 1) e.push(`step${i} tool without follow-up`);
      }
      if (!c.input?.user && !c.input?.messages) e.push("loop needs input.user or input.messages");
    }
  }
  if (c.action === "custom" && !CUSTOM_CHECKS.has(c.check)) e.push(`unknown check ${c.check}`);
  if (c.input?.material) {
    if (!fixtures.has(c.input.material.fixture)) e.push(`unknown material fixture ${c.input.material.fixture}`);
    if (!(c.input.material.chars > 0)) e.push("material.chars missing");
  }
  return e.map((x) => `${where}: ${x}`);
}

function selectCases(cases) {
  const rank = SUITE_RANK[SUITE];
  return cases.filter((c) => {
    if (SUITE_RANK[c.suite] > rank) return false;
    if (ONLY.length && !ONLY.includes(c.group)) return false;
    if (ID_PREFIX.length && !ID_PREFIX.some((p) => c.id.startsWith(p))) return false;
    return true;
  });
}

// ---------------------------------------------------------------------------
// Case execution
// ---------------------------------------------------------------------------

async function resolveMaterial(input) {
  if (!input?.material) return null;
  const text = await loadFixture(input.material.fixture);
  const start = input.material.start ?? 0;
  return sliceClean(text.slice(start), input.material.chars);
}

function fill(template, material) {
  return material == null ? String(template ?? "") : String(template ?? "").replaceAll("{{material}}", material);
}

function messagesFor(input, material) {
  if (Array.isArray(input.messages)) {
    return input.messages.map((m) => ({ ...m, content: m.content == null ? m.content : fill(m.content, material) }));
  }
  const msgs = [];
  if (input.system) {
    msgs.push({
      role: "system",
      content: input.system === "worker" ? WORKER_SYSTEM : fill(input.system, material),
    });
  }
  if (input.user) msgs.push({ role: "user", content: fill(input.user, material) });
  return msgs;
}

function toolsFor(input) {
  if (!input?.tools || input.tools === "none") return undefined;
  const tools = TOOLSETS[input.tools];
  if (!tools) throw new Error(`unknown toolset ${input.tools}`);
  return tools;
}

function requestOf(input, messages, extra = {}) {
  return {
    messages,
    maxTokens: input.maxTokens ?? 256,
    tools: toolsFor(input),
    model: input.model ?? "rwkv-local",
    stop: input.stop,
    topK: input.topK,
    ...extra,
  };
}

function failure(reason, ms = 0, extra = {}) {
  return { ok: false, reasons: Array.isArray(reason) ? reason : [reason], ms, ...extra };
}

async function runChatCase(c) {
  const material = await resolveMaterial(c.input);
  const messages = messagesFor(c.input, material);
  const r = await chat(requestOf(c.input, messages));
  if (r.status !== 200) return failure(`http ${r.status}`, r.ms, { snippet: r.raw.slice(0, 120) });
  if (r.error) return failure(`gateway error: ${String(r.error.message ?? r.error).slice(0, 120)}`, r.ms);
  if (c.expect.kind === "tool") {
    if (!r.toolCalls.length) return failure("no tool_calls", r.ms, { snippet: r.content.slice(0, 100) });
    const grade = checkToolCall(r.toolCalls[0], c.expect);
    if (c.expect.oneCall !== false && r.toolCalls.length > 1) {
      grade.reasons.push(`multiple tool calls (${r.toolCalls.length})`);
    }
    return {
      ok: grade.ok,
      reasons: grade.reasons,
      ms: r.ms,
      tool: grade.name,
      note: `tool=${grade.name} args=${JSON.stringify(grade.args ?? {}).slice(0, 160)}`,
    };
  }
  if (r.toolCalls.length) {
    return failure(`unexpected tool call: ${r.toolCalls.map((x) => x.function?.name).join(",")}`, r.ms);
  }
  const reasons = checkText(r.content, c.expect, material);
  return { ok: reasons.length === 0, reasons, ms: r.ms, snippet: r.content.slice(0, 120) };
}

/** Markers are only a leak when the source itself does not contain them (meta docs discuss them). */
function sourceAwareMarkerReasons(summary, source) {
  const reasons = [];
  const roles = summary.match(/(?:User|Assistant|System|Instruction|Response):/g) ?? [];
  for (const m of new Set(roles)) {
    if (!source.includes(m)) reasons.push(`role marker leak: ${m}`);
  }
  const specials = summary.match(/<\/?(?:assistant|user)>|<\|[A-Za-z_]*\|?/g) ?? [];
  for (const m of new Set(specials)) {
    if (!source.includes(m)) reasons.push(`special token leak: ${m}`);
  }
  return reasons;
}

async function runSummaryCase(c, judgeState) {
  const source = await loadFixture(c.input.fixture);
  // path form exercises the production worker route (host reads cwd-relative file).
  const r = c.input.path
    ? await summarize({
        path: c.input.path,
        cwd: join(EVAL_ROOT, "fixtures"),
        focus: c.input.focus,
        maxLength: c.input.maxLength ?? 300,
      })
    : await summarize({
        text: source,
        focus: c.input.focus,
        maxLength: c.input.maxLength ?? 300,
      });
  if (r.status !== 200) return failure(`http ${r.status}`, r.ms, { snippet: r.raw.slice(0, 120) });
  if (!r.summary.trim()) return failure("empty summary", r.ms);
  const reasons = checkText(r.summary, { ...c.expect, noLeak: false, noSpecial: false });
  reasons.push(...sourceAwareMarkerReasons(r.summary, source));
  const norm = normMatch(r.summary);
  for (const fact of c.expect.facts ?? []) {
    if (!norm.includes(normMatch(fact))) reasons.push(`fact missing: ${fact}`);
  }
  for (const group of c.expect.factsAny ?? []) {
    if (!group.some((fact) => norm.includes(normMatch(fact)))) {
      reasons.push(`fact group missing: ${group.join(" | ")}`);
    }
  }
  const out = {
    ok: reasons.length === 0,
    reasons,
    ms: r.ms,
    degraded: r.degraded,
    snippet: r.summary.slice(0, 120),
    note: `len=${r.summary.length} degraded=${r.degraded}`,
  };
  if (c.expect.judge !== false && judgeState.mode !== "off") {
    out.judge = await judgeSummary({
      source,
      summary: r.summary,
      focus: c.input.focus,
      model: judgeState.model,
    });
    if (!out.judge.ok && judgeState.mode === "auto") {
      judgeState.mode = "off";
      judgeState.reason = out.judge.reason;
    }
  }
  return out;
}

async function runLoopCase(c) {
  const material = await resolveMaterial(c.input);
  const messages = messagesFor(c.input, material);
  const rows = [];
  for (const [i, step] of c.input.steps.entries()) {
    const r = await chat(requestOf(c.input, messages));
    if (r.status !== 200) return failure(`step${i}: http ${r.status}`, r.ms, { step: i });
    if (r.error) return failure(`step${i}: gateway error`, r.ms, { step: i });
    if (step.expect.kind === "tool") {
      if (!r.toolCalls.length) {
        return failure(`step${i}: no tool_calls`, r.ms, { step: i, snippet: r.content.slice(0, 100) });
      }
      const grade = checkToolCall(r.toolCalls[0], step.expect);
      if (!grade.ok) return failure(grade.reasons.map((x) => `step${i}: ${x}`), r.ms, { step: i });
      if (step.toolResult != null) {
        const call = r.toolCalls[0];
        messages.push({
          role: "assistant",
          content: r.content || null,
          tool_calls: [
            {
              id: call.id ?? `call_${i}`,
              type: "function",
              function: { name: call.function?.name, arguments: call.function?.arguments },
            },
          ],
        });
        messages.push({
          role: "tool",
          tool_call_id: call.id ?? `call_${i}`,
          content: String(step.toolResult),
        });
      }
      rows.push({ tool: grade.name, ms: r.ms });
      continue;
    }
    // content step = final answer
    if (r.toolCalls.length && step.expect.allowToolCalls !== true) {
      return failure(
        `step${i}: unexpected tool call ${r.toolCalls.map((x) => x.function?.name).join(",")}`,
        r.ms,
        { step: i }
      );
    }
    const reasons = checkText(r.content, step.expect, material);
    return {
      ok: reasons.length === 0,
      reasons: reasons.map((x) => `step${i}: ${x}`),
      ms: rows.reduce((a, b) => a + b.ms, r.ms),
      note: `steps=${rows.length + 1} tools=${rows.map((x) => x.tool).join(">")}`,
      snippet: r.content.slice(0, 120),
    };
  }
  return failure("loop ended without a content step", 0);
}

// ---------------------------------------------------------------------------
// Custom checks (harness invariants)
// ---------------------------------------------------------------------------

async function postRaw(body, sid) {
  const t0 = performance.now();
  const res = await fetch(CHAT_URL, {
    method: "POST",
    headers: headers(sid ?? `bench-sys-${randomUUID()}`),
    body,
  });
  await res.text();
  return { status: res.status, ms: Math.round(performance.now() - t0) };
}

async function runCustomCase(c) {
  if (c.check === "bad_json") {
    const r = await postRaw("{oops");
    return r.status === 400 ? { ok: true, ms: r.ms } : failure(`bad json => ${r.status}`, r.ms);
  }
  if (c.check === "tools_nonarray") {
    const r = await chat({
      messages: [{ role: "user", content: "你好" }],
      maxTokens: 8,
      tools: "not-an-array",
    });
    return r.status !== 500 ? { ok: true, ms: r.ms, note: `status=${r.status}` } : failure("500", r.ms);
  }
  if (c.check === "empty_messages") {
    const r = await chat({ messages: [], maxTokens: 8 });
    return r.status !== 500 ? { ok: true, ms: r.ms, note: `status=${r.status}` } : failure("500", r.ms);
  }
  if (c.check === "stop") {
    const marker = "<<END>>";
    const r = await chat({
      messages: [
        { role: "system", content: "你是输出助手。只输出要求的内容。" },
        { role: "user", content: `请先输出 AB 两个字母，然后输出 ${marker}，再输出 CD。` },
      ],
      maxTokens: 32,
      stop: [marker],
    });
    if (r.status !== 200) return failure(`http ${r.status}`, r.ms);
    if (r.content.includes(marker)) return failure("stop marker leaked", r.ms, { snippet: r.content });
    if (hasReplacement(r.content)) return failure("U+FFFD in content", r.ms);
    return { ok: true, ms: r.ms };
  }
  if (c.check === "session_cache") {
    return runSessionCache(c);
  }
  if (c.check === "parallel") {
    return runParallel(c);
  }
  return failure(`unknown check ${c.check}`);
}

async function runSessionCache(c) {
  const sid = `bench-cache-${randomUUID()}`;
  const code = `SC${String(Date.now()).slice(-4)}${randomUUID().slice(0, 3).toUpperCase()}`;
  const mat = sliceClean(await loadFixture("zh-eval-31k.md"), 1600);
  const messages = [
    { role: "system", content: "你是资料问答助手。只回答被问的信息。" },
    { role: "user", content: `${mat}\n（登记暗号：${code}）\n请记住材料里登记的暗号。` },
    { role: "assistant", content: "好的，我记住了。" },
    { role: "user", content: "材料里登记的暗号是什么？只输出暗号本身。" },
  ];
  const cached = [];
  const ms = [];
  for (let i = 0; i < 3; i++) {
    const r = await chat({ messages, maxTokens: 32, sid });
    if (r.status !== 200) return failure(`turn${i + 1}: http ${r.status}`, r.ms);
    if (!r.content.trim()) return failure(`turn${i + 1}: empty content`, r.ms);
    if (hasRoleLeak(r.content) || hasSpecialLeak(r.content)) {
      return failure(`turn${i + 1}: marker leak`, r.ms, { snippet: r.content.slice(0, 80) });
    }
    cached.push(cachedTokens(r.usage));
    ms.push(r.ms);
    messages.push({ role: "assistant", content: r.content.trim() });
    if (i === 0) messages.push({ role: "user", content: "用一句话说明你刚才回答了什么。" });
  }
  if (!(cached[1] > 0) || !(cached[2] > 0)) {
    return failure(`cache miss on follow-up: ${cached.join("/")}`, ms.reduce((a, b) => a + b, 0));
  }
  const recalled = messages.some((m) => m.role === "assistant" && m.content.includes(code));
  return {
    ok: true,
    ms: ms.reduce((a, b) => a + b, 0),
    note: `cached=${cached.join("/")} recall=${recalled ? "hit" : "miss"}`,
  };
}

async function runParallel(c) {
  const fixtures = ["zh-decision-3k.md", "zh-eval-31k.md", "zh-spec-34k.md", "en-rwkv-rsv-45k.md"];
  const lanes = [];
  for (let i = 0; i < 4; i++) {
    const text = await loadFixture(fixtures[i]);
    const code = `P${i}${String(Date.now()).slice(-4)}${randomUUID().slice(0, 3).toUpperCase()}`;
    const mat = sliceClean(text, 1200);
    lanes.push({
      lane: i,
      code,
      messages: [
        { role: "system", content: "你是资料问答助手。只回答被问的信息。" },
        { role: "user", content: `${mat}\n（登记暗号：${code}）\n问题：材料里登记的暗号是什么？只输出暗号本身。` },
      ],
    });
  }
  const results = await Promise.all(lanes.map((l) => chat({ messages: l.messages, maxTokens: 32 })));
  for (let i = 0; i < lanes.length; i++) {
    const r = results[i];
    if (r.status !== 200) return failure(`lane${i}: http ${r.status}`, r.ms);
    if (!r.content.trim()) return failure(`lane${i}: empty content`, r.ms);
    if (hasRoleLeak(r.content) || hasSpecialLeak(r.content)) {
      return failure(`lane${i}: marker leak`, r.ms, { snippet: r.content.slice(0, 80) });
    }
    for (const other of lanes) {
      if (other.lane !== i && r.content.includes(other.code)) {
        return failure(`lane${i}: cross-talk with lane${other.lane}`, r.ms);
      }
    }
  }
  const hits = lanes.filter((l, i) => results[i].content.includes(l.code)).length;
  return { ok: true, ms: Math.max(...results.map((r) => r.ms)), note: `recall=${hits}/4` };
}

async function runCase(c, judgeState) {
  if (c.action === "chat") return runChatCase(c);
  if (c.action === "summarize") return runSummaryCase(c, judgeState);
  if (c.action === "loop") return runLoopCase(c);
  return runCustomCase(c);
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

function pct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

function fmtCi([lo, hi]) {
  return `${(lo * 100).toFixed(1)}-${(hi * 100).toFixed(1)}%`;
}

function mean(xs) {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}

function buildReport(cases, judgeState, startedAt, durationMs) {
  const groups = {};
  const tags = {};
  const toolChoice = {};
  const failures = [];
  const judgeRows = [];
  const allMs = [];
  for (const c of cases) {
    if (!groups[c.group]) {
      groups[c.group] = { cases: 0, passCases: 0, checks: 0, passChecks: 0, ms: [] };
    }
    const g = groups[c.group];
    g.cases += 1;
    g.checks += c.rows.length;
    g.passChecks += c.passCount;
    if (c.ok) g.passCases += 1;
    g.ms.push(...c.rows.map((r) => r.ms).filter((x) => Number.isFinite(x)));
    allMs.push(...c.rows.map((r) => r.ms).filter((x) => Number.isFinite(x)));
    for (const tag of c.tags ?? []) {
      if (!tags[tag]) tags[tag] = { cases: 0, passCases: 0 };
      tags[tag].cases += 1;
      if (c.ok) tags[tag].passCases += 1;
    }
    if (!c.ok) {
      failures.push({ id: c.id, group: c.group, reasons: c.reasons.slice(0, 4), snippet: c.snippet });
    }
    for (const r of c.rows) {
      if (r.judge?.ok) judgeRows.push({ id: c.id, ...r.judge });
    }
    if (c.group === "tools" && c.expect?.kind === "tool") {
      const expected = c.expect.tool;
      if (!toolChoice[expected]) toolChoice[expected] = { total: 0, correct: 0, wrong: {} };
      for (const r of c.rows) {
        toolChoice[expected].total += 1;
        if (r.tool === expected) {
          toolChoice[expected].correct += 1;
        } else {
          const key = r.tool ?? "(no call)";
          toolChoice[expected].wrong[key] = (toolChoice[expected].wrong[key] ?? 0) + 1;
        }
      }
    }
  }
  for (const [name, g] of Object.entries(groups)) {
    g.rate = g.cases ? g.passCases / g.cases : 0;
    g.ci = wilson(g.passCases, g.cases);
    g.p50 = percentile(g.ms, 50);
    g.p95 = percentile(g.ms, 95);
    delete g.ms;
  }
  const modelGroups = Object.keys(groups).filter((g) => g !== "systems");
  const modelCases = modelGroups.reduce((a, g) => a + groups[g].cases, 0);
  const modelPass = modelGroups.reduce((a, g) => a + groups[g].passCases, 0);
  const judgeOk = judgeRows.filter((j) => j.ok);
  const judge = {
    mode: judgeState.mode,
    model: judgeState.model,
    reason: judgeState.reason ?? null,
    calls: judgeRows.length,
    ok: judgeOk.length,
    meanFaithful: mean(judgeOk.map((j) => j.faithful)),
    meanCoverage: mean(judgeOk.map((j) => j.coverage)),
    meanClarity: mean(judgeOk.map((j) => j.clarity)),
    rows: judgeRows,
  };
  return {
    meta: {
      suite: SUITE,
      label: LABEL,
      base: BASE,
      judgeModel: JUDGE_MODEL,
      startedAt,
      durationMs,
      cases: cases.length,
      repeats: REPEATS,
      model: cases[0]?.input?.model ?? null,
    },
    groups,
    tags,
    toolChoice,
    model: {
      cases: modelCases,
      pass: modelPass,
      rate: modelCases ? modelPass / modelCases : 0,
      ci: wilson(modelPass, modelCases),
    },
    overall: {
      cases: cases.length,
      pass: cases.reduce((a, c) => a + (c.ok ? 1 : 0), 0),
      rate: cases.length ? cases.reduce((a, c) => a + (c.ok ? 1 : 0), 0) / cases.length : 0,
      latency: { p50: percentile(allMs, 50), p95: percentile(allMs, 95) },
    },
    judge,
    failures,
    cases: cases.map((c) => ({
      id: c.id,
      group: c.group,
      tags: c.tags,
      suite: c.suite,
      repeats: c.rows.length,
      passCount: c.passCount,
      ok: c.ok,
      reasons: c.reasons,
      notes: c.rows.map((r) => r.note).filter(Boolean),
      ms: c.rows.map((r) => r.ms),
      degraded: c.rows.some((r) => r.degraded),
      judge: c.rows.map((r) => r.judge).filter(Boolean),
    })),
  };
}

async function baselineCompare(report) {
  if (!BASELINE) return null;
  const old = JSON.parse(await readFile(BASELINE, "utf8"));
  const oldMap = new Map((old.cases ?? []).map((c) => [c.id, c]));
  let b = 0;
  let c = 0;
  let paired = 0;
  const judgeOld = [];
  const judgeNew = [];
  for (const cur of report.cases) {
    const prev = oldMap.get(cur.id);
    if (!prev) continue;
    paired += 1;
    if (cur.ok && !prev.ok) b += 1;
    else if (!cur.ok && prev.ok) c += 1;
    const po = (prev.judge ?? []).find((j) => j?.ok);
    const pn = (cur.judge ?? []).find((j) => j?.ok);
    if (po && pn) {
      judgeOld.push((po.faithful + po.coverage + po.clarity) / 3);
      judgeNew.push((pn.faithful + pn.coverage + pn.clarity) / 3);
    }
  }
  const delta = judgeNew.length ? mean(judgeNew) - mean(judgeOld) : null;
  return {
    baseline: BASELINE,
    label: old.meta?.label ?? "",
    paired,
    newPassOldFail: b,
    newFailOldPass: c,
    p: mcnemarExact(b, c).p,
    judgePairs: judgeNew.length,
    judgeDelta: delta,
  };
}

function printText(report, baseline) {
  const line = (s) => console.log(s);
  line(`== rwkv-eval bench == suite=${SUITE} label=${LABEL || "-"} cases=${report.meta.cases} repeats=${REPEATS}`);
  line(`group        cases  pass   rate     95% CI          p50/p95 ms`);
  for (const [name, g] of Object.entries(report.groups)) {
    line(
      `${name.padEnd(12)} ${String(g.cases).padStart(5)} ${String(g.passCases).padStart(5)}  ${pct(g.rate).padStart(7)}  ${fmtCi(g.ci).padEnd(15)} ${g.p50 ?? "-"}/${g.p95 ?? "-"}`
    );
  }
  line(
    `${"MODEL(total)".padEnd(12)} ${String(report.model.cases).padStart(5)} ${String(report.model.pass).padStart(5)}  ${pct(report.model.rate).padStart(7)}  ${fmtCi(report.model.ci)}`
  );
  const j = report.judge;
  if (j.calls) {
    const fmt = (x) => (x == null ? "-" : x.toFixed(2));
    line(
      `judge: model=${j.model} ok=${j.ok}/${j.calls} faithful=${fmt(j.meanFaithful)} coverage=${fmt(j.meanCoverage)} clarity=${fmt(j.meanClarity)}` +
        (j.reason ? ` (disabled: ${j.reason})` : "")
    );
  } else if (j.mode === "off") {
    line(`judge: off${j.reason ? ` (${j.reason})` : ""}`);
  }
  const toolChoice = Object.entries(report.toolChoice ?? {});
  if (toolChoice.length) {
    const parts = toolChoice.map(([tool, v]) => {
      const wrong = Object.entries(v.wrong)
        .map(([name, n]) => `${name}x${n}`)
        .join(",");
      return `${tool} ${v.correct}/${v.total}${wrong ? ` [${wrong}]` : ""}`;
    });
    line(`tool choice: ${parts.join("  ")}`);
  }
  if (report.failures.length) {
    line(`failures (${report.failures.length}):`);
    for (const f of report.failures) {
      line(`  - ${f.id}: ${f.reasons.join("; ")}`);
      if (f.snippet) line(`      > ${String(f.snippet).replace(/\s+/g, " ").slice(0, 100)}`);
    }
  }
  if (baseline) {
    const p = baseline.p < 0.05 ? "significant" : "n.s.";
    line(
      `baseline: ${baseline.label || baseline.baseline} paired=${baseline.paired} b/c=${baseline.newPassOldFail}/${baseline.newFailOldPass} McNemar p=${baseline.p.toFixed(3)} (${p})` +
        (baseline.judgeDelta == null ? "" : ` judgeDelta=${baseline.judgeDelta.toFixed(2)} (n=${baseline.judgePairs})`)
    );
  }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main() {
  const fixtures = await verifyFixtures();
  const all = await loadDataset();
  const errors = [...fixtures.errors];
  const seen = new Set();
  for (const c of all) {
    if (seen.has(c.id)) errors.push(`${c.id}: duplicate id`);
    seen.add(c.id);
    errors.push(...validateCase(c, fixtures.names));
  }
  if (errors.length) {
    console.error("dataset validation failed:");
    for (const e of errors) console.error(`  - ${e}`);
    process.exit(1);
  }
  const selected = selectCases(all);
  if (LIST) {
    for (const c of selected) console.log(`${c.suite.padEnd(8)} ${c.group.padEnd(9)} ${c.id}`);
    return;
  }
  if (DRY_RUN) {
    const counts = {};
    for (const c of selected) counts[c.group] = (counts[c.group] ?? 0) + 1;
    console.log(
      `dry-run ok: ${selected.length} cases selected (${SUITE}) — ` +
        Object.entries(counts)
          .map(([g, n]) => `${g}=${n}`)
          .join(" ") +
        `; fixtures=${fixtures.names.size} judge=${JUDGE_MODE}`
    );
    return;
  }

  const judgeState = {
    mode: JUDGE_MODE === "off" ? "off" : JUDGE_MODE,
    model: JUDGE_MODEL,
    reason: null,
  };
  const startedAt = new Date().toISOString();
  const t0 = performance.now();
  const results = [];
  for (const c of selected) {
    const repeatCount = (c.repeat ?? 1) * REPEATS;
    const rows = [];
    for (let i = 0; i < repeatCount; i++) {
      let row;
      try {
        row = await runCase(c, judgeState);
      } catch (e) {
        row = failure(`exception: ${String(e).slice(0, 160)}`, 0);
      }
      rows.push(row);
      const mark = row.ok ? "PASS" : "FAIL";
      console.log(`[${mark}] ${c.id}${repeatCount > 1 ? ` #${i + 1}` : ""} ${row.ms}ms${row.ok ? "" : ` — ${row.reasons.join("; ")}`}`);
    }
    const passCount = rows.filter((r) => r.ok).length;
    results.push({
      ...c,
      rows,
      passCount,
      ok: passCount === rows.length,
      reasons: rows.flatMap((r, i) => (r.ok ? [] : r.reasons.map((x) => (repeatCount > 1 ? `#${i + 1} ${x}` : x)))),
      snippet: rows.find((r) => !r.ok)?.snippet,
    });
  }
  const report = buildReport(results, judgeState, startedAt, Math.round(performance.now() - t0));
  const baseline = await baselineCompare(report);
  if (baseline) report.baseline = baseline;

  if (OUT) {
    await writeFile(OUT, JSON.stringify(report, null, 2), "utf8");
    console.log(`report written: ${OUT}`);
  }
  if (AS_JSON) console.log(JSON.stringify(report, null, 2));
  else printText(report, baseline);

  if (Number.isFinite(GATE) && report.model.rate < GATE) {
    console.error(`gate failed: model rate ${pct(report.model.rate)} < ${pct(GATE)}`);
    process.exit(1);
  }
}

main().catch((e) => {
  console.error(`bench crashed: ${e?.stack ?? e}`);
  process.exit(1);
});
