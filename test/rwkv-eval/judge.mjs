// Optional model review for summaries (the one axis deterministic checks cannot cover:
// faithfulness — whether the summary invented anything).
//
// It never decides pass/fail; bench reports its scores next to the deterministic facts.
import { chat, extractJson } from "./lib.mjs";

export const JUDGE_MODEL = process.env.AI00X_EVAL_JUDGE_MODEL ?? "ai00-api";
const MAX_SOURCE = Number(process.env.AI00X_EVAL_JUDGE_MAX_SOURCE ?? "20000");

/** Head + tail excerpt, so both the opening and the ending of a long doc are visible. */
export function excerptSource(source, max = MAX_SOURCE) {
  const t = String(source ?? "");
  if (t.length <= max) return t;
  const head = Math.floor(max * 0.6);
  const tail = max - head;
  return `${t.slice(0, head)}\n\n…[omitted ${t.length - max} chars]…\n\n${t.slice(t.length - tail)}`;
}

const SYSTEM =
  "You are a strict evaluator for a local document-summarization pipeline.\n" +
  "Given SOURCE and SUMMARY, score three axes on a 1-5 integer scale:\n" +
  "- faithful: every claim in SUMMARY is supported by SOURCE; invented facts, numbers or entities lower it (5 = fully supported).\n" +
  "- coverage: key facts of SOURCE are retained, especially those relevant to FOCUS (5 = all important facts kept).\n" +
  "- clarity: the summary is understandable and well organized (5 = clear).\n" +
  'Return ONE JSON object only, no markdown: {"faithful":5,"coverage":5,"clarity":5,"notes":"<=200 chars"}';

function clampScore(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return null;
  const i = Math.round(n);
  return i >= 1 && i <= 5 ? i : null;
}

/**
 * Score one summary. Returns {ok, faithful, coverage, clarity, notes, ms, model}
 * or {ok:false, reason, ms, model}; never throws.
 */
export async function judgeSummary({ source, summary, focus, model = JUDGE_MODEL }) {
  const user =
    `FOCUS: ${focus && String(focus).trim() ? focus : "(none)"}\n\n` +
    `SOURCE:\n${excerptSource(source)}\n\n` +
    `SUMMARY:\n${summary}`;
  let r;
  try {
    r = await chat({
      model,
      messages: [
        { role: "system", content: SYSTEM },
        { role: "user", content: user },
      ],
      maxTokens: 300,
      sid: `judge-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    });
  } catch (e) {
    return { ok: false, reason: `judge exception: ${String(e).slice(0, 120)}`, ms: 0, model };
  }
  if (r.status !== 200) return { ok: false, reason: `judge http ${r.status}`, ms: r.ms, model };
  if (r.error) return { ok: false, reason: `judge error: ${String(r.error.message ?? r.error).slice(0, 120)}`, ms: r.ms, model };
  const obj = extractJson(r.content);
  if (!obj) {
    return { ok: false, reason: `judge not JSON: ${r.content.slice(0, 100)}`, ms: r.ms, model };
  }
  const faithful = clampScore(obj.faithful);
  const coverage = clampScore(obj.coverage);
  const clarity = clampScore(obj.clarity);
  if (faithful == null || coverage == null || clarity == null) {
    return { ok: false, reason: `judge scores invalid: ${JSON.stringify(obj).slice(0, 120)}`, ms: r.ms, model };
  }
  return {
    ok: true,
    faithful,
    coverage,
    clarity,
    notes: String(obj.notes ?? "").slice(0, 240),
    ms: r.ms,
    model,
  };
}
