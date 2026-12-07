# Dynamic Island Computer Use Optimization Plan

**Version**: v2 (2026-12-07) — replaces v1. This revision (a) restores every item that v1 dropped from the original audit, (b) adds the follow-up findings requested by review, and (c) replaces code-derived latency estimates with **measured timings mined from 18 real `island-cua` session logs** stored under `DSH_HOME/sessions/`.

Every finding and every recommendation has a numbered plan entry with acceptance criteria. The ID Mapping Table at the end guarantees nothing from the original audit or the follow-up review can be silently dropped.

---

## Executive Summary

Measured over 13 completed real Computer Use runs (2026-12-07 session records):

| Metric | median | p95 | max |
|---|---|---|---|
| Total turn duration | **168.4 s** | 432.3 s | 799.3 s |
| Σ tool execution (call → result) | 24.7 s | 111.1 s | 467.0 s |
| Σ model gaps (result → next call) | **98.2 s** | 252.2 s | 475.6 s |
| First model response (turn/start → first assistant message) | 7.7 s | 11.6 s | 11.8 s |

**Headline correction vs. v1**: the dominant cost is **not** tool execution. It is the **model round-trip between every single UI action** — the observe → think → act loop. A median run spends ~98 s (≈58% of wall clock) waiting for the model between tool calls, versus ~25 s (≈15%) inside the tools themselves. The per-gap median is **9.2 s**; 15% of gaps exceed 30 s and the worst is 109 s.

The second finding is a **hang tail**: 6% of tool calls (10 of 178) exceed 30 s — 9 `Snapshot` calls (max **127.6 s**) and 1 `get_window_state` call (max **181.4 s**). These outliers single-handedly push p95 tool time to 71 s even though the median observation tool takes 2–6 s.

### Top 3 slowest stages (measured)

1. **Model round-trips between tool calls** — Σ 98.2 s median per run (58%); 9.2 s per gap median, 37.3 s p95, 109 s max.
2. **Tool execution, dominated by observation-tool hangs** — Σ 24.7 s median (15%); p95 111.1 s; `Snapshot` max 127.6 s, `get_window_state` max 181.4 s.
3. **First model response + unattributed tail** (dispatch, approval waits, final message, teardown) — 7.7 s median first response (5%) plus ~30 s residual (18%).

### Targets

| Milestone | Median total | p95 total | Criterion |
|---|---|---|---|
| Baseline (measured) | 168.4 s | 432.3 s | — |
| Phase 1 complete | ≤ 130 s (−23%) | ≤ 350 s | median model gap ≤ 5.0 s |
| Phase 2 complete | ≤ 115 s | ≤ 240 s | no run exceeds 3 min without an explicit progress signal |
| Phase 3 complete | ≤ 100 s (−40%) | ≤ 180 s | p95 first-feedback-to-user < 500 ms |

> The model round-trip is the hard floor. If median gap cannot get below ~5 s with the current CUA model tier and prompt size, the next lever is a dedicated faster model for the step loop (see P1.7), not more client-side micro-optimization.

---

## 1. Measured Latency Breakdown

### 1.1 Data source and method

- **Source**: `DSH_HOME/sessions/<slug>/<session-id>/session.v4.jsonl.zstd` (Windows: `%APPDATA%\Ai00-X\dsh\sessions\`). Multi-frame zstd JSONL; each record carries a millisecond `time` field.
- **Scope**: 18 sessions with header `agentPreset: "island-cua"` among the 150 most recent sessions; **13 finished** (contain `turn/end`), 5 still running or aborted.
- **Events used**: `turn/start`, `assistant/message`, `tool/call`, `tool/result`, `turn/end`.
- **Derived metrics**:
  - *tool duration* = `tool/result.time − tool/call.time` (matched by `callId`; result id read from `message.toolCallId`, falling back to `content[0].toolCallId`, matching the client parser at `src/web-ui/src/tools/island/store/islandCua.ts:187-189`);
  - *model gap* = `tool/call.time(n+1) − tool/result.time(n)` — this interval contains `step/end`, the next model request, and **any approval wait**, so it is an upper bound on pure model latency;
  - *first response* = first `assistant/message.time − turn/start.time`;
  - *turn total* = `turn/end.time − turn/start.time`.
- **What the session log does NOT contain**: client-side stages (intent classification, scope analysis, window capture, session creation, mux subscription, verification). Those are cited from code constants with `file:line`. Island ticket traces (`traces` Map in `islandCua.ts:55`) are in-memory only and not persisted, so session logs are the authoritative record.

### 1.2 Per-run timelines (representative runs, real numbers)

| Started | Session (file name prefix) | Turn | Tools | Σ tool exec | Σ model gaps | 1st response |
|---|---|---|---|---|---|---|
| 12-07 12:30 | `session-1ef798d7-b1f4-4070-b900-8b841bd17765` | **799.3 s** | 41 | 467.0 s | 475.6 s | 8.5 s |
| 12-07 12:41 | `session-34863c04-d3c4-4a9b-ad7c-aab2f2361fa6` | 432.3 s | 15 | 52.3 s | 252.2 s | 7.7 s |
| 12-07 12:39 | `session-e6e31421-d0f4-45ae-b99a-231873061068` | 267.6 s | 13 | 45.7 s | 186.3 s | 6.8 s |
| 12-07 12:06 | `session-be46a636-da48-40e9-a287-3913fca734b5` | 171.4 s | 3 | 31.6 s | 35.8 s | 8.4 s |
| 12-07 12:38 | `session-75ea8377-b6db-4d72-8a45-ff33f72fc50a` | 160.8 s | 7 | 24.7 s | 98.2 s | 5.2 s |
| 12-07 12:35 | `session-ff65be8a-37bd-4e55-ab63-fb3370f88f28` | 153.2 s | 4 | 15.5 s | 100.7 s | 6.4 s |
| 12-07 12:34 | `session-b58c711a-39ec-4102-ac5c-7de0c4a27ddb` | 85.9 s | 3 | 7.0 s | 35.3 s | 11.6 s |
| 12-07 12:00 | `session-1fb5a3eb-41d2-4e65-a80b-e61aba0caa58` | *running* | 38 | 413.9 s | **1277.1 s** | 8.3 s |

Pattern: runs with more steps do not merely add tool time — the *gap sum grows faster than the tool sum*. The 41-tool run spent 476 s in model gaps for 467 s of tools; the 38-tool running session has already accumulated 1277 s of gaps against 414 s of tools. Step count multiplies model latency, not UI automation cost.

### 1.3 Aggregate statistics (13 finished runs)

| Stage | median | p95 | max | Share of median total |
|---|---|---|---|---|
| Total turn | 168.4 s | 432.3 s | 799.3 s | 100% |
| Σ model gaps | **98.2 s** | 252.2 s | 475.6 s | **58%** |
| Σ tool execution | 24.7 s | 111.1 s | 467.0 s | 15% |
| First model response | 7.7 s | 11.6 s | 11.8 s | 5% |
| Unattributed residual (dispatch, approval waits, final message, teardown) | ~30 s | — | — | ~18% |
| Client pre-session (code-derived, see §1.5) | ~5.6 s | — | — | ~3% |

Model-gap distribution (all 155 gaps, including running sessions):
`<3 s: 2% · 3–10 s: 45% · 10–30 s: 37% · >30 s: 15%`.

### 1.4 Where the time actually goes

**Tool durations by name** (call → result, all 178 calls; top offenders):

| Tool | n | median | p95 | max |
|---|---|---|---|---|
| `Wait` | 7 | 12.1 s | 25.0 s | 25.0 s |
| `App` (launch) | 7 | 8.6 s | 12.0 s | 12.0 s |
| `Snapshot` | 49 | 5.5 s | **71.6 s** | **127.6 s** |
| `WaitFor` | 6 | 5.2 s | 9.4 s | 9.4 s |
| `Scrape` | 3 | 4.2 s | 5.4 s | 5.4 s |
| `PowerShell` | 21 | 3.9 s | 6.5 s | 8.4 s |
| `browser_navigate` | 2 | 2.6 s | 3.3 s | 3.3 s |
| `get_window_state` | 18 | 2.2 s | 20.2 s | **181.4 s** |
| `list_windows` | 5 | 2.1 s | 2.1 s | 2.1 s |
| `Type` | 2 | 1.5 s | 1.7 s | 1.7 s |
| `Click` | 9 | 0.6 s | 7.8 s | 7.8 s |
| `Screenshot` | 14 | 0.4 s | 4.3 s | 6.6 s |
| fire-and-forget tools (`read`, `write`, `Clipboard`, `ControlStatus`, `browser_snapshot`, `browser_tabs`) | 40+ | < 30 ms | < 800 ms | 0.8 s |

Aggregated by category: **read/observe tools** (n=87) median 4.1 s, p95 **71.0 s**; **act/control tools** (n=67) median 2.8 s, p95 12.1 s. The automation actions are cheap; *observation* is where both latency and hangs live.

**Hang tail**: 10 of 178 calls (6%) exceed 30 s — 9× `Snapshot` (max 127.6 s) + 1× `get_window_state` (max 181.4 s). A single hung `Snapshot` costs more than an entire median run's tool budget.

**Model gaps** (finished runs, n=107): median **9.2 s**, p95 37.3 s, max 109.0 s. These intervals include approval waits, but with only 1 PowerShell approval prompt design and 21 PowerShell calls, approvals cannot explain a 9.2 s median across 107 gaps. The gap is dominated by: full-transcript re-send per step, screenshot/context re-inclusion, and model reasoning time.

### 1.5 Stage attribution for a median run (168.4 s)

| Stage | Duration | Source | Share |
|---|---|---|---|
| Intent classification LLM (`timeoutSecs: 30`, `islandDispatch.ts:43`) | ~2.5 s | code constant + call shape | 1.5% |
| Scope analysis LLM (`timeoutSecs: 6`, `islandCua.ts:325`) | ~1.5 s | code constant | 1% |
| Window capture + screenshot (`island_cua.rs:189-283`) | ~0.2 s | GDI path, `island_cua.rs:472-561` | 0.1% |
| Session creation (`islandCua.ts:751-760`) | ~1.0 s | code | 0.6% |
| Mux subscription fixed wait (`islandCua.ts:813`) | 0.4 s | code constant | 0.2% |
| First model response | 7.7 s | **measured** | 5% |
| Tool executions | 24.7 s | **measured** | 15% |
| Model gaps between tools | 98.2 s | **measured** | **58%** |
| Verification LLM (`timeoutSecs: 15`, `islandCua.ts:88`) | ~2 s | code constant | 1% |
| Unattributed residual | ~30 s | measured difference | 18% |

### 1.6 Caveats

- Gaps include approval waits and any time the engine spent retrying provider requests; treat 9.2 s as an upper bound for pure inference latency.
- Client-side stages (intent/scope/capture/session/verify) are not written to session logs; their values above are code-derived constants, not measurements. P1.1 closes this gap.
- Tool durations measure engine-side call→result intervals, which include the automation bridge round-trip, not just Win32 API time.
- 5 sessions had not finished when sampled; their partial numbers are shown in §1.2 but excluded from aggregates.

---

## 2. Findings

| # | Finding | Evidence |
|---|---|---|
| F1 | **Model round-trips dominate wall clock** (58% of median run; 9.2 s median per gap; 15% of gaps >30 s) | §1.3/§1.4; sessions `1ef798d7`, `34863c04`, `1fb5a3eb` |
| F2 | **Observation-tool hang tail**: 6% of calls >30 s (`Snapshot` max 127.6 s, `get_window_state` max 181.4 s); no per-tool timeout exists | §1.4; single global 120 s timer at `islandCua.ts:74-82` |
| F3 | **No progress feedback during execution**: tool results update `notes` but not the visible `waiting` field; user sees one static string for the whole run | `islandCua.ts:130-136` (liveText only), `islandCua.ts:186-204` |
| F4 | **Fixed idle waits**: unconditional 400 ms mux wait; 1.2 s×N session-create retry sleeps; 1 s×3 recovery polls | `islandCua.ts:813`, `islandCua.ts:758`, `islandCua.ts:747` |
| F5 | **Observation window too small for verification**: 4 observations × 8 KB = 32 KB cap | `islandCua.ts:200-201` |
| F6 | **Intent classification paid on every request**: 30 s-timeout LLM call, no cache | `islandDispatch.ts:42-46` |
| F7 | **No unified tool-result envelope**: results are free text; success detection is regex string matching (`/^(?:Error:|Error capturing|Not connected)/i`) | `islandCua.ts:194-196` |
| F8 | **Silent screenshot failure**: capture error swallowed with `.ok()`, agent starts blind | `island_cua.rs:281` |
| F9 | **Only a global timeout**: fixed 120 s workflow cap; no per-tool timeout/retry/partial success; run fails entirely on one hang | `islandCua.ts:74-82`, `islandCua.ts:121-248` |
| F10 | **Approval gate covers only PowerShell**: every click/type auto-approved regardless of target (e.g. Delete buttons) | `islandCua.ts:141-154` |
| F11 | **Browser integration gaps**: external CLI path has no streaming, no schema validation, no session auto-restore, no ref caching; browser tools seen in logs (`browser_navigate` median 2.6 s) return post-completion text only | `agent-browser/SKILL.md:11-44,84,311,355-386`; session records §1.4 |
| F12 | **WebSocket reconnect lacks jitter and stale-socket detection**: cap-10 s backoff exists but is deterministic (thundering herd after engine restart); `restart()`/`lastActivity()` exist but nothing wires a watchdog | `DshAPI.ts:1618-1632`, `DshAPI.ts:1099-1108` |
| F13 | **Multi-monitor capture is incorrect**: `GetDC(None)` is primary-screen only; window rects on secondary monitors (negative coords) BitBlt from outside the DC | `island_cua.rs:480`, `island_cua.rs:493-503` |
| F14 | **Computer Use is Windows-only**: non-Windows builds return hard errors | `island_cua.rs:62-116` |
| F15 | **No stage instrumentation**: only intent latency is recorded (`performance.now()` → `recordIslandIntent`); capture, session creation, tool time, verification are unmeasured | `islandDispatch.ts:40,60`; `islandDiagnostics.ts` |

---

## 3. Phased Plan

Every entry below has: problem statement, root cause (with evidence), proposed change with target files, effort (S/M/L), expected gain, and measurable acceptance criteria.

### Phase 1 — Measurement + Quick Wins (target: median 168 s → ≤130 s)

**P1.1 — End-to-end latency budget instrumentation** *(restores follow-up finding #9)*

- **Problem**: Only intent classification is timed (`islandDispatch.ts:40,60`). Capture, session creation, tool execution, verification, and UI feedback delays are invisible, which is why v1's estimates were wrong in the first place.
- **Root cause**: No spans; `recordIslandIntent` covers one segment; ticket traces are in-memory (`islandCua.ts:55`) and never emitted.
- **Proposed change**: Add a `CuaSpan` collector to `islandCua.ts` emitting one structured record per run (`intent_ms, scope_ms, capture_ms, session_create_ms, mux_wait_ms, first_response_ms, tool_ms[], gap_ms[], verify_ms, ui_feedback_delay_ms, total_ms`); persist to a local NDJSON (`island_cua_telemetry.ndjson`) via a new `island_cua_telemetry` Tauri command in `island_cua.rs`; log the same summary line via `createLogger('IslandCua')`. Files: `islandCua.ts`, `island_cua.rs`, `islandDiagnostics.ts`.
- **Effort**: S (2–3 days).
- **Expected gain**: none direct; unblocks every acceptance criterion below and replaces guesses with data.
- **Acceptance criteria**:
  - [ ] 100% of new CUA runs produce one telemetry record with all 11 span fields populated (or explicitly null with a reason).
  - [ ] A summary line appears in the app log per run: `cua run <id> total=…ms gaps=…ms tools=…ms verify=…ms`.
  - [ ] Re-running the §1 analysis script against `island_cua_telemetry.ndjson` reproduces per-stage medians within ±10% of the values in this document.

**P1.2 — Unified `ToolResult` envelope across all tools** *(restores follow-up finding #1)*

- **Problem**: Tool results are unstructured text; success/failure is inferred by regex (`islandCua.ts:194-196`), durations are unknowable, and progress summaries cannot be derived consistently.
- **Root cause**: The island monitor parses `message.content[].text` only (`islandCua.ts:186-204`); no tool emits `{success, summary, data, artifacts, error, duration_ms}`.
- **Proposed change**: Define the envelope once in TS (`shared/types/tool-result.ts`) and require every island-consumed tool provider (CUA bridge rows, Playwright MCP wrapper, PowerShell gate) to return it as the first text block of `tool/result` (JSON), with a plain-text fallback for legacy tools. Update the monitor to parse the envelope first, falling back to today's text path. Files: new `src/web-ui/src/shared/types/tool-result.ts`, `islandCua.ts:186-204`, `crates/agent-host/patches/<version>/capability-rows.yml.tmpl` (tool rows), DSH plugin wrappers.
- **Effort**: M (1 week).
- **Expected gain**: enables P1.3 summaries (perceived −30 s on a median run) and makes error classification deterministic (removes false "success" when tool text merely contains "error").
- **Acceptance criteria**:
  - [ ] ≥95% of `tool/result` frames in a 10-run sample parse as the envelope (fallback path usage logged and <5%).
  - [ ] `islandCua.ts` no longer uses string-prefix regex to decide success (the `/^(?:Error:|Error capturing|Not connected)/i` check is deleted).
  - [ ] Each parsed result exposes a non-empty `duration_ms` within 5% of the engine-side call→result interval.

**P1.3 — Stream tool results and progress to the Island UI** *(original audit #2)*

- **Problem**: User sees one static string ("界面代理执行中…") for the entire run; tool results only surface after verification. On a median run that is ~100+ s of silence.
- **Root cause**: `tool/result` updates `ticket.notes` only (`islandCua.ts:186-204`); `waiting` and `liveText` are set from `session/assistant-stream` text (`islandCua.ts:130-136`, 1600-char slice) which carries no tool summaries.
- **Proposed change**: On `tool/result`, derive a one-line summary from the P1.2 envelope and (a) set `ticket.waiting = "执行中：<summary>"`, (b) append to a bounded `cua.progressSteps` array (last 8), (c) `publish()` the step to the topic feed. Render `progressSteps` in `IslandChat.tsx` under the caption. Files: `islandCua.ts`, `concierge.ts` (Ticket type), `IslandChat.tsx`.
- **Effort**: M (3–4 days).
- **Expected gain**: **−30 s perceived** on a median run (silence replaced by a live step list); measurable time-to-first-signal drops from ~8–10 s to sub-second *after the first tool completes*.
- **Acceptance criteria**:
  - [ ] p95 delay between `tool/result` frame arrival and visible island update < 500 ms (instrumented in P1.1 as `ui_feedback_delay_ms`).
  - [ ] The island shows the last 8 progress steps with checkmarks during a 15-step run.
  - [ ] Topic feed contains one persistence-safe message per completed tool step.

**P1.4 — Replace the fixed 400 ms mux wait with subscription confirmation** *(v2 finding; fixed-sleep class from audit analysis)*

- **Problem**: Every run burns an unconditional 400 ms (`islandCua.ts:813`); session-create retry sleeps add 1.2 s per attempt on the 401 path (`islandCua.ts:758`).
- **Root cause**: Race workaround between session creation and mux follow; no subscription handshake is awaited even though the engine emits `session/subscribed` (`DshAPI.ts:232`).
- **Proposed change**: Add `awaitSubscribed(sessionId, timeoutMs=2000)` in `islandCua.ts` driven by the `session/subscribed` frame (fallback resolve after 150 ms if the frame never arrives). Keep the 1.2 s retry sleep only for the 401 cookie path (failure path, not hot path). Files: `islandCua.ts:812-816`, `DshAPI.ts` (expose a subscribe promise).
- **Effort**: S (1 day).
- **Expected gain**: −0.3 s per run (p50), and removes a systematic slow-path on every single execution.
- **Acceptance criteria**:
  - [ ] `mux_wait_ms` (P1.1 span) p50 < 150 ms, p95 < 400 ms over 20 runs.
  - [ ] Zero missed first-turn events in 20 consecutive runs.

**P1.5 — Enlarge the observation window for verification** *(original audit #3)*

- **Problem**: Only the last 4 observations × 8 KB (head+tail slice of 4 KB each) reach the verifier; multi-step evidence ("the third invoice") is discarded before `verifyGoal` runs.
- **Root cause**: `islandCua.ts:200-201` (`slice(0, 4000) + slice(-4000)`, then `slice(-4)`).
- **Proposed change**: Keep last 8 observations at 6 KB head + 6 KB tail (96 KB max); include the tool name and call index in each entry; do not truncate the *final* observation of the run. Files: `islandCua.ts:200-201`, `islandCua.ts:85-98` (verification prompt).
- **Effort**: S (0.5 day).
- **Expected gain**: estimated −5–10 s on runs that previously failed verification and required user retry; directly improves success rate.
- **Acceptance criteria**:
  - [ ] Verification success rate on a labeled set of 10 multi-step tasks ≥ 80% (baseline to be recorded first).
  - [ ] Verification request size stays < 150 KB.
  - [ ] A "find the third item" test succeeds without re-running the task.

**P1.6 — Decision routing cache** *(original audit #8)*

- **Problem**: Identical short commands ("打开浏览器", "总结这个页面") re-pay the 2.5 s routing LLM on every utterance.
- **Root cause**: `decideIslandRequest` has no memoization (`islandDispatch.ts:34-66`).
- **Proposed change**: 5-minute TTL cache keyed by normalized text + topic id + hint; max 100 entries; invalidate on topic switch; mark cached dispatches in `recordIslandIntent` (`label: "<kind> (cached)"`). Files: `islandDispatch.ts`, `islandDiagnostics.ts`.
- **Effort**: S (1 day).
- **Expected gain**: −2.5 s per cache hit; target 30% hit rate → ~−0.75 s average per request.
- **Acceptance criteria**:
  - [ ] Cache hit rate ≥ 25% in a week of telemetry.
  - [ ] Cached decisions return in p95 < 50 ms.
  - [ ] No stale decision after switching topics (test: same phrase in two topics yields two live decisions on first use).

**P1.7 — Tighten the CUA step loop: faster model tier + prompt/context slimming** *(v2 finding from measured data — the single largest lever)*

- **Problem**: 58% of wall clock is model round-trips (9.2 s median gap, 109 s max). Every step re-sends the full transcript, the long instruction brief, and prior observation text; each gap pays that cost again.
- **Root cause**: The step loop is a full LLM turn per single UI action (`islandCua.ts:793-810` brief; one action per step enforced by the brief itself: "按元素 id 单步操作…每次操作后用新的 Snapshot 或 WaitFor 复读结果"), with no history compaction and no dedicated fast model for CUA (`islandModel('computer')` merely selects whatever model the user pinned).
- **Proposed change**:
  1. Add a CUA-specific model setting with a recommended fast/low-reasoning model; default `islandModel('computer')` to it when configured (settings + `islandSettings.ts`).
  2. Compact the per-step context: drop superseded `Snapshot`/`get_window_state` outputs from the model-visible history once a later observation of the same revision exists (mirroring the client's own `revision` logic at `islandCua.ts:170-179`).
  3. Shorten the brief: move static rules into the agent preset system prompt (compiled once) instead of repeating them in the user message every run (`islandCua.ts:793-810`, `crates/agent-host/patches/<version>/` preset rows).
- **Effort**: M (1.5 weeks).
- **Expected gain**: median gap 9.2 s → **≤5.0 s**; first response 7.7 s → ≤4.5 s. On a median run (~8–10 gaps) this is **−30 to −40 s (−20%)** — the largest single item in the plan.
- **Acceptance criteria**:
  - [ ] `gap_ms` median ≤ 5.0 s and p95 ≤ 12 s over 20 runs (P1.1 spans).
  - [ ] `first_response_ms` median ≤ 4.5 s.
  - [ ] Model-visible context per step ≤ 60% of baseline (measured via `request/context` record size in session logs).
  - [ ] Task success rate does not regress (≥ baseline on the P1.5 labeled set).

### Phase 2 — Reliability & Recovery (target: median ≤115 s; eliminate hang-driven catastrophes)

**P2.1 — Per-tool timeout with partial recovery** *(original audit #4)*

- **Problem**: One hung observation kills the run. Measured: 10/178 calls >30 s (`Snapshot` max 127.6 s, `get_window_state` max 181.4 s); the only backstop is a single 120 s workflow timer (`islandCua.ts:74-82`), and a stuck call blocks the *entire* workflow until it fires.
- **Root cause**: `trace.timer` is reset on every monitored tool result (`islandCua.ts:70-83`); there is no per-call timer even though every call is tracked in `trace.calls` (`islandCua.ts:170-179`).
- **Proposed change**: Per-call watchdog on registration: observe tools 15 s, action tools 10 s, PowerShell 30 s. On expiry: (a) surface `waiting: "工具 X 超时，正在中止该步…"`, (b) request cancellation of that step (engine `session/cancel` as fallback), (c) continue the workflow with the remaining observations rather than failing the run; only declare the run failed when verification has no evidence and the error is terminal. Files: `islandCua.ts:121-248`, `DshAPI.ts` (cancel path).
- **Effort**: L (1–2 weeks).
- **Expected gain**: eliminates the 6% hang tail; worst-case run capped at ~30 s instead of 127–181 s per hung call; p95 Σ tool time 111 s → ≤60 s.
- **Acceptance criteria**:
  - [ ] No single tool call occupies the workflow > 30 s (telemetry `tool_ms` max).
  - [ ] A simulated hung `Snapshot` produces a visible timeout message within 15 s and the run either recovers or fails with a specific reason within 60 s.
  - [ ] Partial-success runs (1 failed tool of ≥4) complete and verify with the remaining observations.

**P2.2 — Dynamic workflow timeout based on task complexity** *(original audit #1)*

- **Problem**: Fixed 120 s cap; Office/IDE multi-step tasks legitimately exceed it, while trivial tasks get far too long a leash before the user sees a failure.
- **Root cause**: Single constant at `islandCua.ts:74-82`.
- **Proposed change**: Compute the cap from window process (`excel|word|powerpoint|outlook` ×2.0; browsers ×1.3; IDE ×1.5), instruction verbs (`启动|打开|安装|下载` ×1.5), and step count (>3 clauses ×1.2); cap at 5 min; show the estimate in the island (`预计 ~N 分钟`). Files: `islandCua.ts`, `concierge.ts` (Ticket field).
- **Effort**: M (3–4 days).
- **Expected gain**: premature-timeout rate −60%; no change to healthy-run latency.
- **Acceptance criteria**:
  - [ ] Office-window runs get ≥240 s cap; simple browser navigation gets ≤160 s (unit-tested table).
  - [ ] Premature-failure rate (timeout on runs where verification later succeeded in retry) drops ≥60%.

**P2.3 — Granular, context-aware approval categories** *(original audit #6)*

- **Problem**: Only PowerShell is gated (`islandCua.ts:141-154`); clicking "Delete"/"Uninstall" or typing into a password field is auto-approved.
- **Root cause**: Binary tool-name check.
- **Proposed change**: Three risk tiers — `safe` (snapshot/screenshot/get_window_state/list_*: auto), `high` (powershell/cmd/file_delete/registry: always ask), `contextual` (click/type/fill: ask when the target element text matches destructive words or the field is password/credit). Approval prompt shows the reason ("点击「删除」按钮"). Files: `islandCua.ts`, `IslandChat.tsx` approval rendering.
- **Effort**: M (3 days).
- **Expected gain**: 0 ms; closes a destructive-action hole while keeping safe actions frictionless.
- **Acceptance criteria**:
  - [ ] Click on "Delete" triggers approval; click on "Submit" does not (fixture tests).
  - [ ] Typing into `type=password` triggers approval; into a text box does not.
  - [ ] Approval prompt text includes the matched reason for 100% of gated actions.

**P2.4 — Screenshot capture must hard-fail (with retry) before the session starts** *(original audit #7 + follow-up finding #2)*

- **Problem**: `screenshot(...).ok()` silently yields `None` (`island_cua.rs:281`); the agent then starts blind, and the brief's fallback ("窗口截图：未采集到；请先调用 Screenshot") costs an extra observation round-trip — or the run fails at verification.
- **Root cause**: Error swallowed at capture time.
- **Proposed change**: Retry capture up to 3× (150 ms apart; re-query rect between attempts, re-attach if minimized); if still failing, return a typed error `ScreenshotUnavailable{reason}` to `startIslandCua`, which aborts **before** session creation with a user-visible question ("无法截取目标窗口，请还原窗口或改选窗口"). Log reason via `log::warn`. Files: `island_cua.rs:279-283`, `islandCua.ts:396-407`.
- **Effort**: S (2 days).
- **Expected gain**: removes a full blind-run attempt (~1–5 min when it happens); turns a silent degradation into an actionable prompt.
- **Acceptance criteria**:
  - [ ] Capture failure yields a typed error; no session is created after a failed capture (telemetry: `capture_ms != null ⇒ session_create_ms != null` only on success).
  - [ ] A minimized-window fixture either recovers on retry or aborts with the user-facing message within 2 s.
  - [ ] Zero runs in a 20-run sample with `screenshotPath == null` at session start.

**P2.5 — Multi-monitor capture correctness** *(original audit #11 + follow-up finding #8)*

- **Problem**: `GetDC(None)` (`island_cua.rs:480`) is the primary-screen DC; a window on a secondary monitor (or left of the primary, negative coords) BitBlts from coordinates outside the DC, producing blank/garbage PNGs — a silent source of verification failures.
- **Root cause**: Primary-screen DC assumed; `GetWindowRect` returns virtual-screen coordinates that can be negative.
- **Proposed change**: Use the virtual screen via `GetDC(None)` **plus** normalization: `SM_XVIRTUALSCREEN`/`SM_YVIRTUALSCREEN`/`SM_CXVIRTUALSCREEN`/`SM_CYVIRTUALSCREEN` and translate rects into DC space before `BitBlt`; validate the captured region is non-empty (all-zero alpha detection) and fall back to `PrintWindow` for layered windows. Files: `island_cua.rs:472-542`.
- **Effort**: M (3–4 days).
- **Expected gain**: correctness on multi-monitor setups (currently a silent failure mode); prevents wasted runs.
- **Acceptance criteria**:
  - [ ] Capturing a window on a secondary monitor (negative-left layout) yields a non-blank PNG whose dimensions equal the window rect at device scale.
  - [ ] Automated check: mean pixel variance > threshold on 3 fixture windows across 2 monitors.
  - [ ] No regression on primary-monitor capture (byte-comparable size within ±10%).

**P2.6 — WebSocket reconnection hardening: keep backoff, add jitter + stale-socket watchdog** *(original audit #12 + follow-up finding #7)*

- **Problem**: Reconnect backoff exists but is deterministic (`Math.min(1000 * 2 ** retry, 10_000)` at `DshAPI.ts:1628`), so all windows reconnect in lockstep after an engine restart; additionally, a silently dead upstream (engine process swapped) does not fire `onclose`, and although `restart()` and `lastActivity()` exist (`DshAPI.ts:1099-1108`), nothing calls them periodically.
- **Root cause**: No jitter; no watchdog; `followAllSessions` retry is capped at 4 attempts (`DshAPI.ts:1273-1291`).
- **Proposed change**: (1) delay = `min(1000·2^retry, 10_000) · (0.5 + Math.random())`; (2) a 30 s watchdog in the workbench/island CUA consumers: if `lastActivity()` is older than 45 s while a run is active, call `restart()`; (3) raise `followAllSessions` retries to 8 with the same jitter. Files: `DshAPI.ts:1273-1291,1618-1632`; consumers in `islandCua.ts` (`ensureMux`).
- **Effort**: S (1–2 days).
- **Expected gain**: recovery after engine restart p95 < 2 s (vs up to 10 s + missed events); no reconnect storms.
- **Acceptance criteria**:
  - [ ] 20 simulated reconnects show delays spread across the jitter band (no two identical delays in a burst of 10).
  - [ ] Killing the engine mid-run triggers exactly one restart within 45 s and the run resumes with correct cursor (no duplicate/missed events).
  - [ ] `streams`/`followed`/`liveStreams` are empty after reconnect (no leaks).

### Phase 3 — Browser & Architecture (target: median ≤100 s; browser workflows no longer pay CLI overhead)

**P3.1 — Direct CDP integration to replace the external `agent-browser` CLI** *(original audit #5)*

- **Problem**: The documented browser path is an external CLI requiring `npm install -g agent-browser` + Chromium download (`agent-browser/SKILL.md:11-44`), executed through Bash. Every command pays two process hops (node → Playwright), output is parsed only after completion (`SKILL.md:84`), and crashes can leave daemons behind (`SKILL.md:346-353`). Session logs already show lighter `browser_*` tools (`browser_navigate` median 2.6 s, `browser_snapshot` 30 ms) — but they lack schemas, streaming, and state persistence.
- **Root cause**: No first-party browser runtime in the Rust layer; `crates/webdriver` is a debug-only WebDriver server gated behind `AI00_X_WEBDRIVER_PORT` (`webdriver/src/lib.rs:19-41`).
- **Proposed change**: New `crates/browser-cdp` (chromiumoxide or CDP over websocket) + `dsh-plugins/browser` exposing structured tools; process lifecycle owned by Rust (Job Object kill-on-close like `dsh_manager.rs:74-75`); streaming progress frames (feeds P3.3). Deprecate `agent-browser` skill after migration.
- **Effort**: L (3–4 weeks).
- **Expected gain**: −1.5 to −2 s per browser command (process-hop + startup overhead); eliminates setup friction; crash-safe lifecycle.
- **Acceptance criteria**:
  - [ ] `browser_navigate` p95 ≤ 3.0 s end-to-end (vs current CLI path) across 20 navigations.
  - [ ] No npm/global install required for a clean end-user install.
  - [ ] Killing the app never leaves an orphan Chromium process (verified after 10 forced kills).

**P3.2 — Structured tool schemas for browser tools (DSH plugin, JSON Schema validation)** *(follow-up finding #5)*

- **Problem**: Browser commands are freeform strings (`SKILL.md:88-134`); invalid input fails deep inside Playwright with opaque errors ("command failed") instead of being rejected at the tool boundary.
- **Root cause**: No machine-readable tool definitions; the model emits CLI text.
- **Proposed change**: Ship `dsh-plugins/browser/tools.json` with JSON Schemas for `browser_navigate`, `browser_snapshot`, `browser_click`, `browser_fill`, `browser_screenshot`, `browser_eval` (required fields, enums for `wait_until`, `@ref` pattern for targets); validation happens in the plugin adapter before dispatch. Files: new `dsh-plugins/browser/` (tools.json + adapter), `crates/agent-host/src/dsh_manager.rs` (plugin row).
- **Effort**: M (1 week, parallel with P3.1).
- **Expected gain**: invalid-call failures surfaced in <50 ms with a schema message instead of a 2–10 s browser round-trip; fewer retry loops.
- **Acceptance criteria**:
  - [ ] Malformed calls (missing `url`, bad `@ref`) are rejected with a schema error naming the field, without launching/killing a browser page.
  - [ ] 100% of successful calls in a 20-task sample validate against the shipped schemas.
  - [ ] Tool definitions appear in the model's tool catalog for the island-cua preset (verified via `session/modelCatalog` tool listing).

**P3.3 — Streaming progress for browser commands** *(follow-up finding #4)*

- **Problem**: The model learns nothing until a command completes — a navigation that takes 8 s is indistinguishable from a hang; snapshots are parsed only after the fact (`SKILL.md:46-67`).
- **Root cause**: CLI stdout is batch-oriented; no event channel.
- **Proposed change**: Emit `tool/progress` frames from the browser plugin at stages `navigating → committed → domcontentloaded → networkidle → done` with elapsed ms; extend `DshMuxFrame` (`DshAPI.ts:231-272`) and render in the island through P1.3's progress list. Files: `dsh-plugins/browser/`, `DshAPI.ts`, `islandCua.ts`.
- **Effort**: M (1 week; depends on P3.1).
- **Expected gain**: perceived responsiveness; early abort of wrong navigations saves full command time (~2–8 s per mistake).
- **Acceptance criteria**:
  - [ ] ≥4 progress frames per navigation, first frame within 300 ms of the call.
  - [ ] Island shows "navigating example.com…" before the page commits.
  - [ ] A user-initiated stop during navigation aborts within 500 ms.

**P3.4 — Browser session state auto-restore** *(original audit #9 + follow-up finding #3)*

- **Problem**: Auth flows require explicit `state save/load` or `--session-name` (`SKILL.md:151-188`); island runs start logged-out unless the model remembers to load state — repeated login steps are pure latency.
- **Root cause**: No integration between DSH topic/session identity and browser storage state.
- **Proposed change**: After a successful login-like navigation, persist cookies+localStorage to the DSH session projection keyed by the island topic id; auto-inject on the next browser session for the same topic; encrypt at rest using the same mechanism as `AGENT_BROWSER_ENCRYPTION_KEY` (`SKILL.md:179-181`). Respect an explicit "fresh session" instruction. Files: `dsh-plugins/browser/`, `islandCua.ts` (pass topic id in brief), `concierge.ts`.
- **Effort**: M (1 week; depends on P3.1).
- **Expected gain**: removes 2–4 authentication steps per repeat task (~15–40 s on authenticated workflows).
- **Acceptance criteria**:
  - [ ] Second run against the same site starts authenticated with zero login tool calls (session-log evidence).
  - [ ] State is stored encrypted and scoped per topic; deleting the topic deletes the state.
  - [ ] Explicit "use a clean browser" instruction yields an unauthenticated session.

**P3.5 — Annotated screenshot ref caching** *(follow-up finding #6)*

- **Problem**: `--annotate` produces `@eN` refs (`SKILL.md:369-380`) but nothing persists the ref→selector map; refs die on any DOM change (`SKILL.md:355-367`) and the island side has no store, so the next action often pays a fresh `Snapshot` (median 5.5 s, p95 71.6 s in CUA sessions).
- **Root cause**: Refs are ephemeral in CLI output; no ref store in the session projection.
- **Proposed change**: Persist `{ref → {role, name, selector, snapshotRevision}}` alongside the browser session (P3.4 storage); allow `browser_click @eN` to resolve from cache when `snapshotRevision` is current, else force re-snapshot with a single cheap diff (`browser_snapshot --since`-style) instead of a full one. Files: `dsh-plugins/browser/`, `islandCua.ts`.
- **Effort**: S (3–4 days; depends on P3.1/P3.2).
- **Expected gain**: −1 full `Snapshot` per action batch where cache is valid (~5 s median, up to 70 s at p95).
- **Acceptance criteria**:
  - [ ] In a 10-action form-fill fixture, full snapshots drop from 10 to ≤3 (cache hit on unchanged revision).
  - [ ] Stale-cache detection: after a navigation, the next `@ref` click does not silently use a stale selector (fixture test).
  - [ ] Median time between consecutive clicks in the fixture decreases ≥30%.

**P3.6 — Parallel execution of independent observation tools** *(v1 finding; "sequential steps that could parallelize")*

- **Problem**: `snapshot` and `read_document`/`get_window_state` are executed strictly sequentially; measured reads: n=87, median 4.1 s each, p95 71.0 s. Two independent reads cost the sum, not the max.
- **Root cause**: The engine dispatches tool calls serially; the island monitor assumes one outstanding call per revision (`islandCua.ts:170-179`).
- **Proposed change**: (a) In the island-cua preset brief, allow batching of observation-only calls in one step (engine support permitting); (b) in the monitor, treat a batch as a set keyed by revision and compute the timeout as `max`, not `sum`; (c) if engine batching is unavailable, at minimum issue `Screenshot` concurrently with `get_window_state` from the preset's tool wrapper. Files: `islandCua.ts:170-204`, `crates/agent-host/patches/<version>/capability-rows.yml.tmpl`, DSH engine request (upstream feature flag).
- **Effort**: L (1.5 weeks; partially blocked on engine capability).
- **Expected gain**: −min(t1,t2) per parallel pair; on the measured read-tool mix, −2 to −4 s per step that needs two observations.
- **Acceptance criteria**:
  - [ ] A `snapshot + get_window_state` pair completes in max(t1,t2)+200 ms.
  - [ ] Results map correctly to call ids under interleaving (stress test with 50 simulated frames).
  - [ ] One failing branch does not fail the other (partial results still verify).

### Backlog

**B1 — Cross-platform Computer Use** *(original audit #10 + follow-up finding #10)*

- **Problem**: `island_cua.rs` is `#[cfg(windows)]` only (`island_cua.rs:62-116`; non-Windows returns hard errors); macOS/Linux users get no Computer Use.
- **Root cause**: Win32-specific capture (GDI) and UIA integration; no platform abstraction.
- **Proposed change**: Introduce a `platform` trait (`capture_window`, `region_image`, `list_windows`, input synthesis) with a macOS (CGWindowList + AXUIElement) and Linux (X11/Wayland portal) backend; keep the current Windows module as one implementation. Files: new `island_cua/platform/` module split; desktop crate wiring.
- **Effort**: L (multi-quarter; keep out of the current roadmap).
- **Expected gain**: feature parity; no latency effect on Windows.
- **Acceptance criteria** (when scheduled):
  - [ ] On macOS: capture + list_windows + click/type round-trip succeed on a fixture app.
  - [ ] The same island-cua preset brief works unchanged (no platform-specific instructions).
  - [ ] Windows behavior is byte-for-byte unchanged (existing tests pass).

---

## 4. ID Mapping Table

### 4.1 Original audit issues → plan entries

| Original audit # | Issue | Plan entry |
|---|---|---|
| 1 | Computer Use verification timeout too short (fixed 120 s) | **P2.2** |
| 2 | No progressive streaming of tool results to Island UI | **P1.3** |
| 3 | Observation window too small for verification | **P1.5** |
| 4 | No recovery strategy for stuck tool calls | **P2.1** |
| 5 | Browser integration lacks a direct protocol (external CLI) | **P3.1** |
| 6 | Approval gate only covers PowerShell | **P2.3** |
| 7 | Window screenshot may be missing (silent) | **P2.4** |
| 8 | No decision routing cache | **P1.6** |
| 9 | Browser session state not auto-restored | **P3.4** |
| 10 | Computer Use Windows-only | **B1** |
| 11 | No multi-monitor explicit handling | **P2.5** |
| 12 | DSH WebSocket reconnection lacks backoff/jitter | **P2.6** |

### 4.2 Follow-up review findings → plan entries

| Follow-up # | Finding | Plan entry |
|---|---|---|
| 1 | Unified `ToolResult` envelope | **P1.2** |
| 2 | Screenshot capture failure is silent (`island_cua.rs:281`) | **P2.4** |
| 3 | Browser session state auto-restore | **P3.4** |
| 4 | Streaming progress for browser commands | **P3.3** |
| 5 | Structured tool schemas (DSH plugin, JSON Schema) | **P3.2** |
| 6 | Annotated screenshot ref caching | **P3.5** |
| 7 | WS reconnection backoff + jitter | **P2.6** |
| 8 | Multi-monitor handling (`GetDC(None)`) | **P2.5** |
| 9 | Latency budget tracking spans | **P1.1** |
| 10 | Cross-platform Computer Use | **B1** |

### 4.3 New findings from the session-record analysis (v2-only) → plan entries

| Finding | Evidence | Plan entry |
|---|---|---|
| Model round-trips dominate (58% of median run) | §1.3/§1.4 | **P1.7** |
| Fixed 400 ms mux wait + retry sleeps | `islandCua.ts:813,758,747` | **P1.4** |
| Sequential independent observations | §1.4 read-tool stats | **P3.6** |

**Coverage check**: all 12 original audit issues, all 10 follow-up findings, and all 3 v2-only discoveries map to a numbered plan entry. Total: **20 plan entries** (P1.1–P1.7, P2.1–P2.6, P3.1–P3.6, B1).

---

## 5. Rollout Order

Quick wins first; each phase ships behind a flag and is validated with the P1.1 telemetry before the next begins.

1. **Week 1**: P1.1 (instrumentation) → record a 20-run baseline; P1.4 (mux wait); P1.5 (observation window).
2. **Week 2**: P1.2 (ToolResult envelope) → P1.3 (streaming progress); P1.6 (decision cache).
3. **Weeks 3–4**: P1.7 (model tier + context slimming) — the largest lever; re-measure medians against the §1 baseline.
4. **Weeks 5–7**: P2.1 (per-tool timeout) → P2.4 (screenshot hard-fail) → P2.5 (multi-monitor) → P2.2 (dynamic timeout) → P2.6 (WS hardening) → P2.3 (approvals).
5. **Weeks 8–12**: P3.1 (CDP) → P3.2 (schemas) → P3.3 (browser progress) → P3.5 (ref cache) → P3.4 (session restore) → P3.6 (parallel reads, gated on engine support).
6. **Backlog**: B1 cross-platform, scheduled only after Phase 3 metrics are stable.

**A/B and rollback**

- Phases 1 and 2: 10% → 50% → 100% cohort rollout; compare against the P1.1 baseline.
- Automatic rollback triggers: run success rate drops >5 points below baseline; p95 total latency increases >20%; user cancellation of runs increases >30%; error rate doubles.
- Phase 3 (CDP): ship beside the `agent-browser` CLI behind `ENABLE_CDP_BROWSER`; keep the CLI for one release cycle.

---

## 6. Final Validation Checklist

**Before Phase 1 ships**

- [ ] P1.1 telemetry reproduces §1 medians within ±10% on a 20-run re-analysis.
- [ ] P1.3: p95 `tool/result`→visible-update < 500 ms; progress list renders during a 15-step run.
- [ ] P1.4: `mux_wait_ms` p95 < 400 ms; zero missed first-turn events in 20 runs.
- [ ] P1.5: verification success ≥ 80% on the 10-task labeled set.
- [ ] P1.6: cache hit rate ≥ 25%, p95 cached decision < 50 ms, no cross-topic staleness.
- [ ] P1.7: median `gap_ms` ≤ 5.0 s; `first_response_ms` ≤ 4.5 s; success rate ≥ baseline.

**Before Phase 2 ships**

- [ ] P2.1: no tool call >30 s in telemetry; simulated hang recovers or fails specifically within 60 s.
- [ ] P2.2: timeout table unit-tested; premature-failure rate −60%.
- [ ] P2.3: destructive-click and password-field fixtures trigger approval; safe actions do not.
- [ ] P2.4: zero blind runs; minimized-window fixture aborts with user message within 2 s.
- [ ] P2.5: secondary-monitor capture non-blank and correctly sized; primary unchanged.
- [ ] P2.6: jittered reconnect confirmed; engine-kill mid-run resumes with no duplicate/missed events.

**Before Phase 3 ships**

- [ ] P3.1: `browser_navigate` p95 ≤ 3.0 s; no orphan Chromium after 10 forced app kills; no npm dependency.
- [ ] P3.2: malformed calls rejected with field-level schema errors; catalog shows the tools.
- [ ] P3.3: ≥4 progress frames per navigation; first frame < 300 ms; stop aborts < 500 ms.
- [ ] P3.4: repeat runs start authenticated; encrypted, topic-scoped, deleted with the topic.
- [ ] P3.5: full snapshots reduced ≥60% in the form-fill fixture; stale-ref protection verified.
- [ ] P3.6: parallel pair completes in max(t1,t2)+200 ms; call-id mapping correct under interleaving.

**Global exit criteria for the program**

- [ ] Median total run ≤ 100 s (from 168.4 s measured).
- [ ] p95 total run ≤ 180 s and **no run without a visible progress signal for more than 10 s**.
- [ ] Run success rate ≥ 85%; user cancellation rate −50% from baseline.
- [ ] B1 remains the only unstarted item, explicitly deferred.

---

## 7. 实施状态（2026-12-07 核对）

本节记录代码面落地情况与验证情况，**与上面的验收判据分开**：代码写完 ≠ 判据达成。
所有以实测数据为判据的条目目前都**未验证**——`island_cua_telemetry.ndjson` 尚未产生任何记录
（P1.1 的埋点刚补齐，还没跑过带埋点的构建）。

### 7.1 本轮验证结果

| 检查 | 结果 |
|---|---|
| `islandCuaPolicy.test.ts`（P2.1/P2.2/P2.3 纯函数） | 18/18 通过 |
| `pnpm run type-check:web` | 通过 |
| `pnpm run lint:web` | 0 error（3 个 warning 在 `music-window/`，与本计划无关） |
| `cargo check --release`（browser-cdp / agent-host / desktop） | 通过 |
| `cargo clippy --release --all-targets -- -D warnings`（同上三个 crate） | 通过（修掉 `island_summon.rs` 一处 `type_complexity`） |
| `cargo fmt --all -- --check` | 通过 |
| `cargo test --release -p ai00-x-browser-cdp` | 3/3 通过 |

### 7.2 逐条状态

| 条目 | 代码面 | 判据验证 | 仍缺 |
|---|---|---|---|
| **P1.1** 阶段埋点 | ✅ spans 收集 + `island_cua_telemetry` 命令落 NDJSON + 11 字段补显式 null（`nullSpans` 写成因）+ 停止/换窗口/全部建会话前中止路径都上报 | ❌ 无数据 | 跑 20 轮带埋点的构建，再按 §1 脚本复算 |
| **P1.2** 统一信封 | ✅ `shared/types/tool-result.ts` + 监听器先解析信封再兜底；成功判定已删掉 `/^(?:Error:\|Error capturing\|Not connected)/i` | ❌ 无数据 | Windows-MCP / CUA bridge 侧尚未全面吐信封，≥95% 覆盖率大概率不达标 |
| **P1.3** 进度流式上岛 | ✅ `progressSteps`（最近 8 条）+ `IslandChat` 渲染 + `tool/progress` 帧 | ❌ 无数据 | p95 `ui_feedback_delay_ms` < 500 ms 待测 |
| **P1.4** 订阅确认替代固定等待 | ✅ `waitMuxSubscribed()` 由 `session/subscribed` 帧驱动 | ❌ 无数据 | `mux_wait_ms` p50/p95 待测 |
| **P1.5** 观察窗扩容 | ✅ 最近 8 条；较早的头尾各 6KB；**最后一条不截断**（仅 120KB 硬顶）；每条带调用序号 | ❌ 无数据 | 10 题标注集上的验收成功率待测 |
| **P1.6** 决策缓存 | ✅ 5 分钟 TTL / 100 条 / key 含话题与材料 / 命中后重校验引用 / 命中标 `(cached)` | ❌ 无数据 | 命中率待测 |
| **P1.7** 步进回路提速 | ⚠️ ① CUA 专用模型设置已接（`islandModel('computer')` 进了会话创建）；③ 静态规则已移进 `ISLAND_CUA_PERSONA` 预设；② **工具面收窄已落地**（见 7.5） | ❌ 无数据 | revision 感知的旧观察丢弃需引擎能力 |
| **P2.1** 单工具看门狗 | ✅ 观察 15s / 交互 10s / 命令 30s / 导航 20s，占用上限 30s，超时跳过该步而非整轮失败 | ❌ 无数据 | 模拟挂死 `Snapshot` 的恢复行为待测 |
| **P2.2** 动态工作流超时 | ✅ 抽到 `islandCuaPolicy` 并单测 | ✅ 表格判据已过（18 条单测） | 「过早失败率 −60%」需实测 |
| **P2.3** 三档审批 | ✅ safe / high-risk / contextual 三档 + 原因文案 | ✅ 夹具判据已过（单测） | 岛上的审批弹窗实机表现待看 |
| **P2.4** 截图硬失败 | ✅ 类型化 `CaptureError`（ScreenshotUnavailable / WindowUnavailable / Other）+ 3×150ms 重试 + 建会话前中止；**最小化窗口重试前 `SW_RESTORE` 还原一次** | ❌ 无数据 | 实机最小化夹具待验证 |
| **P2.5** 多显示器 | ✅ `SM_*VIRTUALSCREEN` 归一化 + 退化帧检测 + `PrintWindow` 兜底 | ❌ 无数据 | 副屏负坐标夹具待实机验证 |
| **P2.6** WS 抖动与看门狗 | ✅ `jittered()` + 30s 看门狗 / 45s `restart()` + `followAllSessions` 重试提到 8 | ❌ 无数据 | 杀引擎后的续跑游标待测 |
| **P3.1** 直连 CDP | ✅ `crates/browser-cdp`（含 Job Object kill-on-close）+ `dsh-plugins/browser` + 宿主 `/ai00-internal/browser/*` | ❌ 无数据 | `agent-browser` skill **未标弃用**；`browser_navigate` p95 与孤儿进程待测 |
| **P3.2** 工具 schema | ✅ `tools.json` 单一真源 + 派发前校验（type/required/enum/minLength/pattern/additionalProperties） | ❌ 无数据 | 模型工具目录里是否出现待核 |
| **P3.3** 浏览器进度帧 | ✅ 插件发 `tool/progress`，宿主帧类型与岛上渲染已接 | ❌ 无数据 | 每次导航 ≥4 帧、首帧 <300ms 待测 |
| **P3.4** 会话状态自动恢复 | ✅ `browser_state.rs`：AES-256-GCM（机器 id 派生密钥）、按话题哈希分文件 | ❌ 无数据 | 「第二次运行零登录调用」待测 |
| **P3.5** ref 缓存 | ✅ ref→selector 缓存 + revision + `since_revision` 增量快照 | ❌ 无数据 | 表单夹具上快照次数下降幅度待测 |
| **P3.6** 并行观察 | ❌ **未做，且已用数据确认被引擎阻塞**（见 7.5） | ❌ | 需引擎支持同一步并行派发 |
| **B1** 跨平台 | ❌ 未开始（计划内明确延后） | — | — |

### 7.3 本轮修掉的两个真实缺陷

单测暴露、不是测试写错：

- **Office 档漏掉 PowerPoint**：进程名是 `POWERPNT.EXE`，原正则只认 `powerpoint`，
  Office 窗口拿不到 ×2（120s < 判据要求的 240s）。已把 `powerpnt` / `winword` 补进 Office 档。
- **浏览器 + 「打开」违反自己的判据**：浏览器 ×1.3 叠加启动动词 ×1.5 会算出 234s，
  而 P2.2 判据要求「简单浏览器导航 ≤160s」。已改为**浏览器档不再叠加「启动/打开」权重**
  （目标窗口已是浏览器时这是导航而非拉起进程，×1.3 已覆盖导航等待），「安装/下载」照旧加权。

另外修通了两处会直接卡住交付的问题：

- `build:web` 在 `lint:style` 直接挂掉（合并回来的 WIP 带来的）：
  `ClickEffectRenderer.scss` 的 `text-shadow` 值内部夹了注释，
  `declaration-strict-value` 按逗号切段时把整段当成一个非法值。注释上移即可，阴影不变。
- `clippy -D warnings` 在 `island_summon.rs` 报 `type_complexity`，已抽 `HookState` 别名。

### 7.4 两个待决策点

1. **P2.4 最小化窗口行为已按计划实现**（重试前 `SW_RESTORE` 还原一次），不再需要决策。
2. **P1.7② 的剩余部分**（revision 感知地丢弃被取代的观察输出）**没有宿主侧钩子**：
   `windows_mcp` / `cua_driver_native` 都是引擎直连的外部 MCP server，宿主不在工具结果路径上，
   改不了模型可见历史。要做只能改引擎。

### 7.5 用会话日志量出来的结论（2026-12-07）

数据源：本机 `%APPDATA%\Ai00-X\dsh\sessions` 下全部 **18 个 `agentPreset: island-cua` 会话**
（多帧 zstd，需 `read_across_frames` 才能读全；只解第一帧会只拿到 1 条 `session` 记录）。

**（a）当前预设一次都没跑过 —— 这是最大的缺口。**
18/18 个会话的 `system/message` 都是**旧 persona**（还在说 "Use Playwright MCP"），
没有一个出现新的 `ISLAND_CUA_PERSONA`。也就是说合并回来的整套 WIP
（CDP 浏览器、工具白名单、单工具看门狗、三档审批、信封、遥测）**从未真正执行过**，
§1 的全部基线数字都来自旧栈。文档里所有「代码已落地」都不等于「跑通过」。

**（b）模型可见上下文的大头是工具目录，不是历史。**
`request/header.tools` 实测：最坏会话 **152,232 字节 / 106 个工具**，
其中 `cua_driver_native` 约 50 个、`playwright` 25 个、`windows_mcp` 17 个。
而同一批会话里 `system/message` 只有 ~5.7 KB、`tool/result` 文本中位仅 **358 字符**
（且 `content` 里**没有任何 image 块**，截图走 `read_image` 另一条路）。
所以「每步重发整份 transcript」并不是主要成本，**工具目录才是**。

当前预设已把工具面收窄：Windows-MCP 走 17 工具白名单（`--tools` 参数），
浏览器默认挂宿主 CDP 插件（`tools.json` 7 个工具）而不是 Playwright MCP（25 个）。
按 schema 体积估算，现目录约 **30 KB**，约为最坏基线的 **20%** —— 远超 P1.7 判据要求的
「≤ 基线 60%」。但这是**按 schema 估的，不是实跑量出来的**，仍需一次真实会话确认。

**（c）P3.6 被引擎阻塞，已用数据确认。**
178 步里模型一步发 ≥2 个 tool-call 的只有 **1 次**；18 个会话里
「上一个 call 未决时又来一个 call」出现 **0 次**——唯一那次多 call 也是串行派发。
即使 brief 里已经写了「Batch independent read-only observations in one step」，
模型几乎不这么做，引擎也不会并行。**P3.6 只能等引擎能力**，客户端改不动。

**（d）当前基线（同一批 18 个会话，按 `callId` 配对）**

| 指标 | 本次实测 | 计划 §1 基线 |
|---|---|---|
| model gap 中位 | **11.2 s**（n=163, p95 58.2 s, max 173.9 s） | 9.2 s |
| 首个回复中位 | 7.5 s（n=16, p95 11.8 s） | 7.7 s |
| 整轮中位 | 168.4 s（n=13） | 168.4 s |
| 工具耗时中位 | 2.5 s（n=178, p95 16.9 s, max 74.5 s） | — |
| 观察类 >30 s | 4/85（max 74.5 s，全是 `Snapshot`） | 10/178（max 127.6 s） |

两点口径差异要记下来：计划 §1.4 的 `Snapshot` max 127.6 s 在同样这 18 个会话上按 `callId`
配对量出来是 **74.5 s**；计划里「10/178 超过 30 s」本次量到观察类 4/85。
差异可能来自计划把仍在运行的会话也算了进去（§1.2 那条 38 工具的 running 会话），
复算时要把「是否只算 `turn/end` 完成的会话」写死，否则两套数字永远对不上。

模型用的是 `ai00s:deepseek-v4.1-flash`（`contextWindow: 128000`，云端），
不是本地 RWKV——所以 11.2 s 的 gap 是云端往返，P1.7 的「换更快的专用模型」仍然是主要杠杆。

