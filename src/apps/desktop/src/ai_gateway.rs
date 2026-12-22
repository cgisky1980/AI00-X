//! Ai00-X AI 网关：dsh `@ai00-x/ai-bridge` 插件的统一 LLM 入口。
//!
//! 端点（挂本地内嵌 Salvo 2100，仅本机监听）：
//! - `POST /ai00-internal/llm/v1/chat/completions` — OpenAI 兼容（含 SSE 流式）
//! - `GET  /ai00-internal/llm/v1/models` — 逻辑模型列表
//!
//! 分流策略（按请求 `model` 字段）：
//! - `local`（及旧别名 `rwkv-local`）→ 当前选中的本地 GGUF（自研 `ai00-engine serve`）
//! - `ai00-api` → 强制远程转发（AI00-API primary 模型；旧 id 仅作兼容别名）
//! - 其他引用（`ai00s:<子模型>` / `gguf-local:<路径>` / 自定义 id）→ 按引用
//!   经 client_factory 解析转发——与讨论通道（plugin_ai_complete）同一解析链。
//!
//! 鉴权：`X-Ai00-Internal-Token` 头匹配 `AI00_S_INTERNAL_TOKEN`（回退默认值）。

use bytes::Bytes;
use futures::StreamExt;
use salvo::http::StatusCode;
use salvo::prelude::*;
use serde_json::{json, Value};

use ai00_x_core::infrastructure::ai::client_factory::{ai00_s_internal_token, AIClientFactory};
use ai00_x_core::service::config::get_global_config_service;

/// 逻辑模型 id（对 dsh provider UI 暴露）。
pub const MODEL_AUTO: &str = "ai00-auto";
pub const MODEL_RWKV: &str = "rwkv-local";
/// 逻辑本地模型入口：解析到用户选择的本地后端（RWKV 或 GGUF）。
pub const MODEL_LOCAL: &str = "local";
/// 远端网关（AI00-API）入口：按配置的 primary 槽转发。
pub const MODEL_REMOTE: &str = "ai00-api";
/// 旧入口 id 的兼容别名：仅接受，不再对外通告（存量会话/配置迁移用）。
pub const MODEL_REMOTE_LEGACY: &str = "ai00-salvo";

#[derive(Debug, Clone, Copy, Default)]
struct GatewayTokenUsage {
    prompt: u32,
    completion: u32,
    cached_prompt: Option<u32>,
}

impl GatewayTokenUsage {
    fn from_openai(value: &Value) -> Option<Self> {
        let usage = value.get("usage")?;
        let prompt = usage.get("prompt_tokens")?.as_u64()?;
        let completion = usage.get("completion_tokens")?.as_u64()?;
        // 缓存命中字段各家不一：OpenAI 走 prompt_tokens_details.cached_tokens，
        // DeepSeek 走 prompt_cache_hit_tokens，Anthropic 走 cache_read_input_tokens，
        // 部分网关用 input_tokens_details。逐一兜底，命中任一即可。
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|v| v.get("cached_tokens"))
            .and_then(Value::as_u64)
            .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
            .or_else(|| usage.get("cache_read_input_tokens").and_then(Value::as_u64))
            .or_else(|| {
                usage
                    .get("input_tokens_details")
                    .and_then(|v| v.get("cached_tokens"))
                    .and_then(Value::as_u64)
            });
        Some(Self {
            prompt: u32::try_from(prompt).unwrap_or(u32::MAX),
            completion: u32::try_from(completion).unwrap_or(u32::MAX),
            cached_prompt: cached.map(|v| u32::try_from(v).unwrap_or(u32::MAX)),
        })
    }
}

fn gateway_usage_from_sse_line(line: &str) -> Option<GatewayTokenUsage> {
    let data = line.trim().strip_prefix("data:")?.trim();
    if data == "[DONE]" {
        return None;
    }
    let value = serde_json::from_str::<Value>(data).ok()?;
    GatewayTokenUsage::from_openai(&value)
}

/// dsh 网关调用的计量上下文。只负责观测，不改变模型路由决策。
#[derive(Clone)]
struct GatewayUsage {
    session_id: Option<String>,
    requested_model: String,
    route: String,
    fallback_reason: Option<String>,
    /// 本次请求发往服务端的 `X-Request-Id`（服务端计费账本同值，用于对账积分）。
    request_id: Option<String>,
    /// 本回合已完成的工具轮数（观测值，用于验证熔断是否按预期生效）。
    tool_rounds: Option<usize>,
    started: std::time::Instant,
}

impl GatewayUsage {
    fn new(session_id: Option<String>, requested_model: String, route: &str) -> Self {
        Self {
            session_id,
            requested_model,
            route: route.to_string(),
            fallback_reason: None,
            request_id: None,
            tool_rounds: None,
            started: std::time::Instant::now(),
        }
    }

    fn with_tool_rounds(&self, rounds: usize) -> Self {
        let mut next = self.clone();
        next.tool_rounds = Some(rounds);
        next
    }

    fn with_request_id(&self, request_id: String) -> Self {
        let mut next = self.clone();
        next.request_id = Some(request_id);
        next
    }

    fn with_route(&self, route: &str) -> Self {
        let mut next = self.clone();
        next.route = route.to_string();
        next
    }

    async fn record(
        &self,
        actual_model: &str,
        local: bool,
        usage: Option<GatewayTokenUsage>,
        ttft_ms: Option<u64>,
    ) {
        let usage_known = usage.is_some();
        let usage = usage.unwrap_or_default();
        crate::api::ai_usage_api::record_usage(crate::api::ai_usage_api::AiUsageRecord {
            at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
            plugin_id: "dsh-agent".to_string(),
            tag: None,
            model: actual_model.to_string(),
            local,
            prompt_tokens: usage.prompt,
            completion_tokens: usage.completion,
            latency_ms: self.started.elapsed().as_millis() as u64,
            ttft_ms,
            tool_rounds: self.tool_rounds,
            session_id: self.session_id.clone(),
            requested_model: Some(self.requested_model.clone()),
            route: Some(self.route.clone()),
            fallback_reason: self.fallback_reason.clone(),
            cached_prompt_tokens: usage.cached_prompt,
            usage_known: Some(usage_known),
            request_id: self.request_id.clone(),
        })
        .await;
    }
}

const INTERNAL_TOKEN_HEADER: &str = "x-ai00-internal-token";

/// 网关响应禁止缓存。
#[handler]
async fn no_cache(res: &mut Response) {
    res.headers_mut().insert(
        salvo::http::header::CACHE_CONTROL,
        salvo::http::HeaderValue::from_static("no-cache, no-store, must-revalidate"),
    );
}

/// 挂到主 router 的网关子路由（外层 server.rs 已挂 "ai00-internal" 前缀）。
pub fn router() -> Router {
    Router::with_path("llm")
        .push(
            Router::with_path("v1/models")
                .hoop(no_cache)
                .get(list_models),
        )
        .push(
            Router::with_path("v1/chat/completions")
                .hoop(no_cache)
                .post(chat_completions),
        )
}

/// 收集配置里出现的 `ai00s:<子模型>` 引用（去重、保序）。
///
/// 这些是 AI00-API 的真实模型（默认主模型 / 快速模型 / 各 agent 绑定），
/// 通告给 dsh 后弹层显示具体模型名，而不是网关入口本身。
fn configured_ai00s_refs(ai: &ai00_x_core::service::config::AIConfig) -> Vec<String> {
    let mut refs: Vec<String> = Vec::new();
    let mut push = |value: Option<&String>| {
        if let Some(v) = value {
            let v = v.trim();
            if v.starts_with("ai00s:") && !refs.iter().any(|r| r == v) {
                refs.push(v.to_string());
            }
        }
    };
    push(ai.default_models.primary.as_ref());
    push(ai.default_models.fast.as_ref());
    for v in ai.agent_models.values() {
        push(Some(v));
    }
    for v in ai.func_agent_models.values() {
        push(Some(v));
    }
    refs
}

/// 拉取服务端模型目录（公开端点 `/ai00-s/api/ai/models`），返回全部子模型。
///
/// 网关只做「补通告」：服务端有、本机配置里没绑定的子模型也要让引擎能选，
/// 否则模型选择器可见但 `session/model-unavailable`。失败返回空，不影响列表。
///
/// 注意：**不再按 `locked` 过滤**（2026-11-08 用户要求「模型先都别上锁」）。
/// 是否可用交由服务端在真正调用时判定（未授权会返回 401/额度错误，UI 有人话提示）；
/// 过滤掉则引擎目录里根本没有该模型，选择器直接少项、用户误以为服务器没有。
/// 服务端模型目录条目：(子模型 id, 展示名, 思考能力元数据 `reasoning`)。
struct RemoteAi00sModel {
    id: String,
    name: String,
    reasoning: Option<Value>,
}

async fn fetch_remote_ai00s_models(base_url: &str) -> Vec<RemoteAi00sModel> {
    let url = format!("{}/ai00-s/api/ai/models", base_url.trim_end_matches('/'));
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(3))
        .build()
    {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    let resp = match client.get(&url).send().await {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let body: Value = match resp.json().await {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    body.get("data")
        .and_then(|d| d.get("data"))
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    let id = m.get("id")?.as_str()?.trim().to_string();
                    if id.is_empty() {
                        return None;
                    }
                    let name = m
                        .get("display_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(&id)
                        .to_string();
                    let reasoning = m.get("reasoning").filter(|v| v.is_object()).cloned();
                    Some(RemoteAi00sModel {
                        id,
                        name,
                        reasoning,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

#[handler]
async fn list_models(res: &mut Response) {
    // 静态逻辑模型 + 用户已配置的具体模型引用（讨论通道同源，dsh 侧
    // 模型选择器可见可选；桥按 id 透传回网关按引用解析）。
    // ai00-auto 不再广告（弹层去 auto）：主会话钉远端、编排 worker 内部
    // 使用该 id 走 SmartRouter，分流语义保留（存量会话/aux 兼容）。
    let (_, local_display, local_cw) = crate::local_models::selected_local_info().await;
    let mut data = vec![
        json!({"id": MODEL_LOCAL, "object": "model", "name": format!("Ai00-X 本地模型 · {local_display}"), "contextWindow": local_cw.unwrap_or(65536), "owned_by": "ai00-x"}),
        json!({"id": MODEL_REMOTE, "object": "model", "name": "AI00-API", "contextWindow": 128000, "owned_by": "ai00-x"}),
    ];
    if let Ok(service) = get_global_config_service() {
        if let Ok(config) = service
            .get_config::<ai00_x_core::service::config::GlobalConfig>(None)
            .await
        {
            // AI00-API 的具体子模型（default_models / agent_models 里配置的
            // `ai00s:<子模型>`）逐个通告——dsh 弹层里看到的是真实模型名，
            // 而不是网关入口本身。contextWindow 不低于 AI00-API 入口的 128k：
            // 引擎在「窗口变小」时会拒绝切换并保留原模型，本地 RWKV→远端
            // 这类放大切换才不会卡住。
            let ai00s_cw = config
                .ai
                .models
                .iter()
                .find(|m| m.id == "ai00s")
                .and_then(|m| m.context_window)
                .filter(|v| *v > 0)
                .unwrap_or(128_000)
                .max(128_000);
            // 服务端目录先拉：既用于补通告，也用于裁剪已下架的存量引用。
            // 失败静默沿用配置项（离线时不能把可用模型也裁掉）。
            let server_models = fetch_remote_ai00s_models(&config.app.ai00_s_base_url).await;
            let known_subs: Option<std::collections::HashSet<String>> = if server_models.is_empty()
            {
                None
            } else {
                Some(server_models.iter().map(|m| m.id.clone()).collect())
            };
            for sub in configured_ai00s_refs(&config.ai) {
                let name = sub.strip_prefix("ai00s:").unwrap_or(&sub).to_string();
                // 下架/改名后的存量引用（如 GLM-4.7-Flash）不再通告：否则引擎会把
                // 会话切到必然 404 的模型，用户看到的就是 upstream model_not_found。
                if let Some(known) = &known_subs {
                    if !known.contains(&name) {
                        log::warn!("[Gateway] drop stale ai00s ref from model list: {name}");
                        continue;
                    }
                }
                let mut item = json!({
                    "id": sub,
                    "object": "model",
                    "name": name,
                    "contextWindow": ai00s_cw,
                    "owned_by": "ai00-x",
                });
                if let Some(reasoning) = server_models
                    .iter()
                    .find(|m| m.id == name)
                    .and_then(|m| m.reasoning.clone())
                {
                    item["reasoning"] = reasoning;
                }
                data.push(item);
            }
            // 服务端目录补通告：本机配置没绑定的子模型（未锁定）也要可选，
            // 否则选择器里看不到 / 引擎拒绝会话模型。
            for remote in &server_models {
                let ref_id = format!("ai00s:{}", remote.id);
                if data.iter().any(|v| v["id"] == ref_id) {
                    continue;
                }
                let mut item = json!({
                    "id": ref_id,
                    "object": "model",
                    "name": remote.name,
                    "contextWindow": ai00s_cw,
                    "owned_by": "ai00-x",
                });
                if let Some(reasoning) = &remote.reasoning {
                    item["reasoning"] = reasoning.clone();
                }
                data.push(item);
            }
            for m in &config.ai.models {
                // "ai00s" 裸别名条目与 AI00-API 入口语义重叠，不下发
                if m.id.is_empty() || m.id == MODEL_RWKV || m.id == MODEL_AUTO || m.id == "ai00s" {
                    continue;
                }
                // contextWindow 随目录下发——dsh 桥透传给引擎，压缩预算据此计算
                let cw = if let Some(path) = m.id.strip_prefix("gguf-local:") {
                    crate::gguf_context::effective_context_window(std::path::Path::new(path)).await
                } else {
                    Some(m.context_window.filter(|v| *v > 0).unwrap_or(32768))
                };
                data.push(json!({
                    "id": m.id,
                    "object": "model",
                    "name": if m.name.is_empty() { m.id.clone() } else { m.name.clone() },
                    "contextWindow": cw,
                    "owned_by": "ai00-x",
                }));
            }
        }
    }
    res.body(json!({"object": "list", "data": data}).to_string());
}

/// 从破损 JSON 字符串里抢救第一个平衡的对象/数组（处理 `{...}{...}` 拼接、
/// 前导垃圾；不平衡输入放弃）。web_extract 本地筛选 JSON 解析复用。
/// 首个候选 parse 失败时继续尝试后续候选（模型可能先复述模板再输出真 JSON）。
pub(crate) fn salvage_balanced_json(s: &str) -> Option<Value> {
    let bytes = s.as_bytes();
    let mut start = 0;
    while start < bytes.len() {
        // 找下一个 '{' / '[' 候选起点
        let i = bytes[start..]
            .iter()
            .position(|&b| b == b'{' || b == b'[')
            .map(|p| start + p)?;
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut balanced_end = None;
        for (j, &b) in bytes[i..].iter().enumerate() {
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        balanced_end = Some(i + j);
                        break;
                    }
                }
                _ => {}
            }
        }
        match balanced_end {
            Some(end) => {
                if let Ok(v) = serde_json::from_str(&s[i..=end]) {
                    return Some(v);
                }
                // 该候选不是合法 JSON（如模板复述）：从下一字节继续找候选
                start = i + 1;
            }
            None => return None, // 不平衡：没有更多候选
        }
    }
    None
}

/// 入站清洗历史消息里的 `tool_calls[].function.arguments`：llama-server 渲染
/// 模板前会把 string arguments 严格 parse 成 JSON，小模型偶发拼接/截断输出
/// 会 500 毒死整个会话（2026-09-10 实录）。合法 string 原样保留（OpenAI 规范
/// arguments 为 string，远程端点要求）；仅修复非法值——抢救失败则替换 "{}"。
/// 返回修复条数。
fn sanitize_tool_call_args(body: &mut Value) -> usize {
    let Some(messages) = body.get_mut("messages").and_then(|v| v.as_array_mut()) else {
        return 0;
    };
    let mut fixed = 0;
    for message in messages.iter_mut() {
        let Some(calls) = message.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for call in calls.iter_mut() {
            let Some(func) = call.get_mut("function") else {
                continue;
            };
            let Some(raw) = func.get("arguments").and_then(|v| v.as_str()) else {
                continue; // 已是 object 或缺失——不动
            };
            if serde_json::from_str::<Value>(raw).is_ok() {
                continue; // 合法 string：保持类型不变
            }
            let repaired = salvage_balanced_json(raw)
                .map(|v| v.to_string())
                .unwrap_or_else(|| "{}".to_string());
            func["arguments"] = json!(repaired);
            fixed += 1;
        }
    }
    fixed
}

/// 请求是否携带分模式 state（header 优先，其次 body / extra_body）。
fn requested_state_mode_present(body: &Value, header: Option<&str>) -> bool {
    header.is_some()
        || body.get("state_mode").and_then(Value::as_str).is_some()
        || body
            .get("extra_body")
            .and_then(|b| b.get("state_mode"))
            .and_then(Value::as_str)
            .is_some()
}

#[handler]
async fn chat_completions(req: &mut Request, res: &mut Response) {
    // 鉴权
    let expected = ai00_s_internal_token();
    let provided = req
        .headers()
        .get(INTERNAL_TOKEN_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if provided != expected {
        res.status_code(StatusCode::UNAUTHORIZED);
        res.body(json!({"error": {"message": "invalid internal token"}}).to_string());
        return;
    }

    let body: Value = match req.parse_json().await {
        Ok(mut v) => {
            // 历史里小模型吐出的坏 tool-call 参数会毒死模板
            // 渲染（严格 parse 500，一条脏数据败掉整个会话）——入站统一修复
            let fixed = sanitize_tool_call_args(&mut v);
            if fixed > 0 {
                log::warn!("[ai-gateway] sanitized {fixed} malformed tool_call argument(s)");
            }
            v
        }
        Err(e) => {
            res.status_code(StatusCode::BAD_REQUEST);
            res.body(json!({"error": {"message": format!("invalid json: {e}")}}).to_string());
            return;
        }
    };

    // 空 messages 直接拒绝：本地 3B 在无历史时会把空 prompt 当续写任务，
    // 产出与请求无关的正文（2026-12-08 综合评测复现：HTTP 200 + 乱文）。
    let messages_ok = body
        .get("messages")
        .and_then(|v| v.as_array())
        .is_some_and(|messages| !messages.is_empty());
    if !messages_ok {
        res.status_code(StatusCode::BAD_REQUEST);
        res.body(json!({"error": {"message": "messages must be a non-empty array"}}).to_string());
        return;
    }

    let mut model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(MODEL_AUTO)
        .to_string();
    // 逻辑 `local` / 旧 `rwkv-local` 别名 → 当前选中的本地 GGUF 引擎模型；没有本地模型则走远端。
    if model == MODEL_LOCAL || model == MODEL_RWKV || model.starts_with("rwkv-local:") {
        let local = crate::local_models::selected_local_ref().await;
        model = if local.is_empty() {
            MODEL_REMOTE.to_string()
        } else {
            local
        };
    }
    let session_id = req
        .headers()
        .get("x-ai00-session-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    // 分模式初始 state 仅服务已退场的本地 RWKV 3B：显式携带即拒绝，避免静默忽略。
    let header_state_mode = req
        .headers()
        .get("x-ai00-state-mode")
        .and_then(|v| v.to_str().ok());
    if requested_state_mode_present(&body, header_state_mode) {
        res.status_code(StatusCode::BAD_REQUEST);
        res.body(
            json!({"error": {"message": "state_mode only applies to local RWKV (retired)"}})
                .to_string(),
        );
        return;
    }
    let tool_rounds = body
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|messages| crate::tool_session::count_turn_rounds(messages))
        .unwrap_or(0);
    let usage = GatewayUsage::new(session_id.clone(), model.clone(), "remote")
        .with_tool_rounds(tool_rounds);

    if model.starts_with("local-model:") || model.starts_with("gguf-local:") {
        match crate::local_models::activate(&model).await {
            Ok(reference) => {
                forward_to_ai00_salvo(body, res, &reference, usage.with_route("local")).await
            }
            Err(error) => {
                res.status_code(StatusCode::BAD_GATEWAY);
                res.body(json!({"error": {"message": error}}).to_string());
            }
        }
        return;
    }

    // 具体模型引用 / 逻辑入口 → 远端转发（本地仅通过上方的本地 GGUF 分支）。
    forward_to_ai00_salvo(body, res, &model, usage).await;
}

// ---------------------------------------------------------------------------
// 远程转发分支（AI00-API primary / 具体模型引用解析转发）
// ---------------------------------------------------------------------------

/// 本地失败降级目标：不可解析为远端客户端的引用（本地/智能路由逻辑 id）
/// 统一落到 primary 槽；具体远端引用（ai00s:xxx / 自定义 id / `ai00-api`）原样保留。
fn remote_fallback_ref(model: &str) -> &str {
    match model {
        MODEL_RWKV | MODEL_LOCAL | MODEL_AUTO => MODEL_REMOTE,
        _ => model,
    }
}

/// 该模型引用是否指向本地模型（逻辑 local / 内置 GGUF / 本地 RWKV）。
fn is_local_model_ref(value: &str) -> bool {
    let value = value.trim();
    value == MODEL_LOCAL
        || value == MODEL_RWKV
        || value.starts_with("local-model:")
        || value.starts_with("gguf-local:")
}

/// 「强制远端」该投哪个模型槽。
///
/// 用户可以把 primary 设成本地 Spark（本地优先省钱），但 `ai00-api` 是强制远端
/// 入口：云端 code_worker、本地失败自动降级都走它。primary 指向本地时
/// `resolve_model_selection("primary")` 找不到对应模型条目，每次云端请求都
/// 502（实测 code_worker 连续三次 `Primary model not configured or invalid`，
/// 代码类任务全部卡在 T1）。因此 primary 是本地模型时改投 fast 槽（远端），
/// 只有 fast 也缺失/本地时才保持 primary 让配置问题如实暴露。
fn remote_slot_for(primary: Option<&str>, fast: Option<&str>) -> &'static str {
    if !primary.is_some_and(is_local_model_ref) {
        return "primary";
    }
    match fast {
        Some(value) if !is_local_model_ref(value) => "fast",
        _ => "primary",
    }
}

/// 读全局配置判断远端槽（见 [`remote_slot_for`]）；配置不可用时维持 primary。
async fn remote_slot() -> &'static str {
    let Ok(service) = ai00_x_core::service::config::get_global_config_service() else {
        return "primary";
    };
    let Ok(config) = service
        .get_config::<ai00_x_core::service::config::GlobalConfig>(None)
        .await
    else {
        return "primary";
    };
    remote_slot_for(
        config.ai.default_models.primary.as_deref(),
        config.ai.default_models.fast.as_deref(),
    )
}

/// 远端折叠触发阈值（字符）：≈128k 窗口的 80%（128k token × ~3.5 字符 ≈ 448k，
/// 取 80% 后再留余量）。低于此值保留完整工具历史，避免把文件内容压成 300 字符。
const REMOTE_FOLD_TRIGGER_CHARS: usize = 320_000;

/// 估算历史字符压力：图片 `image_url` data URL 不按 base64 长度计入
/// （base64 体积不代表文本 token 压力；计入会误触发历史折叠，把多模态工具轮
/// 压成 `[工具] …` 伪文本，模型随后照抄一行文本就结束回合）。
fn history_pressure_chars(messages: &[Value]) -> usize {
    fn weight(value: &Value) -> usize {
        match value {
            Value::String(s) => s.chars().count(),
            Value::Array(items) => items.iter().map(weight).sum(),
            Value::Object(map) => {
                if map.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                    return 256;
                }
                map.values().map(weight).sum()
            }
            Value::Number(_) | Value::Bool(_) => 1,
            Value::Null => 0,
        }
    }
    messages.iter().map(weight).sum()
}

/// 远端历史是否需要兜底折叠：默认否（准确性优先），仅压力超阈值或
/// `AI00X_REMOTE_FOLD=1` 强制时折叠。
fn remote_fold_needed(messages: &[Value]) -> bool {
    if std::env::var("AI00X_REMOTE_FOLD").is_ok_and(|v| v == "1") {
        return true;
    }
    history_pressure_chars(messages) > REMOTE_FOLD_TRIGGER_CHARS
}

/// 转发到指定模型引用（OpenAI 兼容 SSE 透传）：`ai00-api` → primary 槽；
/// 其他引用（ai00s:/gguf-local:/自定义 id）按 client_factory 同一解析链直达。
/// 本地失败降级统一走此入口——逻辑 id（rwkv-local/ai00-auto）先经
/// [`remote_fallback_ref`] 映射，保证「本地失败自动降级远端」真实成立。
///
/// 远端首字节超时秒数（默认 60；`AI00X_REMOTE_FIRST_BYTE_SECS` 可覆盖，测试用）。
fn remote_first_byte_timeout_secs() -> u64 {
    std::env::var("AI00X_REMOTE_FIRST_BYTE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &u64| *v > 0)
        .unwrap_or(60)
}

/// 远端流空闲超时秒数（默认 180；`AI00X_REMOTE_IDLE_SECS` 可覆盖，测试用）。
///
/// 上游挂起时（实测自建 RWKV 通道「建预扣后不 settle」）不会主动断开；
/// 没有这个超时，引擎回合会静默结束、计划卡停住且无错误可重试。
///
/// 默认 90 → 180（2026-11-26 实机）：云端 worker 一次大文件 write 的流在
/// 推理后静默 90s 被我们主动切断，连续两轮 T2 因此失败（会话记录里
/// `upstream idle timeout: no data for 90s`）。这类静默多为上游排队/抖动，
/// 3 分钟仍无字节才判死；真正挂起时用户可用子代理卡上的「停止」立即收口。
fn remote_idle_timeout_secs() -> u64 {
    std::env::var("AI00X_REMOTE_IDLE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &u64| *v > 0)
        .unwrap_or(180)
}

/// 转发到指定模型引用（OpenAI 兼容 SSE 透传）：`ai00-api` → primary 槽；
/// 其他引用（ai00s:/gguf-local:/自定义 id）按 client_factory 同一解析链直达。
async fn forward_to_ai00_salvo(
    mut body: Value,
    res: &mut Response,
    model_ref: &str,
    usage: GatewayUsage,
) {
    // 历史折叠（按需）：**默认不再折叠**。折叠把已闭合工具段的参数压到 80 字符、
    // 结果压到 300 字符，远端模型（128k 窗口）读完一个文件再调一次工具，文件内容
    // 就没了——准确性优先，历史预算交给引擎压缩（它按完整历史算）。
    // 只在估算体量超过远端窗口 80% 时兜底折叠（防爆），
    // `AI00X_REMOTE_FOLD=1` 可强制恢复旧行为（A/B 与回退用）。
    if let Some(obj) = body.as_object_mut() {
        if let Some(messages) = obj.get("messages").and_then(|v| v.as_array()) {
            if remote_fold_needed(messages) {
                let folded = crate::tool_session::fold_tool_segments(messages, false);
                log::info!(
                    "[ai-gateway] folded tool segments (pressure): {} -> {} messages",
                    messages.len(),
                    folded.len()
                );
                obj.insert("messages".to_string(), json!(folded));
            }
        }
    }
    let resolve_key = match remote_fallback_ref(model_ref) {
        MODEL_REMOTE | MODEL_REMOTE_LEGACY => remote_slot().await,
        other => other,
    };
    // 恢复登录态：dsh 侧请求可能先于任何前端登录流程到达，
    // AI00S_AUTH_TOKEN 是内存态——从 vault 兜底恢复（幂等，已有则秒回）。
    let _ = crate::auth::ensure_auth_synced().await;
    let mut client = match AIClientFactory::get_global() {
        Ok(f) => match f.get_client_resolved(resolve_key).await {
            Ok(c) => c,
            Err(e) => {
                res.status_code(StatusCode::BAD_GATEWAY);
                res.body(
                    json!({"error": {"message": format!("model `{resolve_key}` unavailable: {e}")}})
                        .to_string(),
                );
                return;
            }
        },
        Err(e) => {
            res.status_code(StatusCode::INTERNAL_SERVER_ERROR);
            res.body(
                json!({"error": {"message": format!("config service unavailable: {e}")}})
                    .to_string(),
            );
            return;
        }
    };

    let actual_model = client.config.model.clone();
    let actual_local =
        resolve_key.starts_with("gguf-local") || client.config.name.starts_with("gguf-local");

    // 覆写 model 为 primary 配置的模型名，强制流式并请求真实 usage。
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".to_string(), json!(actual_model.clone()));
        obj.insert("stream".to_string(), json!(true));
        let options = obj.entry("stream_options").or_insert_with(|| json!({}));
        if let Some(options) = options.as_object_mut() {
            options.insert("include_usage".to_string(), json!(true));
        }
        // 会话标识透传：服务端按 session_id 聚合积分账单，供客户端展示「本回合消耗 / 会话累计」
        if let Some(sid) = usage.session_id.as_deref().filter(|s| !s.is_empty()) {
            obj.insert("session_id".to_string(), json!(sid));
        }
    }
    // 本地 GGUF（Spark 等混合推理模型）：工具轮之后的收尾回答默认关闭 thinking。
    // 实测开启时收尾答会隐藏生成 1000+ 推理 token（~8s/轮），dsh 只收到最终短答；
    // 首轮带工具调用时保留 thinking（关闭后 1.7B 模型实测会漏发 tool call、只口头声称已调用）。
    // 调用方显式传 enable_thinking 时优先。
    let has_tool_result = body
        .get("messages")
        .and_then(|v| v.as_array())
        .is_some_and(|messages| {
            messages
                .iter()
                .any(|message| message.get("role").and_then(Value::as_str) == Some("tool"))
        });
    if actual_local && has_tool_result {
        if let Some(obj) = body.as_object_mut() {
            let kwargs = obj
                .entry("chat_template_kwargs")
                .or_insert_with(|| json!({}));
            if let Some(kwargs) = kwargs.as_object_mut() {
                kwargs
                    .entry("enable_thinking")
                    .or_insert_with(|| json!(false));
            }
        }
    }

    // 请求标识：一次逻辑请求生成一次，401 刷新重试复用同一 id（服务端据此关联请求日志与账单）
    let request_id = format!("cli_{}", uuid::Uuid::new_v4().simple());
    log::info!("[ai-gateway] request_id={request_id}");

    // 发送（最多两次机会）：
    // - 401：刷新 member token 后重建 client 重试（dsh 会话长驻，access token
    //   过期不刷新会让所有 agent 请求永久 502）
    // - 网络错误 / 5xx / 429 / 空响应体 / 首块即断流：长 SSE 请求在跨境链路上
    //   偶发中断，直接 502 会让整轮 agent 回合作废。**响应头提交前**是唯一干净
    //   的自愈点，所以首块先读出来再决定，绝不把半截坏流投给引擎。
    let mut upstream_stream = None;
    let mut first_chunk: Option<Bytes> = None;
    // 首块到达即记 TTFT（含上游排队与首 token 时间）
    let mut ttft_ms: Option<u64> = None;
    let mut last_error = String::from("upstream request failed");
    for attempt in 0..2u32 {
        let mut request = client
            .http_client()
            .post(&client.config.request_url)
            .header("X-Request-Id", &request_id)
            .json(&body);
        if !client.config.api_key.is_empty() {
            request = request.bearer_auth(&client.config.api_key);
        }
        if let Some(headers) = &client.config.custom_headers {
            for (k, v) in headers {
                if let (Ok(name), Ok(value)) = (
                    salvo::http::header::HeaderName::from_bytes(k.as_bytes()),
                    salvo::http::header::HeaderValue::from_str(v),
                ) {
                    request = request.header(name, value);
                }
            }
        }
        match request.send().await {
            Ok(r) => {
                if r.status() == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
                    // token 过期：先刷新，再重建 client 重试。
                    // 刷新失败也要重试一次——vault 里可能已有别的会话刚写入的
                    // 新 token（ensure_auth_synced 会把它同步进内存）。实测
                    // 2026-11-20：并发会话下刷新偶发失败，整轮直接 502
                    // `member authentication required`，而下一秒的直接请求正常。
                    let refreshed = crate::auth::refresh_auth_token_impl().await;
                    if refreshed.is_err() {
                        let _ = crate::auth::ensure_auth_synced().await;
                    }
                    if let Ok(f) = AIClientFactory::get_global() {
                        if let Ok(c) = f.get_client_resolved(resolve_key).await {
                            client = c;
                            log::info!(
                                "[ai-gateway] 401 recovered (refresh={:?}), retrying once",
                                refreshed.is_ok()
                            );
                            continue;
                        }
                    }
                    log::warn!("[ai-gateway] 401 but client rebuild failed, giving up");
                }
                if !r.status().is_success() {
                    let status = r.status();
                    let text = r.text().await.unwrap_or_default();
                    last_error = format!(
                        "upstream {status}: {}",
                        text.chars().take(400).collect::<String>()
                    );
                    if attempt == 0
                        && (status.is_server_error()
                            || status == reqwest::StatusCode::TOO_MANY_REQUESTS)
                    {
                        log::warn!("[ai-gateway] {last_error}, retrying once");
                        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                        continue;
                    }
                    if status == reqwest::StatusCode::BAD_REQUEST
                        && model_ref.starts_with("gguf-local:")
                        && text.contains("exceed_context_size_error")
                    {
                        res.status_code(StatusCode::BAD_REQUEST);
                        res.body(text);
                    } else {
                        res.status_code(StatusCode::BAD_GATEWAY);
                        res.body(
                            json!({"error": {"message": text, "status": status.as_u16()}})
                                .to_string(),
                        );
                    }
                    return;
                }
                let mut stream = r.bytes_stream();
                // 首块读取加超时：上游长时间不吐首字节（排队/挂起）时按失败处理并重试，
                // 避免请求永远挂着、引擎回合静默结束。默认 60s，环境变量可覆盖（测试用）。
                let first_byte_secs = remote_first_byte_timeout_secs();
                match tokio::time::timeout(
                    std::time::Duration::from_secs(first_byte_secs),
                    stream.next(),
                )
                .await
                {
                    Ok(Some(Ok(bytes))) => {
                        first_chunk = Some(bytes);
                        upstream_stream = Some(stream);
                        ttft_ms = Some(usage.started.elapsed().as_millis() as u64);
                        break;
                    }
                    Ok(Some(Err(e))) => {
                        last_error = format!("upstream stream error before first byte: {e}");
                    }
                    Ok(None) => last_error = "upstream returned empty body".to_string(),
                    Err(_) => {
                        last_error = format!("upstream no first byte within {first_byte_secs}s");
                        log::warn!("[ai-gateway] {last_error}");
                    }
                }
                if attempt == 0 {
                    log::warn!("[ai-gateway] {last_error}, retrying once");
                    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                }
            }
            Err(e) => {
                last_error = format!("upstream request failed: {e}");
                if attempt == 0 {
                    log::warn!("[ai-gateway] {last_error}, retrying once");
                    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                }
            }
        }
    }
    let (Some(mut stream), Some(first)) = (upstream_stream, first_chunk) else {
        log::warn!("[ai-gateway] giving up: {last_error}");
        res.status_code(StatusCode::BAD_GATEWAY);
        res.body(json!({"error": {"message": last_error}}).to_string());
        return;
    };

    // SSE 字节流透传；旁路解析 usage，不改写下游内容。
    let usage = usage.with_request_id(request_id.clone());
    let (tx, rx_body) = tokio::sync::mpsc::unbounded_channel::<Result<Bytes, salvo::Error>>();
    tokio::spawn(async move {
        // 行缓冲扫描：usage 旁路 + 是否已见 `[DONE]` 终结符。
        fn scan(
            pending: &mut String,
            text: &str,
            seen_usage: &mut Option<GatewayTokenUsage>,
            saw_done: &mut bool,
        ) {
            pending.push_str(text);
            while let Some(end) = pending.find('\n') {
                let line = pending[..=end].to_string();
                pending.drain(..=end);
                // 终结符写法不统一：上游实测发 `data:[DONE]`（无空格），
                // 早期判定用 `ends_with("data: [DONE]")` 会漏判、导致重复补发。
                if line
                    .trim()
                    .strip_prefix("data:")
                    .is_some_and(|rest| rest.trim() == "[DONE]")
                {
                    *saw_done = true;
                }
                if let Some(u) = gateway_usage_from_sse_line(&line) {
                    *seen_usage = Some(u);
                }
            }
        }

        let mut pending = String::new();
        let mut seen_usage = None;
        let mut saw_done = false;
        let mut interrupted = None;
        scan(
            &mut pending,
            &String::from_utf8_lossy(&first),
            &mut seen_usage,
            &mut saw_done,
        );
        // 下游已断开时 send 失败，直接落到记账收尾。
        // 空闲超时：上游超过 N 秒没有新字节即视为挂起（实测自建通道会「建预扣
        // 后不 settle」），主动以 SSE error 终结，让引擎/UI 看到失败可重试。
        let idle_secs = remote_idle_timeout_secs();
        if tx.send(Ok(first)).is_ok() {
            loop {
                let chunk = match tokio::time::timeout(
                    std::time::Duration::from_secs(idle_secs),
                    stream.next(),
                )
                .await
                {
                    Ok(Some(chunk)) => chunk,
                    Ok(None) => break,
                    Err(_) => {
                        interrupted =
                            Some(format!("upstream idle timeout: no data for {idle_secs}s"));
                        log::warn!(
                            "[ai-gateway] upstream idle for {idle_secs}s, closing stream with error"
                        );
                        break;
                    }
                };
                match chunk {
                    Ok(bytes) => {
                        scan(
                            &mut pending,
                            &String::from_utf8_lossy(&bytes),
                            &mut seen_usage,
                            &mut saw_done,
                        );
                        if tx.send(Ok(bytes)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        interrupted = Some(e.to_string());
                        break;
                    }
                }
            }
        }
        // 断流收尾：用 SSE error 事件 + `[DONE]` 干净关闭，而不是把原始错误
        // 塞进响应体流——后者会让下游 reqwest 报 `error decoding response body`，
        // 引擎整轮直接判死、用户只看到一句无上下文的解码失败。
        match interrupted {
            Some(e) => {
                log::warn!("[ai-gateway] upstream stream interrupted: {e}");
                let payload = format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({
                        "error": {
                            "message": format!("upstream stream interrupted: {e}"),
                            "code": "upstream_stream_interrupted",
                        }
                    })
                );
                let _ = tx.send(Ok(Bytes::from(payload)));
            }
            None if !saw_done => {
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n")));
            }
            None => {}
        }
        if let Some(usage) = gateway_usage_from_sse_line(&pending) {
            seen_usage = Some(usage);
        }
        usage
            .record(&actual_model, actual_local, seen_usage, ttft_ms)
            .await;
    });

    res.headers_mut().insert(
        salvo::http::header::CONTENT_TYPE,
        salvo::http::HeaderValue::from_static("text/event-stream"),
    );
    res.headers_mut().insert(
        salvo::http::header::CACHE_CONTROL,
        salvo::http::HeaderValue::from_static("no-cache"),
    );
    // 回写请求标识，便于前端/日志按 id 追同一次逻辑请求
    if let Ok(val) = salvo::http::HeaderValue::from_str(&request_id) {
        res.headers_mut().insert("x-request-id", val);
    }
    res.stream(tokio_stream::wrappers::UnboundedReceiverStream::new(
        rx_body,
    ));
}

/// 取消息文本（兼容 string content 与数组 content 的 text 部分）。
pub(crate) fn message_text(msg: &Value) -> Option<String> {
    match msg.get("content")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let texts: Vec<String> = parts
                .iter()
                .filter_map(|p| {
                    if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                        p.get("text")
                            .and_then(|t| t.as_str())
                            .map(|s| s.to_string())
                    } else {
                        None
                    }
                })
                .collect();
            if texts.is_empty() {
                None
            } else {
                Some(texts.join(""))
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
