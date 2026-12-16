//! One-shot AI completion API
//!
//! Single request/response AI call for lightweight inline features (e.g.
//! community post title generation). Unlike `editor_ai_api` this command
//! awaits and returns the text directly — no event stream, no session, no
//! persistence. This matters for windows outside the event capability list
//! (e.g. the member-chat window serves from a local HTTP origin and is not
//! granted `core:event:allow-listen`), where event subscription is denied.

use std::time::Duration;

use crate::api::app_state::AppState;
use ai00_x_core::infrastructure::ai::AIClientFactory;
use ai00_x_core::util::types::message::Message as AIMessage;
use ai00_x_core::util::types::{ToolCall, ToolDefinition};
use serde::{Deserialize, Serialize};
use tauri::State;

fn default_model_id() -> String {
    "fast".to_string()
}

fn default_timeout_secs() -> u64 {
    15
}

/// Ai00-S member token 过期（默认 15 分钟）时服务端返回 401。
///
/// 一次性调用没有别的路径替它刷新，必须自己识别后刷新重试。
fn is_auth_failure(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    lower.contains("401") || lower.contains("unauthorized")
}

/// 单次调用可选参数（打包传参，避免超 clippy 参数上限）。
struct CallOnceOptions<'a> {
    state_mode: Option<&'a str>,
    tools: Option<Vec<ToolDefinition>>,
    sampling: (Option<f64>, Option<f64>, Option<u32>, Option<u32>),
    reasoning_effort: Option<&'a str>,
}

/// 单次调用；返回 `(文本, 实际模型标识)`。
///
/// `state_mode` 只对本地 RWKV（format = rwkv）生效：远端提供方没有分模式
/// 初始 state，传给它只会污染请求体，这里直接忽略并记日志。
async fn call_once(
    factory: &AIClientFactory,
    model_id: &str,
    messages: Vec<AIMessage>,
    timeout_secs: u64,
    options: CallOnceOptions<'_>,
) -> Result<(String, String, Option<String>, Option<Vec<ToolCall>>), String> {
    let CallOnceOptions {
        state_mode,
        tools,
        sampling,
        reasoning_effort,
    } = options;
    let client = factory
        .get_client_resolved(model_id)
        .await
        .map_err(|error| format!("Failed to create AI client: {}", error))?;
    let is_local = client.config.format.eq_ignore_ascii_case("rwkv");
    let effective_mode = match state_mode {
        Some(raw) if is_local => {
            crate::rwkv_llm::StateMode::parse(raw).ok_or_else(|| {
                format!("invalid state_mode '{raw}'（允许 zero/chat/dispatch/delegate/clarify）")
            })?;
            Some(raw.to_string())
        }
        Some(_) => {
            log::info!(
                "[ai-once] state_mode ignored: resolved model '{}' is not local rwkv",
                client.config.model
            );
            None
        }
        None => None,
    };
    let extra_body = match (
        effective_mode.as_deref(),
        client.config.custom_request_body.clone(),
    ) {
        (None, custom) => custom,
        (Some(mode), Some(serde_json::Value::Object(mut map))) => {
            map.insert("state_mode".to_string(), serde_json::json!(mode));
            Some(serde_json::Value::Object(map))
        }
        (Some(mode), _) => Some(serde_json::json!({"state_mode": mode})),
    };
    // GGUF 本地（Spark 等）：一次性调用都是短任务（岛上闲聊/摘要/旁白），
    // 默认关闭 thinking，避免几十秒推理拖慢交互；调用方自定义 body 优先。
    let extra_body = if model_id.starts_with("gguf-local:") {
        let mut map = match extra_body {
            Some(serde_json::Value::Object(map)) => map,
            _ => serde_json::Map::new(),
        };
        map.entry("chat_template_kwargs".to_string())
            .or_insert_with(|| serde_json::json!({"enable_thinking": false}));
        // 调用方显式给了采样参数才覆盖，保持其他一次性调用的默认行为。
        if let Some(temperature) = sampling.0 {
            map.insert("temperature".to_string(), serde_json::json!(temperature));
        }
        if let Some(top_p) = sampling.1 {
            map.insert("top_p".to_string(), serde_json::json!(top_p));
        }
        if let Some(top_k) = sampling.2 {
            map.insert("top_k".to_string(), serde_json::json!(top_k));
        }
        // 生成长度上限：小分类/摘要/成文都要有硬上限，否则 4B 偶尔一路往下写
        // （实测本地决策生成 2600+ tokens、单次 43s，客户端超时后服务端还在跑）。
        if let Some(max_tokens) = sampling.3 {
            map.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
        }
        Some(serde_json::Value::Object(map))
    } else {
        extra_body
    };
    // 思考强度：仅远端模型透传 reasoning_effort（服务端按模型能力归一化）
    let extra_body = match reasoning_effort.map(str::trim).filter(|v| !v.is_empty()) {
        Some(effort) if !is_local && !model_id.starts_with("gguf-local:") => {
            let mut map = match extra_body {
                Some(serde_json::Value::Object(map)) => map,
                _ => serde_json::Map::new(),
            };
            map.insert(
                "reasoning_effort".to_string(),
                serde_json::json!(effort.to_ascii_lowercase()),
            );
            Some(serde_json::Value::Object(map))
        }
        _ => extra_body,
    };
    let call = client.send_message_with_extra_body(messages, tools, extra_body);
    let response = tokio::time::timeout(Duration::from_secs(timeout_secs), call)
        .await
        .map_err(|_| format!("AI call timed out after {}s", timeout_secs))?
        .map_err(|error| format!("AI call failed: {}", error))?;

    Ok((
        response.text.trim().to_string(),
        format!("{} ({})", client.config.model, client.config.format),
        effective_mode,
        response.tool_calls,
    ))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ConversationRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, Deserialize)]
struct ConversationMessage {
    role: ConversationRole,
    content: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AiCompleteOnceRequest {
    pub user_prompt: String,
    pub system_prompt: Option<String>,
    #[serde(default)]
    history: Vec<ConversationMessage>,
    /// Model alias or explicit model id, resolved per-call from the user's
    /// current config (rwkv-local / gguf-local / remote APIs all supported).
    /// Defaults to "fast" (mid-tier); falls back to primary when unset.
    #[serde(default = "default_model_id")]
    pub model_id: String,
    /// Whole-call timeout in seconds so callers never hang.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// 本地 RWKV 分模式初始 state（zero/chat/dispatch/delegate/clarify）。
    /// 远端模型忽略（记录日志），非法值明确报错。
    #[serde(default)]
    pub state_mode: Option<String>,
    /// 工具声明（仅 GGUF/OpenAI 兼容本地模型会真正下发）。给了就允许模型
    /// 直接产出 tool_calls，由调用方执行后再回灌，不用解析文本协议。
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    /// 采样参数（可选，仅 GGUF/OpenAI 兼容本地模型生效）。
    /// 工具选择轮用低温保证稳定，成文轮可稍高避免机械感。
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
    /// 生成长度上限（仅 GGUF/OpenAI 兼容本地模型生效）。
    /// 小分类、关键词、决策这类结构化输出必须给上限，避免 4B 长尾拖到几十秒。
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// 思考强度档位（服务端模型目录 reasoning.efforts：off/low/medium/high/max）。
    /// 远端 Ai00-API 模型生效；未传时由服务端应用模型默认档位。
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AiCompleteOnceResponse {
    pub text: String,
    /// 实际解析到的模型标识（诊断用）。
    pub model: String,
    /// 实际生效的 state_mode（远端/未传为 None）。
    pub state_mode: Option<String>,
    /// 实际装载的 state 文件指纹（零态/未装载为 None）。
    pub state_sha256: Option<String>,
    /// 模型直接给出的工具调用（原生 function calling）；文本协议回退由前端处理。
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[tauri::command]
pub async fn ai_complete_once(
    state: State<'_, AppState>,
    request: AiCompleteOnceRequest,
) -> Result<AiCompleteOnceResponse, String> {
    if request.user_prompt.trim().is_empty() {
        return Err("userPrompt is required".to_string());
    }

    // 恢复登录态：灵动岛等轻量调用可能先于任何前端登录流程到达，
    // AI00S_AUTH_TOKEN 是进程内存态——从 Vault 兜底恢复（幂等，已有则秒回）。
    let _ = crate::auth::ensure_auth_synced().await;

    // 显式本地模型引用（Spark 等 GGUF / curated 本地包）或 primary/fast 槽位指向本地模型：
    // 先确保引擎已加载该模型并写入 client_factory 的全局 base URL，否则解析会直接报未启动。
    // 激活返回的是 client_factory 能解析的引用（如 local-model:spark → gguf-local:路径）。
    let model_id = crate::local_models::resolve_local_slot(&request.model_id)
        .await
        .map_err(|error| format!("local model unavailable: {error}"))?;

    let tools = request.tools.clone();
    let mut messages: Vec<AIMessage> = Vec::new();
    let system_prompt = request
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if let Some(system_prompt) = system_prompt {
        messages.push(AIMessage::system(system_prompt.to_string()));
    }
    messages.extend(
        request
            .history
            .into_iter()
            .map(|message| match message.role {
                ConversationRole::User => AIMessage::user(message.content),
                ConversationRole::Assistant => AIMessage::assistant(message.content),
            }),
    );
    messages.push(AIMessage::user(request.user_prompt));

    let factory = state.ai_client_factory.as_ref();
    let mode = request.state_mode.as_deref();
    let sampling = (
        request.temperature,
        request.top_p,
        request.top_k,
        request.max_tokens,
    );
    let (text, model, effective_mode, tool_calls) = match call_once(
        factory,
        &model_id,
        messages.clone(),
        request.timeout_secs,
        CallOnceOptions {
            state_mode: mode,
            tools: tools.clone(),
            sampling,
            reasoning_effort: request.reasoning_effort.as_deref(),
        },
    )
    .await
    {
        Ok(result) => result,
        Err(error) if is_auth_failure(&error) => {
            // access token 过期：刷新 member token 后重建 client 重试一次。
            // 刷新失败也重试——vault 里可能已有别的会话刚写入的新 token
            // （ensure_auth_synced 会把它同步进内存）。
            let refreshed = crate::auth::refresh_auth_token_impl().await;
            if refreshed.is_err() {
                let _ = crate::auth::ensure_auth_synced().await;
            }
            log::info!(
                "[ai-once] auth failure recovered (refresh={:?}), retrying once",
                refreshed.is_ok()
            );
            call_once(
                factory,
                &model_id,
                messages,
                request.timeout_secs,
                CallOnceOptions {
                    state_mode: mode,
                    tools,
                    sampling,
                    reasoning_effort: request.reasoning_effort.as_deref(),
                },
            )
            .await?
        }
        Err(error) => return Err(error),
    };

    let state_sha256 = effective_mode
        .as_deref()
        .and_then(crate::rwkv_llm::StateMode::parse)
        .and_then(crate::rwkv_llm::mode_state_fingerprint);
    Ok(AiCompleteOnceResponse {
        text,
        model,
        state_mode: effective_mode,
        state_sha256,
        tool_calls,
    })
}
