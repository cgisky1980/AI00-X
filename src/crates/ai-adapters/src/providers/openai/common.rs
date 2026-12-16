use crate::client::quirks::apply_openai_compatible_reasoning_fields;
use crate::client::utils::{dedupe_remote_models, normalize_base_url_for_discovery};
use crate::client::AIClient;
use crate::providers::shared;
use crate::types::{ReasoningMode, RemoteModelInfo};
use anyhow::Result;
use reqwest::RequestBuilder;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct OpenAIModelsResponse {
    data: Vec<OpenAIModelEntry>,
}

#[derive(Debug, Deserialize)]
struct OpenAIModelEntry {
    id: String,
}

pub(crate) fn apply_headers(client: &AIClient, builder: RequestBuilder) -> RequestBuilder {
    shared::apply_header_policy(client, builder, |mut builder| {
        builder = builder
            .header("Content-Type", "application/json")
            .header("Authorization", format!("Bearer {}", client.config.api_key));

        builder
    })
}

pub(crate) fn apply_reasoning_fields(
    request_body: &mut serde_json::Value,
    client: &AIClient,
    url: &str,
) {
    // Ai00-S 网关：思考开走 enable_thinking，思考关用统一档位 reasoning_effort=off
    // （服务端按模型能力归一化为上游字段），不能走通用 `thinking:{type}` 分支。
    if client.config.format.eq_ignore_ascii_case("ai00s") {
        match client.config.reasoning_mode {
            ReasoningMode::Default => {}
            ReasoningMode::Disabled => {
                request_body["reasoning_effort"] = serde_json::json!("off");
            }
            ReasoningMode::Enabled | ReasoningMode::Adaptive => {
                request_body["enable_thinking"] = serde_json::json!(true);
            }
        }
    } else {
        apply_openai_compatible_reasoning_fields(request_body, client.config.reasoning_mode, url);
    }
    // 明确配置的思考档位 / 预算上限（ai00s 与其它 OpenAI 兼容上游通用）
    if let Some(effort) = client
        .config
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        request_body["reasoning_effort"] = serde_json::json!(effort);
        if let Some(obj) = request_body.as_object_mut() {
            obj.remove("enable_thinking");
        }
    }
    if let Some(budget) = client.config.thinking_budget_tokens {
        request_body["thinking_budget"] = serde_json::json!(budget);
    }
}

pub(crate) fn resolve_models_url(client: &AIClient) -> String {
    let mut base = normalize_base_url_for_discovery(&client.config.base_url);

    for suffix in ["/chat/completions", "/responses", "/models"] {
        if base.ends_with(suffix) {
            base.truncate(base.len() - suffix.len());
            break;
        }
    }

    if base.is_empty() {
        return "models".to_string();
    }

    format!("{}/models", base)
}

pub(crate) async fn list_models(client: &AIClient) -> Result<Vec<RemoteModelInfo>> {
    let url = resolve_models_url(client);
    let response = apply_headers(client, client.client.get(&url))
        .send()
        .await?
        .error_for_status()?;

    let payload: OpenAIModelsResponse = response.json().await?;
    Ok(dedupe_remote_models(
        payload
            .data
            .into_iter()
            .map(|model| RemoteModelInfo {
                id: model.id,
                display_name: None,
            })
            .collect(),
    ))
}

pub(crate) fn extract_tool_name(tool: &serde_json::Value) -> String {
    tool.get("function")
        .and_then(|function| function.get("name"))
        .and_then(|name| name.as_str())
        .unwrap_or("unknown")
        .to_string()
}

pub(crate) fn attach_tools(
    request_body: &mut serde_json::Value,
    tools: Option<Vec<serde_json::Value>>,
    target: &str,
) {
    if let Some(tools) = tools {
        let tool_names = tools.iter().map(extract_tool_name).collect::<Vec<_>>();
        shared::log_tool_names(target, tool_names);
        if !tools.is_empty() {
            request_body["tools"] = serde_json::Value::Array(tools);
            let has_tool_choice = request_body
                .get("tool_choice")
                .is_some_and(|value| !value.is_null());
            if !has_tool_choice {
                request_body["tool_choice"] = serde_json::Value::String("auto".to_string());
            }
        }
    }
}
