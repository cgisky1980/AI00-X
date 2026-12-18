//! 灵动岛桌面启动意图层。
//!
//! 目标：让「打开浏览器」这类短句在 ASR 完成后完全由本机规则 + 应用目录 +
//! 用量统计完成解析与启动，不调用任何 LLM；同时把「怎么打开浏览器」
//! 「别打开浏览器」「浏览器打不开」等句子挡在启动动作之外，并给出可解释原因。
//!
//! 分层：
//! - [`text`]：叫法/目标的最小文本规范化（无正则）；
//! - [`catalog`]：本机应用目录、默认浏览器、使用频率候选；
//! - [`aliases`]：个人叫法映射（持久化、可撤销）；
//! - [`launch`]：实际启动与回执（已运行窗口优先聚焦）。
//!
//! 语义路由（打开应用/浏览器/界面操作/提问等）由 JEV 语义头 + 决策模型判定，
//! 这里不再维护语言词面规则或正则表。

pub mod aliases;
pub mod catalog;
pub mod launch;
pub mod learning;
pub mod text;

use serde::{Deserialize, Serialize};

/// 启动目标类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TargetKind {
    /// 可执行文件。
    Exe,
    /// 开始菜单快捷方式。
    Shortcut,
    /// 协议 URI（如 `ms-settings:`）。
    Uri,
    /// 系统默认浏览器，启动前再解析为具体 exe。
    DefaultBrowser,
    /// Ai00-X 内置窗口（工作台、设置、音乐、社区）。
    AppWindow,
}

/// 一个可启动目标。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchTarget {
    pub id: String,
    pub label: String,
    pub kind: TargetKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<String>,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_secs: Option<i64>,
}

impl LaunchTarget {
    pub fn exe(label: impl Into<String>, path: impl Into<String>, source: &str) -> Self {
        let path = path.into();
        let process_name = std::path::Path::new(&path)
            .file_name()
            .map(|name| name.to_string_lossy().to_string());
        Self {
            id: format!("exe:{}", path.to_lowercase()),
            label: label.into(),
            kind: TargetKind::Exe,
            path: Some(path),
            process_name,
            window_id: None,
            source: source.to_string(),
            usage_secs: None,
        }
    }

    pub fn shortcut(label: impl Into<String>, path: impl Into<String>) -> Self {
        let path = path.into();
        Self {
            id: format!("shortcut:{}", path.to_lowercase()),
            label: label.into(),
            kind: TargetKind::Shortcut,
            path: Some(path),
            process_name: None,
            window_id: None,
            source: "start-menu".to_string(),
            usage_secs: None,
        }
    }

    pub fn default_browser() -> Self {
        Self {
            id: "default-browser".to_string(),
            label: "默认浏览器".to_string(),
            kind: TargetKind::DefaultBrowser,
            path: None,
            process_name: None,
            window_id: None,
            source: "default-browser".to_string(),
            usage_secs: None,
        }
    }

    pub fn uri(label: impl Into<String>, uri: impl Into<String>) -> Self {
        let uri = uri.into();
        Self {
            id: format!("uri:{}", uri.to_lowercase()),
            label: label.into(),
            kind: TargetKind::Uri,
            path: Some(uri),
            process_name: None,
            window_id: None,
            source: "builtin".to_string(),
            usage_secs: None,
        }
    }

    pub fn app_window(label: impl Into<String>, window_id: impl Into<String>) -> Self {
        let window_id = window_id.into();
        Self {
            id: format!("app-window:{}", window_id),
            label: label.into(),
            kind: TargetKind::AppWindow,
            path: None,
            process_name: None,
            window_id: Some(window_id),
            source: "builtin".to_string(),
            usage_secs: None,
        }
    }
}

/// 意图层输出：动作、目标描述与可解释结果。
#[derive(Debug, Clone, Serialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum IslandRoute {
    /// 已唯一解析，可直接启动。
    Launch {
        request_id: String,
        target: LaunchTarget,
        candidates: Vec<LaunchTarget>,
        decision: String,
        latency_ms: u64,
    },
    /// 有多个合理目标，需要用户点选。
    Ambiguous {
        request_id: String,
        query: String,
        candidates: Vec<LaunchTarget>,
        latency_ms: u64,
    },
    /// 已保存个人叫法。
    AliasSaved {
        phrase: String,
        target: LaunchTarget,
        message: String,
    },
    /// 识别到启动动作但本机找不到目标。
    NotFound {
        request_id: String,
        query: String,
        message: String,
    },
    /// 看起来像启动，但守卫判定不应启动。
    NotLaunch { reason: String, message: String },
    /// 需要观察/操作当前界面（Computer Use 交办）；可选先启动本地目标。
    UiTask {
        request_id: String,
        text: String,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        launch: Option<LaunchTarget>,
    },
    /// 要求停止/纠正界面操作（不停止工作台任务）。
    UiStop { message: String },
    /// 与本路由无关，交给原分发器。
    None,
}

/// 目标当前是否可用（卸载/移动后的 exe、快捷方式不可用）。
pub fn target_available(target: &LaunchTarget) -> bool {
    match target.kind {
        TargetKind::AppWindow | TargetKind::DefaultBrowser | TargetKind::Uri => true,
        TargetKind::Exe => target
            .path
            .as_deref()
            .is_some_and(|path| std::path::Path::new(path).exists()),
        TargetKind::Shortcut => {
            let Some(path) = target.path.as_deref() else {
                return false;
            };
            if !std::path::Path::new(path).exists() {
                return false;
            }
            if path.to_lowercase().ends_with(".lnk") {
                if let Some(exe) = catalog::resolve_shortcut_target(path) {
                    return exe.exists();
                }
            }
            true
        }
    }
}

/// 启动请求（前端把路由返回的目标原样带回）。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchRequest {
    pub request_id: String,
    pub target: LaunchTarget,
}

/// 启动回执。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchReceipt {
    pub request_id: String,
    pub status: String,
    pub message: String,
    pub target: LaunchTarget,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub elapsed_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_serializes_camel_case_fields_for_the_web_ui() {
        let route = IslandRoute::Launch {
            request_id: "r1".to_string(),
            target: LaunchTarget::uri("设置", "ms-settings:"),
            candidates: Vec::new(),
            decision: "rule".to_string(),
            latency_ms: 1,
        };
        let json = serde_json::to_string(&route).expect("serialize route");
        assert!(json.contains("\"requestId\""));
        assert!(json.contains("\"latencyMs\""));
        assert!(!json.contains("request_id"));
        assert!(json.contains("\"kind\":\"launch\""));
    }

    #[test]
    fn ui_routes_serialize_with_camel_case_fields() {
        let route = IslandRoute::UiTask {
            request_id: "r2".to_string(),
            text: "打开浏览器，点当前页第二篇文章".to_string(),
            message: "会先打开「默认浏览器」".to_string(),
            launch: Some(LaunchTarget::default_browser()),
        };
        let json = serde_json::to_string(&route).expect("serialize ui task");
        assert!(json.contains("\"kind\":\"uiTask\""));
        assert!(json.contains("\"requestId\""));
        assert!(json.contains("\"launch\""));
        assert!(!json.contains("request_id"));

        let stop = serde_json::to_string(&IslandRoute::UiStop {
            message: "没有正在执行的界面操作".to_string(),
        })
        .expect("serialize ui stop");
        assert!(stop.contains("\"kind\":\"uiStop\""));
    }
}
