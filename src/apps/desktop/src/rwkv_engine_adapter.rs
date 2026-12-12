use ai00_x_ai_adapters::providers::rwkv::engine::{RwkvChoiceScore, RwkvInferenceEngine};
use async_trait::async_trait;

use crate::rwkv_llm;
use crate::rwkv_llm::StateMode;

fn bump_cancel_epoch() {
    let epoch = rwkv_llm::cancel_epoch();
    epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn parse_state_mode(raw: Option<String>) -> Result<Option<StateMode>, String> {
    match raw {
        None => Ok(None),
        Some(raw) => StateMode::parse(&raw).map(Some).ok_or_else(|| {
            format!("invalid state_mode '{raw}'（允许 zero/chat/dispatch/delegate/clarify）")
        }),
    }
}

async fn collect_infer(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<rwkv_llm::InferenceEvent>,
) -> Result<String, String> {
    let mut text = String::new();
    while let Some(event) = rx.recv().await {
        match event {
            rwkv_llm::InferenceEvent::Token(t) => text.push_str(&t),
            rwkv_llm::InferenceEvent::Done {
                text: t,
                stop_sequence,
                state_mode,
                ..
            } => {
                text = t;
                if state_mode == Some(StateMode::Chat)
                    && stop_sequence.as_deref() == Some("</tool_call>")
                {
                    text.push_str("</tool_call>");
                }
                break;
            }
            rwkv_llm::InferenceEvent::Error(e) => return Err(e),
        }
    }
    Ok(text)
}

pub struct DesktopRwkvEngine;

#[async_trait]
impl RwkvInferenceEngine for DesktopRwkvEngine {
    async fn infer(
        &self,
        prompt: String,
        max_tokens: usize,
        _temperature: f32,
        top_p: f32,
        stop: Vec<String>,
        presence_penalty: f32,
        frequency_penalty: f32,
    ) -> Result<String, String> {
        let rx = rwkv_llm::pool_infer(
            prompt,
            max_tokens,
            top_p,
            // top_k 必须 ≤50：CUDA 采样 kernel 快速路径上限（MAXK=50）。此前
            // 硬编码 128 会落入 512 轮全词表归约的兜底慢路径（token 级秒级），
            // smart-router 的摘要生成因此实际不可用。
            50,
            presence_penalty,
            frequency_penalty,
            0.99654026_f32,
            Some(stop),
            None,
            false,
            false,
            String::new(),
            None,
        )
        .await?;
        collect_infer(rx).await
    }

    async fn infer_with_state_mode(
        &self,
        prompt: String,
        max_tokens: usize,
        _temperature: f32,
        top_p: f32,
        stop: Vec<String>,
        presence_penalty: f32,
        frequency_penalty: f32,
        state_mode: Option<String>,
    ) -> Result<String, String> {
        let mode = parse_state_mode(state_mode)?;
        let rx = rwkv_llm::pool_infer(
            prompt,
            max_tokens,
            top_p,
            50,
            presence_penalty,
            frequency_penalty,
            0.99654026_f32,
            Some(stop),
            None,
            false,
            false,
            String::new(),
            mode,
        )
        .await?;
        collect_infer(rx).await
    }

    fn cancel(&self) -> Result<(), String> {
        bump_cancel_epoch();
        Ok(())
    }

    async fn choose(
        &self,
        prompt: String,
        choices: Vec<String>,
        calibrate: bool,
    ) -> Result<Vec<RwkvChoiceScore>, String> {
        let rows = rwkv_llm::rwkv_choose(prompt, choices, calibrate).await?;
        Ok(rows
            .iter()
            .map(|r| RwkvChoiceScore {
                index: r.index,
                rank: r.rank,
                choice: r.choice.clone(),
                perplexity: r.perplexity,
            })
            .collect())
    }

    fn is_initialized(&self) -> bool {
        rwkv_llm::is_llm_initialized()
    }
}
