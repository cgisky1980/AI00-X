//! Idle-only local extraction. Never feed model prose to a prompt or graph.
use super::{current, relation, GENERATION};
use crate::rwkv_llm::{self, InferenceEvent, StateMode};
use ai00_x_core::service::ai_memory::{AIMemory, AIMemoryManager};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Duration;

pub(super) const EXTRACTOR: &str = "rwkv-chat-grounded-v1";
pub(super) type Relations = HashMap<(String, String), String>;
use std::sync::atomic::AtomicBool;
static PAUSED: AtomicBool = AtomicBool::new(false);
static WAKE: tokio::sync::Notify = tokio::sync::Notify::const_new();
const TASK: &str = "只抽取当前明确、长期、确定的事实。关系限使用、依赖、别名、负责人。否定、暂时、传闻、疑问、指令、未来、假设、指代不清均输出无。只输出主体|关系|对象或无。例：飞鸟采用Go → 飞鸟|使用|Go；小王负责远山 → 远山|负责人|小王；蓝鲸又叫鲸鱼 → 蓝鲸|别名|鲸鱼。";

fn source(card: &AIMemory) -> Option<&str> {
    let text = card
        .content
        .trim()
        .trim_start_matches("记住")
        .trim_start_matches(['，', ',', '：', ':', ' '])
        .trim_end_matches(['。', '！', '!']);
    let lower = text.to_lowercase();
    if !card.is_island_preference()
        || !card.enabled
        || !card.is_valid_now()
        || card.source != "user_explicit"
        || text.chars().count() > 140
        || text.contains(['\n', '\r', '|', '<', '>', '?', '？', '“', '”', '"'])
        || [
            "密码",
            "密钥",
            "私钥",
            "验证码",
            "银行卡",
            "身份证",
            "助记词",
            "token",
            "api_key",
            "api-key",
            "bearer",
            "sk-",
            "不要",
            "没",
            "不",
            "曾",
            "可能",
            "传闻",
            "听说",
            "据说",
            "如果",
            "假如",
            "暂",
            "将",
            "计划",
            "请",
            "应该",
            "希望",
            "之前",
            "以前",
            "原来",
            "下周",
            "明天",
            "这次",
            "临时",
            "建议",
            "考虑",
            "谁",
            "是否",
            "吗",
        ]
        .iter()
        .any(|s| lower.contains(s))
    {
        return None;
    }
    Some(text)
}

// Require both endpoints, their direction and the asserted predicate in the same clause.
pub(super) fn grounded(card: &AIMemory, output: &str) -> Option<(String, String, bool)> {
    let text = source(card)?.replace(' ', "");
    let mut parts = output.trim().split('|').map(str::trim);
    let (s, p, o) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some()
        || s == o
        || [s, o].iter().any(|x| {
            !(2..=32).contains(&x.chars().count())
                || !x.chars().all(|c| c.is_alphanumeric() || "_.+-".contains(c))
                || matches!(
                    *x,
                    "这个" | "那个" | "他们" | "我们" | "它们" | "自己" | "对方" | "有人"
                )
        })
    {
        return None;
    }
    let matches = |verbs: &[&str]| verbs.iter().any(|v| text == format!("{s}{v}{o}"));
    let ok = match p {
        "使用" => matches(&[
            "使用",
            "采用",
            "用的是",
            "选用",
            "用",
            "使用的是",
            "采用的是",
            "用的框架是",
            "的技术栈是",
        ]),
        "依赖" => matches(&["依赖", "依赖的是", "需要依赖"]),
        "别名" => matches(&["又叫", "又名", "也叫", "别名是", "简称", "简称为"]),
        "负责人" => {
            matches(&["负责人是", "的负责人是", "这个项目，负责人是", "的负责人为"])
                || text == format!("{s}由{o}负责")
                || text == format!("{o}负责{s}")
                || text == format!("{o}负责的是{s}")
        }
        _ => false,
    };
    ok.then(|| (s.to_lowercase(), o.to_lowercase(), p == "别名"))
}

async fn infer(text: &str) -> Option<String> {
    if !rwkv_llm::memory_worker_available() {
        return None;
    }
    let prompt = format!("User: {TASK}\n句子：{text}\n\nAssistant:");
    let mut rx = rwkv_llm::pool_infer(
        prompt,
        48,
        0.95,
        50,
        0.,
        0.5,
        0.99654026,
        Some(vec!["\n\n".into()]),
        None,
        false,
        false,
        String::new(),
        Some(StateMode::Chat),
    )
    .await
    .ok()?;
    while let Some(event) = rx.recv().await {
        match event {
            InferenceEvent::Done {
                text,
                state_mode: Some(StateMode::Chat),
                state_sha256: Some(_),
                ..
            } => return Some(text),
            InferenceEvent::Token(_) => (),
            _ => return None,
        }
    }
    None
}

pub(crate) fn wake() {
    WAKE.notify_one();
}

pub(crate) fn pause(paused: bool) {
    PAUSED.store(paused, Ordering::SeqCst);
    if paused {
        super::invalidate();
    } else {
        wake();
    }
}

fn active(generation: u64) -> bool {
    current(generation) && !PAUSED.load(Ordering::SeqCst)
}

async fn idle(generation: u64) -> bool {
    while active(generation) {
        if rwkv_llm::memory_idle() {
            return true;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    false
}

// A single consumer coalesces writes. SQLite is the durable pending queue.
pub(crate) async fn run() {
    tokio::time::sleep(Duration::from_secs(5)).await;
    wake();
    loop {
        WAKE.notified().await;
        let generation = GENERATION.load(Ordering::SeqCst);
        if !idle(generation).await {
            continue;
        }
        if !rwkv_llm::is_llm_initialized()
            && !tokio::task::spawn_blocking(move || {
                active(generation) && rwkv_llm::preload_idle_model()
            })
            .await
            .unwrap_or(false)
        {
            tokio::time::sleep(Duration::from_secs(60)).await;
            wake();
            continue;
        }
        if !active(generation) {
            continue;
        }
        let Ok(db) =
            AIMemoryManager::new(ai00_x_core::infrastructure::get_path_manager_arc()).await
        else {
            continue;
        };
        let Ok(known) = db.relations(EXTRACTOR).await else {
            continue;
        };
        let Ok(cards) = db.get_all_memories().await else {
            continue;
        };
        for card in cards.into_iter().rev() {
            if !active(generation) {
                break;
            }
            if known.contains_key(&(card.id.clone(), card.updated_at.clone()))
                || !card.is_island_preference()
            {
                continue;
            }
            let Some(text) = source(&card) else { continue };
            if relation(text).is_some() {
                continue;
            }
            if !idle(generation).await {
                break;
            }
            let Ok(Some(raw)) = tokio::time::timeout(Duration::from_secs(5), infer(text)).await
            else {
                tokio::time::sleep(Duration::from_secs(30)).await;
                wake();
                break;
            };
            if !active(generation) {
                break;
            }
            let triple = if grounded(&card, &raw).is_some() {
                raw.trim().to_owned()
            } else {
                String::new()
            };
            if db.store_relation(&card, EXTRACTOR, triple).await.is_err() {
                break;
            }
        }
    }
}
