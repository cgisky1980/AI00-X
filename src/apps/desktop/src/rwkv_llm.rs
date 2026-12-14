//! RWKV 推理核心（rwkv-rsv 引擎：Vulkan/CUDA 后端）。
//!
//! 架构：模型与全部推理状态由专用 OS 线程持有（rwkv-rsv 为同步 API 且
//! `GpuModel` 非 Send），上层（Tauri 命令 / ai-adapters）通过 channel 提交
//! 任务，事件经 `InferenceEvent` 回流，接口与旧 web-rwkv 实现完全兼容。

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Duration;

/// Current time in ms since epoch (keep_alive accounting).
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

use serde::{Deserialize, Serialize};
use tauri::{Emitter, Manager};
use tokio::sync::{mpsc, oneshot};

use rwkv_rsv::gpu_model::{Bundle, GpuModel, ModelBuilder, SamplerParams, State};
use rwkv_rsv::tokenizer::Tokenizer;

use crate::rwkv_choose::{Candidate, ChoiceScore};
use ai00_x_ai_adapters::providers::rwkv::request::estimate_prompt_tokens;

const DEBUG_LOG_LLM: bool = false;
macro_rules! debug_print {
    ($($arg:tt)*) => {
        if DEBUG_LOG_LLM {
            println!($($arg)*);
        }
    };
}

const MAX_SLOTS: usize = 16;

/// chat 模式的采样参数。默认是已验证配方；调试/评测可通过
/// `set_chat_sampling` 临时覆盖（进程重启回到默认）。
#[derive(Debug, Clone, Copy)]
pub struct ChatSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub frequency_penalty: f32,
}

const CHAT_SAMPLING_DEFAULT: ChatSampling = ChatSampling {
    // 2026-12-14 用户要求口头调参：温度和惩罚都上调，更活泼并进一步压复读。
    // 官方配方原值 temp 0.5 / top_p 0.6 / top_k 50 / presence 1.0 / frequency 0.5
    // / decay 0.99；0.5 时训练集外情绪标签 6.7%（1.0 时 22%），0.7 介于中间。
    // freq 0.8：官方 0.1 在 explore 探针上出现「带，带，带…」30 连发复读，0.5 消失，
    // 0.8 是在此基础上再加一档。
    temperature: 0.7,
    top_p: 0.6,
    top_k: 50,
    frequency_penalty: 0.8,
};

static CHAT_SAMPLING: RwLock<Option<ChatSampling>> = RwLock::new(None);

pub fn set_chat_sampling(value: ChatSampling) {
    if let Ok(mut slot) = CHAT_SAMPLING.write() {
        *slot = Some(value);
    }
}

fn chat_sampling() -> ChatSampling {
    CHAT_SAMPLING
        .read()
        .ok()
        .and_then(|slot| *slot)
        .unwrap_or(CHAT_SAMPLING_DEFAULT)
}
/// 批量 prefill 的最大批宽：队列里凑够 ≥2 个「无缓存命中」任务即按行并批。
///
/// 并发墙钟：串行 prefill 的 4 路 ~5k token 请求是 4×1.8s ≈ 7.5s，并批后 ≈5.3s
/// （rwkv-rsv `batch_prefill_probe`，3B int8/CUDA，含完成行暂存开销）。批宽
/// 2/4/8 的加速比都在 1.4× 附近，取 4 覆盖工作台 4 路 compose，也不至于让
/// `SeqBuffers`（bt = 批宽 × 768）挤占解码显存。
const BATCH_PREFILL_WIDTH: usize = 4;

/// 批量 prefill 批宽（`AI00X_BATCH_PREFILL=0` 关闭并批，走原串行路径；默认 4）。
/// 读一次即缓存：同一进程内两臂语义不同，A/B 须重启进程换档。
fn batch_prefill_width() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("AI00X_BATCH_PREFILL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(BATCH_PREFILL_WIDTH)
            .min(MAX_SLOTS)
    })
}

/// 组批的最短 prompt（token）：批内每行都按 `PREFILL_CHUNK` 补齐，短 prompt
/// 并批是拿 15× 的补齐算力换一次 launch（实测 4×51 token：并批 1.14s vs 串行
/// ~0.2s/条）。工具轮这类短请求保持串行；长 prompt 才值得并批。
const BATCH_PREFILL_MIN_TOKENS: usize = 512;

/// 采样种子基数（`AI00X_SEED_BASE`，默认 0）。
///
/// 评测/复现实验用：种子 = 基数 + 进程内请求序号；固定基数后同一批请求
/// 跨进程重放得到同一组采样（GPU 归约顺序固定，实测可重复）。默认 0 与
/// 旧行为等价（序号仍从 1 起）。
fn seed_base() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AI00X_SEED_BASE")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
    })
}

fn request_seed(replay_seed: Option<u32>, counter: &mut u32) -> u32 {
    replay_seed.unwrap_or_else(|| {
        let seed = seed_base().wrapping_add(*counter);
        *counter = counter.wrapping_add(1);
        seed
    })
}

/// 并批的长度带宽（批内最长 ≤ 最短 × 该倍数，按最大成员数挑带）。
///
/// 长 prompt 与短 prompt 混在一起并批时，短行要按最长行补齐：实测
/// 1×7237 + 3×839 token 并批把 9.7k token 的活干成 28.9k 行 token，总墙钟
/// 与串行持平（6.4s vs 6.3s），3 个短请求却被拖到与长请求同刻完成。按 2×
/// 分带后短 3 条并批 ~0.6s 全完、长请求走串行 4.8s，总墙钟 5.4s（-14%），
/// 短请求（多为工具轮/编排探针）不再被长文挡路。
const BATCH_LENGTH_SPREAD: usize = 2;

/// 并批长度带宽（`AI00X_BATCH_SPREAD=0` 关闭分带，恢复长短混批的旧行为；
/// 读一次即缓存，A/B 须重启进程换档，与 `AI00X_BATCH_PREFILL` 同口径）。
fn batch_length_spread() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("AI00X_BATCH_SPREAD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(BATCH_LENGTH_SPREAD)
    })
}

/// 部署端期望的 prompt/协议指纹（与数据导出 `protocol.protocol_sha256()` 对齐）。
///
/// state 文件 metadata 绑定训练时的协议；协议一变（模板、情绪、语言契约），
/// 旧 state 必须重新训练/验收。此处显式拒绝，避免旧 state 静默跑在新 prompt 上。
/// v6（2026-12-13）：system 对齐 July 训练结构、去掉情绪标签；sha 由
/// `chatStateRules.json` 的 `chatState` + `<context>` 用户模板计算。
const EXPECTED_PROTOCOL_SHA256: &str =
    "2e2bdccc565184731d1ae168d92e00e699d8e41280c2234b0a809bbe2ec345a1";

/// dispatch 协议（post-jev-v7 官方 function call 参数模板，只输出参数 JSON）。
const EXPECTED_DISPATCH_PROTOCOL_SHA256: &str =
    "5430a13e8385f2572399652549cc53dd026ce9f227e9a1479a1e65d1426b770b";

fn expected_protocol_sha256(mode: StateMode) -> &'static str {
    match mode {
        StateMode::Dispatch => EXPECTED_DISPATCH_PROTOCOL_SHA256,
        _ => EXPECTED_PROTOCOL_SHA256,
    }
}

/// 分模式请求是否在首个完整 JSON 对象后停止（`AI00_X_RWKV_JSON_STOP=0` 关闭；
/// 默认开启）。读一次即缓存，A/B 须重启进程换档。
///
/// 分模式契约要求只输出一条 JSON，而模型学到的先验会在对象后继续生成；行尾
/// 空行停止串（`\n\n`）在现有 checkpoint 上几乎不命中，故保留对象边界停止，
/// 同时 `stop` 列表仍由请求方自定义。
fn state_mode_json_stop() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AI00_X_RWKV_JSON_STOP")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// 分模式请求是否以结束围栏 ``` 停止（协议 v3 默认开；
/// `AI00_X_RWKV_FENCE_STOP=0` 关闭后回退旧的对象边界停止）。
///
/// 协议 v3 的训练目标是 ```json 包裹的 Decision；生成到闭栏即停，
/// 避免对象 `}` 后继续生成解释或重复字段。命中后 Done 文本保留围栏，
/// 由前端 `parseDecision` 剥离。
fn state_mode_fence_stop() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("AI00_X_RWKV_FENCE_STOP")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// prefill 分块长度：限制单次 seq 缓冲大小（块大小固定避免重建）。
///
/// 分块是串行推进的，每块一次 `forward_seq_with_state`；块越小调用开销占比越高，
/// 但块越大末块（prompt 长度取模）与会话回退拆分块的重建代价也越大。引擎层 A/B
/// （3B int8，同机，含会话回退 head/tail 路径，5056 token）：
/// 128 ≈ 4.5s → 512 ≈ 2.6-2.9s → **768 ≈ 2.40s** → 1024 ≈ 2.6s → 1536 不稳。
/// 2048 token 时 512/768 持平；8192 token 时 768 仍快约 7%。768 是 256 对齐
/// （`m_pad` 按 256 补齐）下的甜点，故取 768。E2E（rwkv_chat，4984 token，
/// max_tokens=16）：512 中位 2.92s → 768 中位 2.64s（-10%）。
const PREFILL_CHUNK: usize = 768;
/// 惩罚历史每槽容量（token 数）。超出后丢弃最旧 1/4（惩罚窗口滑动，语义与
/// 客户端原 `token_counts` 的"全历史计数"在窗口内等价）。
const HIST_STRIDE: usize = 8192;

pub enum InferenceEvent {
    Token(String),
    Done {
        text: String,
        input_tokens: usize,
        output_tokens: usize,
        /// 会话前缀缓存复用的 token 数（0 = 零状态全量 prefill）。
        /// 记进 ai_usage 的 cachedPromptTokens，用于验证缓存命中率。
        cached_tokens: usize,
        stop_sequence: Option<String>,
        /// 本次实际使用的模式（None = 未指定；Zero = 同模板零态基线）。
        state_mode: Option<StateMode>,
        /// 实际装载的 state 文件指纹（零态/未装载为 None）。
        state_sha256: Option<String>,
    },
    Error(String),
}

/// 灵动岛分模式初始 state。
///
/// `Zero` 不是训练模式：它表示「与模式模板相同的提示词协议 + 零初始态」，
/// 用于 A/B 的同模板基线；其余四类对应 `states/<mode>.safetensors`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum StateMode {
    Zero,
    Chat,
    Dispatch,
    Delegate,
    Clarify,
}

impl StateMode {
    /// 解析外部传入的模式串；非法值返回 None（调用方必须报错，不得静默映射）。
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "zero" => Some(Self::Zero),
            "chat" => Some(Self::Chat),
            "dispatch" => Some(Self::Dispatch),
            "delegate" => Some(Self::Delegate),
            "clarify" => Some(Self::Clarify),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Chat => "chat",
            Self::Dispatch => "dispatch",
            Self::Delegate => "delegate",
            Self::Clarify => "clarify",
        }
    }

    /// 是否有对应的 state 文件（Zero = 无文件，走零态）。
    pub fn has_file(self) -> bool {
        !matches!(self, Self::Zero)
    }
}

/// 单个生成任务。生命周期：`pending` → `prefill_queue`（串行分块 prefill）
/// → 解码组（密集占 batch 行）→ `finish_pending` 补喂末 token → 回收。
///
/// 解码组内**本步喂入的 token 即上一步采样的结果**（`feed_token` 与 `acc_ids`
/// 错开一格）。判定结束时先补喂最后一个 token（丢弃其采样结果）再回写缓存，
/// 使「状态已消费的 token」与「会话缓存 token 列表」严格一致——对齐旧实现
/// 「先 forward 后判停」的语义，续聊前缀匹配才不会错位。
struct InferenceTask {
    prompt_tokens: Vec<u32>,
    input_tokens: Vec<u32>,
    /// 会话缓存继承的 token 前缀（状态起点对应；空 = 零态起步）。
    base_tokens: Vec<u32>,
    /// prefill 已喂入的 input_tokens 数量（分块推进游标）。
    prefill_cursor: usize,
    /// prefill 末块产出的 logits（首 token 主机采样用；采样后取走）。
    prefill_logits: Option<Vec<f32>>,
    /// 会话缓存命中的起步状态（prefill 起点；None = 零初始状态）。
    resume_state: Option<Vec<f32>>,
    /// 命中前缀缓存复用的 token 数（0 = 全量 prefill），回传 usage 用。
    cached_tokens: usize,
    session_id: Option<String>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    stop: Option<Vec<String>>,
    is_streaming: bool,
    tx: mpsc::UnboundedSender<InferenceEvent>,
    /// 已发射的 token（顺序）——用于流式增量解码与最终文本。
    acc_ids: Vec<u32>,
    /// 惩罚历史（model_text 编码 + 已生成 token），GPU 采样器按此计数。
    hist: Vec<u32>,
    /// 本步要喂入解码组的 token（= 上一步采样的结果）。
    feed_token: u32,
    /// 采样种子，每步递增。
    seed: u32,
    stop_buffer: String,
    last_decoded_len: usize,
    steps_done: usize,
    ended_by_stop: bool,
    /// 命中的 stop 串（Done 时从文本尾部截断用）。
    hit_stop: Option<String>,
    /// 分模式请求：是否在首个完整 JSON 对象后停止（v3 起默认关，回退用）。
    json_stop: bool,
    /// 分模式请求：是否以结束围栏 ``` 停止（协议 v3 默认开）。
    fence_stop: bool,
    /// 回退档仅保留完整 JSON，协议 v3 保留首尾围栏。
    json_stop_range: Option<std::ops::Range<usize>>,
    /// 已判定结束、等待最后一次补喂（下一轮喂完即回写缓存并发 Done）。
    finish_pending: bool,
    /// 显式指定的模式初始 state（None = 旧请求，零态、无文件）。
    state_mode: Option<StateMode>,
    /// 与缓存隔离键同时绑定，预填和 Done 始终使用同一个文件版本。
    mode_snapshot: Option<std::sync::Arc<rwkv_rsv::state_io::ModeState>>,
    /// 会话缓存隔离标识：模型 + 模式 state 指纹（零态请求用固定前缀）。
    isolation: String,
    /// 进入 prefill 队列的时刻（用于观测 prefill 耗时，含排队等待）。
    queued_at: std::time::Instant,
    /// 提交时的取消代次（`rwkv_chat_stream_cancel` 递增）；落后即取消。
    cancel_epoch: u64,
}

struct InferenceTaskParams {
    queued_at: std::time::Instant,
    /// 联合回放逐题指定种子，不能受其他场景是否触发生成影响。
    replay_seed: Option<u32>,
    prompt: String,
    /// 模式初始 state；None = 现有零态路径（缓存隔离仍按模型区分）。
    state_mode: Option<StateMode>,
    max_tokens: usize,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    stop: Option<Vec<String>>,
    session_id: Option<String>,
    is_streaming: bool,
    is_vrm: bool,
    /// Prior Assistant message contents (joined by \n\n) to initialize penalty state.
    /// Without this, presence_penalty and frequency_penalty have no memory and are ineffective.
    model_text: String,
    tx: mpsc::UnboundedSender<InferenceEvent>,
    /// 提交时的取消代次（空闲卸载/取消按键会让旧任务退出，不再白跑 GPU）。
    cancel_epoch: u64,
}

enum PoolRequest {
    Init {
        model_path: String,
        vocab_path: String,
        /// 路径不同时热切换（卸载旧模型重建）；推理中返回忙错误。
        force: bool,
        app: Option<tauri::AppHandle>,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Submit(InferenceTaskParams),
    ClearSession(String),
    /// 候选打分（Jev 式：单次前向、零生成 token）：逐候选算平均 NLL，升序回表。
    /// 口径与三处 quirk 见 [`crate::rwkv_choose`]。只走主引擎。
    Choose {
        prompt: String,
        choices: Vec<String>,
        calibrate: bool,
        reply: oneshot::Sender<Result<Vec<ChoiceScore>, String>>,
    },
    /// 灵动岛文本意图特征：prompt 分词后单次前向，返回 mean-pooled 最后层 hidden。
    /// 与 Choose 共用 `classify_state`（入口清零，互不污染，也不碰生成槽位）。
    MeanHidden {
        prompt: String,
        /// 截断长度（与训练特征提取的 MAX_TOKENS 同口径）。
        max_tokens: usize,
        /// 版本化 JEV 复用训练用的 batch prefill + segmean 内核。
        batch_pad: Option<usize>,
        reply: oneshot::Sender<Result<MeanHidden, String>>,
    },
    /// 模式 state 诊断：报告四个模式文件的发现/装载/指纹状态。
    StateStatus {
        reply: oneshot::Sender<Result<Vec<ModeStateStatus>, String>>,
    },
    /// VRAM manager eviction: unload the engine if idle (busy -> ignored).
    Evict,
}

/// 单个模式的 state 文件状态（`rwkv_state_status` 诊断用）。
#[derive(Debug, Clone, Serialize)]
pub struct ModeStateStatus {
    pub mode: String,
    pub path: String,
    pub exists: bool,
    pub loaded: bool,
    pub sha256: Option<String>,
    pub error: Option<String>,
}

/// mean-pooled 最后层 hidden 与参与池化的 token 数。
#[derive(Debug, Clone)]
pub struct MeanHidden {
    pub hidden: Vec<f32>,
    pub tokens: usize,
}

struct InferencePoolHandle {
    tx: mpsc::UnboundedSender<PoolRequest>,
}

/// Conservative VRAM estimate for a RWKV model: total on-disk weight bytes
/// (file or directory) x 1.2 (weights + runtime states + buffers).
fn estimate_rwkv_vram_bytes(model_path: &str) -> Option<u64> {
    let path = Path::new(model_path);
    let total = if path.is_file() {
        std::fs::metadata(path).ok()?.len()
    } else if path.is_dir() {
        let mut sum = 0u64;
        for entry in std::fs::read_dir(path).ok()? {
            let Ok(entry) = entry else { continue };
            if entry.file_type().ok()?.is_file() {
                sum += entry.metadata().ok()?.len();
            }
        }
        sum
    } else {
        return None;
    };
    if total == 0 {
        return None;
    }
    Some(total + total / 5)
}

static INFERENCE_POOL: OnceLock<InferencePoolHandle> = OnceLock::new();
static LLM_READY: AtomicBool = AtomicBool::new(false);
/// Inference in progress (any active slot or pending task). Governed engines
/// with busy=true are never evicted.
static LLM_BUSY: AtomicBool = AtomicBool::new(false);
/// Last submit/choose timestamp (ms since epoch) for keep_alive accounting.
static LLM_LAST_USED_MS: AtomicU64 = AtomicU64::new(0);
static CANCEL_EPOCH: OnceLock<AtomicU64> = OnceLock::new();
static LLM_INITING: OnceLock<Mutex<bool>> = OnceLock::new();
/// 当前已加载模型路径（路径感知切换 gate：相同路径直接返回，不同路径触发热切换）。
static LLM_CURRENT_MODEL: RwLock<Option<String>> = RwLock::new(None);

fn get_inference_pool() -> Option<&'static InferencePoolHandle> {
    INFERENCE_POOL.get()
}

/// 确保 pool 线程已启动。
fn ensure_inference_pool() -> &'static InferencePoolHandle {
    INFERENCE_POOL.get_or_init(|| {
        let (pool_tx, pool_rx) = mpsc::unbounded_channel::<PoolRequest>();
        std::thread::Builder::new()
            .name("rwkv-inference-pool".to_string())
            .spawn(move || inference_pool_main(pool_rx))
            .expect("failed to spawn rwkv inference pool thread");
        InferencePoolHandle { tx: pool_tx }
    })
}

// ---------------------------------------------------------------------------
// VRAM manager integration
// ---------------------------------------------------------------------------

/// RWKV LLM governed-engine adapter (priority 0, default keep forever).
struct RwkvLlmGoverned;

impl crate::vram_manager::ManagedEngine for RwkvLlmGoverned {
    fn id(&self) -> &str {
        "rwkv-llm"
    }
    fn display_name(&self) -> String {
        "RWKV 对话".to_string()
    }
    fn priority(&self) -> i32 {
        0
    }
    fn is_resident(&self) -> bool {
        LLM_READY.load(Ordering::SeqCst)
    }
    fn is_busy(&self) -> bool {
        LLM_BUSY.load(Ordering::SeqCst)
    }
    fn estimate_vram_bytes(&self) -> Option<u64> {
        let cur = LLM_CURRENT_MODEL.read().ok()?.clone()?;
        estimate_rwkv_vram_bytes(&cur)
    }
    fn contexts(&self) -> &[&str] {
        // 工作台委派 agent 时前端会 `vram_set_active_context("agent")`
        //（useAgentDelegate / useDshChat），以此作为本地模型的预测加载信号。
        &["agent"]
    }
    /// 预测预热：agent 上下文激活时提前加载主本地模型，把首个工具轮的
    /// 10s+ 冷加载从关键路径上拿掉（原先只有首个请求触发的 lazy-init）。
    /// 显存不够（或模型未下载）时直接跳过，失败不影响懒加载兜底。
    fn warmup(&self) -> Result<(), String> {
        if LLM_READY.load(Ordering::SeqCst) {
            return Ok(());
        }
        // 本地对话默认已切 Spark（llama.cpp）。只有用户明确把主/快模型选成
        // RWKV 时才预加载 3B；否则 agent 上下文会让 3B 无谓常驻 ~3.7GB 显存。
        // 自定义组合里的 RWKV 仍由首次请求 lazy-init 兜底。
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("warmup runtime: {e}"))?;
        let wants_rwkv = rt.block_on(async {
            let Ok(service) = ai00_x_core::service::config::get_global_config_service() else {
                return false;
            };
            match service
                .get_config::<ai00_x_core::service::config::GlobalConfig>(None)
                .await
            {
                Ok(config) => {
                    let primary = config.ai.default_models.primary.as_deref();
                    let fast = config.ai.default_models.fast.as_deref();
                    primary == Some("rwkv-local") || fast == Some("rwkv-local")
                }
                Err(_) => false,
            }
        });
        if !wants_rwkv {
            return Ok(());
        }
        let Some(model_path) = scan_model_file() else {
            return Err("no model file found in models directory".to_string());
        };
        if let Some(mem) = crate::vram_monitor::query_vram(None) {
            let reserve = 1024u64 * 1024 * 1024;
            let need = estimate_rwkv_vram_bytes(&model_path).unwrap_or(0);
            let free = mem.free_bytes.saturating_sub(reserve);
            if free < need {
                return Err(format!(
                    "insufficient VRAM headroom (free {} MB, need {} MB)",
                    free / (1024 * 1024),
                    need / (1024 * 1024)
                ));
            }
        }
        log::info!("[rwkv] agent context active, preloading local model {model_path}");
        // warmup 跑在 vram_manager 的专用线程上：用一个临时 current-thread
        // runtime 驱动异步 init（本文件的推理池线程禁止 block_on，这里不是池线程）。
        rt.block_on(init_engine_internal(None, None, None))?;
        log::info!("[rwkv] local model preload complete");
        Ok(())
    }
    fn last_used_ms(&self) -> u64 {
        LLM_LAST_USED_MS.load(Ordering::Relaxed)
    }
    fn evict(&self) -> Result<(), String> {
        let pool = get_inference_pool().ok_or("pool not started")?;
        pool.tx
            .send(PoolRequest::Evict)
            .map_err(|_| "pool gone".to_string())?;
        // Block until confirmed unloaded (10s cap).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if !LLM_READY.load(Ordering::SeqCst) {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        Err("rwkv-llm evict timed out".to_string())
    }
}

/// Register the RWKV engine with the VRAM manager (once).
fn register_with_vram_manager() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::vram_manager::register_engine(std::sync::Arc::new(RwkvLlmGoverned));
    });
}

pub(crate) fn memory_idle() -> bool {
    !LLM_BUSY.load(Ordering::SeqCst)
        && now_ms().saturating_sub(LLM_LAST_USED_MS.load(Ordering::Relaxed)) >= 3000
        && std::env::var_os("AI00X_RWKV_PROMPT_DEBUG").is_none()
}

pub(crate) fn preload_idle_model() -> bool {
    use crate::vram_manager::ManagedEngine;
    memory_idle() && RwkvLlmGoverned.warmup().is_ok()
}

pub(crate) fn memory_worker_available() -> bool {
    is_llm_initialized()
        && !LLM_BUSY.load(Ordering::SeqCst)
        && std::env::var_os("AI00X_RWKV_PROMPT_DEBUG").is_none()
}

pub fn is_llm_initialized() -> bool {
    LLM_READY.load(Ordering::SeqCst)
}

/// 已装载模式 state 的指纹镜像（池线程写，命令线程读；引擎卸载时清空）。
static MODE_STATE_SHAS: OnceLock<RwLock<HashMap<StateMode, String>>> = OnceLock::new();

fn mode_state_shas() -> &'static RwLock<HashMap<StateMode, String>> {
    MODE_STATE_SHAS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// 读取某个模式当前已装载 state 的文件指纹（未装载/引擎未就绪 → None）。
pub fn mode_state_fingerprint(mode: StateMode) -> Option<String> {
    mode_state_shas()
        .read()
        .ok()
        .and_then(|map| map.get(&mode).cloned())
}

fn clear_mode_state_fingerprints() {
    if let Ok(mut map) = mode_state_shas().write() {
        map.clear();
    }
}

/// 模式 state 文件的轻量指纹（大小 + 修改时间）：运行期补回文件或换 checkpoint
/// 时据此失效缓存，避免每请求重读 20MB。
#[derive(Clone, PartialEq, Eq, Debug)]
struct StateFileStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

fn state_file_stamp(path: &Path) -> Option<StateFileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some(StateFileStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

/// 推理引擎全部状态（仅 pool 线程访问，无锁）。
struct PoolEngine {
    model: GpuModel,
    /// 批量解码组状态：batch = slot_count；活跃任务密集占行 [0, n_active)。
    decode_state: State,
    /// 解码组各行的惩罚历史设备缓冲 [slot_count, HIST_STRIDE]（前 hist_len 个有效）。
    hist_buf: rwkv_rsv::backend::TensorId,
    /// 单序列状态：串行 prefill 专用（与解码组隔离，避免 seq 缓冲互相抖动）。
    prefill_state: State,
    /// 是否走批量解码路径（fp16 模型缺 batch 层 kernel → 逐槽单序列兜底）。
    use_batch_decode: bool,
    /// 单轮 chat 独立使用单序列状态。按峰值并发惰性分配，复用到引擎卸载。
    chat_states: Vec<State>,
    /// 兜底路径的每槽单序列状态（仅 `!use_batch_decode` 时非空；批量路径不用）。
    slot_states: Vec<State>,
    /// 本模型实际启用的生成槽位数（按模型规模动态核减，≤ MAX_SLOTS）。
    slot_count: usize,
    tokenizer: Tokenizer,
    /// 词表里的 EOS 类特殊 token id（`<|end|>` / `<|endoftext|>` 等，仅收录
    /// 单 token 编码的词条）。采样命中即收尾，绝不写进正文——实测 3B 会把
    /// `<|end|` 当普通文本吐给用户，且继续白烧解码步（2026-11-25 s4 实录）。
    eos_ids: Vec<u32>,
    /// 零初始状态缓存（新任务/无缓存任务重置 slot 用）。
    initial_state: Vec<f32>,
    /// 当前模型文件路径（诊断与缓存隔离标识用）。
    model_path: String,
    /// 当前词表路径（指纹校验用）。
    vocab_path: String,
    /// 模式 state 文件目录（模型同目录 `states/`，可被环境变量覆盖）。
    states_dir: PathBuf,
    /// 部署端指纹（首次需要模式 state 时惰性计算并缓存）。
    vocab_sha256: Option<String>,
    model_sha256: Option<String>,
    /// 已装载并通过校验的模式 state（按模式缓存，Arc 避免每请求拷贝）。
    mode_states: HashMap<StateMode, std::sync::Arc<rwkv_rsv::state_io::ModeState>>,
    /// 已装载态对应的文件戳；文件变化（补回/换 checkpoint）时失效重载。
    mode_state_stamps: HashMap<StateMode, Option<StateFileStamp>>,
    /// 模式装载失败的缓存 `(错误, 出错时的文件戳)`；文件戳变化后重试（诊断展示）。
    mode_errors: HashMap<StateMode, (String, Option<StateFileStamp>)>,
    /// session_id → (已缓存 token 序列, RNN 状态, 隔离标识)
    session_states: HashMap<String, (Vec<u32>, Vec<f32>, String)>,
    /// 会话缓存的插入顺序（LRU 淘汰用；同一 key 更新时移到队尾）。
    session_order: VecDeque<String>,
    /// 专用分类状态（智能路由 prefill 用，与生成槽位隔离；仅主模型兼容回退时使用）。
    classify_state: State,
    /// 批量 prefill 状态池：`(宽度, 活动态, 暂存态)`，宽度变化时重建（懒创建）。
    /// 暂存态接「先喂完的行」的终态：拷过去后该行继续喂占位 token 不污染真状态。
    batch_prefill_states: Option<(usize, State, State)>,
}

/// 批量 prefill 组内的单行任务（行号 = 在 `BatchPrefillGroup::tasks` 里的下标）。
struct BatchPrefillTask {
    task: InferenceTask,
    /// `input_tokens` 已喂游标（恒 ≤ len-1：末 token 留给解码组首步采样）。
    cursor: usize,
    /// 会话缓存的快照点（= len-1-back，与串行路径 `prefill_step` 的 head/tail
    /// 拆分同口径）；None = 不写缓存（短 prompt / 无 session_id）。
    cache_point: Option<usize>,
}

/// 进行中的批量 prefill 组：cache-miss 任务按行并行推进，每轮每行喂 ≤ `PREFILL_CHUNK`。
struct BatchPrefillGroup {
    tasks: Vec<BatchPrefillTask>,
    /// 终态已拷到暂存态的行（之后只喂占位，不再读其结果）。
    parked: Vec<bool>,
    started_at: std::time::Instant,
}

/// pool 线程主循环：常驻，Init 消息触发（重）加载，Submit/ClearSession 业务消息。
fn inference_pool_main(pool_rx: mpsc::UnboundedReceiver<PoolRequest>) {
    let mut pool_rx = pool_rx;
    let mut engine: Option<PoolEngine> = None;
    // 解码组：活跃任务密集占前缀 [0, n_active)，索引即 batch 行。
    let mut tasks: Vec<Option<InferenceTask>> = (0..MAX_SLOTS).map(|_| None).collect();
    let mut chats: Vec<InferenceTask> = Vec::new();
    // prefill 队列：串行推进（prefill_state 独占），每轮喂一块。
    let mut prefill_queue: VecDeque<InferenceTask> = VecDeque::new();
    // 批量 prefill 组：队列里 cache-miss 任务凑够 ≥2 时并批（与串行路径二选一）。
    let mut batch_prefill: Option<BatchPrefillGroup> = None;
    let mut pending: Vec<InferenceTaskParams> = Vec::new();
    // 采样种子基数：每任务递增（GPU 采样器以 seed 哈希随机数）。
    let mut seed_counter: u32 = 1;

    loop {
        // 引擎存在且完全空闲 → 可进入等待；否则非阻塞抽干消息。
        let idle = engine.is_some()
            && tasks.iter().all(|s| s.is_none())
            && chats.is_empty()
            && prefill_queue.is_empty()
            && batch_prefill.is_none()
            && pending.is_empty();
        LLM_BUSY.store(!idle, Ordering::SeqCst);
        if idle {
            if engine.is_some() {
                // keep_alive 等待：到期空闲卸载（-1 常驻 → 短轮询仅响应 Evict）。
                // 注意：池线程是普通 OS 线程（std::thread::spawn，无 tokio 上下文），
                // 不能用 timer runtime block_on（release 下触发 "no reactor" panic），
                // 这里用 std 轮询等待，语义等价：到点即查卸载，消息随到随处理。
                let keep_alive = crate::vram_manager::resolve_policy("rwkv-llm", 0).keep_alive_secs;
                let elapsed = now_ms().saturating_sub(LLM_LAST_USED_MS.load(Ordering::Relaxed));
                let wait = if keep_alive < 0 {
                    std::time::Duration::from_millis(500)
                } else {
                    let remaining_ms = (keep_alive as u64)
                        .saturating_mul(1000)
                        .saturating_sub(elapsed)
                        .max(1);
                    std::time::Duration::from_millis(remaining_ms.min(500))
                };
                let deadline = std::time::Instant::now() + wait;
                let mut exit_pool = false;
                'keep_alive_wait: loop {
                    // 抽干已到达的消息
                    while let Ok(req) = pool_rx.try_recv() {
                        let busy = !pending.is_empty();
                        if !handle_request(req, &mut engine, &mut pending, busy) {
                            exit_pool = true;
                            break 'keep_alive_wait;
                        }
                    }
                    if pool_rx.is_closed() {
                        exit_pool = true;
                        break 'keep_alive_wait;
                    }
                    // 有新工作立刻回主循环调度：此前这里会继续睡到 deadline，
                    // 空闲后的首条请求最坏白等 500ms（实测小请求 e2e 里 ~500ms
                    // 就耗在这段；prefill 本身只有 200ms）。
                    if !pending.is_empty()
                        || !prefill_queue.is_empty()
                        || tasks.iter().any(|s| s.is_some())
                    {
                        break 'keep_alive_wait;
                    }
                    if std::time::Instant::now() >= deadline {
                        break 'keep_alive_wait;
                    }
                    // 轮询粒度只影响唤醒延迟（空闲期 100 次/秒的空转可忽略）。
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                // 等待结束：检查 keep_alive 是否到期（到期则卸载释放 VRAM）
                let last_used = LLM_LAST_USED_MS.load(Ordering::Relaxed);
                let keep_alive = crate::vram_manager::resolve_policy("rwkv-llm", 0).keep_alive_secs;
                if pending.is_empty()
                    && keep_alive >= 0
                    && now_ms().saturating_sub(last_used)
                        >= (keep_alive as u64).saturating_mul(1000)
                {
                    log::info!(
                        "[rwkv] idle {}s (keep_alive {}s), releasing VRAM",
                        keep_alive,
                        keep_alive
                    );
                    engine = None;
                    clear_mode_state_fingerprints();
                    LLM_READY.store(false, Ordering::SeqCst);
                    crate::vram_manager::notify_state(
                        "rwkv-llm",
                        "RWKV 对话",
                        false,
                        "idle-timeout",
                    );
                }
                if exit_pool {
                    break;
                }
            } else {
                match pool_rx.blocking_recv() {
                    Some(req) => {
                        if !handle_request(req, &mut engine, &mut pending, false) {
                            break;
                        }
                    }
                    None => break,
                }
            }
        } else {
            while let Ok(req) = pool_rx.try_recv() {
                let busy = !pending.is_empty()
                    || !chats.is_empty()
                    || !prefill_queue.is_empty()
                    || batch_prefill.is_some()
                    || tasks.iter().any(|s| s.is_some());
                if !handle_request(req, &mut engine, &mut pending, busy) {
                    return;
                }
            }
        }

        // 引擎未就绪时（Init 失败/尚未 Init），无任务可推进
        let Some(engine) = engine.as_mut() else {
            continue;
        };

        // 取消扫描：epoch 落后（用户点停止 / 上层 cancel）或事件通道已关闭
        // （HTTP 客户端断开）的任务立即退出——否则它们会继续占着槽位把
        // max_tokens 跑完，白白拖慢其它请求。
        let epoch_now = cancel_epoch().load(Ordering::Relaxed);
        let is_cancelled = |epoch: u64, tx: &mpsc::UnboundedSender<InferenceEvent>| {
            epoch < epoch_now || tx.is_closed()
        };
        let mut kept_pending = Vec::with_capacity(pending.len());
        for p in pending.drain(..) {
            if is_cancelled(p.cancel_epoch, &p.tx) {
                let _ = p.tx.send(InferenceEvent::Error("cancelled".to_string()));
            } else {
                kept_pending.push(p);
            }
        }
        pending = kept_pending;
        {
            let mut kept: VecDeque<InferenceTask> = VecDeque::with_capacity(prefill_queue.len());
            while let Some(t) = prefill_queue.pop_front() {
                if is_cancelled(t.cancel_epoch, &t.tx) {
                    log::debug!(
                        "[rwkv] cancel prefill task ({}; epoch {} vs {})",
                        if t.tx.is_closed() {
                            "通道已关闭"
                        } else {
                            "epoch 落后"
                        },
                        t.cancel_epoch,
                        epoch_now
                    );
                    let _ = t.tx.send(InferenceEvent::Error("cancelled".to_string()));
                } else {
                    kept.push_back(t);
                }
            }
            prefill_queue = kept;
        }
        // 批量组整体取消：行↔状态映射不能有空洞（状态池按宽度建），摘行会破坏
        // 映射，整组退出。实测（2026-11-25）tx 关闭只在组完成后才被感知到——
        // prefill 期间没有回调可探测断连，逐行取消在此阶段并无收益，故不做。
        if batch_prefill.as_ref().is_some_and(|g| {
            g.tasks
                .iter()
                .any(|bt| is_cancelled(bt.task.cancel_epoch, &bt.task.tx))
        }) {
            let group = batch_prefill.take().expect("组存在");
            for bt in group.tasks {
                let _ = bt
                    .task
                    .tx
                    .send(InferenceEvent::Error("cancelled".to_string()));
            }
        }
        // 解码组：摘掉取消行后紧凑前缀（后续 decode_step 仍要求无空洞）。
        let mut cancelled_rows = false;
        for (i, slot) in tasks.iter_mut().enumerate() {
            if let Some(t) = slot.as_ref() {
                if is_cancelled(t.cancel_epoch, &t.tx) {
                    log::debug!(
                        "[rwkv] cancel decode row {i} ({}; epoch {} vs {})",
                        if t.tx.is_closed() {
                            "通道已关闭"
                        } else {
                            "epoch 落后"
                        },
                        t.cancel_epoch,
                        epoch_now
                    );
                    let t = slot.take().expect("checked some");
                    let _ = t.tx.send(InferenceEvent::Error("cancelled".to_string()));
                    cancelled_rows = true;
                }
            }
        }
        if cancelled_rows {
            compact_tasks(&mut tasks, engine);
        }
        for row in (0..chats.len()).rev() {
            if is_cancelled(chats[row].cancel_epoch, &chats[row].tx) {
                let task = remove_chat(&mut chats, engine, row);
                let _ = task.tx.send(InferenceEvent::Error("cancelled".to_string()));
            }
        }

        // 调度 pending → prefill 队列（活跃任务总数 ≤ slot_count；批量组里的行
        // 虽然不在队列里，但同样占着活跃额度，必须计入）
        while !pending.is_empty() {
            let active = tasks.iter().filter(|s| s.is_some()).count()
                + chats.len()
                + prefill_queue.len()
                + batch_prefill.as_ref().map(|g| g.tasks.len()).unwrap_or(0);
            if active >= engine.slot_count {
                break;
            }
            let params = pending.remove(0);
            let tx = params.tx.clone();
            // 种子 = 基数 + 序号：`AI00X_SEED_BASE` 固定后，同一批请求跨进程
            // 重放得到同一组采样（评测 A/B 用；见 `seed_base`）。
            let seed = request_seed(params.replay_seed, &mut seed_counter);
            match prepare_task(params, engine, seed) {
                Ok(task) => prefill_queue.push_back(task),
                Err(e) => {
                    let _ = tx.send(InferenceEvent::Error(e));
                }
            }
        }

        // prefill 一步：缓存命中任务先走串行（后缀短，别让它等整轮组批）；
        // 否则有批量组就推进一轮；再否则凑批；最后退回串行。
        //
        // 命中任务若排在**尚未开喂**的 cache-miss 任务后面，先换到队首：换序不丢
        // 状态（cursor==0），命中后缀通常只有几十 token（~0.15s），先放行能让
        // 工具轮/续聊立刻开始解码；已开喂（cursor>0）的不换——中间态在
        // `prefill_state` 里，换任务会丢进度（重喂代价远大于等待）。
        if prefill_queue
            .front()
            .is_some_and(|t| t.resume_state.is_none() && t.prefill_cursor == 0)
        {
            if let Some(pos) = prefill_queue
                .iter()
                .position(|t| t.resume_state.is_some() && t.prefill_cursor == 0)
            {
                if let Some(t) = prefill_queue.remove(pos) {
                    prefill_queue.push_front(t);
                }
            }
        }
        if prefill_queue
            .front()
            .is_some_and(|t| t.resume_state.is_some())
        {
            serial_prefill_step(&mut prefill_queue, engine, &mut tasks, &mut chats);
        } else if let Some(group) = batch_prefill.as_mut() {
            match batch_prefill_step(group, engine) {
                Ok(true) => {
                    let group = batch_prefill.take().expect("组存在");
                    log::debug!(
                        "[rwkv] batch prefill done: {} rows in {:.2}s",
                        group.tasks.len(),
                        group.started_at.elapsed().as_secs_f64()
                    );
                    join_batch_prefill(group, engine, &mut tasks);
                }
                Ok(false) => {}
                Err(e) => {
                    let group = batch_prefill.take().expect("组存在");
                    log::error!("[rwkv] batch prefill error: {}", e);
                    for bt in group.tasks {
                        let _ = bt.task.tx.send(InferenceEvent::Error(e.clone()));
                    }
                }
            }
        } else if let Some(mut group) = form_batch_prefill(&mut prefill_queue, engine) {
            log::debug!(
                "[rwkv] batch prefill start: {} rows, tokens {:?}",
                group.tasks.len(),
                group
                    .tasks
                    .iter()
                    .map(|t| t.task.input_tokens.len())
                    .collect::<Vec<_>>()
            );
            group.started_at = std::time::Instant::now();
            batch_prefill = Some(group);
        } else {
            serial_prefill_step(&mut prefill_queue, engine, &mut tasks, &mut chats);
        }
        decode_chats(&mut chats, engine);

        // 解码组推进一步（批量前向 + GPU 采样），并回收已补喂完成的任务。
        // 有 prefill 活动（批量组或串行长任务）且**流式**任务在解码时，本轮多推
        // 几步：否则「一块 prefill 才一步 decode」会把 token 间隔拉到 0.5–0.9s
        // （8 路两波实测：第一波 8 token 用了 5.5s）。非流式任务整段缓冲，多推
        // 只会拖慢 prefill，保持单步。
        let streaming_active = tasks
            .iter()
            .take_while(|s| s.is_some())
            .flatten()
            .any(|t| t.is_streaming);
        let prefill_active = batch_prefill.is_some() || !prefill_queue.is_empty();
        let decode_steps = if prefill_active && streaming_active {
            3
        } else {
            1
        };
        for _ in 0..decode_steps {
            if tasks[0].is_none() {
                break;
            }
            let n_active = tasks.iter().take_while(|s| s.is_some()).count();
            // 本轮开始时已处于「待补喂」状态的行：喂完即回写缓存 + 发 Done。
            let finalize_rows: Vec<usize> = (0..n_active)
                .filter(|&i| tasks[i].as_ref().is_some_and(|t| t.finish_pending))
                .collect();
            if let Err(e) = decode_step(&mut tasks[..n_active], engine) {
                log::error!("[rwkv] decode step failed: {}", e);
                for slot in tasks[..n_active].iter_mut() {
                    if let Some(t) = slot.take() {
                        let _ = t.tx.send(InferenceEvent::Error(e.clone()));
                    }
                }
                break;
            }
            for row in finalize_rows {
                if let Some(mut t) = tasks[row].take() {
                    finalize_task(&mut t, engine, Some(row));
                }
            }
            compact_tasks(&mut tasks[..n_active], engine);
        }
    }

    LLM_READY.store(false, Ordering::SeqCst);
    log::info!("[rwkv] inference pool thread exited");
}

/// 处理一条请求。返回 false 表示线程应退出（channel 关闭或 Shutdown）。
/// `busy`：调用时是否有活跃/待处理任务（包括本轮刚入队的请求）。
fn handle_request(
    req: PoolRequest,
    engine: &mut Option<PoolEngine>,
    pending: &mut Vec<InferenceTaskParams>,
    busy: bool,
) -> bool {
    match req {
        PoolRequest::Init {
            model_path,
            vocab_path,
            force,
            app,
            reply,
        } => {
            if engine.is_some() && !force {
                LLM_READY.store(true, Ordering::SeqCst);
                let _ = reply.send(Ok(()));
                return true;
            }
            if engine.is_some() && force {
                if busy {
                    let _ = reply.send(Err(
                        "engine busy: inference in progress, switch later".to_string()
                    ));
                    return true;
                }
                // 热切换：卸载旧模型（drop 释放 GPU 资源）后重建
                log::info!(
                    "[rwkv] switching model: unloading previous engine ({} slots freed)",
                    engine.as_ref().map(|e| e.slot_count).unwrap_or(0)
                );
                *engine = None;
                clear_mode_state_fingerprints();
                LLM_READY.store(false, Ordering::SeqCst);
            }
            if let Some(app) = &app {
                let _ = app.emit("rwkv://debug", "llm loading model".to_string());
            }
            // VRAM budget check before (re)loading — may evict other engines.
            let estimate = estimate_rwkv_vram_bytes(&model_path).unwrap_or(0);
            if let Err(e) = crate::vram_manager::ensure_capacity(estimate, None) {
                log::warn!("[rwkv] budget check failed, loading anyway: {e}");
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                load_engine(&model_path, &vocab_path)
            }));
            match result {
                Ok(Ok(e)) => {
                    *engine = Some(e);
                    if let Ok(mut cur) = LLM_CURRENT_MODEL.write() {
                        *cur = Some(model_path.clone());
                    }
                    LLM_READY.store(true, Ordering::SeqCst);
                    if let Some(app) = &app {
                        let _ = app.emit("rwkv://debug", "llm initialized".to_string());
                    }
                    let _ = reply.send(Ok(()));
                }
                Ok(Err(e)) => {
                    if let Some(app) = &app {
                        let _ = app.emit("rwkv://debug", format!("llm init failed: {}", e));
                    }
                    let _ = reply.send(Err(e));
                }
                Err(panic) => {
                    let msg = format!("llm init panicked: {:?}", panic);
                    log::error!("[rwkv] {}", msg);
                    if let Some(app) = &app {
                        let _ = app.emit("rwkv://debug", msg.clone());
                    }
                    let _ = reply.send(Err(msg));
                }
            }
            true
        }
        PoolRequest::Evict => {
            if engine.is_some() && !busy {
                log::info!("[rwkv] evicted by VRAM manager, releasing VRAM");
                *engine = None;
                clear_mode_state_fingerprints();
                LLM_READY.store(false, Ordering::SeqCst);
                crate::vram_manager::notify_state("rwkv-llm", "RWKV 对话", false, "evicted");
            }
            // busy: ignore — the manager never evicts busy engines.
            true
        }
        PoolRequest::Submit(params) => {
            LLM_LAST_USED_MS.store(now_ms(), Ordering::Relaxed);
            if engine.is_none() {
                let _ = params.tx.send(InferenceEvent::Error(
                    "LLM engine not initialized".to_string(),
                ));
            } else {
                LLM_BUSY.store(true, Ordering::SeqCst);
                pending.push(params);
            }
            true
        }
        PoolRequest::ClearSession(session_id) => {
            if let Some(engine) = engine.as_mut() {
                engine.session_states.remove(&session_id);
                log::info!("[rwkv] Cleared session cache for session_id={}", session_id);
            }
            true
        }
        PoolRequest::Choose {
            prompt,
            choices,
            calibrate,
            reply,
        } => {
            // 打分与分类同律：pool 线程内同步跑完再回通道（几十次单 token 前向，
            // 短于一次生成）。只有主模型会打分。
            let Some(engine) = engine.as_mut() else {
                let _ = reply.send(Err("LLM engine not initialized".to_string()));
                return true;
            };
            // 打分计入主模型 keep_alive。
            LLM_LAST_USED_MS.store(now_ms(), Ordering::Relaxed);
            let result = choose_with_engine(engine, &prompt, &choices, calibrate);
            match &result {
                Ok(rows) => log::debug!(
                    "[rwkv] choose: {} choices, best={:?} ppl={:.4}",
                    rows.len(),
                    rows.first().map(|r| r.choice.as_str()),
                    rows.first().map(|r| r.perplexity).unwrap_or(f32::NAN)
                ),
                Err(e) => log::warn!("[rwkv] choose failed: {e}"),
            }
            let _ = reply.send(result);
            true
        }
        PoolRequest::MeanHidden {
            prompt,
            max_tokens,
            batch_pad,
            reply,
        } => {
            let Some(engine) = engine.as_mut() else {
                let _ = reply.send(Err("LLM engine not initialized".to_string()));
                return true;
            };
            LLM_LAST_USED_MS.store(now_ms(), Ordering::Relaxed);
            let result = mean_hidden_with_engine(engine, &prompt, max_tokens, batch_pad);
            if let Err(e) = &result {
                log::warn!("[rwkv] mean-hidden failed: {e}");
            }
            let _ = reply.send(result);
            true
        }
        PoolRequest::StateStatus { reply } => {
            let Some(engine) = engine.as_mut() else {
                let _ = reply.send(Err("LLM engine not initialized".to_string()));
                return true;
            };
            // 空闲时顺便真实装载一次：诊断要给出实际指纹，而不是「文件存在」。
            let mut rows = Vec::new();
            for mode in [
                StateMode::Chat,
                StateMode::Dispatch,
                StateMode::Delegate,
                StateMode::Clarify,
            ] {
                let path = engine
                    .states_dir
                    .join(format!("{}.safetensors", mode.as_str()));
                let exists = path.is_file();
                if !busy {
                    if exists {
                        let _ = engine.ensure_mode_state(mode);
                    } else {
                        // 文件已移除：丢弃旧装载态与指纹，诊断不得虚报 loaded。
                        engine.mode_states.remove(&mode);
                        engine.mode_state_stamps.remove(&mode);
                        if let Ok(mut map) = mode_state_shas().write() {
                            map.remove(&mode);
                        }
                    }
                }
                let loaded = engine.mode_states.get(&mode);
                rows.push(ModeStateStatus {
                    mode: mode.as_str().to_string(),
                    path: path.display().to_string(),
                    exists,
                    loaded: loaded.is_some(),
                    sha256: loaded.map(|state| state.sha256.clone()),
                    error: engine
                        .mode_errors
                        .get(&mode)
                        .map(|(message, _)| message.clone()),
                });
            }
            let _ = reply.send(Ok(rows));
            true
        }
    }
}

/// 候选打分（Jev 式：单次前向、零生成 token）。口径与三处 quirk 见
/// [`crate::rwkv_choose`]，语义与 mytown `model-server` 的 `/v1/chooses` 逐位对齐
/// （那份是同一套打分数学的拷贝）。
///
/// prompt 与每个候选都**原样分词**：不套聊天模板、不注入前导空格——参照实现
/// （`ai00-core/src/run.rs`）就是直接 `encode(prompt)`，套了模板分数会整体漂移，
/// 两侧对拍也就失去可比性。
///
/// 复用 `classify_state`（单序列状态，与生成槽位/prefill 状态隔离）；打分入口会
/// 先把该状态清零，因此既不继承上一次打分、也不影响在飞的生成。
fn choose_with_engine(
    engine: &mut PoolEngine,
    prompt: &str,
    choices: &[String],
    calibrate: bool,
) -> Result<Vec<ChoiceScore>, String> {
    let prompt_tokens = engine
        .tokenizer
        .encode(prompt.as_bytes())
        .map_err(|e| format!("failed to encode choose prompt: {}", e))?;
    if prompt_tokens.is_empty() {
        return Err("choose prompt encoded to zero tokens".to_string());
    }
    // 先全部编码再拼引用：Candidate 借的是这里的 token 缓冲，两者都活到打分结束。
    let mut toks: Vec<Vec<u32>> = Vec::with_capacity(choices.len());
    for t in choices {
        toks.push(
            engine
                .tokenizer
                .encode(t.as_bytes())
                .map_err(|e| format!("failed to encode choice: {}", e))?,
        );
    }
    let cands: Vec<Candidate> = choices
        .iter()
        .zip(&toks)
        .map(|(text, tokens)| Candidate {
            text: text.as_str(),
            tokens,
        })
        .collect();
    crate::rwkv_choose::score_candidates_on_model(
        &mut engine.model,
        &mut engine.classify_state,
        &prompt_tokens,
        &cands,
        calibrate,
    )
}

/// 单次前向取 mean-pooled 最后层 hidden（灵动岛文本意图）。入口先清零专用状态，
/// 因此不继承上一次打分/分类，也不影响在飞的生成。
fn mean_hidden_with_engine(
    engine: &mut PoolEngine,
    prompt: &str,
    max_tokens: usize,
    batch_pad: Option<usize>,
) -> Result<MeanHidden, String> {
    let mut tokens = engine
        .tokenizer
        .encode(prompt.as_bytes())
        .map_err(|e| format!("failed to encode intent prompt: {e}"))?;
    if tokens.is_empty() {
        return Err("intent prompt encoded to zero tokens".to_string());
    }
    tokens.truncate(max_tokens.max(1));
    let hidden = if let Some(pad) = batch_pad {
        // B=1，内核自行清零并按真实长度池化。短输入复用同一缓冲，长输入
        // 自动扩到实际长度，pad 不改变上方截断规则，也不参与池化。
        engine
            .model
            .forward_seq_batch_mean_hidden(
                &mut engine.classify_state,
                std::slice::from_ref(&tokens),
                Some(pad),
            )
            .map_err(|e| format!("intent batch mean-hidden failed: {e}"))?
            .pop()
            .ok_or("intent batch mean-hidden returned no features")?
    } else {
        engine
            .model
            .reset_state_of(&engine.classify_state)
            .map_err(|e| format!("intent state reset failed: {e}"))?;
        engine
            .model
            .forward_seq_mean_hidden(&mut engine.classify_state, &tokens)
            .map_err(|e| format!("intent mean-hidden failed: {e}"))?
    };
    Ok(MeanHidden {
        hidden,
        tokens: tokens.len(),
    })
}

/// 按模型规模动态核减生成槽位数：RWKV state 显存随模型规模线性放大，
/// 大模型少开槽位避免 OOM。int8 下参数量≈文件字节数：
/// ≤6GB（3B 级）→ 16 槽；≤11GB（7B 级）→ 8 槽；更大（13B 级）→ **2 槽**。
///
/// 13B 级此前给 4 槽，22GB 卡上批量 prefill/decode 缓冲会把空闲吃到 6–15%，
/// 推理报 `CUDA_ERROR_ILLEGAL_ADDRESS(700)`（2026-12-01 实测；独立进程
/// `generate` 单槽正常）。可用 `AI00X_RWKV_SLOTS` 覆盖（1..=16）现场调。
fn slot_count_for_model(model_path: &Path) -> usize {
    let size_gb = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0) as f64
        / (1024.0 * 1024.0 * 1024.0);
    let base = if size_gb <= 0.0 || size_gb < 6.0 {
        MAX_SLOTS
    } else if size_gb < 11.0 {
        8
    } else {
        2
    };
    let slots = std::env::var("AI00X_RWKV_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(base);
    slots.clamp(1, MAX_SLOTS)
}

/// 加载模型并创建批量解码状态 + 单序列 prefill 状态。
fn load_engine(model_path: &str, vocab_path: &str) -> Result<PoolEngine, String> {
    log::info!("[rwkv] loading model: {}", model_path);
    let bundle: Bundle = ModelBuilder::new(model_path)
        .build()
        .map_err(|e| format!("failed to load model '{}': {}", model_path, e))?;
    let Bundle { mut model, state } = bundle;

    let slot_count = slot_count_for_model(Path::new(model_path));
    let decode_state = model
        .create_batch_state(slot_count)
        .map_err(|e| format!("failed to create batch decode state: {}", e))?;
    let mut prefill_state = model
        .create_state()
        .map_err(|e| format!("failed to create prefill state: {}", e))?;
    let hist_buf = model
        .alloc_u32(HIST_STRIDE * slot_count)
        .map_err(|e| format!("failed to alloc hist buf: {}", e))?;
    model
        .write_u32(hist_buf, &vec![0u32; HIST_STRIDE * slot_count])
        .map_err(|e| format!("failed to zero hist buf: {}", e))?;
    let use_batch_decode = model.supports_batch_decode();
    // 回落串行时把**原因**记一行：裸 bool 让事后无从判断是「模型是 fp16」还是「后端缺算子」。
    if let Some(reason) = model.batch_decode_blocker() {
        log::info!(
            "[rwkv] batch decode unavailable, falling back to per-slot serial: {}",
            reason
        );
    }
    // 兜底路径（fp16 模型无 batch 层 kernel）才需要每槽单序列状态。
    let mut slot_states = Vec::new();
    if !use_batch_decode {
        for i in 0..slot_count {
            slot_states.push(
                model
                    .create_state()
                    .map_err(|e| format!("failed to create slot state {i}: {}", e))?,
            );
        }
    }

    let vocab = std::fs::read_to_string(vocab_path)
        .map_err(|e| format!("failed to read vocab '{}': {}", vocab_path, e))?;
    let tokenizer = Tokenizer::new(&vocab).map_err(|e| format!("failed to parse vocab: {}", e))?;
    // EOS 类特殊 token：词表里单 token 才收录（拆成多 token 的走 finalize 的
    // `strip_special_markers` 兜底）。词表不含该标记时保持旧行为。
    // token 0 是训练器词表的 `<EOD>`（vocab.json 从 1 开始，0 位为空字节），
    // 采样命中即文档结束；与 `examples/state_ab.rs` 的 EOS 口径保持一致。
    let mut eos_ids: Vec<u32> = vec![0];
    for marker in ["<|end|>", "<|endoftext|>"] {
        if let Ok(ids) = tokenizer.encode(marker.as_bytes()) {
            if ids.len() == 1 && !eos_ids.contains(&ids[0]) {
                eos_ids.push(ids[0]);
            }
        }
    }
    log::info!("[rwkv] eos token ids: {eos_ids:?}");

    let initial_state = model
        .state_back(&state)
        .map_err(|e| format!("failed to snapshot initial state: {}", e))?;
    // 将单序列零态灌入 batch 状态作起点（解码组每行起步状态）。
    model
        .reset_state_of(&decode_state)
        .map_err(|e| format!("failed to reset batch state: {}", e))?;

    let classify_state = model
        .create_state()
        .map_err(|e| format!("failed to create classify state: {}", e))?;

    // 预热 seq/prefill 的 int8 张量核：首个真实请求若是并发突发，NVRTC 首次编译
    // 会直接砸在关键路径上（实测首组 +0.5~1s）。用 64 token 哑前向把 r/k/v、
    // ffn key/value 的 IMMA 变体编好——显存只占 T=64 的 seq 缓冲（~30MB），
    // 不碰批量缓冲（那是 1.8GB 级，留给真实首组按需分配）。
    match model
        .forward_seq_with_state(&mut prefill_state, &vec![0u32; 64])
        .map(|_| ())
        .map_err(|e| e.to_string())
    {
        Ok(()) => {
            if let Err(e) = model.reset_state_of(&prefill_state) {
                log::warn!("[rwkv] prefill warmup reset failed: {e}");
            }
            log::info!("[rwkv] seq/prefill int8 内核预热完成（T=64）");
        }
        Err(e) => log::warn!("[rwkv] prefill warmup skipped: {e}"),
    }

    let info = model.info();
    log::info!(
        "[rwkv] model loaded: layers={} emb={} vocab={} slots={} batch_decode={}",
        info.num_layer,
        info.num_emb,
        info.num_vocab,
        slot_count,
        use_batch_decode
    );

    // 模式 state 默认从模型同目录 `states/` 发现；环境变量可覆盖（记录实际路径）。
    let states_dir = std::env::var_os("AI00_X_RWKV_STATES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(&model_path)
                .parent()
                .map(|p| p.join("states"))
                .unwrap_or_else(|| PathBuf::from("states"))
        });
    log::info!(
        "[rwkv] mode states dir: {} (exists={})",
        states_dir.display(),
        states_dir.is_dir()
    );

    Ok(PoolEngine {
        model,
        decode_state,
        hist_buf,
        prefill_state,
        use_batch_decode,
        chat_states: Vec::new(),
        slot_states,
        slot_count,
        tokenizer,
        eos_ids,
        initial_state,
        model_path: model_path.to_string(),
        vocab_path: vocab_path.to_string(),
        states_dir,
        vocab_sha256: None,
        model_sha256: None,
        mode_states: HashMap::new(),
        mode_state_stamps: HashMap::new(),
        mode_errors: HashMap::new(),
        session_states: HashMap::new(),
        session_order: VecDeque::new(),
        classify_state,
        batch_prefill_states: None,
    })
}

impl PoolEngine {
    /// 惰性计算部署端模型/词表指纹（首次模式请求才付 3GB 哈希成本）。
    fn ensure_deploy_hashes(&mut self) -> Result<(String, String), String> {
        if self.vocab_sha256.is_none() {
            self.vocab_sha256 = Some(
                rwkv_rsv::state_io::sha256_file(Path::new(&self.vocab_path))
                    .map_err(|e| format!("vocab sha256 failed: {e}"))?,
            );
        }
        if self.model_sha256.is_none() {
            self.model_sha256 = Some(
                rwkv_rsv::state_io::sha256_file(Path::new(&self.model_path))
                    .map_err(|e| format!("model sha256 failed: {e}"))?,
            );
        }
        Ok((
            self.vocab_sha256.clone().unwrap_or_default(),
            self.model_sha256.clone().unwrap_or_default(),
        ))
    }

    /// 装载并校验模式 state（按模式缓存；文件戳变化时重新装载或重试）。
    /// 缺文件属于可恢复状态：补回文件后下一次请求必须能装载成功。
    fn ensure_mode_state(
        &mut self,
        mode: StateMode,
    ) -> Result<std::sync::Arc<rwkv_rsv::state_io::ModeState>, String> {
        let path = self
            .states_dir
            .join(format!("{}.safetensors", mode.as_str()));
        let stamp = state_file_stamp(&path);
        if let Some(state) = self.mode_states.get(&mode) {
            if self.mode_state_stamps.get(&mode) == Some(&stamp) {
                return Ok(state.clone());
            }
            log::info!(
                "[rwkv] mode state file changed, reloading: {}",
                path.display()
            );
            self.mode_states.remove(&mode);
            self.mode_state_stamps.remove(&mode);
            if let Ok(mut map) = mode_state_shas().write() {
                map.remove(&mode);
            }
        }
        if let Some((error, cached_stamp)) = self.mode_errors.get(&mode) {
            if *cached_stamp == stamp {
                return Err(format!("state_mode_unavailable: {error}"));
            }
            self.mode_errors.remove(&mode);
        }
        let info = self.model.info();
        let dims = rwkv_rsv::state_io::ModelDims {
            n_layer: info.num_layer,
            n_embd: info.num_emb,
            n_head: info.num_head,
            head_size: info.head_size,
        };
        let (vocab_sha, model_sha) = self.ensure_deploy_hashes()?;
        let result =
            rwkv_rsv::state_io::load_mode_state(&path, mode.as_str(), dims, &vocab_sha, &model_sha);
        match result {
            Ok(loaded) => {
                if loaded.metadata.protocol_sha256 != expected_protocol_sha256(mode) {
                    let error = format!(
                        "state_mode_unavailable: protocol_sha256 mismatch: state={} expected={}",
                        loaded.metadata.protocol_sha256,
                        expected_protocol_sha256(mode)
                    );
                    log::warn!(
                        "[rwkv] mode state rejected: {} path={}",
                        error,
                        path.display()
                    );
                    self.mode_errors.insert(mode, (error.clone(), stamp));
                    return Err(error);
                }
                log::info!(
                    "[rwkv] mode state loaded: {} path={} sha256={} layers={}",
                    loaded.metadata.mode,
                    path.display(),
                    loaded.sha256,
                    loaded.metadata.n_layer
                );
                if let Ok(mut map) = mode_state_shas().write() {
                    map.insert(mode, loaded.sha256.clone());
                }
                let arc = std::sync::Arc::new(loaded);
                self.mode_states.insert(mode, arc.clone());
                self.mode_state_stamps.insert(mode, stamp);
                self.mode_errors.remove(&mode);
                Ok(arc)
            }
            Err(error) => {
                let message = format!("{}: {error}", path.display());
                log::error!("[rwkv] mode state load failed: {message}");
                self.mode_errors.insert(mode, (message.clone(), stamp));
                Err(format!("state_mode_unavailable: {message}"))
            }
        }
    }
}

/// 组装任务：prompt 清洗/编码、会话状态恢复（含前缀去重）、惩罚历史初始化。
/// 状态本身不在此灌入（prefill 串行，起步态在 `prefill_step` 首块时装入）。
fn prepare_task(
    params: InferenceTaskParams,
    engine: &mut PoolEngine,
    seed: u32,
) -> Result<InferenceTask, String> {
    let prompt = if params.is_vrm {
        // VRM mode: only standardize line breaks, do NOT trim trailing newlines.
        // Trimming breaks prompt format alignment with training data.
        params.prompt.replace("\r\n", "\n").replace('\r', "\n")
    } else if params.prompt.contains("User:")
        || params.prompt.contains("Assistant:")
        || params.prompt.contains("System:")
        || params.prompt.contains("# User")
        || params.prompt.contains("# Assistant")
        || params.prompt.contains("# System")
    {
        sanitize_rwkv_prompt_preserve_roles(&params.prompt)
    } else {
        let content = sanitize_rwkv_content(&params.prompt);
        format!("User: {}\n\nAssistant: ", content)
    };

    let prompt_tokens = engine
        .tokenizer
        .encode(prompt.as_bytes())
        .map_err(|e| e.to_string())?;
    // 模式 state 在缓存查找前装载：缓存隔离标识必须绑定**实际装载的**指纹，
    // 同 mode 换 checkpoint 后旧缓存不得命中。
    let (state_mode, mode_snapshot, isolation) = match params.state_mode {
        Some(mode) if mode.has_file() => {
            let loaded = engine.ensure_mode_state(mode)?;
            let isolation = format!("mode:{}:{}", mode.as_str(), loaded.sha256);
            (Some(mode), Some(loaded), isolation)
        }
        Some(mode) => (Some(mode), None, format!("zero:{}", engine.model_path)),
        None => (None, None, format!("zero:{}", engine.model_path)),
    };
    let mut input_tokens = prompt_tokens.clone();
    let mut base_tokens: Vec<u32> = Vec::new();
    let mut resume_state: Option<Vec<f32>> = None;
    let mut cached_tokens = 0usize;

    // 会话缓存只做**前缀延长**复用：RWKV 的 RNN 状态不可回退，prompt 一旦与
    // 缓存分叉就只能整段重算（拿旧状态喂分叉后的后缀会输出错乱，2026-11 的
    // "双重喂入"事故即此）。旧实现按 `# User` 边界猜跳过位，风险高；这里改为
    // 严格前缀判定（cache_extension）。
    //
    // 查找**不按 key 过滤**：缓存是内容寻址的——任何一条缓存只要 token 前缀
    // 匹配就能用，取匹配最长者。真实工人每轮的 system 快照带时间戳，按
    // system 哈希出的 key 每轮都不同（实测 2026-11-23 整个任务零命中），
    // 内容寻址彻底绕开 key 稳定性问题。
    if params.session_id.is_some() {
        log::debug!(
            "[rwkv] session cache lookup: {} entries, prompt {} tokens",
            engine.session_states.len(),
            prompt_tokens.len()
        );
        let mut best: Option<(usize, Vec<u32>, Vec<f32>)> = None;
        for (_key, (cached_toks, cached_state, cached_isolation)) in engine.session_states.iter() {
            if cached_isolation != &isolation {
                continue;
            }
            let Some(skip) =
                ai00_x_core::util::prompt_cache::cache_extension(&prompt_tokens, cached_toks)
            else {
                continue;
            };
            if best.as_ref().map(|(b, _, _)| skip > *b).unwrap_or(true) {
                best = Some((skip, cached_toks.clone(), cached_state.clone()));
            }
        }
        if let Some((skip, cached_prefix, cached_state)) = best {
            log::info!(
                "[rwkv] session cache hit: reuse {skip} of {} tokens, prefill {}",
                prompt_tokens.len(),
                prompt_tokens.len() - skip
            );
            base_tokens = cached_prefix;
            input_tokens = prompt_tokens[skip..].to_vec();
            resume_state = Some(cached_state);
            cached_tokens = skip;
        }
    }

    if input_tokens.is_empty() {
        input_tokens = vec![0u32];
    }

    // 惩罚历史：model_text 编码（对齐 ai00-server NucleusSampler 的预热语义；
    // 不含 prompt 本身），生成 token 随后逐个追加。
    let mut hist: Vec<u32> = if params.model_text.is_empty() {
        Vec::new()
    } else {
        engine
            .tokenizer
            .encode(params.model_text.as_bytes())
            .unwrap_or_default()
    };
    if hist.len() > HIST_STRIDE {
        let drop = hist.len() - HIST_STRIDE;
        hist.drain(..drop);
    }

    let chat = state_mode == Some(StateMode::Chat);
    let sampling = chat_sampling();
    Ok(InferenceTask {
        prompt_tokens,
        input_tokens,
        base_tokens,
        prefill_cursor: 0,
        prefill_logits: None,
        resume_state,
        cached_tokens,
        session_id: params.session_id,
        max_tokens: if params.max_tokens == 0 {
            1
        } else {
            params.max_tokens
        },
        // 本地一律低温：chat 与非 chat（工具规划/摘要/浏览器代理）都给 0.3。
        // 之前非 chat 用 1.0，对 JSON 和摘要太散；工具轮的确定性仍由 top_k=1 贪心保证。
        temperature: if chat {
            sampling.temperature.clamp(0.01, 2.0)
        } else {
            0.3
        },
        top_p: if chat {
            sampling.top_p.clamp(0.01, 1.0)
        } else {
            params.top_p.clamp(0.0, 1.0)
        },
        // top_k=0（调用方未指定）→ 50：CUDA 采样 kernel 快速路径上限 MAXK=50，
        // >50 会落入「逐候选全词表归约」的兜底慢路径。实测（64 token，同机）：
        // top_k 1/8/32/50 均约 29-31ms/token，top_k=128 涨到 ~70ms/token——
        // 本地工具轮此前按 128 走，每轮白付 2-4s。与 rwkv_engine_adapter 口径一致。
        // （top_p<1 时改走 top_k=0 的 top-p 候选路径实测同样 ~30ms/token，无额外收益，故不特判。）
        top_k: if chat {
            sampling.top_k.clamp(1, 50)
        } else if params.top_k == 0 {
            50
        } else {
            params.top_k
        },
        presence_penalty: if chat { 1.5 } else { params.presence_penalty },
        frequency_penalty: if chat {
            sampling.frequency_penalty.clamp(0.0, 2.0)
        } else {
            params.frequency_penalty
        },
        penalty_decay: if chat {
            0.99
        } else if params.penalty_decay == 0.0 {
            0.99654026
        } else {
            params.penalty_decay
        },
        stop: params.stop,
        is_streaming: params.is_streaming,
        tx: params.tx,
        acc_ids: Vec::new(),
        hist,
        feed_token: 0,
        seed,
        stop_buffer: String::new(),
        last_decoded_len: 0,
        steps_done: 0,
        ended_by_stop: false,
        hit_stop: None,
        json_stop: !chat
            && state_mode.is_some()
            && !state_mode_fence_stop()
            && state_mode_json_stop(),
        fence_stop: !chat && state_mode.is_some() && state_mode_fence_stop(),
        json_stop_range: None,
        finish_pending: false,
        state_mode,
        mode_snapshot,
        isolation,
        queued_at: params.queued_at,
        cancel_epoch: params.cancel_epoch,
    })
}

/// 会话状态缓存上限：每个条目是一份完整 RNN 状态（3B 实测 ~12MB/行，
/// host 内存副本；7B 约翻倍）。网关按「回合指纹」使用缓存，key 数量会比聊天
/// 场景多，必须限量但不必抠太小——agent 工作流里 4 路 compose 并行 + 工具轮
/// 会同时需要多个前缀，4 条容易互相淘汰。8 条在 3B 上只多占 ~50MB host 内存。
/// 超额按插入顺序淘汰（近似 LRU；命中不重排，够用且实现简单）。
const SESSION_STATE_CAP: usize = 8;

/// 缓存前缀相对 prompt 末尾的回退 token 数（BPE 边界失配防护，见 prefill_step）。
/// 8 足以覆盖 `{"name": "` 与回放渲染 `{"name":"` 的 token 化差异。
const SESSION_CACHE_BACKTRACK: usize = 8;

/// 未缓存后缀超过该长度才刷新会话缓存（见 `prefill_step`）。
///
/// 刷新缓存要「回退快照」：head 前向到 len-8 + `state_back` + tail 前向，
/// 两次前向 ~240ms；而短后缀（≤128 token）直接一次前向就够（~150ms）。
/// 不刷新只是让下一轮多喂这一小段（缓存前缀仍是严格前缀，命中不受影响），
/// 后缀随回合累积超过门限后的一次刷新把差值补回。
const SESSION_CACHE_REFRESH_MIN: usize = 128;

/// 写入会话缓存并做容量淘汰。
///
/// 每条缓存用「来源 key + 自增序号」作 HashMap 键：查找是内容寻址的（遍历
/// 所有条目按前缀匹配），键只用于淘汰顺序，不参与命中判断；这样多个工人/
/// 连续回合的缓存互不覆盖。
fn cache_session_state(
    engine: &mut PoolEngine,
    sid: String,
    tokens: Vec<u32>,
    state: Vec<f32>,
    isolation: String,
) {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let key = format!("{sid}#{}", SEQ.fetch_add(1, Ordering::Relaxed));
    engine
        .session_states
        .insert(key.clone(), (tokens, state, isolation));
    engine.session_order.retain(|k| k != &key);
    engine.session_order.push_back(key);
    while engine.session_order.len() > SESSION_STATE_CAP {
        if let Some(old) = engine.session_order.pop_front() {
            engine.session_states.remove(&old);
        }
    }
}

/// prefill 推进一步（一块）。返回 true 表示 prefill 已完成（末块 logits 存入任务）。
/// 首块前把起步状态（会话缓存态 / 零初始态）装入 `prefill_state`。
fn prefill_step(task: &mut InferenceTask, engine: &mut PoolEngine) -> Result<bool, String> {
    let t_step = std::time::Instant::now();
    if task.prefill_cursor == 0 {
        // 起步态优先级：会话快照 > 模式 state > 零态。
        // 只有「初始态」（模式/零态）需要复位 v_first 快照标志；会话快照保留
        // 快照语义（v_first 属于上一 token，续写必须沿用）。
        let resume = task.resume_state.take();
        let data = match (resume.as_deref(), &task.mode_snapshot) {
            (Some(cached), _) => cached,
            (None, Some(snapshot)) => snapshot.flat.as_slice(),
            (None, None) if task.state_mode.is_some_and(|mode| mode.has_file()) => {
                return Err("state_mode_unavailable: missing queued state".to_string());
            }
            (None, None) => engine.initial_state.as_slice(),
        };
        engine
            .model
            .state_load(&engine.prefill_state, data)
            .map_err(|e| format!("failed to load prefill state: {}", e))?;
        if resume.is_none() {
            engine.prefill_state.reset_v_first_flag();
        }
        log::debug!(
            "[rwkv] prof prefill state_load {}ms (input={})",
            t_step.elapsed().as_millis(),
            task.input_tokens.len()
        );
    }
    // 与 state_ab 的单序列采样契约一致，最后一个提示 token 留给解码首步。
    let end = (task.prefill_cursor + PREFILL_CHUNK).min(task.input_tokens.len());
    let chunk = task.input_tokens[task.prefill_cursor..end].to_vec();
    if end == task.input_tokens.len() && single_turn_chat(task) {
        let (&last, prefix) = chunk.split_last().ok_or("empty chat prompt")?;
        if !prefix.is_empty() {
            engine
                .model
                .advance_seq_with_state(&mut engine.prefill_state, prefix)
                .map_err(|e| format!("chat prefill failed: {e}"))?;
        }
        task.feed_token = last;
        task.prefill_cursor = end;
        return Ok(true);
    }

    // 末块 + 有会话：缓存前缀要**回退几个 token**。
    //
    // prompt 的末尾与"下一轮 prompt"的分叉点就在这里：BPE 在文本末尾的
    // 编码与"后面还有字"时可能不同（实测 `Assistant: ` 末尾空格单独编码 vs
    // 与首个生成字符合并），缓存整段 prompt 会让下一轮恰好在最后 1–2 个
    // token 失配。因此末块先喂 head 并快照（tokens = prompt 去掉末尾 K 个），
    // 再喂 tail 拿 logits——下一轮只 prefill K + 增量，稳定命中。
    if end == task.input_tokens.len() {
        if let Some(sid) = task.session_id.clone() {
            // 短后缀不刷新缓存（见 `SESSION_CACHE_REFRESH_MIN`）：省掉 head 前向
            // 与 state_back，直接走下面的一次前向。
            if task.input_tokens.len() > SESSION_CACHE_REFRESH_MIN {
                let back = SESSION_CACHE_BACKTRACK.min(chunk.len().saturating_sub(1));
                if back > 0 {
                    let (head, tail) = chunk.split_at(chunk.len() - back);
                    let t_head = std::time::Instant::now();
                    if !head.is_empty() {
                        engine
                            .model
                            .advance_seq_with_state(&mut engine.prefill_state, head)
                            .map_err(|e| format!("prefill failed: {}", e))?;
                    }
                    log::debug!(
                        "[rwkv] prof prefill head {}ms (T={})",
                        t_head.elapsed().as_millis(),
                        head.len()
                    );
                    if let Ok(st) = engine.model.state_back(&engine.prefill_state) {
                        let keep = task.input_tokens.len() - back;
                        let mut tokens = task.base_tokens.clone();
                        tokens.extend_from_slice(&task.input_tokens[..keep]);
                        let isolation = task.isolation.clone();
                        cache_session_state(engine, sid, tokens, st, isolation);
                    }
                    let logits = engine
                        .model
                        .forward_seq_with_state(&mut engine.prefill_state, tail)
                        .map_err(|e| format!("prefill failed: {}", e))?;
                    log::debug!(
                        "[rwkv] prof prefill tail {}ms (T={})",
                        t_head.elapsed().as_millis(),
                        tail.len()
                    );
                    task.prefill_cursor = end;
                    task.prefill_logits = Some(logits);
                    return Ok(true);
                }
            }
        }
    }

    if end < task.input_tokens.len() {
        engine
            .model
            .advance_seq_with_state(&mut engine.prefill_state, &chunk)
            .map_err(|e| format!("prefill failed: {e}"))?;
        task.prefill_cursor = end;
        return Ok(false);
    }
    let t_fwd = std::time::Instant::now();
    let logits = engine
        .model
        .forward_seq_with_state(&mut engine.prefill_state, &chunk)
        .map_err(|e| format!("prefill failed: {}", e))?;
    log::debug!(
        "[rwkv] prof prefill fwd {}ms (T={}, total_step={}ms)",
        t_fwd.elapsed().as_millis(),
        chunk.len(),
        t_step.elapsed().as_millis()
    );
    task.prefill_cursor = end;
    task.prefill_logits = Some(logits);
    Ok(true)
}

/// 串行 prefill 一步（队首任务一块，其余任务的解码不受阻塞）；完成即转入解码组。
fn serial_prefill_step(
    queue: &mut VecDeque<InferenceTask>,
    engine: &mut PoolEngine,
    tasks: &mut [Option<InferenceTask>],
    chats: &mut Vec<InferenceTask>,
) {
    let Some(task) = queue.front_mut() else {
        return;
    };
    match prefill_step(task, engine) {
        Ok(true) => {
            // 观测：prefill 完成（含排队等待）——本地工具轮的主要延迟来源
            log::debug!(
                "[rwkv] prefill done: prompt={} tok input={} tok in {:.2}s",
                task.prompt_tokens.len(),
                task.input_tokens.len(),
                task.queued_at.elapsed().as_secs_f64()
            );
            // 队首 prefill 完成 → 转入解码组（活跃数 ≤ slot_count 保证有空行）
            let mut task = queue.pop_front().expect("队首存在");
            if single_turn_chat(&task) {
                if engine.chat_states.len() == chats.len() {
                    match engine.model.create_state() {
                        Ok(state) => engine.chat_states.push(state),
                        Err(error) => {
                            let _ = task.tx.send(InferenceEvent::Error(error.to_string()));
                            return;
                        }
                    }
                }
                std::mem::swap(
                    &mut engine.prefill_state,
                    &mut engine.chat_states[chats.len()],
                );
                chats.push(task);
                return;
            }
            let row = tasks
                .iter()
                .position(|s| s.is_none())
                .expect("活跃数 ≤ slot_count 保证有空行");
            match join_decode_group(&mut task, engine, row) {
                Ok(true) => tasks[row] = Some(task),
                // 首 token 即结束（stop / max_tokens=1）：已在 join 内收尾
                Ok(false) => {}
                Err(e) => {
                    log::error!("[rwkv] join decode group failed: {}", e);
                    let _ = task.tx.send(InferenceEvent::Error(e));
                }
            }
        }
        Ok(false) => {}
        Err(e) => {
            let task = queue.pop_front().expect("队首存在");
            log::error!("[rwkv] prefill error: {}", e);
            let _ = task.tx.send(InferenceEvent::Error(e));
        }
    }
}

// 不改会话缓存、工作台和工具调用的解码。调试时可按进程回到原批量内核。
fn single_turn_chat(task: &InferenceTask) -> bool {
    static SINGLE: OnceLock<bool> = OnceLock::new();
    task.state_mode == Some(StateMode::Chat)
        && task.session_id.is_none()
        && *SINGLE
            .get_or_init(|| std::env::var("AI00_X_RWKV_CHAT_DECODE").as_deref() != Ok("batch"))
}

fn remove_chat(
    chats: &mut Vec<InferenceTask>,
    engine: &mut PoolEngine,
    row: usize,
) -> InferenceTask {
    engine.chat_states.swap(row, chats.len() - 1);
    chats.swap_remove(row)
}

/// 单轮 chat 每次调度只推进一步，取消、其他解码和 JEV 仍可交错处理。
fn decode_chats(chats: &mut Vec<InferenceTask>, engine: &mut PoolEngine) {
    for row in (0..chats.len()).rev() {
        let task = &mut chats[row];
        let logits = match engine
            .model
            .forward_with_state(&mut engine.chat_states[row], &[task.feed_token])
        {
            Ok(logits) => logits,
            Err(error) => {
                let failed = remove_chat(chats, engine, row);
                let _ = failed.tx.send(InferenceEvent::Error(error.to_string()));
                continue;
            }
        };
        let id = sample_token(
            &logits,
            task.temperature,
            task.top_p,
            task.top_k,
            &task.hist,
            task.presence_penalty,
            task.frequency_penalty,
            task.penalty_decay,
            task.seed,
        );
        if !engine.eos_ids.contains(&id) {
            task.acc_ids.push(id);
            task.feed_token = id;
            task.seed = task.seed.wrapping_add(1);
            task.steps_done += 1;
            if task.hist.len() >= HIST_STRIDE {
                task.hist.drain(..HIST_STRIDE / 4);
            }
            task.hist.push(id);
            post_sample(engine, task);
            if !task.finish_pending {
                continue;
            }
        }
        // 无 session 的单轮请求不会将生成后的状态写入缓存。
        let mut done = remove_chat(chats, engine, row);
        finalize_task(&mut done, engine, None);
    }
}

/// 从队列挑 cache-miss 任务组批（≥2 行才值得，且批宽 ≤ slot_count）。
///
/// 只收「零起点、至少 2 个 token、无缓存命中」的任务：
/// · 缓存命中任务的后缀通常很短，走串行 `prefill_step`（且其起步态是恢复态，
///   批量路径没有对应入口）；
/// · 1-token 的任务没有可喂块（末 token 要留给解码组首步）；
/// · 已串行推进过的任务（`prefill_cursor > 0`）状态在 `prefill_state` 里，不并批。
fn form_batch_prefill(
    queue: &mut VecDeque<InferenceTask>,
    engine: &mut PoolEngine,
) -> Option<BatchPrefillGroup> {
    if !engine.use_batch_decode {
        return None;
    }
    let width = batch_prefill_width().min(engine.slot_count);
    if width < 2 {
        return None;
    }
    // 带模式 state 的任务不复用批量 prefill：批量路径以「零态起步」建组，
    // 与模式初始态语义冲突（首版显式排除，见计划 §6.1）。
    let cand_lens: Vec<usize> = queue
        .iter()
        .filter(|t| {
            t.resume_state.is_none()
                && t.prefill_cursor == 0
                && t.input_tokens.len() > 1
                && t.state_mode.map(|m| !m.has_file()).unwrap_or(true)
        })
        .map(|t| t.input_tokens.len())
        .collect();
    if cand_lens.len() < 2 {
        return None;
    }
    // 按长度分带（见 `BATCH_LENGTH_SPREAD`）：以每个候选长度作锚，统计
    // [锚/SPREAD, 锚×SPREAD] 内的成员数，取成员最多（并列取较短锚，优先放行
    // 工具轮这类短请求）的带；只并批带内任务，带外的走串行。
    // `AI00X_BATCH_SPREAD=0` = 不分带（全体候选一条带，旧行为，供 A/B）。
    let spread = batch_length_spread();
    let (band_count, band_lo, band_hi) = match spread {
        0 => (cand_lens.len(), 0, usize::MAX),
        _ => {
            let (count, anchor) = cand_lens
                .iter()
                .map(|&a| {
                    let lo = a / spread;
                    (
                        cand_lens
                            .iter()
                            .filter(|&&l| l >= lo && l <= a * spread)
                            .count(),
                        a,
                    )
                })
                .min_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)))?;
            (count, anchor / spread, anchor * spread)
        }
    };
    if band_count < 2 {
        return None;
    }
    // 带内最长仍是短 prompt 时并批不划算（见 `BATCH_PREFILL_MIN_TOKENS`）。
    let band_max = cand_lens
        .iter()
        .copied()
        .filter(|&l| l >= band_lo && l <= band_hi)
        .max()
        .unwrap_or(0);
    if band_max < BATCH_PREFILL_MIN_TOKENS {
        return None;
    }
    let mut chosen: Vec<InferenceTask> = Vec::with_capacity(width.min(band_count));
    let mut rest: VecDeque<InferenceTask> = VecDeque::with_capacity(queue.len());
    for t in queue.drain(..) {
        let in_band = t.input_tokens.len() >= band_lo && t.input_tokens.len() <= band_hi;
        if chosen.len() < width
            && in_band
            && t.resume_state.is_none()
            && t.prefill_cursor == 0
            && t.input_tokens.len() > 1
            && t.state_mode.map(|m| !m.has_file()).unwrap_or(true)
        {
            chosen.push(t);
        } else {
            rest.push_back(t);
        }
    }
    *queue = rest;
    let n = chosen.len();
    let tasks: Vec<BatchPrefillTask> = chosen
        .into_iter()
        .map(|task| {
            // 会话缓存快照点：与串行路径同口径「prompt 末尾回退 K 个 token」。
            // 批量路径从整个输入的尾部回退（串行只从末块回退），最多早缓存几个
            // token——仍然是下一轮 prompt 的严格前缀，不影响命中。
            let to_feed = task.input_tokens.len() - 1;
            let back = SESSION_CACHE_BACKTRACK.min(to_feed);
            let cache_point = if task.session_id.is_some() && to_feed > back {
                Some(to_feed - back)
            } else {
                None
            };
            BatchPrefillTask {
                task,
                cursor: 0,
                cache_point,
            }
        })
        .collect();

    // 宽度变化时重建状态池；每次组批前清零（行 = 零态起步）。
    // 失败时把任务原样放回队首（FIFO 近似：它们是最早的 cache-miss 任务），
    // 绝不能吞掉任务——那会让调用方永远等不到 Done/Error。
    let restore = |queue: &mut VecDeque<InferenceTask>, tasks: Vec<BatchPrefillTask>| {
        for bt in tasks.into_iter().rev() {
            queue.push_front(bt.task);
        }
    };
    let need_new = engine
        .batch_prefill_states
        .as_ref()
        .is_none_or(|(w, _, _)| *w != n);
    if need_new {
        engine.batch_prefill_states = None;
        match (
            engine.model.create_batch_state(n),
            engine.model.create_batch_state(n),
        ) {
            (Ok(s), Ok(p)) => engine.batch_prefill_states = Some((n, s, p)),
            (r, _) => {
                if let Err(e) = r {
                    log::warn!("[rwkv] batch prefill state alloc failed: {e}");
                }
                restore(queue, tasks);
                return None;
            }
        }
    }
    let Some((_, state, _)) = engine.batch_prefill_states.as_ref() else {
        restore(queue, tasks);
        return None;
    };
    if let Err(e) = engine.model.reset_state_of(state) {
        log::warn!("[rwkv] batch prefill state reset failed: {e}");
        restore(queue, tasks);
        return None;
    }
    Some(BatchPrefillGroup {
        tasks,
        parked: vec![false; n],
        started_at: std::time::Instant::now(),
    })
}

/// 批量 prefill 推进一步（一轮）。返回 true = 所有行都已喂完（等待入组）。
///
/// 每轮对每行喂 ≤ `PREFILL_CHUNK` 个 token；喂到缓存快照点的行先把状态下载
/// 进会话缓存，喂完（`cursor == len-1`）的行把终态设备内拷到暂存态后停喂——
/// 之后该行只喂占位 token，不会污染真状态。
fn batch_prefill_step(
    group: &mut BatchPrefillGroup,
    engine: &mut PoolEngine,
) -> Result<bool, String> {
    let width = group.tasks.len();
    // ① 缓存快照 + 终态暂存（状态与游标一致：都在上一轮 forward 之后）
    let mut snapshots: Vec<(usize, usize, Vec<f32>)> = Vec::new();
    {
        let PoolEngine {
            model,
            batch_prefill_states,
            ..
        } = engine;
        let (w, state, parked_state) = batch_prefill_states
            .as_mut()
            .ok_or_else(|| "batch prefill: 状态池缺失".to_string())?;
        if *w != width {
            return Err(format!("batch prefill: 状态宽度 {w} != 任务数 {width}"));
        }
        for i in 0..width {
            let bt = &mut group.tasks[i];
            let to_feed = bt.task.input_tokens.len() - 1;
            if let Some(point) = bt.cache_point {
                if bt.cursor == point {
                    let row = model
                        .state_slot_back(state, i)
                        .map_err(|e| format!("batch prefill snapshot: {e}"))?;
                    snapshots.push((i, point, row));
                    bt.cache_point = None;
                }
            }
            if !group.parked[i] && bt.cursor >= to_feed {
                model
                    .state_rows_copy(parked_state, state, i, i, 1)
                    .map_err(|e| format!("batch prefill park row {i}: {e}"))?;
                group.parked[i] = true;
            }
        }
    }
    // ② 快照入会话缓存（借用块之外，避免与状态池借用冲突）
    for (i, point, st) in snapshots {
        let bt = &mut group.tasks[i];
        if let Some(sid) = bt.task.session_id.clone() {
            let mut tokens = bt.task.base_tokens.clone();
            tokens.extend_from_slice(&bt.task.input_tokens[..point]);
            let isolation = bt.task.isolation.clone();
            cache_session_state(engine, sid, tokens, st, isolation);
        }
    }
    // ③ 组本轮块（停喂行给 1 个占位 token——`forward_seq_batch_chunk` 要求非空）
    let mut batch: Vec<Vec<u32>> = Vec::with_capacity(width);
    let mut any = false;
    for i in 0..width {
        let bt = &mut group.tasks[i];
        if group.parked[i] {
            batch.push(vec![0]);
            continue;
        }
        let to_feed = bt.task.input_tokens.len() - 1;
        let mut take = PREFILL_CHUNK.min(to_feed - bt.cursor);
        if let Some(point) = bt.cache_point {
            if bt.cursor < point {
                take = take.min(point - bt.cursor);
            }
        }
        if take == 0 {
            return Err(format!(
                "batch prefill: 行 {i} 无块可喂（游标 {}）",
                bt.cursor
            ));
        }
        batch.push(bt.task.input_tokens[bt.cursor..bt.cursor + take].to_vec());
        bt.cursor += take;
        any = true;
    }
    if !any {
        return Ok(true);
    }
    {
        let PoolEngine {
            model,
            batch_prefill_states,
            ..
        } = engine;
        let (_, state, _) = batch_prefill_states
            .as_mut()
            .ok_or_else(|| "batch prefill: 状态池缺失".to_string())?;
        model
            .forward_seq_batch_chunk(state, &batch, PREFILL_CHUNK)
            .map_err(|e| format!("batch prefill forward: {e}"))?;
    }
    Ok(false)
}

/// 批量 prefill 完成 → 行状态灌入解码组 dense 前缀的尾部。
///
/// 与串行 `join_decode_group` 的差异：首 token 不在主机采样，而是把**最后一个
/// prompt token** 留给解码组首步（`decode_step` 的批量采样核），状态消费序列
/// 与串行完全一致（prompt 全喂完，再逐个生成 token），只差一次批量采样的延迟。
fn join_batch_prefill(
    group: BatchPrefillGroup,
    engine: &mut PoolEngine,
    tasks: &mut [Option<InferenceTask>],
) {
    let width = group.tasks.len();
    let base = tasks.iter().take_while(|s| s.is_some()).count();
    if base + width > tasks.len() {
        let e = format!(
            "batch prefill join: 空闲行不足 {base}+{width} > {}",
            tasks.len()
        );
        for bt in group.tasks {
            let _ = bt.task.tx.send(InferenceEvent::Error(e.clone()));
        }
        return;
    }
    let mut next_row = base;
    for (k, bt) in group.tasks.into_iter().enumerate() {
        let copy: Result<(), String> = {
            let PoolEngine {
                model,
                decode_state,
                batch_prefill_states,
                ..
            } = engine;
            match batch_prefill_states.as_ref() {
                Some((_, state, parked_state)) => {
                    let src = if group.parked[k] { parked_state } else { state };
                    model
                        .state_rows_copy(decode_state, src, k, next_row, 1)
                        .map_err(|e| e.to_string())
                }
                None => Err("batch prefill join: 状态池缺失".to_string()),
            }
        };
        if let Err(e) = copy {
            log::error!("[rwkv] batch prefill join row {k}: {e}");
            let _ = bt.task.tx.send(InferenceEvent::Error(e));
            continue;
        }
        let mut task = bt.task;
        // 末 token 留给解码组首步：采样首 token 的同时推进状态。
        task.feed_token = *task.input_tokens.last().expect("组批保证非空");
        task.steps_done = 0;
        task.prefill_cursor = task.input_tokens.len();
        if let Err(e) = upload_hist_row(engine, next_row, &task) {
            let _ = task.tx.send(InferenceEvent::Error(e));
            continue;
        }
        tasks[next_row] = Some(task);
        next_row += 1;
    }
}

/// prefill 完成 → 主机采样首 token 并转入解码组（状态从 `prefill_state` 迁到
/// `row` 行）。返回 false 表示首 token 即命中结束条件（任务已收尾，不再入组）。
fn join_decode_group(
    task: &mut InferenceTask,
    engine: &mut PoolEngine,
    row: usize,
) -> Result<bool, String> {
    let logits = task
        .prefill_logits
        .take()
        .ok_or_else(|| "prefill 未产出 logits".to_string())?;
    let id = sample_token(
        &logits,
        task.temperature,
        task.top_p,
        task.top_k,
        &task.hist,
        task.presence_penalty,
        task.frequency_penalty,
        task.penalty_decay,
        task.seed,
    );
    task.acc_ids.push(id);
    task.steps_done = 1;
    task.feed_token = id;
    task.seed = task.seed.wrapping_add(1);
    task.hist.push(id);
    post_sample(engine, task);

    if task.finish_pending {
        // 首 token 即结束：状态尚在 prefill_state，补喂末 token 后直接收尾
        engine
            .model
            .forward_with_state(&mut engine.prefill_state, &[id])
            .map_err(|e| format!("final sync forward failed: {}", e))?;
        finalize_task(task, engine, None);
        return Ok(false);
    }

    // 转入解码组：状态迁入 row 行（兜底路径直接换 State，批量路径设备内拷贝）
    if engine.use_batch_decode {
        // 全程设备内拷贝（替代 state_back + state_slot_load 的 2×21.6MB PCIe 往返，
        // rwkv-rsv `examples/app_path_probe` 实测 35ms → ~1ms/请求）。
        engine
            .model
            .state_slot_from_state(&engine.decode_state, row, &engine.prefill_state)
            .map_err(|e| format!("state_slot_from_state failed: {}", e))?;
    } else {
        std::mem::swap(&mut engine.prefill_state, &mut engine.slot_states[row]);
    }
    upload_hist_row(engine, row, task)?;
    Ok(true)
}

/// 解码组推进一步：一次批量前向 + GPU 采样（权重读一份算 n_active 份），
/// 然后逐任务后处理。`tasks` 为活跃任务的密集前缀（索引 = batch 行）。
fn decode_step(tasks: &mut [Option<InferenceTask>], engine: &mut PoolEngine) -> Result<(), String> {
    let n = tasks.len();
    if n == 0 {
        return Ok(());
    }
    let sampled: Vec<u32> = if engine.use_batch_decode {
        let mut toks: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut hist_len: Vec<u32> = Vec::with_capacity(n);
        let mut sp: Vec<SamplerParams> = Vec::with_capacity(n);
        for slot in tasks.iter() {
            let t = slot.as_ref().ok_or("decode_step: 活跃前缀存在空洞")?;
            toks.push(vec![t.feed_token]);
            hist_len.push(t.hist.len() as u32);
            sp.push(SamplerParams {
                temperature: t.temperature,
                top_k: t.top_k as u32,
                top_p: t.top_p,
                seed: t.seed,
                repetition_penalty: 1.0,
                frequency_penalty: t.frequency_penalty,
                presence_penalty: t.presence_penalty,
                penalty_decay: t.penalty_decay,
            });
        }
        engine
            .model
            .batch_step_sample(
                &mut engine.decode_state,
                &toks,
                engine.hist_buf,
                HIST_STRIDE,
                &hist_len,
                &sp,
            )
            .map_err(|e| format!("batch decode failed: {}", e))?
    } else {
        let mut out = Vec::with_capacity(n);
        for (row, slot) in tasks.iter_mut().enumerate() {
            let t = slot.as_mut().ok_or("decode_step: 活跃前缀存在空洞")?;
            // chat 专用路径固定 sequence 内核：batch decode 在 chat state 上
            // 数值不一致，会退化为重复/乱码。其他模式保持原 batch/串行选择。
            let logits = if t.state_mode == Some(StateMode::Chat) {
                engine
                    .model
                    .forward_seq_with_state(&mut engine.slot_states[row], &[t.feed_token])
            } else {
                engine
                    .model
                    .forward_with_state(&mut engine.slot_states[row], &[t.feed_token])
            }
            .map_err(|e| format!("decode failed: {}", e))?;
            out.push(sample_token(
                &logits,
                t.temperature,
                t.top_p,
                t.top_k,
                &t.hist,
                t.presence_penalty,
                t.frequency_penalty,
                t.penalty_decay,
                t.seed,
            ));
        }
        out
    };

    for (row, id) in sampled.into_iter().enumerate() {
        let Some(t) = tasks[row].as_mut() else {
            continue;
        };
        if t.finish_pending {
            // 补喂末 token（本轮只推进状态，采样结果丢弃）——下一轮回写缓存 + Done
            continue;
        }
        // EOS 特殊 token：收尾但不入正文（不 push / 不进 hist / 不 emit）。
        // feed_token 仍设成它，下一轮「补喂末 token」把状态推进到已结束再回收。
        if engine.eos_ids.contains(&id) {
            t.feed_token = id;
            t.finish_pending = true;
            continue;
        }
        t.acc_ids.push(id);
        t.steps_done += 1;
        t.feed_token = id;
        t.seed = t.seed.wrapping_add(1);
        append_hist(engine, row, t, id)?;
        post_sample(engine, t);
    }
    Ok(())
}

/// stop 命中判定：返回第一个命中的 stop 串。
///
/// 角色标记（`User:` / `Assistant:` 等，均以 `:` 结尾）用 `contains`：3B 的
/// 单个 token 可能一次吐出 `User:(请续写…` 这样的长片段，缓冲结尾不等于
/// `User:`，旧 `ends_with` 判定把角色标记漏进正文（2026-11-25 s3/s8 实录）。
/// 空行和工具闭标签也可能落在 token 中间。围栏仍只匹配后缀，避免命中开栏。
fn match_stop(buffer: &str, stops: &[String]) -> Option<String> {
    stops
        .iter()
        .find(|s| {
            !s.is_empty()
                && if s.ends_with(':') || matches!(s.as_str(), "\n\n" | "</tool_call>") {
                    buffer.contains(s.as_str())
                } else {
                    buffer.ends_with(s.as_str())
                }
        })
        .cloned()
}

/// 返回文本中第一个完整 JSON 对象的字节范围（跳过散文和字符串内的括号）。
///
/// 分模式请求在生成阶段用它停止；实现与评测脚本 `first_json_object` 同口径。
fn first_json_object_range(text: &str) -> Option<std::ops::Range<usize>> {
    let bytes = text.as_bytes();
    let mut search = 0;
    while let Some(rel) = text[search..].find('{') {
        let start = search + rel;
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut index = start;
        while index < bytes.len() {
            let byte = bytes[index];
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
            } else if byte == b'"' {
                in_string = true;
            } else if byte == b'{' {
                depth += 1;
            } else if byte == b'}' {
                depth -= 1;
                if depth == 0 {
                    // 括号配平还不够：散文里的 `{不是对象}` 也会配平，需 JSON 解析通过。
                    if serde_json::from_str::<serde_json::Value>(&text[start..=index]).is_ok() {
                        return Some(start..index + 1);
                    }
                    break;
                }
            }
            index += 1;
        }
        search = start + 1;
    }
    None
}

/// 协议 v3 围栏停止判定：对象完整且文本以结束围栏 ``` 收尾时返回截断字节位。
///
/// 保留完整围栏文本（前端 `parseDecision` 剥离）；尾部空白一并截掉。
fn fence_end(text: &str) -> Option<usize> {
    if first_json_object_range(text).is_some() && text.trim_end().ends_with("```") {
        Some(text.trim_end().len())
    } else {
        None
    }
}

/// 采样后处理：stop 串判定 + 流式增量发射 + 结束判定。
fn post_sample(engine: &PoolEngine, task: &mut InferenceTask) {
    if task.acc_ids.len() == 1 && std::env::var("PREFILL_TRACE").as_deref() == Ok("1") {
        log::info!(
            "prefill_ttft input={} ms={:.2}",
            task.input_tokens.len(),
            task.queued_at.elapsed().as_secs_f64() * 1000.0
        );
    }
    let last_id = task.acc_ids.last().copied().unwrap_or(0);
    let decoded = engine.tokenizer.decode(&[last_id]).unwrap_or_default();
    let token_str = String::from_utf8_lossy(&decoded).to_string();

    task.stop_buffer.push_str(&token_str);
    if task.stop_buffer.len() > 200 {
        let split_idx = task.stop_buffer.len() - 100;
        if let Some((idx, _)) = task
            .stop_buffer
            .char_indices()
            .find(|(i, _)| *i >= split_idx)
        {
            task.stop_buffer = task.stop_buffer[idx..].to_string();
        }
    }

    // 分模式 JSON 契约：协议 v3 以结束围栏 ``` 停止（对象完整且文本以闭栏收尾）；
    // 回退档再按首个括号配平对象结束。必须先于 stop 串判定，否则对象后正文里的
    // 空行/角色标记会先截断，Done 文本仍带散文尾巴。
    if (task.fence_stop || task.json_stop) && task.json_stop_range.is_none() {
        if let Ok(decoded) = engine.tokenizer.decode(&task.acc_ids) {
            let text = String::from_utf8_lossy(&decoded);
            task.json_stop_range = if task.fence_stop {
                fence_end(&text).map(|end| 0..end)
            } else {
                first_json_object_range(&text)
            };
        }
    }

    if let Some(ref ss) = task.stop {
        if let Some(hit) = match_stop(&task.stop_buffer, ss) {
            task.ended_by_stop = true;
            task.hit_stop = Some(hit);
        }
    }

    if task.is_streaming {
        if let Ok(decoded) = engine.tokenizer.decode(&task.acc_ids) {
            // 增量发射：以原始字节为基准切新增段；末尾不完整的 UTF-8 序列
            // 留到下轮补全。不能对 lossy 串按字节切片——增量解码在多字节
            // 字符（如 📋）中途时替换符会使索引漂移，直接切会 panic
            //（真实案例：990 行 start byte index not a char boundary 杀进程）。
            if decoded.len() >= task.last_decoded_len {
                let fresh = &decoded[task.last_decoded_len..];
                // 末尾可能是被截断的多字节序列：trim 到 UTF-8 安全边界
                let valid = match std::str::from_utf8(fresh) {
                    Ok(_) => fresh.len(),
                    Err(e) => e.valid_up_to(),
                };
                if valid > 0 {
                    let chunk = String::from_utf8_lossy(&fresh[..valid]);
                    if !chunk.is_empty() {
                        let _ = task.tx.send(InferenceEvent::Token(chunk.to_string()));
                    }
                }
                task.last_decoded_len += valid;
            } else {
                // 解码字节数回退（异常情形）：重置基线防 panic，宁丢增量
                task.last_decoded_len = decoded.len();
            }
        }
    }

    if task.ended_by_stop || task.json_stop_range.is_some() || task.steps_done >= task.max_tokens {
        task.finish_pending = true;
    }
}

/// 任务收尾：发送 Done。
///
/// **不回写会话缓存**：缓存只保存「prefill 完成时的 prompt 前缀 + 状态」
/// （见 `prefill_step`），因为模型生成的 token 序列与「把生成文本重新编码」
/// 的结果在边界处不一定一致（实测同一文本命中不了），回写带生成 token 的
/// 前缀会让下一轮恰好在这里失配。只留 prompt 前缀则下一轮必然是它的超集，
/// 稳定命中。
/// `row` 仅用于保持签名兼容（当前不再读取状态）。
fn finalize_task(task: &mut InferenceTask, engine: &mut PoolEngine, _row: Option<usize>) {
    let mut text = engine
        .tokenizer
        .decode(&task.acc_ids)
        .map(|d| String::from_utf8_lossy(&d).to_string())
        .unwrap_or_default();
    if let Some(ref seq) = task.hit_stop {
        let pos = match seq.as_str() {
            "\n\n" | "</tool_call>" => text.find(seq.as_str()),
            _ => text.rfind(seq.as_str()),
        };
        if let Some(pos) = pos {
            text.truncate(pos);
        }
    }
    if let Some(range) = task.json_stop_range.take() {
        if let Some(output) = text.get(range) {
            text = output.to_owned();
        }
    }
    let text = strip_special_markers(&text);
    let text = strip_marker_spans(&text);
    let _ = task.tx.send(InferenceEvent::Done {
        text,
        input_tokens: task.prompt_tokens.len(),
        output_tokens: task.acc_ids.len(),
        cached_tokens: task.cached_tokens,
        stop_sequence: task.hit_stop.clone(),
        state_mode: task.state_mode,
        state_sha256: task
            .mode_snapshot
            .as_ref()
            .map(|state| state.sha256.clone()),
    });
}

/// 特殊标记兜底：模型可能把 `<|end|>` 类标记拆成多 token 输出（`<` `|` `end`
/// …），单 token EOS 判定拦不住；训练数据里的 HTML 风格对话标记（`</assistant>`、
/// `<user>`）也会被当正文续写。最终文本从最早的标记处截断——自然正文几乎不可能
/// 出现这些组合（实测 3B 在长文问答里会直接吐 `<|end|`、`</assistant>\n<user>`）。
pub(crate) const SPECIAL_MARKERS: [&str; 5] =
    ["<|", "</assistant>", "</user>", "<assistant>", "<user>"];

fn strip_special_markers(text: &str) -> String {
    let cut = SPECIAL_MARKERS
        .iter()
        .filter_map(|m| text.find(m))
        .min()
        .unwrap_or(text.len());
    text[..cut].to_string()
}

/// 去掉模型自造的 `✿…✿` 控制样式片段（内部 ≤64 字才成对删除）。
///
/// 实测摘要里出现 `✿reverse_i_line274✿`、`✿text0_length_XXX✿`——训练数据里的
/// 内部标记碎片；自然文本几乎不会成对出现该符号，单独的 ✿ 保留。
fn strip_marker_spans(text: &str) -> String {
    const MAX_INNER: usize = 64;
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '✿' {
            if let Some(off) = chars[i + 1..].iter().position(|c| *c == '✿') {
                if off <= MAX_INNER {
                    i += off + 2;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    // 成对片段已删，剩下的孤立 `✿` 都是控制残渣（实测句尾单发 `答案：ZX17✿`）；
    // 一起清掉，避免污染交付文本。
    if out.contains('✿') {
        out.retain(|c| c != '✿');
    }
    out
}

/// 把任务的惩罚历史整行同步到设备 `row` 行（入组 / 槽位迁移时用）。
fn upload_hist_row(engine: &PoolEngine, row: usize, task: &InferenceTask) -> Result<(), String> {
    if task.hist.is_empty() {
        return Ok(());
    }
    engine
        .model
        .write_u32_part(engine.hist_buf, row * HIST_STRIDE, &task.hist)
        .map_err(|e| format!("hist row upload failed: {}", e))
}

/// 追加一个 token 到惩罚历史并同步到设备（O(1) 增量；满则滑窗重传整行）。
fn append_hist(
    engine: &PoolEngine,
    row: usize,
    task: &mut InferenceTask,
    tok: u32,
) -> Result<(), String> {
    if task.hist.len() >= HIST_STRIDE {
        // 滑动窗口：丢弃最旧 1/4（每 HIST_STRIDE/4 个 token 才发生一次）
        let drop = HIST_STRIDE / 4;
        task.hist.drain(..drop);
        task.hist.push(tok);
        return upload_hist_row(engine, row, task);
    }
    task.hist.push(tok);
    engine
        .model
        .write_u32_part(
            engine.hist_buf,
            row * HIST_STRIDE + task.hist.len() - 1,
            &[tok],
        )
        .map_err(|e| format!("hist append failed: {}", e))
}

/// 紧凑化解码组前缀：回收空洞后的任务前移，并迁移其状态行与惩罚历史行。
fn compact_tasks(tasks: &mut [Option<InferenceTask>], engine: &mut PoolEngine) {
    let mut to = 0usize;
    for from in 0..tasks.len() {
        if tasks[from].is_none() {
            continue;
        }
        if to != from {
            let t = tasks[from].take().expect("checked some");
            migrate_slot(engine, from, to);
            if let Err(e) = upload_hist_row(engine, to, &t) {
                log::error!("[rwkv] hist migrate {from}->{to} failed: {e}");
            }
            tasks[to] = Some(t);
        }
        to += 1;
    }
}

/// 迁移 batch 状态行 from → to（仅任务结束回收时发生，非每步开销）。
/// 走设备内单行拷贝：主机中转版在 batch=16 时每次要传 ~260MB（实测 ~80ms/次）。
fn migrate_slot(engine: &mut PoolEngine, from: usize, to: usize) {
    if from == to {
        return;
    }
    if !engine.use_batch_decode {
        // 兜底路径的 State 由 Vec 直接持有，交换即完成迁移
        engine.slot_states.swap(from, to);
        return;
    }
    if let Err(e) = engine.model.state_slot_move(&engine.decode_state, from, to) {
        log::error!("[rwkv] slot state migrate {from}->{to} failed: {e}");
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_token(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    hist: &[u32],
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    seed: u32,
) -> u32 {
    let mut logits = logits.to_vec();
    if !hist.is_empty() && (presence_penalty != 0.0 || frequency_penalty != 0.0) {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &id in hist {
            if (id as usize) < logits.len() {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        for (id, count) in counts {
            let penalty = presence_penalty + frequency_penalty * (count as f32).powf(penalty_decay);
            logits[id as usize] -= penalty;
        }
    }
    if temperature != 1.0 {
        for logit in &mut logits {
            *logit /= temperature;
        }
    }
    let probs = softmax(&logits);
    let mut cumsum = 0.0;
    let mut candidates: Vec<(usize, f32)> =
        probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    // 单序列 chat 每个 token 都在主机采样。只排前 K 项；同概率按词表顺序，
    // 与全量稳定排序完全一致，仍按全词表概率截取 top-p。
    let rank = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let top_k = top_k.max(1);
    if candidates.len() > top_k {
        candidates.select_nth_unstable_by(top_k, rank);
        candidates.truncate(top_k);
    }
    candidates.sort_unstable_by(rank);
    let mut top_k_candidates: Vec<(usize, f32)> = Vec::new();
    for (i, p) in candidates {
        cumsum += p;
        top_k_candidates.push((i, p));
        if cumsum >= top_p {
            break;
        }
    }
    let r = u01(seed) * cumsum.min(1.0);
    let mut cumsum = 0.0;
    let mut selected_id = top_k_candidates[0].0 as u32;
    for (i, p) in top_k_candidates {
        cumsum += p;
        if cumsum >= r {
            selected_id = i as u32;
            break;
        }
    }
    selected_id
}

/// 与 CUDA 采样器 `u01_batch` 同构的确定性随机数（主机侧首 token 采样用）。
fn u01(seed: u32) -> f32 {
    let mut z = seed.wrapping_add(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^= z >> 16;
    z as f32 / 4294967296.0
}

/// 本地直连推理记账（不经网关的 Tauri 命令 / 内部闭环路径）。
///
/// 网关与插件 AI 路径已经在各自出口记账，这里只覆盖直连 `pool_infer` 的调用，
/// 避免同一批 token 被计两次。生成类调用用引擎 `Done` 事件的真实计数；
/// 打分/分类等零生成调用用 [`estimate_prompt_tokens`] 仅计输入侧。
pub(crate) async fn record_local_usage(
    route: &str,
    model: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    latency_ms: u64,
) {
    if prompt_tokens == 0 && completion_tokens == 0 {
        return;
    }
    crate::api::ai_usage_api::record_usage(crate::api::ai_usage_api::AiUsageRecord {
        at: now_ms(),
        plugin_id: "rwkv-direct".to_string(),
        tag: None,
        model: model.to_string(),
        local: true,
        prompt_tokens: u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
        completion_tokens: u32::try_from(completion_tokens).unwrap_or(u32::MAX),
        latency_ms,
        ttft_ms: None,
        tool_rounds: None,
        session_id: None,
        requested_model: None,
        route: Some(route.to_string()),
        fallback_reason: None,
        cached_prompt_tokens: None,
        usage_known: Some(true),
        request_id: None,
    })
    .await;
}

#[allow(clippy::too_many_arguments)]
pub async fn pool_infer(
    prompt: String,
    max_tokens: usize,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    stop: Option<Vec<String>>,
    session_id: Option<String>,
    is_streaming: bool,
    is_vrm: bool,
    model_text: String,
    state_mode: Option<StateMode>,
) -> Result<mpsc::UnboundedReceiver<InferenceEvent>, String> {
    pool_infer_inner(
        prompt,
        max_tokens,
        top_p,
        top_k,
        presence_penalty,
        frequency_penalty,
        penalty_decay,
        stop,
        session_id,
        is_streaming,
        is_vrm,
        model_text,
        state_mode,
        None,
    )
    .await
}

/// 仅供 joint_pool 命令行回放。沿用桌面端聊天的默认停止串和采样路径。
#[doc(hidden)]
pub async fn replay_chat_with_seed(
    prompt: String,
    seed: u32,
) -> Result<mpsc::UnboundedReceiver<InferenceEvent>, String> {
    if !matches!(seed, 42 | 117) {
        return Err("joint chat seed must be 42 or 117".into());
    }
    pool_infer_inner(
        prompt,
        512,
        0.95,
        50,
        0.0,
        0.5,
        0.99654026,
        Some(
            [
                "\n\nUser:",
                "\n\nSystem:",
                "\n\nInstruction:",
                "\n\nInput:",
                "\n\n",
                "\nUser:",
                "</tool_call>",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        ),
        None,
        false,
        false,
        String::new(),
        Some(StateMode::Chat),
        Some(seed),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn pool_infer_inner(
    prompt: String,
    max_tokens: usize,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    stop: Option<Vec<String>>,
    session_id: Option<String>,
    is_streaming: bool,
    is_vrm: bool,
    model_text: String,
    state_mode: Option<StateMode>,
    replay_seed: Option<u32>,
) -> Result<mpsc::UnboundedReceiver<InferenceEvent>, String> {
    // 所有送入本地模型的文本提示词唯一出口：格式检查 + 自动修复。
    // 规则实现位于 `rwkv-rsv::prompt_format`（引擎层默认能力，所有消费方共用）。
    // 修复不了的（首个标签前还有正文 / 结尾不是生成点等）直接阻断并返回错误，
    // 由调用方回退（网关回落远程、摘要降级、分类回远程）。
    let mut prompt = prompt;
    let repaired = rwkv_rsv::prompt_format::repair(&prompt);
    if !repaired.remaining.is_empty() {
        log::error!(
            "[rwkv] prompt format unrepairable, blocking: violations={:?} remaining={:?}",
            repaired.violations,
            repaired.remaining
        );
        return Err(format!("prompt format invalid: {:?}", repaired.remaining));
    }
    if !repaired.violations.is_empty() {
        log::warn!(
            "[rwkv] prompt format auto-repaired: {:?}",
            repaired.violations
        );
        prompt = repaired.prompt;
    }
    if let Ok(path) = std::env::var("AI00X_RWKV_PROMPT_DEBUG") {
        if !path.trim().is_empty() {
            if let Err(e) = std::fs::write(&path, &prompt) {
                log::warn!("[rwkv] dump RWKV prompt to {path} failed: {e}");
            }
        }
    }
    // Lazy-init：启动不再预加载主 LLM，首个使用方（网关 / 对话 / 划词翻译 /
    // 网页摘要）在此触发加载。app 传 None：池内加载完成即置 LLM_READY，无需事件。
    if !LLM_READY.load(Ordering::SeqCst) {
        if let Err(e) = init_engine_internal(None, None, None).await {
            // 并发首用时另一调用方已在初始化：等待其完成（与 init 超时同上限 300s）。
            if !e.contains("initialization in progress") {
                return Err(format!("LLM auto-init failed: {}", e));
            }
            let mut ready = false;
            for _ in 0..600 {
                if LLM_READY.load(Ordering::SeqCst) {
                    ready = true;
                    break;
                }
                // 对方的初始化已结束（标志复位）且仍未就绪 = 加载失败，
                // 立即报错而非傻等满 300s。成功路径 LLM_READY 先于标志复位置位。
                let still_initing = LLM_INITING
                    .get()
                    .and_then(|f| f.lock().ok())
                    .map(|f| *f)
                    .unwrap_or(false);
                if !still_initing {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            if !ready {
                return Err(format!("LLM auto-init failed: {}", e));
            }
        }
    }
    let pool = get_inference_pool().ok_or("inference pool not started")?;
    let (tx, rx) = mpsc::unbounded_channel::<InferenceEvent>();
    let params = InferenceTaskParams {
        queued_at: std::time::Instant::now(),
        replay_seed,
        prompt,
        state_mode,
        max_tokens,
        top_p,
        top_k,
        presence_penalty,
        frequency_penalty,
        penalty_decay,
        stop,
        session_id,
        is_streaming,
        is_vrm,
        model_text,
        tx,
        cancel_epoch: cancel_epoch().load(Ordering::Relaxed),
    };
    pool.tx
        .send(PoolRequest::Submit(params))
        .map_err(|e| e.to_string())?;
    Ok(rx)
}

/// 候选打分（Jev 式：单次前向、零生成 token）：对 `choices` 逐个算平均 NLL，
/// 返回**升序**表（`rank=0` 最优）。与 `/v1/chat/completions` 不同，`prompt` 原样
/// 分词、不经模板渲染（口径见 [`crate::rwkv_choose`]）。
///
/// 走主引擎：未加载即 Err（上游自行回落生成）。30s 超时。
pub async fn rwkv_choose(
    prompt: String,
    choices: Vec<String>,
    calibrate: bool,
) -> Result<Vec<ChoiceScore>, String> {
    let started = std::time::Instant::now();
    // 零生成打分：token 用量 = prompt 原样分词 + 每个候选的 NLL 打分文本
    let prompt_tokens = estimate_prompt_tokens(&prompt)
        + choices
            .iter()
            .map(|c| estimate_prompt_tokens(c))
            .sum::<usize>();
    let pool = get_inference_pool().ok_or("inference pool not started")?;
    let (reply_tx, reply_rx) = oneshot::channel::<Result<Vec<ChoiceScore>, String>>();
    pool.tx
        .send(PoolRequest::Choose {
            prompt,
            choices,
            calibrate,
            reply: reply_tx,
        })
        .map_err(|e| format!("failed to send choose request: {}", e))?;
    match tokio::time::timeout(Duration::from_secs(30), reply_rx).await {
        Ok(Ok(Ok(result))) => {
            record_local_usage(
                "local-router-choose",
                "rwkv-local",
                prompt_tokens,
                0,
                started.elapsed().as_millis() as u64,
            )
            .await;
            Ok(result)
        }
        Ok(Ok(Err(e))) => Err(e),
        Ok(Err(_)) => Err("choose reply channel closed".to_string()),
        Err(_) => Err("choose request timed out after 30s".to_string()),
    }
}

/// 灵动岛文本意图特征入口：单次前向、零生成 token，返回 mean-pooled hidden。
/// 走主引擎：未加载即 Err（调用方回退到对话路由）。30s 超时。
pub async fn rwkv_mean_hidden(prompt: String, max_tokens: usize) -> Result<MeanHidden, String> {
    rwkv_mean_hidden_with_pad(prompt, max_tokens, None).await
}

pub(crate) async fn rwkv_mean_hidden_with_pad(
    prompt: String,
    max_tokens: usize,
    batch_pad: Option<usize>,
) -> Result<MeanHidden, String> {
    let pool = get_inference_pool().ok_or("inference pool not started")?;
    let (reply_tx, reply_rx) = oneshot::channel::<Result<MeanHidden, String>>();
    pool.tx
        .send(PoolRequest::MeanHidden {
            prompt,
            max_tokens,
            batch_pad,
            reply: reply_tx,
        })
        .map_err(|e| format!("failed to send mean-hidden request: {e}"))?;
    match tokio::time::timeout(Duration::from_secs(30), reply_rx).await {
        Ok(Ok(result)) => result,
        Ok(Err(_)) => Err("mean-hidden reply channel closed".to_string()),
        Err(_) => Err("mean-hidden request timed out after 30s".to_string()),
    }
}

/// Tauri 侧的响应包装：`ChoiceScore` 是打分内核的中性类型，前端/HTTP 只需要这四个字段
/// （与 mytown `/v1/chooses` 的 `data` 行同形）。
#[derive(Debug, Clone, Serialize)]
pub struct RwkvChoice {
    pub index: usize,
    pub rank: usize,
    pub choice: String,
    pub perplexity: f32,
}

impl From<&ChoiceScore> for RwkvChoice {
    fn from(r: &ChoiceScore) -> Self {
        Self {
            index: r.index,
            rank: r.rank,
            choice: r.choice.clone(),
            perplexity: r.perplexity,
        }
    }
}

/// 候选打分的前端入口（打分是本地能力，远端 provider 不参与）。
#[tauri::command]
pub async fn rwkv_choose_cmd(
    prompt: String,
    choices: Vec<String>,
    calibrate: Option<bool>,
) -> Result<Vec<RwkvChoice>, String> {
    let rows = rwkv_choose(prompt, choices, calibrate.unwrap_or(false)).await?;
    Ok(rows.iter().map(RwkvChoice::from).collect())
}

pub(crate) fn cancel_epoch() -> &'static AtomicU64 {
    CANCEL_EPOCH.get_or_init(|| AtomicU64::new(0))
}

fn sanitize_rwkv_content(content: &str) -> String {
    let s = content.replace("\r\n", "\n").replace('\r', "\n");
    let mut result = String::with_capacity(s.len());
    let mut prev_was_newline = false;
    for ch in s.chars() {
        if ch == '\n' {
            if !prev_was_newline {
                result.push('\n');
            }
            prev_was_newline = true;
        } else {
            result.push(ch);
            prev_was_newline = false;
        }
    }
    result.trim_end_matches('\n').to_string()
}

fn sanitize_rwkv_prompt_preserve_roles(content: &str) -> String {
    let s = content.replace("\r\n", "\n").replace('\r', "\n");
    let role_markers = [
        "\n\n# System",
        "\n\n# User",
        "\n\n# Assistant",
        "\n\nUser:",
        "\n\nAssistant:",
        "\n\nSystem:",
    ];
    let mut result = String::with_capacity(s.len());
    let mut i = 0;
    let chars: Vec<char> = s.chars().collect();
    while i < chars.len() {
        let remaining: String = chars[i..].iter().collect();
        let mut found_role = false;
        for marker in &role_markers {
            if remaining.starts_with(marker) {
                result.push_str(marker);
                i += marker.len();
                found_role = true;
                break;
            }
        }
        if !found_role {
            let ch = chars[i];
            if ch == '\n' {
                if !result.ends_with('\n') {
                    result.push('\n');
                }
            } else {
                result.push(ch);
            }
            i += 1;
        }
    }
    result.trim_end_matches('\n').to_string()
}

fn rwkv_debug_log_path(app: &tauri::AppHandle) -> PathBuf {
    app.path()
        .app_data_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("rwkv_chat_debug.log")
}

fn rwkv_debug_ts_ms() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn emit_to_overlay<T: Serialize + Clone>(app: &tauri::AppHandle, event: &str, payload: T) {
    debug_print!("[EMIT] Sending {} to all windows", event);
    let _ = app.emit(event, payload);
}

fn rwkv_debug_append(app: &tauri::AppHandle, session_id: Option<&str>, tag: &str, msg: &str) {
    use std::fs::OpenOptions;
    use std::io::Write;
    let path = rwkv_debug_log_path(app);
    let sid = session_id.unwrap_or("-");
    let line = format!("{}\t{}\t{}\t{}", rwkv_debug_ts_ms(), sid, tag, msg);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{line}");
    }
}

fn softmax(xs: &[f32]) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    for &x in xs {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0;
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        let e = (x - m).exp();
        out.push(e);
        s += e;
    }
    if s > 0.0 {
        for v in out.iter_mut() {
            *v /= s;
        }
    }
    out
}

#[derive(Serialize)]
pub struct ChatResult {
    pub text: String,
    pub input_token_count: usize,
    pub output_token_count: usize,
}

#[derive(Debug, Serialize)]
pub struct RwkvPaths {
    pub llm_vocab_path: String,
}

fn assets_models_dir() -> PathBuf {
    crate::runtime::get_models_dir().join("rwkv")
}

fn resolve_default_paths() -> (String, String) {
    // 测试/运维参数：词表可用环境变量覆盖（模型路径见 `scan_model_file`）。
    let llm_vocab_path = std::env::var("AI00X_RWKV_VOCAB_PATH")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| assets_models_dir().join("vocab.json"));
    (llm_vocab_path.to_string_lossy().into_owned(), String::new())
}

#[tauri::command]
pub fn rwkv_get_default_paths() -> RwkvPaths {
    let (llm_vocab_path, _) = resolve_default_paths();
    RwkvPaths { llm_vocab_path }
}

/// 判断是否为 RWKV 模型文件（rwkv-rsv 仅支持 safetensors，.st 为惯用扩展名）。
fn is_rwkv_model_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("st") || e.eq_ignore_ascii_case("safetensors"))
        .unwrap_or(false)
}

/// 路由小模型固定名（router- 前缀）：主模型扫描/自动选择必须跳过，
/// 防止 0.1B 路由模型被误当主模型加载。
fn is_router_model_file(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase().starts_with("router-"))
        .unwrap_or(false)
}

/// 解析 safetensors 文件头（前 8 字节 u64 长度 + JSON），判断是否为量化权重
/// （量化张量键含 ".int8_idx" 后缀，存储在 .st 文件内部）。
///
/// 注：int6 文件的 head 恒为 int8，因此也会命中；该字段只表示“已量化”，
/// 不区分位宽（加载端按文件内键自动分派）。
fn is_int8_model(model_path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(model_path) else {
        return false;
    };
    use std::io::Read;
    let mut len_buf = [0u8; 8];
    let Ok(()) = f.read_exact(&mut len_buf) else {
        return false;
    };
    let header_len = u64::from_le_bytes(len_buf).min(1 << 20) as usize; // 头异常大则截断
    let mut header = vec![0u8; header_len];
    if f.read_exact(&mut header).is_err() {
        return false;
    }
    // 免 serde：直接在头 JSON 文本中找键后缀（键名只会出现在此处）
    let text = String::from_utf8_lossy(&header);
    text.contains(".int8_idx\"")
}

#[derive(Debug, Serialize)]
pub struct RwkvModelInfo {
    /// 模型 id：子目录名或文件名（去扩展名）。
    pub id: String,
    pub model_path: String,
    pub vocab_path: String,
    pub size_bytes: u64,
    pub int8: bool,
    /// 来源：bundled=models/rwkv 内置目录。
    pub source: String,
}

/// 枚举 models/rwkv/ 下全部可用模型：
/// - 新子目录布局：models/rwkv/{id}/ 内的 .st（vocab 优先子目录内 vocab.json）
/// - 旧平铺布局：目录内 .st/.safetensors 文件（vocab 用根目录 vocab.json）
#[tauri::command]
pub fn list_rwkv_models() -> Vec<RwkvModelInfo> {
    let mut out: Vec<RwkvModelInfo> = Vec::new();
    let models_dir = assets_models_dir();
    let root_vocab = models_dir.join("vocab.json");
    let Ok(entries) = std::fs::read_dir(&models_dir) else {
        return out;
    };
    let mut flat_files: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let dir_vocab = path.join("vocab.json");
            let vocab = if dir_vocab.exists() {
                dir_vocab
            } else {
                root_vocab.clone()
            };
            if let Ok(sub) = std::fs::read_dir(&path) {
                for e in sub.flatten() {
                    let p = e.path();
                    if p.is_file() && is_rwkv_model_file(&p) && !is_router_model_file(&p) {
                        if let Some(info) = build_model_info(&p, &vocab) {
                            out.push(info);
                        }
                    }
                }
            }
        } else if is_rwkv_model_file(&path) && !is_router_model_file(&path) {
            flat_files.push(path);
        }
    }
    for p in flat_files {
        if let Some(info) = build_model_info(&p, &root_vocab) {
            out.push(info);
        }
    }
    out.sort_by_key(|m| m.size_bytes);
    out
}

fn build_model_info(model_path: &Path, vocab_path: &Path) -> Option<RwkvModelInfo> {
    let size = std::fs::metadata(model_path).ok()?.len();
    let id = model_path.file_stem()?.to_str()?.to_string();
    Some(RwkvModelInfo {
        model_path: model_path.to_string_lossy().into_owned(),
        vocab_path: vocab_path.to_string_lossy().into_owned(),
        size_bytes: size,
        int8: is_int8_model(model_path),
        id,
        source: "bundled".to_string(),
    })
}

// ---------------------------------------------------------------------------
// 本地 RWKV 模型下载目录（统一仓库 cgisky/ai00-x：hf-mirror 优先 + HF 回退）
// ---------------------------------------------------------------------------

/// 远端 UnifiedManifest 未收录 RWKV 档位前的内置下载目录。
///
/// 就绪判定基于实际扫描（list_rwkv_models）：先按精确文件名命中当前档位，
/// 未命中才按文件大小区间回退（int8 ≈ 1 字节/参数，兼容 bundled bf16 大文件）。
#[derive(Debug, Clone, Serialize)]
pub struct BuiltinRwkvEntry {
    pub key: String,
    pub display: String,
    /// models/ 下相对保存路径（download_model 的 url 字段语义）。
    pub file_rel: String,
    /// 近似大小（当前部署量化体积，3B=int6、其余=int8）。
    pub size_bytes: u64,
    /// 就绪 = 扫描到匹配档位的本地模型（返回可用路径）。
    pub downloaded: bool,
    /// 就绪时可直接使用的模型路径（激活时传给 init_llm_engine 热切换）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_model_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_vocab_path: Option<String>,
    /// 必需档位：启动期自动下载，作为本地协同（智能路由/工具轮）的默认模型。
    pub required: bool,
    /// 仓库是否已上架权重（false = 仅占位展示，不能下载）。
    pub available: bool,
}

/// 3B 档位当前权重文件名（目录固定为 models/rwkv/；换基座版本不换文件名）。
///
/// 命名约定：固定 `rwkv-3B-int8.st`，换版本只替换文件字节，避免客户端、模型仓库、
/// 评测脚本到处跟着改名（当前内容：g1n 2.9b 20261212 ctx65536 int8）。
/// 档位 key（`rwkv-3b`）保持不变，前端/路由/网关无需随版本或位宽改动。
pub const RWKV_3B_MODEL_FILE: &str = "rwkv-3B-int8.st";

#[derive(Debug, Clone)]
struct BuiltinRwkvModel {
    key: &'static str,
    display: &'static str,
    /// models/rwkv/ 下 .st 文件名（与统一仓库布局一致，落盘即被 list_rwkv_models 扫描到）。
    file: &'static str,
    /// models/ 下 vocab 相对保存路径（统一仓库布局与 3B 共用顶层 vocab.json）。
    vocab_rel: &'static str,
    /// 部署量化近似字节数（当前 3B 为 int8）。
    size_bytes: u64,
    /// 就绪匹配区间（字节）：按当前部署量化体积紧凑匹配。
    min_bytes: u64,
    max_bytes: u64,
    /// 必需档位（启动期自动下载，本地协同默认模型）。
    required: bool,
    /// 权重是否已上架仓库（false = 仅占位展示，不提供下载）。
    available: bool,
}

impl BuiltinRwkvModel {
    /// models/ 下相对保存路径（下载 url 字段与 UI `file_rel` 的语义）。
    fn st_rel(&self) -> String {
        format!("rwkv/{}", self.file)
    }
}

const BUILTIN_RWKV: &[BuiltinRwkvModel] = &[BuiltinRwkvModel {
    key: "rwkv-3b",
    display: "RWKV 3B",
    // g1n 2.9b（20261212，ctx65536）int8；版本名只由 RWKV_3B_MODEL_FILE 决定。
    file: RWKV_3B_MODEL_FILE,
    vocab_rel: "rwkv/vocab.json",
    size_bytes: 3_295_783_296,
    // 区间只覆盖 int8 体积：同目录的 int6 小体积件（2,666,658,289 B）不会被判成就绪。
    min_bytes: 3_000_000_000,
    max_bytes: 3_500_000_000,
    required: true,
    available: true,
}];

const RWKV_UNIFIED_REPO: &str = "cgisky/ai00-x";
/// ModelScope 镜像仓库（同步脚本 sync-models.py 的 MS_REPO）。
const RWKV_MS_REPO: &str = "cgisky/Ai00-X";

/// 下载 URL：主源 hf-mirror + 回退 [(ModelScope, HuggingFace)]（国内直连最稳优先）。
fn rwkv_builtin_urls(rel_path: &str) -> (String, Vec<(&'static str, String)>) {
    (
        format!("https://hf-mirror.com/{RWKV_UNIFIED_REPO}/resolve/main/{rel_path}"),
        vec![
            (
                "ms",
                format!("https://modelscope.cn/models/{RWKV_MS_REPO}/resolve/master/{rel_path}"),
            ),
            (
                "hf",
                format!("https://huggingface.co/{RWKV_UNIFIED_REPO}/resolve/main/{rel_path}"),
            ),
        ],
    )
}

/// 内置 RWKV 下载目录（就绪判定：先按精确文件名命中，未命中再回退体积区间）。
#[tauri::command]
pub fn rwkv_builtin_catalog() -> Vec<BuiltinRwkvEntry> {
    let scanned = list_rwkv_models();
    BUILTIN_RWKV
        .iter()
        .map(|m| {
            // 精确文件名优先：目录里可能保留旧版 3B，仅按体积会把旧文件误判为当前档位。
            let hit = scanned
                .iter()
                .find(|info| {
                    Path::new(&info.model_path)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| name.eq_ignore_ascii_case(m.file))
                })
                .or_else(|| {
                    scanned.iter().find(|info| {
                        info.size_bytes >= m.min_bytes && info.size_bytes < m.max_bytes
                    })
                });
            BuiltinRwkvEntry {
                key: m.key.to_string(),
                display: m.display.to_string(),
                file_rel: m.st_rel(),
                size_bytes: m.size_bytes,
                downloaded: hit.is_some(),
                resolved_model_path: hit.map(|h| h.model_path.clone()),
                resolved_vocab_path: hit.map(|h| h.vocab_path.clone()),
                required: m.required,
                available: m.available,
            }
        })
        .collect()
}

/// 触发 RWKV 模型下载（int8 .st + vocab 两个任务，vocab 已存在则跳过）。
/// 复用通用下载链路（进度/断点/多源回退），返回任务 id 列表。
#[tauri::command]
pub async fn rwkv_builtin_download(key: String) -> Result<Vec<String>, String> {
    let entry = BUILTIN_RWKV
        .iter()
        .find(|m| m.key == key)
        .ok_or_else(|| format!("unknown builtin rwkv model: {key}"))?;
    if !entry.available {
        return Err(format!(
            "{} is not available for download yet",
            entry.display
        ));
    }
    let models_dir = crate::runtime::get_models_dir();
    let mut task_ids = Vec::new();

    let st_rel = entry.st_rel();
    let (st_primary, st_hosts) = rwkv_builtin_urls(&st_rel);
    let st_info = crate::model_checker::ModelUpdateInfo {
        component: "llm-rwkv".to_string(),
        name: entry.key.to_string(),
        key: entry.key.to_string(),
        url: st_rel,
        download_url: st_primary,
        available_hosts: st_hosts
            .into_iter()
            .map(|(k, u)| (k.to_string(), u))
            .collect(),
        local_hash: None,
        remote_hash: "builtin-catalog".to_string(),
        needs_update: true,
    };
    task_ids.push(crate::model_init::download_model(st_info).await?);

    if !models_dir.join(entry.vocab_rel).exists() {
        let (v_primary, v_hosts) = rwkv_builtin_urls(entry.vocab_rel);
        let vocab_info = crate::model_checker::ModelUpdateInfo {
            component: "llm-rwkv-vocab".to_string(),
            name: format!("{key}-vocab"),
            key: format!("{key}-vocab"),
            url: entry.vocab_rel.to_string(),
            download_url: v_primary,
            available_hosts: v_hosts
                .into_iter()
                .map(|(k, u)| (k.to_string(), u))
                .collect(),
            local_hash: None,
            remote_hash: "builtin-catalog".to_string(),
            needs_update: true,
        };
        task_ids.push(crate::model_init::download_model(vocab_info).await?);
    }
    Ok(task_ids)
}

/// 扫描模型目录，返回默认 RWKV 模型文件（跳过路由小模型）。
///
/// 优先必需档位（3B，本地协同唯一默认模型）。`rwkv-13b` 等可选档位已下架，
/// 目录里残留的旧权重只在无 3B 时作为回退扫描命中。
fn scan_model_file() -> Option<String> {
    let models_dir = assets_models_dir();
    // 测试/运维参数：`AI00X_RWKV_MODEL_PATH` 指定本次加载的模型，无需改常量重编译。
    // 相对路径按 models/rwkv/ 解析，绝对路径原样使用（模型可放在任意磁盘）。
    if let Ok(raw) = std::env::var("AI00X_RWKV_MODEL_PATH") {
        let raw = raw.trim();
        if !raw.is_empty() {
            let path = Path::new(raw);
            let path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                models_dir.join(raw)
            };
            if path.is_file() {
                log::info!(
                    "[rwkv] model override (AI00X_RWKV_MODEL_PATH): {}",
                    path.display()
                );
                return Some(path.to_string_lossy().into_owned());
            }
            log::warn!(
                "[rwkv] AI00X_RWKV_MODEL_PATH is not a file, falling back: {}",
                path.display()
            );
        }
    }
    for builtin in BUILTIN_RWKV.iter().filter(|m| m.required) {
        let path = models_dir.join(builtin.file);
        if path.is_file() {
            return Some(path.to_string_lossy().into_owned());
        }
    }
    let entries = std::fs::read_dir(&models_dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && is_rwkv_model_file(&path) && !is_router_model_file(&path) {
            return Some(path.to_string_lossy().into_owned());
        }
    }
    None
}

/// 本地主模型与词表是否都已就位（灵动岛文本意图的可用性判据）。
pub fn has_local_model() -> bool {
    let (vocab, _) = resolve_default_paths();
    scan_model_file().is_some() && Path::new(&vocab).is_file()
}

/// 当前会加载的本地模型路径（诊断展示）。
pub fn current_model_path() -> Option<String> {
    scan_model_file()
}

#[tauri::command]
pub async fn rwkv_init_webrwkv(
    app: tauri::AppHandle,
    model_path: Option<String>,
    vocab_path: Option<String>,
    _state_path: Option<String>,
) -> Result<bool, String> {
    init_engine_internal(Some(app), model_path, vocab_path).await
}

/// 引擎初始化核心逻辑（tauri command 与启动序列共用）。
/// `app` 为 None 时不 emit 调试事件（供启动预加载路径使用）。
pub async fn init_engine_internal(
    app: Option<tauri::AppHandle>,
    model_path: Option<String>,
    vocab_path: Option<String>,
) -> Result<bool, String> {
    // 先解析目标模型路径（供路径感知 gate 比对）
    let (default_vocab, _) = resolve_default_paths();
    let vp = vocab_path.unwrap_or(default_vocab);
    let mp = match model_path {
        Some(p) => {
            if !Path::new(&p).exists() {
                return Err(format!("Model file not found: {}", p));
            }
            p
        }
        None => match scan_model_file() {
            Some(p) => p,
            None => return Err("No model file found in models directory".to_string()),
        },
    };
    debug_print!("rwkv_init: model_path={} vocab_path={}", mp, vp);

    // 路径感知 gate：已就绪且目标模型相同 → 直接返回；不同 → 触发热切换
    let force = if LLM_READY.load(Ordering::SeqCst) {
        let same = LLM_CURRENT_MODEL
            .read()
            .map(|c| c.as_deref() == Some(mp.as_str()))
            .unwrap_or(false);
        if same {
            if let Some(app) = &app {
                let _ = app.emit("rwkv://debug", "llm initialized".to_string());
            }
            crate::model_init::LLM_ENGINE_INITIALIZED.store(true, Ordering::SeqCst);
            return Ok(true);
        }
        true
    } else {
        false
    };

    if LLM_INITING.get().is_none() {
        let _ = LLM_INITING.set(Mutex::new(false));
    }
    let in_progress = {
        let flag = LLM_INITING.get().ok_or("init flag missing")?;
        let mut f = flag.lock().map_err(|_| "lock poisoned".to_string())?;
        let ip = *f;
        if !ip {
            *f = true;
        }
        ip
    };
    if in_progress {
        for _ in 0..50 {
            if LLM_READY.load(Ordering::SeqCst) {
                if let Some(app) = &app {
                    let _ = app.emit("rwkv://debug", "llm initialized".to_string());
                }
                crate::model_init::LLM_ENGINE_INITIALIZED.store(true, Ordering::SeqCst);
                return Ok(true);
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        return Err("initialization in progress".to_string());
    }
    struct ResetFlagOnDrop(Option<tauri::AppHandle>);
    impl Drop for ResetFlagOnDrop {
        fn drop(&mut self) {
            if let Some(flag) = LLM_INITING.get() {
                if let Ok(mut f) = flag.lock() {
                    *f = false;
                }
            }
            if let Some(app) = &self.0 {
                let _ = app.emit("rwkv://debug", "llm init flag reset".to_string());
            }
        }
    }
    let _reset = ResetFlagOnDrop(app.clone());

    if let Some(app) = &app {
        let _ = app.emit("rwkv://debug", format!("init model={} vocab={}", mp, vp));
    }
    if let Some(app) = &app {
        let _ = app.emit("rwkv://debug", "llm initializing".to_string());
    }

    // 确保 pool 线程已启动（常驻，加载由 Init 消息触发）
    let pool = ensure_inference_pool();
    register_with_vram_manager();

    let (reply_tx, reply_rx) = oneshot::channel::<Result<(), String>>();
    pool.tx
        .send(PoolRequest::Init {
            model_path: mp,
            vocab_path: vp,
            force,
            app,
            reply: reply_tx,
        })
        .map_err(|e| format!("failed to send init request: {}", e))?;

    // 大模型加载（mmap + GPU 上传）可能耗时较长
    let result = tokio::time::timeout(Duration::from_secs(300), reply_rx).await;
    match result {
        Ok(Ok(Ok(()))) => {
            crate::model_init::LLM_ENGINE_INITIALIZED.store(true, Ordering::SeqCst);
            Ok(true)
        }
        Ok(Ok(Err(e))) => Err(e),
        Ok(Err(_closed)) => Err("init channel closed unexpectedly".to_string()),
        Err(_elapsed) => Err("model load timed out after 300s".to_string()),
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn rwkv_chat(
    prompt: String,
    max_tokens: usize,
    _temperature: f32,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    _state_path: Option<String>,
    state_mode: Option<String>,
) -> Result<ChatResult, String> {
    let state_mode = match state_mode.as_deref() {
        None => None,
        Some(raw) => Some(StateMode::parse(raw).ok_or_else(|| {
            format!("invalid state_mode '{raw}'（允许 zero/chat/dispatch/delegate/clarify）")
        })?),
    };
    let started = std::time::Instant::now();
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        let mut rx = pool_infer(
            prompt,
            max_tokens,
            top_p,
            top_k,
            presence_penalty,
            frequency_penalty,
            penalty_decay,
            None,
            None,
            false,
            false,
            String::new(),
            state_mode,
        )
        .await?;

        let mut text = String::new();
        let mut input_tokens = 0usize;
        let mut output_tokens = 0usize;
        while let Some(event) = rx.recv().await {
            match event {
                InferenceEvent::Token(t) => text.push_str(&t),
                InferenceEvent::Done {
                    text: t,
                    input_tokens: it,
                    output_tokens: ot,
                    ..
                } => {
                    text = t;
                    input_tokens = it;
                    output_tokens = ot;
                    break;
                }
                InferenceEvent::Error(e) => return Err(e),
            }
        }
        Ok(ChatResult {
            text,
            input_token_count: input_tokens,
            output_token_count: output_tokens,
        })
    })
    .await;
    match result {
        Ok(Ok(result)) => {
            record_local_usage(
                "local-direct-chat",
                "rwkv-local",
                result.input_token_count,
                result.output_token_count,
                started.elapsed().as_millis() as u64,
            )
            .await;
            Ok(result)
        }
        Ok(Err(e)) => Err(e),
        Err(_elapsed) => Err("RWKV inference timed out after 30s".to_string()),
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn rwkv_chat_stream(
    app: tauri::AppHandle,
    prompt: String,
    max_tokens: usize,
    stop: Option<Vec<String>>,
    _kbnf: Option<String>,
    _temperature: f32,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    penalty_decay: f32,
    _state_path: Option<String>,
    session_id: Option<String>,
    model_text: Option<String>,
    state_mode: Option<String>,
) -> Result<String, String> {
    let state_mode = match state_mode.as_deref() {
        None => None,
        Some(raw) => Some(StateMode::parse(raw).ok_or_else(|| {
            format!("invalid state_mode '{raw}'（允许 zero/chat/dispatch/delegate/clarify）")
        })?),
    };
    // Lazy-init: ensure LLM engine is started before inference.
    // Frontend may not call init_llm_engine explicitly, so we auto-start here.
    if !is_llm_initialized() {
        let _ = app.emit(
            "rwkv://debug",
            "llm not ready, auto-initializing".to_string(),
        );
        let app_clone = app.clone();
        if let Err(e) = rwkv_init_webrwkv(app_clone, None, None, None).await {
            let _ = app.emit("rwkv://debug", format!("auto-init failed: {}", e));
            return Err(format!("LLM auto-init failed: {}", e));
        }
    }

    {
        let _ = app.emit("rwkv://start", prompt.clone());
        let _ = app.emit("rwkv://debug", format!("start prompt_len={}", prompt.len()));
    }
    rwkv_debug_append(
        &app,
        session_id.as_deref(),
        "start",
        &format!("prompt_len={} max_tokens={}", prompt.len(), max_tokens),
    );

    let model_name = model_text
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| "rwkv-local".to_string());
    let mut rx = pool_infer(
        prompt,
        max_tokens,
        top_p,
        top_k,
        presence_penalty,
        frequency_penalty,
        penalty_decay,
        stop,
        session_id.clone(),
        true,
        true,
        model_text.unwrap_or_default(),
        state_mode,
    )
    .await?;

    let mut text = String::new();
    let mut input_tokens = 0usize;
    let mut output_tokens = 0usize;
    let started = std::time::Instant::now();
    while let Some(event) = rx.recv().await {
        match event {
            InferenceEvent::Token(t) => {
                emit_to_overlay(&app, "rwkv://token", t.clone());
                text.push_str(&t);
            }
            InferenceEvent::Done {
                text: t,
                input_tokens: it,
                output_tokens: ot,
                stop_sequence,
                ..
            } => {
                text = t;
                input_tokens = it;
                output_tokens = ot;
                if let Some(seq) = stop_sequence {
                    let _ = app.emit(
                        "rwkv://stop_hit",
                        serde_json::json!({"sequence": seq, "kind": "stop"}),
                    );
                }
                break;
            }
            InferenceEvent::Error(e) => return Err(e),
        }
    }

    emit_to_overlay(&app, "rwkv://done", &text);
    rwkv_debug_append(
        &app,
        session_id.as_deref(),
        "end",
        &format!("text_len={}", text.len()),
    );
    record_local_usage(
        "local-direct-stream",
        &model_name,
        input_tokens,
        output_tokens,
        started.elapsed().as_millis() as u64,
    )
    .await;
    Ok(text)
}

#[tauri::command]
pub fn rwkv_chat_stream_cancel() -> Result<bool, String> {
    cancel_epoch().fetch_add(1, Ordering::SeqCst);
    Ok(true)
}

/// Clear the cached state for a given session_id.
/// Called by the frontend when resetting a chat to ensure the next request
/// starts from a fresh state instead of resuming from the cached one.
#[tauri::command]
pub async fn rwkv_clear_session_cache(session_id: String) -> Result<bool, String> {
    match get_inference_pool() {
        Some(pool) => {
            let _ = pool.tx.send(PoolRequest::ClearSession(session_id));
            Ok(true)
        }
        None => Ok(false),
    }
}

/// 模式 state 诊断：四个模式的发现/装载/实际指纹（桌面实机验收用）。
#[tauri::command]
pub async fn rwkv_state_status() -> Result<Vec<ModeStateStatus>, String> {
    let pool = get_inference_pool().ok_or("inference pool not started")?;
    let (reply_tx, reply_rx) = oneshot::channel::<Result<Vec<ModeStateStatus>, String>>();
    pool.tx
        .send(PoolRequest::StateStatus { reply: reply_tx })
        .map_err(|e| format!("failed to send state status request: {e}"))?;
    match tokio::time::timeout(Duration::from_secs(60), reply_rx).await {
        Ok(Ok(result)) => result,
        Ok(Err(_)) => Err("state status reply channel closed".to_string()),
        Err(_) => Err("state status request timed out after 60s".to_string()),
    }
}

#[cfg(test)]
mod router_mini_tests {
    use super::*;

    /// router- 前缀过滤：固定名命中（大小写不敏感），普通模型名不命中。
    #[test]
    fn router_prefix_filter() {
        let yes = |name: &str| is_router_model_file(Path::new(name));
        assert!(yes("router-0.1B-int8.st"));
        assert!(yes("ROUTER-test.safetensors"));
        assert!(!yes("rwkv7-3B-int8.st"));
        assert!(!yes("rwkv7-7B-int8.st"));
        // 无连缀前缀（routerX）不是路由模型。
        assert!(!yes("routerx.st"));
    }
}

#[cfg(test)]
mod special_marker_tests {
    use super::*;

    /// 正常文本必须原样返回（含单独的 `<`，不误伤数学/代码文本）。
    #[test]
    fn keeps_plain_text() {
        assert_eq!(
            strip_special_markers("普通正文，含 a < b。"),
            "普通正文，含 a < b。"
        );
        assert_eq!(strip_special_markers(""), "");
    }

    /// 单 token EOS 已由 `decode_step` 拦截；这里兜「拆成多 token」的泄漏。
    #[test]
    fn cuts_at_special_marker() {
        assert_eq!(strip_special_markers("正文<|end|>"), "正文");
        assert_eq!(strip_special_markers("正文<|endoftext|>尾巴"), "正文");
    }

    /// 标记在开头 → 空串（不能把标记本身当正文）。
    #[test]
    fn marker_at_start_yields_empty() {
        assert_eq!(strip_special_markers("<|end|>正文"), "");
    }

    /// 合法尖括号组合 `<x>` / `<<` 不受影响（只认特殊标记本身）。
    #[test]
    fn does_not_cut_regular_angle_brackets() {
        assert_eq!(
            strip_special_markers("见 <div> 与 << 移位"),
            "见 <div> 与 << 移位"
        );
    }

    /// `✿…✿` 控制样式片段成对删除；剩下的孤立 `✿` 也是控制残渣，一并清掉
    /// （实测句尾单发 `答案：ZX17✿`，成对规则抓不到）。
    #[test]
    fn strips_marker_spans() {
        assert_eq!(
            strip_marker_spans("摘要正文。✿reverse_i_line274✿后续句子。"),
            "摘要正文。后续句子。"
        );
        assert_eq!(strip_marker_spans("答案：ZX17✿"), "答案：ZX17");
        assert_eq!(strip_marker_spans("✿开头残渣正文"), "开头残渣正文");
        assert_eq!(strip_marker_spans("无标记"), "无标记");
    }

    /// 训练数据风格的对话标记：与 `<|` 同类处理（实测 s4 吐过
    /// `</assistant>\n<user>`，被当成正文续写）。
    #[test]
    fn cuts_html_style_role_markers() {
        assert_eq!(
            strip_special_markers("本地推理\n</assistant>\n<user>\n你是资料问答助手"),
            "本地推理\n"
        );
        assert_eq!(strip_special_markers("正文<user>继续"), "正文");
        assert_eq!(strip_special_markers("正文<assistant>继续"), "正文");
    }

    /// 角色标记 stop：嵌入在 token 中间（后面还跟正文）也必须命中。
    #[test]
    fn stop_role_marker_hits_when_embedded() {
        let stops = vec!["\n\nUser:".to_string(), "User:".to_string()];
        assert_eq!(
            match_stop("正文\n\nUser:(请续写第3版", &stops).as_deref(),
            Some("\n\nUser:")
        );
        assert_eq!(match_stop("正文\n\nUser", &stops), None);
        assert_eq!(match_stop("正文里的 Users 很多", &stops), None);
    }

    /// 围栏不能命中开头；chat 分隔符后带有多余字节时仍然停止。
    #[test]
    fn stop_non_role_only_matches_suffix() {
        let stops = vec!["\n```".to_string(), "\n\n".to_string()];
        assert_eq!(match_stop("\n```json", &stops), None);
        assert_eq!(match_stop("正文\n```", &stops).as_deref(), Some("\n```"));
        assert_eq!(match_stop("正文\n\n", &stops).as_deref(), Some("\n\n"));
        assert_eq!(
            match_stop("正文\n\n下一句", &stops).as_deref(),
            Some("\n\n")
        );
        let tool = vec!["</tool_call>".to_string()];
        assert_eq!(
            match_stop("{}</tool_call>多余", &tool).as_deref(),
            Some("</tool_call>")
        );
    }
}

#[cfg(test)]
mod replay_seed_tests {
    use super::*;

    #[test]
    fn host_sampling_preserves_full_sort_ties_and_top_p() {
        let logits: Vec<f32> = (0..1024).map(|x| (x % 101) as f32 / 10.0).collect();
        let probabilities = softmax(&logits);
        let mut ranked: Vec<_> = probabilities.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for k in [1, 8, 50, 1024, 2048] {
            for top_p in [0.1, 0.6, 1.0] {
                let mut total = 0.0_f32;
                let mut cdf = Vec::new();
                for &(id, p) in ranked.iter().take(k) {
                    total += p;
                    cdf.push((id, total));
                    if total >= top_p {
                        break;
                    }
                }
                for seed in [0, 42, 117, 12345, u32::MAX] {
                    let sample = u01(seed) * total.min(1.0);
                    let expected = cdf.iter().find(|v| v.1 >= sample).unwrap().0;
                    assert_eq!(
                        sample_token(&logits, 1.0, top_p, k, &[], 0.0, 0.0, 1.0, seed),
                        expected as u32
                    );
                }
            }
        }
        assert_eq!(
            sample_token(&[0.0, 1.0], 1.0, 0.6, 0, &[], 0.0, 0.0, 1.0, 42),
            1
        );
    }

    #[test]
    fn replay_seeds_are_exact_and_do_not_advance_live_sampling() {
        let mut counter = 1;
        let base = seed_base();
        assert_eq!(request_seed(None, &mut counter), base.wrapping_add(1));
        for seed in [42, 117, 42] {
            assert_eq!(request_seed(Some(seed), &mut counter), seed);
        }
        assert_eq!(request_seed(None, &mut counter), base.wrapping_add(2));
        counter = u32::MAX;
        assert_eq!(request_seed(None, &mut counter), base.wrapping_sub(1));
        assert_eq!(counter, 0);
    }
}

#[cfg(test)]
mod json_stop_tests {
    use super::*;

    #[test]
    fn stops_after_first_balanced_object() {
        let text = "{\"kind\":\"search\",\"steps\":[],\"query\":\"金价\"}后面的正文";
        let range = first_json_object_range(text).expect("应找到完整对象");
        assert_eq!(
            &text[range],
            "{\"kind\":\"search\",\"steps\":[],\"query\":\"金价\"}"
        );
    }

    #[test]
    fn ignores_braces_inside_strings_and_prose() {
        let text = "说明 {不是对象} 然后 {\"query\":\"a } b\",\"steps\":[]}尾巴";
        let range = first_json_object_range(text).expect("应找到第二个对象");
        assert_eq!(&text[range], "{\"query\":\"a } b\",\"steps\":[]}");
    }

    #[test]
    fn returns_none_for_incomplete_or_missing_object() {
        assert_eq!(first_json_object_range("{\"kind\":\"search\""), None);
        assert_eq!(first_json_object_range("没有 JSON"), None);
    }

    #[test]
    fn fence_end_requires_complete_object_and_close_fence() {
        let closed = "```json\n{\"kind\":\"qa\",\"steps\":[]}\n```";
        assert_eq!(fence_end(closed), Some(closed.len()));
        // 尾部空白截掉但保留围栏
        let trailing = "```json\n{\"kind\":\"qa\"}\n```\n";
        assert_eq!(fence_end(trailing), Some(trailing.trim_end().len()));
        // 对象完整但没有闭栏：不停止（让上层走 max/eos）
        assert_eq!(fence_end("```json\n{\"kind\":\"qa\"}"), None);
        // 闭栏不完整
        assert_eq!(fence_end("```json\n{\"kind\":\"qa\"}\n``"), None);
        // 闭栏后还有解释
        assert_eq!(fence_end("```json\n{\"kind\":\"qa\"}\n```解释"), None);
        // 裸 JSON（v2 形态）不触发围栏停止
        assert_eq!(fence_end("{\"kind\":\"qa\",\"steps\":[]}"), None);
    }
}
