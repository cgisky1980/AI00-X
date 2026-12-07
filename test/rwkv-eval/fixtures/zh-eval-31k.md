# 2026-11-25 本地推理特殊标记治理与多场景评测-实施记录

> 承接 `参考/2026-11-24-本地章节扩写与工作流打磨-实施记录.md`。本轮目标：
> 继续打磨 agent 工作流，重点仍是本地 RWKV 推理；多场景、多轮次跑评测。

## 1. 缺陷（实跑定位，非推断）

对 3B int8（RTX 2080 Ti）跑 `node test/rwkv-eval/eval.mjs --trials=6 --only=s4,s1`：

- `s1_compose` 6/6；
- `s4_recall` 3/6，失败三形态：

| 试次 | 模型输出（截断） | 性质 |
| --- | --- | --- |
| t3 | `本地推理引擎\n<|end|` | 特殊标记被当正文返回 |
| t0 | 复读材料首句 | 长重复材料洗掉状态信号 |
| t5 | `答案：ZX45Q8 BF` | 码内插空格，近似命中（`needs=1`） |

根因（`client/src/apps/desktop/src/rwkv_llm.rs`）：

1. `decode_step` 采样后**先** `acc_ids.push(id)`，`post_sample` 只做 stop **字符串后缀**
   匹配；`PoolEngine` 没有 EOS id 集合 → 特殊 token 无法作为结束信号。
2. `finalize_task` 只按 `hit_stop` 截断，特殊标记原样进 `Done.text`。
3. 词表实测（`.ai00-x-dev/models/rwkv/vocab.json`）**没有任何 `<|…|>` 单 token 词条**：
   `<|end|>` 是模型用普通字符拼出来的；同理还会拼训练数据里的
   `</assistant>` / `<user>`（v1 后实测出现）。

## 2. 实现

### 2.1 引擎：EOS id 判定（`rwkv_llm.rs`）

- `PoolEngine.eos_ids`：建引擎时用 `tokenizer.encode("<|end|>")` /
  `"<|endoftext|>"` 求 id，**仅收录单 token 词条**；词表不含则空集（向后兼容，
  本机 3B 词表即空集，日志 `[rwkv] eos token ids: []`）。
- `decode_step`：采样命中 EOS → `feed_token = id`、`finish_pending = true`，
  **不 push / 不进 hist / 不 emit**；下一轮「补喂末 token」把状态推进到结束再回收。
  省掉 EOS 之后的空转解码，也不再把标记写进正文。

### 2.2 引擎：特殊标记兜底（`rwkv_llm.rs`）

`strip_special_markers`：最终文本从最早出现的标记处截断，标记集 =
`<|` / `</assistant>` / `</user>` / `<assistant>` / `<user>`；`finalize_task`
在 stop 截断之后调用。正常 `<div>` / `<<` 不受影响（单测覆盖）。

### 2.3 流式：标记前缀扣留（`ai_gateway.rs` `safe_emit_len`）

已发出的 token 无法撤回，所以流式路径要在 **发送前** 扣住正在拼标记的尾部：
尾部是任一标记的前缀（`<` / `<|` / `</a` / `<us` …）就先不发，下一 token 证明
不是标记再补发。生成结束仍残留时由 `Done.text`（已 strip）补发。

### 2.4 引擎：角色标记 stop 改为「出现即命中」（`rwkv_llm.rs` `match_stop`）

`s3/s8` 实测漏出 `…\n\nUser:(请续写第3版…`：3B 的单个 token 一次吐出
`User:(请续写…`，缓冲**结尾**不等于 `User:`，旧 `ends_with` 判定失败。
新规则：**以 `:` 结尾的 stop（角色标记）用 `contains`**，其余（`\n\n`、
`\n``` `）保持 `ends_with`——工具轮闭合围栏不能改成 contains，否则开头围栏
会被当结束、整轮工具调用为空。`finalize_task` 的 `rfind` 截断与之一致。

### 2.5 可观测性：SSE usage 曝光前缀缓存命中数（`ai_gateway.rs`）

`local_top_k`/缓存命中此前只进宿主统计，SSE 里恒 0，外部无法断言缓存是否生效。
新增 `sse_usage_cached`（OpenAI `prompt_tokens_details.cached_tokens`），本地普通
路径写入真实命中数；`sse_usage` 保留为 0 的旧行为（工具轮等）。

### 2.6 评测扩充（`client/test/rwkv-eval/eval.mjs`）

| 场景 | 判据 | 目的 |
| --- | --- | --- |
| `s8_session_cache` | 同 sid 三轮（起始带 assistant 回避 Instruction 格式），第 2/3 轮 `cached_tokens > 0`；输出非空、无角色标记、无特殊标记 | 钉内容寻址前缀缓存（推理优化）命中且不串味 |
| `s9_parallel_isolated` | 4 路并发、各自材料/暗号；每路只能含自己的暗号 | 钉批量 prefill / 并发解码状态隔离 |
| `s4` 诊断字段 | `needs` = 输出与暗号的窗口编辑距离 | 量化「近似命中」，不参与通过判据 |
| 泄漏判据 | `s1/s4/s8/s9` 统一 `hasSpecialLeak`（`<|` 与 `<assistant>`/`<user>` 系） | 防止换形态后漏检 |
| `chat(topK)` | 请求体 `top_k` 覆盖 | 同进程配对 A/B |

## 3. 验证

### 3.1 逐版对照（每轮 `--trials=8`，真实网关）

| 版本 | s1 | s2 | s3 | s4 | s5 | s6 | s7(诊断) | s8 | s9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1：EOS/strip/流式扣留/usage | 8/8 ×3 | 8/8 ×3 | 8/8,7/8,8/8 | 6/8,5/8,4/8 | 8/8 ×3 | 8/8 ×3 | 2/8,5/8,0/8 | 7/8,8/8,8/8 | 8/8 ×3 |
| v2：+匹配角色标记 contains | — | — | 8/8,8/8 | 4/8,4/8 | — | — | — | 8/8,8/8 | — |
| v3：+HTML 标记剥离/扣留/判据 | 8/8,8/8 | 8/8,8/8 | 8/8,8/8 | 4/8,2/8 | 8/8,8/8 | 8/8,8/8 | 2/8,2/8 | 8/8,8/8 | 8/8,8/8 |

- **特殊标记泄漏：v1 起 0 次**（v1–v3 共 7 轮 × 8 场景，含 `<|` 与
  `</assistant>` / `<user>`）；修改前 6 次 s4 里出现 1 次 `<|end|`。
- **角色标记嵌入漏出**：v1 仍出现（s3 一次、s8 一次），v2 起 0 次。
- `s7_write_tool`（诊断项，生产不走 3B 写文件）维持 0–5/8 的高方差，未处理。

### 3.2 长文召回失败结构（v3，两轮 16 次）

| 形态 | 次数 | 说明 |
| --- | --- | --- |
| `needs=1`（差 1 字符/空格） | 4 | 前缀 `ZX45Q` 常正确，尾部随机 3 字符错 1 |
| `needs=2–4` | 3 | 尾部多/少字符，或缺分隔符 |
| 复读材料 / 乱码 | 4 | 状态被 60 句近重复材料洗白 |
| 通过 | 6 | — |

结论：剩余失败主要是**高熵随机码的逐字符保真**与**重复材料下的状态衰减**，
不是停止/标记类缺陷；生产链路（`ai00_local_compose` / `text/summarize`）已有
内容质量门与 focus 证据补录兜底。

### 3.3 采样档配对扫描（同材料同状态，仅 `top_k` 不同，n=25）

| top_k | 召回 | 与 k=5 的配对差 |
| --- | --- | --- |
| 3 | 15/25 | 5:5（无差） |
| **5（默认）** | **15/25** | — |
| 8 | 9/25 | k5 优 9 : 3（McNemar 边缘显著） |
| 12 | 14/25 | 6:5（无差） |

另一次 n=10 扫描里 k=8 反而 8/10——样本小，纯采样噪声。**维持默认 5**，
不改任何采样默认档（工具轮仍贪心）。

### 3.4 质量门与单测

- `cargo fmt --all`、`cargo clippy --all-targets -- -D warnings`：0 警告。
- 新增纯函数单测 6 个（`strip_special_markers` 5 例、`match_stop` 2 组），
  另有网关 `safe_emit_len` 标记扣留 3 例。
- **环境限制**：`cargo test --release -p ai00-x-desktop` 在本机链接期 rustc 崩溃
  （`STATUS_ILLEGAL_INSTRUCTION` / `0xc0000409`），与代码无关；改用独立
  `rustc -O` 编译同源函数跑全部断言，均通过（临时文件已删除）。

## 4. 提交

- （本条提交）：EOS 判定 + 特殊标记剥离/扣留 + 角色标记 stop + SSE cached_tokens
  + 评测 s8/s9/needs/泄漏判据。

## 5. 遗留

1. `s7_write_tool` 高方差（0–5/8）：3B 的 write 参数正文质量差；生产已改
   `ai00_local_compose`（宿主落盘），不影响交付，保留为诊断项。
2. `s4` 高熵码召回约 4–6/8，属 3B 状态容量与 int8 精度上限；如需提升，
   应走「宿主确定性摘录」（summarize 的 focus 证据已这么做），而非调采样。
3. 7B 本地模型本轮未测（权重在，未加载）。

## 6. 追加：summarize 截断收尾（同日，生产工具链路实测）

### 6.1 发现

对 `/ai00-internal/text/summarize` 跑四种真实形态（3k 字短文 / 12k 字长文 map-reduce /
无 focus / focus 未命中），修复前 3/4 返回 `degraded=true` 且 `summary` 是
**原文前 500 字**（`材料sum-…：` 开头）：

| 场景 | 修复前 | 说明 |
| --- | --- | --- |
| 3k + focus | 15.5s，degraded，原文截断 566 字 | 模型写到 `max_tokens`（1000）未收尾，整段被丢 |
| 12k + focus（map-reduce） | 25.9s，degraded，原文截断 667 字 | 同上（reduce 段） |
| 3k 无 focus | 15.8s，degraded，原文截断 500 字 | 同上 |
| focus 未命中 | 2.5s，正常 101 字 | 模型自然收尾 |

根因：`quality_gate(text, hit_len=true)` 对「没落在句末标点」判截断，旧代码把这段
**可用的**模型摘要整个丢弃，退化成原文截断——信息密度骤降。

### 6.2 修复

`web_extract.rs` 新增 `trim_to_last_sentence` + `accept_summary`：仅当失败原因包含
`hit_len` 时，按**最后一个句末标点**剪断再判一次门；通过就采用，其余问题
（过短/复读/角色残渣/JSON 残渣）仍然拒绝。单次、map 分块、reduce 三处共用；
`degraded` 标记只在真正降级时置位。

### 6.3 复测（新二进制，同脚本）

| 场景 | 修复前 | 修复后 |
| --- | --- | --- |
| 3k + focus | 15.5s · degraded · 原文截断 | **3.4s · 正常 · 127 字模型摘要 + 原文摘录** |
| 12k + focus（map-reduce） | 25.9s · degraded · 原文截断 | **13.1s · 正常 · 246 字** |
| 3k 无 focus | 15.8s · degraded · 原文截断 | **2.8s · 正常 · 110 字** |
| focus 未命中 | 2.5s · 正常 | 2.2s · 正常（无摘录） |
| 30k + focus（8 块，新场景） | — | 32.5s · 正常 · 291 字，暗号保留 |

五种场景全部 `passed`（内容断言含 focus 事实），无 `<|` / `<user>` 泄漏、无 U+FFFD。
另：本轮 4/6/8 路 compose 并行复测全部 ok（4 路 4.9–5.3s、6 路 4.8–6.8s、
8 路 6.0–6.1s），8 节单波 ≈6s，优于两波 4 路（≈10s）——契约仍写「最多 4 个并行」，
是否上调待与计划期约束一并评估。

## 7. 长文摘要：智能切块与分段合并（同日追加）

### 7.1 问题（实测）

`>6000` 字本来就走 map-reduce（4000 字/块并发 → reduce），但链路有四处硬伤：

| # | 问题 | 证据 |
| --- | --- | --- |
| 1 | 切块按字符，报告类文档从章节中间劈开、代码围栏从行内切断 | 4 个 `##` 章节：第 2 块从「段落内容…」中间开始；围栏与正文粘连 |
| 2 | 英文块摘要不出英文 | chunk 0/3、reduce 0/3 出英文，其余吐中文 |
| 3 | 合并后的长度不守 `max_length` | 要求 300 字，实测输出 2478 字 |
| 4 | 摘录兜底先放两条导语，focus 句被上限挤掉 | 英文 3k 摘录 201 字但暗号丢失 |
| 5 | `✿…✿` 控制片段漏进正文 | `✿reverse_i_line274✿`、`✿text0_length_XXX✿` |

### 7.2 实现

1. **智能切块**：启用 `text-splitter 0.30.1` 的 `markdown` feature，用 `MarkdownSplitter`
   （pulldown-cmark）按标题层级/段落/代码围栏/列表切；`merge_tiny_chunks` 把 <200 字
   碎片（孤立围栏）并入邻块。实测对照：

   | 文档 | MarkdownSplitter | 原 TextSplitter / 手工切 |
   | --- | --- | --- |
   | 4×`##` 章节（5.8k 字） | 2 块，均从 `##` 标题起 | 第 2 块从段落中间起 |
   | 含 5k 字代码围栏 | 围栏独立、代码整行切 | 围栏与正文粘连、行内切断 |
   | 中文报告 6 小节（8k 字） | 3 块，均从 `###` 起 | 从句子中间起 |
   | 纯文本/空行分段 | 与 TextSplitter 完全一致 | — |

2. **非中文文档专用路径**：不再逐块调用模型（英文块 0/3 出英文、10–20s/块），
   改为「逐块摘录（首句 + focus 句）→ 400 字关键句 → 一次『写成一段英文』重写」。
   探针：300–400 字输入 + 320 token → **3/3 英文、约 1s**；1200 字 → 2/3；
   600 token → 1/3。重写失败或汉字占比 ≥5% → 返回同语言摘录并标 `degraded`。
   非英文（俄语等，`looks_english` 判定）直接返回摘录，不强行翻英文。
3. **分块语言闸门**（中文长文路径保留模型 map-reduce）：块输出语言与文档不一致 →
   该块改用同语言摘录，避免污染合并输入。
4. **长度收口**：`cap_summary_length` 按句末把摘要收到 `max_length`；整段没有句末
   标点时硬切（实测英文重写吐过 704 字一句）。
5. **摘录优先级**：首句 → focus 命中句（≤2）→ 第二句。
6. **`✿…✿` 清理**：引擎 `finalize_task` 新增 `strip_marker_spans`（≤64 字成对删除）。

### 7.3 验证（8 场景 + 俄语，`/text/summarize` 真机）

| 场景 | 结果 | 延迟 | 备注 |
| --- | --- | --- | --- |
| EN 3k 重复材料 + focus | 英文 · 事实保留 · 238 字 | 5.9s | 摘录路径（重写跑偏自动回退） |
| EN 12k 变体材料 + focus | 英文 · 事实保留 · 365 字 | 3.8s | 同上 |
| EN 12k Markdown 报告 + focus | 英文 · 事实保留 · 157 字 | 4.4s | 一次重写成功 |
| EN 60k 变体材料（15 块）+ focus | 英文 · 事实保留 · 366 字 | 2.9s | 摘录路径 |
| EN 3k 无 focus | 英文 · 107 字 | 1.6s | 上限内 |
| ZH 3k 重复材料 + focus | 中文 · 事实保留 · 208 字 | 4.7s | 单次模型摘要 |
| ZH 12k 变体材料 + focus | 中文 · 事实保留 · 466 字 | 17.7s | map-reduce（1 块降级） |
| ZH 30k 变体材料（8 块）+ focus | 中文 · 事实保留 · 171 字 | 20.9s | map-reduce |
| RU 12k（俄语）+ focus | 俄语摘录 · 事实保留 · 406 字 | 36ms | 语言守卫：不强行翻英文 |

对照（改造前）：EN 12k 输出 2478 字（上限 8 倍）、EN 块摘要 0/3 英文、EN 长文
22–48s 仍拿中文；切块从章节中间劈开；EN 30k 最多 82s。

回归（`node test/rwkv-eval/eval.mjs --trials=8`）：s1/s2/s3/s5/s6/s8/s9 全 8/8，
s4 3/8（既有 2–6/8 波动区间），s7 3/8（诊断项）。

> 说明：英文路径的 `degraded=true` 表示「重写没通过语言闸门，返回同语言摘录」——
> 内容可用、事实不丢；这是当前 3B 在英文长文摘要上的能力边界（见 7.4）。

### 7.4 遗留

1. 3B 对英文长文的「摘要」任务语言遵循不稳定（2/4–3/4），已用「摘录 + 短重写」
   规避；若后续接入更强本地模型，可先按语言探测切回直接摘要。
2. 中文 map-reduce 的块摘要仍会撞 320 token 上限（部分块重试/降级），30k 约 39–56s；
   后续可做块级自适应 token 上限或块去重。
3. 日文等「汉 + 假名」文档会被 `is_cjk_text` 归入中文路径，输出可能是中文摘要；
   产品当前无日文诉求，留作已知限制。

### 7.5 1K 切块 + 并发 + 层级归并（用户口径追加）

用户口径：**分块不超过 1K，并发总结，块上限 32**。

实现：

- `SUMMARIZE_CHUNK_CHARS` 4000 → **1000**；`chunk_chars_for()` 自适应：40k 以内恒
  1K，更长按 **32 块上限**放大（200k → 4K/块，封顶 40–50 块）。
- 每块目标 100 字、`max_tokens` 160（原 150/320，约束 3B 跑偏的长尾）。
- map 并发：`join_all` 全量 → **按批 ≤12 路**（3B 16 槽，留 4 槽给其他本地请求）。
  注：曾记「12 路更慢」，实为同机玩游戏的 GPU 争用，已作废。
- **层级归并**：要点 >6 条且总长 >2000 字 → 每组 6 条先 reduce，最多 3 层，再最终
  reduce（30k → 31 块 → 6 组 → 最终；60k → 32 块 → 6 组 → 最终）。
- reduce 兜底（返回要点列表）也按 `max_length` 收口（此前 31 块列表 1716 字超限）。
- 真机实测块数：12k → 13 块、30k → 31 块、60k → 32 块（自适应 1875 字/块）。

验证（12 路并发，本机无其他负载）：

| 场景 | 块数 | 延迟 | 结果 |
| --- | --- | --- | --- |
| ZH 12k | 13 | 11.3s | 中文 · 事实保留 |
| ZH 30k | 31 | 56.8s | 中文 517 字 · 事实保留（6 组归并） |
| ZH 60k | 32（自适应） | 67.8s | 中文 · 事实保留 |
| EN 12k | — | 2.3s | 英文 · 事实保留 |
| EN 60k | — | 5.0s | 英文 · 事实保留 |
| RU 12k | — | 4ms | 俄语摘录 · 事实保留 |

代价与取舍：1K 粒度让 30k 中文文从 4K 块的 ~21s 涨到 ~57s（块数 8 → 31），换来的是
单块上下文更小、摘要更聚焦；EN/RU 走摘录路径不受影响（1–5s）。

## 8. 长上下文召回：基线 vs 摘要管线（同日追加）

口径：同一份长文埋唯一暗号，比较两条路能否把暗号带出来。

- **基线**：把全文直接丢给本地模型问答（`/llm/v1/chat/completions`，问「登记的暗号是什么」）。
- **新管线**：`/text/summarize` + focus（宿主机摘录兜底，摘要里必须含暗号）。

### 8.1 主电池（24 例：zh/en × 3k/12k × 针位 15%/50%/85% × 每格 2 例）

| 维度 | 基线直接问答 | 摘要管线 |
| --- | --- | --- |
| 总体 | **7/24（29%）** | **24/24（100%）** |
| zh | 4/12 | 12/12 |
| en | 3/12 | 12/12 |
| 3k | 5/12 | 12/12 |
| 12k | 2/12 | 12/12 |
| 针位 15% | 3/8 | 8/8 |
| 针位 50% | 3/8 | 8/8 |
| 针位 85% | 1/8 | 8/8 |

延迟：基线平均 2.0s；摘要管线平均 8.7s（3k 约 5s、12k 约 12s）。

### 8.2 20k 补充电池（4 例：zh/en × 针位 30%/70%）

| 语言 | 针位 | 基线 | 摘要管线 |
| --- | --- | --- | --- |
| zh | 30% | HIT | HIT |
| zh | 70% | HIT | HIT |
| en | 30% | miss（🌼 思考串） | HIT |
| en | 70% | miss（`🤨###`） | HIT |

zh 20k 摘要延迟 35–47s（31 块，8–12 路并发）；en 走摘录路径 2–6s。

### 8.3 结论

- 直接问答的召回随长度/针位下降（12k 仅 2/12、末尾 1/8），且英文更差——3B 的状态
  压缩与语言先验都靠不住。
- 摘要管线用**宿主确定性摘录**兜底，针位无关（15%/50%/85% 全中），28 例全保真。
- 代价是延迟（中文 12k 约 12s、20k 约 40s）；研究/问答链路应「先摘要再问答」，
  把事实传递交给摘录，而不是指望模型注意力。

### 8.4 固化回归

`test/rwkv-eval/eval.mjs` 新增 `s10_summary_recall`：12k 材料埋暗号（针位按试次轮换），
断言摘要必须含暗号且无特殊标记。首跑 6/6（15–22s/次）。

### 8.5 最终二进制全量回归（1K 切块 + 12 路并发）

`node test/rwkv-eval/eval.mjs --trials=8`：

| 场景 | 结果 | 说明 |
| --- | --- | --- |
| s1 生成 | 8/8 | |
| s2 本地工具轮 | 8/8 | 贪心 |
| s3 多轮 | 8/8 | |
| s4 直接长文召回 | 3/8 | 基线路径（模型注意力），符合 §8 预期 |
| s5 stop | 8/8 | |
| s6 坏输入 | 8/8 | |
| s7 write 工具 | 3/8 | 诊断项（生产不走 3B 写文件） |
| s8 会话缓存 | 8/8 | |
| s9 4 路并发隔离 | 8/8 | |
| **s10 摘要保真** | **8/8** | 生产召回路径 |

结论：1K 切块 + 12 路并发 + 层级归并未引入回归；长文召回的生产路径（s10）稳定
8/8，直接问答（s4）依旧是基线短板——两条路径的差距与 §8 的 24 例对照一致。

## 9. 长文总结的路径形态 + 问答型工具终答直出（2026-11-26）

### 9.1 动机（两条实测缺陷）

1. **长正文塞不进工具参数**：12k 正文让 3B 自己写进 `ai00_text_summarize.text`
   的 JSON 里，转义/截断/复读都出现过。路径形态只需几十 token，文件读取交给
   宿主（同 `ai00_local_compose` 的「模型不搬运正文」教训）。
2. **终答转述不可靠**：摘要成功后 3B 再把摘要讲一遍，端到端 8 例只有 2/8 合格
   （漏值、自述正则、英文乱码）。工具输出本身就是要给用户的摘要，转述没有信息增益。

### 9.2 实现

- **宿主双入参**（`internal_api.rs`）：`POST /ai00-internal/text/summarize` 接受
  `text`，或 `path` + `cwd`。`resolve_read_target`（`web_extract.rs`）相对路径拼
  cwd、canonicalize 后必须落在 cwd 内、必须是文件；`read_file_capped` 限 8MB /
  20 万字符，空文件与超限都回 400。
- **插件只暴露 `path`**（`dsh-plugins/tools/src/index.js`）：`cwd` 不进 schema，
  执行时用 `ctx.workingDirectory.ensure(exec.agent)` 解析会话工作目录（与
  `ai00_research_collect` 同一既有做法）——3B 不必手抄长路径，也没有 cwd 对象
  可以嵌套。
- **参数形状修复**（`ai_gateway.rs` `flatten_nested_arguments`）：3B 会把其余参数
  整体嵌进某个键（实测 `{"focus":{"path":"…","max_length":100}}`），此时把已知
  参数提到顶层并丢掉容器键；形状正常则原样返回。
- **问答型工具直出**（`ai_gateway.rs` `answer_tool_completion`）：工具集全为本地
  闭环终答工具、且最后一条成功结果是 `ai00_text_summarize` 时，hybrid 循环不再跑
  下一轮模型，直接以工具输出（≤4000 字）收尾。
- **契约**（`promptParts.ts` / `workbench_api.rs` 两份副本，逐字一致）：规则 6 改为
  「长文件用 `ai00_text_summarize` 传 `path`（+ 同一个 `focus`），宿主从工人工作
  目录读取；不要把长正文塞进参数」。门禁 `check-workbench-contract.mjs` 通过。

### 9.3 新增评测场景

| 场景 | 判据 |
| --- | --- |
| `s11_summary_path` | 12k 文件（暗号埋 50% 位）+ `{path, cwd, focus}`：摘要含暗号、无特殊标记；`../` 越权必须 400 |
| `s12_summary_tool_args` | 生产入口（`ai00-auto` + 仅 summarize 工具）：3B 必须用 `path` 指文件、不内联正文；focus 只作诊断 |
| `s13_answer_tool_direct` | messages 已带 summarize 结果：终答必须与工具输出逐字一致，且 <3000ms（证明未调模型） |
| `s14_plugin_seam` | 真实加载 `@ai00-x/dsh-tools` 插件，按引擎 ctx 注册后用 `{path}` 调宿主：摘要含暗号、schema 不含 `cwd`、越权路径被拒 |

### 9.4 结果（最终二进制）

| 场景 | 结果 | 备注 |
| --- | --- | --- |
| s11 路径形态 | 8/8 | 19–25s/次（12k → 13 块 × 12 路并发）；越权全部 400 |
| s12 工具参数 | 9/10 | 加「brief 路径纠偏」后 9/10；残余失败是 3B 把路径复读成带 `.txt` 后缀的假路径（形似合法，宿主不猜） |
| s13 问答型直出 | 8/8 | 1–2ms（模型零调用） |

s12 的路径纠偏（`apply_summary_path_hint`）实测覆盖三类坏参数：空 `path`、
无已知后缀的复读串、以及 `{"text":"hello"}` 这类短占位 + 坏路径；提示值取自
brief 里点名的文件（`hinted_file_path`，分隔集**不含 `:`**，否则 Windows 盘符
被拆掉）。纠偏日志（实机）：
`repaired ai00_text_summarize path "C:\…\ai00x-" -> C:\…\s12-1-6ad7ae\long.md`。

全量回归 `--trials=8`（同二进制，含新增场景）：

| 场景 | 结果 | 说明 |
| --- | --- | --- |
| s1 生成 | 8/8 | |
| s2 本地工具轮 | 8/8 | |
| s3 多轮 | 8/8 | |
| s4 直接长文召回 | 7/8 | 基线路径（模型注意力），逐轮波动见 §8 |
| s5 stop | 8/8 | |
| s6 坏输入 | 8/8 | |
| s7 write 工具 | 2/8 | 诊断项（生产不走 3B 写文件）；失败均为「content 缺标题」 |
| s8 会话缓存 | 8/8 | |
| s9 4 路并发隔离 | 8/8 | |
| s10 摘要保真 | 8/8 | 生产召回路径；本轮 20–63s（同机负载较上一轮重） |
| s11 路径形态 | 8/8 | 新增 |
| s12 工具参数 | 9/10 | 纠偏后；残余失败形态见上 |
| s13 问答型直出 | 8/8 | 新增；模型零调用 |

同日复跑（03:2x，路径纠偏 + 归并重试 + 资源清单限时后的二进制，`--trials=8`）：
s1/s2/s3/s5/s6/s8/s9/s10/s11/**s12**/**s13** 全 8/8，s7 6/8（诊断项），s4 2/8。
s12 从 9/10 升到 8/8（短占位 text 不再挡住路径纠偏）；s4 是直接长文召回基线，
跨轮波动大（3/8 → 6/8 → 7/8 → 2/8），与 §8「模型注意力不可靠」的结论一致。

插件接缝（s14，`--trials=6`）：6/6，单次 4–6s（3k 单次路径）。这是此前唯一没被
覆盖的接缝——插件 `execute` 里的 `workingDirectory.ensure` + `{path}` 打宿主路由；
s11 只测宿主、s12 只测网关发出的参数，s14 把三者串起来。

### 9.5 大文件边界（路径形态，一次性探针）

| 材料 | 块数 | 延迟 | 暗号 | degraded |
| --- | --- | --- | --- | --- |
| 40k | 33 | 155.8s | 命中 | false |
| 80k | 33 | 151.7s | 命中 | true（最终归并未过质量门 → 要点列表，按 max_length 收口） |

两点观察：

- `chunk_chars_for()` 的 32 是**目标块数**，语义切分（标题/段落边界）会让实际块数
  偏离目标：重复段落材料是 33 块，但**标题密集**的真实文档（本实施记录、80k）实测
  **48 块**——按 12 路并发多跑一整批，延迟翻倍。已改为 `split_capped()`：块数超限
  就放大单块上限重切（纯 CPU、最多 4 次迭代），80k 实测 48 → **28 块**；
  单块变大只让块摘要略长，代价远小于多跑一批 GPU。
- 本轮同机负载较 §7.5 重（12k 摘要 20–63s，上一轮 13–23s），块级质量门重试明显增多；
  80k 的最终归并容易在 3B 上退化（`degraded=true`）。现在降级不再是编号列表：
  `join_points()` 去编号、分号连接、按预算截断成一段（每点保留），仍标 degraded。

补充实测（中性 80k：AGENTS.md 重复，无「暗号」干扰）：28 块、171s、暗号命中、
`degraded=true`（最终归并两次都没过门 → 一段式要点拼接）。此前用实施记录本身做
材料时 80k 一度 hit=false，原因是文中大量「暗号」字样让 focus 摘录命中无关句，
属测试材料污染，不是产品回归。

### 9.6 已知限制

- s12 的残余失败是 3B 把长路径复读到截断、或复读成带 `.txt` 后缀的假路径；
  前者参数 JSON 破损（无必填参数的工具不做破损抢救，避免瞎猜），后者形似合法
  路径、宿主不猜；生产上以工具错误返回给模型重试。
- focus 只在 1/6 例出现——3B 常省略可选参数；长文召回保真仍依赖调用方显式传
  `focus` 的契约（规则 6），不能指望模型自己想起来。
- 路径形态要求 `cwd` 是真实存在的目录（引擎解析的工作目录），文件必须在其中；
  这是有意的越权守卫，不提供任意路径读取。

## 10. 启动卡顿：资源清单拉取（2026-11-26 实修）

### 10.1 现象与根因

现象：打开应用后加载页长时间停在「检查资源组件...」，控制台报
`https://huggingface.co/cgisky/ai00-x/resolve/main/resources/resources-manifest-windows-x86_64.json: HTTP 404`。

实测四条清单地址（curl，连接 5s / 总 8s）：

| 地址 | 结果 |
| --- | --- |
| ModelScope `…/resources/resources-manifest-windows-x86_64.json` | 404（834ms） |
| hf-mirror | 404（620ms） |
| huggingface.co 直连 | 超时（国内不可达） |
| GitHub `releases/latest/download/…` | 302 → 404（最新 release **没有**资源清单资产，只有 loader.zip / AppImage.sig / deb.sig） |

根因有两层：

1. **发布缺口**：最新 release 没有 `resources-manifest-<os>-<arch>.json`，模型仓库
   `resources/` 下也没有 → 清单拉取必然失败（不影响已装机器，但资源更新检测失效）。
2. **启动阻塞**：`resources_check` 无条件先拉远端清单，旧实现按 GitHub→ghproxy→
   国内镜像的顺序、连接 15s / 单条 20s，最坏要一两分钟，加载页因此看起来「卡死」。

### 10.2 修复（`resource_manager.rs`）

- 清单候选顺序按国内可达性排：**MS → hf-mirror → HF → GitHub → 三个 ghproxy**；
  连接超时 15s → 5s、单条 20s → 8s。
- `resources_check` 增加**整体 10s 预算**（`MANIFEST_FETCH_BUDGET_SECS`），超时/失败
  走 `local_check()`：按 `resources-manifest.json` 的本地安装记录返回全部 ok，
  启动放行；本地记录为空（首装）仍报错——没有清单就不知道要下载什么。

### 10.3 验证（本机 release exe）

进程启动 02:34:33 → `[resources] remote manifest unavailable (… gh-proxy.com …)`
02:35:13 → 02:35:14 进入模型检查（3 个 host 测速约 2s）→ 02:35:16 运行时初始化完成，
CDP 出现 `main/` 与 loader 两个页面，主窗口正常。

结论：启动不再被资源清单拖死（此前同一网络下会停在「检查资源组件...」到超时链跑完）。
遗留：发布流水线需补发 `resources-manifest-<os>-<arch>.json` 到 release 与
ModelScope/HF 的 `resources/` 下，否则资源更新检测与首装下载仍不可用（本机已装资源
不受影响）。

### 10.4 补发清单与资源（完整一致发布）

三处版本不一致（镜像 main 17MB / dist main 21.5MB / 旧清单 22.4MB；release 无 zip），
经确认按当前 `dist/` 重建一套一致的再发布：

- 重建 `dist/main.zip`（含最新前端契约修复）：21,280,356 B / sha `5e61edf5…`
- 重新生成 `resources-manifest-windows-x86_64.json`（manifestVersion `202611251854`）：
  | key | size | sha256 |
  | --- | --- | --- |
  | main | 21,280,356 | 5e61edf5ebb9d1ca86a5966fc3bcc4341c192232f1faf11239081b50c7b4f988 |
  | underlay | 4,062,130 | 57999a6372bfc5d5dc619a08296bf179cae8c293469241c16533e6fc4f81ef67 |
  | sounds | 107,184,535 | 27f4a9ff413fb3440a0f9bba0305dfcac5a583528f98c464484e4681d8b39ad7 |
  | runtime | 1,256,580,275 | 45f1b05ca8284d416e1994d88d6db5d274a45539b0409e2ad895fb086a7418d3 |
- 上传结果：
  - ModelScope / HuggingFace `resources/`：清单 + 四个 zip 全部就位（`ModelScope push done`
    / `HuggingFace push done`）。
  - GitHub release v0.1.2（latest）：清单 + 四个 zip 全部就位（runtime 1.25GB 实测
    range 请求 206）。
- 校验（实拉）：
  - 三处清单 URL 均 200，内容与本地逐字一致（MS / hf-mirror / GitHub latest）。
  - MS 下载 `main.zip`：21,280,356 B / sha `5e61edf5…` ✓；`underlay.zip`：
    4,062,130 B / sha `57999a63…` ✓。
  - GitHub release 的 runtime 资产：range 请求 206（1.25GB 可下载）。
- 客户端端到端（本机重启实测）：`resources_check` 命中新清单（MS 优先），main/runtime
  判为 missing → 下载 → sha 校验 → 安装（main 03:42:50、runtime 03:44:06；1.25GB
  约 76s，hf-mirror 实测 ~16MB/s）；本地状态记录 main `5e61edf5…` / runtime
  `45f1b05c…` / sounds `27f4a9ff…`，主窗口正常打开。
- 工具修复（提交 `5460dd1f`）：`sync-models.py` 现在会上传
  `resources-manifest-*.json`；`--only-resources` 不再回写线上模型清单（本地那份只是
  运行时缓存）。
- 影响：已装机器下次启动会按新清单各更新一次（main/underlay/runtime，MS 优先）；
  旧镜像文件 `resources/runtime-b10369-cuda-12.4.zip`（736MB）仍在但未被清单引用，
  后续可清理。

## 11. 只读工人接入长文总结（2026-11-26）

### 11.1 动机

`local_reader` 是最常派发的叶子工人，但此前工具只有 `read/glob/grep/read_image`。
长文（>6k 字）整篇 `read` 进 3B 上下文的事实召回只有 ~30%（§8 基线实测），而宿主
`/text/summarize` 的 map-reduce（1K 块 / 32 块上限 / focus 证据）才是可靠通道；
工具本身是只读的，给叶子工人不破坏边界。

### 11.2 改动（`client/src/crates/agent-host/src/dsh_manager.rs`）

- `worker_denied_tools`：新增 `keeps_summarize = worker == "local_reader"`，从 deny
  集合中放行 `ai00_text_summarize`；其余 `ai00_*`（web_extract / local_compose /
  plan_* / task_* 等）仍禁。
- 默认工人 `DEFAULT_WORKER_LOCAL_READER_MD`：description 改为「…长文总结/检索内容
  （RWKV 本地，工具 read/glob/grep/read_image + ai00_text_summarize）」；正文加
  「长文件 / 要事实 → 直接 `ai00_text_summarize`（path + focus），不要先整篇 read」。
- 迁移：`WORKER_SEED_VERSION` 5 → 7，`migrate_seeded_workers` 列表加入
  `local_reader.md`；`migrate_worker_md` 对 local_reader 做两处替换——正文标记句
  （`Use only glob/grep …`）与 description 行；用户改过的正文不命中标记句，保持原样。
- 契约同步（`promptParts.ts` / `workbench_api.rs` 双副本）：规则 2 的工人档说明改为
  「`local_reader` = read/glob/grep/read_image + ai00_text_summarize (long files)」，
  让编排者在派发阶段就知道长文事实可交给只读工人；`check-workbench-contract.mjs`
  与 `pnpm run type-check:web` 均通过。

### 11.3 验证

- `cargo fmt --all`、`cargo clippy --release -p ai00-x-agent-host --all-targets --
  -D warnings`：0 警告。
- 单测：`cargo test --release -p ai00-x-agent-host local_reader` → **2 passed**
  （`local_reader_keeps_summarize_tool` 断言 deny 不含 summarize、仍含
  `ai00_plan_write`；`migrates_local_reader_default_body` 断言迁移出新描述、保留
  `model: rwkv-local`、自定义正文不动）。
- `cargo build --release` 6m42s 成功（期间一次 `cargo test -p ai00-x-desktop`
  触发已知的 rustc codegen 崩溃 `0xc000001d`，与代码无关，见 §3.4）。
- 真机重启（新二进制）：
  - `agent-workers/.seed-version` = **7**；
  - `agent-workers/local_reader.md` description 与正文均已是新文案；
  - `profiles/ai00x/cordis.patch.yml` 的 `ai00x-local-reader` 块 description 为新
    文案、persona 含 summarize 引导，`mode: restrict` 的 deny 列表**不含**
    `ai00_text_summarize`（`ai00_web_extract`/`ai00_local_compose`/`plan_*` 等仍禁）。
- 回归：`node test/rwkv-eval/eval.mjs --trials=2 --only=s2,s13,s14` 全绿
  （s2 真实网关工具参数、s13 问答直出、s14 真实加载 dsh-tools 执行 summarize）。
- 模型是否真会调用仍取决于 brief 措辞；契约规则 6（长文件传 path + focus）已引导。

### 11.4 全场景回归（新二进制，`--trials=4`）

| 场景 | 结果 | 备注 |
| --- | --- | --- |
| s1 compose / s2 工具参数 / s3 多轮 / s5 stop / s6 坏输入 | 4/4 | 时延 1.5s / 0.5s / — / 0.4s |
| s8 会话缓存 | 4/4 | 第 2/3 轮 cached 3890–3892 |
| s9 4 路并发隔离 | 4/4 | 无串味（recall 2/4 为诊断） |
| s10 / s11 长文摘要（含路径形态+越权） | 4/4 / 4/4 | 12–23s |
| s12 3B 工具参数 / s13 问答直出 / s14 插件接缝 | 4/4 / 4/4 / 4/4 | s13 走宿主短路 1–2ms |
| s4 高熵召回 | 2/4 | 既有 2–6/8 波动区间（needs=1/8） |
| s7 写工具（诊断项） | 1/4 | 3B 写正文能力限制，生产不走 3B 写文件 |

结论：本轮改动（工人工具面/迁移/契约文案）未引入回归；全部生产链路场景 4/4。
修复 11.5 的 few-shot 规则后再次全量（含新增 s15）：s1/s2/s3/s5/s6/s8/s9/s10/
s11/s12/s13/s14 仍全部 4/4，s15 3/4（8 轮 7/8），s4 2/4、s7 2/4（既有诊断项）。

### 11.5 工具选择：让 3B 真的去调 summarize（s15 实测驱动）

新增评测 `s15_reader_tool_choice`：只读工人的真实工具面（read + ai00_text_summarize）
+ 真实 persona，brief 指向一份长文件要暗号。**基线 0/6 全选 `read`**——单靠
persona 里「长文件用 summarize」的说明无效；把 persona 改得更强硬
（"you MUST call ai00_text_summarize; do NOT call read"）也只到 1/6，且出现
`path=note.txt` 的幻觉（照抄 few-shot 固定样例）。

根因在网关的 few-shot 机制（3B 逐字模仿、末位示例几乎决定工具选择）：

1. `focus_tool()` 只按「图片 → 写 → grep/glob → 扩展名读」判意图；brief 里的
   `.md` 会命中「读文本」，read 的示例被排到末位 → 模型照抄 read。
2. `sample_string_arg()` 给 summarize 的 `path` 示例没有用 brief 里的完整路径
   （只认裸文件名），落到固定样例 `note.txt`，模型连路径一起照抄。

修复（`ai_gateway.rs`）：

- `focus_tool()` 新增「长文总结意图」分支（总结/摘要/概括/提炼/要点/关键内容/
  暗号/summarize…）：summary 工具在表内时 focus = `ai00_text_summarize`，其
  示例排到末位；工具表没有 summarize（编排者只读轮）时继续走原规则，s2 的
  grep 用例（brief 含「暗号」）不受影响。
- `tool_fewshot_block` / `sample_string_arg` 新增 `file_hint`（`hinted_file_path`）：
  summarize 的 `path` 示例回显 brief 点名的完整路径（含 Windows 盘符）。
- 单测 `focus_prefers_summarize_for_summary_brief`：有 summarize 时 focus 命中它，
  只有 read 时仍按扩展名落到 read（`cargo clippy --all-targets` 编译通过；
  desktop 测试二进制在本机链接期 rustc 崩溃，见 §3.4，未能执行）。

效果（同一 s15，真实网关）：**0/6 → 2/6（只加 focus）→ 7/8（focus + 完整路径示例）**；
剩余 1 次仍是 read。说明只读工人的 summarize 能力现在能被 3B 主动选中，
不再依赖编排者在 brief 里逐字点名工具。

## 12. 长文分节并行上限 4 → 8（2026-11-26）

### 12.1 依据

契约规则 9 原写「up to 4 calls in the same turn」，是上一轮未定稿的保守值。
用真实插件链路（`applyToolsPlugin` + `ai00_local_compose`，cwd 指向临时目录、8 个
不同章节）在**当前二进制**上实测 4 轮：

| 轮次 | 4 路单波 | 8 路单波 |
| --- | --- | --- |
| 1 | 4.1s · 4/4 | 5.4s · 8/8 |
| 2 | 2.4s · 4/4 | 4.8s · 8/8 |
| 3 | 2.2s · 4/4 | 3.8s · 8/8 |
| 4（重启后） | 2.4s · 4/4 | 4.3s · 8/8 |

8 节任务用 4 路上限要跑两波（≈4.4–8.2s），8 路单波 3.8–5.4s——**更快且少一轮
往返**；引擎 3B 有 16 槽，8 路（含单次重试最坏 16 路）不越界。全部 8/8 `ok`，
无空输出/退化。

### 12.2 改动

- 契约双副本（`promptParts.ts` / `workbench_api.rs`）规则 9：`up to 4 calls` →
  `up to 8 calls`；`check-workbench-contract.mjs`、`type-check:web` 通过。
- 插件 `ai00_local_compose` 的 description 同步「up to 8 parallel calls per round」
  （profile 是 `link:` 到 dev 源码，重启 sidecar 即生效）。

## 13. 孤立 ✿ 控制残渣清理（2026-11-26）

`s7/s4` 全量回归里捕获到 `答案：ZX17✿` 这类**单发** `✿`（成对片段规则抓不到）。
`strip_marker_spans` 在删除 `✿…✿`（≤64 字）后追加一步：若仍含 `✿`，说明都是
不成对的控制残渣，全部清掉。单测 `strips_marker_spans` 覆盖：成对片段、句尾单发、
行首单发、无标记四种形态。

已知限制：流式路径的增量 token 里 `✿` 仍可能在生成过程中短暂出现（最终
`Done.text` 已清洗）；如需流内也干净，得把 `✿` 加入 `safe_emit_len` 的扣留集，
本轮未做（会增加每 token 的延迟判定）。

## 14. 实跑排查：子代理「卡死」与卡片看不到过程（2026-11-26）

用户报障：真实任务（t-1795645077000「RWKV-8 ROSA 报告」）里有子代理卡死，
子代理卡片看不到在干什么。按会话落盘记录还原（`dsh/sessions/…` 解压 jsonl）：

### 14.1 证据

| 子代理 | 起止 | 结局 |
| --- | --- | --- |
| rosa-html（首派 T2，af2ccc74） | 6:23:59 → 6:37:15 | 22 步、约 20 次 `ai00_web_extract`；`upstream idle timeout: no data for 90s` |
| rosa-html-2（cbb5842d） | 6:30:40 → 6:34:34 | 同 90s 空闲超时 |
| rosa-html-3（0f86e029） | 6:35:02 → 6:36:34 | 同 90s 空闲超时 |
| 父会话 | … → 6:37:54 | `turn/end reason=aborted(user)`（用户按了停止） |

- 云端 worker 一次大文件 write 的流在推理后静默 90s 被网关主动切断，连续三轮 T2
  都没写出完整 `report.html`（父会话读到的是只含 CSS 的骨架 + `<!-- ::APPEND:: -->`）。
- 首派 worker 没有按 brief 直接写文件，而是先做了约 20 次联网补资料（`code_worker`
  的工具面里保留了 `ai00_web_extract`），把 13 分钟耗在检索上——这是超时的另一半原因。

### 14.2 卡片「看不到过程」的根因（前端 bug）

引擎 worker 工具回执是 **`started subagent rosa-html`（名字）**，不是子会话 UUID；
`startedSubagentId()` 把它当 id 去查 `children` / `subagentTiming` / `subagentCatalog`，
永远查不到：

- 卡片 `running` 恒为 false → 明明在跑也显示「已完成」（DOM 实测 6 张卡全「已完成」，
  而顶部汇总条同一时刻显示 2 个「运行中」——两套数据源互相矛盾）；
- 卡片拿不到 `meta` → 不渲染 `WorkbenchSubagentTranscript`，「它在干嘛」一片空白；
- 停止/继续按钮也因 id 无效而永远不出现。

真实 id 在 `subagent/catalog` 事件里（`childId` + `name` 同条），只是前端没保留 `name`。

### 14.3 修复

1. 目录投影带 `name`：`DshSubagentCatalogEntry` / `WorkbenchSubagentMeta` 增加
   `name`；`extractSubagentCatalog`、`normalizeCatalog`、`seedSubagentCatalog`、
   `sameCatalog` 全链路保留。
2. 卡片按「id 命中优先、name 反查兜底」解析真实子会话；过程区、停止/继续、脚注 id
   全部改用解析后的 `meta.id`（未拿到目录前不渲染过程区，避免拿名字当 id 请求）。
3. 远端流空闲超时默认 90 → **180 秒**（`AI00X_REMOTE_IDLE_SECS` 仍可覆盖）：
   90s 静默多为上游排队/抖动，3 分钟无字节才判死；真挂起时用户可在子代理卡上
   直接「停止」，不会无限等。

### 14.4 验证

- `pnpm run type-check:web` 通过；`cargo clippy --release -p ai00-x-desktop
  --all-targets -- -D warnings` 0 警告；`cargo build --release` 成功并重启。
- 重启后打开同一任务：6 张卡片的脚注均为真实 UUID，展开首卡能看到子代理自己的
  工具步骤（`ai00_research_collect` → `DONE: wrote sources.md: 29 sources…`）。
- 回归（修复前同一二进制，`--trials=4`）：s1/s2/s3/s5/s6/s8/s9/s10/s11/s12/s13/s14
  全部 4/4；s7 2/4、s15 2/4、s4 0/4（均为已知高方差的 3B 诊断项）。

### 14.5 遗留

1. 编排者仍无法主动停止子代理：`tool-subagent-control` 因 `wait_agent` 会导致编排者
   停顿 2–3 分钟被整组摘除。可考虑把 `subagents/interruptByParent` 封成业务工具
   `ai00_subagent_stop`（internal API 代理引擎 RPC），只暴露「列表 + 停止」两件。
2. 云端 worker 的 brief 应显式禁止「重复联网调研」：T2 这类「材料已给全、只写文件」
   的步骤，`code_worker` 仍可能先跑几十次 `ai00_web_extract`。可在规则 2 的派发
   模板里加一句硬约束（本轮未改，避免影响既有 prompt 稳定性）。

## 15. 反复调研与「停不掉的子代理」收口（2026-11-26 追加）

### 15.1 真实 brief 复盘：不是 worker 纪律问题，是要求写错了

把 T2 首派的 `code_worker` brief 原文解出来，第一段就是：

> FIRST: sources.md is unusable (garbled machine summaries) — do not trust it.
> Verify facts yourself with ai00_web_extract `url` mode on: <4 个 URL> plus one
> `query` call … Do not invent. Unverifiable claims must be labeled 「未证实」…
> Every factual claim shows its source link …

即**编排者自己要求 worker 逐条核查**，worker 只是在执行。加上「9 个章节 + 多种
动画 + 每条事实带来源」全部压在一个 write 步骤里，长输出又撞上游静默 90s，最终
三轮 T2 都没写出完整文件。结论：问题在「写作步骤被塞进研究/核查要求」+「单步
承载过大」，不是 worker 爱联网。

### 15.2 修复（契约 + 工具面双管）

1. **契约规则 2（双副本逐字同步）**新增两条硬约束：
   - 写作步骤不得包含研究/核查：不得在 writer brief 里写 `ai00_web_extract` 或
     「verify these URLs」；事实来自前置 research 步骤并内嵌 brief；上游材料不可用
     时先修 research 步骤（重派 research_worker），而不是把核查推给 writer。
   - 重派前先停旧 worker：`ai00_subagent_list` 看状态，`ai00_subagent_stop`
     （name 取自 `started subagent <name>` 回执）停掉旧的那个；>10 分钟无步骤通知
     视为卡住，停掉后用更窄的 brief 重派。
2. **工具面收紧（确定性兜底）**：`worker_denied_tools` 的检索保留集从
   `research_worker | code_worker` 收为 **仅 research_worker**——云端 code_worker
   不再有 `ai00_web_extract` / `ai00_research_collect`，写作步骤想联网也没有工具。
   `DEFAULT_WORKER_CODE_MD` / `DEFAULT_WORKER_LOCAL_CODE_MD` 的联网句换成
   「Never research…缺少事实时回 `BLOCKED:`」；`WORKER_SEED_VERSION` 7 → **9**
   （8 迁移正文，9 补 2026-11-21 三行旧正文的整段标记迁移），用户自定义正文不动。
   验证：`code_worker.md` 正文已是新默认；`cordis.patch.yml` 中 code_worker 的
   deny 含两个检索工具、research_worker 不含。

### 15.3 编排者的子代理控制面（新工具）

- 插件新增 `ai00_subagent_list`（name/label/child_session_id/running）与
  `ai00_subagent_stop`（按 name 停止）。
- 宿主新增 `POST /ai00-internal/subagent/list|stop`（scope `subagent:control`，
  仅 bundled 插件放行）：按父会话 `subagentCatalog` 投影做「name → 子会话 UUID」
  解析，再调引擎 RPC。
- **顺带修掉一个隐藏故障**：本引擎版本只注册 `subagents/interruptByUser`
  （参数 `{childSessionId}`），而前端一直调 `subagents/interruptByParent`（404）——
  子代理卡上的「停止」从来没成功过。`DshAPI.subagentInterrupt` 已改为
  `interruptByUser`；`subagents/prompt` 的请求体也按引擎 schema 收窄
  （`{request:{requestId,childSessionId,delivery,content}}`）。
- 实测：`/subagent/list` 返回该父会话 6 个子代理（含 running/title）；
  `/subagent/stop {name:"rosa-html"}` 解析到 af2ccc74 并返回 `accepted:true`；
  插件层执行同名工具同样通过；页面侧 `subagents/interruptByUser` 返回 200。

### 15.4 引擎启动预算（同轮实修）

负载高时 dsh 引擎从 spawn 到打印 launch token 用了 84s，而健康检查总预算只有
60s → 判定 Failed 且不设 cookie，UI 全部 401（表现就是「打开主应用没反应」）。
`start()` 的健康等待预算 60s → **180s**（真崩溃仍由监控 task 退避重启兜底）。

### 15.5 质量门

`check-workbench-contract.mjs`、`type-check:web`、`dsh-plugin-check ./dsh-plugins/tools`
（boot PASS，新工具注册成功）、`cargo clippy -D warnings`、agent-host 单测
（`only_research_worker_keeps_search_tools`、`migrates_legacy_code_worker_body`、
`worker_rows_carry_leaf_rules`、`local_reader_*`）全部通过；`cargo build --release`
成功并重启验证。

## 16. 看门狗提示收口：英文 + 不进对话 + 只提示不判死（2026-11-26）

用户看到工作流里出现一条中文「【自动恢复：子代理无响应】…请立刻用 interrupt_agent
中断」的**用户气泡**，指出三点：应英文、不该这样显示、不该按固定时间武断停止。

### 16.1 问题与修复

| 问题 | 修复 |
| --- | --- |
| 中文内部指令 | `buildChildStallPrompt` 重写为英文 |
| 作为用户消息出现在对话里 | 统一前缀 `INTERNAL_NOTICE_PREFIX = "[[ai00-internal]]"`；`foldEvents` 见到该前缀不生成气泡（模型仍能从引擎历史看到并执行） |
| 7 分钟就命令中断 | 文案改为「检测线索，不是裁决」：先 `ai00_subagent_list` 看状态、读最近动作/工作区产物，由编排者判断继续等还是停止；只有「无任何进展证据」才 `ai00_subagent_stop`（按派发名）并重派更窄的 brief |
| 编排者没有子进程上下文 | 提示里附带子代理最近 4 次工具调用（`dshSession.history` + `foldEvents`）与派发名（`subagentCatalog`） |

`WATCH_CHILD_STALL_MS` 仍是 5 分钟的**检查触发线**（不是判死线）；到线只发一条
内部提示，同一子代理只提示一次、再犯转人工提醒。

### 16.2 验证

- Vite 模块级探针：`foldEvents` 对普通用户消息返回 1 条，对哨兵消息返回 0 条；
  实际 `buildChildStallPrompt` 输出为英文、含 `last tool calls` 与「hint, not a verdict」。
- `type-check:web` 本轮被另一条并行工作流的新文件（`packages/shared/src/avatar-record.ts`
  的 `Object.hasOwn` lib 目标）挡住，报错均在 avatar 链路；本条改动无类型错误。

## 17. 任务实跑复盘：验收标准过严与两处确定性 bug（2026-11-26）

复盘 t-1795655098173-y8m（09:05–10:03，15 个子代理）：

### 17.1 验收失败的真实原因

- T4 失败命令 `/ROSA/ && /公式|矩阵|状态|算子/`：失败后重派的 section-3.md 实际含
  「公式 / 状态」，但首版没有这些字面词 → 属**措辞型假失败**。
- T7 两次失败命令 `/ROSA/ && /来源|source|http/`：报告当时缺「来源/参考」字面词
  （离线交付又不可能有 http），补写参考段后才过 → 同类假失败。
- 计划级的验收还把「定义 / 动机 / 数学」三个字面词全要求命中；合格报告完全可能
  写成「是什么 / 为什么 / 怎么算」。

### 17.2 两处确定性 bug（与会话记录一一对应）

1. `ai00_subagent_list/stop` 报 `cannot resolve parent session`：本引擎 `Agent`
   接口只有 **`id`**（`sessionId` 是旧命名），插件按 `sessionId` 取到空串。
   已改为 `exec.agent.id ?? exec.agent.sessionId`；用 `agent.id` 探针实测解析出
   15 个子代理，空 agent 仍按预期报错。
2. `ai00_assemble` 被 `refused: section step(s) not verified/ticked yet: T6` 挡住：
   T6 就是装配步骤本身，它的 Scope 引用了分节文件，被误判成「未验完的分节步骤」。
   已在 `unverifiedSectionSteps` 里跳过 `Implementation` 含 assemble/polish 的步骤。

### 17.3 修复

- 契约（双副本）：验收断言必须**宽容**——同义词放在一个 alternation、大小写不敏感，
  不得串联 3 个以上字面词；离线交付不得要求 `http`/`来源` 字面量；分节步骤只断言
  标题 + 一个主题词，完整内容断言放到最终「## Acceptance」；仅因同义词缺失而失败时，
  用 `ai00_polish`/小改措辞，不要整步重派。
- `ai00_task_verify` 的 failed 输出追加同一口径的 hint（省一次误重派）。
- 其余观察：`member authentication required`（云端模型未登录）、
  `error decoding response body`（上游流异常）、raw.githubusercontent 抓取失败（网络）
  属环境问题，本轮不改。

### 17.4 生效说明与验证

- 契约检查、插件模块加载、`agent.id` 解析探针通过；`dsh-plugin-check` 本次在负载下
  于 inventory 阶段超时（engineBooted=true、静态扫描干净），属工具自身的 4s 超时。
- 插件/Rust 契约改动需**重启客户端**后生效；复盘时用户任务仍在运行，未强杀进程。







