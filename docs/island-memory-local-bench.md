# 灵动岛本地向量化选型与实测

2026-12-14 · [返回设计](island-memory-design.md) · Windows，i9-13980HX，CPU。以下为小样本可行性测试，未测产品端到端、GPU、音频或真实用户材料。模型下载到临时目录，测试仅用合成数据。

## 1. 当前文字编码器

客户端只使用 EmbeddingGemma 2 031f0d4b 的 UD-Q4_K_XL GGUF。文字路径使用预编译 b12977 CPU，mean pooling、768 维和 L2 归一化，独立于媒体投影。SQLite 按卡片 ID 和编码空间保存向量。更改卡片时在同一事务中失效，延迟到达的编码结果须匹配版本。

## 2. 中文短句对照

历史对照采用三份静态权重。34 条合成记录各配一个改写查询，在相同 34 条记录中检索。含朗读与静音、操作先后、项目甲乙、E1024/E1042、会议音频与纪要、翻译方向、谁发给谁等。无过滤、无词法加分。唯一金标，若同分组跨过 K 则从严记未命中，容差 1e−6。单条热查询编码计时 340 次，含绑定调用，不含数据库。

| 模型 | 严格 Top 1 | 严格 Top 3 | 编码中位数 |
|---|---:|---:|---:|
| 旧静态权重 | 16/34 | 31/34 | 16.7 µs |
| Blink 多语种 INT8 | 18/34 | 29/34 | 2.3 µs |
| Shimmer 多语种 | 16/34 | 25/34 | 2.6 µs |
| Blink + Shimmer 等权 RRF | 15/34 | 27/34 | 未单测 |
| EmbeddingGemma 2 Q4 前 256 维 | 29/34 | 32/34 | 另一次 10 条查询约 26–29 ms |
| 旧静态权重 + EmbeddingGemma 2 等权 RRF | 23/34 | 32/34 | 未单测 |
| Blink + EmbeddingGemma 2 等权 RRF | 24/34 | 30/34 | 未单测 |

RRF 用 1/(60 + 从 1 开始的名次)，并列取平均名次。两个静态稠密模型对“先导出再校对”和“先校对再导出”余弦均约 1。增强模型仍错过客户端错误码、只存草稿、构建失败、翻译方向和文件收件人各一例。由此决定保留确定性槽位与原句核对，暂不默认融合所有模型。样本少且单金标有歧义，不能据两条差距宣称普遍领先。

## 3. 多模态增强包

[EmbeddingGemma 2 技术报告](https://arxiv.org/abs/2610.37364) 和[官方模型卡](https://huggingface.co/google/embeddinggemma-2)说明 270M 文本、170M 视觉、300M 音频模块，共享 768 维输出。支持前缀截断再归一化。[社区 ONNX 快照](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0) 标注 Apache-2.0。Q4 文字和视觉外置权重合计 269.9 MiB，加图文件和分词器约 301.2 MiB，未计运行库、内存和缓存。可选音频另约 180.3 MiB。

ONNX Runtime 1.32.0 CPU，算子内 4 线程。用快照 tokenizer 和检索前缀，文档前缀为 title: none | text:，查询前缀为 task: search result | query:。手工按配置将 RGB 除以 255、切为 16×16 patch、给出二维位置，视觉图输出的 512 维中间特征填入主图对应图像占位，读取 sentence_embedding 后截断归一。未做与官方 processor 的逐元素一致性校验。此处仅记录历史对照实验。

合成白底窗口各一张，内容为蓝色柱图、橙绿饼图、日历、404 弹窗、仅编号不同的 Build 1028 和 1029 进度条。图像候选不含标题提示。分别用六条中文描述和每张裁掉少量边框再缩放的图片查询。

| 输入 | 中文搜图 Top 1 | 裁剪图搜图 Top 1 | 单图入库中位数 |
|---|---:|---:|---:|
| 960×672，280 个视觉 token | 6/6 | 6/6 | 3.65 s |
| 480×336，70 个视觉 token | 6/6 | 6/6 | 1.23 s |

耗时含合成图绘制、预处理和两段推理。256 与 768 维均命中。仅说明管线跑通，不能证明擅长中文小字、多窗口遮挡或跨版本 UI。下一轮将同一页面的不同版本、主题、缩放、弹窗和相邻任务放在同一候选池，按应用与截图来源分组留出，另测无匹配与拒答。分别报告材料命中、关联任务命中和续办正确率。低预算漏细节先读获准 OCR 或选区，必要时对原图局部重新编码。

### 产品方案采用 GGUF，排除 ort

[Unsloth 固定快照](https://huggingface.co/unsloth/embeddinggemma-2-GGUF/tree/031f0d4b35536f69ab3509d4893c923264fcf253) 标注 Apache-2.0。本次通过 HTTP Range 核验两份文件前 512 KiB。embeddinggemma-2-UD-Q4_K_XL.gguf（167.5 MiB）声明架构 gemma-embedding2。mmproj-Q8_0.gguf（529.1 MiB）内 clip.has_vision_encoder 和 clip.has_audio_encoder 均为 true，投影类型为 gemma4v 和 gemma4a，有 v.blk.0 与 a.blk.0 张量。两份共 696.7 MiB。图像和音频编码器在同一个文件内。视频属于模型支持的输入，需另验采帧、顺序、多帧联合编码及声音处理。完整 CPU 运行验证见下节。

### 预编译版本实测

2026-12-14 核对。客户端用 llama-version.txt 指定 b12977，inference/build.rs 读取该文件，pack-runtime.mjs 按版本下载预编译包或使用 LLAMA_PREBUILT_DIR。target/release/runtime/llama 下 CPU、CUDA 12.4、Vulkan 的 llama-server.exe 均报告 12977 / 1579b0254，已包含[二代架构支持](https://github.com/ggml-org/llama.cpp/pull/30054)。原子模块 b10837 不能用来判断发布程序能力。开发数据目录另有旧缓存，排查时以实际加载路径和版本为准。

两份 GGUF 的完整下载均通过仓库 LFS SHA-256 校验。以下为已有 CPU 预编译程序的独立探针，未改动发布包。启动参数含 --embeddings --pooling mean，单槽位，context、batch、ubatch 均为 2048。主模型单独加载及配合 mmproj 时，中文“蓝色柱状图”对“蓝色的柱形统计图”余弦 0.94186，对“明天早上开会”0.69140。带投影时蓝色柱图 0.78377，红圆 0.65944。单声道 16 kHz 440 Hz 测试音可生成向量。各项均输出 768 个有限值，平方范数与 1 相差不超过 0.001。另验证 Qwen3-ASR 0.6B 加载及健康检查，未测转录。

b12977 服务端默认随机生成媒体占位符。以 prompt_string + multimodal_data 请求 /v1/embeddings 时，直接套用文档示例的固定占位符曾返回 500。测试进程用 LLAMA_MEDIA_MARKER 显式约定一致的值后通过。产品集成应为独立子进程生成唯一标记，避免与用户文本混淆，独立管理聊天和记忆实例。

尚未验收真实录音语义检索、视频、多后端推理、应用内调度及跨版本回归。保留选区与 ASR 退路。不得把 ONNX 探针指标当作 GGUF 结果。

## 4. 本地索引选择

单权限域、随机种子 42、单位化高斯 f32 256d、每档 100 条独立查询取前 5。Python 绑定、内存热查，排除编码、权限、磁盘和建库。精确基准为 NumPy 单线程矩阵乘及 argpartition。SQLite 3.47.1 内存 vec0 余弦。USearch 使用 cos、f32、连接度 16、搜索扩展 64、单线程构建。两库均做删除 ID 0 后检查。

| 检索方式 | 1 千条 P95 | 1 万条 P95 | 万条 Recall@5 对精确结果 |
|---|---:|---:|---:|
| 连续矩阵精确扫描 | 0.021 ms | 0.363 ms | 100% |
| [sqlite-vec 0.1.9](https://crates.io/crates/sqlite-vec) | 0.958 ms | 2.760 ms | 100% |
| [USearch 2.26.6](https://crates.io/crates/usearch) | 0.136 ms | 0.238 ms | 43.2% |

随机高维数据对近似检索不利，结果仅描述此配置。万条 256d f32 每空间约 9.77 MiB。首版无需另装向量服务。真实授权分片精确扫描持续超过 10 ms P95 时，才评估 USearch 或 [hnsw_rs](https://crates.io/crates/hnsw_rs)，要求相对精确结果 Recall@5 ≥ 98%，重建期间撤销仍即时生效。Python 实测不代表 Rust 或客户端延迟。

## 5. 文字召回复测

运行 `cargo test --release -p ai00-x-desktop --lib local_text_retrieval -- --ignored --nocapture`。测试按检索任务分别格式化文档与问题，记录八个中文改写和四个无关问句的前两名。

本机 768 维 EG2 纯文字实测，冷启动及八条文档共 1.268 秒，随后 12 次查询编码 10.83 至 17.44 ms。八条改写中七条 Top1，八条都在 Top2。导航问题的第一名为出差交通，领先仅 0.0039。四条无关问题最高相似度达 0.7731。纯语义补充暂要求至少 0.75 且领先 0.08，只有一条候选时至少 0.80。小样本参与调参，不属于盲测。

### 5.1 TriviumDB 0.9.5 对照

Windows Rust release 独立探针，768 维 f32，三个节点 A、B、C，范围依次为 a、b、a。边 A → B → C。查询向量等于 A，与 B、C 正交。`search_hybrid_grouped` 使用精确检索，top_k、recall_k、rerank_k 均为 1，min_score 为 0.01。深度 0 仅返回 A。深度 2 无过滤时图结果为 B，加上范围等于 a 的 payload_filter 后图结果为 C。删除 B、flush 重开后无图结果。过滤返回节点不能保证路径隔离。若引入该库，需按授权域隔离或在宿主逐跳筛选。正文索引登记与 payload 分开，故障恢复要有可重建来源。见[稳定版接口](https://github.com/Astrmira/TriviumDB/blob/v0.9.5/docs/api-reference.md)和[持久化说明](https://github.com/Astrmira/TriviumDB/blob/v0.9.5/docs/security.md)。

### 5.2 空向量库和关系证据

2026-12-14 运行 `cargo test --release --locked -p ai00-x-desktop --lib local_memory_roundtrip -- --ignored --nocapture`。子进程使用临时 SQLite 库、本机预编译 b12977 CPU 和 EG2 GGUF。四张卡包含三条相连的事实及一条出差习惯。

首次查询“灵动岛的构建工具”在 19.96 ms 返回两跳关系。从首次查询起算，1.36 秒后四条向量已全部写入。随后两次“商务旅行选哪种交通工具”分别耗时 46.06 和 18.25 ms，第一名“出差通常坐高铁”得分 0.7583，第二名 0.6563。删除“Tauri依赖Rust”后，即使请求仍包含旧授权列表，也不会沿旧路径返回“Rust使用Cargo”。

该单次记录涵盖 Rust 查询、SQLite、模型服务和索引，未经过 Tauri IPC 或前端。45 ms 为异步等待时限，未包含前置读取、构图及调度开销。样例复用了调参问句，仅用于验证链路。

### 5.3 RWKV 空闲整理与图规模复测

2026-12-14，使用本机 rwkv-3B-int8.st 和 Chat State。对 12 条正例和 12 条应拒答的中文句子单次回放，提示词见 memory_relations.rs 的 TASK。原始回复按严格三元组整行匹配，7 条满足字段格式，其中仅 3 条完全正确。其余包含负责人方向反转、未来计划、指令和疑问。回放上限 512 token，线上后台任务上限 48 token。该组用于调试，未做盲测。自由生成结果不能直接入图。

独立进程使用临时库，设置 AI00X_TEST_IDLE_RWKV=1，指定 AI00X_RWKV_MODEL_PATH、AI00X_RWKV_VOCAB_PATH 和 AI00_X_RWKV_STATES_DIR 后运行 local_memory_roundtrip。暂停 6 秒期间未加载，恢复后自动加载并处理 3 张卡，2 条通过核验。用例检查三张均处理完毕，采样结果允许拒答。无该变量时测试 EG2，复测首次关系查询 25.07 ms，补算完成 1.79 秒，随后语义查询 29.94 和 35.38 ms。旧 45 ms 等待在并发负载下曾漏召回，当前把建索引移至返回结果之后，并将后端等待调到 65 ms。

运行 `cargo test --release --locked -p ai00-x-desktop --lib graph_scale -- --ignored --nocapture`。链状合成卡片和 768 维循环单位向量，20 次精确检索和邻接查询均命中两跳证据。

| 卡片数 | 文字构图及首次遍历 | TriviumDB 建库 | 索引内平均查询 |
| --- | ---: | ---: | ---: |
| 1,000 | 18.83 ms | 56.73 ms | 0.55 ms |
| 10,000 | 17.24 ms | 192.84 ms | 3.35 ms |

第一档包含正则首次编译。计时未覆盖 SQLite、IPC、前端筛选和编码，不用于推算真实语义准确率或端到端 P95。

## 6. 灵动岛截图索引实测

2026-12-14，Windows CPU。把第 3 节的两份 GGUF 放入模型目录下的 `embedding/embeddinggemma-2-031f0d4b/`。启用时校验两份 SHA-256，优先使用预编译 b12977 CPU。模型文件独立安装，不随 Git 分发。

在同一话题附一张图片，说“记住这张图，叫项目排期”。说“找截图：蓝色柱状图”进行文字检索，或附一张图说“找相似截图”。说“清空本话题截图记忆”并确认，清除该话题的索引。暂停记忆时不调用图片索引。普通图片问答没有自动建库。

前端最长边缩到 480 像素，编码为 PNG。SQLite 文件 `island-images.sqlite3` 保存话题 ID、模型空间、图像摘要、标题、时间和 768 维向量。该库没有加密，向量和标题仍属敏感信息。仅展示最多三个候选的标题、时间和分数，不能从索引打开原图。尚未校准无关图片拒答阈值。模型进程按需启动，连续请求复用同一进程，空闲 90 秒回收，应用退出时回收。

运行 `cargo test --release -p ai00-x-desktop --lib island_images -- --include-ignored --nocapture`。若 Windows 测试程序报 0xc0000139，可将生成的测试 exe 复制到 test 目录，将仓库的 `src/apps/desktop/examples/prefill_replay.manifest` 复制到该 exe 旁，命名为“完整 exe 文件名.manifest”，以相同参数执行测试程序。该清单指定 Windows Common Controls 6。

三个测试通过，包括不同话题、模型空间隔离、去重、清空后迟到写入、错误输入、两张合成图片上的实际检索。标题仅为 A 和 B。中文“蓝色柱状图”对柱图和红圆的余弦为 0.7602 和 0.6566，裁剪柱图查询为 0.9927 和 0.7804。复用进程后四次编码为 6.53 秒，热态文字编码中位数 15.9 ms，P95 17.6 ms，首次图像编码约 5.04 秒。这是链路验证，不能代表真实截图的 Recall@5。

第二轮复测首图 3.76 秒，同一批四次编码共 5.10 秒。两轮分别追加 20 条不同文字查询，第二轮中位数 16.6 ms、P95 18.9 ms。计时覆盖本地 HTTP 请求与编码，不含 SQLite、界面或回答生成。初版四次编码连同测试共 16.02 秒，计时范围略有不同。后台同时有编译任务，不能据此保证端到端延迟。

空话题与精确标题直接查询 SQLite，其他查询只保留分数最高的三个候选。实测连续请求复用了相同进程，过期计时器不会误关正在复用的进程。测试用 20 ms 验证空闲回收逻辑，产品配置为 90 秒。

## 7. 中文离线上下文装配回放

2026-12-14，Windows，i9-13980HX。在 client 目录用 PowerShell 运行以下命令。

```powershell
$env:ISLAND_MEMORY_BENCH='1'
pnpm --dir src/web-ui exec vitest run test/islandMemory.test.ts --silent=false --reporter=verbose
```

每档 1,000 次，查询不同编号的负责人。模拟存储返回内存数组，模拟向量接口返回空列表。统计从调用 buildTurnContext 到取得最终文本与证据 ID，包括筛选、打分和预算装配。最后一次全套测试并行运行时，所有查询只命中对应编号。

| 条数 | 首次 ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: |
| 1,000 | 1.98 | 1.40 | 3.09 |
| 10,000 | 25.37 | 24.05 | 30.61 |

数据不含磁盘读写、IPC、真实向量编码、首字和语音。首次只表示该档第一条请求。编号能提前排除大部分候选，不能外推到无编号的开放问答。真实模型盲测和端到端时延仍待验证。
