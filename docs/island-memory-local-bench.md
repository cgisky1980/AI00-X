# 灵动岛本地向量化选型与实测

2026-12-14 · [返回设计](island-memory-design.md) · Windows，i9-13980HX，CPU。以下为小样本可行性测试，未测产品端到端、GPU、音频或真实用户材料。模型下载到临时目录，测试仅用合成数据。

## 1. MinishLab 的新选择

[model2vec-rs v0.6.1](https://github.com/MinishLab/model2vec-rs/releases/tag/v0.6.1) 在 12 月 12 日发布。[上游文档](https://github.com/MinishLab/model2vec-rs/tree/v0.6.1) 支持静态稠密编码、INT8、连续输出 encode_flat 和 SparseStaticModel。新版能把文本编码得很轻，不能把像素或声音直接映射到文字空间。

| 模型 | 本地文件量 | 适用范围 |
|---|---:|---|
| [现有 qhoxie 256d](https://huggingface.co/qhoxie/embeddinggemma-model2vec-256d) | 133.1 MiB | 现有静态蒸馏文字权重，保留对照 |
| [Blink Multilingual 64M INT8](https://huggingface.co/minishlab/blink-multilingual-64M-int8/tree/6221f95907a4522e78e9e7663ec65bf86edcffa7) | 72.1 MiB | MIT，多语种 256d，小包优先候选。卡片基准来自浮点版 |
| [Shimmer Multilingual](https://huggingface.co/minishlab/shimmer-multilingual/tree/0d2f5d5c8001f6f7e6ac66c7c803b0b0a19d9d3d) | 32.0 MiB | MIT，25 万词表稀疏表示，encode_query 和 encode_document 分开，CSR 点积。不得展开成稠密向量 |
| [Blink 8M](https://huggingface.co/minishlab/blink-8M) / [Blink Code INT8](https://huggingface.co/minishlab/blink-code-16M-int8) | 未实测 | 前者主打英文，后者可做代码片段专项，两者均不作为中文助手通用默认 |

文件量按 safetensors 和 tokenizer.json 合计。客户端 desktop 与 inference 两份 Cargo.toml 和锁文件仍用 0.1.4。应先在隔离测试中仅升级库、固定旧权重回放，再换权重。核对归一化、批处理、空串、截断、Windows 打包和离线加载。现有 embedding.rs 的全局 OnceCell、互斥锁及其他调用方保持不变，灵动岛单独注入编码器。升级失败只关闭新通道。不要在相同目录覆盖旧模型。

## 2. 中文短句对照

Python 3.12 使用 model2vec-rs 0.6.1 的 Rust 绑定加载三份本地模型。34 条合成记录各配一个改写查询，在相同 34 条记录中检索。含朗读与静音、操作先后、项目甲乙、E1024/E1042、会议音频与纪要、翻译方向、谁发给谁等。无过滤、无词法加分。唯一金标，若同分组跨过 K 则从严记未命中，容差 1e−6。单条热查询编码计时 340 次，含绑定调用，不含数据库。

| 模型 | 严格 Top 1 | 严格 Top 3 | 编码中位数 |
|---|---:|---:|---:|
| 现有权重 | 16/34 | 31/34 | 16.7 µs |
| Blink 多语种 INT8 | 18/34 | 29/34 | 2.3 µs |
| Shimmer 多语种 | 16/34 | 25/34 | 2.6 µs |
| Blink + Shimmer 等权 RRF | 15/34 | 27/34 | 未单测 |
| EmbeddingGemma 2 Q4 前 256 维 | 29/34 | 32/34 | 另一次 10 条查询约 26–29 ms |
| 现有权重 + EmbeddingGemma 2 等权 RRF | 23/34 | 32/34 | 未单测 |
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

[Unsloth 固定快照](https://huggingface.co/unsloth/embeddinggemma-2-GGUF/tree/031f0d4b35536f69ab3509d4893c923264fcf253) 标注 Apache-2.0。本次通过 HTTP Range 核验两份文件前 512 KiB。embeddinggemma-2-UD-Q4_K_XL.gguf（167.5 MiB）声明架构 gemma-embedding2。mmproj-Q8_0.gguf（529.1 MiB）内 clip.has_vision_encoder 和 clip.has_audio_encoder 均为 true，投影类型为 gemma4v 和 gemma4a，有 v.blk.0 与 a.blk.0 张量。两份共 696.7 MiB。图像和音频编码器在同一个文件内。视频属于模型支持的输入，需另验采帧、顺序、多帧联合编码及声音处理。仅核验文件头，未运行 GGUF，上述 ONNX 结果不能作为 GGUF 指标。

客户端锁定的 llama.cpp 5202104b5 只有 gemma-embedding，缺少 LLM_ARCH_GEMMA_EMBEDDING2 和 src/models/gemma-embedding2.cpp。[上游支持变更](https://github.com/ggml-org/llama.cpp/pull/30054)及[Unsloth 指南](https://unsloth.ai/docs/models/embeddinggemma-2)可作升级依据。指南给出的命令验证范围为文字和代码，并提醒避免 FP16。[上游服务器文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) 的通用多模态接口不能证明本模型全部模态已通。

先在独立 release 构建验证主模型均值池化与学习投影，断言归一化后 768 个有限值且非零。再加载同快照 mmproj，分别测试中文找图、以图找图、文字找录音、调换帧序的视频对照，核对官方参考输出与近邻排序。独立开关按通过项启用。复用客户端推理层前需检查 ABI 和原模型回归。若只通过文字，保留 ASR、选区和已授权 OCR。禁止直接复用 ONNX 索引。

未跑的对照包括 [SigLIP 2 INT8](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) 双塔权重合计约 360.5 MiB，单独 90.2 MiB 视觉塔无法中文搜图。[Mistral Multimodal Embed 1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) 原始权重约 2.31 GiB，可作图文视频质量对照。[Jina v5 Omni Nano](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano) 支持音视频，CC BY-NC 4.0，商用需另核授权。

## 4. 结论：升级 llama.cpp，不手写 EmbeddingGemma 2 执行图

**推荐路径是升级，不是改造。** 上游已经有完整的 `LLM_ARCH_GEMMA_EMBEDDING2`、文本/视觉/音频图和 GGUF 转换支持。自己在现有 llama.cpp 上手改会重复维护模型图、GGUF tensor 映射、Gemma4v/Gemma4a 预处理、量化和后端 kernel，后续合并上游更容易产生 ABI 与运行结果分叉。

当前仓库需要先解决版本事实：

- `client/llama.cpp` HEAD 是 `5202104b5`，源码只有 `gemma-embedding`，没有 `gemma-embedding2`。
- `client/llama-version.txt` 写的是 `b12977`，与源码子模块 HEAD 的 `git describe` 不一致。
- `client/.ai00-x-dev/runtime/llama` 目前只看到 `b10369-cuda-12.4` 目录。
- 上游支持 EmbeddingGemma 2 的最小模型提交是 `4fbc76dec`，提交说明是 `model: support embeddinggemma2 (text+vision+audio) (#30054)`，日期 2026-10-06。该提交增加架构注册、模型类、GGUF 常量/映射和转换逻辑，共 10 个文件、约 324 行，依赖它的父线变更，不能只复制一个 cpp 文件。

### 推荐升级路线

1. **建立隔离的 llama.cpp 基线**。保留现有 `b12977` 产物和运行清单，记录实际子模块 SHA、编译器、CUDA、CMake 选项、导出符号和现有模型 smoke test。先修复版本标识只指向同一个发布 SHA。
2. **把子模块 pin 到包含 `4fbc76dec` 的上游提交**。在临时工作树中用 release 构建 CPU、CUDA 和需要发布的后端。不要在现有子模块目录直接编译覆盖，也不要创建项目分支。先只更新客户端允许的 pin 和构建产物清单。
3. **先文本，再多模态**。用 `embeddinggemma-2-UD-Q4_K_XL.gguf` 调 `/v1/embeddings`，断言 768 个有限、归一化向量。然后加载同一快照的 `mmproj-Q8_0.gguf`，分别跑静态图、音频、视频。验证输入格式、pooling、输出维度、显存、冷启动和旧 RWKV/GGUF 回归。
4. **接入现有 server 管理器**。灵动岛只增加 embedding server 的 profile，复用现有 `find_server_exe`、runtime 目录、端口和进程托管。不要把 embedding 模型塞进聊天 server，也不要把 mmproj 参数混入普通生成路径。文本快层可继续用 Model2Vec，增强层按需启动并缓存。
5. **只有无法整体升级时才回移植**。回移植范围至少包括 `4fbc76dec` 及其必要父提交、GGUF 常量/转换、模型注册、`gemma-embedding2.cpp`、相关 tests 和 server 多模态输入处理。回移植后必须保留上游提交号、补丁清单和删除条件。仅复制模型 cpp 是不完整方案。

### 升级验收门槛

- 旧聊天、ASR、视觉理解和已有 GGUF 模型回归通过。
- EmbeddingGemma 2 文本输出与官方/参考运行时在容差内一致。
- `mmproj-Q8_0.gguf` 的图像、音频、视频路径各有最小样例。
- 取消、超时、模型卸载和重新启动不泄漏 llama-server 进程。
- 没有 `ort`、Python 或额外常驻服务依赖。
- 新 runtime 失败时自动回退现有 Model2Vec/OCR/ASR。
- 发布包同时登记主 GGUF、mmproj、tokenizer、SHA256、许可证和兼容的 llama.cpp SHA。

### 为什么不直接改造

手写改造会同时碰模型架构、GGUF 读写、视觉/音频投影、M-RoPE/多帧预处理、量化兼容和 HTTP 输入协议。任何一处偏差都可能让“能加载”变成“向量排序错误”，且无法直接吸收上游修复。当前仓库还存在 pin 与产物目录不一致，先升级并统一版本是更小的风险面。

## 5. 本地索引选择

单权限域、随机种子 42、单位化高斯 f32 256d、每档 100 条独立查询取前 5。Python 绑定、内存热查，排除编码、权限、磁盘和建库。精确基准为 NumPy 单线程矩阵乘及 argpartition。SQLite 3.47.1 内存 vec0 余弦。USearch 使用 cos、f32、连接度 16、搜索扩展 64、单线程构建。两库均做删除 ID 0 后检查。

| 检索方式 | 1 千条 P95 | 1 万条 P95 | 万条 Recall@5 对精确结果 |
|---|---:|---:|---:|
| 连续矩阵精确扫描 | 0.021 ms | 0.363 ms | 100% |
| [sqlite-vec 0.1.9](https://crates.io/crates/sqlite-vec) | 0.958 ms | 2.760 ms | 100% |
| [USearch 2.26.6](https://crates.io/crates/usearch) | 0.136 ms | 0.238 ms | 43.2% |

随机高维数据对近似检索不利，结果仅描述此配置。万条 256d f32 每空间约 9.77 MiB。首版无需另装向量服务。真实授权分片精确扫描持续超过 10 ms P95 时，才评估 USearch 或 [hnsw_rs](https://crates.io/crates/hnsw_rs)，要求相对精确结果 Recall@5 ≥ 98%，重建期间撤销仍即时生效。Python 实测不代表 Rust 或客户端延迟。
