# 音色管理工具（独立 Web 页）

浏览器里管理 `preset_speakers` 的 954 个克隆音色：试听、看描述、移到备份。

- 试听默认用 **Qwen3-TTS 按克隆音色合成**（qwen3_tts_server），也可切「原声」听原始参考 wav。
- 鼠标悬停卡片显示完整描述与参考文本。
- 「移入备份」把 JSON 移到 `preset_speakers_backup/<时间戳>/<gender>/`，可手动恢复。
- 描述由 MOSS-Audio-4B 批量生成：**以 MOSS 判断的性别/年龄为准**，写入 VoiceFile 的
  `gender` / `age`；年龄只有 4 档：`child` 儿童 / `youth` 青少年 / `mid` 中年 /
  `old` 老年（少年与青年已合并）。同时输出 `dialect` 字段，方言音色集中到
  `preset_speakers/dialect/`，名称统一为 `xx口音-性别`（如 `台湾口音-女`）；
  非方言音色的 `name` 就是编号。描述只含音色、语速、情绪、口音，不含内容或
  “适合…场景”。
- 页面支持 ♥ 收藏（localStorage），可按收藏筛选；顶部图表按当前筛选展示年龄、
  性别/方言分布和描述高频词。

## 启动

### 1. Qwen TTS 合成服务（试听用）

`qwen3_tts_server` 只支持扁平 speakers 目录，音色管理服务启动时会自动在
`preset_speakers_flat/` 建硬链接。启动顺序：先起音色管理服务（生成 flat 视图），
再起 TTS 服务。

```powershell
# 终端 A：音色管理（会重建 flat 目录）
node scripts/voice-manager/server.mjs
# → http://127.0.0.1:8791/

# 终端 B：Qwen TTS（用 client 的 q4km 模型 + flat 音色目录）
cd C:\work\ai00-tts\qwen3-tts-rust\target\release
.\qwen3_tts_server.exe --model-dir "C:\work\ai00-tts\qwen3-tts-rust\models" `
  --quant q4km `
  --speakers-dir "C:\work\ai00-x-dev\client\.ai00-x-dev\models\tts\preset_speakers_flat" `
  --port 3000
```

试听 wav 会缓存在 `.ai00-x-dev/models/tts/voice_previews/<gender>__<id>.wav`，
第二次播放直接走缓存。TTS 未启动时页面顶部会提示。

### 2. 批量生成音色描述（MOSS-Audio-4B）

```powershell
& "C:\work\music-flamingo\.venv\Scripts\python.exe" scripts/voice-manager/describe_moss.py
# 可选：--limit 20 / --ids female/0001,male/0002 / --force / --fix-content
# 生成完成后按 MOSS 结果整理目录（方言/性别）：
& "C:\work\music-flamingo\.venv\Scripts\python.exe" scripts/voice-manager/describe_moss.py --organize
```

- 模型：`C:\work\weights\MOSS-Audio-4B-Instruct`；每条约 2-5 秒。
- 推理代码：`moss_audio_ref/`（来自 `C:\work\musicdl\references\moss-audio`，
  Apache-2.0，已打 transformers 5.x 兼容补丁）。
- 进度：`.ai00-x-dev/models/tts/voice-descriptions-progress.json`，断点续跑。
- 已删除的音色会跳过，不会重建 JSON。
- `--organize` 会移动文件：方言 → `preset_speakers/dialect/<原目录>__<id>.json`；
  其余 → `preset_speakers/<gender>_<age>/<id>.json`（如 `female_child`、
  `male_youth`、`unknown_mid`）。MOSS 判定性别/年龄与原目录不符的会一并归位，
  文件内写入 `origin_id` 便于回查源音频。整理后需重启音色管理服务（重建 flat 目录）
  和 qwen TTS 服务。
- `--finalize`：合并青少年档、统一方言名称 `xx口音-性别`（两个「小鬼子」角色归入
  `日本口音-男`）、非方言名称改为目录内唯一编号。编号冲突时分配 9001+。

## 注意

- 删除只移动 JSON；客户端内存里有缓存，**重启客户端**后列表才更新。
- qwen TTS 服务在启动时加载 flat 目录；新增音色后需重启它。
- 两种推理都会占 GPU：MOSS 约 9.8GB，Qwen TTS 另占一部分；避免同时再跑大模型。
