# Ai00-X 中文 JEV r1 发布说明

2026-12-14 · 客户端代码 `4afa5266` · 训练代码 `4b7a922d` · 比较基线 `a09d3298`

[模型包](../scripts/jev/models/jev-zh-r1.zip)包含六个新头、三个 M0 回退头和一份清单。模型包 SHA-256 为 `8df054eb7ed6b34cbb8c8f863f1c7677ca308b533e1d6efbea9ba0b455d66f8d`。适用于已具备 G1N 3B Int8、对应词表及 S0 的开发客户端。此包不包含基础模型、对话 State、训练样本和评测原文。

## 使用与回退

关闭客户端，在 client 目录运行以下命令。安装工具校验基础模型、词表、S0、回退文件和六个头，再原子切换 `models/jev/manifest.json`。模型目录可替换为实际安装位置。

```powershell
$models = '.ai00-x-dev/models'
$package = 'scripts/jev/models/jev-zh-r1.zip'
$sha = '8df054eb7ed6b34cbb8c8f863f1c7677ca308b533e1d6efbea9ba0b455d66f8d'
uv run scripts/jev/pack_release.py install --models $models --package $package --sha256 $sha
```

启动后查看 `jev_status`。预热成功应当返回 `configured=true`、`loaded=true`、`model_version=jev-zh-r1`、`feature_version=spec-base-seedq` 和空错误。开发环境如已有 `dist/main`，应将它与 `target/release/main.zip` 更新成同一份构建。当前服务优先读取目录中的页面，`/main/assets/` 通过静态目录提供。保留旧目录或其链接作为备份，避免覆盖其他工作区。

如出现误建、误选目标、协议不符等情况，关闭程序后执行回退并重启。

```powershell
uv run scripts/jev/pack_release.py rollback --models .ai00-x-dev/models
```

回退后仍使用当前宿主的安全检查，推理恢复 M0 Route、Workbench 和九分类兼容头。进程级 `AI00_X_JEV_MULTIDIM=0` 可临时禁用。独立单轮 chat 解码可用 `AI00_X_RWKV_CHAT_DECODE=batch` 临时回退。两个开关均需重启。无需替换 S0。

## 实际行为

- 用户本轮文字经 G1N 一次前向得到 2,560 维向量。中文十类语义、工作台、续办、完整性、联网确认共享该向量。另一个通用语义头用于已有的非中文兼容路径。中文辅助头根据界面语言选择，缺语言时沿用旧头。
- 目标、附件、权限及是否需要用户选择由客户端复核。有唯一有效关联任务时可续办，多候选时请用户选择。工作台头缺失、损坏或低置信度都不能默认新建。带本地材料时不自动联网。
- 分类只决定请求走向。短且唯一的检索摘要可直接署明来源引用，其余情况按宿主结果或助手生成回复。黄金价格等时效性问题在验收中使用固定测试返回。

## 验收摘要

| 测量 | 结果 |
|---|---:|
| 600 条冻结集最终动作和目标 | 588/600，98.0% |
| 其中中文 | 488/500，97.6% |
| 中文独立集 v1、v2 | 183/200，156/160 |
| 原 330 条一级、最终 | 295/330，282/330 |
| 续办召回、精确 | 133/140，133/133 |
| 缺失识别、正常请求误追问 | 100/100，11/500 |
| 错建、聊天误触发工具 | 0/460，1/100 |
| 同一原生向量的 Rust 和离线决策一致性 | 930/930 |
| 联合双种子场景，旧路由与 S0 → 新路由与 S0 | 39/80 → 72/80 |
| 同一场景，旧路由与 S2 → 新路由与 S2 | 36/80 → 72/80 |

90% 是本次最终调度门槛。独立集 v1 曾用于观察汇总错误类型，v2 单列。联合场景执行真实发送处理器和原生模型，模拟外部搜索、导航及任务写入。每题两次都通过才计分，文字答案由 Agent 按题目标准复核。新版两个组合各有七项普通问答和一项缺链接追问未达标。S2 只作对照。本次部署选择 S0，未变更 State 权重和采样参数。

## 复测入口

先准备冻结的 `.ai00-x-dev/eval/m0-a09d3298` 输入与特征缓存、候选目录及独立的 S2 对照文件。运行目录中保存每题记录。评测依赖与安装模型包相互独立。

```powershell
$heads = '.ai00-x-dev/models/jev/candidates/jev-zh-r1'
$state = '../.ai00-x-dev/rwkv-build/state-tune/s2/ckpt-00006000'
cargo build --release --locked -p ai00-x-desktop --example chat_jev_replay --example joint_pool --example chat_pool_check
uv run scripts/jev/evaluate_dispatch.py --profile baseline
uv run scripts/jev/evaluate_dispatch.py --profile regression --heads $heads
uv run scripts/jev/evaluate_dispatch.py --profile acceptance --heads $heads
uv run scripts/jev/check_native.py --heads $heads
uv run scripts/jev/joint_run.py --heads $heads --candidate $state
```

将最后一条命令输出的目录赋给 `$traces`，运行 `uv run scripts/jev/joint_score.py --traces $traces --export`。逐项复核导出的 `review_items.jsonl`，将每个 key 的布尔 pass、reason、reviewer 写入该目录的 `reviews.jsonl`。最后运行 `uv run scripts/jev/evaluate_dispatch.py --profile joint --traces $traces`。漏题、错序、重复评分或证据不匹配会拒绝验收。
