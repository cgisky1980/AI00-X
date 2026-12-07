# 灵动岛多语言意图训练集 v1

`island-intent-train-v1.jsonl` 收录简体中文（zh-CN）、英语（en-US）、日语（ja-JP），每种语言 124 条。九类均有 12 个自编场景，每个场景提供三种语言版本。问答和桌面操作在每种语言另加 8 条公开语料。

- 324 条由 Ai00-X 编写，涵盖 108 个场景，包括带附件的识图、同一句话因候选任务或附件不同而改变路由、只打开页面与打开后操作的区别。
- 48 条来自 AmazonScience MASSIVE 1.1 的官方训练分片。保留原句和 `sourceId`，以 `sourceIntent` 记录原始标签。灵动岛标签由本项目重新映射。MASSIVE 及其贡献者按 CC BY 4.0 授权。 [数据卡与引用](https://huggingface.co/datasets/AmazonScience/massive) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

每行的 `text` 和可选 `context` 是模型输入，`label` 是九分类监督目标，`expected` 是部分样本的目标网址、任务引用或缺失信息说明。来源和答案字段应从提示中排除。附件名和 ID 都是模拟数据。纯文字训练可对比仅传 `text` 与同时传入 `context` 的效果。

需要从训练集划分验证集时，自编样本按 `scenarioId` 分组，MASSIVE 样本按共享的 `sourceId` 分组。同句对照也应留在同一侧。270 条固定评测集单独保留。当前首批数据只有少量真实公开请求，自编样本的三个语言版本共享语义场景。
