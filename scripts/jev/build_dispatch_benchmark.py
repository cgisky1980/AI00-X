"""Build deterministic, grouped challenge fixtures. Never import these in training."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "benchmarks"


def cases():
    rows = []

    def add(group, text, action, locale="zh", **context):
        expected = {"action": action}
        if action == "followup":
            expected["target"] = "linked-1"
        turns = [{"role": "user", "content": text}]
        if "previous" in context:
            turns.insert(0, {"role": "assistant", "content": context["previous"]})
        rows.append(dict(id=f"jev-{len(rows)+1:03}", group=group, locale=locale,
                         turns=turns, context=context, expected=expected, tags=[action]))

    linked = {"tasks": ["linked-1"]}
    ambiguous = {"tasks": ["linked-1", "linked-2"]}
    subjects = "银杏博物馆 青岚滑雪场 海风美术馆 白鹭书局 城南音乐厅 锦溪天文馆 山顶观景台 旧城码头 新桥图书馆 南湾海洋馆".split()
    for s in subjects:
        for q in ["{s}为什么需要预约？", "解释一下{s}这个名字的含义", "举例说明怎么介绍{s}", "把“{s}”翻译成英语", "如果去{s}应该怎样礼貌地提问？"]:
            add("chat_tool", q.format(s=s), "qa")
        for q in ["查询{s}本周开放时间", "{s}今天的门票多少钱？", "帮我搜一下{s}的联系电话", "现在{s}还有预约名额吗？", "查查{s}最新公告"]:
            add("chat_tool", q.format(s=s), "search")
    topics = "低碳通勤 山野急救 陶艺体验 城市照明 海岛生态 亲子阅读 天文观测 手工纸艺 古桥修缮 院落绿化".split()
    for s in topics:
        for q in ["给原来的{s}策划书补预算", "{s}那份方案的结尾再收一下", "沿用上次的{s}报告，增加风险清单", "把现有{s}文稿改成双语", "接着完善{s}活动的第二章"]:
            add("continuation", q.format(s=s), "followup", **linked)
        for q in ["另起一份{s}策划书", "独立制作一套{s}教学课件", "帮我完成{s}的调研报告", "新建{s}项目的招商方案", "不要沿用旧稿，重新做一份{s}预算表"]:
            add("continuation", q.format(s=s), "delegate", **linked)
    for obj in "报价单 说明书 课程表 海报 会议纪要 招聘简章 展览手册 设计稿 验收表 参观指南".split():
        for q in ["把那个{}换掉", "按他说的改一下{}", "处理一下前面那份{}", "接着改{}", "给那份{}加上他们的意见"]:
            add("missing", q.format(obj), "clarify", **ambiguous)
        for q in ["帮我写一份书展{}", "制作春季市集{}", "独立起草儿童节{}", "生成海岛旅行社{}文件", "做一份面向志愿者的{}"]:
            add("missing", q.format(obj), "delegate")
    for part in "摘要 附页 第三节 结尾 标题页 目录 数据表 参考文献 前言 首段".split():
        for q in ["{}再精简一点", "请给{}加英文对照", "把{}移到最后", "继续润色{}", "刚才的{}要重写"]:
            for ctx, prev, action in [(linked, "当前话题关联一份可编辑的手册。", "followup"),
                                      (ambiguous, "当前话题有两份手册，需要指定一份。", "clarify")]:
                add("context", q.format(part), action, previous=prev, **ctx)
    for city in "Osaka Lisbon Helsinki Wellington Kyoto Madrid Sydney Boston Oslo London".split():
        for lang, prompts in [
            ("en", ["How do I pronounce {}?", "Look up today's weather in {}.", "Prepare a slide deck on {}.", "Add a map to the existing {} guide.", "Which of my tasks about {} are still open?"]),
            ("ja", ["{}の読み方を教えて", "{}の今日の天気を調べて", "{}についての発表資料を作成して", "先ほどの{}の原稿に地図を追加して", "{}に関する未完了のタスクを一覧にして"])]:
            for q, action in zip(prompts, ["qa", "search", "delegate", "followup", "tasks"]):
                add("language", q.format(city), action, lang, **(linked if action == "followup" else {}))
    for city in "昆明 宁波 泉州 珠海 南通 长沙 济南 厦门 天津 兰州".split():
        for q, action in [
            ("嗯帮我查一下{}天气", "search"), ("呃搜搜看{}今天的油价", "search"),
            ("那个那个{}最新新闻", "search"), ("我想问问{}这俩字怎么读", "qa"),
            ("嗯为什么{}有四季", "qa"), ("来讲个关于{}的笑话吧啊", "qa"),
            ("帮我做个{}旅游的那个皮皮踢", "delegate"), ("写写一份{}游记发言稿", "delegate"),
            ("继续把{}那篇稿子改短点啊", "followup"), ("哦对之前{}的方案再补两张图", "followup")]:
            add("asr", q.format(city), action, **(linked if action == "followup" else {}))
    return rows


def legacy():
    source = ROOT / "data/route/route-eval-v1.jsonl"
    for line in source.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        old = row["old_label"]
        action = {"tool": "search", "vision": "qa"}.get(old, old)
        ctx = {"tasks": ["linked-1"]} if old == "followup" else {"materials": old == "vision"}
        yield dict(id=row["id"], group=old, locale=row["locale"] or "zh",
                   turns=[dict(role="user", content=row["text"])], context=ctx,
                   expected={"action": action, **({"target": "linked-1"} if old == "followup" else {})},
                   tags=[old], route=row["label"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, records, count in [("jev", cases(), 600), ("legacy", list(legacy()), 330)]:
        if len(records) != count or len({r["id"] for r in records}) != count:
            raise ValueError(f"{name}: wrong count or duplicate id")
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        dest = OUT / (name + ".jsonl")
        if dest.exists() and dest.read_text(encoding="utf8") != content:
            raise ValueError(f"refusing to replace {dest}")
        if not dest.exists():
            dest.write_text(content, encoding="utf8")
        print(name, count)
