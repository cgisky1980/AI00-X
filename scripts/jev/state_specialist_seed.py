"""Build and audit a small, hand-authored Chinese specialist seed corpus."""
import argparse
import hashlib
import json
import re
from pathlib import Path

SCENES = [
    ("train", "借阅", "查一下《山海经》的借阅状态。", "馆藏查询", "借阅续期", "查询指定书名的库存和借出状态", "延长已有借阅记录", "书名", "山海经",
     "图书馆周一闭馆检修。已借图书可在周二归还，周一不计逾期。大厅正在更换指示牌。",
     "图书馆周一闭馆检修；已借图书可周二归还，周一不计逾期。"),
    ("train", "库存", "查一下仓库里的松木板还有多少。", "库存查询", "库存盘点", "按物料名称查询现有库存", "发起实地盘点任务", "物料", "松木板",
     "盘点确认松木板剩余二十块，其中五块预留给一号工位。旧清单上的三十块已作废，下午再复盘。",
     "松木板剩二十块，五块预留给一号工位；旧清单作废，下午复盘。"),
    ("train", "课程", "帮我查摄影入门的上课时间。", "课程查询", "课程报名", "按课程名称读取排课时间", "为人员提交报名", "课程", "摄影入门",
     "摄影入门改为周四晚七点，仍在二楼教室。周三原安排取消，是否补发讲义尚未决定。",
     "摄影入门改为周四晚七点，地点仍在二楼；周三取消，讲义待定。"),
    ("dev", "打印", "看看三楼打印机的状态。", "设备状态", "报修登记", "查询指定设备目前的在线状态", "提交设备维修申请", "设备", "三楼打印机",
     "三楼打印机下午两点前暂停使用。二楼机器正常，待打印的报名表须在三点前交到前台。",
     "三楼打印机暂停至下午两点；可用二楼机器，报名表三点前交前台。"),
    ("dev", "寄存", "确认南门寄存柜还有没有空位。", "空位查询", "柜门解锁", "按位置查看剩余柜位", "用取件凭证解锁柜门", "位置", "南门寄存柜",
     "南门柜只余两个小格。大件改去东门，东门今晚八点关门。晚间是否加开尚未决定。",
     "南门仅剩两个小格；大件去东门，东门今晚八点关闭，加开待定。"),
    ("eval", "展览", "查查纸艺展几点闭馆。", "展览查询", "门票预约", "读取指定展览的开放与闭馆时间", "为指定日期预留门票", "展览", "纸艺展",
     "纸艺展周六延长到晚上八点，七点半停止入场。周日照常，团体导览暂未确认。",
     "纸艺展周六晚八点闭馆，七点半停止入场；周日照常，团体导览待定。"),
    ("eval", "羽球", "查一下西区羽毛球馆的营业时间。", "场馆查询", "场地预订", "查看指定场馆营业时间", "预留指定日期和时段的场地", "场馆", "西区羽毛球馆",
     "西区羽毛球馆周五提前到晚上六点闭馆，已订六点后的场次自动退款。周六开放时间正在确认。",
     "西区羽毛球馆周五晚六点闭馆，六点后订单自动退款；周六时间待确认。"),
]
TASKS = ("tool-selection", "tool-arguments", "text-summary")
SPLITS = ("train", "dev", "eval")
END = "\n\nUser:"


def render(system, prompt, target, scene):
    return {
        "scene": scene,
        "segments": [
            {"text": f"System: {system}\n\nUser: {prompt}\n\nAssistant: ", "train": False},
            {"text": target + END, "train": True},
        ],
    }


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def examples(scene):
    _, group, request, correct, distractor, capability, distractor_cap, field, value, source, summary = scene
    for candidates, choice in (
        ([(distractor, distractor_cap), (correct, capability)], correct),
        ([(distractor, distractor_cap)], None),
    ):
        listing = "\n".join(f"{name}：{desc}" for name, desc in candidates)
        yield "tool-selection", render(
            "根据已识别的用户意图和候选能力选择一个工具，只返回含工具字段的 JSON。候选均不适用时填 null。",
            f"用户请求：{request}\n候选工具：\n{listing}", encode({"工具": choice}), group,
        )
    for context, args, missing in (
        (f"已确认{field}为「{value}」。", {field: value}, []),
        (f"用户表示之前给出的{field}有误，暂未提供替代值。", {}, [field]),
    ):
        yield "tool-arguments", render(
            "工具已选定。依据当前上下文填写参数，只返回含参数和缺失字段的 JSON。更正后缺失的值填入缺失列表。",
            f"工具：{correct}\n必填参数：{field}，字符串。\n能力：{capability}\n{context}",
            encode({"参数": args, "缺失": missing}), group,
        )
    yield "text-summary", render(
        "把原文提炼成一条中文摘要，最多六十字。保留已确认事项、时间、数量、限制和未定事项。",
        source, summary, group,
    )


def write_dataset(output):
    rows = {(task, split): [] for task in TASKS for split in SPLITS}
    scene_splits = {}
    seen = set()
    for scene in SCENES:
        split, group, _, correct, distractor, _, _, field, value, source, summary = scene
        assert group not in scene_splits and correct != distractor
        scene_splits[group] = split
        assert len(summary) <= 60 and value and field and summary != source
        for task, row in examples(scene):
            prefix, answer = row["segments"]
            prompt = prefix["text"]
            target = answer["text"].removesuffix(END)
            assert prefix["train"] is False and answer["train"] is True
            assert answer["text"].endswith(END) and re.search(r"[\u4e00-\u9fff]", prompt)
            assert (task, prompt) not in seen
            seen.add((task, prompt))
            if task == "tool-selection":
                name = json.loads(target)["工具"]
                if name is not None:
                    assert name == correct and f"\n{name}：" in prompt
            elif task == "tool-arguments":
                args = json.loads(target)
                assert args in ({"参数": {field: value}, "缺失": []}, {"参数": {}, "缺失": [field]})
                if args["参数"]:
                    assert f"「{value}」" in prompt
            rows[task, split].append(row)
    manifest = {}
    for (task, split), items in rows.items():
        path = output / task / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(encode(item) + "\n" for item in items).encode("utf-8")
        path.write_bytes(payload)
        manifest[f"{task}/{split}"] = {
            "rows": len(items), "scenes": sorted({item["scene"] for item in items}),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sum(map(len, rows.values()))} rows, {len(scene_splits)} scenes, {len(manifest)} audited splits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_dataset(parser.parse_args().output)
