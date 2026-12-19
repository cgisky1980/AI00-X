"""Train CUA-specific JEV heads on the shared 0.1B G1N features.

Heads (additive to the semantic package, all linear on the same forward):
  island-cua-route-head.json   labels: other / cua      (should this go to Computer Use?)
  island-cua-action-head.json  labels: read / write / control
  island-cua-args-head.json    labels: complete / missing (are required slots present?)

Run from client/:
  JEV_BACKBONE=01b uv run --with torch --with numpy --with pyarrow scripts/jev/train_cua_heads.py --version cua-heads-v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from jev_backbone import MODEL_SHA, VOCAB_SHA
from semantic_features import extract
from train_route_heads import fit
from train_semantic import calibrate, corpus

OUT_ROOT = Path(__file__).resolve().parents[2] / ".ai00-x-dev" / "models" / "jev" / "candidates"

ROUTE_LABELS = ["other", "cua"]
ACTION_LABELS = ["read", "write", "control"]
ARGS_LABELS = ["complete", "missing"]
ROUTE_THRESHOLDS = (0.5, 0.7, 0.8, 0.85, 0.9, 0.95)

MISSING_TRAIN = [
    # chat / messaging
    "到聊天窗口看群聊", "打开微信看看群里的消息", "去QQ看看聊天记录", "在钉钉里回复一下",
    "帮我在飞书里发条消息", "看看那个群的消息", "帮我读一下最新消息", "在微信里回他一句",
    "翻一下最近的聊天记录", "在QQ里找一下他的发言", "看看谁刚给我发消息了", "到企业微信窗口看看未读",
    # browser
    "在浏览器里打开那个网站", "把那个网页收藏一下", "帮我关掉那个标签页", "在浏览器里填一下那个表单",
    # files
    "把那个文件复制到桌面", "打开那个文件夹", "找到刚才下载的那个文件", "把选中的东西移到别的地方",
    # office documents
    "把文档里那段改一下", "在Excel里把那个单元格填上", "把表格那一列删掉", "在PPT里改一下标题",
    "打开那份文档看看", "把表格里的数据整理一下",
    # other apps / system
    "在邮件里给那个人回一下", "在日历里加个提醒", "在播放器里找一下那首歌", "切到那个窗口",
    "看看那个窗口里写了什么", "把那个程序关掉", "把亮度调一下", "把音量调一下",
    "在设置里把那个开关关掉", "帮我看看电脑现在是什么状态",
]
MISSING_CAL = [
    "到聊天软件窗口看群聊", "打开微信读一下那个群", "帮我在钉钉群里说一声", "去企业微信翻一下聊天记录",
    "在浏览器里打开刚才那个链接", "把那个页面保存下来",
    "打开资源管理器把那个文件删掉", "把文档最后那段删了", "在表格里改一下那个数",
    "在邮件里回复一下那封邮件", "把窗口挪到旁边", "帮我调一下显示设置",
]
PROBE = [
    # chat window tasks
    "到QQ窗口看群聊，RWKV技术研发群",
    "到QQ窗口看群聊，RWKV技术研发群里灭Bug最近说了什么",
    "打开QQ看看RWKV技术研发群最新消息",
    "去微信窗口翻一下和妈妈的聊天记录",
    "帮我在QQ里给灭Bug发一句收到",
    # general desktop app tasks (not chat-only)
    "在文件资源管理器里把选中的文件复制到桌面",
    "看看Chrome当前标签页的标题是什么",
    "在Excel里看看B列第三行的数值",
    "把系统设置里的蓝牙关掉",
    "切到播放器暂停一下",
    "在日历里新建一个明天下午三点的会议",
    "帮我看看前台窗口现在显示什么",
    "帮我把桌面窗口切到记事本",
    "看看记事本里现在写了什么",
    "读一下记事本的正文",
    "在记事本里写测试",
    "看看终端里刚才报了什么错",
    # hard negatives
    "Chrome怎么清除缓存",
    "在记事本里怎么保存",
    "Excel怎么冻结第一行",
    "QQ怎么撤回发错的消息",
    "上网查一下Chrome最近发布了什么新版本",
    "帮我写一份项目周报",
    "什么是量子纠缠",
    "1+1等于几",
    "今天天气怎么样",
]


def action_label(r: dict) -> str | None:
    if r.get("source") == "window":
        explicit = r.get("cua_action")
        if explicit in ACTION_LABELS:
            return explicit
        if r["action"] == "desktop":
            if "chat-read" in r["group"] or "sender-read" in r["group"]:
                return "read"
            if "send-chat" in r["group"]:
                return "write"
            if "general" in r["group"]:
                return "control"
    if r.get("source") == "fresh" and r["action"] == "desktop":
        return "control"
    return None


def train_head(classes: list[str], xs: torch.Tensor, ys: torch.Tensor, groups: list[str],
               cal_mask: torch.Tensor, train_mask: torch.Tensor):
    present = sorted(set(ys[train_mask].tolist()))
    if len(present) != len(classes):
        raise ValueError(f"Unrepresented class in train: present={present} classes={classes}")
    head = fit(xs[train_mask], ys[train_mask], classes)
    report = calibrate(head, xs[cal_mask], ys[cal_mask], [g for g, keep in zip(groups, cal_mask.tolist()) if keep])
    return head, report


def head_metrics(head: dict, xs: torch.Tensor, ys: torch.Tensor, labels: list[str]):
    probs = torch.softmax(xs @ torch.tensor(head["weight"]).T + torch.tensor(head["bias"]), dim=1)
    return probs


def train_all(version: str, extra: list[dict] | None = None, verbose: bool = True) -> dict:
    """Train the three CUA heads; optional ``extra`` rows add real / synthesized data."""
    torch.set_num_threads(2)
    samples, x, inputs = corpus(False)
    extra = extra or []
    extra_texts = [str(item["text"]).strip() for item in extra if str(item.get("text", "")).strip()]
    extra_vec, _ = extract(extra_texts) if extra_texts else ([], None)
    extra_rows = [item for item in extra if str(item.get("text", "")).strip()]
    x_extra = torch.tensor(extra_vec, dtype=torch.float32) if extra_vec else torch.zeros((0, x.shape[1]))

    if verbose:
        print("corpus", len(samples), x.shape, "extra", len(extra_rows), flush=True)

    # ---------- route head: other / cua ----------
    idx = [i for i, r in enumerate(samples) if r.get("locale", "zh") == "zh"]
    xs = x[idx]
    ys = torch.tensor([1 if samples[i]["action"] == "desktop" else 0 for i in idx])
    groups = [samples[i]["group"] for i in idx]
    train_mask = torch.tensor([samples[i]["split"] == "train" for i in idx])
    cal_mask = torch.tensor([samples[i]["split"] == "calibration" for i in idx])
    if extra_rows:
        extra_y, extra_g, extra_tr = [], [], []
        for n, item in enumerate(extra_rows):
            if "route" in item:
                route = item["route"] in ("cua", True, "desktop")
            else:
                route = item.get("action") in ACTION_LABELS
            extra_y.append(1 if route else 0)
            extra_g.append(str(item.get("group") or f"evolved-route-{n // 4}"))
            extra_tr.append(item.get("split", "train") == "train")
        xs = torch.cat([xs, x_extra[:len(extra_rows)]], dim=0)
        ys = torch.cat([ys, torch.tensor(extra_y)], dim=0)
        groups += extra_g
        train_mask = torch.cat([train_mask, torch.tensor(extra_tr)], dim=0)
        cal_mask = torch.cat([cal_mask, torch.tensor([not item for item in extra_tr])], dim=0)
    route_head, route_report = train_head(ROUTE_LABELS, xs, ys, groups, cal_mask, train_mask)
    route_probs = head_metrics(route_head, xs[cal_mask], ys[cal_mask], ROUTE_LABELS)
    pred = route_probs.argmax(1)
    ycal = ys[cal_mask]
    scans = {}
    for threshold in ROUTE_THRESHOLDS:
        hit = route_probs[:, 1] >= threshold
        tp = int((hit & (ycal == 1)).sum())
        fp = int((hit & (ycal == 0)).sum())
        fn = int((~hit & (ycal == 1)).sum())
        scans[str(threshold)] = dict(tp=tp, fp=fp, fn=fn,
                                     precision=round(tp / max(1, tp + fp), 3), recall=round(tp / max(1, tp + fn), 3))
    if verbose:
        print("route", route_report, flush=True)
        for threshold, row in scans.items():
            print(f"route@{threshold}: precision={row['precision']:.3f} recall={row['recall']:.3f} "
                  f"tp={row['tp']} fp={row['fp']} fn={row['fn']}", flush=True)

    # ---------- action head: read / write / control ----------
    labels = [action_label(r) for r in samples]
    idx_a = [i for i, label in enumerate(labels) if label is not None]
    xs_a = x[idx_a]
    ys_a = torch.tensor([ACTION_LABELS.index(labels[i]) for i in idx_a])
    groups_a = [samples[i]["group"] for i in idx_a]
    train_a = torch.tensor([samples[i]["split"] == "train" for i in idx_a])
    cal_a = torch.tensor([samples[i]["split"] == "calibration" for i in idx_a])
    if extra_rows:
        ex_a = [(i, item) for i, item in enumerate(extra_rows) if item.get("action") in ACTION_LABELS]
        if ex_a:
            xs_a = torch.cat([xs_a, x_extra[[i for i, _ in ex_a]]], dim=0)
            ys_a = torch.cat([ys_a, torch.tensor([ACTION_LABELS.index(item["action"]) for _, item in ex_a])], dim=0)
            groups_a += [str(item.get("group") or f"evolved-action-{i // 4}") for i, item in ex_a]
            train_a = torch.cat([train_a, torch.tensor([item.get("split", "train") == "train" for _, item in ex_a])], dim=0)
            cal_a = torch.cat([cal_a, torch.tensor([item.get("split", "train") != "train" for _, item in ex_a])], dim=0)
    action_head, action_report = train_head(ACTION_LABELS, xs_a, ys_a, groups_a, cal_a, train_a)
    if verbose:
        print("action", action_report, flush=True)

    # ---------- args head: complete / missing ----------
    window_idx = [i for i, r in enumerate(samples)
                  if r.get("source") == "window" and r["action"] == "desktop" and r.get("locale", "zh") == "zh"]
    missing_vec, _ = extract(MISSING_TRAIN + MISSING_CAL)
    xs_c = torch.cat([x[window_idx], torch.tensor(missing_vec)], dim=0)
    ys_c = torch.tensor([0] * len(window_idx) + [1] * len(missing_vec))
    train_c = torch.tensor([samples[i]["split"] == "train" for i in window_idx] + [True] * len(MISSING_TRAIN) + [False] * len(MISSING_CAL))
    cal_c = ~train_c
    groups_c = [f"win-complete-{samples[i]['group']}" for i in window_idx] + [f"missing-{i // 4}" for i in range(len(missing_vec))]
    if extra_rows:
        ex_c = [(i, item) for i, item in enumerate(extra_rows) if item.get("args") in ARGS_LABELS]
        if ex_c:
            xs_c = torch.cat([xs_c, x_extra[[i for i, _ in ex_c]]], dim=0)
            ys_c = torch.cat([ys_c, torch.tensor([ARGS_LABELS.index(item["args"]) for _, item in ex_c])], dim=0)
            groups_c += [str(item.get("group") or f"evolved-args-{i // 4}") for i, item in ex_c]
            train_c = torch.cat([train_c, torch.tensor([item.get("split", "train") == "train" for _, item in ex_c])], dim=0)
            cal_c = torch.cat([cal_c, torch.tensor([item.get("split", "train") != "train" for _, item in ex_c])], dim=0)
    args_head, args_report = train_head(ARGS_LABELS, xs_c, ys_c, groups_c, cal_c, train_c)
    if verbose:
        print("args", args_report, flush=True)

    dest = OUT_ROOT / version
    dest.mkdir(parents=True, exist_ok=True)
    report = dict(
        model_version=version, feature_version="spec-base-seedq", model_sha256=MODEL_SHA,
        vocab_sha256=VOCAB_SHA, inputs=inputs, extra_samples=len(extra_rows), heads={},
        route_threshold_scan=scans, gates=dict(
            action_ok=action_report["correct"] / action_report["n"] >= 0.95,
            args_ok=args_report["correct"] / args_report["n"] >= 0.95,
            route_precision_ok=scans["0.9"]["precision"] >= 0.8,
            route_recall_ok=scans["0.9"]["recall"] >= 0.7,
        ),
    )
    for name, head, stats in (
        ("island-cua-route-head.json", route_head, route_report),
        ("island-cua-action-head.json", action_head, action_report),
        ("island-cua-args-head.json", args_head, args_report),
    ):
        path = dest / name
        path.write_text(json.dumps(head, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        report["heads"][name] = dict(calibration=stats, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        probe_vec, _ = extract(PROBE)
        px = torch.tensor(probe_vec)
        rp = head_metrics(route_head, px, None, ROUTE_LABELS)
        ap = head_metrics(action_head, px, None, ACTION_LABELS)
        gp = head_metrics(args_head, px, None, ARGS_LABELS)
        for i, text in enumerate(PROBE):
            print(text, "=> route", ROUTE_LABELS[rp[i].argmax()], round(float(rp[i].max()), 3),
                  "| action", ACTION_LABELS[ap[i].argmax()], round(float(ap[i].max()), 3),
                  "| args", ARGS_LABELS[gp[i].argmax()], round(float(gp[i].max()), 3), flush=True)
        print(dest)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    train_all(args.version)


if __name__ == "__main__":
    main()
