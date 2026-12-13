"""Chinese development expansion. Freeze both calibration and acceptance sources."""
import json
import os
import subprocess
import torch

from train_multidim_heads import (
    DATA, EXTRACTOR, G1N, LABELS, MODEL, OUT, PROMPT, ROOT, VOCAB,
    calibrate, digest, load_features, load_rows, normalized, write_jsonl,
)

RUN = OUT.parent / "multidim-g1n-zh-v2"
TOPICS = "观鸟节 水上运动会 旧城改造 地铁通勤 家政服务 创业大赛 人才交流会 科普巡展 户外婚礼 读者沙龙".split()
# Both labels are annotations of the request itself, before resolving its referent.
PATTERNS = {
    ("new", "complete"): [
        "请拟一份@报名须知", "我需要一张@的流程图", "为@另起草一封正式通知",
        "不必接着旧版写，我需要一套全新的@宣传文案", "根据去年的经验重新策划@",
        "围绕@出一套可打印的练习题", "替我准备@的开场白", "制作@成本明细表",
        "现在@的进度如何", "介绍下@的注意事项", "提供三个关于@的采访问题",
        "查查@有没有发布新的安排", "为什么要举办@", "搜一搜@的咨询电话",
        "@具体有哪些好处", "创建一项任务，调研@的资金来源", "听说过@吗",
        "我不想再谈@了", "从头教我如何准备@", "把这句话翻译成韩语：我喜欢@",
    ],
    ("followup", "complete"): [
        "把《@策划案》的负责人改成小何", "重排《@简介》第二段的顺序",
        "将《@策划书》转成演示文稿", "重启已暂停的@筹备任务",
        "请在《@工作安排》最后写上周五交付", "将@执行清单中的日期统一延后两天",
        "《@》已交的版本字数超了，缩到六百字", "把@的已定目标改为五十人",
    ],
    ("followup", "missing"): [
        "前面聊的@，费用这一块还没写清楚", "之前做的@课件里少了封面",
        "刚才那版@说明太正式，换成日常说法", "那篇@文章请另加一个实例",
        "咱们上回没做完的@计划，麻烦做完", "把那份@讲义重新排个版",
        "@那个表还是按原来的顺序吧", "刚才写的@文案不够简洁，缩减一半",
    ],
    ("new", "missing"): [
        "替我把@的资料发给那个人", "搜一下刚才说的那场@", "打开他们的@报名链接",
        "@有多场，替我报名其中一场", "帮我联系@的那位老师", "把@的文件存到你知道的地方",
        "请按照对方的格式要求写@通告", "给我看看之前说的@照片里的数字",
    ],
}
SHORT = {
    ("new", "complete"): "你好吗|谢谢你的建议|我只是来聊会天|我有点失眠|讲个短故事|今天星期几|此刻北京的天气怎么样|如何理解此前的讨论|不用改，我只想听解释|有几个待处理事项|上一项办妥了没有|我从没说要执行|别继续了|之前那个问题暂时跳过|新开一个任务写诗|告诉我软件怎么安装|做一个家庭账本|我想了解点理财常识",
    ("followup", "missing"): "开头再温和些|收尾能不能短点|去掉最后一句|换个更活泼的标题|文末加上我的署名|上版太啰嗦了|把其中的表格换成图|接下来写剩余的章节|最后的数字改成五百|改成简体字吧|还缺前言|刚才写好的内容再润色一下|换一下段落次序|前面那段删掉|请把字体调大两号|原稿里的日期加粗|标题别动，正文精简些|刚刚发来的那一稿多写两句",
    ("new", "missing"): "发给他吧|我让你看的东西呢|找一下那家店|我要那张照片|你觉得这行吗|这个怎么处理|送到以前的地址|那个值是多少|帮我找他说的书|我要订上次那款|我要去那个网站|把文件传到他那儿|具体到哪儿了",
}


def expansion():
    samples = []
    for pair, patterns in PATTERNS.items():
        samples.extend((p.replace("@", t), *pair) for p in patterns for t in TOPICS)
    for pair, text in SHORT.items():
        samples.extend((s, *pair) for s in text.split("|"))
    source = ROOT / "scripts/jev/data/route/route-train-v1.jsonl"
    for r in load_rows(source):
        if r["locale"] != "zh-CN" or r["old_label"] not in ("qa", "delegate", "projects", "tasks", "navigate"):
            continue
        samples.append((r["text"], "new", "complete"))
    exclude = set()
    for p in (ROOT / "scripts/jev/benchmarks").glob("*.jsonl"):
        exclude.update(normalized(r["turns"][-1]["content"]) for r in load_rows(p))
    for p in DATA.glob("*.jsonl"):
        if p.name.endswith((".train.jsonl", ".calibration.jsonl")):
            exclude.update(normalized(r["text"]) for r in load_rows(p))
    result = []
    for text, continuation, completeness in samples:
        key = normalized(text)
        if key not in exclude:
            result.append(dict(text=text, locale="zh", continuation=continuation, completeness=completeness))
            exclude.add(key)
    return result


def main():
    torch.set_num_threads(2)
    RUN.mkdir(parents=True, exist_ok=True)
    if digest(MODEL) != G1N:
        raise ValueError("wrong backbone")
    samples = expansion()
    prompts = RUN / "extra.prompts.jsonl"
    cache = RUN / "extra.features.jsonl"
    source = RUN / "extra.jsonl"
    config = dict(model_sha256=G1N, vocab_sha256=digest(VOCAB), extractor_sha256=digest(EXTRACTOR))
    metadata = RUN / "extra.cache.json"
    if cache.exists() and (not metadata.exists() or load_rows(source) != samples or
                           json.loads(metadata.read_text()) != dict(config, prompt_sha256=digest(prompts))):
        raise ValueError("Unverified expansion cache. Use a fresh candidate directory.")
    inputs = [dict(text=PROMPT % json.dumps(r["text"], ensure_ascii=False), tier=0) for r in samples]
    if cache.exists() and load_rows(prompts) != inputs:
        raise ValueError("Expansion prompt drift")
    write_jsonl(source, samples)
    write_jsonl(prompts, inputs)
    env = dict(os.environ, DATA=str(prompts), OUT=str(cache), MODEL_PATH=str(MODEL),
               VOCAB_JSON=str(VOCAB), MAX_TOKENS="512", BATCH="16")
    metadata.write_text(json.dumps(dict(config, prompt_sha256=digest(prompts))), encoding="utf8")
    subprocess.run([str(EXTRACTOR)], cwd=ROOT, env=env, check=True)
    features = sorted(load_rows(cache), key=lambda r: r["idx"])
    if [r["idx"] for r in features] != list(range(len(samples))):
        raise ValueError("incomplete expansion")
    extra = torch.tensor([r["hidden"] for r in features], dtype=torch.float32)
    for name, labels in LABELS.items():
        base = json.loads((OUT / f"{name}.manifest.json").read_text())
        if any(base[k] != v for k, v in config.items()) or any(
            base[key + "_sha256"] != digest(DATA / f"{name}.{suffix}.jsonl")
            for key, suffix in [("train", "train"), ("calibration", "calibration"), ("features", "all.features")]
        ):
            raise ValueError(f"{name}: v1 feature or data drift")
        x, y = load_features(name)
        new_y = torch.tensor([labels.index(r[name]) for r in samples])
        train = load_rows(DATA / f"{name}.train.jsonl")
        dev = load_rows(DATA / f"{name}.calibration.jsonl")
        head, report = calibrate(name, torch.cat((x[:1200], extra, x[1200:])),
                                 torch.cat((y[:1200], new_y, y[1200:])), train + samples + dev, 42)
        model = RUN / f"island-{name}-head.json"
        model.write_text(json.dumps(head, allow_nan=False), encoding="utf8")
        report.update(**config, file=model.name, sha256=digest(model), locale="zh", train_count=len(train)+len(samples),
                      expansion_sha256=digest(source), features_sha256=digest(cache), seed=42,
                      train_sha256=digest(DATA / f"{name}.train.jsonl"),
                      calibration_sha256=digest(DATA / f"{name}.calibration.jsonl"))
        (RUN / f"{name}.manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(name, report["per_locale"], report["recommended"])


if __name__ == "__main__":
    main()
