"""Fit and compare nine-way linear heads on frozen Jev text decision states."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer


LABELS = ("qa", "vision", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify")
CONTEXT_KEYS = ("materials", "history", "linkedTaskIds", "projects", "tasks", "workbenches")
PREFIX = (
    "<|im_start|>system\nClassify the user's request for the desktop assistant. "
    "Use any supplied context.<|im_end|>\n<|im_start|>user\n"
)
PROMPT_EXPERIMENTS = {
    "label-definitions": (
        "Choose the request's route: qa for answering, vision for interpreting attached images, "
        "desktop for operating an app or page, navigate for visiting a known URL only, "
        "delegate for a new deliverable, followup for continuing an identified assignment, "
        "projects for project queries, tasks for task queries, clarify for missing information."
    ),
    "context-check": (
        "Classify the user's request for the desktop assistant. Read evidence in the text, "
        "history, attachments, and task or project candidates. An absent image, unknown URL, "
        "or ambiguous target calls for clarification. A visit followed by UI actions is desktop "
        "operation. A status lookup differs from continuing work on an existing task."
    ),
    "zh-context": (
        "判断桌面助手的请求类型。结合原文、附件、历史和候选项目任务。"
        "区分普通问答、识图、桌面操作、只访问网址、新委托、继续已有委托、"
        "查询项目、查询任务、需要澄清。缺附件、网址或目标不明确时应澄清。"
    ),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


MORE_PROMPTS = {
    "grouped": (
        "分三组判断：获取信息（问答、识图、查项目、查任务）；执行（桌面操作、"
        "只打开网址、新建交付、继续已有委托）；缺少必需信息时澄清。"
        "根据请求和已有证据判断具体类别。", ""
    ),
    "contrast-examples": (
        "按请求和上下文分类。只打开明确网址→navigate；打开后点击→desktop。"
        "问现有任务进度→tasks；继续该任务→followup；要求产出新文件→delegate。"
        "问项目而非任务→projects；已有图片且问图→vision；"
        "需要的图片缺失或多个候选无法区分→clarify；解释概念→qa。", ""
    ),
    "post-checklist": (
        "Classify the user's request for the desktop assistant. Use any supplied context.",
        "<|im_end|>\n<|im_start|>assistant\n"
        "Check the target, required attachment, and requested action. "
        "Separate lookup from continuation, single-site navigation from UI operation, "
        "and a new deliverable from work on an existing assignment. Decision: "
    ),
    "structured-policy": (
        '判断请求路由。规则：{"read":["qa","vision","projects","tasks"],'
        '"act":["navigate","desktop","delegate","followup"],"ask":["clarify"]}。'
        "读图需要附件；导航需要明确网站且只访问；继续需要可定位的任务；"
        "问状态走读取；目标不明确且影响选择时走澄清。", ""
    ),
}


def extract(rows, model, tokenizer, device, batch_size, prefix=PREFIX, suffix=""):
    decision_id = tokenizer.convert_tokens_to_ids("<decide>")
    prompts = []
    for row in rows:
        context = row.get("context", {key: row[key] for key in CONTEXT_KEYS if key in row})
        payload = json.dumps({"text": row["text"], **context}, ensure_ascii=False, separators=(",", ":"))
        prompts.append(prefix + payload + suffix + "<decide>")

    tokenizer.padding_side = "right"
    states = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            tokens = tokenizer(
                prompts[start:start + batch_size], add_special_tokens=False, padding=True, return_tensors="pt"
            )
            ids = tokens.input_ids.to(device)
            positions = tokens.attention_mask.sum(dim=1).to(device) - 1
            samples = torch.arange(len(ids), device=device)
            if not ids[samples, positions].eq(decision_id).all() or not ids.eq(decision_id).sum(1).eq(1).all():
                raise ValueError(f"Invalid decision token in batch starting at {start}")
            # Right padding follows the decision token, so the causal decoder cannot attend to it.
            hidden = model._decoder(input_ids=ids, use_cache=False).last_hidden_state
            selected = hidden[samples, positions]
            if start == 0 and len(ids) > 1:
                single = model._decoder(input_ids=ids[:1, :int(positions[0]) + 1], use_cache=False)
                torch.testing.assert_close(selected[0], single.last_hidden_state[0, -1], atol=0.025, rtol=0.01)
            states.append(selected.float().cpu())
            if start == 0 or start // 256 != (start + len(ids)) // 256 or start + len(ids) == len(prompts):
                print(f"Extracted {start + len(ids)}/{len(prompts)}", flush=True)
    result = torch.cat(states)
    if result.shape != (len(rows), 1024) or not result.isfinite().all():
        raise ValueError(f"Invalid feature matrix: {result.shape}")
    return result


def fit(features, labels, sample_weights=None, class_count=len(LABELS)):
    torch.manual_seed(42)
    mean = features.mean(0)
    scale = features.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    head = torch.nn.Linear(features.shape[1], class_count)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=120, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        errors = torch.nn.functional.cross_entropy(head(normalized), labels, reduction="none")
        data_loss = errors.mean() if sample_weights is None else (errors * sample_weights).sum() / sample_weights.sum()
        value = data_loss + 0.01 * head.weight.square().sum()
        value.backward()
        return value

    optimizer.step(loss)
    with torch.no_grad():
        weight = head.weight / scale
        bias = head.bias - weight @ mean
        torch.testing.assert_close(head(normalized), features @ weight.T + bias, atol=2e-4, rtol=1e-4)
        return {"weight": weight.contiguous(), "bias": bias.contiguous()}


def evaluate(logits, labels):
    confidence, prediction = logits.softmax(1).max(1)
    counts = torch.bincount(labels * len(LABELS) + prediction, minlength=len(LABELS) ** 2)
    confusion = counts.reshape(len(LABELS), len(LABELS))
    correct = labels == prediction
    f1 = 2 * confusion.diag() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return {
        "correct": int(correct.sum()),
        "count": len(labels),
        "accuracy": correct.float().mean().item(),
        "macro_f1": f1.mean().item(),
        "per_class": {
            label: {"correct": int(confusion[i, i]), "count": int(confusion[i].sum()), "f1": f1[i].item()}
            for i, label in enumerate(LABELS)
        },
        "thresholds": {
            str(level): {"count": int((confidence >= level).sum()),
                         "correct": int((correct & (confidence >= level)).sum())}
            for level in (0.7, 0.8, 0.9)
        },
        "confusion": confusion.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--dataset", type=Path, help="Evaluate existing heads on a separate JSONL dataset")
    parser.add_argument("--head", type=Path, action="append", default=[])
    parser.add_argument("--balance-augmentation", action="store_true",
                        help="Give the seed and template samples equal total weight")
    parser.add_argument("--compare-architectures", action="store_true",
                        help="Benchmark frozen-feature MLP and nearest-neighbor alternatives")
    parser.add_argument("--compare-prompts", action="store_true",
                        help="Refit the balanced linear head for each alternative prompt")
    parser.add_argument("--more-prompts", action="store_true")
    parser.add_argument("--compare-factored", action="store_true")
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--extra-training", type=Path)
    parser.add_argument("--targeted-training", type=Path)
    parser.add_argument("--targeted-eval", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if bool(args.dataset) != bool(args.head):
        parser.error("--dataset and --head must be supplied together")
    if args.head and args.balance_augmentation:
        parser.error("--balance-augmentation requires training")
    if args.compare_architectures and args.head:
        parser.error("--compare-architectures requires training")
    if args.compare_prompts and (args.head or args.balance_augmentation or args.compare_architectures):
        parser.error("--compare-prompts is a standalone training experiment")
    if (args.more_prompts or args.holdout) and not args.compare_prompts:
        parser.error("--more-prompts and --holdout require --compare-prompts")
    if args.compare_factored and not args.more_prompts:
        parser.error("--compare-factored requires --more-prompts")
    if args.extra_training and (not args.more_prompts or args.compare_factored):
        parser.error("--extra-training requires --more-prompts without --compare-factored")
    if bool(args.targeted_training) != bool(args.targeted_eval) or (args.targeted_training and not args.extra_training):
        parser.error("targeted comparison requires --targeted-training, --targeted-eval and --extra-training")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.jev_root / "src"))
    from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision

    client = Path(__file__).resolve().parents[2]
    data = client / "scripts" / "jev" / "data"
    seed = [] if args.head else read_jsonl(data / "island-intent-train-v1.jsonl")
    train = [] if args.head else seed + read_jsonl(data / "island-intent-train-v2-augmentation.jsonl")
    test_path = args.dataset or client / "test" / "island-intent-eval-v1.jsonl"
    test = read_jsonl(test_path)
    checkpoint = args.jev_root / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = JevForAudioDecision.from_pretrained(
        checkpoint, dtype=torch.float32, device_map={"": device}, local_files_only=True
    )
    if args.compare_prompts:
        external = read_jsonl(client / "test" / "island-intent-eval-en-ja-v1.jsonl")
        compare_prompts(args.output, checkpoint.name, model, tokenizer, device, args.batch_size,
                        seed, train, test, external, args.more_prompts,
                        read_jsonl(args.holdout) if args.holdout else [], args.compare_factored,
                        read_jsonl(args.extra_training) if args.extra_training else [],
                        read_jsonl(args.targeted_training) if args.targeted_training else [],
                        read_jsonl(args.targeted_eval) if args.targeted_eval else [])
        return
    external = read_jsonl(client / "test" / "island-intent-eval-en-ja-v1.jsonl") if args.compare_architectures else []
    features = extract(train + test + external, model, tokenizer, device, args.batch_size)
    x_train, x_test, x_external = features.split((len(train), len(test), len(external)))
    y_train = torch.tensor([LABELS.index(row["label"]) for row in train])
    y_test = torch.tensor([LABELS.index(row["kind"]) for row in test])
    report = {"device": device, "checkpoint": checkpoint.name, "labels": LABELS, "runs": {}}
    if args.compare_architectures:
        compare_architectures(args.output, x_train, y_train, x_test, y_test, x_external, external, len(seed))
        return
    if args.head:
        locales = sorted({row["locale"] for row in test})
        for path in args.head:
            tensors = load_file(str(path))
            logits = x_test @ tensors["weight"].T + tensors["bias"]
            report["runs"][path.stem] = {"overall": evaluate(logits, y_test), "by_locale": {}}
            for locale in locales:
                mask = torch.tensor([row["locale"] == locale for row in test])
                report["runs"][path.stem]["by_locale"][locale] = evaluate(logits[mask], y_test[mask])
            probabilities = logits.softmax(1)
            report["runs"][path.stem]["predictions"] = [
                {"id": row["id"], "locale": row["locale"], "expected": row["kind"],
                 "predicted": LABELS[int(probs.argmax())], "confidence": float(probs.max())}
                for row, probs in zip(test, probabilities)
            ]
        (args.output / "external-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
    variants = [(str(len(seed)), len(seed), None), (str(len(train)), len(train), None)]
    if args.balance_augmentation:
        weights = torch.ones(len(train))
        weights[len(seed):] = len(seed) / (len(train) - len(seed))
        variants = [(f"{len(train)}-balanced", len(train), weights)]
    for name, count, weights in variants:
        tensors = fit(x_train[:count], y_train[:count], weights)
        output = args.output / f"island-intent-head-{name}.safetensors"
        metadata = {"labels": json.dumps(LABELS), "checkpoint": checkpoint.name, "prompt_prefix": PREFIX}
        save_file(tensors, str(output), metadata=metadata)
        loaded = load_file(str(output))
        logits = x_test @ loaded["weight"].T + loaded["bias"]
        report["runs"][name] = evaluate(logits, y_test)
        print(f"Trained {name}: {report['runs'][name]['correct']}/{len(test)} correct", flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare_architectures(output, x, y, original, original_labels, external, rows, seed_count):
    torch.manual_seed(42)
    mean = x.mean(0)
    std = x.std(0, correction=0).clamp_min(1e-5)
    normalized = (x - mean) / std
    evaluation = torch.cat((original, external))
    test_normalized = (evaluation - mean) / std
    weights = torch.ones(len(x))
    weights[seed_count:] = seed_count / (len(x) - seed_count)
    linear = fit(x, y, weights)

    mlp = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, len(LABELS)))
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=0.001, weight_decay=0.05)
    for _ in range(60):
        for indices in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            losses = torch.nn.functional.cross_entropy(mlp(normalized[indices]), y[indices], reduction="none")
            ((losses * weights[indices]).sum() / weights[indices].sum()).backward()
            optimizer.step()

    with torch.no_grad():
        similarity = torch.nn.functional.normalize(test_normalized) @ torch.nn.functional.normalize(normalized).T
        scores, neighbors = similarity.topk(15, dim=1)
        votes = (scores / 0.1).softmax(1)
        knn = torch.zeros(len(evaluation), len(LABELS)).scatter_add_(1, y[neighbors], votes)
        predictions = {
            "linear-balanced": evaluation @ linear["weight"].T + linear["bias"],
            "mlp-64": mlp(test_normalized),
            "cosine-15nn": knn.clamp_min(1e-12).log(),
        }
    results = {}
    for name, logits in predictions.items():
        slices = {"original": evaluate(logits[:len(original)], original_labels)}
        external_logits = logits[len(original):]
        for locale in sorted({row["locale"] for row in rows}):
            indices = [index for index, row in enumerate(rows) if row["locale"] == locale]
            labels = torch.tensor([LABELS.index(rows[index]["kind"]) for index in indices])
            slices[locale] = evaluate(external_logits[indices], labels)
        results[name] = slices
        print(name, {key: value["correct"] for key, value in slices.items()}, flush=True)
    (output / "architecture-comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def compare_prompts(output, checkpoint, model, tokenizer, device, batch_size, seed, train, test, external,
                    more=False, holdout=(), factored=False, extra=(), targeted=(), targeted_eval=()):
    labels = torch.tensor([LABELS.index(row["label"]) for row in train])
    evaluation = test + external + list(holdout) + list(targeted_eval)
    expected = torch.tensor([LABELS.index(row["kind"]) for row in evaluation])
    by_set = {"original": torch.arange(len(test))}
    for locale in sorted({row["locale"] for row in external}):
        by_set[locale] = torch.tensor([len(test) + i for i, row in enumerate(external) if row["locale"] == locale])
    if holdout:
        by_set["holdout"] = torch.arange(len(test) + len(external), len(evaluation) - len(targeted_eval))
    if targeted_eval:
        by_set["targeted-eval"] = torch.arange(len(evaluation) - len(targeted_eval), len(evaluation))
    weights = torch.ones(len(train))
    weights[len(seed):] = len(seed) / (len(train) - len(seed))
    variants = {"baseline": PREFIX}
    variants.update({
        name: f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n"
        for name, instruction in PROMPT_EXPERIMENTS.items()
    })
    report = {}
    formats = {name: (prefix, "") for name, prefix in variants.items()}
    if more:
        formats = {"zh-context": formats["zh-context"]}
        formats.update({
            name: (f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n", suffix)
            for name, (instruction, suffix) in MORE_PROMPTS.items()
        })
    if factored:
        formats = {"contrast-examples": formats["contrast-examples"]}
    if extra:
        formats = {"contrast-examples": formats["contrast-examples"]}
    for name, (prefix, suffix) in formats.items():
        print(f"Prompt: {name}", flush=True)
        features = extract(train + list(extra) + list(targeted) + evaluation, model, tokenizer, device,
                           batch_size, prefix, suffix)
        fit_x, targeted_x, test_x = features.split((len(train) + len(extra), len(targeted), len(evaluation)))
        head = fit(fit_x[:len(train)], labels, weights)
        logits = test_x @ head["weight"].T + head["bias"]
        report[name] = {key: evaluate(logits[indices], expected[indices]) for key, indices in by_set.items()}
        if extra:
            expanded_labels = torch.cat((labels, torch.tensor([LABELS.index(row["label"]) for row in extra])))
            expanded_weights = torch.cat((weights, torch.full((len(extra),), len(seed) / len(extra))))
            expanded = fit(fit_x, expanded_labels, expanded_weights)
            expanded_logits = test_x @ expanded["weight"].T + expanded["bias"]
            report["expanded"] = {key: evaluate(expanded_logits[ix], expected[ix]) for key, ix in by_set.items()}
            save_file(expanded, str(output / "island-expanded.safetensors"), metadata={
                "labels": json.dumps(LABELS), "checkpoint": checkpoint, "prompt_prefix": prefix,
                "prompt_suffix": suffix,
            })
            if targeted:
                all_x = torch.cat((fit_x, targeted_x))
                all_y = torch.cat((expanded_labels, torch.tensor([LABELS.index(row["label"]) for row in targeted])))
                all_weights = torch.cat((expanded_weights, torch.full((len(targeted),), 0.25 * len(seed) / len(targeted))))
                updated = fit(all_x, all_y, all_weights)
                updated_logits = test_x @ updated["weight"].T + updated["bias"]
                rescored = updated_logits.clone()
                top = updated_logits.topk(2, dim=1)
                for pair in (("delegate", "qa"), ("delegate", "vision"), ("delegate", "followup"),
                             ("tasks", "projects"), ("desktop", "vision"), ("desktop", "navigate")):
                    i, j = (LABELS.index(label) for label in pair)
                    eligible = ((top.indices == i).any(1) & (top.indices == j).any(1)
                                & (top.values[:, 0] - top.values[:, 1] < 2.0))
                    subset = (all_y == i) | (all_y == j)
                    binary = fit(all_x[subset], (all_y[subset] == j).long(), all_weights[subset], class_count=2)
                    pair_logits = test_x[eligible] @ binary["weight"].T + binary["bias"]
                    total = updated_logits[eligible][:, [i, j]].logsumexp(1, keepdim=True)
                    rescored[eligible, i] = (total + pair_logits.log_softmax(1))[:, 0]
                    rescored[eligible, j] = (total + pair_logits.log_softmax(1))[:, 1]
                for name_, scores in (("targeted", updated_logits), ("targeted-pairwise", rescored)):
                    report[name_] = {key: evaluate(scores[ix], expected[ix]) for key, ix in by_set.items()}
                save_file(updated, str(output / "island-targeted.safetensors"), metadata={
                    "labels": json.dumps(LABELS), "checkpoint": checkpoint, "prompt_prefix": prefix,
                    "prompt_suffix": suffix,
                })
        if factored:
            fit_x, test_x = features[:len(train)], features[len(train):]
            clarify = labels == LABELS.index("clarify")
            gate = fit(fit_x, clarify.long(), weights, class_count=2)
            choice = fit(fit_x[~clarify], labels[~clarify], weights[~clarify], class_count=len(LABELS) - 1)
            gate_logits = (test_x @ gate["weight"].T + gate["bias"]).log_softmax(1)
            choice_logits = (test_x @ choice["weight"].T + choice["bias"]).log_softmax(1)
            combined = torch.cat((choice_logits + gate_logits[:, :1], gate_logits[:, 1:]), dim=1)
            report["binary-then-choice"] = {
                key: evaluate(combined[indices], expected[indices]) for key, indices in by_set.items()
            }
            save_file({
                "gate.weight": gate["weight"], "gate.bias": gate["bias"],
                "choice.weight": choice["weight"], "choice.bias": choice["bias"],
            }, str(output / "island-binary-then-choice.safetensors"), metadata={
                "labels": json.dumps(LABELS), "checkpoint": checkpoint, "prompt_prefix": prefix,
                "prompt_suffix": suffix, "architecture": "binary-then-choice",
            })
        save_file(head, str(output / f"island-prompt-{name}.safetensors"), metadata={
            "labels": json.dumps(LABELS), "checkpoint": checkpoint, "prompt_prefix": prefix,
            "prompt_suffix": suffix,
        })
        (output / "prompt-comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(name, {key: value["correct"] for key, value in report[name].items()}, flush=True)


if __name__ == "__main__":
    main()
