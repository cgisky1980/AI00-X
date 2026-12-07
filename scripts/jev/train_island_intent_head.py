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


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract(rows, model, tokenizer, device, batch_size):
    decision_id = tokenizer.convert_tokens_to_ids("<decide>")
    prompts = []
    for row in rows:
        context = row.get("context", {key: row[key] for key in CONTEXT_KEYS if key in row})
        payload = json.dumps({"text": row["text"], **context}, ensure_ascii=False, separators=(",", ":"))
        prompts.append(PREFIX + payload + "<decide>")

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


def fit(features, labels):
    torch.manual_seed(42)
    mean = features.mean(0)
    scale = features.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    head = torch.nn.Linear(features.shape[1], len(LABELS))
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=120, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        value = torch.nn.functional.cross_entropy(head(normalized), labels) + 0.01 * head.weight.square().sum()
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
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.jev_root / "src"))
    from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision

    client = Path(__file__).resolve().parents[2]
    data = client / "scripts" / "jev" / "data"
    seed = read_jsonl(data / "island-intent-train-v1.jsonl")
    train = seed + read_jsonl(data / "island-intent-train-v2-augmentation.jsonl")
    test = read_jsonl(client / "test" / "island-intent-eval-v1.jsonl")
    checkpoint = args.jev_root / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = JevForAudioDecision.from_pretrained(
        checkpoint, dtype=torch.float32, device_map={"": device}, local_files_only=True
    )
    features = extract(train + test, model, tokenizer, device, args.batch_size)
    x_train, x_test = features.split((len(train), len(test)))
    y_train = torch.tensor([LABELS.index(row["label"]) for row in train])
    y_test = torch.tensor([LABELS.index(row["kind"]) for row in test])
    report = {"device": device, "checkpoint": checkpoint.name, "labels": LABELS, "runs": {}}
    for count in (len(seed), len(train)):
        tensors = fit(x_train[:count], y_train[:count])
        output = args.output / f"island-intent-head-{count}.safetensors"
        metadata = {"labels": json.dumps(LABELS), "checkpoint": checkpoint.name, "prompt_prefix": PREFIX}
        save_file(tensors, str(output), metadata=metadata)
        loaded = load_file(str(output))
        logits = x_test @ loaded["weight"].T + loaded["bias"]
        report["runs"][str(count)] = evaluate(logits, y_test)
        print(f"Trained on {count}: {report['runs'][str(count)]['correct']}/{len(test)} correct", flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
