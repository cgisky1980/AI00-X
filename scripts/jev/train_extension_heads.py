"""Export experimental Jev heads from the multilingual seed corpus."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from train_island_intent_head import extract, fit, read_jsonl


SPECS = {
    "sentiment": ("positive neutral negative", "Classify the sentiment of this message."),
    "priority": ("urgent high normal low", "Classify the priority of this task."),
    "document_type": ("code doc config data test other", "Classify the type of this document."),
    "feedback": ("bug feature question praise other", "Classify the user's feedback."),
    "code_intent": ("add delete modify query refactor fix", "Classify the intent of this code change."),
    "safety": ("safe review block", "Classify whether this input should be allowed, sent to human review, or blocked."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.jev_root / "src"))
    from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision

    path = args.jev_root / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = JevForAudioDecision.from_pretrained(
        path, dtype=torch.float32, device_map={"": device}, local_files_only=True
    )
    corpus = read_jsonl(Path(__file__).with_name("data") / "extension-head-seed-v1.jsonl")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, (label_text, question) in SPECS.items():
        labels = label_text.split()
        prefix = f"<|im_start|>system\n{question}<|im_end|>\n<|im_start|>user\n"
        rows = [row for row in corpus if row["head"] == name]
        features = extract(rows, model, tokenizer, device, 12, prefix)
        targets = torch.tensor([labels.index(row["label"]) for row in rows])
        tensors = fit(features, targets, class_count=len(labels))
        logits = features @ tensors["weight"].T + tensors["bias"]
        save_file(tensors, str(args.output / f"{name}-text-head.safetensors"), metadata={
            "labels": json.dumps(labels), "prompt_prefix": prefix, "checkpoint": path.name,
            "status": "prototype",
        })
        report[name] = {"train_count": len(rows), "train_correct": int((logits.argmax(1) == targets).sum())}
        print(name, report[name], flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
