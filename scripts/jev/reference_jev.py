"""Dump PyTorch reference tensors for the native Jev audio path.

Runs the checkpoint's own processor + model once and writes:
  mel.bin                 float32 [frames, 128] (processor speech[0])
  audio_embeddings.bin    float32 [audio_tokens, 1024] (encoder + adaptor)
  input_ids.json          token ids with zero placeholders in the audio span
  decision.npz            hidden state + choice/noul/score logits + probabilities
  meta.json               spans, token count, decision position

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/reference_jev.py \
      --audio C:/work/ajev/Qwen-Audio-Jev/examples/audios/noul-reference.wav \
      --output-dir .ai00-x-dev/jev/ref/noul-reference
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

JEV_ROOT = Path(r"C:\work\ajev\Qwen-Audio-Jev")
sys.path.insert(0, str(JEV_ROOT / "src"))

from qwen_audio_jev.hf import JevForAudioDecision  # noqa: E402
from qwen_audio_jev.hf.processing_jev import JevProcessor  # noqa: E402
from qwen_audio_jev.protocol import normalize_request  # noqa: E402

DEFAULT_CRITERIA = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]
DEFAULT_QUESTION = "用户对着桌面 AI 助手说了一句话，请判断这句话属于哪一类交互意图。"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                       default=JEV_ROOT / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny")
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--criteria", default=json.dumps(DEFAULT_CRITERIA, ensure_ascii=False))
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    parsed = json.loads(args.criteria)
    # A list means label-only candidates; pack them as {label: null} so the
    # prompt matches the client's native request builder.
    criteria = {label: None for label in parsed} if isinstance(parsed, list) else parsed
    request = normalize_request({
        "task": "choice",
        "question": args.question,
        "question_id": "q1",
        "criteria": criteria,
        "audio": [str(args.audio.resolve())],
    })

    print("[reference] loading processor ...", flush=True)
    processor = JevProcessor.from_pretrained(args.checkpoint, max_length=8192)
    features = processor(request)
    print("[reference] loading model ...", flush=True)
    model = JevForAudioDecision.from_pretrained(str(args.checkpoint), dtype=torch.float32,
                                                device_map={"": "cpu"}, local_files_only=True)

    with torch.inference_mode():
        embeds = model.get_input_embeddings()(features["input_ids"].clamp(min=0)).masked_fill(
            (features["input_ids"] == -60)[..., None], 0)
        acoustic = model.encode_audio(features["speech"])
        for value, begin, count in zip(acoustic, features["feature_beg"],
                                       features["fake_token_len"]):
            embeds[0, int(begin):int(begin) + int(count)] = value
        result = model(**features)

    speech = features["speech"][0].float().numpy()
    audio_embed = acoustic[0].float().numpy()
    speech.tofile(output / "mel.bin")
    audio_embed.tofile(output / "audio_embeddings.bin")
    (output / "input_ids.json").write_text(json.dumps(
        [int(x) for x in features["input_ids"][0].tolist()]) + "\n")

    heads = model.jev_decision_head
    choice = result.choice_logits[0].float()
    count = len(criteria)
    probabilities = torch.softmax(choice[:count], -1).numpy()
    np.savez(
        output / "decision.npz",
        hidden=result.decision_state[0].float().numpy(),
        choice_logits=choice.numpy(),
        probabilities=probabilities,
        choice_bias=heads.choice.bias.detach().float().numpy(),
        choice_weight=heads.choice.weight.detach().float().numpy(),
    )
    names = list(criteria)
    meta = {
        "audio": str(args.audio.resolve()),
        "question": args.question,
        "criteria": criteria,
        "decision_position": int(features["decision_position"]),
        "feature_beg": [int(x) for x in features["feature_beg"]],
        "token_count": [int(x) for x in features["fake_token_len"]],
        "tokens": int(features["input_ids"].shape[1]),
        "mel_frames": int(speech.shape[0]),
        "audio_tokens": int(audio_embed.shape[0]),
        "top": names[int(np.argmax(probabilities))],
        "probabilities": {name: float(p) for name, p in zip(names, probabilities)},
    }
    (output / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
