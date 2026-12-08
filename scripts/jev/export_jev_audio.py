"""Export the Qwen-Audio-3.1-Jev-Tiny audio encoder and adaptor as one safetensors asset.

The exported file is consumed by the desktop client's native ggml path:
mel filters -> conv encoder -> adaptor -> text backbone embeddings.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/export_jev_audio.py \
      --checkpoint C:/work/ajev/Qwen-Audio-Jev/checkpoints/Qwen-Audio-3.1-Jev-Tiny \
      --output .ai00-x-dev/models/jev/jev-audio-f32.safetensors

模型只保留一份：运行时模型目录是 `.ai00-x-dev/models/jev`（`target/release/models`
是指向它的 junction）。不要再导出到 `.ai00-x-dev/jev/`，否则会多占约 700MB。
"""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

LAYER_RENAMES = {
    "input_layernorm.weight": "input_norm",
    "post_attention_layernorm.weight": "post_norm",
    "self_attn.q_proj.weight": "q",
    "self_attn.k_proj.weight": "k",
    "self_attn.v_proj.weight": "v",
    "self_attn.o_proj.weight": "o",
    "self_attn.q_norm.weight": "q_norm",
    "self_attn.k_norm.weight": "k_norm",
    "mlp.gate_proj.weight": "gate",
    "mlp.up_proj.weight": "up",
    "mlp.down_proj.weight": "down",
}


def f32(handle, key):
    return handle.get_tensor(key).float().numpy()


def export(checkpoint: Path, output: Path) -> dict:
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        files = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]

    tensors = {}
    heads = {}
    for name in files:
        with safe_open(str(checkpoint / name), framework="pt") as handle:
            for key in handle.keys():
                value = f32(handle, key)
                if key == "audio_encoder.conv1.conv.weight":
                    tensors["conv1.weight"] = value
                elif key == "audio_encoder.conv1.conv.bias":
                    tensors["conv1.bias"] = value
                elif key == "audio_encoder.conv2.conv.weight":
                    tensors["conv2.weight"] = value
                elif key == "audio_encoder.conv2.conv.bias":
                    tensors["conv2.bias"] = value
                elif key == "audio_encoder.norm.weight":
                    tensors["final_norm"] = value
                elif key.startswith("audio_encoder.layers."):
                    _, _, layer, rest = key.split(".", 3)
                    renamed = LAYER_RENAMES.get(rest)
                    if renamed is None:
                        raise ValueError("Unknown audio encoder tensor: " + key)
                    tensors[f"layer.{layer}.{renamed}"] = value
                elif key == "audio_adaptor.linear1.weight":
                    tensors["adaptor1.weight"] = value
                elif key == "audio_adaptor.linear1.bias":
                    tensors["adaptor1.bias"] = value
                elif key == "audio_adaptor.linear2.weight":
                    tensors["adaptor2.weight"] = value
                elif key == "audio_adaptor.linear2.bias":
                    tensors["adaptor2.bias"] = value
                elif key.startswith("jev_decision_head."):
                    heads[key] = value

    required = {
        "conv1.weight": (1280, 128, 3),
        "conv2.weight": (1536, 1280, 3),
        "conv2.bias": (1536,),
        "final_norm": (1536,),
        "adaptor1.weight": (2048, 6144),
        "adaptor2.weight": (1024, 2048),
    }
    for name, shape in required.items():
        if tensors[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {tensors[name].shape}")

    mel = np.load(checkpoint / "mel_filters.npz")
    tensors["mel_filters"] = mel["mel_128"].astype(np.float32)
    tensors["decision_bias"] = np.concatenate([
        heads["jev_decision_head.choice.bias"],
        heads["jev_decision_head.noul.bias"],
        heads["jev_decision_head.score.bias"],
    ]).astype(np.float32)

    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output))

    config = {
        "format": 1,
        "source": "Qwen-Audio-3.1-Jev-Tiny",
        "audio": {
            "sample_rate": 16000,
            "mel_bins": 128,
            "n_fft": 400,
            "hop": 160,
            "window_frames": 6000,
            "downsample": 16,
        },
        "encoder": {
            "conv_dim": 1280,
            "encoder_dim": 1536,
            "layers": 5,
            "heads": 16,
            "kv_heads": 8,
            "head_dim": 128,
            "intermediate": 4608,
            "block_size": 4,
            "rope_theta": 1000000.0,
            "rms_eps": 1e-6,
        },
        "adaptor": {
            "downsample_rate": 4,
            "ffn_dim": 2048,
            "text_dim": 1024,
            "layers": 0,
        },
        "decision": {
            "rows": 75,
            "choice": [0, 64],
            "noul": [64, 65],
            "score": [65, 75],
            "note": "add decision_bias after slicing the GGUF output rows",
        },
    }
    config_path = output.with_suffix(".json")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return {"output": str(output), "bytes": output.stat().st_size,
            "tensors": len(tensors), "config": str(config_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint.resolve(), args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
