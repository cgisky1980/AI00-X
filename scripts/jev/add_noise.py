"""Add reproducible Gaussian-noise variants to the TTS intent evaluation set.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/add_noise.py \
      --dir .ai00-x-dev/jev/eval/clean
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf


def add_noise(samples, snr_db, seed):
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms <= 1e-9:
        return samples
    noise_rms = rms / (10 ** (snr_db / 20))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_rms, samples.shape).astype(np.float32)
    return np.clip(samples + noise, -1.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--snr", default="10,5")
    parser.add_argument("--ids", default="", help="comma-separated base ids to noisify")
    args = parser.parse_args()
    root = args.dir.resolve()
    manifest = json.loads((root / "manifest-clean.json").read_text(encoding="utf-8"))
    snrs = [float(value) for value in args.snr.split(",")]
    selected = set(args.ids.split(",")) if args.ids else None

    def base_of(item_id):
        match = re.match(r"^(.*)-(huihui|kangkang|yaoyao)$", item_id)
        return match.group(1) if match else item_id

    combined = list(manifest)
    for snr in snrs:
        out_dir = root.parent / f"noisy{int(snr)}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(manifest):
            if selected is not None and base_of(item["id"]) not in selected:
                continue
            samples, rate = sf.read(item["path"], dtype="float32", always_2d=False)
            if rate != 16000:
                raise ValueError(f"{item['path']} is {rate} Hz")
            noisy = add_noise(samples, snr, 20261206 + index + int(snr) * 1000)
            out_path = out_dir / f"{item['id']}.wav"
            sf.write(out_path, noisy, 16000, subtype="PCM_16")
            combined.append({
                **item,
                "id": f"{item['id']}-n{int(snr)}",
                "path": str(out_path),
                "variant": f"noisy{int(snr)}",
                "tags": [*item.get("tags", []), f"noise{int(snr)}"],
            })
    (root.parent / "manifest.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"clean": len(manifest), "total": len(combined),
                      "manifest": str(root.parent / "manifest.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
