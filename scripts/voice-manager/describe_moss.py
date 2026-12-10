"""
用本地 MOSS-Audio-4B-Instruct 批量生成音色描述，写入 VoiceFile.description。

运行（复用已装好 torch 的本地环境）：
  & "C:\\work\\music-flamingo\\.venv\\Scripts\\python.exe" scripts/voice-manager/describe_moss.py --limit 20

说明：
- 模型：C:\\work\\weights\\MOSS-Audio-4B-Instruct（MOSS 家族通用音频理解，4B）。
- 推理代码：本目录 moss_audio_ref/（来自 C:\\work\\musicdl\\references\\moss-audio，
  Apache-2.0，已打 transformers 5.x 兼容补丁）。
- 音频：speakers_cloned 的原始参考 wav，默认只取前 10 秒。
- 进度：.ai00-x-dev/models/tts/voice-descriptions-progress.json，可断点续跑。
- 已删除的音色（JSON 不存在）会跳过，不会重建。
"""
from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import sys
import time
import types
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

# 该环境没有 torchaudio；processing 里只是未使用的 import。
_torchaudio_stub = types.ModuleType("torchaudio")
_torchaudio_stub.__spec__ = importlib.machinery.ModuleSpec("torchaudio", loader=None)
sys.modules.setdefault("torchaudio", _torchaudio_stub)

CLIENT_DIR = Path(__file__).resolve().parents[2]
VOICES_DIR = CLIENT_DIR / ".ai00-x-dev" / "models" / "tts" / "preset_speakers"
PROGRESS = CLIENT_DIR / ".ai00-x-dev" / "models" / "tts" / "voice-descriptions-progress.json"
INDEX_JSON = Path("C:/work/ai00-tts/qwen3-tts-rust/speakers_cloned/index.json")
SOURCE_ROOTS = [
    Path("C:/work/ai00-tts/qwen3-tts-rust/参考/800+克隆必备音色素材合集"),
    Path("C:/work/rwkv-tts2/参考项目/800+克隆必备音色素材合集"),
]
MODEL = "C:/work/weights/MOSS-Audio-4B-Instruct"
# 本地 vendored 的 MOSS-Audio 推理代码（Apache-2.0，已打 transformers 5.x 兼容补丁）。
MOSS_REPO = Path(__file__).resolve().parent / "moss_audio_ref"
sys.path.insert(0, str(MOSS_REPO))

from src.modeling_moss_audio import MossAudioModel  # noqa: E402
from src.processing_moss_audio import MossAudioProcessor  # noqa: E402

PROMPT = (
    "请用中文描述这段人声的音色：性别、年龄感、音高与音色特点、语速、情绪、适合场景。"
    "只输出一句不超过 40 字的描述，不要复述内容，不要评价好坏，不要重复。"
)


def load_audio(path: Path, sample_rate: int, max_seconds: float) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != sample_rate:
        data = librosa.resample(data, orig_sr=sr, target_sr=sample_rate)
    max_len = int(max_seconds * sample_rate)
    return np.asarray(data[:max_len], dtype=np.float32)


def load_source_map() -> dict[str, Path]:
    index = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    mapping: dict[str, Path] = {}
    for item in index.get("speakers", []):
        rel = item.get("source")
        if not rel:
            continue
        for root in SOURCE_ROOTS:
            candidate = root / rel
            if candidate.exists():
                mapping[item["id"]] = candidate
                break
    return mapping


def list_voice_files() -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for gender_dir in sorted(VOICES_DIR.iterdir()):
        if not gender_dir.is_dir():
            continue
        for file in sorted(gender_dir.glob("*.json")):
            files.append((f"{gender_dir.name}/{file.stem}", file))
    return files


def load_progress() -> dict:
    if PROGRESS.exists():
        try:
            return json.loads(PROGRESS.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_progress(progress: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, PROGRESS)


def clean_description(text: str) -> str:
    text = " ".join(text.split())
    for prefix in ("描述：", "描述:", "音色描述：", "音色描述:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.strip().strip('"“”')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个（0=全部）")
    parser.add_argument("--start", type=int, default=0, help="跳过前 N 个")
    parser.add_argument("--ids", default="", help="只处理这些 id，逗号分隔")
    parser.add_argument("--force", action="store_true", help="忽略进度重新生成")
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--dry", action="store_true", help="只打印，不写文件")
    args = parser.parse_args()

    files = list_voice_files()
    source_map = load_source_map()
    progress = {} if args.force else load_progress()

    wanted = set(filter(None, (item.strip() for item in args.ids.split(","))))
    pending = [
        (voice_id, file)
        for voice_id, file in files
        if (not wanted or voice_id in wanted)
        and (args.force or voice_id not in progress)
        and voice_id in source_map
    ]
    pending = pending[args.start:]
    if args.limit > 0:
        pending = pending[: args.limit]
    if not pending:
        print("nothing to do")
        return

    print(f"voices total={len(files)} pending={len(pending)}", flush=True)
    started = time.time()
    model = MossAudioModel.from_pretrained(
        MODEL,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    processor = MossAudioProcessor.from_pretrained(
        MODEL, trust_remote_code=True, enable_time_marker=True
    )
    sample_rate = processor.config.mel_sr

    for index, (voice_id, file) in enumerate(pending, start=1):
        if not file.exists():
            print(f"[{index}/{len(pending)}] {voice_id} skipped (deleted)", flush=True)
            continue
        audio_path = source_map.get(voice_id)
        if not audio_path or not audio_path.exists():
            print(f"[{index}/{len(pending)}] {voice_id} skipped (no audio)", flush=True)
            continue
        t0 = time.time()
        try:
            audio = load_audio(audio_path, sample_rate, args.max_seconds)
            inputs = processor(text=PROMPT, audios=[audio], return_tensors="pt")
            inputs = inputs.to(model.device)
            if inputs.get("audio_data") is not None:
                inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
            inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.05,
                    use_cache=True,
                )
            text = processor.decode(
                out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            description = clean_description(text)
            if not description:
                raise ValueError("empty description")
            if not args.dry:
                if not file.exists():
                    print(f"[{index}/{len(pending)}] {voice_id} skipped (deleted during run)", flush=True)
                    continue
                voice = json.loads(file.read_text(encoding="utf-8"))
                voice["description"] = description
                tmp = file.with_suffix(".tmp")
                tmp.write_text(json.dumps(voice, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, file)
                progress[voice_id] = {"description": description, "at": int(time.time())}
                if index % 10 == 0:
                    save_progress(progress)
            elapsed = time.time() - t0
            print(
                f"[{index}/{len(pending)}] {voice_id} {elapsed:.1f}s {description}",
                flush=True,
            )
        except Exception as error:
            import traceback

            traceback.print_exc()
            print(f"[{index}/{len(pending)}] {voice_id} FAILED: {error}", flush=True)

    if not args.dry:
        save_progress(progress)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
