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
import re
import soundfile as sf
import torch

# 该环境没有 torchaudio；processing 里只是未使用的 import。
_torchaudio_stub = types.ModuleType("torchaudio")
_torchaudio_stub.__spec__ = importlib.machinery.ModuleSpec("torchaudio", loader=None)
sys.modules.setdefault("torchaudio", _torchaudio_stub)

CLIENT_DIR = Path(__file__).resolve().parents[2]
VOICES_DIR = CLIENT_DIR / ".ai00-x-dev" / "models" / "tts" / "preset_speakers"
DIALECT_DIR = VOICES_DIR / "dialect"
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
    "请判断这段人声的音色，只输出一行，严格按格式："
    "性别：男/女/不确定；"
    "年龄：儿童/少年/青年/中年/老年（儿童约3-10岁童声，少年约11-17岁青春期，"
    "青年约18-35岁，中年约36-59岁，老年约60岁以上声音苍老）；"
    "方言：无/粤语/四川话/东北话/河南话/山东话/台湾腔/港普/其他方言；"
    "音色：2-6个字；语速：慢/偏慢/适中/偏快/快；情绪：2-6个字。"
    "不要描述说话内容、故事、人物身份，不要输出“适合…场景”，不要英文，不要解释。"
)

STRICT_PROMPT = (
    "只输出一行标签，格式：性别：男/女/不确定；年龄：儿童/少年/青年/中年/老年；"
    "方言：无/粤语/四川话/东北话/河南话/山东话/台湾腔/港普/其他方言；音色：2-6字；语速：慢/偏慢/适中/偏快/快；情绪：2-6字。"
    "禁止内容、故事、身份、适合场景和英文。"
)

PIPE_PROMPT = (
    "只输出一行，用竖线分隔 6 个字段，不要字段名：性别|年龄|方言|音色|语速|情绪。"
    "示例：女|青年|无|清脆甜美|适中|活泼。不要内容、故事、场景、英文。"
)

FIELDS = ["性别", "年龄", "方言", "音色", "语速", "情绪"]
AGE_MAP = {
    "儿童": "child",
    "少年": "youth",
    "青年": "youth",
    "中青年": "youth",
    "中年": "mid",
    "中老年": "mid",
    "老年": "old",
}
OLD_AGE_MAP = {
    "teens": "youth",
    "twenties": "youth",
    "thirties": "youth",
    "fourties": "mid",
    "fifties": "mid",
    "sixties": "old",
    "seventies": "old",
    "eighties": "old",
}

AGE_ORDER = ["child", "youth", "mid", "old"]


def normalize_age(value: str) -> str:
    return OLD_AGE_MAP.get(value, value or "")


def match_age(value: str) -> str:
    """把“老年（约60岁以上）”这类带说明的输出归一到 5 档 key。"""
    for label, key in AGE_MAP.items():
        if label in value:
            return key
    return normalize_age(value)
NON_DIALECT = {"", "无", "普通话", "标准普通话", "不确定"}

DIALECT_HINTS = [
    ("台湾", "台湾腔"),
    ("台灣", "台湾腔"),
    ("粤语", "粤语"),
    ("粵語", "粤语"),
    ("东北", "东北话"),
    ("四川", "四川话"),
    ("重庆", "四川话"),
    ("山东", "山东话"),
    ("河南", "河南话"),
    ("广西", "广西口音"),
    ("港男", "港普"),
    ("港普", "港普"),
    ("香港", "港普"),
    ("方言", "其他方言"),
]


def normalize_dialect(raw: str) -> str | None:
    value = (raw or "").strip()
    if value in NON_DIALECT:
        return None
    # 日语/英语等外语口音不是中文方言，不进入 dialect 目录。
    if re.search(r"日语|英语|韩语|法语|德语|俄语|西班牙语|葡萄牙语|意大利语|泰语|越南语", value):
        return None
    if value.startswith("普通话"):
        match = re.search(r"(?:带|有|略带|带有)(.+?口音)", value)
        value = match.group(1) if match else value.replace("普通话", "").strip("（）() ")
    if not value:
        return None
    if value.endswith(("口音", "话", "腔", "普")):
        return value
    return f"{value}口音"


def guess_dialect(name: str, source: str) -> str | None:
    text = speaker_text(name, source)
    for keyword, label in DIALECT_HINTS:
        if keyword in text:
            return label
    return None

BAD_CONTENT = re.compile(
    r"讲述|分享|说道|说出|提到|谈论|聊起|介绍|朗读|演唱|念叨|"
    r"内容|话题|故事|趣事|情节|歌词|台词|新闻|课程|产品|朋友|学校|适合"
)
ENGLISH_WORDS = re.compile(r"[A-Za-z]{2,}")
SCENE = re.compile(r"[，,；;]?\s*适合[^，,；;。]*")

# MOSS 很少主动给「少年/老年」，用名称与源素材目录的明确线索兜底。
AGE_HINTS = [
    (
        re.compile(
            r"不同年龄人群音色/老年|Ai老|老年|中老年|老奶奶|老爷爷|老顽童|老女人|"
            r"老者|老头|老中医|老翁|老妇|老祖|奶奶|爷爷|姥爷|姥姥|阿婆|阿公|"
            r"长者|晚年|老人|六十|七十|八十|60岁|70岁"
        ),
        "old",
    ),
    (re.compile(r"少年|正太|十二到十四|12-14|13-15|初中|青春期"), "youth"),
    (re.compile(r"中年|45岁|四五十岁"), "mid"),
    (
        re.compile(r"不同年龄人群音色/孩童|儿童|小孩|宝宝|男童|女童|书童|岁"),
        "child",
    ),
]


def speaker_text(name: str, source: str) -> str:
    """名称 + 源目录 + 文件名「说话人-台词」的说话人段，排除台词内容。"""
    path = Path(source)
    speaker = path.stem.split("-")[0].split("—")[0]
    return f"{name} {path.parent} {speaker}"


def guess_age(name: str, source: str) -> str | None:
    text = speaker_text(name, source)
    for pattern, label in AGE_HINTS:
        if pattern.search(text):
            return label
    return None


def strip_scene(text: str) -> str:
    cleaned = SCENE.sub("", text)
    cleaned = re.sub(r"^适合[^，,；;。]*[，,；;]?", "", cleaned)
    return cleaned.strip("，,；; ")


def voice_only(text: str) -> bool:
    return bool(text) and not BAD_CONTENT.search(text) and not ENGLISH_WORDS.search(text)


def parse_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key in FIELDS:
        match = re.search(rf"{key}\s*[：:]\s*([^\n；;，,。]+)", text)
        if match:
            fields[key] = match.group(1).strip()
    return fields


def parse_pipe_fields(text: str) -> dict[str, str]:
    line = next((item.strip() for item in text.splitlines() if item.strip()), "")
    parts = [part.strip() for part in re.split(r"[|｜]", line)]
    if len(parts) < 6:
        return {}
    return dict(zip(FIELDS, parts[:6]))


def voice_prefix(gender: str, age: str) -> str:
    gender_label = {"female": "女声", "male": "男声"}.get(gender, "声音")
    age_label = {
        "child": "儿童",
        "youth": "青少年",
        "mid": "中年",
        "old": "老年",
    }.get(normalize_age(age), "")
    return f"{gender_label}·{age_label}" if age_label else gender_label


def fallback_description(gender: str, age: str) -> str:
    return f"{voice_prefix(gender, age)}，音色自然，语速适中，情绪平稳"


def match_gender(value: str) -> str:
    if "男" in value:
        return "male"
    if "女" in value:
        return "female"
    return ""


def compose_description(
    fields: dict[str, str], gender: str, age: str, forced_age: str | None = None
) -> tuple[str, str, str, str | None]:
    next_gender = match_gender(fields.get("性别", "")) or gender
    next_age = forced_age or match_age(fields.get("年龄", "")) or normalize_age(age)
    dialect = normalize_dialect(fields.get("方言", ""))

    parts = [voice_prefix(next_gender, next_age)]
    timbre = strip_scene(fields.get("音色", "").strip())
    speed = strip_scene(fields.get("语速", "").strip())
    emotion = strip_scene(fields.get("情绪", "").strip())
    if timbre:
        parts.append(timbre if timbre.startswith("音色") else f"音色{timbre}")
    if speed:
        parts.append(speed if speed.startswith("语速") else f"语速{speed}")
    if emotion:
        parts.append(emotion if emotion.startswith("情绪") else f"情绪{emotion}")
    if dialect:
        parts.append(dialect)
    return "，".join(parts), next_gender, next_age, dialect


def sanitize_description(text: str, gender: str, age: str) -> str:
    """整句含内容/动作/英文时，保留只描述音色的短句，并补回性别年龄前缀。"""
    parts = [part.strip() for part in re.split(r"[，,；;。]", text) if part.strip()]
    keep = [part for part in parts if voice_only(part)]
    if not keep:
        return ""
    body = "，".join(keep)
    prefix = voice_prefix(gender, age)
    return body if prefix and prefix in body else f"{prefix}，{body}"


def generate_text(model, processor, audio: np.ndarray, prompt: str, max_new_tokens: int) -> str:
    inputs = processor(text=prompt, audios=[audio], return_tensors="pt")
    inputs = inputs.to(model.device)
    if inputs.get("audio_data") is not None:
        inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
    inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.05,
            use_cache=True,
        )
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def organize_voices(progress: dict) -> None:
    """按 MOSS 结果整理目录：方言→dialect/，其余→<gender>_<age>/。"""
    moved = 0
    for voice_id, file in list_voice_files():
        if file.parent == DIALECT_DIR:
            continue
        try:
            voice = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue
        gender = voice.get("gender") or "unknown"
        age = normalize_age(voice.get("age", "")) or "unknown"
        dialect = voice.get("dialect") or None
        if dialect:
            target = DIALECT_DIR / f"{file.parent.name}__{file.name}"
        else:
            target_dir = VOICES_DIR / f"{gender}_{age}"
            if target_dir == file.parent:
                continue
            candidate = target_dir / file.name
            target = candidate if not candidate.exists() else target_dir / f"{file.parent.name}__{file.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        voice["origin_id"] = voice.get("origin_id") or voice_id
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(voice, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
        if file.exists():
            file.unlink()
        new_id = f"{target.parent.name}/{target.stem}"
        entry = progress.get(voice_id, {})
        progress[voice_id] = entry
        progress[new_id] = entry
        moved += 1
        print(f"moved {voice_id} -> {new_id} ({dialect or gender})", flush=True)
    save_progress(progress)
    print(f"organized {moved} voices", flush=True)


DIALECT_NAME_MAP = {
    "台湾腔": "台湾口音",
    "台普": "台湾口音",
    "台腔国语口音": "台湾口音",
    "台湾口音": "台湾口音",
    "东北话": "东北口音",
    "山东话": "山东口音",
    "粤语口音": "粤语口音",
    "广西口音": "广西口音",
    "北方口音": "北方口音",
    "地方口音": "地方口音",
    "日本口音": "日本口音",
}
# 早期把「小鬼子」改成中性的两个角色音色，归入日本口音。
SPECIAL_DIALECT_NAMES = {"战地士兵": "日本口音", "战地少年兵": "日本口音"}


def finalize_voices() -> None:
    """合并青少年、统一方言命名（xx口音-性别），其余音色名改为编号。"""
    changed = 0
    for voice_id, file in list_voice_files():
        try:
            voice = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue
        old_name = voice.get("name") or ""
        age = normalize_age(voice.get("age", ""))
        dialect = voice.get("dialect") or ""
        special = SPECIAL_DIALECT_NAMES.get(old_name)
        if special:
            dialect = special

        prefix = ""
        if dialect:
            prefix = DIALECT_NAME_MAP.get(dialect, dialect)
            if not prefix.endswith("口音"):
                prefix = f"{prefix}口音"
            gender_label = {"male": "男", "female": "女"}.get(voice.get("gender"), "其他")
            new_name = f"{prefix}-{gender_label}"
        else:
            new_name = file.stem

        desc = voice.get("description") or ""
        new_desc = desc.replace("·少年", "·青少年").replace("·青年", "·青少年")
        if dialect and prefix:
            if dialect in new_desc:
                new_desc = new_desc.replace(dialect, prefix)
            if prefix not in new_desc:
                new_desc = f"{new_desc}，{prefix}".strip("，")
        voice["age"] = age or voice.get("age")
        voice["dialect"] = prefix or None
        voice["name"] = new_name
        voice["description"] = new_desc
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(voice, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, file)
        changed += 1
    print(f"finalized {changed} voices", flush=True)
    normalize_numbers()


def normalize_numbers() -> None:
    """非方言音色统一为目录内唯一的纯数字文件名，name 同步为编号。"""
    by_dir: dict[Path, list[tuple[Path, dict]]] = {}
    for _voice_id, file in list_voice_files():
        if file.parent == DIALECT_DIR:
            continue
        try:
            voice = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if voice.get("dialect"):
            continue
        by_dir.setdefault(file.parent, []).append((file, voice))

    renamed = 0
    for parent, items in by_dir.items():
        used = {int(file.stem) for file, _voice in items if file.stem.isdigit()}
        pending = [(file, voice) for file, voice in items if not file.stem.isdigit()]
        next_num = 9001
        for file, voice in pending:
            suffix = file.stem.rsplit("__", 1)[-1]
            num = int(suffix) if suffix.isdigit() else 0
            if not num or num in used:
                while next_num in used:
                    next_num += 1
                num = next_num
                next_num += 1
            used.add(num)
            new_stem = f"{num:04d}"
            target = parent / f"{new_stem}.json"
            if target == file:
                continue
            voice["name"] = new_stem
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(voice, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, target)
            if file.exists():
                file.unlink()
            renamed += 1
    print(f"renumbered {renamed} voices", flush=True)


def load_audio(path: Path, sample_rate: int, max_seconds: float) -> np.ndarray:
    # 只读前 max_seconds 秒，避免长音频整段读取/重采样（曾导致单条卡 20 分钟）。
    info = sf.info(str(path))
    frames = int(max_seconds * info.samplerate) if max_seconds > 0 else -1
    data, sr = sf.read(str(path), frames=frames, dtype="float32", always_2d=False)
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
    parser.add_argument(
        "--fix-content",
        action="store_true",
        help="只重做 description 含内容/动作/英文的音色（忽略进度）",
    )
    parser.add_argument("--organize", action="store_true", help="按已有 MOSS 结果整理目录（方言/性别）")
    parser.add_argument(
        "--fix-generic",
        action="store_true",
        help="只重做兜底通用描述（音色自然/语速适中/情绪平稳）",
    )
    parser.add_argument(
        "--fix-age",
        action="store_true",
        help="只重做名称/源目录年龄线索与当前 age 不符的音色",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="合并青少年档、统一方言命名为 xx口音-性别、其余名称改为编号",
    )
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--dry", action="store_true", help="只打印，不写文件")
    args = parser.parse_args()

    files = list_voice_files()
    source_map = load_source_map()
    progress = load_progress()

    def source_id_for(voice_id: str, file: Path) -> str | None:
        """整理目录后 id 会变（如 female_youth/0024），用 origin_id 回查源音频。"""
        if voice_id in source_map:
            return voice_id
        try:
            origin = json.loads(file.read_text(encoding="utf-8")).get("origin_id")
        except Exception:
            return None
        return origin if origin in source_map else None

    if args.organize:
        organize_voices(progress)
        return
    if args.finalize:
        finalize_voices()
        return

    wanted = set(filter(None, (item.strip() for item in args.ids.split(","))))
    if args.fix_content:
        pending = []
        for voice_id, file in files:
            if wanted and voice_id not in wanted:
                continue
            if not source_id_for(voice_id, file):
                continue
            try:
                voice = json.loads(file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not voice_only(voice.get("description", "")):
                pending.append((voice_id, file))
    elif args.fix_generic:
        pending = []
        for voice_id, file in files:
            if wanted and voice_id not in wanted:
                continue
            if not source_id_for(voice_id, file):
                continue
            try:
                voice = json.loads(file.read_text(encoding="utf-8"))
            except Exception:
                continue
            desc = voice.get("description", "")
            if not desc or "音色自然，语速适中，情绪平稳" in desc:
                pending.append((voice_id, file))
    elif args.fix_age:
        pending = []
        for voice_id, file in files:
            if wanted and voice_id not in wanted:
                continue
            sid = source_id_for(voice_id, file)
            if not sid:
                continue
            try:
                voice = json.loads(file.read_text(encoding="utf-8"))
            except Exception:
                continue
            hint = guess_age(voice.get("name", ""), str(source_map[sid]))
            if hint and hint != normalize_age(voice.get("age", "")):
                pending.append((voice_id, file))
    else:
        pending = [
            (voice_id, file)
            for voice_id, file in files
            if (not wanted or voice_id in wanted)
            and (args.force or voice_id not in progress)
            and source_id_for(voice_id, file)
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
        audio_path = source_map.get(source_id_for(voice_id, file) or voice_id)
        if not audio_path or not audio_path.exists():
            print(f"[{index}/{len(pending)}] {voice_id} skipped (no audio)", flush=True)
            continue
        t0 = time.time()
        try:
            voice = json.loads(file.read_text(encoding="utf-8"))
            audio = load_audio(audio_path, sample_rate, args.max_seconds)
            first = clean_description(
                generate_text(model, processor, audio, PROMPT, args.max_new_tokens)
            )
            fields = parse_fields(first)
            fallback_text = first
            if (
                not fields.get("性别")
                or not fields.get("年龄")
                or not any(fields.get(key) for key in ("音色", "语速", "情绪"))
            ):
                pipe_text = clean_description(
                    generate_text(model, processor, audio, PIPE_PROMPT, args.max_new_tokens)
                )
                for key, value in parse_pipe_fields(pipe_text).items():
                    if value:
                        fields.setdefault(key, value)

            dialect = normalize_dialect(fields.get("方言", ""))
            age_hint = guess_age(voice.get("name", ""), str(audio_path))
            has_style = any(fields.get(key) for key in ("音色", "语速", "情绪"))
            if has_style:
                description, next_gender, next_age, dialect = compose_description(
                    fields, voice.get("gender", ""), voice.get("age", ""), age_hint
                )
            else:
                next_gender = voice.get("gender", "")
                next_age = age_hint or normalize_age(voice.get("age", ""))
                description = (
                    sanitize_description(fallback_text, next_gender, next_age)
                    or fallback_description(next_gender, next_age)
                )
            if not dialect:
                dialect = guess_dialect(voice.get("name", ""), str(audio_path))
                if dialect and dialect not in description:
                    description = f"{description}，{dialect}"
            description = strip_scene(description)
            if not voice_only(description):
                description = fallback_description(next_gender, next_age)
                if dialect:
                    description = f"{description}，{dialect}"
            if not description:
                raise ValueError("empty description")
            if not args.dry:
                if not file.exists():
                    print(f"[{index}/{len(pending)}] {voice_id} skipped (deleted during run)", flush=True)
                    continue
                voice["description"] = description
                if next_gender:
                    voice["gender"] = next_gender
                if next_age:
                    voice["age"] = next_age
                voice["dialect"] = dialect
                tmp = file.with_suffix(".tmp")
                tmp.write_text(json.dumps(voice, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, file)
                progress[voice_id] = {
                    "description": description,
                    "gender": next_gender,
                    "age": next_age,
                    "dialect": dialect,
                    "at": int(time.time()),
                }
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
