import argparse
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from snac import SNAC

import voice
from voice import AUDIO_START, CODEBOOK, DEVICE, SEED, SNAC_ID, SR, codes_to_audio, prompt_text, tokens_to_codes

HERE = Path(__file__).resolve().parent
RASA_DIR = HERE.parent / "data" / "rasa" / "Hindi"
OUT_DIR = HERE / "data"
CHECK_DIR = OUT_DIR / "check"

SR_IN = 48000

MIN_SEC = 1.0
MAX_SEC = 20.0
NEUTRAL_HOURS = {"train": 2.0, "test": 0.2}

VOICES = {"Female": voice.VOICES[0], "Male": voice.VOICES[1]}
STYLE_TAGS = {emotion.upper(): tag for emotion, tag in voice.TAGS.items() if tag}
NEUTRAL_STYLES = {"WIKI", "NEWS", "BOOK", "CONV", "INDIC"}
META_COLUMNS = ["filename", "text", "gender", "style", "duration"]


def load_metadata(split):
    for path in sorted(RASA_DIR.glob(f"{split}-*.parquet")):
        table = pq.read_table(path, columns=META_COLUMNS)
        for i, row in enumerate(table.to_pylist()):
            row["file"] = path
            row["row"] = i
            row["duration"] = float(row["duration"])
            yield row


def select_clips(rows, neutral_hours):
    rows = [r for r in rows if MIN_SEC <= r["duration"] <= MAX_SEC]
    emotional = [r for r in rows if r["style"] in STYLE_TAGS]
    neutral = [r for r in rows if r["style"] in NEUTRAL_STYLES]
    random.Random(SEED).shuffle(neutral)
    seconds = defaultdict(float)
    picked = []
    for r in neutral:
        if seconds[r["gender"]] < neutral_hours * 3600:
            seconds[r["gender"]] += r["duration"]
            picked.append(r)
    return emotional + picked


def make_prompt(row):
    return prompt_text(VOICES[row["gender"]], row["text"], STYLE_TAGS.get(row["style"], ""))


def load_audio(audio_bytes):
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sr != SR_IN:
        raise ValueError(f"Expected {SR_IN} Hz audio, got {sr} Hz")
    audio = resample_poly(audio, 1, 2)
    return audio.astype(np.float32)


def encode(snac, audio):
    audio_tensor = torch.tensor(audio, device=DEVICE).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        codes = snac.encode(audio_tensor)
    return [c[0].tolist() for c in codes]


def codes_to_tokens(c0, c1, c2):
    tokens = []
    for i in range(len(c0)):
        frame = [c0[i], c1[2 * i], c2[4 * i], c2[4 * i + 1], c1[2 * i + 1], c2[4 * i + 2], c2[4 * i + 3]]
        tokens += [code + AUDIO_START + CODEBOOK * p for p, code in enumerate(frame)]
    return tokens


def check_roundtrip(snac, tokens, codes, name):
    back = tokens_to_codes(tokens)
    assert list(back) == codes, f"{name}: token layout does not round-trip"
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    audio = codes_to_audio(snac, *back)
    sf.write(CHECK_DIR / f"{name}.wav", audio, SR)


def process(snac, rows, out_path, check=0):
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    done, seconds = 0, 0.0
    with open(out_path, "w", encoding="utf-8") as out:
        for path, file_rows in by_file.items():
            audio_col = pq.read_table(path, columns=["audio"]).column("audio")
            for r in file_rows:
                audio = load_audio(audio_col[r["row"]].as_py()["bytes"])
                codes = encode(snac, audio)
                tokens = codes_to_tokens(*codes)
                line = {"id": r["filename"], "style": r["style"], "prompt": make_prompt(r), "tokens": tokens}
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                if done < check:
                    check_roundtrip(snac, tokens, codes, r["filename"])
                done += 1
                seconds += r["duration"]
                if done % 200 == 0:
                    print(f"  {done}/{len(rows)}")
    print(f"{out_path.name}: {done} clips, {seconds / 3600:.2f} h")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="random sample of N clips per split")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snac = SNAC.from_pretrained(SNAC_ID).eval().to(DEVICE)

    for split in ("train", "test"):
        rows = select_clips(load_metadata(split), NEUTRAL_HOURS[split])
        hours = defaultdict(float)
        for r in rows:
            hours[(r["gender"], r["style"])] += r["duration"] / 3600
        print(f"{split}: {len(rows)} clips")
        for (gender, style), h in sorted(hours.items()):
            print(f"  {gender:7s} {style:6s} {h:.2f} h")
        if args.limit:
            rows = random.Random(SEED).sample(rows, min(args.limit, len(rows)))
        process(snac, rows, OUT_DIR / f"{split}.jsonl", check=5 if split == "train" else 0)


if __name__ == "__main__":
    main()
