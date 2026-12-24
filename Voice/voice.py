import argparse
import hashlib
import json
import re
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
import soundfile as sf
import torch
from snac import SNAC

HERE = Path(__file__).resolve().parent
SENTENCES_FILE = HERE / "before_test.txt"
OUT_DIR = HERE / "before"
LORA_DIR = HERE / "lora"
LORA_LANGUAGE = "Hindi"

GAP = 0.35
MAX_CHARS = 220
RETRIES = 2

MODEL_ID = "kenpath/svara-tts-v1"
SNAC_ID = "hubertsiuzdak/snac_24khz"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SR = 24000
SEED = 1234

VOICES = ["Hindi (Female)", "Hindi (Male)"]
TAGS = {"neutral": "", "happy": "<happy>", "sad": "<sad>", "anger": "<anger>", "fear": "<fear>"}
EMOTIONS = list(TAGS)

PROMPT_START = [128000, 128259, 156939]
PROMPT_END = [128260, 128009, 128261, 128257]
STOP_TOKENS = [128258, 128262]
PAD_TOKEN = 128009

AUDIO_START = 128266
CODEBOOK = 4096
FRAME = 7
# SNAC list for each of the 7 positions in a frame: c0 c1 c2 c2 c1 c2 c2
FRAME_LAYOUT = [0, 1, 2, 2, 1, 2, 2]

GEN_SETTINGS = dict(
    do_sample=True,
    temperature=0.7,
    top_p=0.95,
    repetition_penalty=1.1,
    max_new_tokens=2048,
)


def load_models(lora=None):
    tokeniser = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(DEVICE).eval()
    if lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora).merge_and_unload().eval()
    snac = SNAC.from_pretrained(SNAC_ID).eval().to(DEVICE)
    print(f"GPU memory in use: {torch.cuda.memory_allocated() / 1e9:.1f} GB (expect about 7)")
    return tokeniser, model, snac


def prompt_text(voice, text, tag):
    return f"{voice}: {text} {tag}".strip()


def build_input(tokenizer, text, voice, emotion):
    prompt = prompt_text(voice, text, TAGS[emotion])
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full = PROMPT_START + ids + PROMPT_END
    return torch.tensor([full], device=DEVICE)


def generate_tokens(model, input_ids):
    with torch.inference_mode():
        out = model.generate(input_ids,
                             attention_mask=torch.ones_like(input_ids),
                             eos_token_id=STOP_TOKENS, pad_token_id=PAD_TOKEN,
                             **GEN_SETTINGS)
        new = out[0, input_ids.shape[1]:]
        return new.tolist()


def tokens_to_codes(tokens):
    audio =  [t for t in tokens if AUDIO_START <= t < AUDIO_START + FRAME * CODEBOOK]
    lists = ([], [], [])
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        group = audio[i:i + FRAME]
        codes = [t - AUDIO_START - CODEBOOK * p for p, t in enumerate(group)]
        if all(0 <= code < CODEBOOK for code in codes):
            for p, code in enumerate(codes):
                lists[FRAME_LAYOUT[p]].append(code)
    return lists


def codes_to_audio(snac, c0, c1, c2):
    if not c0:
        return np.zeros(int(0.3 * SR), dtype=np.float32)
    else:
        with torch.inference_mode():
            codes = [torch.tensor([c], device=DEVICE) for c in (c0, c1, c2)]
            audio = snac.decode(codes)
            return audio.squeeze().float().cpu().numpy()


def read_sentences(path):
    file = Path(path)
    read_text = file.read_text(encoding="utf-8")
    lines = [line.strip() for line in read_text.splitlines()]
    texts = [line for line in lines if line and not line.startswith("#")]
    return [(f"{i:02d}", text) for i, text in enumerate(texts, 1)]


def synth(tokenizer, model, snac, text, voice, emotion, seed=SEED):
    torch.manual_seed(seed)
    input_ids = build_input(tokenizer, text, voice, emotion)
    tokens = generate_tokens(model, input_ids)
    c0, c1, c2 = tokens_to_codes(tokens)
    audio = codes_to_audio(snac, c0, c1, c2)
    info = {"tokens": len(tokens), "frames": len(c0), "seconds": len(audio) / SR,
            "ended": bool(tokens) and tokens[-1] in STOP_TOKENS,
            "first": tokens[:5], "last": tokens[-3:]}
    return audio, info


def split_text(text):
    parts = []
    for piece in re.split(r"(?<=[।?!.])\s+", text.strip()):
        for bit in ([piece] if len(piece) <= MAX_CHARS else re.split(r"(?<=[,;])\s+", piece)):
            if parts and len(parts[-1]) + len(bit) < MAX_CHARS:
                parts[-1] += " " + bit
            else:
                parts.append(bit)
    return parts


def trim(audio):
    loud = np.flatnonzero(np.abs(audio) > 0.01 * np.abs(audio).max(initial=0))
    if not len(loud):
        return audio
    pad = int(0.05 * SR)
    return audio[max(0, loud[0] - pad):loud[-1] + pad]


def line_file(line, language):
    parts = [language, line["gender"], line["emotion"], line["text"], line.get("take", 0)]
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:12] + ".wav"


def record_line(models, line, language):
    pieces, ok = [], True
    for text in split_text(line["text"]):
        for attempt in range(RETRIES + 1):
            seed = SEED + 100 * line.get("take", 0) + attempt
            audio, info = synth(*models, text, f"{language} ({line['gender']})", line["emotion"], seed)
            good = info["ended"] and info["frames"] > 0
            if good:
                break
        ok = ok and good
        pieces.append(trim(audio))
    return np.concatenate(pieces), ok


def record_job(job):
    script = json.loads((job / "script.json").read_text(encoding="utf-8"))
    language, lines = script["language"], script["lines"]
    folder = job / "audio"
    folder.mkdir(exist_ok=True)
    todo = [x for x in lines if not (folder / line_file(x, language)).exists()]
    use_lora = language == LORA_LANGUAGE and (LORA_DIR / "adapter_config.json").exists()
    models = load_models(LORA_DIR if use_lora else None) if todo else None
    problems = []
    for n, line in enumerate(todo, 1):
        audio, ok = record_line(models, line, language)
        if not ok:
            problems.append(line["id"])
        sf.write(folder / line_file(line, language), audio, SR)
        print(f"PROGRESS {n}/{len(todo)}", flush=True)

    track, timeline, start = [], [], 0
    for line in lines:
        audio, _ = sf.read(folder / line_file(line, language), dtype="float32")
        gap = np.zeros(int(GAP * SR), dtype=np.float32)
        end = start + len(audio)
        timeline.append({**line, "audio": line_file(line, language), "start": round(start / SR, 3), "end": round(end / SR, 3)})
        track += [audio, gap]
        start = end + len(gap)
    sf.write(job / "narration.wav", np.concatenate(track), SR)
    (job / "timeline.json").write_text(json.dumps(
        {"language": language, "duration": round(start / SR, 3), "problems": problems, "lines": timeline},
        ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Generate 'before' voice samples with svara-TTS")
    ap.add_argument("--job", type=Path, help="job folder: record script.json into narration.wav and timeline.json")
    ap.add_argument("--one", action="store_true", help="only sentence 01, neutral, female voice")
    ap.add_argument("--lora", help="trained adapter folder, e.g. Voice/lora; output goes to Voice/after")
    args = ap.parse_args()
    if args.job:
        return record_job(args.job)
    out_dir = HERE / "after" if args.lora else OUT_DIR

    sentences = read_sentences(SENTENCES_FILE)
    voices, emotions = VOICES, EMOTIONS
    if args.one:
        sentences, voices, emotions = sentences[:1], VOICES[:1], ["neutral"]
    print(f"{len(sentences)} sentences x {len(emotions)} emotions x {len(voices)} voices "
          f"= {len(sentences) * len(emotions) * len(voices)} files")

    tokenizer, model, snac = load_models(args.lora)
    problems = []
    for voice in voices:
        folder = out_dir / ("female" if "Female" in voice else "male")
        folder.mkdir(parents=True, exist_ok=True)
        for sid, text in sentences:
            for emotion in emotions:
                path = folder / f"{sid}_{emotion}.wav"
                audio, info = synth(tokenizer, model, snac, text, voice, emotion)
                sf.write(path, audio, SR)
                status = "ok" if info["ended"] else "CUT OFF"
                if not info["ended"] or info["frames"] == 0:
                    problems.append(f"{folder.name}/{path.name}")
                print(f"{folder.name}/{path.name:<14} {info['tokens']:>5} tokens  "
                      f"{info['frames']:>4} frames  {info['seconds']:5.1f}s  {status}")
                if args.one:
                    print(f"  first tokens {info['first']} (should be >= {AUDIO_START})")
                    print(f"  last tokens  {info['last']} (should end with {STOP_TOKENS[0]})")

    print(f"\nFiles saved in {out_dir}")
    if problems:
        print("Check these (cut off or empty): " + ", ".join(problems))


if __name__ == "__main__":
    main()
