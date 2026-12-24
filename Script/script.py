import argparse
import json
import os
import re
from pathlib import Path

import requests

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"
MODEL = "gemma4:e4b"
CONTEXT = 8192

MODES = ["story", "dialogue", "news"]
LANGUAGES = ["Hindi", "English"]
EMOTIONS = ["neutral", "happy", "sad", "anger", "fear"]
GENDERS = ["Female", "Male"]
NARRATOR = "Narrator"
SECONDS_PER_LINE = 3.6
SCENE_SECONDS = 60
BATCH = 15

SPOKEN = ("Write natural spoken {language} in its own script, the way people really talk. "
          "Match verb and adjective forms to the gender of the speaker and of the person spoken to. "
          "Keep each line under 200 characters. Write numbers as digits. No stage directions or emojis in the spoken text. "
          "Pick the emotion an actor would use for that exact line: happy for joy or relief, sad for loss or regret, anger for conflict, "
          "fear for worry or danger, neutral for plain information. Vary it as the scene changes. ")
VISUAL = ("'visual' is one English sentence describing the picture for that line: who, where, action, light. "
          "No text or logos in the picture, and no real people. ")


def text_field(limit=None):
    return {"type": "string", **({"maxLength": limit} if limit else {})}


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields)}


def array(item, low=None, high=None):
    out = {"type": "array", "items": item}
    if low is not None:
        out["minItems"] = low
    if high is not None:
        out["maxItems"] = high
    return out


def one_of(values):
    return {"type": "string", "enum": list(values)}


def ask(system, user, schema, temperature=0.6):
    reply = requests.post(OLLAMA, timeout=600, json={
        "model": MODEL, "stream": False, "think": False, "format": schema,
        "options": {"temperature": temperature, "num_ctx": CONTEXT},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    reply.raise_for_status()
    data = reply.json()
    if data.get("done_reason") == "length":
        raise RuntimeError("The chat model ran out of space. Try a shorter text.")
    return json.loads(data["message"]["content"])


def unload():
    requests.post(OLLAMA, timeout=30, json={"model": MODEL, "messages": [], "keep_alive": 0})


def make_line(speaker, gender, emotion, text, visual, original="", note=""):
    return {"speaker": speaker, "gender": gender, "emotion": emotion, "text": text.strip(),
            "original": original, "visual": visual.strip(), "note": note, "take": 0}


def write_story(text, language, seconds, narrator, progress):
    scenes = max(1, round(seconds / SCENE_SECONDS))
    per_scene = max(3, round(seconds / SECONDS_PER_LINE / scenes))
    plan = ask(
        f"You plan short films. Read the storyline and split it into exactly {scenes} scene(s) that tell the whole story. "
        "List every speaking character with gender and a fixed English description of face, age, hair and clothes. "
        f"Do not list the narrator as a character. Write the title and character names in {language} script only, with no English version in brackets. "
        "Write the rest in English.",
        text,
        obj(title=text_field(), characters=array(obj(name=text_field(40), gender=one_of(GENDERS), look=text_field())),
            scenes=array(text_field(), scenes, scenes)))
    people = {c["name"]: c for c in plan["characters"] if c["name"] != NARRATOR}
    line = obj(speaker=one_of([NARRATOR, *people]), emotion=one_of(EMOTIONS), text=text_field(), visual=text_field())
    lines = []
    for n, scene in enumerate(plan["scenes"], 1):
        progress(n, scenes, f"Writing scene {n} of {scenes}")
        recent = "\n".join(f"{x['speaker']}: {x['text']}" for x in lines[-4:]) or "(start of the film)"
        cast = "\n".join(f"- {p['name']} ({p['gender']}): {p['look']}" for p in people.values()) or "- none"
        ending = "End the story here." if n == scenes else "Do not end the story yet."
        out = ask(
            f"You write scripts for short films. Mix {NARRATOR} lines with dialogue between the characters. "
            + SPOKEN.format(language=language) + VISUAL
            + f"The narrator is {narrator.lower()}. Choose the emotion the voice should have. Do not repeat earlier lines.",
            f"Storyline:\n{text}\n\nCharacters:\n{cast}\n\nLines so far:\n{recent}\n\n"
            f"Write scene {n} of {scenes}: {scene}\nWrite about {per_scene} lines. {ending}",
            obj(lines=array(line, max(2, per_scene - 1), per_scene + 1)), 0.8)
        for x in out["lines"]:
            gender = narrator if x["speaker"] == NARRATOR else people[x["speaker"]]["gender"]
            lines.append(make_line(x["speaker"], gender, x["emotion"], x["text"], x["visual"]))
    return plan["title"], list(people.values()), lines


def parse_dialogue(text):
    out = []
    for raw in filter(None, (x.strip() for x in text.splitlines())):
        match = re.match(r"^([^:：]{1,40})[:：]\s*(.+)$", raw)
        speaker, words = match.groups() if match else (NARRATOR, raw)
        if speaker.strip().lower() in {"narrator", "narration", "voiceover", "v.o."}:
            speaker = NARRATOR
        out.append((speaker.strip(), words.strip()))
    return out


def prepare_dialogue(text, language, narrator, add_narration, progress):
    fixed = parse_dialogue(text)
    names = list(dict.fromkeys(s for s, _ in fixed if s != NARRATOR))
    numbered = [f"{i}. {s}: {t}" for i, (s, t) in enumerate(fixed, 1)]
    info = ask(
        "Read this fixed script. Give it a short title in " + (language or "the language of the script") + ". For each listed speaker give the gender, "
        "judged from the name and verb forms, and an English description of face, age, hair and clothes for an illustrator.",
        "Speakers: " + (", ".join(names) or "none") + "\n\n" + "\n".join(numbered)[:12000],
        obj(title=text_field(), characters=array(
            obj(name=one_of(names or [NARRATOR]), gender=one_of(GENDERS), look=text_field()), len(names), len(names))), 0.2)
    people = {c["name"]: c for c in info["characters"]}
    genders = {n: people.get(n, {}).get("gender", "Female") for n in names} | {NARRATOR: narrator}
    fields = {"id": {"type": "integer"}, "emotion": one_of(EMOTIONS), "visual": text_field()}
    rules = "The script lines are fixed: never rewrite, merge or drop them. For every line choose the emotion and the picture. " + VISUAL
    if language:
        fields["translation"] = text_field()
        rules += f"'translation' is the line in {language}, without the speaker name. " + SPOKEN.format(language=language) + (
            "Translate idioms by meaning. Keep every name, number and fact. ")
    if add_narration:
        rules += (f"'narration' holds a few short narrator sentences in {language or 'the language of the script'}, each spoken before the line "
                  "'before_id'. Use them only for a change of place or time, or an action the listener cannot see. "
                  "Never say who speaks, how they feel or what they are about to say. Leave the list empty if none are needed. ")
    lines, batches = [], range(0, len(fixed), BATCH)
    for n, start in enumerate(batches, 1):
        progress(n, len(batches), f"Reading lines {start + 1} to {min(start + BATCH, len(fixed))} of {len(fixed)}")
        ids = range(start + 1, min(start + BATCH, len(fixed)) + 1)
        cast = ", ".join(f"{k} ({v})" for k, v in genders.items())
        before = "\n".join(numbered[max(0, start - 3):start]) or "(none)"
        schema = {"lines": array(obj(**fields), len(ids), len(ids))}
        if add_narration:
            schema["narration"] = array(obj(before_id={"type": "integer"}, text=text_field()), 0, max(1, len(ids) // 5))
        out = ask(rules, f"Speakers: {cast}\n\nEarlier lines, for context only:\n{before}\n\nLines to do:\n"
                  + "\n".join(numbered[start:start + BATCH]), obj(**schema), 0.3)
        found = {x["id"]: x for x in out["lines"]}
        bridges = {x["before_id"]: x["text"].strip() for x in out.get("narration", [])}
        for i in ids:
            speaker, words = fixed[i - 1]
            got = found.get(i, {})
            if bridges.get(i):
                lines.append(make_line(NARRATOR, narrator, "neutral", bridges[i], got.get("visual", ""), note="Added narration"))
            spoken = got.get("translation", "").strip() if language else words
            notes = [] if got else ["The model skipped this line"]
            if language:
                notes += ["Not translated"] if not spoken else number_notes(words, spoken)
            lines.append(make_line(speaker, genders[speaker], got.get("emotion", "neutral"), spoken or words,
                                   got.get("visual", ""), words if language else "", "; ".join(notes)))
    return info["title"], list(people.values()), lines


def numbers(text):
    found = re.findall(r"\d+(?:[,.]\d+)*", text)
    return {float(x.replace(",", "")) if x.count(".") < 2 else x for x in found}


def number_notes(source, written):
    missing, extra = numbers(source) - numbers(written), numbers(written) - numbers(source)
    show = lambda values: ", ".join(f"{v:g}" if isinstance(v, float) else v for v in sorted(values, key=str))
    return ([f"Missing number: {show(missing)}"] if missing else []) + ([f"New number: {show(extra)}"] if extra else [])


def present_news(text, language, narrator, progress):
    points = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", x).strip() for x in text.splitlines() if x.strip()]
    progress(1, 1, f"Presenting {len(points)} points")
    out = ask(
        "You are a news editor preparing a short bulletin. The points are fixed facts: cover each one once, in order. "
        "Never add facts, names, causes, numbers, dates or opinions that are not in the point. "
        "'intro' is one opening sentence and 'outro' one closing sentence, both without new facts. "
        "'text' is what the anchor says for that point. 'idea' is a short English suggestion for presenting it, such as a map or a big number. "
        + SPOKEN.format(language=language) + VISUAL + f"The anchor is {narrator.lower()}. Write the title in {language}.",
        "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1)),
        obj(title=text_field(), intro=text_field(), points=array(
            obj(id={"type": "integer"}, text=text_field(), emotion=one_of(EMOTIONS), visual=text_field(), idea=text_field()),
            len(points), len(points)), outro=text_field()), 0.3)
    studio = "A clean modern news studio with an empty desk, soft blue light."
    found = {x["id"]: x for x in out["points"]}
    lines = [make_line(NARRATOR, narrator, "neutral", out["intro"], studio, note="; ".join(number_notes("", out["intro"])))]
    for i, point in enumerate(points, 1):
        got = found.get(i)
        if got:
            notes = number_notes(point, got["text"]) + [f"Idea: {got['idea']}"]
            lines.append(make_line(NARRATOR, narrator, got["emotion"], got["text"], got["visual"], point, "; ".join(notes)))
        else:
            lines.append(make_line(NARRATOR, narrator, "neutral", point, studio, point, "The model skipped this point"))
    lines.append(make_line(NARRATOR, narrator, "neutral", out["outro"], studio, note="; ".join(number_notes("", out["outro"]))))
    return out["title"], [], lines


def create(mode, text, language, seconds=60, narrator="Female", translate=False, add_narration=False, progress=lambda *a: None):
    try:
        if mode == "story":
            title, people, lines = write_story(text, language, seconds, narrator, progress)
        elif mode == "dialogue":
            title, people, lines = prepare_dialogue(text, language if translate else "", narrator, add_narration, progress)
        else:
            title, people, lines = present_news(text, language, narrator, progress)
    finally:
        unload()
    for i, line in enumerate(lines, 1):
        line["id"] = i
    return {"title": title, "mode": mode, "language": language, "characters": people, "lines": lines}


def main():
    ap = argparse.ArgumentParser(description="Turn a story, fixed dialogue or news points into a script")
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("file", type=Path)
    ap.add_argument("--language", default="Hindi", choices=LANGUAGES)
    ap.add_argument("--seconds", type=int, default=60, help="story mode: approximate length")
    ap.add_argument("--translate", action="store_true", help="dialogue mode: translate the fixed lines")
    ap.add_argument("--narration", action="store_true", help="dialogue mode: allow short narrator lines in between")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    script = create(args.mode, args.file.read_text(encoding="utf-8"), args.language, args.seconds,
                    translate=args.translate, add_narration=args.narration, progress=lambda n, t, msg: print(msg, flush=True))
    if args.out:
        args.out.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    print(script["title"])
    for x in script["lines"]:
        print(f"{x['id']:>3} {x['speaker']} ({x['gender']}, {x['emotion']}): {x['text']}" + (f"   [{x['note']}]" if x["note"] else ""))


if __name__ == "__main__":
    main()
