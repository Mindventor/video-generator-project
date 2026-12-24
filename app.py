import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "Script"), str(ROOT / "Video")]
import script as writer
import video

JOBS = ROOT / "jobs"
STEPS = ["1. Input", "2. Script", "3. Voice", "4. Visuals", "5. Video"]
MODE_NAMES = {"story": "Storyline", "dialogue": "Fixed script or dialogue", "news": "News points"}
MODE_HELP = {
    "story": "Describe the story in any language. The chat model writes the narration and dialogue.",
    "dialogue": "One line per row, as `Name: words`. Rows without a name go to the narrator. Your lines are not rewritten.",
    "news": "One point per row. The facts stay fixed, and the chat model suggests how to present them.",
}
SPOKEN_FIELDS = ["id", "speaker", "gender", "emotion", "text", "take"]


def load(job, name):
    path = job / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_script(job, script):
    (job / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")


def spoken(lines):
    return [[x.get(f) for f in SPOKEN_FIELDS] for x in lines]


def voice_ready(script, timeline):
    return bool(script and timeline and spoken(script["lines"]) == spoken(timeline["lines"]))


def go(step):
    st.session_state.step = step
    st.rerun()


def open_job(job, step):
    st.session_state.job = job.name if job else None
    st.session_state.step = step


def sidebar():
    st.sidebar.title("Video generator")
    if st.sidebar.button("New project", width="stretch", type="primary"):
        open_job(None, STEPS[0])
        st.rerun()
    st.sidebar.subheader("Projects")
    found = sorted(JOBS.glob("*/script.json"), reverse=True)
    if not found:
        st.sidebar.caption("Projects you create will appear here.")
    for path in found:
        job, script = path.parent, load(path.parent, "script.json")
        label = f"{'▸ ' if job.name == st.session_state.get('job') else ''}{script['title']}"
        if st.sidebar.button(label, key=f"open_{job.name}", width="stretch", help=job.name):
            open_job(job, STEPS[1])
            st.rerun()


def step_input():
    st.header("What is the video about?")
    mode = st.radio("Type", list(MODE_NAMES), format_func=MODE_NAMES.get, horizontal=True)
    st.caption(MODE_HELP[mode])
    upload = st.file_uploader("Load a text file (optional)", type=["txt"])
    text = st.text_area("Text", value=upload.getvalue().decode("utf-8-sig", "replace") if upload else "", height=260)
    left, middle, right = st.columns(3)
    translate = add_narration = False
    seconds = 60
    if mode == "dialogue":
        translate = middle.checkbox("Translate the lines", help="Off: every line is recorded exactly as you wrote it.")
        add_narration = middle.checkbox("Let the model add narrator lines between")
    language = left.selectbox("Video language", writer.LANGUAGES,
                              help="Hindi uses your trained voice. English uses the original voice model, with an Indian accent.")
    if mode == "story":
        seconds = middle.slider("Length in seconds (approximate)", 15, 900, 60, step=15)
    narrator = right.radio("Narrator voice", writer.GENDERS, horizontal=True)
    orientation = right.radio("Shape", list(video.SIZES), horizontal=True)
    if mode == "dialogue" and not translate:
        st.caption(f"The lines will be read by the {language} voice, so they should already be in {language}.")

    if st.button("Create script", type="primary", disabled=not text.strip()):
        bar = st.progress(0.0, "Loading the chat model")
        try:
            script = writer.create(mode, text, language, seconds, narrator, translate, add_narration,
                                   lambda n, total, message: bar.progress((n - 1) / total, message))
        except requests.ConnectionError:
            st.error("Ollama is not running. Open the Ollama app and try again.")
            return
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as error:
            st.error(f"The chat model did not return a usable script. Try again. ({error})")
            return
        job = JOBS / datetime.now().strftime("%Y-%m-%d_%H%M%S")
        job.mkdir(parents=True)
        (job / "input.txt").write_text(text, encoding="utf-8")
        save_script(job, script | {"orientation": orientation})
        open_job(job, STEPS[1])
        st.rerun()


def show_lines(lines):
    if not lines:
        st.caption("No lines here.")
    for x in lines:
        st.markdown(f"**{x['id']}. {x['speaker']}** · {x['emotion']}  \n{x['text']}")


def step_script(job, script):
    script["title"] = st.text_input("Title", script["title"])
    lines = script["lines"]
    narration = [x for x in lines if x["speaker"] == writer.NARRATOR]
    female = [x for x in lines if x["speaker"] != writer.NARRATOR and x["gender"] == "Female"]
    male = [x for x in lines if x["speaker"] != writer.NARRATOR and x["gender"] == "Male"]
    tabs = st.tabs([f"Full script ({len(lines)})", f"Narration ({len(narration)})",
                    f"Female dialogue ({len(female)})", f"Male dialogue ({len(male)})"])
    for tab, group in zip(tabs[1:], (narration, female, male)):
        with tab:
            show_lines(group)
    with tabs[0]:
        translated = any(x["original"] for x in lines)
        st.caption("Edit any cell. Add a row at the bottom, or select rows to delete them.")
        table = st.data_editor(
            pd.DataFrame(lines), key=f"edit_{job.name}", num_rows="dynamic", hide_index=True, width="stretch",
            column_order=["id", "speaker", "gender", "emotion", "text"] + (["original"] if translated else []) + ["visual", "note"],
            column_config={
                "id": st.column_config.NumberColumn("No.", disabled=True, width="small"),
                "speaker": st.column_config.TextColumn("Speaker", default=writer.NARRATOR),
                "gender": st.column_config.SelectboxColumn("Voice", options=writer.GENDERS, default="Female", required=True),
                "emotion": st.column_config.SelectboxColumn("Emotion", options=writer.EMOTIONS, default="neutral", required=True),
                "text": st.column_config.TextColumn("Spoken line", width="large", required=True),
                "original": st.column_config.TextColumn("Your original", width="large", disabled=True),
                "visual": st.column_config.TextColumn("Picture", width="large"),
                "note": st.column_config.TextColumn("Check", width="medium", disabled=True)})
    warnings = [f"{x['id']}: {x['note']}" for x in lines if re.search("number|skipped|Not translated", x["note"])]
    if warnings:
        st.warning("Check these lines before recording:\n\n" + "\n".join(f"- Line {w}" for w in warnings))
    if script["characters"]:
        with st.expander("Characters"):
            for c in script["characters"]:
                st.markdown(f"**{c['name']}** ({c['gender']}): {c['look']}")

    if st.button("Save and continue to voice", type="primary"):
        rows = table.astype(object).where(table.notna(), None).to_dict("records")
        rows = [r for r in rows if (r["text"] or "").strip()]
        if not rows:
            st.error("The script needs at least one line.")
            return
        used = max([int(r["id"]) for r in rows if r["id"]] + [x["id"] for x in lines])
        for r in rows:
            if not r["id"]:
                used += 1
                r["id"] = used
            r["id"], r["take"] = int(r["id"]), int(r["take"] or 0)
            r["speaker"] = r["speaker"] or writer.NARRATOR
            for field in ("original", "visual", "note"):
                r[field] = r[field] or ""
        script["lines"] = rows
        save_script(job, script)
        go(STEPS[2])


def run_voice(job):
    bar = st.progress(0.0, "Loading the voice model")
    done = subprocess.Popen([sys.executable, str(ROOT / "Voice" / "voice.py"), "--job", str(job)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                            env=os.environ | {"PYTHONIOENCODING": "utf-8"})
    log = []
    for row in done.stdout:
        log.append(row.rstrip())
        match = re.match(r"PROGRESS (\d+)/(\d+)", row)
        if match:
            n, total = map(int, match.groups())
            bar.progress(n / total, f"Recorded {n} of {total} lines")
    if done.wait():
        st.error("Recording failed.")
        st.code("\n".join(log[-15:]))
        return False
    return True


def step_voice(job, script):
    timeline = load(job, "timeline.json")
    ready = voice_ready(script, timeline)
    if script["language"] != "Hindi":
        st.info(f"{script['language']} uses the original voice model. The emotion training covers Hindi only.")
    elif not (ROOT / "Voice" / "lora" / "adapter_config.json").exists():
        st.warning("The trained Hindi voice (Voice/lora) is missing, so the original voice model is used. Emotions will be weaker.")
    if not ready:
        st.write("Only new or changed lines are recorded. The first run takes longer while the voice model loads."
                 if timeline else f"{len(script['lines'])} lines are ready to record.")
        if st.button("Record the voices", type="primary") and run_voice(job):
            st.rerun()
        return

    st.metric("Narration length", f"{int(timeline['duration'] // 60)} min {timeline['duration'] % 60:.0f} s")
    st.audio(str(job / "narration.wav"))
    if timeline["problems"]:
        st.warning("These lines may be cut off. Listen to them and try a new take: " + ", ".join(map(str, timeline["problems"])))
    st.dataframe(pd.DataFrame(timeline["lines"])[["id", "start", "end", "speaker", "gender", "emotion", "text"]], hide_index=True,
                 width="stretch", column_config={
                     "id": "No.", "start": st.column_config.NumberColumn("Start (s)", format="%.2f"),
                     "end": st.column_config.NumberColumn("End (s)", format="%.2f"),
                     "speaker": "Speaker", "gender": "Voice", "emotion": "Emotion", "text": "Spoken line"})

    st.subheader("Check one line")
    by_id = {x["id"]: x for x in timeline["lines"]}
    picked = st.selectbox("Line", list(by_id), format_func=lambda i: f"{i}. {by_id[i]['speaker']}: {by_id[i]['text'][:70]}")
    st.audio(str(job / "audio" / by_id[picked]["audio"]))
    left, right = st.columns([1, 3])
    if left.button("Record a new take"):
        for x in script["lines"]:
            if x["id"] == picked:
                x["take"] += 1
        save_script(job, script)
        if run_voice(job):
            st.rerun()
    if right.button("Continue to visuals", type="primary"):
        go(STEPS[3])


def run_shots(lines, work):
    bar = st.progress(0.0, "Loading the model")
    try:
        for n, line in enumerate(lines):
            bar.progress(n / len(lines), f"Shot {n + 1} of {len(lines)}")
            work(line)
    except (requests.RequestException, RuntimeError, OSError) as error:
        st.error(f"Stopped. Finished shots are kept. {error}")
        return False
    finally:
        try:
            video.free_comfy()
        except requests.RequestException:
            pass
    return True


def step_visuals(job, script):
    lines, folder = script["lines"], job / "visuals"
    folder.mkdir(exist_ok=True)
    shape = script.get("orientation", next(iter(video.SIZES)))
    found = {x["id"]: video.find_visual(job, x["id"]) for x in lines}
    problem = video.comfy_problem()
    if problem:
        st.warning(f"{problem} You can still upload your own pictures and clips.")
        st.button("Check again")

    st.subheader("Pictures")
    style = st.text_input("Style for every picture", script.get("style") or video.STYLE)
    missing = [x for x in lines if not found[x["id"]]]
    st.progress(1 - len(missing) / len(lines), f"{len(lines) - len(missing)} of {len(lines)} shots have a picture or clip")
    if missing and st.button(f"Create {len(missing)} missing pictures", type="primary", disabled=bool(problem)):
        script["style"] = style
        save_script(job, script)
        if run_shots(missing, lambda x: video.create_picture(job, script, x, shape)):
            st.rerun()
    if any(found.values()):
        columns = st.columns(4)
        for n, x in enumerate(x for x in lines if found[x["id"]]):
            path = found[x["id"]]
            with columns[n % 4]:
                (st.video if path.suffix in video.CLIPS else st.image)(str(path))
                st.caption(f"{x['id']}. {x['text'][:60]}")

    st.subheader("Moving clips (optional)")
    by_id = {x["id"]: x for x in lines}
    still = [i for i, path in found.items() if path and path.suffix in video.IMAGES]
    st.caption("Shots you don't animate use their picture with a slow zoom. A clip takes about 1 to 2 minutes on an RTX 5060 Ti "
               "and can be up to 5 seconds long; a longer shot holds the last frame. Lips are not matched to the voice.")
    chosen = st.multiselect("Shots to animate", still, format_func=lambda i: f"{i}. {by_id[i]['text'][:50]}", key=f"animate_{job.name}")
    if st.button("Animate the chosen shots", disabled=bool(problem) or not chosen):
        frames = video.shot_frames(load(job, "timeline.json"))
        if run_shots([by_id[i] for i in chosen], lambda x: video.animate(job, script, x, shape, frames[x["id"]])):
            st.rerun()

    st.subheader("Change one shot")
    picked = st.selectbox("Shot", list(by_id), format_func=lambda i: f"{'✓' if found[i] else '–'} {i}. {by_id[i]['text'][:70]}")
    text = st.text_area("Picture description (in English)", by_id[picked]["visual"], key=f"visual_{job.name}_{picked}", height=80)
    if st.button("Create a new picture for this shot", disabled=bool(problem)):
        by_id[picked]["visual"], script["style"] = text, style
        save_script(job, script)
        if run_shots([by_id[picked]], lambda x: video.create_picture(job, script, x, shape)):
            st.rerun()
    upload = st.file_uploader("Or use your own picture or clip", type=[x[1:] for x in video.IMAGES + video.CLIPS], key=f"up_{job.name}_{picked}")
    if upload and st.button("Use this file"):
        video.clear_visual(job, picked)
        (folder / f"{picked}{Path(upload.name).suffix.lower()}").write_bytes(upload.getvalue())
        st.rerun()
    if st.button("Continue to video", type="primary"):
        go(STEPS[4])


def step_video(job, script):
    names = list(video.SIZES)
    shape = st.radio("Shape", names, index=names.index(script.get("orientation", names[0])), horizontal=True)
    if st.button("Build the video", type="primary"):
        script["orientation"] = shape
        save_script(job, script)
        bar = st.progress(0.0, "Starting")
        try:
            video.build(job, shape, lambda n, total: bar.progress(n / total, f"Shot {n} of {total}"))
        except RuntimeError as error:
            st.error(f"The video could not be built. {error}")
            return
        st.rerun()
    final = job / "final.mp4"
    if not final.exists():
        return
    if final.stat().st_mtime < (job / "timeline.json").stat().st_mtime:
        st.warning("The voices changed after this video was built. Build it again to include them.")
    st.video(str(final), width=360 if script["orientation"].startswith("Vertical") else 720)
    left, right = st.columns(2)
    left.download_button("Download video", final.read_bytes(), f"{job.name}.mp4", "video/mp4", width="stretch")
    right.download_button("Download subtitles", (job / "subtitles.srt").read_bytes(), f"{job.name}.srt", width="stretch")


def main():
    st.set_page_config(page_title="Video generator", page_icon="🎬", layout="wide")
    st.session_state.setdefault("step", STEPS[0])
    st.session_state.setdefault("job", None)
    sidebar()
    job = JOBS / st.session_state.job if st.session_state.job else None
    script = load(job, "script.json") if job else None

    columns = st.columns(len(STEPS))
    open_steps = 1 if not script else 5 if voice_ready(script, load(job, "timeline.json")) else 3
    for i, (column, name) in enumerate(zip(columns, STEPS)):
        if column.button(name, key=f"step_{i}", width="stretch", disabled=i >= open_steps or (i == 0 and bool(script)),
                         type="primary" if name == st.session_state.step else "secondary"):
            go(name)
    st.divider()
    if not script:
        return step_input()
    index = min(STEPS.index(st.session_state.step), open_steps - 1)
    [None, step_script, step_voice, step_visuals, step_video][max(1, index)](job, script)


main()
