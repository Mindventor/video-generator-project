import argparse
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import requests
from PIL import Image, ImageDraw, ImageFont

FPS = 24
SIZES = {"Horizontal 16:9": (1280, 720), "Vertical 9:16": (720, 1280)}
IMAGES = (".png", ".jpg", ".jpeg", ".webp")
CLIPS = (".mp4", ".mov", ".webm")
ZOOM = 0.10

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
MODELS = {
    "image": ("UnetLoaderGGUF", "unet_name", "flux-2-klein-4b-Q4_K_M.gguf"),
    "image_text": ("CLIPLoaderGGUF", "clip_name", "Qwen3-4B-Q4_K_M.gguf"),
    "image_vae": ("VAELoader", "vae_name", "flux2-vae.safetensors"),
    "clip": ("UnetLoaderGGUF", "unet_name", "Wan2.2-TI2V-5B-Q4_K_M.gguf"),
    "clip_text": ("CLIPLoaderGGUF", "clip_name", "umt5-xxl-encoder-Q4_K_M.gguf"),
    "clip_vae": ("VAELoader", "vae_name", "Wan2.2_VAE.safetensors"),
    "clip_lora": ("LoraLoaderModelOnly", "lora_name", "Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors"),
}
STYLE = "Photorealistic film still, set in India, cinematic lighting, faces clearly visible"
IMAGE_STEPS = 4
CLIP_STEPS, CLIP_LORA, CLIP_SHIFT = 3, 0.7, 5
CLIP_SIZES = {"Horizontal 16:9": (1280, 704), "Vertical 9:16": (704, 1280)}
MAX_FRAMES = 121
SKIP_FRAMES = 5
COLOUR = (",scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,"
          "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709")


def ffmpeg(*args):
    done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError(done.stderr[-1500:])


def find_visual(job, line_id):
    for ending in CLIPS + IMAGES:
        path = job / "visuals" / f"{line_id}{ending}"
        if path.exists():
            return path
    return None


def clear_visual(job, line_id, endings=CLIPS + IMAGES):
    for ending in endings:
        (job / "visuals" / f"{line_id}{ending}").unlink(missing_ok=True)


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def loader(key, **extra):
    kind, field, name = MODELS[key]
    info = requests.get(f"{COMFY}/object_info/{kind}", timeout=10).json()
    if kind not in info:
        raise RuntimeError("The ComfyUI-GGUF add-on is not loaded. Install it, then restart ComfyUI.")
    for option in info[kind]["input"]["required"][field][0]:
        if re.split(r"[\\/]", option)[-1] == name:
            return node(kind, **{field: option}, **extra)
    raise RuntimeError(f"ComfyUI cannot find the model file {name}. Check the models folder, then restart ComfyUI.")


def comfy_problem():
    try:
        for key in MODELS:
            loader(key)
    except requests.RequestException:
        return f"ComfyUI is not running at {COMFY}. Open ComfyUI and wait until its workflow screen appears."
    except RuntimeError as error:
        return str(error)
    return None


def upload_image(path):
    reply = requests.post(f"{COMFY}/upload/image", files={"image": (f"{path.parent.parent.name}_{path.name}", path.read_bytes())},
                          data={"overwrite": "true"}, timeout=60)
    reply.raise_for_status()
    return reply.json()["name"]


def run_comfy(graph, timeout=1800):
    reply = requests.post(f"{COMFY}/prompt", json={"prompt": graph}, timeout=60)
    if not reply.ok:
        raise RuntimeError(f"ComfyUI refused the job: {reply.text[:500]}")
    job_id, stop = reply.json()["prompt_id"], time.time() + timeout
    while time.time() < stop:
        done = requests.get(f"{COMFY}/history/{job_id}", timeout=60).json().get(job_id)
        if done:
            if done["status"]["status_str"] != "success":
                reasons = [m[1].get("exception_message", "") for m in done["status"]["messages"] if m[0] == "execution_error"]
                raise RuntimeError(f"ComfyUI stopped: {' '.join(reasons).strip() or 'cancelled'}")
            saved = done["outputs"]["save"]["images"][0]
            return requests.get(f"{COMFY}/view", params={k: saved[k] for k in ("filename", "subfolder", "type")}, timeout=120).content
        time.sleep(0.5)
    raise RuntimeError("ComfyUI took too long.")


def free_comfy():
    requests.post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True}, timeout=30)


def make_picture(prompt, size, references, out):
    width, height = size
    graph = {
        "model": loader("image"), "text": loader("image_text", type="flux2"), "vae": loader("image_vae"),
        "prompt": node("CLIPTextEncode", text=prompt, clip=["text", 0]),
        "empty": node("ConditioningZeroOut", conditioning=["prompt", 0]),
        "latent": node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1),
        "steps": node("Flux2Scheduler", steps=IMAGE_STEPS, width=width, height=height),
        "sampler": node("KSamplerSelect", sampler_name="euler"),
        "noise": node("RandomNoise", noise_seed=random.randrange(2 ** 48)),
    }
    positive, negative = ["prompt", 0], ["empty", 0]
    for n, path in enumerate(references):
        graph[f"ref{n}"] = node("LoadImage", image=upload_image(path))
        graph[f"code{n}"] = node("VAEEncode", pixels=[f"ref{n}", 0], vae=["vae", 0])
        graph[f"pos{n}"] = node("ReferenceLatent", conditioning=positive, latent=[f"code{n}", 0])
        graph[f"neg{n}"] = node("ReferenceLatent", conditioning=negative, latent=[f"code{n}", 0])
        positive, negative = [f"pos{n}", 0], [f"neg{n}", 0]
    graph |= {
        "guider": node("CFGGuider", model=["model", 0], positive=positive, negative=negative, cfg=1),
        "sample": node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0],
                       sigmas=["steps", 0], latent_image=["latent", 0]),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": node("SaveImage", images=["decode", 0], filename_prefix="video_project"),
    }
    out.write_bytes(run_comfy(graph))


def make_clip(picture, prompt, size, frames, out):
    width, height = size
    length = min(MAX_FRAMES, -(-(frames + SKIP_FRAMES - 1) // 4) * 4 + 1)
    out.write_bytes(run_comfy({
        "model": loader("clip"), "text": loader("clip_text", type="wan"), "vae": loader("clip_vae"),
        "lora": loader("clip_lora", model=["model", 0], strength_model=CLIP_LORA),
        "shift": node("ModelSamplingSD3", model=["lora", 0], shift=CLIP_SHIFT),
        "prompt": node("CLIPTextEncode", text=prompt, clip=["text", 0]),
        "avoid": node("CLIPTextEncode", text="blurry, distorted, subtitles, text", clip=["text", 0]),
        "picture": node("LoadImage", image=upload_image(picture)),
        "latent": node("Wan22ImageToVideoLatent", vae=["vae", 0], width=width, height=height, length=length, batch_size=1,
                       start_image=["picture", 0]),
        "sample": node("KSampler", model=["shift", 0], seed=random.randrange(2 ** 48), steps=CLIP_STEPS, cfg=1, sampler_name="euler",
                       scheduler="simple", positive=["prompt", 0], negative=["avoid", 0], latent_image=["latent", 0], denoise=1),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "cut": node("ImageFromBatch", image=["decode", 0], batch_index=SKIP_FRAMES, length=length - SKIP_FRAMES),
        "video": node("CreateVideo", images=["cut", 0], fps=FPS),
        "save": node("SaveVideo", video=["video", 0], filename_prefix="video_project", format="auto", codec="auto"),
    }))


def face(job, script, name):
    for n, person in enumerate(script["characters"]):
        if person["name"] == name:
            path = job / "visuals" / f"face_{n}.png"
            if not path.exists():
                kind = "man" if person["gender"] == "Male" else "woman"
                make_picture(f"Portrait of one {kind}. {person['look']} Head and shoulders, neutral expression, facing the camera, "
                             f"plain grey background, soft light. {script.get('style') or STYLE}. No text.", (768, 768), [], path)
            return path
    return None


def create_picture(job, script, line, orientation):
    (job / "visuals").mkdir(exist_ok=True)
    person = face(job, script, line["speaker"])
    prompt = ("The same person as in the reference image, shown only once. " if person else "") + f"{line['visual']} {script.get('style') or STYLE}. No text."
    new = job / "visuals" / "new.tmp"
    make_picture(prompt, SIZES[orientation], [person] if person else [], new)
    clear_visual(job, line["id"])
    new.replace(job / "visuals" / f"{line['id']}.png")


def animate(job, script, line, orientation, frames):
    picture = next((p for p in (job / "visuals" / f"{line['id']}{e}" for e in IMAGES) if p.exists()), None)
    if picture is None:
        raise RuntimeError(f"Shot {line['id']} needs a picture first.")
    speaks = any(c["name"] == line["speaker"] for c in script["characters"])
    mood = "" if line["emotion"] == "neutral" else f" with {line['emotion']}"
    motion = (f"The person speaks{mood}, with natural face movement and small gestures. Static camera." if speaks
              else "Gentle natural movement in the scene. The camera slowly pushes in.")
    new = job / "visuals" / "new.tmp"
    make_clip(picture, f"{line['visual']} {motion} Realistic motion.", CLIP_SIZES[orientation], frames, new)
    new.replace(job / "visuals" / f"{line['id']}.mp4")


def shot_frames(timeline):
    cuts = [round(x["start"] * FPS) for x in timeline["lines"]] + [round(timeline["duration"] * FPS)]
    return {x["id"]: max(1, cuts[n + 1] - cuts[n]) for n, x in enumerate(timeline["lines"])}


def placeholder(line, size, path):
    width, height = size
    image = Image.new("RGB", size, "#1d2733")
    draw = ImageDraw.Draw(image)
    big, small = ImageFont.load_default(width // 14), ImageFont.load_default(max(22, width // 38))
    words, rows = line["visual"].split(), [""]
    for word in words:
        if draw.textlength(f"{rows[-1]} {word}", font=small) > width * 0.8:
            rows.append("")
        rows[-1] = f"{rows[-1]} {word}".strip()
    draw.text((width * 0.1, height * 0.25), f"Shot {line['id']}", font=big, fill="#ffffff")
    draw.multiline_text((width * 0.1, height * 0.25 + width / 10), "\n".join(rows), font=small, fill="#b9c6d3", spacing=10)
    image.save(path)


def render_shot(source, frames, size, zoom_in, out):
    width, height = size
    if source.suffix.lower() in CLIPS:
        look = (f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={FPS},"
                f"tpad=stop_mode=clone:stop_duration={frames / FPS + 1:.2f}")
        read = ["-i", source]
    else:
        step = f"{ZOOM}*on/{frames}"
        zoom = f"1+{step}" if zoom_in else f"{1 + ZOOM}-{step}"
        look = (f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,crop={width * 2}:{height * 2},"
                f"zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={frames}:s={width}x{height}:fps={FPS}")
        read = ["-i", source]
    ffmpeg(*read, "-vf", look + COLOUR, "-frames:v", frames, "-an", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", 20, "-pix_fmt", "yuv420p", out)


def clock(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_subtitles(lines, path):
    path.write_text("\n".join(f"{n}\n{clock(x['start'])} --> {clock(x['end'])}\n{x['text']}\n"
                              for n, x in enumerate(lines, 1)), encoding="utf-8")


def build(job, orientation, progress=lambda *a: None):
    timeline = json.loads((job / "timeline.json").read_text(encoding="utf-8"))
    lines, size = timeline["lines"], SIZES[orientation]
    work = job / "shots"
    work.mkdir(exist_ok=True)
    length = shot_frames(timeline)
    names = []
    for n, line in enumerate(lines):
        source = find_visual(job, line["id"])
        if source is None:
            source = work / f"card_{line['id']}.png"
            placeholder(line, size, source)
        name = f"shot_{n + 1:04d}.mp4"
        render_shot(source, length[line["id"]], size, n % 2 == 0, work / name)
        names.append(name)
        progress(n + 1, len(lines))
    (work / "list.txt").write_text("".join(f"file '{x}'\n" for x in names), encoding="utf-8")
    write_subtitles(lines, job / "subtitles.srt")
    ffmpeg("-f", "concat", "-safe", 0, "-i", work / "list.txt", "-i", job / "narration.wav", "-i", job / "subtitles.srt",
           "-map", "0:v", "-map", "1:a", "-map", "2:s", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-c:s", "mov_text",
           "-movflags", "+faststart", job / "final.mp4")
    return job / "final.mp4"


def main():
    ap = argparse.ArgumentParser(description="Join the pictures or clips of a job with its narration")
    ap.add_argument("job", type=Path)
    ap.add_argument("--orientation", default="Horizontal 16:9", choices=list(SIZES))
    args = ap.parse_args()
    print(build(args.job, args.orientation, lambda n, t: print(f"PROGRESS {n}/{t}", flush=True)))


if __name__ == "__main__":
    main()
