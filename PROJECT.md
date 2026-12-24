# Video generator project

Turn a storyline, a fixed script or news points into a video with natural voices and emotion in Indian regional languages. Videos are up to 15 minutes, vertical (9:16) or horizontal (16:9). Everything runs locally for free, and later on a Mac or in the cloud.

## Goals

| Requirement | Decision |
|---|---|
| Input | Storyline, fixed dialogue, or news points |
| Output | Video up to 15 min, 9:16 or 16:9, with voices, emotion and subtitles |
| Languages | Hindi and English for now (user, 2026-12-23), regional languages later |
| Cost | Zero: open models running locally |
| Platforms | Windows + NVIDIA now; Mac (Apple Silicon) and cloud later |
| Structure | One file each for script, voice and video, connected through a shared job folder |

## Planned pipeline

| # | Stage | Input → output | Model | Licence | Status |
|---|---|---|---|---|---|
| 1 | Script | story / dialogue / news → script with emotions and shots | Gemma 4 E4B (Ollama) | Apache 2.0 | `script.py` working |
| 2 | Voice | script lines → one `.wav` per line + `timeline.json` | svara-TTS v1 + Hindi emotion LoRA + SNAC decoder | Apache 2.0 | `voice.py --job` working in Hindi |
| 3 | Images | shot descriptions → keyframes | FLUX.2 klein 4B (ComfyUI) | Apache 2.0 | Working in 4-bit, ~7 s per 720p picture |
| 4 | Video clips | keyframe → ~5 s moving clip | Wan2.2 TI2V-5B Q4_K_M + FastWan LoRA (ComfyUI) | Apache 2.0 | Working in 4-bit, ~100 s per 5 s clip |
| 5 | Final edit | visuals + audio → video with subtitles | FFmpeg (bundled with `imageio-ffmpeg`) | Open source | `video.py` working |

The whole flow is used through `app.py` (Streamlit), one step after another: Input → Script → Voice → Visuals → Video.

The three script modes:

| Mode | What stays fixed | What the model does |
|---|---|---|
| Story | Nothing | Writes characters, scenes, dialogue, emotions and visuals |
| Script | Every spoken line, word for word, in order | Pacing, scene breaks, delivery, visuals |
| News | Facts, numbers, names, sources | Suggests presentation formats, writes the chosen one |

## Files

| Path | What it is | Status | Notes |
|---|---|---|---|
| `PROJECT.md` | This document: plan, file guide, change log | Current | Update with every change |
| `README.md` | How to install and start the project, with links; Docker and Mac sections | Current | Mac steps not tested on a Mac |
| `requirements.txt` | Python packages for Windows, Linux, Docker and Mac | Working | One file; versions are the ones in `.venv` |
| `Dockerfile` | Builds a container with the app and the voice stage | Working, tested on this PC | Ollama and ComfyUI stay outside the container |
| `.gitignore` | Keeps models, datasets, projects, the trained voice and generated files out of git | Working | 19 small files are published |
| `.dockerignore` | Keeps everything except the code out of the container | Working | Lists what is allowed in, so new large folders stay out |
| `.venv/` | Python 3.12 virtual environment | Working | Activate before running anything |
| `hinglish-video/requirements-local.txt` | Package list from the old project (local PC) | Kept from old project | Not yet updated for the new structure |
| `hinglish-video/requirements-worker.txt` | Package list from the old project (cloud GPU) | Kept from old project | Not yet updated |
| `hinglish-video/workflows.json` | Where each stage runs, default settings | Kept from old project | Still describes the old 6 stages; cut down to script/voice/video later |
| `app.py` | Streamlit interface with five steps | Loads without errors; clicking through all steps not tested yet | Run with `streamlit run app.py` |
| `Script/script.py` | Writes or prepares the script with Gemma: story, dialogue, news | Working | See its section below |
| `Video/video.py` | Makes pictures and clips through ComfyUI; joins visuals, voice and subtitles into the final video | Working | See its section below |
| `jobs/` | One folder per project: script, audio, visuals, final video | Working | `2026-12-23_demo` is a 30 s Hindi example |
| `models/` | Image and video model files | Downloaded (user), checksums match | 4-bit FLUX.2 klein and Wan 2.2, their text encoders and VAEs, FastWan LoRA. ComfyUI reads them from here |
| `Voice/voice.py` | Generates speech with svara and saves `.wav` files; `--job` records a whole project | Working | Ran with the real model: 100 files, then a 7-line job |
| `Voice/before_test.txt` | 10 fixed test sentences | Done | Lines 5–6 use male verb forms |
| `Voice/prepare_data.py` | Turns Rasa clips into training data: text prompt + SNAC tokens | Working; quick test passed | Imports shared settings and helpers from `voice.py`; needs scipy |
| `Voice/data/` | Output of `prepare_data.py`: `train.jsonl`, `test.jsonl`, `check/` round-trip `.wav` files | Full: 4,807 train clips (11.0 h, 27 MB) + 512 test clips (1.2 h, 3 MB) | One JSON line per clip: id, style, prompt, tokens. Full run overwrites it |
| `.claude/skills/ponytail-audit/` | Community code-audit skill (DietrichGebert/ponytail, MIT) | Installed | Instructions only, no scripts; read before installing. Run with `/ponytail-audit` |
| `Voice/train_voice.py` | Fine-tunes svara with a LoRA on `Voice/data/` | Working; memorisation test passed | See its section below |
| `Voice/lora/` | Trained LoRA adapters | Full adapter trained (best eval loss 4.081); `memorise/` holds the test adapter | `adapter_config.json` + `adapter_model.safetensors` (185.6 MB) |
| `Voice/lora_train_log.txt` | Log of the full training run | Done | Loss every 25 steps, eval every 200 |
| `Voice/after/` | "After" samples from `voice.py --lora` | 100 files | Compare with `Voice/before/` |
| `Voice/voicecheck.py` | Measures pitch, range, loudness, brightness and length of `.wav` files | Works, but only on the folder the terminal is in | Written by the user; prints `Empty DataFrame` if that folder has no `.wav` files |
| `Voice/fear_check/` | 8 held-out Rasa fear sentences: `_real.wav` (recording) and `_model.wav` (trained model) | Ready to listen to | Sentences in `sentences.txt` |
| `Voice/before/` | Output: `female/` and `male/` `.wav` files | 100 files | Baseline for before/after comparison; don't overwrite |
| `data/rasa/Hindi/` | Rasa Hindi: 25 train + 3 test Parquet files, 16.4 GB | Downloaded | Columns: filename, text, gender, style, duration, wav_path, audio (48 kHz 16-bit mono WAV bytes). At the project root, not in `Voice/` |

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 5060 Ti, 16 GB |
| CPU / RAM | Intel Core Ultra 5 245K / 32 GB |
| OS | Windows 11 |
| Python | 3.12.0 in `.venv` (3.15 is also installed but is not used) |
| Key packages | PyTorch 2.11 (CUDA 12.8), transformers 5.27, snac, soundfile, streamlit 1.69, imageio-ffmpeg 0.8.2 |
| Ollama models | `gemma4:e4b` (6.6 GB, in use); `qwen3:14b` (9.3 GB) and `translategemma:4b` (3.3 GB) no longer needed |
| Hugging Face cache | SNAC 24 kHz, svara (≈13 GB) |
| ComfyUI | Desktop app, version 0.42.1, server on port 8188. Added: `custom_nodes/ComfyUI-GGUF` (loads 4-bit files) and `extra_model_paths.yaml` (points to `models/`) |

Starting a terminal:

```powershell
cd "C:\Users\user\Desktop\video generator project"
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## voice.py

How text becomes sound:

```
prompt text → token ids → svara writes audio tokens → 3 SNAC code lists → SNAC decodes → 24 kHz .wav
```

### Settings

| Name | Value | Meaning |
|---|---|---|
| `SENTENCES_FILE` | `Voice/before_test.txt` | Sentences to speak |
| `OUT_DIR` | `Voice/before/` | Where `.wav` files go |
| `MODEL_ID` | `kenpath/svara-tts-v1` | Voice model (Llama 3.2 3B, Orpheus style) |
| `SNAC_ID` | `hubertsiuzdak/snac_24khz` | Turns audio codes into sound |
| `DEVICE` | `cuda` | NVIDIA GPU |
| `SR` | 24000 | Sample rate of svara and SNAC |
| `SEED` | 1234 | Same seed gives the same audio, so comparisons are fair |
| `VOICES` | `Hindi (Female)`, `Hindi (Male)` | svara speaker names: `Language (Gender)` |
| `TAGS` / `EMOTIONS` | neutral, happy, sad, anger, fear | Tag goes at the end of the text; neutral has none. `EMOTIONS = list(TAGS)` so the two can't drift apart |
| `PROMPT_START` | 128000, 128259, 156939 | Begin text, start of user turn, audio marker |
| `PROMPT_END` | 128260, 128009, 128261, 128257 | End user turn, end of turn, start reply, start speech |
| `STOP_TOKENS` | 128258, 128262 | End of speech, end of reply |
| `PAD_TOKEN` | 128009 | Padding token for generation |
| `AUDIO_START` | 128266 | First audio token id |
| `CODEBOOK` | 4096 | Each SNAC code is 0–4095 |
| `FRAME` | 7 | 7 audio tokens = 1 frame ≈ 0.085 s |
| `FRAME_LAYOUT` | 0,1,2,2,1,2,2 | Which SNAC list each position in a frame belongs to |
| `GEN_SETTINGS` | sampling, temp 0.7, top_p 0.95, repetition 1.1, max 2048 tokens | 2048 tokens ≈ 24 s of audio |

The token ids come from the old project, not from svara's model card. The first real run confirmed they work.

### Functions

| Function | Input → output | How it works |
|---|---|---|
| `load_models(lora)` | adapter folder or nothing → tokenizer, svara, SNAC | Loads svara in bf16 on the GPU (≈7 GB) and SNAC; with `lora`, adds the trained adapter and merges it in; prints memory use |
| `prompt_text` | voice, text, tag → `"Voice: text <tag>"` | The one place the prompt format is defined; `prepare_data.py` uses it too, so training and use always match |
| `build_input` | text, voice, emotion → (1, n) tensor | Builds the prompt with `prompt_text`, tokenizes without extra special tokens, wraps in `PROMPT_START` / `PROMPT_END` |
| `generate_tokens` | prompt tensor → list of new tokens | `model.generate` with `GEN_SETTINGS`, stops at `STOP_TOKENS`, returns only what svara added |
| `tokens_to_codes` | tokens → (c0, c1, c2) | Keeps audio tokens, takes groups of 7, subtracts `AUDIO_START + 4096 × position`, drops groups with codes outside 0–4095, sorts codes into 3 lists with `FRAME_LAYOUT` (sizes 1 : 2 : 4) |
| `codes_to_audio` | 3 code lists → waveform | SNAC decodes them; returns 0.3 s of silence if there are no codes |
| `read_sentences` | text file → [(id, text)] | Skips empty lines and lines starting with `#`, numbers the rest 01, 02… |
| `synth` | text, voice, emotion → audio, info | Sets the seed, runs the four steps above, reports tokens, frames, seconds, whether speech ended properly, first/last tokens |
| `main` | command line → `.wav` files | Loops voice → sentence → emotion, saves `before/<voice>/<id>_<emotion>.wav` (or `after/` with `--lora`), prints one line per file, lists problem files at the end |

### Running

```powershell
ollama stop qwen3:14b                       # free GPU memory
python Voice\voice.py --one                 # 1 file: sentence 01, neutral, female
python Voice\voice.py                       # 100 files: 10 sentences × 5 emotions × 2 voices
python Voice\voice.py --lora Voice\lora     # same 100 files with the trained model → Voice\after\
```

### Reading the output

| Printed / heard | Meaning |
|---|---|
| First tokens ≥ 128266 | svara is writing audio, as expected |
| Last token 128258, status `ok` | Speech ended properly |
| `CUT OFF`, 2048 tokens | Hit the length limit; raise `max_new_tokens` or shorten the sentence |
| 0 frames / silence | No valid audio tokens: check the token ids |
| Noise or clicks | Token ids or `FRAME_LAYOUT` order wrong |
| Seconds ≈ frames × 0.085 | Decoding is consistent |
| All emotions sound alike | svara's Hindi emotion is weak, so training on Rasa should help |

## prepare_data.py

Settings:

| Setting | Value | Why |
|---|---|---|
| `RASA_DIR` | `data/rasa/Hindi` (project root) | Where the download went |
| `MIN_SEC` / `MAX_SEC` | 1 / 20 s | Very short clips teach little; 20 s ≈ 1,650 audio tokens, inside svara's 2,048-token generation limit |
| `NEUTRAL_HOURS` | train 2 h, test 0.2 h per voice | Train: enough plain speech that neutral doesn't get worse, without drowning the ≈4 h of emotion. Test: small, so the test score measures emotion, not mostly neutral |
| `VOICES`, `STYLE_TAGS` | Built from `voice.py`'s `VOICES` and `TAGS` (ANGER, HAPPY, SAD, FEAR) | One source for names and tags; only emotions svara already has a tag for |
| `NEUTRAL_STYLES` | WIKI, NEWS, BOOK, CONV, INDIC | Natural sentences; PROPER NOUN, ALEXA etc. are lists or commands |
| `AUDIO_START`, `CODEBOOK`, `DEVICE`, `SEED`, `SNAC_ID`, `SR` | Imported from `voice.py` | One copy, so training tokens always use exactly the layout generation reads |

Functions:

| Function | Does | Notes |
|---|---|---|
| `load_metadata(split)` | Reads text, gender, style, duration from every Parquet file; remembers file + row | Skips the audio column, so it is fast. A generator (`yield`): rows are produced one at a time |
| `select_clips(rows)` | Length filter; all emotional clips; random neutral clips up to `NEUTRAL_HOURS` per voice | Fixed seed, so the same clips every run |
| `make_prompt(row)` | `Hindi (Female): text <tag>` | Calls `voice.prompt_text`, so it is identical to generation |
| `load_audio(bytes)` | WAV bytes → float32 → 24 kHz | `resample_poly(…, 1, 2)` filters before halving, avoiding aliasing |
| `encode(snac, audio)` | Audio → 3 SNAC code lists | Uses `snac.encode` (pads + encoder + quantizer); `snac.encoder` alone gives continuous numbers, not codes. Lists are 1 : 2 : 4 in length |
| `codes_to_tokens(c0, c1, c2)` | 3 lists → flat tokens, 7 per frame | Reverse of `tokens_to_codes`; token = code + 128266 + 4096 × position |
| `check_roundtrip` | Tokens → codes → audio (with `voice.py`'s `tokens_to_codes` + `codes_to_audio`) → `Voice/data/check/*.wav` | Stops with an error if the codes don't come back identical; then listen: should sound like the original clip |
| `process` | Groups clips by Parquet file, opens each file's audio once, encodes, writes one JSON line per clip | First 5 train clips also go through `check_roundtrip` |
| `main` | Prints clips and hours per voice and style; `--limit N` takes a random sample of N per split | Random sample so a quick test covers several styles |

Quick test result (`--limit 20`, 55 s): 4,807 train / 512 test clips selected (2,056 before the test limit); 20 + 20 written; tokens always a multiple of 7; for 5 clips, codes → tokens → codes came back identical and the check `.wav` matched the original length.

Running: `pip install scipy` once (done), then `python Voice\prepare_data.py --limit 20` (quick test) and `python Voice\prepare_data.py` (all).

## train_voice.py

Fine-tunes svara with a LoRA: small extra weights (48.6M, 1.45% of the model) trained on top of the frozen model, saved as a separate adapter.

Settings:

| Setting | Value | Why |
|---|---|---|
| `LORA_RANK` / `LORA_ALPHA` | 32 / 32 | Enough capacity for a speaking style; small adapter file |
| `TARGET_MODULES` | q, k, v, o, gate, up, down projections | All attention and MLP layers, as in the Unsloth Orpheus recipe |
| `LR` / `WARMUP` | 2e-4, 5% warmup then linear decay to 0 | Unsloth's LoRA default; warmup avoids a jolt at the start |
| `GRAD_ACCUM` | 4 (batch 1) | Effective batch of 4 without padding clips of different lengths |
| `EPOCHS` | 1 | ≈4,800 clips; more risks memorising the speakers' exact sentences |
| `LOG_EVERY` / `EVAL_EVERY` / `EVAL_CLIPS` | 25 / 200 steps / 100 clips | Regular progress; eval on a fixed random 100 of the 512 test clips to keep it fast |
| `IGNORE` | -100 | Label value the loss skips |
| Optimiser | `torch.optim.AdamW` on LoRA weights only | No bitsandbytes needed; optimiser state is small for 48.6M weights |

Functions:

| Function | Does | Notes |
|---|---|---|
| `load_examples` | JSON line → (`PROMPT_START + prompt tokens + PROMPT_END`, `audio tokens + STOP_TOKENS`) | Exactly the layout `voice.py` generates from, so the model learns what it will be asked |
| `to_batch` | Joins prompt and target; labels are -100 over the prompt | Only audio and stop tokens are learned, not the text |
| `load_model` | svara in bf16 + activation checkpointing + LoRA | `use_kernels=False`: transformers 5 otherwise loads a hub kernel that needs triton (no Windows build). Checkpointing recomputes activations to save memory |
| `evaluate` | Average loss over the eval clips | No gradients |
| `lr_at` | Learning rate for a step | Warmup, then linear decay |
| `main` | Loads data, prints eval loss before training, trains, logs, evaluates, saves the best adapter to `Voice/lora/` | `--memorise N`: N clips, 40 epochs, saved to `Voice/lora/memorise/` |

Memorisation test (`--memorise 8`): loss 4.92 → 0.77 in 80 steps, eval 0.771, 5 min, peak GPU memory 9.8 GB of 16 GB. Proves the masking, token layout and LoRA updates work. Measured ≈0.94 s per clip, so full training ≈ 80 min.

Full run (2026-12-22): 1,202 steps in 67 min, peak GPU memory 11.0 GB.

| Step | 0 | 200 | 400 | 600 | 800 | 1,000 | 1,202 |
|---|---|---|---|---|---|---|---|
| Eval loss | 5.008 | 4.240 | 4.169 | 4.131 | 4.109 | 4.090 | 4.081 |

Eval loss fell at every check and ended close to train loss (≈4.06), so no overfitting. A loss around 4 is normal for speech tokens, which are never fully predictable; whether emotion improved can only be judged by listening.

Running:

```powershell
ollama stop qwen3:14b
python Voice\train_voice.py --memorise 8    # 5-min code check
python Voice\train_voice.py                 # full run, ≈80 min
```

Reading the log:

| Printed | Meaning |
|---|---|
| Loss falling over steps | Learning |
| Eval loss falling, then levelling off | Learning the style, not just the clips |
| Eval loss rising while train loss falls | Overfitting; the best adapter is already the one saved |
| `nan` loss | Unstable; lower `LR` |

Plan:

| Step | What | Detail |
|---|---|---|
| 1 | Environment | Done |
| 2 | "Before" samples | Done: `voice.py`, 100 files |
| 3 | Data | Rasa Hindi, downloaded (25,713 train / 2,858 test clips, 0.56–49.6 s). Emotional clips are only ≈1 h per emotion per voice; the rest is neutral styles. 48 kHz → 24 kHz, keep clips of 1–20 s, style → tag (see below) |
| 4 | Tokenize audio | Done: `prepare_data.py`, 4,807 train / 512 test clips |
| 5 | Train | Done: `train_voice.py`, 67 min, eval loss 5.008 → 4.081 |
| 6 | Compare | `voice.py --lora Voice\lora` → `Voice/after/`; same sentences and seed, blind listening: emotion, pronunciation, English words |

Rasa Hindi training hours (Female / Male):

| Style | Hours | Use |
|---|---|---|
| ANGER | 1.00 / 0.80 | `<anger>` |
| HAPPY | 0.92 / 0.82 | `<happy>` |
| SAD | 0.96 / 0.81 | `<sad>` |
| FEAR | 1.00 / 0.75 | `<fear>` |
| DISGUST, SURPRISE | 2.00 / 1.46 | svara has no tag for these: skip, or add new tags (decision pending) |
| WIKI, NEWS, BOOK, CONV, INDIC, others | ≈18 / ≈16 | No tag (neutral); mix some in so neutral speech doesn't get worse |

Why Rasa: svara's Hindi was trained on SYSPIN and IndicTTS, not on Rasa, so Rasa adds emotional Hindi the model hasn't seen.

## script.py

Sends the user's text to Gemma through Ollama and gets back structured JSON, so the app can read it safely.

| Function | Does | Notes |
|---|---|---|
| `ask` | One question to Gemma with a fixed answer format | Thinking off, 8,192-token context |
| `write_story` | Storyline → characters and scene plan → lines scene by scene | Gender comes from the character list, so a character never changes voice |
| `parse_dialogue`, `prepare_dialogue` | Fixed script → emotion, visual and delivery note per line | Python keeps the original lines, so the model can't change them. Optional translation and a few narrator lines |
| `present_news` | News points → presented script | Facts stay fixed |
| `numbers`, `number_notes` | Flags numbers that went missing or are new | Can raise false alarms, such as 3,50,000 written as "3 लाख 50 हज़ार" |
| `create` | Picks the mode and returns the script | Used by `app.py` and the command line |

| Setting | Value | Why |
|---|---|---|
| `LANGUAGES` | Hindi, English | User's choice for now |
| `SECONDS_PER_LINE` | 3.6 | 4.3 gave videos about 20% too short |
| `SCENE_SECONDS` | 60 | Long stories are written about one minute at a time |

```powershell
python Script\script.py story  story.txt --language Hindi --seconds 60 --out script.json
python Script\script.py dialogue lines.txt --language Hindi --translate
python Script\script.py news   points.txt --language English
```

## Voice layover (voice.py --job and video.py)

| Step | What happens |
|---|---|
| 1 | Each line is recorded separately with its own voice and emotion; text over 220 characters is split |
| 2 | Silence at both ends is trimmed, and 0.35 s is left between lines |
| 3 | The start and end of every line go into `timeline.json`; all lines are joined into `narration.wav` |
| 4 | Each shot lasts from the start of its line to the start of the next, so picture and voice stay together |
| 5 | Pictures get a slow zoom; long clips are cut; short clips hold their last frame |
| 6 | Subtitles use the same times: inside the `.mp4` and as an `.srt` file |

The voice is recorded first and the visuals are fitted to it. Lips are not matched to the voice. Only new or changed lines are recorded again. The emotion LoRA is used for Hindi only, because it was trained only on Hindi.

## Pictures and clips (video.py)

| Step | What happens |
|---|---|
| 1 | One portrait is made per character from their description (`visuals/face_N.png`) |
| 2 | Each shot's picture is made from its description. If a character speaks, their portrait is given as a reference, so the face stays the same |
| 3 | Chosen shots are animated from their picture, only as long as the shot needs (up to about 5 s) |
| 4 | Models are unloaded afterwards, to free the graphics card for voice and script |

| Setting | Value | Why |
|---|---|---|
| `COMFY_URL` (environment variable) | `http://127.0.0.1:8188` | Can point to a cloud machine later |
| `IMAGE_STEPS` | 4 | FLUX.2 klein is made for 4 steps |
| `CLIP_STEPS`, `CLIP_SHIFT` | 3, 5 | FastWan is made for 3 steps |
| `CLIP_LORA` | 0.7 | At 1.0 contrast and colour jumped after the first frame; 0.7 halves the jump and stays sharp |
| `SKIP_FRAMES` | 5 | Cuts off the first frames, where the rest of the jump is |
| `STYLE` | Realistic film still in India | Can be changed per project in step 4 |

## app.py

```powershell
streamlit run app.py
```

| Step | The user | The system |
|---|---|---|
| 1 Input | Picks story, dialogue or news, the language, length in seconds and orientation | Gemma writes or prepares the script |
| 2 Script | Checks and edits the lines; tabs for full, narration, female and male | Saves the changes |
| 3 Voice | Listens; can ask for a new take of a line | Records with timestamps |
| 4 Visuals | Creates pictures, chooses shots to animate, changes one shot, or uploads own files | Sends the work to ComfyUI, which must be running |
| 5 Video | Previews and downloads | Builds the `.mp4` and `.srt` |

## Datasets

| Purpose | Dataset | Licence | Notes |
|---|---|---|---|
| Voice emotion | Rasa (AI4Bharat) | CC BY 4.0 | 22 languages, 6 emotions, gated |
| Voice clarity | SYSPIN (IISc) | CC BY 4.0 | 9 languages, already used by svara |
| Voice variety | IndicVoices-R | CC BY 4.0 | 1,704 h, 10,496 speakers, gated |
| Story → dialogue | SODA (AllenAI) | CC BY 4.0 | English, AI-generated |
| Indian stories | Pratham Books source texts | CC BY 4.0 / public domain | Children's stories |
| Script training | Our own approved scripts | Ours | Main source; aim for 200–500 |
| Avoid commercially | MovieSum, XL-Sum, IMSDb scripts | Non-commercial or copyrighted | — |

## Decisions

| Decision | Reason |
|---|---|
| Free local models only | Zero budget; RTX 5060 Ti can run every stage |
| Gemma 4 E4B for scripts and translation (replaces Qwen3-14B) | Fits a 16 GB Mac and translated better in our tests |
| svara-TTS for voices | 19 Indian languages, emotion tags, Apache 2.0 |
| Fine-tune voice before script | Open emotional speech data exists; script data has to be built |
| Animate about 40% of shots | Full animation of 15 min ≈ 8 h; 40% ≈ 3.7 h (estimates) |
| One file per stage, shared job folder | Redo one stage without redoing the others; swap models easily |
| Old files to the Recycle Bin, not deleted | Folder has no git, so it stays recoverable |
| Python 3.12 in `.venv` | ML packages support 3.12; keeps project packages separate |
| Minimal comments in code | Explanations live in this file |

## Open questions and risks

| Item | Status |
|---|---|
| Second language to add | English for now (user, 2026-12-23) |
| Native speaker to review voices and scripts | Not decided |
| svara token ids | Confirmed working: real run produced speech that ended on its own |
| svara Hindi emotion | After training: happy fine; the others vary but are accepted for now; fear not accepted |
| Fear | Accepted for now by the user (2026-12-23). It is mild because Rasa's fear sentences are mostly everyday worry; stronger fear needs stronger recordings |
| Script translation | Wanted: a user language preference; scripts in another language are translated, then recorded. Proposed model: Gemma 4 E4B, no fine-tuning needed for Hindi so far (change log 51). User reviews every translation before recording |
| Emotion in other languages | The trained adapter has only seen Hindi; its effect on svara's other languages is untested |
| Distinct voices | svara has 1 male + 1 female voice per language |
| LTX-2.3 commercial licence | Free below $10M yearly revenue, but not for products that compete with Lightricks; read the terms before selling this as a tool |
| Target machine | User wants it to run comfortably on a 16 GB Mac; Qwen3-14B and LTX-2.3 are too big for that |
| Video model | 4-bit only, on every machine (user, 2026-12-23). Proposed model: Wan2.2 TI2V-5B Q4_K_M + FastWan speed-up LoRA, both Apache 2.0, 720p; LTX-2.3 optional for lip sync on an NVIDIA PC. Not the "Turbo" version: its licence is CC BY-NC-SA (no commercial use). Not tested here yet |
| 32 GB RAM for LTX | Tight; needs a large page file |
| ComfyUI templates | Its ready-made templates ask to download full-size models. Not needed: the app uses the 4-bit files |
| Training Wan or FLUX | Not needed to start. Test first; if a character, style or Indian setting looks wrong, train a small FLUX LoRA on about 15–50 own or openly licensed pictures. Wan training is a last resort |

## Change log

| # | Date | Change | Files | By | Reason |
|---|---|---|---|---|---|
| 1 | 2026-12-20 | Reviewed the old `hinglish-video` project and the hardware | — | Claude | Plan a zero-cost local workflow |
| 2 | 2026-12-20 | Downloaded `qwen3:14b` (9.3 GB) | Ollama | Claude | Script model that fits fully in 16 GB of GPU memory |
| 3 | 2026-12-20 | Tested the old script engine's mode detection, dialogue lock and news number check: all passed | — | Claude | See which parts are worth reusing |
| 4 | 2026-12-20 | Moved all old files except the two requirements files and `workflows.json` to the Recycle Bin | `hinglish-video/` | Claude, as asked | Fresh start with one file per stage; recoverable because there is no git |
| 5 | 2026-12-20 | Created `.venv` with Python 3.12 | `.venv/` | User | Python 3.15 is too new for the ML packages |
| 6 | 2026-12-20 | Created `Voice/` with empty `voice.py` and `train_voice.py` | `Voice/` | User | New structure: one folder per stage |
| 7 | 2026-12-21 | Installed PyTorch 2.11 (CUDA 12.8), transformers 5.27, snac, soundfile | `.venv/` | User | RTX 50-series needs a CUDA 12.8+ build |
| 8 | 2026-12-21 | Wrote 10 test sentences (plain Hindi, Hinglish, numbers, one long) | `Voice/before_test.txt` | User | Fixed test set for before/after comparison |
| 9 | 2026-12-22 | Created a `voice.py` template with settings filled in and a TODO list per function | `Voice/voice.py` | Claude | Let the user write the logic with guidance |
| 10 | 2026-12-22 | Wrote `load_models`, `build_input`, `generate_tokens`, `codes_to_audio`, `synth`; started `tokens_to_codes` and `read_sentences` | `Voice/voice.py` | User | — |
| 11 | 2026-12-22 | `load_models`: added `return` | `Voice/voice.py` | Claude | Without it the function returned nothing and the leftover `raise` ran |
| 12 | 2026-12-22 | `tokens_to_codes`: sorts codes into 3 lists with `FRAME_LAYOUT` instead of `yield`-ing one flat list | `Voice/voice.py` | Claude | SNAC needs three lists; `synth` would have crashed |
| 13 | 2026-12-22 | `generate_tokens`: removed the unreachable `print` | `Voice/voice.py` | Claude | It came after `return` and used an undefined name |
| 14 | 2026-12-22 | Finished `read_sentences`; wrote `main` | `Voice/voice.py` | Claude | Both were incomplete |
| 15 | 2026-12-22 | `synth` info now also has frames and first/last tokens | `Voice/voice.py` | Claude | Needed to diagnose the first real run |
| 16 | 2026-12-22 | Removed all TODOs, `raise NotImplementedError` and test notes | `Voice/voice.py` | Claude, as asked | Placeholders no longer needed |
| 17 | 2026-12-22 | Tested without svara using SNAC and made-up tokens: 10 sentences read, 1 : 2 : 4 list sizes, correct order, bad frames dropped, 40 frames → 3.41 s | — | Claude | Check unpacking and decoding before the 13 GB download |
| 18 | 2026-12-22 | Cut comments down to two (unconfirmed token ids, frame layout) | `Voice/voice.py` | Claude, as asked | Explanations moved to this file |
| 19 | 2026-12-22 | Created this document | `PROJECT.md` | Claude, as asked | One place for the plan, file guide and change log |
| 20 | 2026-12-22 | First real run (`--one`) and full run: 100 files, 2.56–15.27 s, all ended on their own | `Voice/before/` | User | Baseline "before" set for comparison after fine-tuning |
| 21 | 2026-12-22 | Listening, sentence 01: female neutral + anger good; male neutral + happy good; the rest not convincing. Measured: tags do change loudness (female anger peak 0.80 vs sad 0.15) but delivery is inconsistent | — | User (listening), Claude (measuring) | svara's Hindi was trained without Rasa, so it had no emotional Hindi data; confirms the case for Rasa fine-tuning |
| 22 | 2026-12-22 | Downloaded Rasa Hindi (16.4 GB) and checked it: columns, clip counts and hours per style, audio is 48 kHz 16-bit mono | `data/rasa/Hindi/` | User (download), Claude (check) | Training data for emotion; checked before writing `train_voice.py` |
| 23 | 2026-12-22 | Created `prepare_data.py` template: settings filled in, TODO steps per function | `Voice/prepare_data.py` | Claude, as asked | User writes the logic; data prep kept separate from training so encoding runs once |
| 24 | 2026-12-22 | Template skips DISGUST and SURPRISE for now (default; user can change `STYLE_TAGS`) | `Voice/prepare_data.py` | Claude (recommended) | svara has no tags for them; add later once the 4 known emotions work |
| 25 | 2026-12-22 | Wrote `load_metadata`, `make_prompt`, `load_audio`; started `encode` and `codes_to_tokens` | `Voice/prepare_data.py` | User | — |
| 26 | 2026-12-22 | Finished the file: fixed `encode` (`snac.encode`, added return) and `codes_to_tokens` (offsets, list instead of `yield`); wrote `select_clips`, `check_roundtrip`, `process`, `main`; removed `import code`, all TODOs and leftover `raise` lines | `Voice/prepare_data.py` | Claude, as asked | Leftover `raise` after `yield` would crash `load_metadata` on every run; `snac.encoder` returns no codes |
| 27 | 2026-12-22 | Import `tokens_to_codes`, `codes_to_audio` and token constants from `voice.py` instead of copying them | `Voice/prepare_data.py` | Claude | A copy could drift from `voice.py`; training and generation must use the same layout |
| 28 | 2026-12-22 | `--limit` takes a random sample instead of the first N | `Voice/prepare_data.py` | Claude | The first N were all one emotion; a sample tests several styles |
| 29 | 2026-12-22 | Installed scipy | `.venv/` | User | 48 → 24 kHz resampling with an anti-aliasing filter |
| 30 | 2026-12-22 | Quick test `--limit 20`: passed (see `prepare_data.py` section) | `Voice/data/` | Claude | Prove the token layout before the full run and training |
| 31 | 2026-12-22 | Installed the ponytail-audit skill and audited `Voice/` | `.claude/skills/ponytail-audit/` | Claude, as asked | Find unnecessary code; report only, no code changed by the audit |
| 32 | 2026-12-22 | Audit fixes 1–5: test neutral limit 0.2 h; `prompt_text` shared by both files; `VOICES`/`STYLE_TAGS` built from `voice.py`; round-trip assert; stale token-id comment removed; `EMOTIONS = list(TAGS)` | `Voice/voice.py`, `Voice/prepare_data.py` | Claude, as asked | Test set was 86% neutral and half the train size; prompt format and tags lived in two places; layout had no automatic check |
| 33 | 2026-12-22 | Quick test re-run: 512 test clips (was 2,056), assert passed | `Voice/data/` | Claude | Confirm the fixes |
| 34 | 2026-12-22 | Wrote `train_voice.py` | `Voice/train_voice.py` | Claude, as asked | LoRA fine-tuning with prompt masking, eval and best-adapter saving |
| 35 | 2026-12-22 | `use_kernels=False` when loading for training | `Voice/train_voice.py` | Claude | First run crashed: `No module named 'triton'` (transformers 5 hub kernels; triton has no Windows build) |
| 36 | 2026-12-22 | Memorisation test: loss 4.92 → 0.77, 5 min, 9.8 GB peak | `Voice/lora/memorise/` | Claude | Prove the training code before the 80-min run |
| 37 | 2026-12-22 | `voice.py --lora DIR`: loads and merges the adapter, writes to `Voice/after/` | `Voice/voice.py` | Claude | Generate "after" samples with the same sentences and seed |
| 38 | 2026-12-22 | Full data run: 4,807 train (11.0 h) / 512 test (1.2 h) clips, round-trip assert passed | `Voice/data/` | Claude | Training data for the full run |
| 39 | 2026-12-22 | Started full training; log saved to `Voice/lora_train_log.txt` | `Voice/lora/` | Claude | Plan step 3 |
| 40 | 2026-12-22 | Full training finished: 67 min, eval loss 5.008 → 4.081, no overfitting, adapter saved (185.6 MB) | `Voice/lora/` | Claude | Generation and before/after comparison left to the user for 2026-12-23 |
| 41 | 2026-12-23 | Generated the 100 "after" samples; wrote a pitch check script | `Voice/after/`, `Voice/voicecheck.py` | User | Compare before and after training |
| 42 | 2026-12-23 | Listening: fear is the main issue in both voices; happy okay; the others vary by sample but accepted for now | — | User | Decides what to improve next |
| 43 | 2026-12-23 | Compared fear with 20 real Rasa clips per voice (median pitch, real vs trained model): female 236 vs 235 Hz, male 136 vs 124 Hz; loudness within 1 dB | — | Claude | Training copied Rasa's fear closely, so more training on the same data is unlikely to fix it |
| 44 | 2026-12-23 | Made 8 real/model pairs from held-out Rasa fear sentences | `Voice/fear_check/` | Claude | Tell apart "Rasa's fear is too mild" from "our test sentences are too calm" |
| 45 | 2026-12-23 | Fear accepted for now; asked for a language preference with translation before recording | — | User | Storylines and scripts won't always be in Hindi |
| 46 | 2026-12-23 | Tested Qwen3-14B (thinking off) translating 7 English script lines to Hindi, Marathi and Tamil: every line, id and number kept, but wrong or reversed meanings in all three | — | Claude | Check the existing model before deciding on fine-tuning |
| 47 | 2026-12-23 | New requirement: models must run comfortably on a 16 GB Mac. Downloading `gemma4:e4b` (6.6 GB) and `translategemma:4b` (3.3 GB) to compare | Ollama | User (requirement), Claude (download) | Qwen3-14B (9.3 GB) leaves too little memory and translates poorly |
| 48 | 2026-12-23 | Researched video models for 480–720p; proposed Wan2.2 TI2V-5B with LTX-2.3 as an NVIDIA-only option | — | Claude, as asked | Small enough for a 16 GB Mac, 720p, open licence |
| 49 | 2026-12-23 | Video model standardised on 4-bit, no 8-bit version for the PC | — | User | One standard size for every machine |
| 50 | 2026-12-23 | Replaced the proposed Wan "Turbo" with the base 4-bit model + FastWan LoRA | — | Claude | Turbo's own repository licence is non-commercial, although a 4-bit copy is labelled Apache 2.0 |
| 51 | 2026-12-23 | Same 7-line translation test on two small models. Gemma 4 E4B: natural Hindi and Marathi, correct genders, all numbers kept; one wrong word in Tamil. TranslateGemma 4B: wrong genders, and changed 48 hospitals to 14 in Tamil | Ollama | Claude | Find a translator that fits a 16 GB Mac; Gemma 4 E4B is clearly better than Qwen3-14B and TranslateGemma |
| 52 | 2026-12-23 | Installed streamlit 1.69.0 and imageio-ffmpeg 0.8.2; pyarrow went from 27.0.0 to 26.0.1, Rasa data still loads | `.venv/` | Claude | The interface, and FFmpeg without a separate install |
| 53 | 2026-12-23 | Wrote `script.py` with story, dialogue and news modes on Gemma 4 E4B | `Script/script.py` | Claude, as asked | Fits a 16 GB Mac; fixed lines are kept by Python, so the model can't change them |
| 54 | 2026-12-23 | Added `--job` to `voice.py`: records a whole project, trims silence, writes timestamps, skips unchanged lines | `Voice/voice.py` | Claude | The video needs exact times per line; 7 lines took 106 s, an unchanged re-run 4 s |
| 55 | 2026-12-23 | Wrote `video.py`: fits visuals to the voice and adds subtitles, in both shapes | `Video/video.py` | Claude | 30.07 s of audio gave 30.08 s of video |
| 56 | 2026-12-23 | Wrote the Streamlit app with five steps and made a demo project | `app.py`, `jobs/2026-12-23_demo/` | Claude, as asked | One linear workflow from input to finished video |
| 57 | 2026-12-23 | Length is set in seconds (15–900) instead of minutes | `app.py`, `Script/script.py` | Claude, as asked | Finer control for short videos |
| 58 | 2026-12-23 | Languages limited to Hindi and English | `Script/script.py` | Claude, as asked | User's choice for now |
| 59 | 2026-12-23 | Fixed in the prompts: too many narrator lines, English in Hindi titles, "sad" used too often | `Script/script.py` | Claude | Found while testing Gemma |
| 60 | 2026-12-23 | `SECONDS_PER_LINE` 4.3 → 3.6. Estimated length now 56 s for 60 s asked, 103 s for 120 s | `Script/script.py` | Claude | Stories were about 20% too short; long ones still run about 14% short |
| 61 | 2026-12-23 | Tested English: story, Hindi → English dialogue and news worked; every number was kept. Translated lines keep speaker names in Hindi script | — | Claude | English is now an offered language |
| 62 | 2026-12-23 | Tested English voices, 2 sentences per voice, checked with Whisper: `English (Gender)` had every word right; `English (Indian) (Gender)` added stray words in 1 of 4 clips | — | Claude | Confirms the name `voice.py` already uses |
| 63 | 2026-12-23 | Decided not to train FLUX or Wan before testing them | — | Claude (recommended) | Both are ready to use; training only helps with a specific gap seen in tests |
| 64 | 2026-12-24 | Downloaded FLUX.2 klein 4B, Qwen3-4B text encoder and VAE; installed ComfyUI Desktop | `models/`, ComfyUI | User | Image model, and the program that runs both models |
| 65 | 2026-12-24 | Read and installed the ComfyUI-GGUF add-on; pointed ComfyUI to `models/` | ComfyUI | Claude | Needed for 4-bit files; avoids a second copy of the models |
| 66 | 2026-12-24 | Tested FLUX: 2 portraits + 7 demo shots. Faces stayed the same in every shot; one shot was too dark, so the style now asks for clearly visible faces | — | Claude | Confirms no image training is needed |
| 67 | 2026-12-24 | Tested Wan: 5 s at 720p in about 100 s, 13.9 GB peak GPU memory. Compared 5 settings; chose `euler`, LoRA 0.7, first 5 frames cut | — | Claude | Natural movement, but colours jumped at the start |
| 68 | 2026-12-24 | Added picture and clip generation and connected it to step 4. Created all 7 demo pictures through the app in 71 s | `Video/video.py`, `app.py` | Claude | Automatic visuals from the script |
| 69 | 2026-12-24 | Animated one demo shot through the app (98 s) and rebuilt the video: 30.08 s, 722 frames | `jobs/2026-12-23_demo/` | Claude | Check the whole path from script to finished video |
| 70 | 2026-12-24 | Every shot is now saved with the same colour format | `Video/video.py` | Claude | Clips and pictures were tagged differently, which can shift colours in some players |
| 71 | 2026-12-24 | Picture prompt says the character is shown only once; 3 of 3 retries were right | `Video/video.py` | Claude | The doctor appeared twice in one shot |
| 72 | 2026-12-24 | Wrote one `requirements.txt` with the packages the code imports. pip resolves it for Linux, Mac (Apple Silicon) and this PC | `requirements.txt` | Claude, as asked | Replaces the two old-project lists. Left out `comfy` 0.0.1, which is installed in `.venv` but is an unrelated package |
| 73 | 2026-12-24 | Ollama's address can be set with `OLLAMA_URL` | `Script/script.py` | Claude | A container can't reach `localhost` on the computer |
| 74 | 2026-12-24 | The voice stage picks NVIDIA, Apple or processor by itself. If `Voice/lora` is missing it uses the original voice, and the app says so | `Voice/voice.py`, `app.py` | Claude | Needed for Mac, and for people who get the project without the trained voice |
| 75 | 2026-12-24 | Wrote the Docker files and the README | `Dockerfile`, `.dockerignore`, `README.md` | Claude, as asked | Run the project on other machines |
| 76 | 2026-12-24 | Added `.gitignore` and checked what git would publish: 19 files, about 180 KB, no passwords, keys or emails | `.gitignore` | Claude, as asked | Preparing to publish the project |
| 77 | 2026-12-24 | Built the container (25 min, 13 GB) and tested it: app opens, script 11 s, 2 voice lines 57 s including loading, 2 pictures and the video 42 s. The voice model came from this PC's cache; downloading it inside the container and animating a clip there were not tested | Docker | Claude | Confirm the container works before publishing |

## Next steps

| # | Step |
|---|---|
| 1 | ~~Run `--one`~~ Done |
| 2 | ~~Generate all 100 files~~ Done; judge emotion for sentences 02–10 (01 done) |
| 3 | ~~Get Rasa~~, ~~`prepare_data.py`~~, ~~audit fixes~~, ~~`train_voice.py` + memorisation test~~ Done. ~~Full `prepare_data.py` run~~ Done. ~~Full training~~ Done (2026-12-22). ~~"After" samples, first listening~~ Done (2026-12-23). Fear accepted for now |
| 4 | ~~Choose the second language~~ Done: English |
| 5 | ~~`script.py` with the three modes~~, ~~`voice.py --job`~~, ~~`video.py`~~, ~~`app.py`~~ Done |
| 6 | Go through the app once from input to finished video |
| 7 | ~~Wan downloads~~ Done |
| 8 | ~~ComfyUI and the 4-bit add-on~~ Done |
| 9 | ~~FLUX.2 klein download and shot test~~ Done |
| 10 | ~~Connect automatic images and clips to step 4~~ Done |
| 11 | After all checks (user): containerise, clear unneeded files, add a `.gitignore`, put the project on git. Keep out of git: `.venv/`, `data/`, `models/`, `jobs/`, `Voice/data/`, `Voice/lora/`, generated `.wav` files. First write one up-to-date requirements file |
