# Video generator

Turn a story, a fixed script or a list of news points into a short video with voices, emotion, pictures and subtitles, in Hindi or English. Everything runs on your own computer, for free.

**Contents:** [What you need](#what-you-need) · [Set up](#set-up-windows) · [Start](#start-the-app) · [Docker](#run-with-docker) · [Mac](#run-on-a-mac) · [Use the app](#use-the-app) · [Problems](#if-something-goes-wrong) · [Licences](#licences-and-credits)

## How it works

| Step | What happens | Model | Runs in |
|---|---|---|---|
| 1. Input | You paste a story, dialogue or news points | – | This app |
| 2. Script | Splits it into lines with a speaker, emotion and picture description | Gemma 4 E4B | Ollama |
| 3. Voice | Records every line and saves the timestamps | svara-TTS v1 | This app |
| 4. Visuals | Makes a picture per line, and moving clips for the lines you choose | FLUX.2 klein 4B, Wan 2.2 5B | ComfyUI |
| 5. Video | Joins everything with subtitles | FFmpeg | This app |

So three programs run together: **Ollama**, **ComfyUI** and **this app**.

## What you need

| | Recommended | Notes |
|---|---|---|
| Computer | Windows 11 with a 16 GB NVIDIA graphics card and 32 GB of memory | Built and tested on this. For a Mac, see [Run on a Mac](#run-on-a-mac) |
| Free disk space | About 60 GB | Models take about 35 GB |
| Internet | Only for installing and downloading models | |

### Programs to install

| Program | Link | Needed for |
|---|---|---|
| Python 3.12 | [python.org](https://www.python.org/downloads/release/python-31210/) | Running without Docker |
| Git | [git-scm.com](https://git-scm.com/downloads) | Downloading this project |
| Ollama | [ollama.com](https://ollama.com/download) | Script |
| ComfyUI | [comfy.org](https://www.comfy.org/download) | Pictures and clips |
| ComfyUI-GGUF | [github.com/city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | Add-on that lets ComfyUI load the small 4-bit models |
| NVIDIA driver | [nvidia.com](https://www.nvidia.com/en-us/drivers/) | Windows and Linux |
| Docker Desktop | [docker.com](https://www.docker.com/products/docker-desktop/) | Only for [Docker](#run-with-docker) |

FFmpeg is installed with the Python packages.

### Models

| Model | Size | Link | Downloaded |
|---|---|---|---|
| Gemma 4 E4B | 6.6 GB | [Ollama library](https://ollama.com/library/gemma4) | In step 2 below |
| svara-TTS v1 | About 13 GB | [Hugging Face](https://huggingface.co/kenpath/svara-tts-v1) | By itself, the first time you record |
| SNAC 24 kHz | Small | [Hugging Face](https://huggingface.co/hubertsiuzdak/snac_24khz) | By itself, the first time you record |
| FLUX.2 klein 4B, 4-bit | 2.6 GB | [Hugging Face](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) | In step 3 |
| Qwen3-4B, 4-bit (reads the text for FLUX) | 2.5 GB | [Hugging Face](https://huggingface.co/unsloth/Qwen3-4B-GGUF) | In step 3 |
| FLUX.2 VAE | 0.3 GB | [Hugging Face](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) | In step 3 |
| Wan 2.2 TI2V 5B, 4-bit, and its VAE | 3.4 + 1.4 GB | [Hugging Face](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) | In step 3 |
| UMT5-XXL, 4-bit (reads the text for Wan) | 3.7 GB | [Hugging Face](https://huggingface.co/city96/umt5-xxl-encoder-gguf) | In step 3 |
| FastWan LoRA (makes Wan faster) | 0.7 GB | [Hugging Face](https://huggingface.co/Kijai/WanVideo_comfy) | In step 3 |

The trained Hindi voice (`Voice/lora/`, 186 MB) is not part of the repository. Without it the app still works, but Hindi emotions are weaker. `PROJECT.md` explains how to train it.

## Set up (Windows)

Do this once. Run the commands in PowerShell, inside the project folder.

**1. Install the Python packages**

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Download the chat model.** Open Ollama first.

```powershell
ollama pull gemma4:e4b
```

**3. Download the picture and video models**

```powershell
hf download unsloth/FLUX.2-klein-4B-GGUF flux-2-klein-4b-Q4_K_M.gguf --local-dir models/unet
hf download unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir models/text_encoders
hf download Comfy-Org/Flux-2-Klein-4B split_files/vae/flux2-vae.safetensors --local-dir models
hf download QuantStack/Wan2.2-TI2V-5B-GGUF Wan2.2-TI2V-5B-Q4_K_M.gguf --local-dir models/unet
hf download QuantStack/Wan2.2-TI2V-5B-GGUF VAE/Wan2.2_VAE.safetensors --local-dir models
hf download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q4_K_M.gguf --local-dir models/text_encoders
hf download Kijai/WanVideo_comfy FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors --local-dir models/loras
```

**4. Set up ComfyUI**

1. Install and open ComfyUI, and choose **NVIDIA** if it asks.
2. Open its **Manager**, search for **ComfyUI-GGUF** by city96 and install it.
3. Find the ComfyUI folder that contains `main.py`. For the Windows desktop app it is `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI`.
4. In that folder, create a file named `extra_model_paths.yaml` with the text below. Change the first path to your project's `models` folder.

```yaml
video_generator_project:
  base_path: 'C:\path\to\video generator project\models'
  diffusion_models: unet/
  text_encoders: text_encoders/
  loras: loras/
  vae: |-
    VAE/
    split_files/vae/
```

5. Close ComfyUI and open it again.

ComfyUI's ready-made templates may ask you to download more models. You don't need them.

## Start the app

1. Open **Ollama**.
2. Open **ComfyUI** and leave it running.
3. In PowerShell, inside the project folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

4. Open **[http://localhost:8501](http://localhost:8501)**.

To stop the app, press `Ctrl+C` in PowerShell.

## Run with Docker

The container holds this app and the voice model. **Ollama and ComfyUI still run on your computer**, so do steps 2 to 4 of [Set up](#set-up-windows) first. You need an NVIDIA card. On Windows, Docker Desktop must use WSL 2 ([guide](https://docs.docker.com/desktop/features/gpu/)).

**Build it once**

```powershell
docker build -t video-generator .
```

**Start it** (Windows PowerShell, with Ollama and ComfyUI already open)

```powershell
docker run --rm --gpus all -p 127.0.0.1:8501:8501 `
  -v "${PWD}/jobs:/app/jobs" `
  -v "${PWD}/Voice/lora:/app/Voice/lora:ro" `
  -v "hf-cache:/root/.cache/huggingface" `
  video-generator
```

Then open **[http://localhost:8501](http://localhost:8501)**. Your projects are saved in `jobs/` on your computer. The voice model is downloaded on the first recording and kept in the `hf-cache` volume.

**On Linux**, also install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), use `\` instead of `` ` `` at the end of each line, and add `--add-host=host.docker.internal:host-gateway`. Ollama and ComfyUI must accept connections from the container: start them with `OLLAMA_HOST=0.0.0.0` and `--listen 0.0.0.0`. Do this only on a network you trust, because neither asks for a password.

**If Ollama or ComfyUI runs on another machine**, add its address:

```
-e OLLAMA_URL=http://ADDRESS:11434 -e COMFY_URL=http://ADDRESS:8188
```

The app has no login, so don't open its port to the internet.

## Run on a Mac

> **Not tested on a Mac yet.** The packages exist for Apple Silicon and the code picks the Mac's graphics chip by itself, but nobody has run the full app on one.

| Part | What to expect on a Mac |
|---|---|
| Mac | Apple Silicon (M1 or newer) is required. Intel Macs are not supported |
| Memory | 16 GB is the minimum. Do one step at a time and close other apps, because the voice model alone needs about 7 GB |
| Script, final video | Should work normally |
| Voice | Should work, but slower than on an NVIDIA card |
| Pictures and clips | Least certain. The 4-bit add-on has a [known problem on macOS](https://github.com/city96/ComfyUI-GGUF/issues/107) ("buffer is not large enough"). If you see it, upload your own pictures in step 4 of the app |
| Docker | Don't use it here: Docker on a Mac can't use the graphics chip |

**1. Install the programs.** Install [Homebrew](https://brew.sh) and [Ollama](https://ollama.com/download), then run in Terminal:

```bash
brew install python@3.12 git
```

**2. Install the Python packages**, inside the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Download the models.** Open Ollama, run `ollama pull gemma4:e4b`, then run the `hf download` commands from [step 3 of the set-up](#set-up-windows).

**4. Install ComfyUI** next to the project folder. This follows the [manual install guide](https://docs.comfy.org/installation/manual_install):

```bash
cd ..
git clone https://github.com/comfyanonymous/ComfyUI
cd ComfyUI
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/city96/ComfyUI-GGUF custom_nodes/ComfyUI-GGUF
pip install -r custom_nodes/ComfyUI-GGUF/requirements.txt
```

In this `ComfyUI` folder, create the `extra_model_paths.yaml` file from [step 4 of the set-up](#set-up-windows), with your Mac's path, for example `/Users/yourname/video-generator/models`.

**5. Start everything.** Open Ollama, then use two Terminal windows:

```bash
# Window 1, in the ComfyUI folder
source .venv/bin/activate
python main.py
```

```bash
# Window 2, in the project folder
source .venv/bin/activate
streamlit run app.py
```

Then open **[http://localhost:8501](http://localhost:8501)**.

## Use the app

1. **Input:** choose storyline, fixed script or news points, paste your text, and choose the language, length and shape.
2. **Script:** check the lines and change anything you like. Check translations and numbers especially.
3. **Voice:** record, listen, and record a new take of any line that sounds wrong.
4. **Visuals:** create the pictures, then choose a few shots to animate.
5. **Video:** build it, watch it and download it.

For a fixed script, write one line per row:

```
Narrator: It was raining heavily outside the hospital.
Meera: Where are you going so late?
```

Times on an RTX 5060 Ti: about 20 seconds for a one-minute script, 15 seconds per recorded line, 7 seconds per picture and 100 seconds per clip.

Known limits: lips don't match the voice, clips are up to 5 seconds long (longer lines hold the last frame), and only the speaker's face is kept the same between shots.

## If something goes wrong

| Message or problem | What to do |
|---|---|
| "Ollama is not running" | Open Ollama. Check that `ollama list` shows `gemma4:e4b` |
| "ComfyUI is not running" | Open ComfyUI and wait for its workflow screen, then click **Check again** |
| "The ComfyUI-GGUF add-on is not loaded" | Install the add-on and restart ComfyUI |
| "ComfyUI cannot find the model file" | Check the path in `extra_model_paths.yaml` and restart ComfyUI |
| Out of memory | Run one step at a time and close other programs that use the graphics card |
| Docker can't find the graphics card | Update the NVIDIA driver and check the [Docker GPU guide](https://docs.docker.com/desktop/features/gpu/) |
| Port 8501 is in use | Start with `streamlit run app.py --server.port 8502` and open that port instead |

## Project files

| Path | What it is |
|---|---|
| `app.py` | The app |
| `Script/script.py` | Writes and prepares scripts |
| `Voice/voice.py` | Records voices |
| `Voice/prepare_data.py`, `Voice/train_voice.py` | Train the Hindi voice |
| `Video/video.py` | Makes pictures and clips, and builds the video |
| `jobs/` | Your projects |
| `models/` | Picture and video models |
| `PROJECT.md` | Technical details, decisions and change log |

## Licences and credits

- Gemma 4, svara-TTS, FLUX.2 klein 4B, Qwen3 and Wan 2.2 are published under Apache 2.0. Check each model's page before commercial use.
- The Hindi emotion voice was trained on the [Rasa dataset](https://huggingface.co/datasets/ai4bharat/Rasa) by AI4Bharat, licensed under CC BY 4.0.
