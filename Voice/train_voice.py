import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from voice import DEVICE, MODEL_ID, PROMPT_END, PROMPT_START, SEED, STOP_TOKENS

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
LORA_DIR = HERE / "lora"

LORA_RANK = 32
LORA_ALPHA = 32
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 2e-4
WARMUP = 0.05
GRAD_ACCUM = 4
EPOCHS = 1
LOG_EVERY = 25
EVAL_EVERY = 200
EVAL_CLIPS = 100
IGNORE = -100


def load_examples(tokenizer, path):
    examples = []
    for line in path.open(encoding="utf-8"):
        clip = json.loads(line)
        prompt = PROMPT_START + tokenizer(clip["prompt"], add_special_tokens=False)["input_ids"] + PROMPT_END
        examples.append((prompt, clip["tokens"] + STOP_TOKENS))
    return examples


def to_batch(prompt, target):
    ids = torch.tensor([prompt + target], device=DEVICE)
    labels = torch.tensor([[IGNORE] * len(prompt) + target], device=DEVICE)
    return ids, labels


def load_model():
    # Hub kernels need triton, which has no Windows build
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, use_kernels=False).to(DEVICE)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                        target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def evaluate(model, examples):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for prompt, target in examples:
            ids, labels = to_batch(prompt, target)
            total += model(input_ids=ids, labels=labels).loss.item()
    model.train()
    return total / len(examples)


def lr_at(step, total):
    warmup = max(1, int(total * WARMUP))
    if step < warmup:
        return LR * (step + 1) / warmup
    return LR * (total - step) / (total - warmup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memorise", type=int, default=0, help="train on only N clips until loss is near 0")
    args = ap.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    train = load_examples(tokenizer, DATA_DIR / "train.jsonl")
    test = load_examples(tokenizer, DATA_DIR / "test.jsonl")
    random.shuffle(test)
    test = test[:EVAL_CLIPS]

    epochs, log_every, eval_every, out_dir = EPOCHS, LOG_EVERY, EVAL_EVERY, LORA_DIR
    if args.memorise:
        train = test = train[:args.memorise]
        epochs, log_every, eval_every, out_dir = 40, 5, 10**9, LORA_DIR / "memorise"

    model = load_model()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total_steps = math.ceil(len(train) / GRAD_ACCUM) * epochs
    print(f"{len(train)} train clips, {len(test)} eval clips, {epochs} epoch(s), {total_steps} steps")
    print(f"eval loss before training: {evaluate(model, test):.3f}")

    step, losses, best, start = 0, [], float("inf"), time.time()
    for _ in range(epochs):
        random.shuffle(train)
        for i, (prompt, target) in enumerate(train):
            ids, labels = to_batch(prompt, target)
            loss = model(input_ids=ids, labels=labels).loss
            (loss / GRAD_ACCUM).backward()
            losses.append(loss.item())
            if (i + 1) % GRAD_ACCUM and i + 1 < len(train):
                continue

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for group in optim.param_groups:
                group["lr"] = lr_at(step, total_steps)
            optim.step()
            optim.zero_grad(set_to_none=True)
            step += 1

            if step % log_every == 0:
                minutes = (time.time() - start) / 60
                left = minutes / step * (total_steps - step)
                print(f"step {step}/{total_steps}  loss {sum(losses) / len(losses):.3f}  "
                      f"lr {lr_at(step - 1, total_steps):.1e}  {minutes:.0f} min, ~{left:.0f} min left")
                losses = []
            if step % eval_every == 0 or step == total_steps:
                eval_loss = evaluate(model, test)
                print(f"eval loss {eval_loss:.3f}")
                if eval_loss < best:
                    best = eval_loss
                    model.save_pretrained(out_dir)
                    print(f"saved to {out_dir}")

    print(f"done in {(time.time() - start) / 60:.0f} min, best eval loss {best:.3f}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
