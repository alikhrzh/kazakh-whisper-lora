import os, re, sys, time, random
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import jiwer
from torch.utils.data import DataLoader
from transformers import WhisperProcessor, WhisperForConditionalGeneration, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

SMOKE = "--smoke" in sys.argv
NAME = "openai/whisper-small"
EPOCHS, BATCH, LR = (1 if SMOKE else 3), 8, 1e-3
OUT = Path("outputs/smoke" if SMOKE else "outputs/lora")
RESULTS = OUT if SMOKE else Path("results")
OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

random.seed(42)
torch.manual_seed(42)
device = "mps" if torch.backends.mps.is_available() else "cpu"

train_df = pd.read_csv("data/train.csv")
dev_df = pd.read_csv("data/dev.csv")
test_df = pd.read_csv("data/test.csv")
if SMOKE:
    train_df, dev_df, test_df = train_df.head(16), dev_df.head(8), test_df.head(8)

processor = WhisperProcessor.from_pretrained(NAME, language="kazakh", task="transcribe")

def read(path):
    wave, rate = sf.read(path, dtype="float32")
    assert rate == 16000, (path, rate)
    return wave

def features(paths):
    return processor([read(p) for p in paths], sampling_rate=16000, return_tensors="pt").input_features.to(device)

def collate(rows):
    tokens = processor.tokenizer([r["text"] for r in rows], padding=True, truncation=True,
                                 max_length=448, return_tensors="pt")
    labels = tokens.input_ids.masked_fill(tokens.attention_mask == 0, -100)
    return features([r["audio"] for r in rows]), labels[:, 1:].to(device)

def normalize(text):
    text = re.sub(r"[^\w\s]|_", " ", str(text).lower())
    return " ".join(text.split())

def evaluate(model, file):
    model.eval()
    predictions = []
    paths = test_df.audio.tolist()
    for i in range(0, len(paths), BATCH):
        with torch.no_grad():
            ids = model.generate(input_features=features(paths[i:i + BATCH]), language="kk", task="transcribe")
        predictions += processor.batch_decode(ids, skip_special_tokens=True)
        if i % 160 == 0:
            print("eval", i, "/", len(paths), flush=True)
    result = test_df.assign(prediction=predictions)
    result.to_csv(file, index=False)
    for source, part in [("ALL", result)] + list(result.groupby("source")):
        refs = [normalize(t) for t in part.text]
        hyps = [normalize(t) for t in part.prediction]
        print(f"{source:14s} WER={jiwer.wer(refs, hyps):.3f} CER={jiwer.cer(refs, hyps):.3f}", flush=True)

model = WhisperForConditionalGeneration.from_pretrained(NAME).to(device)

baseline = RESULTS / "baseline_predictions.csv"
if not baseline.exists():
    print("=== BASELINE ===")
    evaluate(model, baseline)

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                         target_modules=["q_proj", "v_proj"]))
model.print_trainable_parameters()

train_loader = DataLoader(train_df.to_dict("records"), BATCH, shuffle=True, collate_fn=collate)
dev_loader = DataLoader(dev_df.to_dict("records"), BATCH, collate_fn=collate)

optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, min(100, steps // 10), steps)

step, best, start = 0, float("inf"), time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, y in train_loader:
        loss = model(input_features=x, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        if step % 20 == 0 or step == steps:
            left = (time.time() - start) / step * (steps - step) / 60
            print(f"epoch {epoch} step {step}/{steps} loss {loss.item():.3f} left ~{left:.0f} min", flush=True)
        if step % 200 == 0:
            model.save_pretrained(OUT / "last")

    model.eval()
    with torch.no_grad():
        dev_loss = sum(model(input_features=x, labels=y).loss.item() for x, y in dev_loader) / len(dev_loader)
    print(f"epoch {epoch} dev_loss {dev_loss:.4f}", flush=True)
    model.save_pretrained(OUT / f"epoch{epoch}")
    if dev_loss < best:
        best = dev_loss
        model.save_pretrained(OUT / "best")

model.load_adapter(OUT / "best", adapter_name="best")
model.set_adapter("best")
print("=== AFTER LORA ===")
evaluate(model.merge_and_unload(), RESULTS / "lora_predictions.csv")
print("DONE")