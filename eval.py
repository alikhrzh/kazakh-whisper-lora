import sys
from pathlib import Path
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel

adapter = sys.argv[1] if len(sys.argv) > 1 else "outputs/lora/best"
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
out = Path("results/lora_predictions.csv")
out.parent.mkdir(exist_ok=True)

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(device).eval()

test = pd.read_csv("data/test.csv")
done = len(pd.read_csv(out)) if out.exists() else 0

for i in range(done, len(test), 8):
    part = test.iloc[i:i + 8]
    audio = [sf.read(p, dtype="float32")[0] for p in part.audio]
    x = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        ids = model.generate(input_features=x, language="kk", task="transcribe")
    part = part.assign(prediction=processor.batch_decode(ids, skip_special_tokens=True))
    part.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(i + len(part), "/", len(test), flush=True)
print("DONE")