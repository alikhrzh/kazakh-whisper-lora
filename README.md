# Kazakh Speech Recognition: Whisper-small + LoRA

Fine-tuning [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) on Kazakh speech from [KSC2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) with LoRA, with a before/after comparison across six speech domains.

On 1,500 test utterances, 20 hours of training audio reduced **WER from 1.094 to 0.561** and **CER from 0.735 to 0.204**. The model is still far from production quality: more than half of the word error rate remains.

## Results

Lower is better. WER can exceed 1.0 when the model inserts many extra words.

| Source | WER before | WER after | CER before | CER after |
|---|---|---|---|---|
| **All (1,500)** | **1.094** | **0.561** | **0.735** | **0.204** |
| crowdsourced | 0.823 | 0.349 | 0.283 | 0.082 |
| tv_news | 1.019 | 0.443 | 0.443 | 0.103 |
| parliament | 1.181 | 0.498 | 0.946 | 0.148 |
| talkshow | 1.095 | 0.630 | 0.762 | 0.246 |
| radio | 1.213 | 0.682 | 1.076 | 0.287 |
| podcasts | 1.186 | 0.692 | 0.828 | 0.335 |

Each source contributes 250 utterances, so the overall figure is a balanced average, not the natural distribution of the corpus.

![WER by source](results/wer_by_source.png)
![CER by source](results/cer_by_source.png)

The model was trained on `crowdsourced` audio only, yet improved on all six sources.

Per utterance: **1,327 improved**, 125 unchanged, 48 got worse.

### Train, dev and test

| Split | Utterances | WER before | WER after | CER before | CER after |
|---|---|---|---|---|---|
| Train (random sample) | 475 | 0.847 | 0.186 | 0.338 | 0.038 |
| Dev | 475 | 0.836 | 0.309 | 0.360 | 0.073 |
| Test, `crowdsourced` only | 250 | 0.823 | 0.349 | 0.283 | 0.082 |
| Test, all sources | 1,500 | 1.094 | 0.561 | 0.735 | 0.204 |

Train and dev come from `crowdsourced`, so the fair comparison is with the `crowdsourced` test row. The baseline is similar on all three, but after fine-tuning the train WER is much lower than the dev WER (0.186 vs 0.309): the model **overfits** the 20 hours of training audio. More data or stronger regularization would be the next things to try. Dev and `crowdsourced` test are close, so dev was a reasonable guide for in-domain performance, but not for the other five sources.

## Error analysis

### Repetition loops

The baseline often got stuck repeating a phrase, which explains its very high CER on long and spontaneous speech.

| | Before | After |
|---|---|---|
| Utterances with loops | 163 | 7 |
| Substituted words | 11,612 | 7,421 |
| Deleted words | 3,847 | 1,945 |
| Inserted words | 4,253 | 735 |

Loops are detected with a heuristic (repeated word pairs, repeated character sequences or unusually long output), so the counts are approximate. The remaining loops are among the worst failures: one talk-show utterance went from WER 1.00 to 11.89.

### Kazakh-specific letters

Most frequent character substitutions (reference → prediction), absolute counts:

| Confusion | Before | After |
|---|---|---|
| і → ы | 587 | 114 |
| ң → н | 374 | 170 |
| қ → к | 353 | 36 |
| і → е | 276 | 111 |

`ң → н` is now the most frequent one.

### Examples

| | Text |
|---|---|
| Reference | төрт маусым бойынша қазір бірнеше жүз маман жұмыс істейді |
| Before | түрт маусың бойінча қазыт берін ешері жүзің ұман жүміз дейде |
| After | төрт маусым бойынша қазір бірнеше жүз маман жұмыс істейді |

| | Text |
|---|---|
| Reference | ирина петровна мы все слышим вас |
| Before | ирин петровна мы все услышим вас |
| After | ерен петровна мылсе слышың бас |

The second example shows a regression on a Russian phrase.

### Russian words and fillers

- KSC2 contains Kazakh-Russian code-switching. Of 25 occurrences of a small list of Russian marker words (значит, вообще, просто and others), the baseline got 1 and the fine-tuned model 4. The sample is too small for firm conclusions, but Russian speech is clearly still a weak point.
- References include fillers such as «ыыы» and «ммм», which the model usually skips. Removing them from both sides changes WER only slightly (0.561 → 0.552).

## Data

KSC2 by [ISSAI](https://issai.nu.edu.kz/kz-speech-corpus/). Only the first of ten archive parts (8.4 GB) is needed.

| Split | Utterances | Duration | Sources |
|---|---|---|---|
| Train | 9,480 | 20 h | crowdsourced |
| Dev | 475 | 1 h | crowdsourced |
| Test | 1,500 | 2.5 h | 250 from each of six sources |

- Train and dev are sampled from the KSC2 train split, test from its test split (seed 42).
- Only audio-transcript pairs present in the first part are used. Clips longer than 30 s are dropped.
- In `tv_news`, files have doubled extensions (`.flac.flac`, `.txt.txt`), which the preparation code handles.

## Training

| Setting | Value |
|---|---|
| LoRA | r = 16, alpha = 32, dropout 0.05, on `q_proj` and `v_proj` |
| Trainable parameters | 1,769,472 (0.7%) |
| Optimizer | AdamW, lr 1e-3, linear warmup and decay |
| Batch size | 8 |
| Hardware | Google Colab, T4 GPU |

| Epoch | Dev loss |
|---|---|
| 1 | 0.3341 |
| 2 | **0.2753** (used for evaluation) |
| 3 | interrupted at step 3,400 of 3,555 by the Colab usage limit |

![Training loss](results/loss.png)

The full log is in [`train.log`](train.log).

## Metrics

Before scoring, references and predictions are lowercased and punctuation is replaced by spaces. Numbers are not normalized: references spell them out, so predicted digits count as errors. WER and CER are computed with `jiwer`.

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers==5.27.1 peft==0.22.0 jiwer soundfile pandas numpy matplotlib huggingface_hub notebook
```

1. **Data:** run `data.ipynb` to download the first archive part, extract it and write `data/train.csv`, `data/dev.csv` and `data/test.csv`.
2. **Smoke test:** `python train.py --smoke`
3. **Train and evaluate:** `python train.py`. The script selects `mps` or `cpu`; for an NVIDIA GPU set `device = "cuda"` (as was done for the reported run).
4. **Compare:** run `compare.ipynb`. Its last cell computes the train and dev metrics (`results/train_dev_metrics.csv`).

`eval.py [adapter_dir]` evaluates a saved adapter (default `outputs/lora/best`). It resumes from `results/lora_predictions.csv`, so move that file away to start a new evaluation. Adapter weights are not included in this repository.

On the test set, the baseline was measured on a T4 GPU and the fine-tuned model on an Apple M4, on the same utterances.

## Limitations and next steps

- Training used 20 hours from a single source. Adding spontaneous speech (podcasts, talk shows) is the obvious next step.
- No hyperparameter search.
- Speaker overlap between train, dev and test was not checked.
- Both models use default decoding. Anti-repetition settings might improve the baseline considerably, so part of the reported gain may be obtainable without training.
- One training run, so variance between seeds is unknown.

## Attribution

Mussakhojayeva, Khassanov, Varol. *KSC2: An Industrial-Scale Open-Source Kazakh Speech Corpus.* Interspeech 2022. [doi:10.21437/Interspeech.2022-421](https://doi.org/10.21437/Interspeech.2022-421)

The ISSAI page lists the corpus under CC BY 4.0, while its Hugging Face card says MIT. The corpus itself is not included in this repository. Transcripts of the test utterances appear in the prediction files and in `compare.ipynb`; its audio players are filled in only when you run it locally.
