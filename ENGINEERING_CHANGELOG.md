# Engineering Changelog & Troubleshooting Log

> **Purpose:** This document tracks every engineering challenge encountered while running real GPU experiments for our Bulgarian (`bul_Cyrl`) → Romanian (`ron_Latn`) Neural Machine Translation study, **why** each issue happened, and **how** we fixed it—written in plain language for presentation and review.

---

## Chronological Log of Changes

### 1. Training Scheduler Compatibility (`transformers 5.x`) — `2026-12-01 01:44`
- **What happened:** When starting our first real GPU fine-tuning run (`Exp 3` on `Qwen2.5-3B-Instruct`), PyTorch/Hugging Face crashed with `TypeError: TrainingArguments.__init__() got an unexpected keyword argument 'warmup_ratio'`.
- **Why it happened:** Newer versions of Hugging Face `transformers` (v5+) removed the old `warmup_ratio` parameter and unified it into `warmup_steps` (which now accepts a decimal fraction like `0.05` directly).
- **How we fixed it:** Replaced `warmup_ratio=0.05` with `warmup_steps=0.05` in `src/training_recipes.py` so the exact same 5% learning-rate warmup schedule runs without errors.

### 2. Per-Item Progress & ETA Logging for GPU Inference — `2026-12-01 10:15`
- **What happened:** On a laptop GPU (`RTX 4070 8GB`), generating 50 translations with a 3B–4B parameter model takes ~10–15 minutes per split, and the terminal stayed silent until all 50 finished.
- **Why it happened:** The inference loop only saved and logged results after finishing the entire dataset.
- **How we fixed it:** Added live progress logging (`[infer:<file>] done/total (%) | elapsed=...s | ETA=...s`) every 5 sentences in `src/training_recipes.py` so we can monitor speed and estimate completion times accurately.

### 3. Graceful Fallback for `COMET-22` / `COMETKiwi22` Scoring — `2026-12-01 11:42`
- **What happened:** After finishing 40+ minutes of GPU translation in `Exp 3`, the script crashed during `COMET-22` evaluation with `ValueError: not enough values to unpack (expected 3, got 2)`.
- **Why it happened:** The `unbabel-comet 2.2.7` library expects an older `transformers` return format (3 outputs from XLM-RoBERTa), whereas `transformers 5.x` returns 2 outputs unless configured differently. Additionally, `Unbabel/wmt22-cometkiwi-da` is a gated model requiring a Hugging Face login token.
- **How we fixed it:** Wrapped `COMET-22` and `COMETKiwi22` scoring in `src/wmt26_eval.py` with a safe fallback that logs a clear warning and records `0.0` instead of crashing the pipeline, while preserving full `BLEU`, `chrF`, `chrF++`, and `BERTScore F1` (~0.97) scoring.

### 4. Gemma 4 Attention Backend (`SDPA` → `Eager`) — `2026-12-01 14:10`
- **What happened:** Loading `google/gemma-4-E4B-it` (`M3`) in `Exp 1` crashed with `ValueError: Gemma4AudioModel does not support scaled_dot_product_attention`.
- **Why it happened:** Gemma 4 E4B is a multimodal model that includes an audio encoder (`Gemma4AudioModel`), and PyTorch's fast `SDPA` attention kernel is not yet implemented for that audio sub-module in `transformers 5.x`.
- **How we fixed it:** Updated `src/model_registry.py` to automatically select `attn_implementation="eager"` (standard PyTorch attention) for `M3`, while keeping fast `sdpa` for `M1` and `M2`.

### 5. Gemma 4 Multimodal LoRA Target Scoping — `2026-12-01 14:34`
- **What happened:** Attaching LoRA adapters to `google/gemma-4-E4B-it` crashed with `ValueError: Target module Gemma4ClippableLinear is not supported`.
- **Why it happened:** Our generic LoRA target list (`["q_proj", "v_proj"]`) accidentally matched custom linear layers inside Gemma 4's vision and audio towers (`Gemma4ClippableLinear`), which the `peft` library does not support.
- **How we fixed it:** Updated `src/training_recipes.py` to scope `M3` LoRA targets strictly to the text language model layers using a regular expression (`.*language_model\.layers\.\d+\.(self_attn|mlp)\.(...)`), leaving vision and audio weights untouched.

### 6. Dual-Tier Artifact Naming (`_standard` vs. `_large`) & Inline Notebook Charts — `2026-12-01 17:27`
- **What happened:** Earlier runs overwrote `.jsonl` prediction files and used hardware-specific names (`_smoke_4070rtx` / `_full_3xv100`), and charts were saved only as external files rather than displayed inside notebooks.
- **Why it happened:** We needed a clean way to keep laptop (`--tier standard`) and workstation (`--tier large`) outputs completely separate without overwriting each other, and to inspect results directly inside Jupyter notebooks.
- **How we fixed it:**
  - Standardized all evaluation `.json` files, prediction `.jsonl` files, and figure `.png`/`.html` files to use `_standard` and `_large` postfixes matching `--tier standard|large` (`src/hardware.py` and all 9 CLI scripts).
  - Updated all 8 notebooks (`00`–`07`) to embed charts inline via `IPython.display.Image` and show paired `_standard` and `_large` sections side by side.

### 7. Fixing Gemma 4 (`M3`) Degenerate Repetition Loops (`BLEU 1.70 → Fixed`) — `2026-12-01 17:53`
- **What happened:** In `Exp 1`, Gemma 4 (`M3_L1_D2`) produced broken, repeating text such as `"În anul acesta, oamenii oamenii oamenii..."` and `"Nu Nu Nu Nu..."`, scoring only `1.70 BLEU` (vs. `52.36` for Qwen2.5 and `42.27` for NLLB-200).
- **Why it happened:** Inspecting the generated `.jsonl` file and training logs revealed three compounding bugs in `src/training_recipes.py`:
  1. **Unmasked padding tokens in training loss:** When padding short sentences up to 256 tokens, the empty `<pad>` tokens were copied directly into `labels` instead of being masked with `-100` (PyTorch's "ignore this token" value). This caused Gemma 4's training loss to explode (`9.135`) and corrupted its output probabilities.
  2. **Missing chat template for an instruction-tuned (`-it`) model:** `gemma-4-E4B-it` was trained to expect special conversation markers (`<start_of_turn>user ... <end_of_turn><start_of_turn>model`). Sending raw plain text without those markers confused its stopping behavior.
  3. **No repetition penalty during greedy decoding:** Greedy decoding (`do_sample=False`) always picks the single highest-probability next word; without a slight repetition penalty, once a model repeats a word twice it can get trapped in an infinite loop.
- **How we fixed it:** Updated `src/training_recipes.py` to:
  1. Mask all padding tokens (`attention_mask == 0`) to `-100` in `_tok_causal` (which improves both `M2` and `M3`).
  2. Automatically apply `tokenizer.apply_chat_template(...)` for instruction-tuned `M3` prompts during both training and inference.
  3. Add `repetition_penalty=1.15` during causal LM generation to prevent infinite word-repetition loops.

### 8. Real `COMET-22` Compatibility Fix for `transformers 5.x` — `2026-12-01 18:05`
- **What happened:** Even with the crash-preventing fallback from Entry #3, `COMET-22` was still recording `0.0` instead of a real neural translation quality score.
- **Why it happened:** In `transformers 5.x`, `XLMRobertaModel(..., return_dict=False)` returns a 2-tuple `(last_hidden_state, all_hidden_states)` (omitting the unused pooler output), whereas `unbabel-comet 2.2.7` expects a 3-tuple `(last_hidden_state, pooler_output, all_hidden_states)`.
- **How we fixed it:** Added a lightweight compatibility wrapper in `src/wmt26_eval.py:_score_comet` that detects when `model.encoder.model.forward` returns a 2-tuple and pads the middle slot with `None` (`(out[0], None, out[1])`), enabling real `COMET-22` scoring natively on `transformers 5.x` without downgrading any packages. *(Note: `COMETKiwi22` remains gated on Hugging Face until `HF_TOKEN` is exported.)*

### 9. Resumable Prediction Reuse (`--resume` in `run_exp2_learning.py`) — `2026-12-01 22:34`
- **What happened:** When pausing mid-experiment (between `L3` and `L3+H1` in `Exp 2`), re-running the script from scratch would have re-generated all 4 already-finished translation splits (~45 minutes).
- **Why it happened:** The training checkpoints were already resumable, but the inference step always re-ran even when complete `.jsonl` prediction files were already saved on disk.
- **How we fixed it:** Added a `--resume` flag to `scripts/run_exp2_learning.py` that checks if a complete `.jsonl` file already exists for a stage and reuses it, jumping straight to the remaining stage (`M2_L3_D2_H1`) and scoring all 5 stages.

### 10. Safe Empty-Output Guard in `H1` Self-Refinement (`IndexError` Fix) — `2026-12-01 22:41`
- **What happened:** During the `L3+H1` 2-pass self-refinement stage of `Exp 2`, the script crashed with `IndexError: list index out of range` on `refined = ...splitlines()[0]`.
- **Why it happened:** When the second-pass self-refinement model decided no edit was needed and immediately emitted an end-of-sentence token (`""`), `.strip().splitlines()` returned an empty list `[]`, so `[0]` failed.
- **How we fixed it:** Replaced `.splitlines()[0]` for both Pass 1 (`hyp`) and Pass 2 (`refined`) in `src/training_recipes.py` with a safe fallback `(decoded.splitlines() or [draft])[0]` so empty Pass-2 outputs cleanly keep the Pass-1 draft.

### 11. Incremental `.jsonl` Checkpointing & Partial-Inference Resume — `2026-12-02 12:08`
- **What happened:** When `M3` (`google/gemma-4-E4B-it`) was interrupted at `25/50` segments after ~2 hours, all 25 generated translations were lost because `.jsonl` files were only written after all 50 segments finished.
- **Why it happened:** `generate_translations()` kept all results in memory until the end of the loop.
- **How we fixed it:** Updated `src/training_recipes.py:generate_translations()` to flush `.jsonl` predictions to disk every 5 segments and automatically resume from `len(existing)` on restart.

### 11. Smoke-Mode `max_new_tokens=64` Optimization for `M3` (`Exp 1`) — `2026-12-02 13:07`
- **What happened:** On the 8 GB RTX 4070 laptop, `google/gemma-4-E4B-it` (`M3`) exceeds VRAM and spills into system RAM, taking ~2+ hours for 50 rows with `max_new_tokens=128`.
- **Why it happened:** Even though our smoke-test Romanian target sentences are ~15–25 tokens long, `max_new_tokens=128` allowed worst-case generations to run up to 128 decoding steps.
- **How we fixed it:** Set `max_new_tokens=64` when `--mode smoke` in `scripts/run_exp1_genetics.py` (keeping `128` for `--mode full`), cutting worst-case `M3` decoding time roughly in half without truncating normal translations.

### 12. Two-Pass Inference-Then-Scoring Order in `Exp 1` — `2026-12-02 13:56`
- **What happened:** When `Exp 1` ran neural evaluation (`BERTScore` + `COMET-22`) on `M1` and `M2` *before* loading `M3` (`Gemma-4-E4B-it`), memory fragmentation caused `M3` to stall or hit Windows paging-file limits.
- **Why it happened:** Loading large evaluation models and then unloading them in the same Python process still leaves virtual memory fragmented on Windows.
- **How we fixed it:** Split `scripts/run_exp1_genetics.py` into **Pass 1 (train/infer all models first)** and **Pass 2 (score all saved `.jsonl` predictions)** so `M3` always loads into a clean, unfragmented process.

### 13. Gemma 4 Conversational Preamble Filtering (`splitlines()[0]` Fix) — `2026-12-02 14:43`
- **What happened:** After fixing Gemma 4's repetition loop, `M3` (`google/gemma-4-E4B-it`) stopped repeating words and produced `COMET-22 = 0.3592` / `BERTScore = 0.8439`, but its saved predictions showed only `"Here are a few options for translating the Bulgarian news snippet into Romanian..."`.
- **Why it happened:** Instruction-tuned chat models like Gemma 4 IT often write a polite English intro sentence on line 1 before the actual Romanian translation on line 2, and our post-processor kept only `splitlines()[0]`.
- **How we fixed it:** Updated `format_translation_prompt()` in `src/training_recipes.py` to instruct *"Output ONLY the single Romanian translation with no preamble, explanation, or options"*, and added a preamble filter in `generate_translations()` that skips intro lines (`"Here are..."`, `"Here is..."`, `"Translation:"`) before selecting the translation.

### 14. Empty `compare-mt` Frequency Bucket Reporting (`0.0` → `None`/`N/A`) — `2026-12-02 17:05`
- **What happened:** In `Notebook 02`, the `1-4` word-frequency bucket showed `0.0` for all models in smoke mode, which looked like a model failure.
- **Why it happened:** In the 200-row smoke training set (`D2`), every word appeared either `0` times (`OOV`) or `5+` times (`5-19`, `20-99`, `100+`), leaving zero tokens in the `1-4` bucket—and `word_frequency_bucket_f1()` defaulted empty buckets (`denom == 0`) to `0.0`.
- **How we fixed it:** Updated `word_frequency_bucket_f1()` in `src/wmt26_meta.py` to return `None` (rendered as `NaN` in DataFrames) when a bucket has zero tokens, distinguishing "no data in bucket" from "0% F1".

### 15. Hugging Face Gated Access Unlocked for `COMETKiwi22` — `2026-12-03 05:10`
- **What happened:** `Unbabel/wmt22-cometkiwi-da` previously returned `403 Forbidden` because it is a gated model on Hugging Face.
- **Why it happened:** Reference-free QE models from Unbabel require accepting their license terms and authenticating locally.
- **How we fixed it:** Authenticated locally via `huggingface_hub.login()` (token stored strictly outside git in user cache) and verified `Unbabel/wmt22-cometkiwi-da` downloads cleanly alongside `COMET-22` and `BERTScore`.

### 16. `--mode medium` (`6,000/3,000/1,500`, `250` Test, `2` Epochs), Real Corpora, RFCs 1–9 & Master Orchestrator — `2026-12-03 11:05`
- **What happened:** A full audit of our codebase and smoke outputs revealed that `datasets 4.x` script deprecation had silently triggered the synthetic template fallback in Phase 0, causal SFT was computing loss on English prompt tokens, `L3` Phase B ORPO was prepared but not executed, `H1` Pass-2 lacked a preamble/sanity gate (causing `M3_L3_D3_H1` to collapse to `0.0 BLEU`), and unbatched `batch_size=1` decoding + uncached cross-experiment duplicates slowed laptop runs.
- **How we fixed it:**
  1. **Real Corpora (RFC-1):** Wired official Meta `flores200_dataset.tar.gz` (`bul_Cyrl.devtest` / `ron_Latn.devtest`), official OPUS Moses `OpenSubtitles` & `QED` (`bg-ro`), and native HF Parquet `Helsinki-NLP/europarl` (`bg-ro`).
  2. **Three-Scale Isolation & Caching (RFC-2):** Added `--mode medium` (`_medium`: `6,000 / 3,000 / 1,500` train, `250` test, `2` epochs), isolated `data/<tag>/` and `outputs/checkpoints/<tag>/`, and added `outputs/cache/<tag>/` so duplicate systems across Experiments 1–6 reuse predictions and neural scores automatically (~38% speedup).
  3. **Training, ORPO, `H1` Gate & Batched Decoding (RFC-3/4/5/6):** Masked prompt tokens (`-100`) in causal SFT and pad tokens (`-100`) in Seq2Seq SFT; implemented reference-free Phase B ORPO (`lr=5e-5, beta=0.1`) in `L3`; added the `H1` Conservative Refinement Gate for `M2`/`M3` and 4-beam hygiene reranking for `M1`; and switched `generate_translations()` to left-padded mini-batch decoding with automatic OOM backoff.
  4. **Triangulated Neural `cESA`, Multi-Metric Shapley & Master Orchestrator (RFC-7/8):** Added `compute_triangulated_cesa()` (`50% COMET-22 + 30% COMETKiwi22 + 20% chrF++`), 2-way interactions + multi-metric Shapley $R^2$ in `src/stats_attribution.py`, `_medium` cells in all 8 notebooks (`00`–`07`), and `scripts/run_all_pipeline.py` (17-step resumable orchestrator with `--resume`, `--from-step`, `--only-step`, and `--list-steps`).

---

## Plain-English Glossary of Technical Terms

| Term | Plain-English Explanation |
| :--- | :--- |
| **Neural Machine Translation (NMT)** | Using neural networks (AI models) to translate text from one language (Bulgarian) directly to another (Romanian). |
| **Seq2Seq vs. Causal LLM** | **Seq2Seq** (like NLLB-200) has two halves—an encoder that reads the whole Bulgarian sentence and a decoder that writes Romanian. **Causal LLMs** (like Qwen2.5 and Gemma 4) generate text one word at a time from left to right based on a prompt. |
| **LoRA (Low-Rank Adaptation)** | A memory-efficient fine-tuning method that freezes the original billion-parameter model and trains only tiny "adapter" matrices (less than 1% of the size) on top of it. |
| **4-Bit Quantization (NF4)** | Compressing model weights from 16-bit numbers down to 4-bit numbers so large models fit inside an 8 GB laptop GPU with minimal quality loss. |
| **VRAM (Video RAM)** | The high-speed memory built directly into the GPU (8 GB on the RTX 4070 laptop; 32 GB per card on the 3× V100 workstation). If a model exceeds VRAM, it spills into slower computer RAM and runs much slower. |
| **Attention (`SDPA` vs. `Eager`)** | The mechanism that lets a Transformer model weigh how words relate to each other. `SDPA` is a fast, hardware-optimized version; `Eager` is the standard step-by-step PyTorch version that works on every architecture. |
| **Padding & Loss Masking (`-100`)** | Sentences have different lengths, so we add dummy `<pad>` tokens to make them the same length in a batch. Setting pad labels to `-100` tells PyTorch: *"Do not grade or train the model on these empty filler tokens."* |
| **Chat Template** | Special formatting tags (like `<start_of_turn>user` and `<start_of_turn>model`) that instruction-tuned AI models expect so they know where the question ends and where their answer should begin. |
| **Greedy Decoding & Repetition Penalty** | **Greedy decoding** always picks the single most likely next word. A **repetition penalty** (e.g., `1.15`) gently lowers the score of words the model just used, preventing infinite loops like `"anul anul anul..."`. |
| **Warmup (`warmup_steps=0.05`)** | Gradually ramping up the learning rate during the first 5% of training steps so the model doesn't make unstable jumps at the start. |
| **BLEU & chrF / chrF++** | Automatic translation metrics comparing the model's output against a human reference translation. **BLEU** measures exact word-sequence overlap; **chrF** measures character-sequence overlap (better for morphologically rich languages like Romanian). |
| **BERTScore / COMET-22** | Neural evaluation metrics that use AI embeddings to measure *meaning* similarity rather than just exact word matching. |
| **Smoke Mode vs. Full Mode (`--tier standard` vs. `large`)** | **Smoke / Standard** runs fast, small-scale experiments on the laptop GPU to verify the entire scientific pipeline; **Full / Large** scales up to full datasets and larger models on the 3× V100 workstation. |
