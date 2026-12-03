# AGENTS.md — Shared Contract for Antigravity & Cursor Agent

> **Single Source of Truth:** This file is read automatically by **both** the **Antigravity plugin inside Cursor** and **Cursor's built-in Agent**. Obey every rule below verbatim so both agents operate seamlessly in parallel or as drop-in fallbacks.

---

## 1. Mission & Ground-Truth References

- **Study:** Multi-Factor Ablation & Attribution Study in Neural Machine Translation (**Bulgarian `bul_Cyrl` → Romanian `ron_Latn`**) disentangling **Genetics ($M$, Model Architecture)**, **Learning Recipe ($L$, Training & Intermediate States)**, **Environment ($D$, Data Volume vs. Quality)**, and **Harness ($H$, Inference Self-Refinement)**.
- **Reference Paper:** `2026.wmt-main.49.pdf` (*Findings of the WMT26 Shared Task on Automated Translation Quality Evaluation Systems*, Lavie et al., Oct 2026).
- **Master Plan:** `MASTER_PLAN.md`
- **State Machine:** `PROGRESS.json` (31 atomic baby steps: `B0.1`–`B3.4`)
- **Prompt Playbooks:** `docs/prompts/phase_0_engine.md` through `docs/prompts/phase_3_synthesis.md`
- **Archived Draft (Read-Only):** Never modify `prompt.md` or `2026.wmt-main.49.pdf`.

---

## 2. Parallel Coordination & File-Ownership Protocol

1. **Always check `PROGRESS.json` first** before editing any file.
2. **Claim before editing:** Set `"status": "in_progress"` and `"claimed_by": "<antigravity|cursor-agent>"` for the single baby step you are executing.
3. **Strict Disjoint Ownership:** Only create or modify files listed in your claimed step's `"files_owned"` array (plus `PROGRESS.json`). Never edit another in-progress step's files.
4. **Verify dependencies:** Never claim a step unless every ID in its `"depends_on"` array has `"status": "done"`.
5. **GPU Mutex Lock (`outputs/.gpu.lock`):**
   - On the single-GPU laptop (`RTX 4070 8GB`), at most **one** step with `"gpu_required": true` may run at a time. Every GPU script MUST acquire `outputs/.gpu.lock` via `src/hardware.py:gpu_lock(gpu_id)`.
   - On the **3× V100 Workstation**, lock files are scoped per GPU (`outputs/.gpu_0.lock`, `outputs/.gpu_1.lock`, `outputs/.gpu_2.lock`), allowing up to 3 concurrent CLI runners on `CUDA_VISIBLE_DEVICES=0,1,2`.
6. **Mandatory Exit Gate:** Before setting `"status": "done"` in `PROGRESS.json`, run the step's exact `"exit_gate_cmd"` and confirm exit code `0`. If blocked, set `"status": "blocked"` and write a concise note in `"notes"`.

---

## 3. Hardware & Precision Invariants (CRITICAL)

This codebase targets **two distinct GPU architectures** and MUST auto-detect them via `src/hardware.py`:

| Profile | Hardware | Precision (`compute_dtype`) | Attention Backend | Default Mode |
| :--- | :--- | :--- | :--- | :--- |
| **`LAPTOP_RTX4070_8GB`** | Ryzen AI 9 HX 370 (12c, 64 GB RAM) + RTX 4070 Mobile (8 GB VRAM, SM 8.9) | `torch.bfloat16` (`bf16=True, fp16=False`) + 4-bit NF4 double quant | `sdpa` (`eager` for `M3`) | `--mode smoke` (`_standard`: 400/200/100, 50 test) & `--mode medium` (`_medium`: 6,000/3,000/1,500, 250 test, 2 epochs) |
| **`WORKSTATION_3xV100_32GB`** | AMD Threadripper (32c, 128 GB RAM) + 3× NVIDIA V100 (32 GB VRAM each, SM 7.0) | **`torch.float16` (`fp16=True, bf16=False`)** — **V100 DOES NOT SUPPORT `bf16` OR FlashAttention-2!** | `eager` / `sdpa` (NEVER `flash_attention_2`) | `--mode full` (`_large`: 30k/15k/7.5k, 1,012 test, parallel `CUDA_VISIBLE_DEVICES=0,1,2`) |

**Hard Rules:**
- **NEVER hardcode `bf16=True` or `flash_attention_2`.** Always query `get_hardware_profile()` from `src/hardware.py`.
- **V100 Gemma 4 Stability Guard:** When running Gemma 4 (`M3`) under `float16` on SM 7.0 (V100), upcast RMSNorm / LayerNorm and `lm_head` / logit softcapping computations to `float32` (or use `bnb_4bit_compute_dtype=torch.float32` if `fp16` overflows) to prevent `NaN` loss.
- **Strict Serialized VRAM Hygiene:** Never hold an MT model, `COMET-22`, `BERTScore`, and an LLM Judge in VRAM simultaneously. Always follow: `Load -> Compute -> Write .jsonl/.json to disk -> flush_vram()`.
- **CLI-First, Notebook-Thin Pattern:** All GPU training, inference, and heavy scoring live in `scripts/run_*.py` (accepting `--mode smoke|medium|full --tier standard|large --gpu <id>`), orchestrated end-to-end with resume support via `scripts/run_all_pipeline.py`. Jupyter notebooks (`notebooks/00..07_*.ipynb`) set `RUN_IN_NOTEBOOK = False` by default and render paired `_standard`, `_medium`, and `_large` sections from `outputs/` in `<30s`.

---

## 4. Scientific & Hyperparameter Fairness Invariants

- **Seeds:** Always call `set_all_seeds(42)` from `src/hardware.py` before data sampling, training, or bootstrap resampling.
- **No "LR Trap":** Every fine-tuning run across `M1/M2/M3`, `L1/L2/L3`, and `D1/D2/D3` MUST use the standardized optimizer schedule: `learning_rate=2e-4` (with `5e-5` for ORPO/DPO preference phase), `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`, `effective_batch_size=32`, `max_grad_norm=1.0`, `lora_alpha = 2 * r`, `max_seq_length=256`.
- **Zero Metric Circularity:** Curate `D3` (7,500 gold pairs) strictly with **`sentence-transformers/LaBSE`** cosine similarity + greedy Type-Token Ratio (TTR) diversity. **NEVER** use `COMET-22`, `COMETKiwi22`, `BERTScore`, or `GEMBA-ESA` to filter training data.
- **Strict Train/Test Disjointness:** Deduplicate normalized source strings so **zero** OPUS in-domain test, FLORES-200 `devtest`, or Challenge Set source segments ever appear in `D1`, `D2`, or `D3`.
- **Architecture Isolation (`src/model_registry.py`):**
  - `M1` (`NLLB-200`, Seq2Seq `M2M100`): `TaskType.SEQ_2_SEQ_LM`, target modules `q_proj, v_proj` (`L1`) or `q_proj, k_proj, v_proj, out_proj, fc1, fc2` (`L2/L3`), explicit `src_lang="bul_Cyrl"`, `tgt_lang="ron_Latn"`.
  - `M2` (`Qwen2.5`) & `M3` (`Gemma-4`): `TaskType.CAUSAL_LM`, target modules `q_proj, v_proj` (`L1`) or `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (`L2/L3`).
  - Support both `--tier standard` (`nllb-600M`, `Qwen2.5-3B-Instruct`, `gemma-4-E4B-it`) and `--tier large` (`nllb-1.3B`, `Qwen2.5-7B-Instruct`, `gemma-4-12B-it`).

---

## 5. Exact WMT26 Evaluation Invariants (`2026.wmt-main.49.pdf`)

1. **Lexical & Neural Metrics (Section 4.2.2, p. 8):**
   - `BLEU` (`tok:13a`, smooth `exp`), `spBLEU` (`tok:flores200`), exact WMT26 `chrF` (`chrF2|nc:6|nw:0|space:no`) **AND** `chrF++` (`nc:6|nw:2`).
   - `BERTScore` (F1, `xlm-roberta-large`, `idf=False`), `COMET-22` (`Unbabel/wmt22-comet-da`), `COMETKiwi22` (`Unbabel/wmt22-cometkiwi-da`).
2. **GEMBA-ESA Two-Stage Judge (Appendix E, pp. 76–79):**
   - **Shared System Prompt:** `"Your task is to identify machine translation errors and assess the quality of the translation."`
   - **Stage 1 (Task 1 Error Spans):** Verbatim Fig. 7 template + Table 63 domain requirement + Table 64 reference label when `-with-ref`. Non-thinking: `temperature=0, max_tokens=512`; Thinking: `temperature=0.6, top_p=0.95, max_tokens=8192`.
   - **Stage 2 (Task 2 Holistic cESA 0–100):** Verbatim Fig. 8 template conditioned on Stage 1 `{error_spans}`. ALWAYS greedy (`temperature=0`), thinking disabled, `max_tokens=64`, JSON `{"score": N}`.
   - **Span Deduplication (Section 4.2, p. 6):** Deduplicate exact `(start, end)` offset matches; keep `major` when severities disagree.
   - **Cross-Task Conversions (Sections 2.2–2.3, p. 4):**
     - `Task 1 -> Task 2`: `max(0.0, 100.0 - 10.0 * n_major - 2.5 * n_minor)` (4:1 ratio; single major error spanning full segment OR empty translation = `0.0`). Report **BOTH** Direct Stage 2 holistic score and Task 1→2 converted score.
     - `Task 1 -> Task 3`: `True` (error-free) iff `len(spans) == 0`.
     - `Task 2 -> Task 3`: `True` iff `score >= threshold` (default `85`, inclusive `>=`).
3. **Meta-Metrics & Significance (Sections 5.1, 6.1, 7.1, App. F.1):**
   - **Task 1 MPP:** `span-mt-metrics-eval` (`measure="MPP", matching="one_to_one", matching_algorithm="greedy", averaging="micro", severity_weights={"minor": 0.25, "major": 1.00}`).
   - **Task 2 Meta:** Equal mean of **Screen-based PDP** (Pairwise Difference Pearson) and **Source-based SPA** (Soft Pairwise Accuracy, 1,000 permutation draws).
   - **Task 3 Meta:** **MCC × 100** + deterministic threshold sweep (`>=`, Figure 4 style).
   - **Significance Clustering:** Paired permutation / Koehn paired bootstrap (10,000 draws, two-sided $p \le 0.05$) with WMT greedy clustering.
4. **Cross-Family Surrogate Gold (Anti-Self-Preference):**
   - Primary Judge: Local `gemma4:12b` (laptop smoke) / `Gemma 4 31B IT` 4-bit (V100 full).
   - Independent Surrogate Gold (200-segment contrastive slice): Reference-based `Qwen3.6-35B-A3B` thinking (local V100) or `Gemini 3.6 Flash` API (with native FLORES human reference). Always disclose clearly as *Cross-Family Surrogate Gold*.

---

## 6. Coding Quality, Environment & Testing Rules

- **Canonical Python Interpreter (Laptop):** Reuse the parent virtualenv `..\.venv\Scripts\python.exe` (`Python 3.11.4`, `torch+cu126`, RTX 4070 CUDA enabled) to save disk space. Always invoke tests and scripts with `..\.venv\Scripts\python.exe -m pytest -q ...` (or the active workstation venv on the 3× V100 server).
- Python 3.11+, full type hints, Google-style docstrings, zero placeholders / zero `TODO` stubs in completed steps.
- Every `src/*.py` module must have a fast CPU-runnable unit test in `tests/` (`pytest -q`).
- All outputs use deterministic schemas: predictions as `.jsonl` (`id, domain, src, hyp, ref, intermediate_state, latency_ms`), evaluations as `.json` + `.csv`.
