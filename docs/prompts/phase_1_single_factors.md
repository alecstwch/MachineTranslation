# Phase 1 Baby-Step Prompts: Single-Factor Isolation (`B1.1`–`B1.9`)

> **4-Day Workstation Parallelism Tip:** Once `B1.1`, `B1.4`, and `B1.7` are authored (which can be done in parallel by Cursor Agent + Antigravity!), launch all three full-scale Phase 1 experiments **simultaneously on your 3× V100 workstation**:
> ```bash
> CUDA_VISIBLE_DEVICES=0 python scripts/run_exp3_data.py     --mode full --tier standard --gpu 0 &
> CUDA_VISIBLE_DEVICES=1 python scripts/run_exp1_genetics.py --mode full --tier standard --gpu 1 &
> CUDA_VISIBLE_DEVICES=2 python scripts/run_exp2_learning.py --mode full --tier standard --gpu 2 &
> ```
> On your RTX 4070 laptop, validate every script first with `--mode smoke --gpu 0` (1–3 mins each)!

---

## Step `B1.1` — Exp 3 CLI Runner (Environment: `D1` vs `D2` vs `D3` on Fixed `M2, L1`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B0.8`
- **Files Owned:** `scripts/run_exp3_data.py`
- **Exit Gate:** `python scripts/run_exp3_data.py --help`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.1.

Create `scripts/run_exp3_data.py` testing **Factor 3 (Environment: Data Volume vs. Data Curation Quality)** while holding Model (`M2`) and Recipe (`L1`) strictly constant:
- Systems: `M2_L1_D1` (30k raw noisy OPUS), `M2_L1_D2` (15k cleaned OPUS+Europarl/Tatoeba), `M2_L1_D3` (7.5k LaBSE+TTR gold).
- CLI args: `--mode smoke|full`, `--tier standard|large`, `--gpu 0`, `--judge-backend ollama|api|none`, `--judge-limit 300`, `--force`.
- Workflow inside `gpu_lock(args.gpu)`:
  1. Train/reuse `M2_L1_D1`, `M2_L1_D2`, `M2_L1_D3` adapters under `outputs/checkpoints/{tier}/{sys_id}/` (saving training loss curves).
  2. Generate predictions on (a) OPUS In-Domain Test, (b) FLORES-200 OOD Test, and (c) Challenge Sets (`QEbreak`, `GAMBIT+`, `LIGATUR`, `FECE`) under `outputs/predictions/exp3_data/`.
  3. Score all 3 systems using `src/wmt26_eval.py` (`BLEU`, `spBLEU`, `chrF`, `chrF++`, `BERTScore`, `COMET-22`, `COMETKiwi22`), `src/wmt26_judge.py` (Task 1 error spans + Table 6 span stats, Direct Task 2 cESA, Task 1->2 converted score, Task 3 error-free %), and `src/wmt26_meta.py` (Koehn Paired Bootstrap resampling `p`-values & 95% CIs for `D1 vs D2`, `D2 vs D3`, `D1 vs D3`, plus WMT greedy clustering).
  4. Write unified `outputs/evaluations/exp3_data_results.json`.

Run `python scripts/run_exp3_data.py --help` and mark B1.1 `done` in `PROGRESS.json`.
```

---

## Step `B1.2` — Execute Exp 3 (`smoke` on 4070 / `full` on V100 GPU 0)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B1.1`
- **Files Owned:** `outputs/evaluations/exp3_data_results.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp3_data_results.json')); assert len(d['systems'])>=3"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.2.

Execute `scripts/run_exp3_data.py` on the currently active hardware profile (`--mode smoke` on RTX 4070 laptop for fast verification, or `--mode full --gpu 0` on V100 workstation).
Verify:
- Zero NaN losses, zero VRAM OOMs, valid checkpoints in `outputs/checkpoints/`, valid `.jsonl` predictions, and complete `outputs/evaluations/exp3_data_results.json` with all 3 systems (`M2_L1_D1`, `M2_L1_D2`, `M2_L1_D3`) and bootstrap CIs.
- Fix any runtime bug in `scripts/run_exp3_data.py` only if needed, re-run exit gate, and mark B1.2 `done` in `PROGRESS.json`.
```

---

## Step `B1.3` — Notebook 01: Environment (Data Quality vs. Size)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B1.2`
- **Files Owned:** `notebooks/01_Exp3_Environment_Data_Quality_vs_Size.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/01_Exp3_Environment_Data_Quality_vs_Size.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.3.

Create `notebooks/01_Exp3_Environment_Data_Quality_vs_Size.ipynb` (`RUN_IN_NOTEBOOK = False` loading `outputs/evaluations/exp3_data_results.json` and `outputs/predictions/exp3_data/*.jsonl`).

Required Sections & Visuals:
1. **Scientific Framing:** The "Environmental Conditioning" hypothesis (Skinnerian volume vs. signal density) and why noisy OPUS volume creates translationese.
2. **Master Metrics Table:** In-Domain OPUS vs. OOD FLORES-200 across `BLEU`, `spBLEU`, `chrF`, `COMET-22`, `COMETKiwi22`, WMT26 Task 1 Major/Minor error counts, Direct Task 2 `cESA`, Task 1->2 converted score, Task 3 `% error-free`, and Koehn Bootstrap `p`-values.
3. **Plot 1 ("The Volume Illusion"):** Dual-axis chart via `src/plotting.py` comparing Dataset Size (`30k -> 15k -> 7.5k`) against In-Domain BLEU vs. OOD `COMET-22` & `cESA`.
4. **Plot 2 (WMT26 Task 1 Error Anatomy):** Stacked Major/Minor errors per sentence & mean span length across `D1, D2, D3`.
5. **Qualitative OOD Table:** 5 concrete Bulgarian->Romanian FLORES-200 examples contrasting `D1` hallucinations/omissions vs. `D3` fidelity with highlighted error spans.
6. Concise takeaway box directly answering the professor's "data size" claim.

Execute the notebook via `nbconvert` to verify zero errors and mark B1.3 `done` in `PROGRESS.json`.
```

---

## Step `B1.4` — Exp 1 CLI Runner (Genetics: `M1` vs `M2` vs `M3` on Fixed `D2, L1`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B0.8`
- **Files Owned:** `scripts/run_exp1_genetics.py`
- **Exit Gate:** `python scripts/run_exp1_genetics.py --help`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.4.

Create `scripts/run_exp1_genetics.py` testing **Factor 1 (Genetics: Model Architecture & Inductive Bias)** holding Dataset (`D2`) and Learning Recipe (`L1`) strictly constant:
- Systems: `M1_L1_D2` (`NLLB-200`), `M2_L1_D2` (`Qwen2.5` — reuses checkpoint from Exp 3 if already trained!), `M3_L1_D2` (`Gemma 4`).
- Supports `--mode smoke|full`, `--tier standard|large`, `--gpu 1`, `--judge-backend ollama|api|none`, `--judge-limit 300`, `--force`.
- Logs `inspect_model_anatomy(...)` for `M1, M2, M3` (params, attention type, vocab size, BG/RO tokenizer fertility).
- Evaluates on FLORES-200 OOD + Challenge Sets, computing WMT26 metrics, `compare-mt` word-frequency bucket F1 (`OOV, 1-4, 5-19, 20-99, 100+`), WMT26 Figure 3 source-length quartile scores (`Q1..Q4`), and Koehn Paired Bootstrap + greedy clusters.
- Exports `outputs/evaluations/exp1_genetics_results.json`.

Run `python scripts/run_exp1_genetics.py --help` and mark B1.4 `done` in `PROGRESS.json`.
```

---

## Step `B1.5` — Execute Exp 1 (`smoke` on 4070 / `full` on V100 GPU 1)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B1.4`
- **Files Owned:** `outputs/evaluations/exp1_genetics_results.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp1_genetics_results.json')); assert len(d['systems'])>=3"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.5.

Execute `scripts/run_exp1_genetics.py` (`--mode smoke` on RTX 4070 laptop, or `--mode full --gpu 1` on V100 workstation).
Verify that `M1` (Seq2Seq NLLB), `M2` (Qwen2.5, reused if present), and `M3` (Gemma 4 with V100 `fp16` norm guard if on V100) train and score cleanly with zero `NaN`s, writing `outputs/evaluations/exp1_genetics_results.json`. Run exit gate and mark B1.5 `done` in `PROGRESS.json`.
```

---

## Step `B1.6` — Notebook 02: Genetics (Model Architectures & Inductive Bias)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B1.5`
- **Files Owned:** `notebooks/02_Exp1_Genetics_Model_Architectures.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/02_Exp1_Genetics_Model_Architectures.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.6.

Create `notebooks/02_Exp1_Genetics_Model_Architectures.ipynb` (`RUN_IN_NOTEBOOK = False` loading `outputs/evaluations/exp1_genetics_results.json`).

Required Sections & Visuals:
1. **Architectural Anatomy Table:** Total/trainable params, hidden dim, layers, attention type, vocab size, and Bulgarian/Romanian Tokenizer Fertility across `M1, M2, M3`.
2. **OOD & Challenge Set Comparison Table:** Full WMT26 metrics + Bootstrap significance clusters.
3. **Plot 1 (`compare-mt` Rare-Word & OOV F1):** Grouped bar/line chart across frequency buckets (`OOV, 1-4, 5-19, 20-99, 100+`).
4. **Plot 2 (WMT26 Figure 3 Style — Source Length Quartiles):** Median & IQR quality across `Q1, Q2, Q3, Q4` showing long-sentence degradation differences between Seq2Seq `M1` and modern decoder architectures `M2/M3`.
5. **Qualitative Side-by-Side Table:** 5 long/idiomatic FLORES-200 `Q4` sentences comparing `M1`, `M2`, and `M3`.

Execute via `nbconvert` and mark B1.6 `done` in `PROGRESS.json`.
```

---

## Step `B1.7` — Exp 2 CLI Runner (Learning Recipes: `L0 → L1 → L2 → L3 → L3+H` on Fixed `M2, D2`)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B0.8`
- **Files Owned:** `scripts/run_exp2_learning.py`
- **Exit Gate:** `python scripts/run_exp2_learning.py --help`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.7.

Create `scripts/run_exp2_learning.py` — the centerpiece rebuttal holding **Model (`M2`) AND Dataset (`D2`) 100% constant** while upgrading the learning pipeline incrementally:
- Systems: `M2_L0_D2` (Zero-shot), `M2_L1_D2` (Restricted Attn-only LoRA — reused from Exp 3!), `M2_L2_D2` (Full-module QLoRA + 2-Stage Competence Curriculum), `M2_L3_D2` (Intermediate Morpho-Syntactic State SFT + ORPO Preference Alignment), `M2_L3_D2_H1` (`L3` + 2-Pass Self-Refinement Harness).
- CLI args: `--mode smoke|full`, `--tier standard|large`, `--gpu 2`, `--judge-backend ollama|api|none`, `--judge-limit 300`, `--force`.
- Logs loss dynamics, ORPO reward margin (`log_odds_ratio`), full WMT26 scores on FLORES-200 + all Challenge Sets (especially **`FECE`** error-correction accuracy and **`QEbreak`** omission rate!), and sequential pairwise Bootstrap CIs (`L0->L1`, `L1->L2`, `L2->L3`, `L3->L3+H1`).
- Exports `outputs/evaluations/exp2_learning_results.json`.

Run `python scripts/run_exp2_learning.py --help` and mark B1.7 `done` in `PROGRESS.json`.
```

---

## Step `B1.8` — Execute Exp 2 (`smoke` on 4070 / `full` on V100 GPU 2)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B1.7`
- **Files Owned:** `outputs/evaluations/exp2_learning_results.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp2_learning_results.json')); assert len(d['systems'])>=5"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.8.

Execute `scripts/run_exp2_learning.py` (`--mode smoke` on RTX 4070 laptop, or `--mode full --gpu 2` on V100 workstation).
Verify all 5 incremental systems (`L0`, `L1`, `L2`, `L3`, `L3+H1`) produce clean predictions, intermediate bridge states, and WMT26 evaluation metrics in `outputs/evaluations/exp2_learning_results.json`. Run exit gate and mark B1.8 `done` in `PROGRESS.json`.
```

---

## Step `B1.9` — Notebook 03: Learning Recipes, Intermediate States & Harness
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B1.8`
- **Files Owned:** `notebooks/03_Exp2_Learning_Recipes_and_Pipelines.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/03_Exp2_Learning_Recipes_and_Pipelines.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B1.9.

Create `notebooks/03_Exp2_Learning_Recipes_and_Pipelines.ipynb` (`RUN_IN_NOTEBOOK = False` loading `outputs/evaluations/exp2_learning_results.json` and prediction logs).

Required Sections & Visuals:
1. **Thesis Explanation:** Why zero extra data + identical base weights still yield dramatic gains via plasticity (`L2`), intermediate state conditioning (`L3` Phase A), preference alignment (`L3` Phase B ORPO), and test-time self-refinement (`H1`).
2. **Plot 1 ("Incremental Pipeline Waterfall"):** Step-by-step deltas (`L0 -> L1 -> L2 -> L3 -> L3+H1`) on `COMET-22`, Direct `cESA`, and Task 3 `% Error-Free` with 95% Bootstrap CIs.
3. **Plot 2 (Challenge Set Proof — `QEbreak`, `GAMBIT+`, `LIGATUR`, `FECE`):** Show how `L3` and `H1` eliminate omissions, Cyrillic leaks, and genuinely fix errors (`FECE`) rather than superficial polishing.
4. **Qualitative Trace Table:** Track the exact same 5 difficult OOD sentences across `L0 -> L1 -> L2 -> L3 (showing [Bridge]) -> L3+H1 (showing Draft -> Refined)`.

Execute via `nbconvert` and mark B1.9 `done` in `PROGRESS.json`.
```
