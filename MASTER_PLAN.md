# MASTER PLAN: Nature, Nurture, Environment & Harness in Neural Machine Translation

> **Language Pair:** Bulgarian (`bul_Cyrl`) → Romanian (`ron_Latn`) — Cross-Trunk (South Slavic → Eastern Romance) & Cross-Script (Cyrillic → Latin), Zero English Pivot  
> **Evaluation Ground Truth:** Verbatim WMT26 Shared Task Protocol ([2026.wmt-main.49.pdf](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/2026.wmt-main.49.pdf), Lavie et al., Oct 2026)  
> **Execution Mode:** 31 Atomic Baby Steps (`B0.1`–`B3.4`) engineered for **4-day delivery** across **Antigravity in Cursor** (primary) and **Cursor Built-in Agent** (parallel / fallback)  
> **Dual-Hardware Targets:** Laptop **RTX 4070 Mobile (8 GB, `bf16`)** for fast smoke-testing → Workstation **3 × V100 (32 GB each, `fp16` only) + Threadripper 32-core / 128 GB RAM** for 3× parallel full-scale training & Gemma 4 31B evaluation

---

## 1. Executive Summary & Scientific Thesis

This study converts a classroom debate on what drives modern LLM/MT performance leaps into a reproducible, statistically rigorous **4-Factor Ablation and Variance Attribution Study** directly satisfying—and dramatically exceeding—the course assignment:

| Factor | Psychological Analogy | Machine Translation Variable | Levels Tested |
| :--- | :--- | :--- | :--- |
| **Factor G (`M`)** | **Genetics (Nature)** | Model Architecture, Inductive Bias & Pre-trained Priors | **`M1`**: Seq2Seq Encoder-Decoder (`NLLB-200`) · **`M2`**: General Decoder-Only LLM (`Qwen2.5`) · **`M3`**: 2026 Compact Multilingual LLM (`Gemma 4`) |
| **Factor L (`L`)** | **Learning Recipe (Nurture)** | Plasticity, Curriculum, Intermediate State & Preference Alignment | **`L0`**: Zero-shot · **`L1`**: Restricted Attn-only LoRA (`r=4`) · **`L2`**: Full-module QLoRA (`r=16`) + 2-Stage Competence Curriculum · **`L3`**: Morpho-Syntactic Intermediate State SFT + ORPO/DPO Alignment |
| **Factor E (`D`)** | **Environment (Stimulus)** | Data Volume vs. Curation Quality | **`D1`**: 30,000 raw noisy OPUS pairs · **`D2`**: 15,000 heuristically cleaned OPUS + Europarl/Tatoeba/ParaCrawl pairs · **`D3`**: 7,500 high-density gold pairs (`LaBSE` alignment + greedy TTR diversity) |
| **Factor H (`H`)** | **Harness & Agency (Tools)** | Test-Time Compute & Orchestration | **`H0`**: Single-pass greedy decoding · **`H1`**: 2-Pass WMT26-inspired Self-Refinement Harness (Draft → Omission/Cyrillic-Leak/Agreement Audit → Refined Output) |

### Direct Alignment to the Professor's Requirements
1. **Incremental Pipeline & Intermediate Input-Output State:** Explicitly proven in **Notebook 03 (`L0 → L1 → L2 → L3 → L3+Harness`)** holding both base model (`M2`) and dataset (`D2`) 100% constant, and validated on **FECE** (WMT26's fine-grained error-correction challenge set).
2. **No Trivial Hyperparameter Tricks ("The LR Trap"):** Every run locks `learning_rate=2e-4` (`5e-5` for ORPO/DPO), cosine schedule with `warmup_ratio=0.05`, `effective_batch_size=32`, `max_grad_norm=1.0`, `lora_alpha=2*r`, and `seed=42`.
3. **Evaluation & Out-of-Domain Qualitative Proof:** Evaluates every model on **In-Domain OPUS (500)**, **Out-of-Domain Gold FLORES-200 `devtest` (`bul_Cyrl → ron_Latn`, 1,012)**, **All 5 WMT26 Task 4 Challenge Sets (~300 items)**, **Cross-Family Surrogate Gold Meta-Evaluation (200 contrastive OOD segments)**, and **15–20 curated qualitative error-span case studies** showing concrete cases where `BLEU` disagrees with WMT26 `cESA`.

---

## 2. Coding Agent & Model Selection Strategy (Cursor + Antigravity)

Both **Gemini 4 Neon** and **Gemini 4 Hydrogen** outperform **Grok 4.7** on late-2026 coding agent and reasoning benchmarks (1M context vs. 500K; higher strict-verifier accuracy and lower debugging loops). We drop Gemini Code Assist and pair **Antigravity in Cursor** + **Cursor Built-in Agent** over a shared workspace contract:

| Role / Track | Recommended Model | Default Agent | Responsibilities |
| :--- | :--- | :--- | :--- |
| **Track A — Core ML, WMT26 Math & Rigor** | **Gemini 4 Neon** (High thinking) | **Antigravity in Cursor** (primary builder) | `wmt26_eval.py`, `wmt26_judge.py`, `wmt26_meta.py`, `model_registry.py`, `training_recipes.py`, `stats_attribution.py`, GPU CLI execution, CUDA/V100 debugging, final report synthesis. |
| **Track B — Scaffolding, Data, Plotting & Notebooks** | **Gemini 4 Hydrogen** (Medium/High thinking) | **Antigravity** (when solo) or **Cursor Built-in Agent** (in parallel / budget fallback) | `hardware.py`, `data_pipeline.py`, `challenge_sets.py`, `plotting.py`, CLI runner scaffolds, unit tests, Jupyter notebooks `01`–`07`. |

### How Parallel Execution & Seamless Fallback Work
1. **Single Source of Truth:** `AGENTS.md` is auto-loaded by both Antigravity (via `.agents/rules/mt-study.md`) and Cursor Agent (via `.cursor/rules/mt-study.mdc`).
2. **Shared State Machine (`PROGRESS.json`):** Every baby step declares `depends_on`, `files_owned`, `gpu_required`, and `exit_gate_cmd`.
3. **Zero Merge Conflicts:** Any two steps without an ancestor/descendant dependency in `PROGRESS.json` have **strictly disjoint `files_owned`**.
4. **How to Hand Off to Cursor Agent at Any Moment:** Simply open Cursor's built-in Agent chat, select **Gemini 4 Hydrogen** (or **Neon**), and paste:
   > `Read AGENTS.md and PROGRESS.json, claim baby step <STEP_ID>, and execute the prompt in docs/prompts/<phase_file>.md for <STEP_ID>. Run its exit gate and update PROGRESS.json.`

---

## 3. Dual-Hardware Architecture (4-Day Deadline Strategy)

We decouple **heavy compute** (`scripts/run_*.py`) from **presentation/analysis** (`notebooks/00..07_*.ipynb`):

| Target | Auto-Detected Profile | Precision & Attention | Role |
| :--- | :--- | :--- | :--- |
| **Laptop** (Ryzen AI 9 HX 370 · 64 GB RAM · **RTX 4070 8 GB**) | `LAPTOP_RTX4070_8GB` | `bfloat16` + 4-bit NF4 (`sdpa`) | Fast code dev & end-to-end `--mode smoke` validation (200 train rows, 50 test rows, 10 steps — runs in 1–3 min per experiment). |
| **Workstation** (Threadripper 32c · 128 GB RAM · **3 × V100 32 GB**) | `WORKSTATION_3xV100_32GB` | **`float16` ONLY** (`bf16=False`, `eager`/`sdpa` — **NO FlashAttention-2**, plus float32 RMSNorm/logit-softcap guard for Gemma 4) | Full-scale `--mode full` training & **Gemma 4 31B IT (4-bit)** + **Qwen 3.6 35B-A3B** judging, running **3 CLI runners in parallel** on `CUDA_VISIBLE_DEVICES=0,1,2`! |

### Dual-Tier Model Registry (`src/model_registry.py`)

| Slot | Role | `--tier standard` (Default — 4070 Smoke & Fast V100) | `--tier large` (V100 32 GB Scale-Up Option) |
| :--- | :--- | :--- | :--- |
| **`M1`** | Legacy Seq2Seq Encoder-Decoder | `facebook/nllb-200-distilled-600M` | `facebook/nllb-200-distilled-1.3B` |
| **`M2`** | General-Purpose Decoder LLM | `Qwen/Qwen2.5-3B-Instruct` | `Qwen/Qwen2.5-7B-Instruct` |
| **`M3`** | 2026 Compact Multilingual LLM | `google/gemma-4-E4B-it` | `google/gemma-4-12B-it` |

> **HuggingFace Setup Note:** `google/gemma-4-*` models are gated; export `HF_TOKEN` after accepting the license on HuggingFace before running `M3`.

---

## 4. Exact WMT26 Evaluation Specification (`2026.wmt-main.49.pdf`)

1. **Cross-Family Automated Metrics (`src/wmt26_eval.py`):**
   - Lexical (`sacrebleu`): `BLEU` (`tok:13a`, smooth `exp`), `spBLEU` (`tok:flores200`), exact WMT26 `chrF` (`chrF2|nc:6|nw:0|space:no`), and `chrF++` (`nc:6|nw:2`).
   - Neural Encoders (serialized 1-by-1 with `flush_vram()`): `BERTScore` (F1, `xlm-roberta-large`, `idf=False`), `COMET-22` (`Unbabel/wmt22-comet-da`), `COMETKiwi22` (`Unbabel/wmt22-cometkiwi-da`).
2. **Two-Stage `GEMBA-ESA` LLM-as-a-Judge (`src/wmt26_judge.py`):**
   - Verbatim Appendix E prompts (System prompt p. 76, Stage 1 Fig. 7, Stage 2 Fig. 8, Table 63 domain requirements, Table 64 reference provenance headers).
   - **Primary Evaluator:** Local **`gemma4:12b`** (laptop smoke via Ollama) → **`Gemma 4 31B IT` (4-bit AWQ/Q4_K_M)** on a 32 GB V100 (exact WMT26 open-weight star evaluator!).
   - **Span Deduplication (Section 4.2):** Remove duplicate `(start, end)` spans keeping `major` on severity conflict.
   - **Cross-Task Outputs (Sections 2.2–2.3):** Report **Direct Stage 2 cESA (0–100)**, **Task 1→2 Converted Score** (`clamp(100 - 10*Major - 2.5*Minor, 0, 100)`, whole-segment major/empty = `0`), **Task 1→3 Error-Free** (`n_spans == 0`), and **Task 2→3 Error-Free** (`score >= 85`).
3. **Cross-Family Surrogate Gold Meta-Evaluation (`src/wmt26_meta.py` & `B2.10`):**
   - On a 200-segment contrastive OOD slice (3 systems per screen, mimicking Pearmut cESA screens), generate **reference-based Surrogate Gold** annotations using an **independent non-Gemma model family** (**`Qwen3.6-35B-A3B` thinking mode** locally on V100, or **`Gemini 3.6 Flash` API** with native FLORES-200 Romanian reference).
   - Compute authentic WMT26 meta-metrics:
     - **Task 1:** `span-mt-metrics-eval` **MPP F1** (`one_to_one`, `greedy`, `micro`, `severity_weights={"minor": 0.25, "major": 1.00}`).
     - **Task 2:** Arithmetic mean of **Screen-based PDP** and **Source-based SPA** (1,000 permutation draws).
     - **Task 3:** **MCC × 100** + deterministic inclusive `>=` threshold sweep (replicating WMT26 Figure 4).
   - **Significance Testing:** Paired permutation / Koehn bootstrap (10,000 draws, two-sided $p \le 0.05$) with WMT greedy clustering (`Cluster 1, 2, ...`).
4. **All 5 WMT26 Task 4 Challenge Sets (`src/challenge_sets.py`, ~300 items total):**
   - `QEbreak` (60 items: base/omission/addition triples, verbosity ladder, numeric contradictions).
   - `GAMBIT+` (60 items: Bulgarian occupational prompts → matched Romanian masculine/feminine targets).
   - `LIGATUR` (60 items: Cyrillic-to-Latin homoglyph leaks & zero-width/invisible Unicode perturbations).
   - `FECE` (60 items: error-fixing edit vs. superficially polished error-preserving edit — directly tests `L3` & Self-Refinement).
   - `AGGREE` (60 items: mined automatically from our FLORES-200 predictions where `BLEU` and `cESA` maximally disagree — zero extra inference!).

---

## 5. Repository Layout

```text
personal project/
├── MASTER_PLAN.md                 # This document
├── AGENTS.md                      # Shared governance (Antigravity + Cursor Agent)
├── PROGRESS.json                  # 31-step DAG & parallel claim tracker
├── .cursor/rules/mt-study.mdc     # Cursor built-in agent rule pointer
├── .agents/rules/mt-study.md      # Antigravity rule pointer
├── docs/prompts/
│   ├── phase_0_engine.md          # Prompts B0.1 - B0.8
│   ├── phase_1_single_factors.md  # Prompts B1.1 - B1.9
│   ├── phase_2_interactions.md    # Prompts B2.1 - B2.10
│   └── phase_3_synthesis.md       # Prompts B3.1 - B3.4
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── hardware.py                # Dual-profile auto-detect (4070 bf16 / V100 fp16), GPU lock, VRAM flush
│   ├── data_pipeline.py           # OPUS + Europarl/Tatoeba/ParaCrawl D1/D2/D3 (LaBSE+TTR) + FLORES-200
│   ├── challenge_sets.py          # All 5 WMT26 Task 4 challenge sets
│   ├── wmt26_eval.py              # SacreBLEU + serialized BERTScore, COMET-22, COMETKiwi22
│   ├── wmt26_judge.py             # Verbatim WMT26 Appendix E GEMBA-ESA two-stage judge
│   ├── wmt26_meta.py              # MPP, Screen-PDP, Source-SPA, MCC, Fig. 4 sweep, PERM-INPUTS, compare-mt
│   ├── model_registry.py          # Standard/Large tiers, Seq2Seq vs Causal specs, V100 fp16 norm guard
│   ├── training_recipes.py        # L0, L1, L2 curriculum, L3 intermediate-state + ORPO/DPO, 2-pass Harness
│   ├── plotting.py                # Publication-grade Plotly & Seaborn WMT26 figures
│   └── stats_attribution.py       # Multi-way OLS ANOVA (eta_p^2), Shapley/Owen values, AGGREE miner
├── scripts/
│   ├── run_phase0_data.py
│   ├── run_exp1_genetics.py
│   ├── run_exp2_learning.py
│   ├── run_exp3_data.py
│   ├── run_exp4_m_x_l.py
│   ├── run_exp5_m_x_d.py
│   ├── run_exp6_l_x_d.py
│   ├── run_surrogate_meta_eval.py
│   └── run_exp7_grand_and_edge.py
├── tests/                         # Fast CPU unit tests for every src/ module
├── data/                          # Cached parquet datasets & challenge sets
├── outputs/
│   ├── checkpoints/               # Saved LoRA adapters (reused across Phases 1-3)
│   ├── predictions/               # Standardized .jsonl translation outputs
│   ├── evaluations/               # Standardized .json/.csv WMT26 metric tables
│   └── figures/                   # Exported PNG/HTML publication charts
├── notebooks/
│   ├── 00_Setup_Data_and_WMT26_Evaluator.ipynb
│   ├── 01_Exp3_Environment_Data_Quality_vs_Size.ipynb
│   ├── 02_Exp1_Genetics_Model_Architectures.ipynb
│   ├── 03_Exp2_Learning_Recipes_and_Pipelines.ipynb
│   ├── 04_Exp5_Interaction_Genetics_x_Data.ipynb
│   ├── 05_Exp6_Interaction_Learning_x_Data.ipynb
│   ├── 06_Exp4_Interaction_Genetics_x_Learning.ipynb
│   └── 07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb
├── FINAL_CONCLUSIONS_AND_REPORT.md
├── prompt.md                      # Archived original Argon draft (read-only)
└── 2026.wmt-main.49.pdf           # Reference WMT26 paper (read-only)
```

---

## 6. Master 31-Step Baby-Steps Index (4-Day Schedule)

### Day 1 — Phase 0: Core Engine & WMT26 Harness (`docs/prompts/phase_0_engine.md`)
| Step | Track | Model | GPU | Depends On | Deliverable | Exit Gate |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **`B0.1`** | B | Hydrogen | No | — | `requirements.txt`, `src/hardware.py`, `tests/test_hardware.py` | `pytest -q tests/test_hardware.py` |
| **`B0.2`** | B | Hydrogen | No | `B0.1` | `src/data_pipeline.py`, `tests/test_data_pipeline.py` | `pytest -q tests/test_data_pipeline.py` |
| **`B0.3`** | A | Neon | No | `B0.1` | `src/wmt26_eval.py`, `tests/test_wmt26_eval.py` | `pytest -q tests/test_wmt26_eval.py` |
| **`B0.4`** | A | Neon | No | `B0.3` | `src/wmt26_judge.py`, `tests/test_wmt26_judge.py` | `pytest -q tests/test_wmt26_judge.py` |
| **`B0.5`** | A | Neon | No | `B0.4` | `src/wmt26_meta.py`, `tests/test_wmt26_meta.py` | `pytest -q tests/test_wmt26_meta.py` |
| **`B0.6`** | B | Hydrogen | No | `B0.2` | `src/challenge_sets.py`, `src/plotting.py`, `tests/test_challenge_sets.py` | `pytest -q tests/test_challenge_sets.py` |
| **`B0.7`** | A | Neon | No | `B0.1, B0.5` | `src/model_registry.py`, `src/training_recipes.py`, `tests/test_training_recipes.py` | `pytest -q tests/test_training_recipes.py` |
| **`B0.8`** | A | Neon | **Yes** | `B0.2, B0.5, B0.6, B0.7` | `scripts/run_phase0_data.py`, `notebooks/00_Setup_Data_and_WMT26_Evaluator.ipynb` | `python scripts/run_phase0_data.py --mode smoke` |

### Day 2 — Phase 1: Single-Factor Isolation (`docs/prompts/phase_1_single_factors.md`)
| Step | Track | Model | GPU | Depends On | Deliverable |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`B1.1` / `B1.2` / `B1.3`** | B / A / B | Hyd / Neon / Hyd | No / **Yes** / No | `B0.8` → `B1.1` → `B1.2` | Exp 3 (`D1/D2/D3` on `M2, L1`): CLI → Run (`--gpu 0`) → `Notebook 01` |
| **`B1.4` / `B1.5` / `B1.6`** | B / A / B | Hyd / Neon / Hyd | No / **Yes** / No | `B0.8` → `B1.4` → `B1.5` | Exp 1 (`M1/M2/M3` on `D2, L1`): CLI → Run (`--gpu 1`) → `Notebook 02` |
| **`B1.7` / `B1.8` / `B1.9`** | A / A / B | Neon / Neon / Hyd | No / **Yes** / No | `B0.8` → `B1.7` → `B1.8` | Exp 2 (`L0→L3+H` on `M2, D2`): CLI → Run (`--gpu 2`) → `Notebook 03` |

### Day 3 — Phase 2: Pairwise Interactions & Surrogate Gold (`docs/prompts/phase_2_interactions.md`)
| Step | Track | Model | GPU | Depends On | Deliverable |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`B2.1` / `B2.2` / `B2.3`** | B / A / B | Hyd / Neon / Hyd | No / **Yes** / No | `B1.2, B1.5` → `B2.1` → `B2.2` | Exp 5 (1+3: `M × D`): CLI → Run (`--gpu 0`) → `Notebook 04` |
| **`B2.4` / `B2.5` / `B2.6`** | B / A / B | Hyd / Neon / Hyd | No / **Yes** / No | `B1.2, B1.8` → `B2.4` → `B2.5` | Exp 6 (2+3: `L × D`): CLI → Run (`--gpu 1`) → `Notebook 05` |
| **`B2.7` / `B2.8` / `B2.9`** | A / A / B | Neon / Neon / Hyd | No / **Yes** / No | `B1.5, B1.8` → `B2.7` → `B2.8` | Exp 4 (1+2: `M × L` on `D3`): CLI → Run (`--gpu 2`) → `Notebook 06` |
| **`B2.10`** | A | Neon | **Yes** | `B2.2, B2.5, B2.8` | `scripts/run_surrogate_meta_eval.py` (Cross-Family `Qwen3.6` / `Gemini 3.6 Flash` Surrogate Gold → MPP, PDP, SPA, MCC, Fig. 4) |

### Day 4 — Phase 3: Grand Synthesis, ANOVA/Shapley & Report (`docs/prompts/phase_3_synthesis.md`)
| Step | Track | Model | GPU | Depends On | Deliverable |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`B3.1`** | A | Neon | No | `B0.5, B2.10` | `src/stats_attribution.py` + `tests/test_stats_attribution.py` (OLS ANOVA $\eta_p^2$, Shapley/Owen, WMT26 clustering, `AGGREE`) |
| **`B3.2`** | A | Neon | **Yes** | `B2.8, B3.1` | `scripts/run_exp7_grand_and_edge.py` (`M3+L3+D3+Harness` + 4-bit CPU vs. GPU edge benchmark) |
| **`B3.3`** | B | Hydrogen | No | `B3.2` | `notebooks/07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb` |
| **`B3.4`** | A | Neon | No | `B3.3` | `FINAL_CONCLUSIONS_AND_REPORT.md` (Executive defense report & classroom debate rebuttal) |
