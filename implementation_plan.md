# Implementation Plan: Baby-Steps Master Plan & Dual-Agent Workspace Architecture (Finalized)

## Goal Description

Transform the initial Argon draft ([prompt.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/prompt.md)) into a rigorous, 4-day-executable **Baby-Steps Master Plan** grounded verbatim in the WMT26 reference paper ([2026.wmt-main.49.pdf](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/2026.wmt-main.49.pdf) — Lavie et al., Oct 2026), engineered for **Antigravity-primary execution** with **zero-friction parallelization or fallback to Cursor's built-in agent** via shared governance files (`AGENTS.md`, `PROGRESS.json`, `.cursor/rules/`, `.agents/rules/`).

All 9 architectural decisions from our `/grill-me` alignment are locked below. Once you click **Proceed**, I will:
1. Generate and validate the complete **Master Plan & Dual-Agent Coordination Kit** (leaving `prompt.md` untouched as your archive).
2. Immediately begin executing **Phase 0** baby steps right here in Antigravity, keeping `PROGRESS.json` updated after every step so Cursor's built-in agent can join in parallel or take over seamlessly at any step boundary.

---

## Locked Design Decisions

| Decision Axis | Locked Choice | Why It Matters |
| :--- | :--- | :--- |
| **1. Timeline & Hardware** | **4-day deadline** · **Dual-Hardware Auto-Detection + CLI Runners**: Laptop **RTX 4070 8GB** (`bf16`, 4-bit NF4, `--mode smoke` on 200 rows) + Workstation **3 × V100 32GB** (`fp16` ONLY, 128 GB RAM, 32-core Threadripper, `--mode full`, 3 concurrent workers via `CUDA_VISIBLE_DEVICES=0,1,2`). Notebooks read cached `outputs/` by default (`RUN_IN_NOTEBOOK=False`). | Prevents `bf16` crashes on Volta V100s, enables rapid smoke-testing on laptop, and cuts full-scale wall-clock time by ~3× on the workstation. |
| **2. Coding Models** | **Gemini 4 Neon** (Track A: WMT26 math, `model_registry.py`, `training_recipes.py`, `stats_attribution.py`, debugging) + **Gemini 4 Hydrogen** (Track B: `hardware.py`, `data_pipeline.py`, `plotting.py`, tests, notebook scaffolding). Grok 4.7 replaced; Gemini Code Assist dropped. | Neon (~59 Coding Agent Index, 1M ctx) handles high-rigor logic on first pass; Hydrogen (~52 index, 164 tok/s, half price) accelerates scaffolding & viz. |
| **3. Language Pair & Data (Factor E)** | **Bulgarian (`bul_Cyrl`) → Romanian (`ron_Latn`)** combining **OPUS** (noisy `OpenSubtitles`/`CCMatrix`/`opus100` for `D1` 30k raw) + **cleaner parallel corpora** (`Europarl`/`Tatoeba`/`ParaCrawl`/`NLLB-Seed` mixed into `D2` 15k cleaned) → **`D3` 7.5k Gold** curated via **`sentence-transformers/LaBSE`** + greedy TTR (never `COMETKiwi`). Held-out OPUS In-Domain (500) + **FLORES-200 `devtest`** OOD (1,012). | Meets professor's `bg→ro` OPUS assignment, ensures cross-trunk/cross-script transfer, avoids noisy-only OPUS ceilings, and eliminates metric circularity. |
| **4. Model Trio (Factor G)** | Dual-tier **`src/model_registry.py`**: **`--tier standard`** (default: `M1=facebook/nllb-200-distilled-600M`, `M2=Qwen/Qwen2.5-3B-Instruct`, `M3=google/gemma-4-E4B-it`) + **`--tier large`** (drop-in V100 scale-up: `M1=nllb-200-distilled-1.3B`, `M2=Qwen2.5-7B-Instruct`, `M3=google/gemma-4-12B-it`). Includes V100 `fp16` RMSNorm/logit-softcap float32 guard & clean Seq2Seq vs. Causal LoRA/ORPO abstraction. | Aligns $M_3$ with WMT26's headline Gemma 4 family, works on 8GB laptop smoke tests, and scales up cleanly to 32GB V100s with a single CLI flag. |
| **5. WMT26 Judge (`GEMBA-ESA`)** | **Dual-profile Local Gemma 4 Judge** (`gemma4:12b` via Ollama on laptop smoke → **`Gemma 4 31B IT` 4-bit** via Ollama/vLLM on 32GB V100 — exact WMT26 open-weight star!) + optional **`Gemini 3.6 Flash` API** calibration slice. Verbatim Appendix E prompts (Figs. 7–8, Tables 63–64), exact decoding, Section 4.2 dedup, Direct Task 2 + Task 1→2 (`100 - 10M - 2.5m`) + Task 3 (`>=85`). | Mirrors Lavie et al. (2026) verbatim while remaining 100% reproducible locally on your workstation. |
| **6. WMT26 Meta-Evaluation Gold** | **Zero manual annotation (4-day optimized):** **Cross-Family Surrogate Gold** on a 200-segment contrastive OOD slice using an independent family judge (**reference-based `Qwen3.6-35B-A3B` thinking mode on V100 OR `Gemini 3.6 Flash` API** with native FLORES reference) for genuine `span-mt-metrics-eval` **MPP F1**, **Screen-based PDP**, **Source-based SPA**, and **Task 3 MCC + Fig. 4 threshold curve**, plus **15–20 hand-picked qualitative OOD error-span studies**. | Directly eliminates Gemma self-family bias, delivers authentic WMT26 meta-evaluation plots & tables, and satisfies the professor's qualitative OOD mandate within 4 days. |
| **7. WMT26 Task 4 Challenge Sets** | **All 5 WMT26 Challenge Sets** (~300 items total): `QEbreak` (omission/addition/verbosity/numbers), `GAMBIT+` (Romanian occupational gender bias), `LIGATUR` (Cyrillic/Latin homoglyphs & invisible Unicode), `FECE` (error-correction vs. polishing for $L_3$/Harness), and `AGGREE` (mined automatically from FLORES `BLEU` vs. `cESA` disagreements). | Full Table 14 & Table 15 parity with WMT26 Section 8. |
| **8. Parallel Coordination** | **Single workspace + strict Track A / Track B disjoint file ownership in `PROGRESS.json` + GPU lock (`outputs/.gpu.lock`)**. Shared `AGENTS.md` + thin pointers in `.cursor/rules/mt-study.mdc` and `.agents/rules/mt-study.md`. | Zero git-merge friction; instant visibility across agents; zero GPU collisions. |
| **9. Build Strategy** | Generate Modular Master Plan Kit (`MASTER_PLAN.md`, `AGENTS.md`, rules, `PROGRESS.json`, `docs/prompts/phase_{0..3}_*.md`), keep `prompt.md` as archive, and **immediately start executing Phase 0 in Antigravity** (with seamless Cursor Agent parallel/fallback handoff whenever needed). | Maximizes 4-day velocity while preserving clean modularity and budget safety. |

---

## Architecture Overview: Dual-Hardware & Dual-Agent Workflow

```mermaid
flowchart LR
    subgraph Gov["Shared Governance (Zero Duplication)"]
        AGENTS["AGENTS.md (Single Source of Truth)"]
        PROG["PROGRESS.json (31 Baby Steps + Ownership)"]
        CR[".cursor/rules/mt-study.mdc"]
        AR[".agents/rules/mt-study.md"]
        AGENTS --> CR
        AGENTS --> AR
    end

    subgraph Agents["Parallel / Fallback Execution"]
        AGY["Antigravity in Cursor (Primary · Gemini 4 Neon)"]
        CUR["Cursor Built-in Agent (Parallel / Fallback · Gemini 4 Hydrogen)"]
        AR --> AGY
        CR --> CUR
        PROG <--> AGY
        PROG <--> CUR
    end

    subgraph Compute["Dual-Hardware Compute Targets"]
        LAP["Laptop RTX 4070 8GB: --mode smoke (bf16, 4-bit, 200 rows)"]
        WS["Workstation 3x V100 32GB: --mode full (fp16-safe, 3 parallel GPUs)"]
    end

    AGY --> LAP
    CUR --> LAP
    LAP -->|"Smoke Pass"| WS
    WS -->|"Cached outputs/*.json & *.jsonl"| NB["Notebooks 00-07 (Fast Render + Analysis)"]
    NB --> REP["FINAL_CONCLUSIONS_AND_REPORT.md"]
```

---

## 4-Day Execution Schedule (31 Atomic Baby Steps)

- **Day 1 — Master Plan Kit + Phase 0 Core Engine (`B0.1`–`B0.8`) [Smoke-tested on Laptop]:**
  - `B0.1` (`Track B · Hydrogen`): Repo scaffold, `requirements.txt`, `src/hardware.py` (auto-detect RTX 4070 `bf16` vs. V100 `fp16` + attention backend + GPU lock + `@vram_safe_execution`) + `tests/test_hardware.py`.
  - `B0.2` (`Track B · Hydrogen`): `src/data_pipeline.py` Part 1 (OPUS + Europarl/Tatoeba/ParaCrawl `bg→ro` builder for `D1` 30k raw, `D2` 15k clean, `D3` 7.5k `LaBSE`+TTR gold; strict disjointness & smoke mode).
  - `B0.3` (`Track A · Neon`): `src/wmt26_eval.py` Part 1 (SacreBLEU `BLEU`, `spBLEU`, exact WMT26 `chrF` + `chrF++`; serialized GPU `BERTScore`, `COMET-22`, `COMETKiwi22`).
  - `B0.4` (`Track A · Neon`): `src/wmt26_eval.py` Part 2 (`GEMBA_ESA_Judge` verbatim WMT26 Appendix E Stage 1 & 2, Table 63/64 templates, Section 4.2 dedup, Direct Task 2 + Task 1→2 + Task 3, Ollama `gemma4:12b`/`gemma4:31b` + `Qwen3.6` / `Gemini 3.6 Flash` surrogate backends).
  - `B0.5` (`Track A · Neon`): `src/wmt26_eval.py` Part 3 (`span-mt-metrics-eval` MPP, Screen-based PDP, Source-based SPA, Task 3 MCC + Fig. 4 threshold sweep, `PERM-INPUTS` / Koehn bootstrap + WMT greedy clustering, `compare-mt` freq/length buckets).
  - `B0.6` (`Track B · Hydrogen`): `src/data_pipeline.py` Part 2 (FLORES-200 `bul_Cyrl→ron_Latn` OOD + all 5 WMT26 Challenge Sets: `QEbreak`, `GAMBIT+`, `LIGATUR`, `FECE`, `AGGREE` hooks) + `src/plotting.py`.
  - `B0.7` (`Track A · Neon`): `src/model_registry.py` (`--tier standard|large`, Seq2Seq NLLB vs. Causal Qwen/Gemma 4, V100 `fp16` float32-norm guard) + `src/training_recipes.py` (`L0`, `L1`, `L2` curriculum QLoRA, `L3` intermediate morpho-syntactic state + ORPO/DPO, 2-pass Self-Refinement Harness) + dry-run test.
  - `B0.8` (`GPU Smoke`): `scripts/run_phase0_data.py` + `notebooks/00_Setup_Data_and_WMT26_Evaluator.ipynb` (smoke run + end-to-end validation).

- **Day 2 — Phase 1 Single-Factor CLI Runners + Notebooks 01–03 (`B1.1`–`B1.9`) [Smoke on Laptop → Full Parallel on 3× V100]:**
  - `B1.1–B1.3`: `scripts/run_exp3_data.py` + `notebooks/01_Exp3_Environment_Data_Quality_vs_Size.ipynb` (`M2, L1` × `D1/D2/D3`).
  - `B1.4–B1.6`: `scripts/run_exp1_genetics.py` + `notebooks/02_Exp1_Genetics_Model_Architectures.ipynb` (`D2, L1` × `M1/M2/M3`).
  - `B1.7–B1.9`: `scripts/run_exp2_learning.py` + `notebooks/03_Exp2_Learning_Recipes_and_Pipelines.ipynb` (`M2, D2` × `L0/L1/L2/L3/L3+Harness`).
  - *Workstation Parallelism:* Launch `run_exp3_data.py --gpu 0`, `run_exp1_genetics.py --gpu 1`, `run_exp2_learning.py --gpu 2` simultaneously!

- **Day 3 — Phase 2 Pairwise Interactions + Cross-Family Surrogate Gold (`B2.1`–`B2.10`):**
  - `B2.1–B2.3`: `scripts/run_exp5_m_x_d.py` + `notebooks/04_Exp5_Interaction_Genetics_x_Data.ipynb` (Combo 1+3, reusing Phase 1 checkpoints).
  - `B2.4–B2.6`: `scripts/run_exp6_l_x_d.py` + `notebooks/05_Exp6_Interaction_Learning_x_Data.ipynb` (Combo 2+3, reusing Phase 1 checkpoints).
  - `B2.7–B2.9`: `scripts/run_exp4_m_x_l.py` + `notebooks/06_Exp4_Interaction_Genetics_x_Learning.ipynb` (Combo 1+2 "Nature × Nurture" on `D3`).
  - `B2.10`: `scripts/run_surrogate_meta_eval.py` (Cross-Family Surrogate Gold scoring on 200 contrastive OOD segments using `Qwen3.6-35B-A3B` thinking on V100 or `Gemini 3.6 Flash` API → populates real WMT26 MPP, PDP, SPA, MCC & Fig. 4 curves).

- **Day 4 — Phase 3 Grand Synthesis, ANOVA/Shapley & Defense Report (`B3.1`–`B3.4`):**
  - `B3.1`: `src/stats_attribution.py` (OLS Multi-Way ANOVA $\eta_p^2$, Shapley/Owen variance attribution, WMT26 greedy significance clustering, `AGGREE` local metric disagreement miner).
  - `B3.2`: `scripts/run_exp7_grand_and_edge.py` (Winning `M3+L3+D3+Harness` + 4-bit edge speed/quality benchmark on Ryzen AI 9 HX 370 CPU vs. GPU).
  - `B3.3`: `notebooks/07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb` (Master WMT26 Leaderboard Tables 4/8/10/15, Attribution Donut, Qualitative 15–20 OOD Case Studies).
  - `B3.4`: Generate & verify `FINAL_CONCLUSIONS_AND_REPORT.md` (complete academic report & classroom debate rebuttal).

---

## Proposed Changes (Step 1: Master Plan & Dual-Agent Kit)

All files below will be created inside `c:\Users\Alecs\Documents\FMI 2025-2027\an2\sem1\MachineTranslation\Labs\personal project` without touching `prompt.md` or `2026.wmt-main.49.pdf`:

### Governance & Master Plan Root
- #### [NEW] [MASTER_PLAN.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/MASTER_PLAN.md)
  Complete research design, exact WMT26 evaluation specification, dual-hardware strategy (4070 `bf16` vs. 3× V100 `fp16`), Neon vs. Hydrogen assignment guide, Antigravity-primary + Cursor-fallback operating manual, and master 31-step index.
- #### [NEW] [AGENTS.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/AGENTS.md)
  Concise single-source-of-truth contract read natively by both Antigravity and Cursor Agent (hardware/precision invariants, WMT26 verbatim prompt & metric invariants, `PROGRESS.json` claim/release rules, `outputs/.gpu.lock` protocol, and exit-gate rules).
- #### [NEW] [.cursor/rules/mt-study.mdc](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/.cursor/rules/mt-study.mdc)
  Cursor `alwaysApply: true` thin rule pointing Cursor's built-in agent to `AGENTS.md` and `PROGRESS.json`.
- #### [NEW] [.agents/rules/mt-study.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/.agents/rules/mt-study.md)
  Antigravity `always_on` thin rule pointing Antigravity to `AGENTS.md` and `PROGRESS.json`.
- #### [NEW] [PROGRESS.json](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/PROGRESS.json)
  Machine-readable 31-step DAG (`B0.1`–`B3.4`) tracking `track`, `recommended_model`, `depends_on`, `files_owned`, `gpu_required`, `exit_gate_cmd`, `status`, and `claimed_by`.

---

### Per-Phase Baby-Step Prompt Playbooks
- #### [NEW] [docs/prompts/phase_0_engine.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/docs/prompts/phase_0_engine.md)
  Atomic tool-agnostic prompts for `B0.1`–`B0.8` (including verbatim WMT26 Appendix E prompts & `span-mt-metrics-eval` specs).
- #### [NEW] [docs/prompts/phase_1_single_factors.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/docs/prompts/phase_1_single_factors.md)
  Atomic prompts for `B1.1`–`B1.9` (CLI runners + Notebooks 01–03 + 3× V100 parallel launch commands).
- #### [NEW] [docs/prompts/phase_2_interactions.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/docs/prompts/phase_2_interactions.md)
  Atomic prompts for `B2.1`–`B2.10` (Notebooks 04–06 + Cross-Family Surrogate Gold meta-evaluation script).
- #### [NEW] [docs/prompts/phase_3_synthesis.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/docs/prompts/phase_3_synthesis.md)
  Atomic prompts for `B3.1`–`B3.4` (ANOVA/Shapley attribution, Edge quantization benchmark, Notebook 07, and `FINAL_CONCLUSIONS_AND_REPORT.md`).

---

## Verification Plan

### Automated Verification (Right After Creating the Master Plan Kit)
1. Run a Python validation script verifying:
   - `PROGRESS.json` parses cleanly and contains all 31 baby steps (`B0.1`–`B3.4`).
   - The `depends_on` graph is a valid acyclic DAG with zero missing step references.
   - No two steps eligible to run in parallel (i.e., neither is an ancestor of the other and neither is GPU-exclusive) declare overlapping `files_owned`.
   - Every step ID in `PROGRESS.json` exists in `MASTER_PLAN.md` and in its corresponding `docs/prompts/phase_*.md` file.
   - Zero references to Gemini Code Assist remain.

### Transition to Phase 0 Execution
2. Immediately after the Master Plan Kit passes validation, claim and execute `B0.1` (scaffolding + `src/hardware.py` + `tests/test_hardware.py`) and run `pytest tests/test_hardware.py` as our first verified baby step!
