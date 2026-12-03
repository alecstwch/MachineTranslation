# Phase 2 Baby-Step Prompts: Pairwise Interactions & Cross-Family Surrogate Gold (`B2.1`–`B2.10`)

> **Checkpoint Reuse Rule:** Phase 2 scripts MUST automatically detect and reuse already-trained LoRA adapters and predictions from Phase 1 (`outputs/checkpoints/{tier}/`), training ONLY the missing cross-cells!
> **3× V100 Parallelism:** Run `run_exp5_m_x_d.py --gpu 0`, `run_exp6_l_x_d.py --gpu 1`, and `run_exp4_m_x_l.py --gpu 2` concurrently!

---

## Step `B2.1` — Exp 5 CLI Runner (Combo 1+3: Genetics × Data `M × D`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B1.2`, `B1.5`
- **Files Owned:** `scripts/run_exp5_m_x_d.py`
- **Exit Gate:** `python scripts/run_exp5_m_x_d.py --help`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.1.

Create `scripts/run_exp5_m_x_d.py` evaluating the 3x3 **Model (`M1, M2, M3`) x Data (`D1, D2, D3`)** interaction grid under fixed recipe `L1`:
- Automatically reuses Phase 1 checkpoints/results for `M2_L1_D1`, `M2_L1_D2`, `M2_L1_D3`, `M1_L1_D2`, `M3_L1_D2` — only trains the 4 missing cross-cells (`M1_L1_D1`, `M1_L1_D3`, `M3_L1_D1`, `M3_L1_D3`)!
- Runs full WMT26 evaluation + Two-Way ANOVA (`cESA ~ C(Model) + C(Data) + C(Model):C(Data)`) computing `p`-values and partial eta-squared (`eta_p^2`).
- Exports `outputs/evaluations/exp5_genetics_x_data.json`.

Run `python scripts/run_exp5_m_x_d.py --help` and mark B2.1 `done` in `PROGRESS.json`.
```

---

## Step `B2.2` — Execute Exp 5 (`M × D`)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B2.1`
- **Files Owned:** `outputs/evaluations/exp5_genetics_x_data.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp5_genetics_x_data.json')); assert len(d['systems'])>=9"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.2.

Execute `scripts/run_exp5_m_x_d.py` (`--mode smoke` on laptop / `--mode full --gpu 0` on V100). Verify all 9 grid cells and Two-Way ANOVA stats exist in `outputs/evaluations/exp5_genetics_x_data.json`, pass the exit gate, and mark B2.2 `done` in `PROGRESS.json`.
```

---

## Step `B2.3` — Notebook 04: Interaction Genetics × Environment (`1 + 3`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B2.2`
- **Files Owned:** `notebooks/04_Exp5_Interaction_Genetics_x_Data.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/04_Exp5_Interaction_Genetics_x_Data.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.3.

Create `notebooks/04_Exp5_Interaction_Genetics_x_Data.ipynb` (`RUN_IN_NOTEBOOK = False` reading `outputs/evaluations/exp5_genetics_x_data.json`):
1. **Non-Parallel Interaction Slopes Plot:** X-axis = `D1 -> D2 -> D3`, Y-axis = OOD `cESA` & `COMET-22`, separate curves for `M1`, `M2`, `M3` (testing noise resilience on `D1` vs capacity ceiling on `D3`).
2. **2D Heatmap** of Task 3 `% Error-Free` across `Model x Data`.
3. **Two-Way ANOVA Table** showing main effects (`Model`, `Data`) and interaction (`Model:Data`) with `F`, `p`, and partial `eta_p^2`.
4. Concise interpretation connecting back to developmental Gene x Environment interaction.

Execute via `nbconvert` and mark B2.3 `done` in `PROGRESS.json`.
```

---

## Step `B2.4` — Exp 6 CLI Runner (Combo 2+3: Learning Recipe × Data `L × D`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B1.2`, `B1.8`
- **Files Owned:** `scripts/run_exp6_l_x_d.py`
- **Exit Gate:** `python scripts/run_exp6_l_x_d.py --help`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.4.

Create `scripts/run_exp6_l_x_d.py` evaluating the 3x3 **Learning Recipe (`L1, L2, L3`) x Data (`D1, D2, D3`)** grid on fixed `M2`:
- Automatically reuses Phase 1 checkpoints for `M2_L1_D1`, `M2_L1_D2`, `M2_L1_D3`, `M2_L2_D2`, `M2_L3_D2` — only trains the 4 missing cross-cells (`M2_L2_D1`, `M2_L2_D3`, `M2_L3_D1`, `M2_L3_D3`)!
- Computes full WMT26 metrics, Table 6 span stats (`errors_per_pred`, `mean_span_length`, `mean_severity_weight`), In-Domain BLEU vs OOD cESA divergence, and Two-Way ANOVA (`Recipe:Data`).
- Exports `outputs/evaluations/exp6_learning_x_data.json`.

Run `python scripts/run_exp6_l_x_d.py --help` and mark B2.4 `done` in `PROGRESS.json`.
```

---

## Step `B2.5` — Execute Exp 6 (`L × D`)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B2.4`
- **Files Owned:** `outputs/evaluations/exp6_learning_x_data.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp6_learning_x_data.json')); assert len(d['systems'])>=9"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.5.

Execute `scripts/run_exp6_l_x_d.py` (`--mode smoke` on laptop / `--mode full --gpu 1` on V100). Verify all 9 grid cells and Two-Way ANOVA stats in `outputs/evaluations/exp6_learning_x_data.json`, pass the exit gate, and mark B2.5 `done` in `PROGRESS.json`.
```

---

## Step `B2.6` — Notebook 05: Interaction Learning × Environment (`2 + 3`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B2.5`
- **Files Owned:** `notebooks/05_Exp6_Interaction_Learning_x_Data.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/05_Exp6_Interaction_Learning_x_Data.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.6.

Create `notebooks/05_Exp6_Interaction_Learning_x_Data.ipynb` (`RUN_IN_NOTEBOOK = False` reading `outputs/evaluations/exp6_learning_x_data.json`):
1. Tests **Garbage Amplification vs. Recipe Rescue**: does `L3` on noisy `D1` amplify noise, or do curriculum (`L2`) + ORPO (`L3`) rescue `D1` while supercharging `D3`?
2. **Synergy Surface / Clustered Bar Chart** on OOD `cESA`, `COMET-22`, and WMT26 Table 6 span stats.
3. **In-Domain BLEU vs. OOD cESA Divergence Plot** showing where lexical scores mislead on noisy `D1`.
4. **Two-Way ANOVA (`Recipe x Data`)** summary table.

Execute via `nbconvert` and mark B2.6 `done` in `PROGRESS.json`.
```

---

## Step `B2.7` — Exp 4 CLI Runner (Combo 1+2: Genetics × Learning `M × L` on `D3`)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B1.5`, `B1.8`
- **Files Owned:** `scripts/run_exp4_m_x_l.py`
- **Exit Gate:** `python scripts/run_exp4_m_x_l.py --help`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.7.

Create `scripts/run_exp4_m_x_l.py` directly testing the classroom "Nature x Nurture / Learning Appetite" hypothesis on fixed Gold Dataset `D3`:
- Grid: `Models = [M1, M2, M3]` x `Recipes = [L1, L2, L3]` + `L3+H1` (Self-Refinement Harness) for `M1`, `M2`, `M3` (12 evaluated variants; automatically reuses `M1_L1_D3`, `M2_L1_D3`, `M3_L1_D3`, `M2_L2_D3`, `M2_L3_D3` from earlier runs!).
- Computes gain curves (`Delta cESA`, `Delta COMET-22`, `Delta Error-Free %`) from `L1 -> L2 -> L3 -> L3+H1` per model architecture, plus Two-Way ANOVA (`Model:Recipe`).
- Exports `outputs/evaluations/exp4_genetics_x_learning.json`.

Run `python scripts/run_exp4_m_x_l.py --help` and mark B2.7 `done` in `PROGRESS.json`.
```

---

## Step `B2.8` — Execute Exp 4 (`M × L` on `D3`)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B2.7`
- **Files Owned:** `outputs/evaluations/exp4_genetics_x_learning.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp4_genetics_x_learning.json')); assert len(d['systems'])>=9"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.8.

Execute `scripts/run_exp4_m_x_l.py` (`--mode smoke` on laptop / `--mode full --gpu 2` on V100). Verify all grid variants (including `M1/M2/M3` with `L3` + Harness) complete cleanly, pass exit gate, and mark B2.8 `done` in `PROGRESS.json`.
```

---

## Step `B2.9` — Notebook 06: Interaction Genetics × Learning (`1 + 2`)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B2.8`
- **Files Owned:** `notebooks/06_Exp4_Interaction_Genetics_x_Learning.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/06_Exp4_Interaction_Genetics_x_Learning.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.9.

Create `notebooks/06_Exp4_Interaction_Genetics_x_Learning.ipynb` (`RUN_IN_NOTEBOOK = False` reading `outputs/evaluations/exp4_genetics_x_learning.json`):
1. **"Plasticity & Learning Appetite Curve":** Line/delta chart showing `L1 -> L2 -> L3 -> L3+H1` trajectories for `M1` (Enc-Dec), `M2` (Qwen2.5), and `M3` (Gemma 4) on `cESA` and `COMET-22`.
2. **Two-Way ANOVA (`Model:Recipe`)** proving whether stronger inductive bias absorbs advanced recipes (`L3` + Harness) super-linearly.
3. **Qualitative Comparison:** Side-by-side outputs showing how `M1` struggles to exploit intermediate CoT/refinement vs. `M3`'s sharp self-correction.

Execute via `nbconvert` and mark B2.9 `done` in `PROGRESS.json`.
```

---

## Step `B2.10` — Cross-Family Surrogate Gold WMT26 Meta-Evaluation (`MPP`, `PDP`, `SPA`, `MCC`, Fig. 4)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B2.2`, `B2.5`, `B2.8`
- **Files Owned:** `scripts/run_surrogate_meta_eval.py`, `outputs/evaluations/wmt26_surrogate_meta_eval.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/wmt26_surrogate_meta_eval.json')); assert 'mpp_f1' in d and 'pdp' in d and 'spa' in d and 'mcc' in d"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B2.10.

Create and execute `scripts/run_surrogate_meta_eval.py` to perform **Cross-Family Surrogate Gold Meta-Evaluation** (replicating WMT26 Tables 4, 8, 9, 10, and Figure 4 without manual annotation AND auditing Gemma self-preference bias!).

Requirements:
1. Sample 200 OOD FLORES-200 segments (40 in `--mode smoke`) across 6 diverse systems from Phases 1–2 (e.g., `M1_L1_D2`, `M2_L1_D1`, `M2_L1_D3`, `M2_L3_D2`, `M3_L1_D2`, `M3_L3_D3_H1`), grouped into contrastive 3-system Pearmut-style screens.
2. Generate **Cross-Family Surrogate Gold** (Task 1 error spans + Task 2 cESA + Task 3 error-free labels) using a **non-Gemma reference-based frontier judge** with native FLORES human reference (`--surrogate-backend qwen36_local` via Ollama/vLLM `qwen3.6:35b-a3b` thinking mode on V100, OR `--surrogate-backend gemini_api` via `gemini-3.6-flash`, OR `--surrogate-backend mock_smoke` ONLY if offline smoke-testing without a local server).
3. Meta-evaluate ALL our automated evaluators (`BLEU`, `spBLEU`, `chrF`, `BERTScore`, `COMET-22`, `COMETKiwi22`, `Gemma4-Judge Ref-Free Direct T2`, `Gemma4-Judge Ref-Based Direct T2`, `Gemma4-Judge T1->T2 Converted`) against the Cross-Family Surrogate Gold using `src/wmt26_meta.py`:
   - **Task 1:** `mpp_f1` (Precision, Recall, F1 via `span-mt-metrics-eval` config).
   - **Task 2:** `pdp` (Screen-based PDP), `spa` (Source-based SPA), `avg_corr` — explicitly comparing Direct Stage 2 vs. Task 1->2 converted (checking WMT26 Section 6.3.1!).
   - **Task 3:** `mcc` (MCC x 100, P, R, F1) + **Figure 4 threshold sensitivity sweep** (`thresholds, mcc, precision, recall, optimal_threshold, dMCC`).
   - **Self-Preference Audit:** Check whether `Gemma 4` Judge assigns inflated scores to `M3 (Gemma 4 E4B)` relative to the non-Gemma surrogate & `COMET-22`!
4. Export `outputs/evaluations/wmt26_surrogate_meta_eval.json`, verify exit gate, and mark B2.10 `done` in `PROGRESS.json`.
```
