# Phase 3 Baby-Step Prompts: Grand Synthesis, ANOVA/Shapley Attribution & Final Defense Report (`B3.1`–`B3.4`)

---

## Step `B3.1` — Multi-Way ANOVA, Shapley/Owen Attribution, WMT26 Clustering & `AGGREE` Miner
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B0.5`, `B2.10`
- **Files Owned:** `src/stats_attribution.py`, `tests/test_stats_attribution.py`
- **Exit Gate:** `pytest -q tests/test_stats_attribution.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B3.1.

Create `src/stats_attribution.py` and `tests/test_stats_attribution.py` implementing the mathematical grand synthesis and variance attribution engine.

Requirements:
1. `aggregate_all_experiments(eval_dir="outputs/evaluations") -> pd.DataFrame`:
   - Loads and deduplicates every evaluated system `(Model, Recipe, Data, Harness)` across Phases 1–3 into one clean master table with all WMT26 metrics (`BLEU`, `spBLEU`, `chrF`, `chrF++`, `BERTScore`, `COMET-22`, `COMETKiwi22`, `T1_Major`, `T1_Minor`, `T2_cESA_Direct`, `T2_Converted`, `T3_ErrorFree_Pct`, plus all 5 Challenge Set scores).
2. `fit_multiway_anova(df, target_col="T2_cESA_Direct") -> dict`:
   - Fits OLS (`statsmodels.formula.api.ols`):
     `target ~ C(Model) + C(Recipe) + C(Data) + C(Harness) + C(Model):C(Recipe) + C(Recipe):C(Data) + C(Model):C(Data)`
     (gracefully dropping unestimable interaction terms if a smoke subset has missing cells, logging any dropped terms transparently).
   - Computes Type-II/Type-III ANOVA `sum_sq`, `F`, `PR(>F)`, and **Partial Eta-Squared (`eta_p^2 = SS_effect / (SS_effect + SS_resid)`)** + **Omega-Squared (`omega^2`)**.
3. `compute_shapley_variance_attribution(df, target_col="T2_cESA_Direct") -> dict`:
   - Computes exact **Shapley R² Decomposition** across the 4 factor groups `{Genetics (Model), Learning (Recipe), Environment (Data), Harness}` (all $2^4 = 16$ subset OLS models!) so the variance contributions sum cleanly to Total Explained `R²` (`100%` of explained variance!).
4. `build_wmt26_master_leaderboard(df, seg_scores_dict) -> pd.DataFrame`:
   - Replicates WMT26 Tables 4, 8, 10, and 15 with greedy significance clustering (`Cluster 1, 2, ...` at `p <= 0.05`) and Challenge Set Aggregate Rank (highlighting any rank inversion vs. Task 2 as in WMT26 Table 15!).
5. `mine_aggree_disagreements_and_qualitative_cases(pred_dir, n_cases=20) -> list[dict]`:
   - Mines the top 20 OOD FLORES-200 segments where `BLEU` ranks System A > System B while WMT26 `cESA` + `COMET-22` rank System B >> System A (e.g., omission, gender error, or Cyrillic leak hidden by n-gram overlap).
6. `tests/test_stats_attribution.py`: Fast synthetic pytest proving Shapley R² contributions sum to `R²` within `1e-6`, ANOVA recovers known dominant factor on synthetic data, and `AGGREE` miner flags engineered omission disagreements.

Run `pytest -q tests/test_stats_attribution.py` and mark B3.1 `done` in `PROGRESS.json`.
```

---

## Step `B3.2` — Grand Combo (`M3+L3+D3+Harness`) & 4-Bit CPU vs. GPU Edge Benchmark
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B2.8`, `B3.1`
- **Files Owned:** `scripts/run_exp7_grand_and_edge.py`, `outputs/evaluations/exp7_grand_and_edge.json`
- **Exit Gate:** `python -c "import json; d=json.load(open('outputs/evaluations/exp7_grand_and_edge.json')); assert 'edge_benchmark' in d"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B3.2.

Create and execute `scripts/run_exp7_grand_and_edge.py`:
1. Verifies the winning Grand Combination **`M3 + L3 + D3 + Harness`** (reusing checkpoint from `B2.8` if already trained!) and evaluates it across FLORES-200 + all 5 Challenge Sets.
2. Runs the **Compact Open Model Edge Benchmark** (connecting to WMT26's "Compact Open Models" theme):
   - Benchmarks inference throughput (`tokens/sec`, `ms/sentence`, peak RAM/VRAM) AND translation quality delta (`Delta cESA`, `Delta BLEU`) of the winning `M3+L3+D3` model across:
     (a) 4-bit NF4 on GPU (`RTX 4070` / `V100`),
     (b) 16-bit (`bf16`/`fp16`) on GPU (if VRAM permits),
     (c) CPU-only inference on the AMD Ryzen AI 9 HX 370 / Threadripper (or Ollama 4-bit GGUF quantization if `ollama` is running) on a 30-sentence FLORES timing slice.
3. Saves unified summary (`grand_combo`, `edge_benchmark`, `anova`, `shapley_r2`, `aggree_cases`) to `outputs/evaluations/exp7_grand_and_edge.json`.

Run exit gate and mark B3.2 `done` in `PROGRESS.json`.
```

---

## Step `B3.3` — Notebook 07: Grand Synthesis, WMT26 Leaderboards, Attribution & Qualitative Cases
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B3.2`
- **Files Owned:** `notebooks/07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb`
- **Exit Gate:** `jupyter nbconvert --to notebook --execute --inplace notebooks/07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B3.3.

Create `notebooks/07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb` (`RUN_IN_NOTEBOOK = False` loading all `outputs/evaluations/*.json`):

Required Sections & Publication Visuals:
1. **WMT26 Official Master Leaderboard (Tables 4, 8, 10, 15 style):** Ranked table of ALL trained variants with greedy statistical clusters (`Cluster 1, 2, ...`), `BLEU`, `spBLEU`, `chrF`, `COMET-22`, `T1 Major/Minor`, `T2 Direct cESA`, `T2 Converted`, `T3 % Error-Free`, and `Challenge Set Aggregate Rank`.
2. **WMT26 Meta-Evaluation Section (from `B2.10` Cross-Family Surrogate Gold):**
   - Table of evaluator `MPP F1`, `Screen-PDP`, `Source-SPA`, `Avg Corr`, `Task 3 MCC x 100`.
   - Direct Task 2 vs. Task 1->2 conversion gap chart (replicating WMT26 Section 6.3.1!).
   - **WMT26 Figure 4 Replication:** Task 2->3 conversion threshold sensitivity curves (`MCC`, `Precision`, `Recall`, submitted `85` vs. optimal threshold).
   - Gemma Self-Preference Bias Audit check.
3. **Metric Disagreement & Professor's OOD Proof (`AGGREE`):**
   - Spearman rank correlation heatmap across `BLEU`, `chrF`, `COMET-22`, `COMETKiwi22`, `cESA`, and Challenge Set Rank.
   - **15–20 Curated Qualitative OOD Case Studies** showing concrete Bulgarian->Romanian translations where `BLEU` gets the winner wrong while WMT26 `cESA` + error spans nail it.
4. **The Grand Verdict — Multi-Way ANOVA & Shapley R² Attribution Donut Chart:**
   - Exact `% of variance explained` by **Genetics (Model)**, **Learning Recipe (`L1->L3`)**, **Environment (Data Quality vs. Volume)**, **Inference Harness (`H1`)**, and **Non-Linear Interactions (`M×L`, `L×D`, `M×D`)**.
5. **Compact Edge Deployment Benchmark:** Throughput (`tok/s`) vs. `cESA` quality trade-off chart.

Execute via `nbconvert` and mark B3.3 `done` in `PROGRESS.json`.
```

---

## Step `B3.4` — Generate & Audit `FINAL_CONCLUSIONS_AND_REPORT.md`
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B3.3`
- **Files Owned:** `FINAL_CONCLUSIONS_AND_REPORT.md`
- **Exit Gate:** `python -c "from pathlib import Path; txt=Path('FINAL_CONCLUSIONS_AND_REPORT.md').read_text(encoding='utf-8'); assert len(txt)>3000 and 'ANOVA' in txt and 'WMT26' in txt"`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B3.4.

Synthesize ALL verified numerical results from `outputs/evaluations/*.json` and `outputs/figures/` into a publication-grade `FINAL_CONCLUSIONS_AND_REPORT.md` ready for academic submission and live defense.

Required Structure (every number MUST be read programmatically from `outputs/evaluations/*.json` — zero fabricated or rounded guesses!):
1. **Abstract & Experimental Design:** Bulgarian (`bul_Cyrl`) -> Romanian (`ron_Latn`), 4-factor Nature/Nurture/Environment/Harness ablation, standardized hyperparameter fairness (no LR trap), dual-hardware reproducibility.
2. **Finding 1 — Why Raw Data Volume Fails (Notebook 01):** Empirical comparison of 30k raw OPUS (`D1`) vs. 15k cleaned (`D2`) vs. 7.5k `LaBSE`+TTR gold (`D3`) with exact Bootstrap `p`-values and OOD FLORES-200 error spans.
3. **Finding 2 — Why Learning Recipes & Intermediate States Drive Leaps (Notebook 03):** Holding `M2` and `D2` 100% constant across `L0 -> L1 -> L2 -> L3 -> L3+Harness`, highlighting `FECE` and `QEbreak` gains.
4. **Finding 3 — Genetics × Learning & Genetics × Data Interactions (Notebooks 02, 04, 05, 06):** Two-Way ANOVA interaction proofs (`F`, `p`, `eta_p^2`) showing why stronger inductive bias absorbs advanced recipes (`L3` + Harness) super-linearly.
5. **Finding 4 — When Automatic Metrics Lie (Notebook 07 & WMT26 Challenge Sets):** Concrete `AGGREE`, `QEbreak`, `GAMBIT+`, `LIGATUR`, `FECE` evidence + Cross-Family Surrogate Gold meta-evaluation (`MPP`, `PDP`, `SPA`, `MCC`, Direct vs. Converted gap, Fig. 4 threshold sensitivity).
6. **Grand Attribution Verdict (Multi-Way ANOVA + Shapley R²):** Exact percentage breakdown across Genetics, Learning Recipe, Environment, Harness, and Interactions.
7. **Threats to Validity & Methodological Transparency:** Explicitly disclose Cross-Family Surrogate Gold (vs. full multi-annotator human cESA), dataset scale, and anti-circularity safeguards.
8. **Appendix:** Exact hardware specs, model checkpoints, and reproduction CLI commands.

Run exit gate and mark B3.4 `done` in `PROGRESS.json`.
```
