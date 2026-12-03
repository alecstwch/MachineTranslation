# Phase 0 Baby-Step Prompts: Core Engine & WMT26 Evaluation Harness (`B0.1`–`B0.8`)

> **How to use:** Copy any single baby-step block below into **Antigravity in Cursor** or **Cursor Built-in Agent**. Both agents auto-load `AGENTS.md` and coordinate via `PROGRESS.json`.
> **Parallelism Tip:** After `B0.1` passes, **Track A (`B0.3 → B0.4 → B0.5 → B0.7`, Neon)** and **Track B (`B0.2 → B0.6`, Hydrogen)** own 100% disjoint files and can execute concurrently!

---

## Step `B0.1` — Workspace Scaffold, `requirements.txt` & Dual-Hardware Manager
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** None
- **Files Owned:** `requirements.txt`, `src/__init__.py`, `src/hardware.py`, `tests/test_hardware.py`
- **Exit Gate:** `pytest -q tests/test_hardware.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.1.

Create `requirements.txt`, `src/__init__.py`, `src/hardware.py`, and `tests/test_hardware.py` for our dual-hardware Bulgarian->Romanian MT study targeting BOTH:
- Laptop: AMD Ryzen AI 9 HX 370 (12 cores, 64GB RAM) + NVIDIA RTX 4070 Mobile (8GB VRAM, SM 8.9, supports bfloat16 & sdpa)
- Workstation: AMD Threadripper (32 cores, 128GB RAM) + 3x NVIDIA V100 (32GB VRAM each, SM 7.0, float16 ONLY — NO bfloat16, NO flash_attention_2!)

Requirements:
1. `requirements.txt`: Clean, compatible versions of `torch`, `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `sacrebleu`, `unbabel-comet`, `bert-score`, `sentence-transformers`, `langid`, `scipy`, `statsmodels`, `scikit-learn`, `pandas`, `numpy`, `pyarrow`, `plotly`, `kaleido`, `seaborn`, `matplotlib`, `tqdm`, `openai`, `jsonlines`, `nbformat`, `nbconvert`, `ipykernel`, `pytest`, plus comment/git install line for `git+https://github.com/sted19/span-mt-metrics-eval.git`.
2. `src/hardware.py`:
   - `HardwareProfile` dataclass: `name`, `device`, `gpu_name`, `vram_gb`, `compute_capability`, `supports_bf16`, `compute_dtype`, `use_bf16`, `use_fp16`, `attn_implementation` (`"sdpa"` on SM>=8.0 else `"eager"`), `needs_fp32_norm_guard` (`True` when SM<8.0), `num_cpu_workers`, `default_per_device_batch_size`, `default_grad_accum`, `default_judge_model` (`"gemma4:12b"` on <=12GB VRAM, `"gemma4:31b"` on >=24GB VRAM).
   - `get_hardware_profile(gpu_id: int = 0, override_profile: str | None = None) -> HardwareProfile`: auto-detects CPU / RTX 4070 (SM>=8.0, <=12GB) / V100 (SM 7.x, >=24GB), never hardcoding `bf16=True`.
   - `get_bnb_4bit_config(profile: HardwareProfile, force_fp32_compute: bool = False)`: returns `BitsAndBytesConfig` (NF4, double quant, safe `compute_dtype`).
   - `set_all_seeds(seed: int = 42)`: locks `PYTHONHASHSEED`, `random`, `numpy`, `torch`, `torch.cuda`.
   - `flush_vram(tag: str = "") -> dict[str, float]`: runs `gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.ipc_collect()` and returns allocated/reserved MB.
   - `@contextmanager vram_safe_execution(label: str, gpu_id: int = 0)`: logs start/peak/end VRAM and flushes on exit (even on exception).
   - `@contextmanager gpu_lock(gpu_id: int = 0, lock_dir: str = "outputs", timeout_s: float = 3600.0)`: cross-platform file lock (`outputs/.gpu_<id>.lock`) preventing parallel agents from colliding on the same GPU.
   - Ensure directories `data/`, `outputs/checkpoints/`, `outputs/predictions/`, `outputs/evaluations/`, `outputs/figures/`, `scripts/`, `notebooks/` exist via `ensure_project_dirs()`.
3. `tests/test_hardware.py`: Fast CPU-safe pytest suite verifying seed determinism, mocked RTX 4070 (SM 8.9 -> bf16, sdpa, no fp32 guard) vs mocked V100 (SM 7.0 -> fp16, eager, `needs_fp32_norm_guard=True`, judge `gemma4:31b`), `gpu_lock` acquisition/release/re-entry timeout, and `vram_safe_execution`.

Run `pytest -q tests/test_hardware.py`, confirm exit code 0, and update `PROGRESS.json` marking B0.1 `done`.
```

---

## Step `B0.2` — OPUS + Clean Corpora Data Pipeline (`D1`/`D2`/`D3` via `LaBSE` + Greedy TTR)
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B0.1`
- **Files Owned:** `src/data_pipeline.py`, `tests/test_data_pipeline.py`
- **Exit Gate:** `pytest -q tests/test_data_pipeline.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.2.

Create `src/data_pipeline.py` and `tests/test_data_pipeline.py` for Bulgarian (`bul_Cyrl`) -> Romanian (`ron_Latn`).

Requirements:
1. **Multi-Source Parallel Corpus Ingestion (`load_bg_ro_pools`):**
   - Noisy OPUS pool for `D1`: load raw `bg-ro` pairs from HuggingFace OPUS (`Helsinki-NLP/opus-100` `bg-ro` or `Helsinki-NLP/open_subtitles` / `opus_books` / `ccmatrix` with graceful fallback order so downloads never stall).
   - Cleaner parallel pool mixed into `D2`/`D3`: load cleaner `bg-ro` corpora (`Helsinki-NLP/europarl`, `Helsinki-NLP/tatoeba_mt`, `allenai/nllb` / `ParaCrawl` subset with graceful fallback) and tag every row with `provenance` (`opus_raw`, `europarl`, `tatoeba`, etc.).
2. **Strict Train/Test Leakage Guard (`enforce_disjoint_splits`):**
   - Normalize Bulgarian source strings (Unicode NFKC, lowercase, strip punctuation/whitespace) and assert ZERO overlap between any training dataset (`D1`, `D2`, `D3`) and any test split (`opus_indomain_test`, `flores200_devtest`).
3. **Three-Tier Environment Datasets (`build_d1_d2_d3`):**
   - Supports `mode="full"` (`D1=30_000, D2=15_000, D3=7_500, indomain_test=500`) and `mode="smoke"` (`D1=400, D2=200, D3=100, indomain_test=50`)!
   - `D1` (Raw Noisy Volume): random sample directly from noisy OPUS pool with ZERO heuristic filtering.
   - `D2` (Heuristic Hygiene): combined OPUS + cleaner parallel pool filtered deterministically (strip/reject HTML & control chars, exact dedup, word count in `[4, 80]`, token length ratio in `[0.6, 1.6]`, `langid` verification `src=='bg'` and `tgt=='ro'`, Cyrillic ratio >= 0.6 on source, Latin ratio >= 0.6 on target).
   - `D3` (Semantic & Lexical Gold — ZERO METRIC CIRCULARITY): score `D2` strictly with `sentence-transformers/LaBSE` cosine similarity (NEVER COMET/COMETKiwi/BERTScore!), keep top high-alignment candidates (`cos_sim >= 0.78`), then run **greedy Type-Token Ratio (TTR) diversity selection** to select the target `D3` count.
4. **FLORES-200 OOD Loader (`load_flores200_bg_ro`):**
   - Loads `facebook/flores` (`bul_Cyrl` + `ron_Latn`, `devtest`, 1,012 sentences; sliced deterministically to 50 rows in `smoke` mode), attaching domain metadata.
5. **EDA & Tokenizer Fertility (`compute_dataset_eda`):**
   - Computes sentence count, token stats, TTR, mean LaBSE score, provenance mix, and Tokenizer Fertility (tokens/word on BG and RO) for any passed HuggingFace tokenizer list.
6. **`tests/test_data_pipeline.py`:** Offline/synthetic CPU pytest suite testing heuristic filters, strict train/test disjointness, greedy TTR diversity selection (verifying higher TTR than random subsample), and schema validation without requiring network download.

Run `pytest -q tests/test_data_pipeline.py` and mark B0.2 `done` in `PROGRESS.json`.
```

---

## Step `B0.3` — WMT26 Lexical & Serialized Neural Evaluators
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B0.1`
- **Files Owned:** `src/wmt26_eval.py`, `tests/test_wmt26_eval.py`
- **Exit Gate:** `pytest -q tests/test_wmt26_eval.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.3.

Create `src/wmt26_eval.py` and `tests/test_wmt26_eval.py` implementing WMT26 Section 4.2.2 lexical and neural baseline evaluators (`2026.wmt-main.49.pdf`, p. 8).

Requirements:
1. `LexicalEvaluator` (CPU-fast, `sacrebleu`):
   - Corpus-level AND segment-level `BLEU` (`tok="13a"`, `smooth_method="exp"`).
   - Corpus-level AND segment-level `spBLEU` (`tok="flores200"`, `smooth_method="exp"`).
   - Exact WMT26 `chrF` (`char_order=6, word_order=0, beta=2, whitespace=False`, Footnote 8 p. 8) AND `chrF++` (`char_order=6, word_order=2, beta=2`).
   - Record exact SacreBLEU signature strings in output metadata.
2. `SerializedNeuralEvaluator` (GPU VRAM-safe):
   - Computes `BERTScore` (F1, `xlm-roberta-large`, `idf=False`), `COMET-22` (`Unbabel/wmt22-comet-da`), and reference-free `COMETKiwi22` (`Unbabel/wmt22-cometkiwi-da`).
   - **Golden VRAM Rule:** Each metric loads inside `with vram_safe_execution(...)`, scores all segments in batch, deletes the model, and calls `flush_vram()` BEFORE loading the next metric! Never hold 2 neural metrics in VRAM simultaneously.
   - Support `enabled_metrics` flag so smoke/unit tests can run lexical-only or mock neural scorers cleanly.
3. Standardized prediction `.jsonl` reader/writer (`load_predictions_jsonl`, `save_predictions_jsonl`) enforcing schema: `id, domain, src, hyp, ref, intermediate_state, latency_ms`.
4. `tests/test_wmt26_eval.py`: Fast CPU pytest verifying exact SacreBLEU signatures, perfect-match vs corrupted-match monotonicity on Romanian sentences, `.jsonl` round-trip, and mocked serialized VRAM-flush call order for `SerializedNeuralEvaluator`.

Run `pytest -q tests/test_wmt26_eval.py` and mark B0.3 `done` in `PROGRESS.json`.
```

---

## Step `B0.4` — Verbatim WMT26 Appendix E `GEMBA-ESA` Two-Stage Judge
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B0.3`
- **Files Owned:** `src/wmt26_judge.py`, `tests/test_wmt26_judge.py`
- **Exit Gate:** `pytest -q tests/test_wmt26_judge.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.4.

Create `src/wmt26_judge.py` and `tests/test_wmt26_judge.py` implementing the **exact** WMT26 two-stage `GEMBA-ESA` LLM-as-a-Judge protocol from `2026.wmt-main.49.pdf` (Sections 2.2–2.3, 4.2, and Appendix E pp. 76–79).

Exact WMT26 Specifications to Implement Verbatim:
1. **Shared System Prompt (Appendix E, p. 76):**
   `"Your task is to identify machine translation errors and assess the quality of the translation."`
2. **Table 63 Domain Requirements (`DOMAIN_REQUIREMENTS`, p. 78):** Include exact strings for `news`, `factchecking`, `speech`, `social`, `software`, `edu`, `general`.
3. **Table 64 Reference Type Labels (`REF_TYPE_LABELS`, p. 79):**
   - `"human"`: `"Human reference translation"`
   - `"postedit"`: `"Post-edited reference translation"`
   - `"pseudo"`: `"High-quality machine translation reference"`
4. **Stage 1 Prompt Builder (Figure 7, p. 77):**
   - Supports both reference-free (`with_ref=False`) and reference-augmented (`with_ref=True`, adapting wording `", machine translation, and reference translation"` vs `" and machine translation"` and inserting `{ref_label}:\n```{ref_text}````).
   - Decoding parameters: non-thinking (`temperature=0.0, max_tokens=512`), thinking (`temperature=0.6, top_p=0.95, max_tokens=8192`).
5. **Stage 1 Parser + Character Offset Locator + Section 4.2 Deduplication:**
   - Parses `Major:` / `Minor:` sections (`category/subcategory - "error span"`), handling `no-error` and omission spans (quoted from `src_text`, marked `is_omission=True`).
   - Maps non-omission quoted spans to `(start, end)` character offsets in `hyp_text` using deterministic 3-tier matching (exact -> Unicode-normalized -> bounded fuzzy fallback, tracking occurrence disambiguation).
   - **Exact Section 4.2 Dedup (p. 6):** Deduplicate spans matching on `(start, end)` (or exact omission span text); when severities disagree, keep `"major"`.
6. **Stage 2 Prompt Builder & JSON Parser (Figure 8, p. 77):**
   - Injects parsed Stage 1 `{error_spans}`, ALWAYS uses greedy decoding (`temperature=0.0, max_tokens=64`, thinking disabled), parses `{"score": N}` integer in `[0, 100]` with robust regex fallback.
7. **Exact WMT26 Cross-Task Conversions (Sections 2.2–2.3, p. 4):**
   - `task1_to_task2_score(spans, hyp_text) -> float`: starts at `100.0`, subtracts `10.0` per `major`, `2.5` per `minor`, clamped `[0.0, 100.0]`. Empty `hyp_text` OR a single major error spanning >= 95% of `hyp_text` returns `0.0`.
   - `task1_to_task3_error_free(spans) -> bool`: `len(spans) == 0`.
   - `task2_to_task3_error_free(score, threshold=85.0, inclusive=True) -> bool`: `score >= threshold` (or `>` if `inclusive=False`).
8. **Multi-Backend Client (`GEMBAESAJudge`):**
   - OpenAI-compatible client supporting:
     - Local Ollama / vLLM (`base_url="http://localhost:11434/v1"` or vLLM URL) for `gemma4:12b`, `gemma4:31b`, `qwen3.6:35b-a3b`.
     - Optional Google AI Studio / Gemini OpenAI-compatible endpoint for `gemini-3.6-flash` calibration.
   - Disk-backed JSONL response caching (keyed by hash of prompt + model + params) so interrupted 4-day runs resume with ZERO wasted inference!
9. **`tests/test_wmt26_judge.py`:** Offline CPU pytest testing verbatim prompt formatting (ref-free vs ref-based), Stage 1 parsing, Section 4.2 dedup keeping `major` over `minor`, whole-segment/empty `0.0` edge cases, `100 - 10*M - 2.5*m` math, Stage 2 JSON recovery, and mocked client caching.

Run `pytest -q tests/test_wmt26_judge.py` and mark B0.4 `done` in `PROGRESS.json`.
```

---

## Step `B0.5` — WMT26 Meta-Metrics (`MPP`, `PDP`, `SPA`, `MCC`, `PERM-INPUTS`, `compare-mt`)
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B0.4`
- **Files Owned:** `src/wmt26_meta.py`, `tests/test_wmt26_meta.py`
- **Exit Gate:** `pytest -q tests/test_wmt26_meta.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.5.

Create `src/wmt26_meta.py` and `tests/test_wmt26_meta.py` implementing the exact WMT26 meta-evaluation and statistical testing toolkit (`2026.wmt-main.49.pdf`, Sections 5.1, 6.1, 7.1, 7.3.3, Appendix F.1) plus Koehn (2004) & `compare-mt` diagnostics.

Requirements:
1. **Task 1 MPP F-Score (`compute_mpp` — Section 5.1.2, p. 9):**
   - Calls `span_mt_metrics_eval.compute(predictions, references, measure="MPP", matching="one_to_one", matching_algorithm="greedy", averaging="micro", severity_weights={"minor": 0.25, "major": 1.00}, segment_weights=...)` if installed, AND includes a pure-Python verified fallback implementing exact greedy one-to-one partial character overlap with `{minor: 0.25, major: 1.00}` severity weighting so it never breaks on Windows if the optional package isn't installed yet.
   - Also compute WMT26 Table 6 diagnostics: `errors_per_prediction`, `mean_span_length` (non-omissions), `mean_severity_weight`.
2. **Task 2 Meta-Metrics (Section 6.1, pp. 14–15):**
   - `compute_screen_pdp(screens_df, auto_col, gold_col) -> float`: Screen-based Pairwise Difference Pearson — for each contrastive 3-system screen, concatenates all 6 ordered score differences `(a - b)` for both `auto` and `gold`, returns single Pearson `r`.
   - `compute_source_spa(scores_df, auto_col, gold_col, n_resamples=1000, seed=42) -> float`: Source-based Soft Pairwise Accuracy (Thompson et al., 2024) comparing permutation-test p-values across every MT system pair on common source items.
   - `compute_task2_avg_corr(pdp, spa) -> float`: `(pdp + spa) / 2.0`.
3. **Task 3 Meta-Metrics & Figure 4 Threshold Sweep (Section 7.1 & 7.3.3, pp. 19, 23–25):**
   - `compute_task3_metrics(y_true, y_pred)` -> `mcc_x100`, `precision_pct`, `recall_pct`, `f1_pct` (positive class = `error_free`).
   - `sweep_task2_to_task3_thresholds(y_true, scores, submitted_threshold=85.0)`: deterministic sweep over all distinct score boundaries using inclusive `>=` (no tie splitting), returning curve arrays `(thresholds, mcc, precision, recall)`, optimal threshold (central cutpoint of best plateau nearest `submitted_threshold`), and `dMCC`.
4. **Statistical Significance & WMT Greedy Clustering (Koehn 2004 & Appendix F.1):**
   - `paired_bootstrap_resampling(scores_a, scores_b, n_bootstraps=10000, alpha=0.05, seed=42)` -> `diff`, `ci_low`, `ci_high`, `p_value`, `significant`.
   - `perm_inputs_test(scores_a, scores_b, n_perms=10000, seed=42)` -> two-sided Monte Carlo paired permutation p-value.
   - `wmt_greedy_clustering(system_scores: dict[str, np.ndarray], alpha=0.05, n_perms=10000, seed=42) -> list[dict]`: ranks systems descending, assigns `Cluster 1, 2, ...` where a system joins the current cluster iff it does not differ significantly (`p < alpha`) from EVERY existing member of that cluster.
5. **Diagnostic Buckets (`compare-mt` & WMT26 Figure 3):**
   - `word_frequency_bucket_f1(ref_sents, hyp_sents, train_vocab_counts, buckets=...)`: F1 across `[OOV (0), 1-4, 5-19, 20-99, 100+]`.
   - `source_length_quartile_scores(src_sents, seg_scores)`: splits by source token count quartiles (`Q1, Q2, Q3, Q4`) returning median and IQR per quartile.
6. **`tests/test_wmt26_meta.py`:** Deterministic synthetic tests proving exact MPP overlap/weights, PDP=1.0 on perfectly correlated screens, SPA accuracy on clear system orderings, MCC & threshold sweep peak recovery, greedy clustering separates significantly distinct systems, and bucket F1 correctness.

Run `pytest -q tests/test_wmt26_meta.py` and mark B0.5 `done` in `PROGRESS.json`.
```

---

## Step `B0.6` — All 5 WMT26 Task 4 Challenge Sets & Publication Plotting Library
- **Track:** B · **Recommended Model:** Gemini 4 Hydrogen · **GPU:** No · **Depends On:** `B0.2`
- **Files Owned:** `src/challenge_sets.py`, `src/plotting.py`, `tests/test_challenge_sets.py`
- **Exit Gate:** `pytest -q tests/test_challenge_sets.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.6.

Create `src/challenge_sets.py`, `src/plotting.py`, and `tests/test_challenge_sets.py`.

Requirements:
1. **`src/challenge_sets.py` — All 5 WMT26 Task 4 Challenge Sets (~300 items in `full`, ~50 in `smoke`):**
   - `build_qebreak_bg_ro(flores_df, n_items=60)` (Silchenko, 2026):
     - Contrastive triples `(base, omission, addition)` where omission drops a meaningful content clause/phrase and addition inserts plausible filler, plus verbosity ladder pairs and numeric contradiction minimal pairs (positive control). Evaluates omission vs. addition penalty asymmetry.
   - `build_gambit_plus_bg_ro(n_items=60)` (Menis Mastromichalakis et al., 2026):
     - Built-in curated Bulgarian occupational sentences paired with matched Romanian masculine (`doctorul`, `inginerul`, `profesorul`, `avocatul`, ...) and feminine (`doctorița/medicul`, `inginera`, `profesoara`, `avocata`, ...) translations + Balkan Sprachbund postposed definite article checks. Evaluates gender score gap & direction.
   - `build_ligatur_bg_ro(flores_df, n_items=60)` (Mishra et al., 2026):
     - Cyrillic-to-Latin script leaks / homoglyph cloaking (e.g., Cyrillic `а/е/о/р/с` injected into Romanian Latin words) AND invisible zero-width Unicode control chars (`\u200b`, `\u200c`, `\u200d`, `\ufeff`) that subword encoders like XLM-R collapse invisibly, plus a deterministic `unicode_hygiene_audit(text)` detector inspired by WMT26's `AEGIS`.
   - `build_fece_bg_ro(flores_df, n_items=60)` (Ding & Duan, 2026):
     - Pairs each erroneous Bulgarian->Romanian draft with (A) a genuine **error-correcting edit** fixing the annotated semantic/omission error vs. (B) a **superficially polished, error-preserving edit** (fluency paraphrase leaving the core error intact). Measures % preference for genuine error correction!
   - `mine_aggree_bg_ro(flores_df, system_metric_table, n_items=60)` (Griesbeck & Geierhos, 2026):
     - Mines high-disagreement OOD segments where `BLEU` and `cESA` (or `COMET-22`) maximally diverge in rank/z-score across our trained systems (zero extra model inference!).
   - `build_all_challenge_sets(flores_df, output_dir="data/challenge_sets", mode="full")` saving `.parquet` and summary manifest `.json`.
2. **`src/plotting.py` — Publication-Grade Plotly + Matplotlib/Seaborn Chart Helpers:**
   - Consistent clean academic theme, high-DPI PNG (`kaleido` / `matplotlib`) + interactive HTML export to `outputs/figures/`.
   - Reusable functions: `plot_volume_illusion()`, `plot_incremental_waterfall()`, `plot_interaction_slopes()`, `plot_wmt26_length_quartiles()` (Fig. 3 style), `plot_threshold_sensitivity()` (Fig. 4 style), `plot_metric_correlation_heatmap()`, `plot_attribution_donut()`, `plot_word_freq_buckets()`.
3. **`tests/test_challenge_sets.py`:** Fast CPU pytest verifying all 4 static builders + `mine_aggree_bg_ro`, checking non-empty valid Cyrillic/Latin text, `unicode_hygiene_audit` catching homoglyphs & zero-width chars, and verifying at least 2 plotting helpers export cleanly without error.

Run `pytest -q tests/test_challenge_sets.py` and mark B0.6 `done` in `PROGRESS.json`.
```

---

## Step `B0.7` — Dual-Tier Model Registry (V100 `fp16` Safe) & `L0–L3` + Harness Recipes
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** No · **Depends On:** `B0.1`, `B0.5`
- **Files Owned:** `src/model_registry.py`, `src/training_recipes.py`, `tests/test_training_recipes.py`
- **Exit Gate:** `pytest -q tests/test_training_recipes.py`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.7.

Create `src/model_registry.py`, `src/training_recipes.py`, and `tests/test_training_recipes.py`.

Requirements:
1. **`src/model_registry.py`:**
   - `ModelSpec` dataclass: `slot` (`M1/M2/M3`), `tier` (`standard/large`), `hf_id`, `arch_type` (`"seq2seq"` vs `"causal"`), `peft_task_type`, `l1_target_modules`, `l2_target_modules`, `src_lang`, `tgt_lang`, `requires_hf_token`, `needs_fp32_norm_guard_on_v100`.
   - `--tier standard`: `M1=facebook/nllb-200-distilled-600M`, `M2=Qwen/Qwen2.5-3B-Instruct`, `M3=google/gemma-4-E4B-it`.
   - `--tier large`: `M1=facebook/nllb-200-distilled-1.3B`, `M2=Qwen/Qwen2.5-7B-Instruct`, `M3=google/gemma-4-12B-it`.
   - `apply_v100_fp16_stability_guard(model, profile, spec)`: if `profile.needs_fp32_norm_guard and spec.needs_fp32_norm_guard_on_v100`, upcasts all RMSNorm/LayerNorm parameters & `lm_head` to `torch.float32` and disables `flash_attention_2` so Gemma 4 trains cleanly on Volta V100 without `NaN` loss!
   - `inspect_model_anatomy(model, tokenizer, bg_samples, ro_samples) -> dict`: returns total params, trainable params, hidden size, layers, attention type, vocab size, BG/RO tokenizer fertility.
2. **`src/training_recipes.py` — Standardized Fair Hyperparameters (NO LR Trap):**
   - `FAIR_HPARAMS`: `lr=2e-4`, `pref_lr=5e-5`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`, `effective_batch_size=32`, `max_grad_norm=1.0`, `max_seq_length=256`, `seed=42`.
   - `build_competence_curriculum_order(df)`: sorts by source difficulty = normalized sentence length * mean inverse word frequency.
   - `extract_morpho_syntactic_bridge(src_bg: str) -> str`: deterministic lightweight Bulgarian source analyzer extracting capitalized named entities (Cyrillic proper nouns), numbers/dates, clause count, and target length hint for `L3`'s explicit intermediate state (`Source (BG) -> [Bridge: ...] -> Translation (RO)`).
   - `build_orpo_preference_pairs(train_df, l1_preds_or_synthetic)`: builds `(prompt, chosen, rejected)` where `rejected` comes from `L1` outputs (or deterministic omission/Cyrillic-leak/calque perturbation when `L1` unavailable).
   - Training entrypoints (each wrapped in `vram_safe_execution` and skipping if adapter checkpoint already exists unless `force=True`):
     - `run_recipe_L0_zeroshot(...)`
     - `train_recipe_L1_restricted(...)`: `r=4, alpha=8`, attention-only (`q_proj, v_proj`), 1 epoch random order.
     - `train_recipe_L2_curriculum_qlora(...)`: `r=16, alpha=32`, all linear modules (`M1` Seq2Seq vs `M2/M3` Causal from registry!), 2-stage competence curriculum (Stage 1 easiest 50%, Stage 2 full sorted with domain-aware prompt).
     - `train_recipe_L3_intermediate_state_and_alignment(...)`: Phase A Intermediate-State SFT (`Source -> [Bridge] -> Target`) + Phase B Preference Alignment (`trl.ORPOTrainer` for Causal `M2/M3`; clean Seq2Seq-safe `DPOTrainer` / weighted preference SFT fallback for `M1` NLLB so `M1` never crashes!).
   - `generate_translations(spec, adapter_dir, test_df, output_jsonl, profile, use_intermediate_bridge=False, use_harness=False, batch_size=None)`:
     - Batched inference with `flush_vram()`.
     - When `use_harness=True` (`H1` 2-Pass Self-Refinement Harness): Pass 1 generates draft translation; Pass 2 runs an explicit self-audit prompt checking for (1) omitted source clauses/numbers, (2) untranslated Cyrillic character leaks, and (3) Romanian gender/definite-article agreement, producing the refined translation and logging Pass 1 draft into `intermediate_state`.
3. **`tests/test_training_recipes.py`:** Fast CPU pytest verifying both `standard` and `large` model registries, distinct Seq2Seq vs Causal target modules, V100 `fp16` norm-guard parameter casting on a tiny dummy module, competence curriculum ordering, `extract_morpho_syntactic_bridge` on Bulgarian text with numbers & Cyrillic entities, preference pair construction, and checkpoint-skip logic.

Run `pytest -q tests/test_training_recipes.py` and mark B0.7 `done` in `PROGRESS.json`.
```

---

## Step `B0.8` — Phase 0 Runner & `Notebook 00` Smoke Validation
- **Track:** A · **Recommended Model:** Gemini 4 Neon · **GPU:** **Yes** · **Depends On:** `B0.2`, `B0.5`, `B0.6`, `B0.7`
- **Files Owned:** `scripts/run_phase0_data.py`, `notebooks/00_Setup_Data_and_WMT26_Evaluator.ipynb`
- **Exit Gate:** `python scripts/run_phase0_data.py --mode smoke`

```markdown
Read AGENTS.md and PROGRESS.json, then claim step B0.8.

Create `scripts/run_phase0_data.py` and `notebooks/00_Setup_Data_and_WMT26_Evaluator.ipynb`.

Requirements:
1. `scripts/run_phase0_data.py`:
   - CLI args: `--mode smoke|full`, `--tier standard|large`, `--gpu 0`, `--skip-judge-check`.
   - Acquires `gpu_lock(args.gpu)`, logs detected `HardwareProfile`, builds/caches `D1`, `D2`, `D3`, `opus_indomain_test`, `flores200_devtest`, and the 4 static WMT26 Challenge Sets (`QEbreak`, `GAMBIT+`, `LIGATUR`, `FECE`) under `data/`.
   - Saves EDA + Tokenizer Fertility summary to `outputs/evaluations/phase0_data_eda.json`.
   - Runs a 5-sentence end-to-end sanity check of `LexicalEvaluator` (and optional `GEMBAESAJudge` ping if Ollama/API reachable) saving `outputs/evaluations/phase0_sanity_check.json`.
2. `notebooks/00_Setup_Data_and_WMT26_Evaluator.ipynb`:
   - Clean, pedagogical notebook (`RUN_IN_NOTEBOOK = False` default loading cached `outputs/evaluations/phase0_data_eda.json` and `data/*.parquet`).
   - Displays hardware telemetry, `D1` vs `D2` vs `D3` comparison table (size, provenance mix, mean LaBSE score, TTR), interactive Plotly length distribution & LaBSE violin plots, Tokenizer Fertility bar chart across `M1/M2/M3`, Challenge Set sample previews, and WMT26 evaluator sanity check output.
3. Run `python scripts/run_phase0_data.py --mode smoke` and execute `Notebook 00` via `nbconvert` to confirm zero errors, then mark B0.8 `done` in `PROGRESS.json`.
```
