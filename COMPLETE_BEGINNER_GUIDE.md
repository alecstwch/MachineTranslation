# Complete Beginner's Guide to Our Machine Translation Study
## Bulgarian (`bul_Cyrl`) → Romanian (`ron_Latn`) — Everything Explained From Scratch

> **Who is this guide for?** Anyone with **zero prior background in Machine Translation or AI**. Every concept starts with a plain-English, real-world analogy first, and introduces the technical term in parentheses so you can both understand the big picture and speak fluently during a university defense.

---

## Table of Contents

1. [What Is Machine Translation & What Question Are We Answering?](#1-what-is-machine-translation--what-question-are-we-answering)
2. [How Our Data Was Built & Why (`D1`, `D2`, `D3`, and Test Sets)](#2-how-our-data-was-built--why-d1-d2-d3-and-test-sets)
3. [The Three AI Models Compared (`M1` vs. `M2` vs. `M3`) — Structural & Functional Deep Dive](#3-the-three-ai-models-compared-m1-vs-m2-vs-m3--structural--functional-deep-dive)
4. [How We Taught the Models (`L0`, `L1`, `L2`, `L3`) & Fair Rules](#4-how-we-taught-the-models-l0-l1-l2-l3--fair-rules)
5. [What Is an Inference Harness (`H0` vs. `H1`)?](#5-what-is-an-inference-harness-h0-vs-h1)
6. [How We Graded Translations (All Performance Metrics Explained Simply)](#6-how-we-graded-translations-all-performance-metrics-explained-simply)
7. [Stress-Testing the Graders (The 5 WMT26 Challenge Sets & Meta-Evaluation)](#7-stress-testing-the-graders-the-5-wmt26-challenge-sets--meta-evaluation)
8. [How We Decided "Who Deserves the Credit?" (Statistics, ANOVA & Shapley $R^2$)](#8-how-we-decided-who-deserves-the-credit-statistics-anova--shapley-r2)
9. [Walkthrough of All 7 Experiments & Notebooks (`00`–`07`)](#9-walkthrough-of-all-7-experiments--notebooks-0007)
10. [Hardware Profiles (`--tier standard` vs. `--tier large`) & Engineering Lessons](#10-hardware-profiles---tier-standard-vs---tier-large--engineering-lessons)
11. [Teacher Defense Q&A — Likely Professor Questions & Clear Answers](#11-teacher-defense-qa--likely-professor-questions--clear-answers)

---

## 1. What Is Machine Translation & What Question Are We Answering?

**Machine Translation (MT)** is teaching a computer to translate text from one human language (the **source language**, here **Bulgarian**, written in the Cyrillic alphabet, code `bul_Cyrl`) into another human language (the **target language**, here **Romanian**, written in the Latin alphabet, code `ron_Latn`).

### Why Bulgarian → Romanian (Direct, No English Pivot)?
Most commercial translators secretly translate Bulgarian → English → Romanian (called **pivoting**). That introduces double errors and loses shared Balkan idioms and grammar. Our study translates **directly from Bulgarian to Romanian**, which is challenging because:
- They use **two different alphabets** (Cyrillic `България` → Latin `Bulgaria`).
- They belong to **two different language families** (South Slavic vs. Eastern Romance), yet share regional vocabulary and grammar features (the Balkan Sprachbund).

### The Core Debate: What Actually Makes an AI Translator Great?
Imagine a student learning to translate Bulgarian into Romanian. If the student gets a great score on an exam, **what deserves the credit?**
1. **Genetics / Nature (`Model`, $M$):** The student's innate brain architecture—e.g., a specialist translation brain (`M1`) vs. a general-purpose multilingual brain (`M2`, `M3`).
2. **Learning Recipe / Nurture (`Recipe`, $L$):** The teaching method—did they take the exam cold (`L0`), skim flashcards (`L1`), study easy-to-hard with deep practice (`L2`), or outline the sentence structure before translating (`L3`)?
3. **Environment / Textbooks (`Data`, $D$):** The study material—a giant messy pile of 30,000 scraped sentences (`D1`), a cleaned 15,000-sentence textbook (`D2`), or a tiny 7,500-sentence gold-standard anthology (`D3`)?
4. **Exam Strategy (`Harness`, $H$):** Writing the first answer that comes to mind (`H0`) vs. writing a draft, proofreading it for mistakes, and submitting a polished version (`H1`)?

```mermaid
flowchart LR
    G["Genetics (M)<br/>M1: NLLB-200<br/>M2: Qwen2.5<br/>M3: Gemma 4"] --> SYS["Trained MT System"]
    L["Learning Recipe (L)<br/>L0 -> L1 -> L2 -> L3"] --> SYS
    E["Environment / Data (D)<br/>D1 (Raw) vs D2 (Clean) vs D3 (Gold)"] --> SYS
    SYS --> H["Inference Harness (H)<br/>H0 (1-Pass) vs H1 (2-Pass Proofread)"]
    H --> EVAL["WMT26 Grading Suite<br/>Lexical + Neural + LLM Judge"]
    EVAL --> ATTR["ANOVA + Shapley R2<br/>Fair Credit Attribution"]
```

Our project systematically varies **one factor at a time** (Experiments 1–3), then **two factors together** (Experiments 4–6) to see if they amplify each other, and finally combines **all 24 unique systems** (Experiment 7) to split the credit fairly.

---

## 2. How Our Data Was Built & Why (`D1`, `D2`, `D3`, and Test Sets)

An AI translator learns from **parallel sentences** (pairs of the same sentence in Bulgarian and Romanian). The central debate in modern AI is **Quantity vs. Quality**: is a huge messy dataset better than a small, spotless one?

### Our Three Training Datasets (`D1` vs. `D2` vs. `D3`)

| Dataset | Full-Scale Size | Smoke-Mode Size | How It Was Built (Plain English) | What It Tests |
| :--- | :---: | :---: | :--- | :--- |
| **`D1` (Raw Volume)** | 30,000 pairs | 400 pairs | Raw web-scraped pairs (`OPUS`) with minimal filtering—contains some mistranslations, length mismatches, and noise. | Does sheer volume win even if the textbook has typos? |
| **`D2` (Heuristic Hygiene)** | 15,000 pairs | 200 pairs | Cleaned with fast rules: remove empty lines, extreme length ratios, duplicate pairs, and wrong-alphabet text (Cyrillic in Romanian or Latin in Bulgarian). | How much does basic "common-sense cleaning" help? |
| **`D3` (Gold Curated)** | 7,500 pairs | 100 pairs | **4× smaller than `D1`!** Every pair is scored for meaning match using `LaBSE` (a multilingual sentence-meaning encoder), then selected greedily to maximize vocabulary variety (**Type-Token Ratio / TTR**). | Can a tiny, diverse, spotless anthology beat 4× more raw data? |

```mermaid
flowchart TD
    RAW["Raw Parallel Pool (OPUS + Europarl)"] --> DEDUP["Strict Train/Test Deduplication<br/>(Zero Overlap with Test Sets)"]
    DEDUP --> D1["D1: Raw Volume<br/>(30k full / 400 smoke)"]
    DEDUP --> CLEAN["Heuristic Hygiene Filter<br/>(Length Ratio, Script Check, LangID)"]
    CLEAN --> D2["D2: Cleaned Standard<br/>(15k full / 200 smoke)"]
    D2 --> LABSE["LaBSE Semantic Alignment<br/>+ Greedy TTR Diversity"]
    LABSE --> D3["D3: Gold Anthology<br/>(7.5k full / 100 smoke)"]
```

### Two Critical Scientific Guardrails in Our Data Pipeline
1. **Zero Train/Test Leakage (No Cheating on the Exam):** Before creating `D1`, `D2`, or `D3`, we normalize every Bulgarian sentence (lowercase, strip extra spaces) and **delete any training sentence that appears in our test sets**. That guarantees the model never memorizes exam answers.
2. **Zero Metric Circularity (No Grading With the Same Ruler You Filtered With):** We used **`LaBSE`** to curate `D3`, and we **never** used `COMET-22`, `BERTScore`, or `GEMBA-ESA` to filter training data. If you filter training data with `COMET-22` and then grade the model with `COMET-22`, you are gaming the metric rather than measuring true translation quality.

### Our Two Test Sets (In-Domain vs. Out-of-Domain)
- **In-Domain Test (`opus_indomain_test.parquet`):** Sentences from the same source distribution as training (like taking a quiz from the same textbook).
- **Out-of-Domain Test (`flores200_devtest.parquet`):** High-quality Wikipedia/news sentences from Meta's FLORES-200 benchmark (like taking a real-world exam on unseen topics).

---

## 3. The Three AI Models Compared (`M1` vs. `M2` vs. `M3`) — Structural & Functional Deep Dive

We selected three fundamentally different AI "brains" so we can compare **specialist translation architectures** against **general-purpose Large Language Models (LLMs)**.

### Structural Comparison Diagram

```mermaid
flowchart TB
    subgraph M1["M1: NLLB-200 (Encoder-Decoder / Seq2Seq)"]
        direction LR
        BG1["Bulgarian Input<br/>(bul_Cyrl tag)"] --> ENC["Bidirectional Encoder<br/>Reads whole sentence at once"]
        ENC --> XATT["Cross-Attention Bridge<br/>Aligns BG words to RO words"]
        XATT --> DEC1["Autoregressive Decoder<br/>Writes Romanian (ron_Latn)"]
    end

    subgraph M2["M2: Qwen2.5-3B-Instruct (Causal Decoder-Only LLM)"]
        direction LR
        P2["Prompt + Bulgarian<br/>'Translate BG to RO...'"] --> DEC2["Causal Transformer Decoder<br/>Reads left-to-right, predicts next token"]
        DEC2 --> RO2["Romanian Output"]
    end

    subgraph M3["M3: Gemma-4-E4B-it (Multimodal Causal LLM)"]
        direction LR
        VIS["Vision & Audio Towers<br/>(Frozen during MT)"] -.-> DEC3
        P3["Chat Template Prompt<br/>&lt;start_of_turn&gt;user..."] --> DEC3["Causal Text Decoder<br/>(LoRA scoped to text layers only)"]
        DEC3 --> RO3["Romanian Output"]
    end
```

### Side-by-Side Functional & Structural Characteristics

| Characteristic | `M1`: NLLB-200 (`facebook/nllb-200-distilled-600M` / `1.3B`) | `M2`: Qwen2.5 (`Qwen/Qwen2.5-3B-Instruct` / `7B`) | `M3`: Gemma 4 (`google/gemma-4-E4B-it` / `12B`) |
| :--- | :--- | :--- | :--- |
| **Architecture Family** | **Encoder-Decoder (Seq2Seq)** (`M2M100` family) | **Decoder-Only Causal LLM** | **Multimodal Decoder-Only Causal LLM** (Text + Vision + Audio towers) |
| **How It Reads Input** | **Bidirectional Encoder:** Sees the *entire* Bulgarian sentence forward and backward before writing word 1 of Romanian. | **Unidirectional (Causal):** Reads the instruction prompt + Bulgarian sentence left-to-right and continues generating Romanian. | **Unidirectional (Causal) with Chat Template:** Expects `<start_of_turn>user ... <end_of_turn><start_of_turn>model` turn markers. |
| **Original Purpose** | Built **exclusively** for translating between 200 languages (including Bulgarian and Romanian). | Built as a general-purpose conversational AI assistant (coding, math, reasoning, multilingual). | Google's 2026 compact multimodal multilingual assistant (strong European language fluency). |
| **How Language Is Specified** | Hard-coded language token IDs (`src_lang="bul_Cyrl"`, `tgt_lang="ron_Latn"` forced as first output token). | Natural-language English instruction prompt (`"Translate Bulgarian to Romanian..."`). | Chat-templated instruction prompt requesting *only* the Romanian translation (no conversational preamble). |
| **Speed & Memory (RTX 4070 8GB)** | **Fastest (~2s/sentence)**, ~1.2 GB VRAM. | **Medium (~10–20s/sentence)**, ~3.5 GB VRAM in 4-bit. | **Heaviest (~12–30s/sentence)**, ~15.5 GB total footprint (spills into shared RAM on 8 GB laptop; fits easily on 32 GB V100). |
| **LoRA Target Modules** | `L1`: `q_proj, v_proj`<br/>`L2/L3`: `q_proj, k_proj, v_proj, out_proj, fc1, fc2` | `L1`: `q_proj, v_proj`<br/>`L2/L3`: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | Same as `M2`, **regex-scoped strictly to `language_model.layers`** so vision/audio `Gemma4ClippableLinear` layers are untouched. |
| **Observed Strengths in Our Real Runs** | Grammatically clean Romanian, very fast, high `COMET-22` (`0.9069`) because it uses natural synonyms (`"oamenii de știință"`). | Strong instruction following, highest exact-word `BLEU` (`53.67` in `M2_L3_D3`), fits comfortably in 8 GB VRAM. | **Highest semantic quality (`COMET-22 = 0.9286`)** once pad-masking, chat template, and preamble filtering were fixed! |
| **Observed Weaknesses** | Lower lexical `BLEU` when it chooses valid synonyms that differ from the reference; smaller world knowledge. | Occasional slight hallucinations (`"bărbații"` instead of `"cercetătorii"`). | Sensitive to prompt formatting (emits polite English preambles like *"Here are a few options..."* if not constrained); heavy on 8 GB VRAM. |

---

## 4. How We Taught the Models (`L0`, `L1`, `L2`, `L3`) & Fair Rules

### First: What Are 4-Bit Quantization and LoRA?
- **4-Bit Quantization (NF4):** Normally each number ("weight") inside a neural network takes 16 bits of GPU memory. Compressing those numbers down to 4 bits shrinks a 3-billion-parameter model from ~6 GB to ~2 GB so it fits on a laptop GPU with almost no quality loss.
- **LoRA (Low-Rank Adaptation):** Instead of rewriting all 3 billion weights during training (which would require massive GPUs), we **freeze** the original brain and attach tiny trainable "sticky-note" matrices (less than 1% of the model's size) onto specific layers.

### Our Four Progressive Learning Recipes (`L0` → `L1` → `L2` → `L3`)

| Recipe | Plain-English Analogy | Technical Mechanism | What Changes From Previous Stage? |
| :--- | :--- | :--- | :--- |
| **`L0` (Zero-Shot)** | Taking the exam with **zero studying**. | Pretrained base model directly translates with no fine-tuning. | Baseline starting point. |
| **`L1` (Restricted LoRA)** | Skimming flashcards in random order. | **Attention-only LoRA** (`r=4`, `lora_alpha=8`), targeting only `q_proj` and `v_proj` on randomly shuffled data. | Tiny parameter budget; tests minimal adaptation. |
| **`L2` (Curriculum QLoRA)** | Studying **easy sentences first, then hard ones**, with deeper note-taking. | **Full-module QLoRA** (`r=16`, `lora_alpha=32`), unlocking MLP/feed-forward layers + **2-Stage Competence Curriculum** (sorted by sentence length & word rarity: easiest 50% first, then full set). | 4× larger adapter rank + MLP plasticity + easy-to-hard ordering. |
| **`L3` (Intermediate State + ORPO)** | Outlining key facts (names, numbers, clauses) **before** writing the translation, plus comparing good vs. bad answers. | **Intermediate Morpho-Syntactic Bridge** (`BG → [Entities \| Numbers \| Clauses \| TargetWords] → RO`) + **ORPO/DPO Preference Alignment** (teaching the model to prefer complete translations over truncated/omission-prone drafts). | Explicitly changes the **intermediate input-output representation** to prevent dropped numbers and clauses. |

### Concrete Example of `L3`'s Intermediate State Bridge
- **Input (Bulgarian):** `В 2026 година учените от България представиха нов доклад за наука номер 0.`
- **Intermediate Bridge (`extract_morpho_syntactic_bridge`):** `[Entities: България | Numbers: 2026, 0 | Clauses: 1 | TargetWords: 12]`
- **Output (Romanian):** `În anul 2026, cercetătorii din Bulgaria au prezentat un nou raport despre știință numărul 0.`

### Hyperparameter Fairness ("No LR Trap")
To ensure no model or recipe wins unfairly because it got a better learning rate or bigger batch size, **every fine-tuning run locks the exact same optimizer rules**:
- `learning_rate = 2e-4` (`5e-5` for preference alignment), `cosine` learning-rate decay, `5%` warmup (`warmup_steps = 0.05`), `effective_batch_size = 32`, `max_grad_norm = 1.0`, `lora_alpha = 2 * r`, `max_seq_length = 256`, and `seed = 42`.

---

## 5. What Is an Inference Harness (`H0` vs. `H1`)?

An **Inference Harness** is the *wrapper workflow* used at test time (after training is already finished) to get an answer out of the model—without changing a single weight in the model!

```mermaid
flowchart LR
    subgraph H0["H0: Single-Pass Greedy Decoding"]
        S0["Bulgarian Source"] --> M0["Model (1 Pass)"] --> OUT0["Final Romanian Translation"]
    end

    subgraph H1["H1: 2-Pass WMT26 Self-Refinement Harness"]
        S1["Bulgarian Source"] --> P1["Pass 1: Draft Translation"]
        P1 --> DRAFT["Draft (RO)"]
        S1 --> AUDIT["Pass 2: Self-Audit Prompt<br/>Check (1) Omitted numbers/clauses<br/>(2) Untranslated Cyrillic<br/>(3) Romanian grammar"]
        DRAFT --> AUDIT
        AUDIT --> OUT1["Refined Final Translation"]
    end
```

- **`H0` (1-Pass Greedy):** Fast, single forward pass. Picks the highest-probability next token (with `repetition_penalty=1.15` to prevent loops).
- **`H1` (2-Pass Self-Refinement):** Takes the Pass-1 draft and asks the model to proofread it against the Bulgarian source for 3 concrete error types (omissions, Cyrillic leaks, grammar).
  - **Trade-off observed in our real runs:** On `Qwen2.5-3B` (`Exp 2`), `L3+H1` achieved the **highest semantic `COMET-22` (`0.8757`)** while slightly lowering exact-word `BLEU` (`43.97`) because proofreading paraphrases phrasing. On `Gemma 4 IT` (`Exp 4`), Pass-2 sometimes replied in English meta-commentary instead of pure Romanian—a great real-world demonstration that inference harnesses must be carefully tailored to chat-tuned models!

---

## 6. How We Graded Translations (All Performance Metrics Explained Simply)

Why do we use **six different metrics** instead of just one? Because no single metric catches every kind of translation mistake!

| Metric | Family | Plain-English Intuition | Scale | What It Catches Best / Blind Spot |
| :--- | :--- | :--- | :---: | :--- |
| **`BLEU`** (`tok:13a`) | Lexical (Word Overlap) | Counts how many 1-, 2-, 3-, and 4-word phrases match the human reference word-for-word. | `0–100` | Fast & standard, **but** unfairly punishes valid synonyms (e.g., `"oamenii de știință"` vs. `"cercetătorii"`). |
| **`chrF` / `chrF++`** | Lexical (Character Overlap) | Compares overlapping 6-character chunks (`chrF`) plus word pairs (`chrF++`). | `0–100` | Much fairer for Romanian's rich word endings (`cercetător` / `cercetătorii`), still blind to synonyms. |
| **`BERTScore F1`** | Neural (Embeddings) | Uses `xlm-roberta-large` to compare the *meaning* of each translated word against the reference. | `0.0–1.0` | Recognizes valid synonyms; less sensitive to subtle mistranslated numbers. |
| **`COMET-22`** | Neural (Trained on Human Scores) | An AI grader (`Unbabel/wmt22-comet-da`) trained on thousands of human translation judgments using Source + Hypothesis + Reference. | `0.0–1.0` | **Gold-standard neural metric**; in our `Exp 1` & `Exp 5`, it properly rewarded `NLLB-200` (`0.9069`) and `Gemma 4` (`0.9286`) for natural Romanian synonyms. |
| **`COMETKiwi22`** | Reference-Free Neural QE | Same idea as `COMET-22`, **but grades without needing a human reference** (Source + Hypothesis only). | `0.0–1.0` | Crucial for real-world deployment where no human reference exists. |
| **`GEMBA-ESA` (WMT26 2-Stage LLM Judge)** | LLM-as-a-Judge | **Stage 1:** Highlights exact `minor` / `major` error spans in the translation.<br/>**Stage 2:** Assigns a holistic `0–100` quality score (**cESA**) conditioned on Stage 1 spans, plus **Error-Free %** (`Task 3`). | `0–100` | Most interpretable (explains *where* and *why* a translation failed); also supports `Task 1 → 2` formula: $\max(0, 100 - 10 \cdot N_{\text{major}} - 2.5 \cdot N_{\text{minor}})$. |

---

## 7. Stress-Testing the Graders (The 5 WMT26 Challenge Sets & Meta-Evaluation)

Following the official **WMT26 Shared Task (`2026.wmt-main.49.pdf`)**, we don't just trust our automatic graders blindly—we **audit the graders themselves**:

1. **The 5 WMT26 Task 4 Challenge Sets (`src/challenge_sets.py`):**
   - **`QEbreak`:** Tests whether a metric penalizes *missing* information (omissions) and *hallucinated* information (additions) equally, plus a numeric contradiction control (`2026` → `2033`).
   - **`GAMBIT+`:** Tests for occupational gender bias in Romanian (`Medicul` vs. `Doctorița`, `Inginerul` vs. `Inginera`).
   - **`LIGATUR`:** Tests whether sneaky invisible zero-width Unicode characters or look-alike Cyrillic homoglyphs (`а` vs. `a`) fool the metric.
   - **`FECE`:** Tests whether a metric rewards *genuine error correction* over *superficial fluent polishing* that leaves a factual mistake intact.
   - **`AGGREE`:** Automatically mines real test sentences where `BLEU` and `chrF`/`cESA` disagree the most so humans can inspect *why* metrics disagree.
2. **WMT26 Meta-Evaluation (`src/wmt26_meta.py` & `run_surrogate_meta_eval.py`):**
   - **Task 1 `MPP` (Macro/Micro Precision-Recall F1):** Measures how accurately our judge's error spans overlap with surrogate gold spans (`minor = 0.25`, `major = 1.0`).
   - **Task 2 `PDP` & `SPA`:** Pairwise Difference Pearson (`PDP`) and Soft Pairwise Accuracy (`SPA`, 1,000 permutation draws) measure whether the metric ranks systems in the same order as gold judgments.
   - **Task 3 `MCC × 100` & Figure 4 Threshold Sweep:** Matthews Correlation Coefficient for binary "Error-Free vs. Has Errors" classification across score thresholds (`0..100`, default `>= 85`).
   - **Anti-Self-Preference Audit:** Checks whether a Gemma-family judge unfairly favors `M3` (Gemma 4) over `M2` (Qwen2.5) by comparing against an independent **Cross-Family Surrogate Gold** judge.

---

## 8. How We Decided "Who Deserves the Credit?" (Statistics, ANOVA & Shapley $R^2$)

Once we have scores for all 24 systems, how do we know whether a 2-point difference is real or just luck—and how much credit belongs to `Model`, `Recipe`, `Data`, and `Harness`?

- **Paired Bootstrap Resampling (`paired_bootstrap_resampling`):** Randomly resamples the 50 test sentences 2,000 times with replacement and checks if System A beats System B in ≥95% of draws ($p \le 0.05$).
- **WMT Greedy Clustering (`wmt_greedy_clustering`):** Groups systems that are *statistically indistinguishable* into the same rank cluster (just like official WMT leaderboards).
- **Two-Way & Multi-Way ANOVA (`fit_multiway_anova`):** Measures how much variance each factor explains ($F$-statistic, $p$-value, and partial $\eta_p^2$) and whether two factors **interact** (e.g., does `Recipe × Data` have a synergy?).
- **Exact 16-Subset Shapley $R^2$ Variance Attribution (`compute_shapley_variance_attribution`):** Borrowed from cooperative game theory! Because there are 4 factors (`Model`, `Recipe`, `Data`, `Harness`), there are $2^4 = 16$ possible subsets of factors. Shapley $R^2$ computes the average marginal increase in explained variance ($R^2$) when each factor joins every possible subset, guaranteeing a **mathematically fair, order-independent credit split** summing to 100% of explained variance.

---

## 9. Walkthrough of All 7 Experiments & Notebooks (`00`–`07`)

| Notebook | Experiment | What Was Held Constant | What Was Varied | Key Real-GPU Finding (`--tier standard` Smoke) |
| :--- | :--- | :--- | :--- | :--- |
| **Notebook 00** | Phase 0 Setup | — | `D1` / `D2` / `D3` + 5 Challenge Sets | Zero train/test leakage verified; `D3` has highest `LaBSE` alignment (`0.9102`) & `TTR` (`0.1280`). |
| **Notebook 01** | **Exp 3** (Environment) | `M2`, `L1`, `H0` | `D1` (400) vs. `D2` (200) vs. `D3` (100) | **Quality beats 4× volume:** `D3` beats `D1` by `+2.75` In-Domain BLEU (`31.29` vs. `28.54`) and leads OOD `chrF` (`73.15`). |
| **Notebook 02** | **Exp 1** (Genetics) | `L1`, `D2`, `H0` | `M1` vs. `M2` vs. `M3` | `M3` (Gemma 4) achieves highest `COMET-22` (`0.9274`), `M1` (NLLB-200) is `0.9069` at 10× speed, `M2` leads exact `BLEU` (`52.36`). |
| **Notebook 03** | **Exp 2** (Learning) | `M2`, `D2` | `L0 → L1 → L2 → L3 → L3+H1` | `L1` gives a significant jump over `L0` (`p=0.021`); `L3+H1` achieves highest semantic `COMET-22` (`0.8757`). |
| **Notebook 04** | **Exp 5** (`M × D`) | `L1`, `H0` | `M1/M2/M3 × D1/D2/D3` (9 systems) | `Model` main effect is highly significant (`F=51.17`, `p=0.0`); `M3_L1_D3` peaks at `COMET-22 = 0.9286`. |
| **Notebook 05** | **Exp 6** (`L × D`) | `M2`, `H0` | `L1/L2/L3 × D1/D2/D3` (9 systems) | Tests noise amplification vs. recipe rescue across `D1`/`D2`/`D3`; `M2_L3_D3` reaches `BLEU = 53.67`, `chrF = 75.58`. |
| **Notebook 06** | **Exp 4** (`M × L`) | `D3` | `M1/M2/M3 × L1/L2/L3/L3+H1` (12 systems) | Tests architecture plasticity on gold `D3`; shows how `H1` affects Seq2Seq vs. Causal LLMs differently. |
| **Notebook 07** | **Exp 7** (Grand Synthesis) | — | All 24 unique systems | `M2_L3_D3` ranks #1 overall (`chrF=75.58`); Total $R^2 = 0.4682$ (`Harness 54.18%`, `Model 27.84%`, `Recipe 12.54%`, `Data 5.43%`). |

---

## 10. Hardware Profiles (`--tier standard` vs. `--tier large`) & Engineering Lessons

Our codebase automatically detects which GPU it is running on via `src/hardware.py`:
- **Laptop (`LAPTOP_RTX4070_8GB`, `--tier standard`):** Uses `bfloat16`, 4-bit NF4 quantization, and `sdpa` (with `eager` auto-selected for `Gemma 4`). Every artifact is tagged `_standard` (`*_standard.json`, `*_standard.jsonl`, `*_standard.png`).
- **Workstation (`WORKSTATION_3xV100_32GB`, `--tier large`):** V100 GPUs (SM 7.0) do **not** support `bfloat16` or FlashAttention-2, so `src/hardware.py` automatically switches to `float16`, `eager` attention, and activates our `float32` LayerNorm/RMSNorm stability guard for Gemma 4. Artifacts are tagged `_large` so laptop and workstation runs **never overwrite each other**.

For the full chronological record of every real-world engineering bug we diagnosed and fixed (such as `transformers 5.x` `warmup_steps`, `COMET-22` tuple unpacking, Gemma 4 `-100` pad-masking, chat templates, and preamble filtering), see [ENGINEERING_CHANGELOG.md](file:///c:/Users/Alecs/Documents/FMI%202025-2027/an2/sem1/MachineTranslation/Labs/personal%20project/ENGINEERING_CHANGELOG.md).

---

## 11. Teacher Defense Q&A — Likely Professor Questions & Clear Answers

**Q1: Why didn't you translate Bulgarian → English → Romanian (pivoting)?**  
*Answer:* Pivoting compounds translation errors across two steps and erases shared Balkan syntactic/lexical structures. Direct `bul_Cyrl → ron_Latn` translation preserves nuance and tests true cross-script, cross-family transfer.

**Q2: Why didn't you use `COMET-22` or `COMETKiwi22` to filter your `D3` gold dataset?**  
*Answer:* That would cause **metric circularity** (data leakage into the evaluator). By curating `D3` strictly with `LaBSE` cosine similarity + greedy TTR diversity, our evaluation metrics (`BLEU`, `chrF`, `BERTScore`, `COMET-22`, `GEMBA-ESA`) remain 100% independent.

**Q3: Why did `M1` (`NLLB-200`) have lower `BLEU` (`42.27`) than `M2` (`52.36`) in Exp 1, yet higher `COMET-22` (`0.9069` vs. `0.8662`)?**  
*Answer:* `NLLB-200` produced completely accurate Romanian synonyms (`"oamenii de știință"` and `"nr."`) instead of the reference's exact words (`"cercetătorii"` and `"numărul"`). Lexical `BLEU` penalizes synonyms, whereas neural `COMET-22` recognizes semantic equivalence—a textbook demonstration of why WMT26 recommends neural + LLM evaluation alongside lexical metrics.

**Q4: Why did `Data` only explain `5.43%` of variance in the `standard` smoke Grand Synthesis, whereas `Harness` explained `54.18%`?**  
*Answer:* Two clear reasons: (1) In `smoke` mode, each model trains for only **10 gradient steps on 64 examples**, so models stay close to their pretrained weights; in `--mode full` (30k/15k/7.5k examples for full epochs on the 3× V100), `Data`'s main effect will be much larger. (2) `M3_L3_D3_H1` emitted English meta-commentary on the Pass-2 audit prompt, creating a large outlier drop for `H1` that inflated `Harness` variance in the 24-system OLS regression.

**Q5: How did you fix Gemma 4 (`M3`) when it initially collapsed to `1.70 BLEU`?**  
*Answer:* Inspecting the raw `.jsonl` predictions revealed greedy repetition loops caused by three bugs: (1) unmasked `<pad>` tokens in causal LM loss (fixed by setting `attention_mask == 0` labels to `-100`), (2) missing chat template for `-it` instruction-tuned Gemma 4, and (3) no `repetition_penalty` + `splitlines()[0]` truncating after English preambles. Fixing all three lifted Gemma 4 from `1.70 BLEU` to **`50.47 BLEU` and `0.9286 COMET-22`**!
