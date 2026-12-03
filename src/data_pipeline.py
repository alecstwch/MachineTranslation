"""Bulgarian (bul_Cyrl) -> Romanian (ron_Latn) data curation pipeline.

Implements Factor 3 (Environment: Data Volume vs. Curation Quality) with:
- Multi-source ingestion: noisy OPUS pool for D1 + cleaner parallel corpora
  (Europarl / Tatoeba / NLLB) mixed into D2/D3.
- Strict normalized source deduplication & zero train/test leakage guard.
- Zero-circularity D3 curation using strictly `sentence-transformers/LaBSE`
  cosine similarity + greedy Type-Token Ratio (TTR) lexical diversity
  (NEVER COMET-22, COMETKiwi22, BERTScore, or GEMBA-ESA).
- FLORES-200 OOD gold benchmark loader and Tokenizer Fertility / EDA stats.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.hardware import flush_vram, set_all_seeds, vram_safe_execution

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PUNCT_WS_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_MULTI_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


@dataclass(frozen=True)
class SplitSizes:
    """Dataset sizes for smoke vs. full experimental modes."""

    d1: int
    d2: int
    d3: int
    indomain_test: int
    flores_limit: int | None


MODE_SIZES: dict[str, SplitSizes] = {
    "smoke": SplitSizes(d1=400, d2=200, d3=100, indomain_test=50, flores_limit=50),
    "medium": SplitSizes(d1=6_000, d2=3_000, d3=1_500, indomain_test=250, flores_limit=250),
    "full": SplitSizes(d1=30_000, d2=15_000, d3=7_500, indomain_test=500, flores_limit=None),
}


def normalize_source_key(text: str) -> str:
    """Canonicalize a source string for exact cross-split leakage detection."""
    norm = unicodedata.normalize("NFKC", str(text)).lower()
    norm = _PUNCT_WS_RE.sub(" ", norm)
    return _MULTI_WS_RE.sub(" ", norm).strip()


def script_ratios(text: str) -> tuple[float, float]:
    """Return `(cyrillic_ratio, latin_ratio)` over alphabetic characters."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0, 0.0
    cyr = sum(1 for ch in letters if "\u0400" <= ch <= "\u04ff")
    lat = sum(
        1
        for ch in letters
        if ("A" <= ch <= "Z")
        or ("a" <= ch <= "z")
        or ("\u00c0" <= ch <= "\u024f")
        or ("\u0100" <= ch <= "\u017f")
        or ch in "ăâîșțĂÂÎȘȚşţŞŢ"
    )
    n = len(letters)
    return cyr / n, lat / n


def detect_lang_safe(text: str) -> str:
    """Identify language code using `langid` with graceful fallback."""
    try:
        import langid

        code, _ = langid.classify(text)
        return str(code)
    except Exception:
        cyr, lat = script_ratios(text)
        if cyr >= 0.5:
            return "bg"
        if lat >= 0.5:
            return "ro"
        return "unk"


def is_clean_bg_ro_pair(
    src: str,
    tgt: str,
    *,
    min_words: int = 4,
    max_words: int = 80,
    min_ratio: float = 0.6,
    max_ratio: float = 1.6,
    min_script_ratio: float = 0.6,
    use_langid: bool = True,
) -> bool:
    """Deterministic heuristic hygiene filter for D2."""
    if not isinstance(src, str) or not isinstance(tgt, str):
        return False
    if _HTML_TAG_RE.search(src) or _HTML_TAG_RE.search(tgt):
        return False
    if _CTRL_CHAR_RE.search(src) or _CTRL_CHAR_RE.search(tgt):
        return False

    src_words = _WORD_RE.findall(src)
    tgt_words = _WORD_RE.findall(tgt)
    if not (min_words <= len(src_words) <= max_words):
        return False
    if not (min_words <= len(tgt_words) <= max_words):
        return False

    ratio = len(tgt_words) / max(1, len(src_words))
    if not (min_ratio <= ratio <= max_ratio):
        return False

    src_cyr, _ = script_ratios(src)
    _, tgt_lat = script_ratios(tgt)
    if src_cyr < min_script_ratio or tgt_lat < min_script_ratio:
        return False

    if use_langid:
        if detect_lang_safe(src) != "bg" or detect_lang_safe(tgt) != "ro":
            return False

    return True


def enforce_disjoint_splits(
    train_dfs: dict[str, pd.DataFrame],
    test_dfs: dict[str, pd.DataFrame],
    src_col: str = "src",
) -> dict[str, pd.DataFrame]:
    """Remove any train rows whose normalized source overlaps any test split."""
    test_keys: set[str] = set()
    for tdf in test_dfs.values():
        if src_col in tdf.columns:
            test_keys.update(normalize_source_key(x) for x in tdf[src_col].tolist())

    cleaned: dict[str, pd.DataFrame] = {}
    for name, df in train_dfs.items():
        keys = df[src_col].map(normalize_source_key)
        mask = ~keys.isin(test_keys)
        dropped = int((~mask).sum())
        if dropped > 0:
            logger.info("Removed %d train/test overlapping rows from %s", dropped, name)
        cleaned[name] = df.loc[mask].reset_index(drop=True)
    return cleaned


def assert_zero_leakage(
    train_dfs: dict[str, pd.DataFrame],
    test_dfs: dict[str, pd.DataFrame],
    src_col: str = "src",
) -> None:
    """Assert strict zero normalized-source overlap between all train and test splits."""
    test_keys: set[str] = set()
    for tdf in test_dfs.values():
        test_keys.update(normalize_source_key(x) for x in tdf[src_col].tolist())
    for name, df in train_dfs.items():
        overlap = test_keys.intersection(normalize_source_key(x) for x in df[src_col].tolist())
        if overlap:
            raise AssertionError(
                f"Train/test leakage detected in {name}: {len(overlap)} overlapping sources."
            )


def compute_labse_cosine_scores(
    src_texts: Sequence[str],
    tgt_texts: Sequence[str],
    *,
    model_name: str = "sentence-transformers/LaBSE",
    batch_size: int = 64,
    gpu_id: int = 0,
) -> np.ndarray:
    """Compute cross-lingual LaBSE cosine similarity (zero metric circularity)."""
    from sentence_transformers import SentenceTransformer

    with vram_safe_execution("LaBSE_curation", gpu_id=gpu_id):
        model = SentenceTransformer(model_name)
        src_emb = model.encode(
            list(src_texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        tgt_emb = model.encode(
            list(tgt_texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = np.sum(src_emb * tgt_emb, axis=1).astype(np.float32)
        del model
        flush_vram("LaBSE_curation_done", gpu_id=gpu_id)
    return sims


def greedy_ttr_diverse_select(
    df: pd.DataFrame,
    target_n: int,
    *,
    score_col: str = "labse_score",
    tgt_col: str = "tgt",
    alpha_quality: float = 0.5,
) -> pd.DataFrame:
    """Greedily select `target_n` rows maximizing LaBSE quality + marginal lexical diversity.

    At each step, picks the unselected candidate maximizing:
        alpha_quality * norm_labse + (1 - alpha_quality) * (new_types / max(1, n_tokens))
    """
    if len(df) <= target_n:
        return df.reset_index(drop=True)

    work = df.reset_index(drop=True)
    scores = work[score_col].to_numpy(dtype=np.float64)
    s_min, s_max = float(scores.min()), float(scores.max())
    norm_scores = (scores - s_min) / max(1e-8, s_max - s_min)

    token_sets: list[set[str]] = [
        set(w.lower() for w in _WORD_RE.findall(str(t))) for t in work[tgt_col].tolist()
    ]
    token_lens = np.array([max(1, len(ts)) for ts in token_sets], dtype=np.float64)

    selected: list[int] = []
    remaining = set(range(len(work)))
    seen_vocab: set[str] = set()

    for _ in range(target_n):
        best_idx = -1
        best_val = -1e9
        for idx in remaining:
            novelty = len(token_sets[idx] - seen_vocab) / token_lens[idx]
            val = alpha_quality * norm_scores[idx] + (1.0 - alpha_quality) * novelty
            if val > best_val:
                best_val = val
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
        seen_vocab.update(token_sets[best_idx])

    return work.iloc[selected].reset_index(drop=True)


def compute_corpus_ttr(texts: Sequence[str]) -> float:
    """Compute Type-Token Ratio across a list of sentences."""
    tokens = [w.lower() for t in texts for w in _WORD_RE.findall(str(t))]
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def build_d1_d2_d3_from_pools(
    raw_opus_df: pd.DataFrame,
    clean_extra_df: pd.DataFrame | None = None,
    *,
    test_dfs: dict[str, pd.DataFrame] | None = None,
    mode: str = "full",
    seed: int = 42,
    labse_threshold: float = 0.78,
    use_langid: bool = True,
    scorer_fn: Callable[[Sequence[str], Sequence[str]], np.ndarray] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Construct D1 (raw noisy), D2 (heuristic clean), D3 (LaBSE + greedy TTR gold), and in-domain test.

    Args:
        raw_opus_df: DataFrame with columns `['src', 'tgt']` (and optional `'provenance'`).
        clean_extra_df: Optional cleaner parallel corpus (`Europarl`/`Tatoeba`/etc.) mixed into D2/D3.
        test_dfs: Optional external held-out test splits (e.g. FLORES-200) to exclude from training.
        mode: `'smoke'` or `'full'`.
        seed: Random seed (default 42).
        labse_threshold: Minimum LaBSE cosine similarity floor before greedy TTR selection.
        use_langid: Whether to enforce `langid` `bg`/`ro` check in D2.
        scorer_fn: Optional custom similarity scorer `(src_list, tgt_list) -> np.ndarray` (for offline unit tests).

    Returns:
        `(datasets_dict, indomain_test_df)` where `datasets_dict` has keys `D1`, `D2`, `D3`.
    """
    set_all_seeds(seed)
    sizes = MODE_SIZES[mode]

    raw = raw_opus_df.copy()
    if "provenance" not in raw.columns:
        raw["provenance"] = "opus_raw"
    raw = raw[["src", "tgt", "provenance"]].dropna().reset_index(drop=True)

    # Exclude external test splits first
    ext_tests = test_dfs or {}
    raw = enforce_disjoint_splits({"raw": raw}, ext_tests)["raw"]

    # Carve out a clean held-out In-Domain OPUS test split strictly disjoint from D1/D2/D3
    clean_opus_mask = [
        is_clean_bg_ro_pair(s, t, use_langid=use_langid)
        for s, t in zip(raw["src"].tolist(), raw["tgt"].tolist())
    ]
    clean_opus = raw.loc[clean_opus_mask].drop_duplicates(subset=["src"]).reset_index(drop=True)
    n_test = min(sizes.indomain_test, max(1, len(clean_opus) // 5))
    indomain_test = clean_opus.sample(n=n_test, random_state=seed).reset_index(drop=True)
    indomain_test["domain"] = "opus_indomain"

    all_tests = {**ext_tests, "opus_indomain_test": indomain_test}

    # Remove in-domain test sources from raw pool
    raw_train_pool = enforce_disjoint_splits({"raw": raw}, all_tests)["raw"]

    # D1: Raw Noisy Volume (zero filtering)
    d1_n = min(sizes.d1, len(raw_train_pool))
    d1_df = raw_train_pool.sample(n=d1_n, random_state=seed).reset_index(drop=True)

    # D2: Heuristic Hygiene combining OPUS + cleaner parallel corpora
    combined_frames = [raw_train_pool]
    if clean_extra_df is not None and len(clean_extra_df) > 0:
        extra = clean_extra_df.copy()
        if "provenance" not in extra.columns:
            extra["provenance"] = "clean_parallel"
        extra = extra[["src", "tgt", "provenance"]].dropna()
        extra = enforce_disjoint_splits({"extra": extra}, all_tests)["extra"]
        combined_frames.append(extra)

    combined = pd.concat(combined_frames, ignore_index=True)
    d2_mask = [
        is_clean_bg_ro_pair(s, t, use_langid=use_langid)
        for s, t in zip(combined["src"].tolist(), combined["tgt"].tolist())
    ]
    d2_candidates = combined.loc[d2_mask].copy()
    d2_candidates["_norm_src"] = d2_candidates["src"].map(normalize_source_key)
    d2_candidates = d2_candidates.drop_duplicates(subset=["_norm_src"]).drop(columns=["_norm_src"])
    d2_n = min(sizes.d2, len(d2_candidates))
    d2_df = d2_candidates.sample(n=d2_n, random_state=seed).reset_index(drop=True)

    # D3: Zero-Circularity LaBSE + Greedy TTR Diversity Gold
    score_fn = scorer_fn or compute_labse_cosine_scores
    d2_df["labse_score"] = score_fn(d2_df["src"].tolist(), d2_df["tgt"].tolist())
    high_align = d2_df.loc[d2_df["labse_score"] >= labse_threshold].reset_index(drop=True)
    if len(high_align) < sizes.d3:
        high_align = d2_df.sort_values("labse_score", ascending=False).head(
            min(len(d2_df), max(sizes.d3 * 2, sizes.d3))
        )
    d3_n = min(sizes.d3, len(high_align))
    d3_df = greedy_ttr_diverse_select(high_align, target_n=d3_n, score_col="labse_score")

    datasets_dict = {"D1": d1_df, "D2": d2_df, "D3": d3_df}
    assert_zero_leakage(datasets_dict, all_tests)
    return datasets_dict, indomain_test


def _download_opus_moses_pairs(
    url: str,
    provenance: str,
    cache_dir: Path,
    max_rows: int,
) -> list[dict[str, str]]:
    """Download and cache an official OPUS Moses `bg-ro.txt.zip` archive and extract parallel lines."""
    import io
    import zipfile

    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / f"{provenance}_bg_ro.zip"
    if not zip_path.exists():
        logger.info("Downloading official OPUS archive %s -> %s", url, zip_path)
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with zip_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)

    rows: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        bg_name = next((n for n in names if n.endswith(".bg")), None)
        ro_name = next((n for n in names if n.endswith(".ro")), None)
        if not bg_name or not ro_name:
            raise RuntimeError(f"OPUS zip {zip_path} missing .bg/.ro files: {names}")
        with io.TextIOWrapper(zf.open(bg_name), encoding="utf-8", errors="replace") as f_bg, \
             io.TextIOWrapper(zf.open(ro_name), encoding="utf-8", errors="replace") as f_ro:
            for s, t in zip(f_bg, f_ro):
                s_c, t_c = s.strip(), t.strip()
                if s_c and t_c:
                    rows.append({"src": s_c, "tgt": t_c, "provenance": provenance})
                if len(rows) >= max_rows:
                    break
    return rows


def load_bg_ro_pools_hf(
    *,
    max_opus_raw: int = 80_000,
    max_clean_extra: int = 30_000,
    seed: int = 42,
    cache_root: str | Path = "data/raw_cache",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download genuine Bulgarian->Romanian parallel pools (OPUS OpenSubtitles/QED + HF Europarl).

    Caches downloaded OPUS archives under `data/raw_cache/opus/` so subsequent runs are instant.
    """
    from datasets import load_dataset

    cache_dir = Path(cache_root) / "opus"
    opus_rows: list[dict[str, str]] = []
    for url, prov in [
        ("https://object.pouta.csc.fi/OPUS-QED/v2.0a/moses/bg-ro.txt.zip", "opus_qed"),
        ("https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/bg-ro.txt.zip", "opus_subtitles"),
    ]:
        if len(opus_rows) >= max_opus_raw:
            break
        try:
            need = max_opus_raw - len(opus_rows)
            fetched = _download_opus_moses_pairs(url, prov, cache_dir, max_rows=need)
            opus_rows.extend(fetched)
            logger.info("Loaded %d rows from %s (total opus=%d)", len(fetched), prov, len(opus_rows))
        except Exception as exc:
            logger.warning("Could not load OPUS archive %s: %s", prov, exc)

    clean_rows: list[dict[str, str]] = []
    try:
        ds = load_dataset("Helsinki-NLP/europarl", "bg-ro", split="train", streaming=True)
        for row in ds:
            tr = row.get("translation", row)
            s = tr.get("bg") or ""
            t = tr.get("ro") or ""
            if s and t:
                clean_rows.append({"src": str(s), "tgt": str(t), "provenance": "europarl"})
            if len(clean_rows) >= max_clean_extra:
                break
        logger.info("Loaded %d rows from Helsinki-NLP/europarl (bg-ro)", len(clean_rows))
    except Exception as exc:
        logger.warning("Could not load Helsinki-NLP/europarl (bg-ro): %s", exc)

    # If OPUS Moses archives were temporarily unreachable but Europarl succeeded, split Europarl
    # cleanly so we still use 100% genuine human BG->RO sentences.
    if len(opus_rows) < 100 and len(clean_rows) >= 500:
        half = len(clean_rows) // 2
        opus_rows = [{**r, "provenance": "europarl_raw_pool"} for r in clean_rows[:half]]
        clean_rows = clean_rows[half:]

    set_all_seeds(seed)
    return pd.DataFrame(opus_rows), pd.DataFrame(clean_rows)


def load_flores200_bg_ro(
    mode: str = "full",
    cache_root: str | Path = "data/raw_cache",
) -> pd.DataFrame:
    """Load genuine FLORES-200 `devtest` (`bul_Cyrl` -> `ron_Latn`, 1,012 human OOD pairs).

    Downloads and caches Meta's official ungated `flores200_dataset.tar.gz` archive under
    `data/raw_cache/flores200/` so it works reliably on `datasets 4.x` without `.py` scripts.
    """
    import tarfile

    import requests

    flores_dir = Path(cache_root) / "flores200"
    flores_dir.mkdir(parents=True, exist_ok=True)
    bg_file = flores_dir / "bul_Cyrl.devtest"
    ro_file = flores_dir / "ron_Latn.devtest"

    if not (bg_file.exists() and ro_file.exists()):
        tar_path = flores_dir / "flores200_dataset.tar.gz"
        if not tar_path.exists():
            url = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
            logger.info("Downloading official Meta FLORES-200 archive -> %s", tar_path)
            resp = requests.get(url, timeout=120, stream=True)
            resp.raise_for_status()
            with tar_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("devtest/bul_Cyrl.devtest"):
                    f = tf.extractfile(member)
                    if f is not None:
                        bg_file.write_bytes(f.read())
                elif member.name.endswith("devtest/ron_Latn.devtest"):
                    f = tf.extractfile(member)
                    if f is not None:
                        ro_file.write_bytes(f.read())

    bg_lines = [ln.strip() for ln in bg_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ro_lines = [ln.strip() for ln in ro_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(bg_lines) != len(ro_lines) or len(bg_lines) == 0:
        raise RuntimeError(f"FLORES-200 line mismatch: bg={len(bg_lines)} vs ro={len(ro_lines)}")

    rows = [
        {
            "id": f"flores_{i:04d}",
            "domain": "news",
            "src": s,
            "ref": r,
        }
        for i, (s, r) in enumerate(zip(bg_lines, ro_lines))
    ]
    df = pd.DataFrame(rows)
    limit = MODE_SIZES[mode].flores_limit
    if limit is not None:
        df = df.head(limit).reset_index(drop=True)
    return df


def compute_dataset_eda(
    datasets_dict: dict[str, pd.DataFrame],
    tokenizers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute EDA statistics and optional Tokenizer Fertility across D1/D2/D3."""
    summary: dict[str, Any] = {}
    for name, df in datasets_dict.items():
        src_lens = [len(_WORD_RE.findall(str(s))) for s in df["src"].tolist()]
        tgt_lens = [len(_WORD_RE.findall(str(t))) for t in df["tgt"].tolist()]
        entry: dict[str, Any] = {
            "n_pairs": int(len(df)),
            "src_mean_words": round(float(np.mean(src_lens)) if src_lens else 0.0, 2),
            "src_std_words": round(float(np.std(src_lens)) if src_lens else 0.0, 2),
            "tgt_mean_words": round(float(np.mean(tgt_lens)) if tgt_lens else 0.0, 2),
            "tgt_ttr": round(compute_corpus_ttr(df["tgt"].tolist()), 4),
            "provenance_counts": (
                df["provenance"].value_counts().to_dict() if "provenance" in df.columns else {}
            ),
            "mean_labse": (
                round(float(df["labse_score"].mean()), 4)
                if "labse_score" in df.columns and len(df) > 0
                else None
            ),
        }
        if tokenizers:
            fertility: dict[str, dict[str, float]] = {}
            sample_src = df["src"].head(200).tolist()
            sample_tgt = df["tgt"].head(200).tolist()
            src_w = max(1, sum(len(_WORD_RE.findall(str(s))) for s in sample_src))
            tgt_w = max(1, sum(len(_WORD_RE.findall(str(t))) for t in sample_tgt))
            for m_name, tok in tokenizers.items():
                bg_toks = sum(len(tok.encode(str(s), add_special_tokens=False)) for s in sample_src)
                ro_toks = sum(len(tok.encode(str(t), add_special_tokens=False)) for t in sample_tgt)
                fertility[m_name] = {
                    "bg_fertility": round(bg_toks / src_w, 3),
                    "ro_fertility": round(ro_toks / tgt_w, 3),
                }
            entry["tokenizer_fertility"] = fertility
        summary[name] = entry
    return summary


def save_datasets_parquet(
    datasets_dict: dict[str, pd.DataFrame],
    indomain_test: pd.DataFrame,
    flores_df: pd.DataFrame,
    output_dir: str | Path = "data",
) -> dict[str, str]:
    """Persist D1/D2/D3 and test benchmarks as deterministic Parquet files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, df in datasets_dict.items():
        p = out / f"{name}.parquet"
        df.to_parquet(p, index=False)
        paths[name] = str(p)
    p_in = out / "opus_indomain_test.parquet"
    indomain_test.to_parquet(p_in, index=False)
    paths["opus_indomain_test"] = str(p_in)
    p_fl = out / "flores200_devtest.parquet"
    flores_df.to_parquet(p_fl, index=False)
    paths["flores200_devtest"] = str(p_fl)
    return paths
