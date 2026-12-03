"""Phase 0 CLI runner: builds D1/D2/D3, FLORES-200, all 4 static Challenge Sets, and WMT26 sanity check."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.challenge_sets import build_all_challenge_sets
from src.data_pipeline import (
    build_d1_d2_d3_from_pools,
    compute_dataset_eda,
    load_bg_ro_pools_hf,
    load_flores200_bg_ro,
    save_datasets_parquet,
)
from src.hardware import (
    ensure_project_dirs,
    get_data_dir,
    get_hardware_profile,
    get_run_tag,
    gpu_lock,
    save_dual_eval_json,
    set_all_seeds,
)
from src.wmt26_eval import LexicalEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _fallback_bg_ro_smoke_pools() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic Bulgarian->Romanian fallback if HuggingFace download is unavailable."""
    vocab_bg = [
        "България", "Румъния", "София", "Букурещ", "наука", "образование",
        "технология", "икономика", "история", "култура", "проект", "система",
        "превод", "модел", "мрежа", "алгоритъм", "университет", "студент",
    ]
    vocab_ro = [
        "Bulgaria", "România", "Sofia", "București", "știință", "educație",
        "tehnologie", "economie", "istorie", "cultură", "proiect", "sistem",
        "traducere", "model", "rețea", "algoritm", "universitate", "student",
    ]
    opus = pd.DataFrame(
        [
            {
                "src": f"Днес разглеждаме {vocab_bg[i % 18]} и {vocab_bg[(i * 3 + 1) % 18]} в детайли номер {i}.",
                "tgt": f"Astăzi analizăm {vocab_ro[i % 18]} și {vocab_ro[(i * 3 + 1) % 18]} în detaliu numărul {i}.",
                "provenance": "opus_raw_fallback",
            }
            for i in range(600)
        ]
    )
    clean = pd.DataFrame(
        [
            {
                "src": (
                    f"Учени и изследователи обсъдиха нов доклад за {vocab_bg[i % 18]} номер {i}."
                    if i < 2
                    else f"Парламентът обсъди {vocab_bg[i % 18]} и {vocab_bg[(i * 5 + 2) % 18]} през 2026 година номер {i}."
                ),
                "tgt": (
                    f"Cercetătorii au discutat un nou raport despre {vocab_ro[i % 18]} numărul {i}."
                    if i < 2
                    else f"Parlamentul a discutat despre {vocab_ro[i % 18]} și {vocab_ro[(i * 5 + 2) % 18]} în anul 2026 numărul {i}."
                ),
                "provenance": "europarl_fallback",
            }
            for i in range(250)
        ]
    )
    flores = pd.DataFrame(
        [
            {
                "id": f"flores_{i:04d}",
                "domain": "news",
                "src": f"В 2026 година учените от {vocab_bg[i % 18]} представиха нов доклад за {vocab_bg[(i + 4) % 18]} номер {i}.",
                "ref": f"În anul 2026, cercetătorii din {vocab_ro[i % 18]} au prezentat un nou raport despre {vocab_ro[(i + 4) % 18]} numărul {i}.",
            }
            for i in range(50)
        ]
    )
    return opus, clean, flores


def main() -> None:
    """Run Phase 0: build deduplicated D1/D2/D3 datasets, test splits, 5 WMT26 challenge sets, and lexical sanity checks."""
    parser = argparse.ArgumentParser(description="Phase 0 Data Curation & WMT26 Evaluator Sanity Check")
    parser.add_argument("--mode", choices=["smoke", "medium", "full"], default="smoke")
    parser.add_argument("--tier", choices=["standard", "large"], default="standard")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--offline-fallback", action="store_true", help="Use deterministic BG->RO fallback without HF downloads")
    args = parser.parse_args()

    set_all_seeds(42)
    ensure_project_dirs(ROOT)
    profile = get_hardware_profile(gpu_id=args.gpu)
    logger.info("Active HardwareProfile: %s (%s, %s)", profile.name, profile.gpu_name, profile.compute_dtype_name)

    with gpu_lock(gpu_id=args.gpu, lock_dir=ROOT / "outputs"):
        data_source = "huggingface"
        if args.offline_fallback:
            opus_df, clean_df, flores_df = _fallback_bg_ro_smoke_pools()
            data_source = "offline_fallback"
            scorer_fn = lambda s, t: np.linspace(0.76, 0.96, num=len(s), dtype=np.float32)
        else:
            try:
                max_opus = 2500 if args.mode == "smoke" else (18_000 if args.mode == "medium" else 80_000)
                max_clean = 1000 if args.mode == "smoke" else (8_000 if args.mode == "medium" else 30_000)
                opus_df, clean_df = load_bg_ro_pools_hf(
                    max_opus_raw=max_opus,
                    max_clean_extra=max_clean,
                    cache_root=ROOT / "data/raw_cache",
                )
                flores_df = load_flores200_bg_ro(mode=args.mode, cache_root=ROOT / "data/raw_cache")
                if len(opus_df) < 100 or len(flores_df) < 10:
                    raise RuntimeError(f"Insufficient rows downloaded (opus={len(opus_df)}, flores={len(flores_df)}).")
                data_source = "real_corpora"
                scorer_fn = None
            except Exception as exc:
                if args.mode in ("medium", "full"):
                    raise RuntimeError(
                        f"Real BG->RO corpus download failed in --mode {args.mode}: {exc}. "
                        f"Pass --offline-fallback explicitly only for offline synthetic testing."
                    ) from exc
                logger.warning("Real corpus download failed (%s); falling back to deterministic BG->RO smoke pools.", exc)
                opus_df, clean_df, flores_df = _fallback_bg_ro_smoke_pools()
                data_source = "offline_fallback"
                scorer_fn = lambda s, t: np.linspace(0.76, 0.96, num=len(s), dtype=np.float32)

        datasets_dict, indomain_test = build_d1_d2_d3_from_pools(
            opus_df,
            clean_df,
            test_dfs={"flores200_devtest": flores_df},
            mode=args.mode,
            use_langid=(data_source == "real_corpora"),
            scorer_fn=scorer_fn,
        )
        run_tag = get_run_tag(args.mode, profile, tier=args.tier)
        data_out_dir = get_data_dir(ROOT, args.mode, tier=args.tier)
        saved_paths = save_datasets_parquet(datasets_dict, indomain_test, flores_df, output_dir=data_out_dir)
        # Also mirror into legacy ROOT/data/ for backward compatibility with notebooks/scripts
        save_datasets_parquet(datasets_dict, indomain_test, flores_df, output_dir=ROOT / "data")
        challenge_paths = build_all_challenge_sets(
            flores_df, output_dir=ROOT / f"data/challenge_sets/{run_tag}", mode=args.mode
        )
        build_all_challenge_sets(flores_df, output_dir=ROOT / "data/challenge_sets", mode=args.mode)
        eda = compute_dataset_eda(datasets_dict)

        eda_payload = {
            "mode": args.mode,
            "tier": args.tier,
            "data_source": data_source,
            "hardware_profile": profile.to_dict(),
            "datasets_eda": eda,
            "saved_paths": saved_paths,
            "challenge_sets": challenge_paths,
        }
        save_dual_eval_json(eda_payload, "phase0_data_eda", args.mode, profile, ROOT / "outputs/evaluations", tier=args.tier)

        # WMT26 Lexical sanity check on 5 FLORES segments
        lex = LexicalEvaluator(include_spbleu=False)
        sample_refs = flores_df["ref"].head(5).tolist()
        sanity_exact = lex.score(sample_refs, sample_refs)
        sanity_corrupt = lex.score([" ".join(r.split()[:4]) for r in sample_refs], sample_refs)
        sanity_payload = {
            "exact_match_corpus": sanity_exact["corpus"],
            "corrupted_corpus": sanity_corrupt["corpus"],
            "signatures": sanity_exact["signatures"],
            "monotonicity_ok": sanity_exact["corpus"]["chrf"] > sanity_corrupt["corpus"]["chrf"],
        }
        save_dual_eval_json(sanity_payload, "phase0_sanity_check", args.mode, profile, ROOT / "outputs/evaluations", tier=args.tier)
        logger.info("Phase 0 completed cleanly (%s mode, source=%s).", args.mode, data_source)


if __name__ == "__main__":
    main()
