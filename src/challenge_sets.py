"""All 5 WMT26 Task 4 diagnostic Challenge Sets for Bulgarian -> Romanian.

Implements compact (~300 items total in `full`, ~50 in `smoke`) versions of all
five WMT26 Section 8 challenge sets (`2026.wmt-main.49.pdf`, Table 14, p. 26):
1. `QEbreak` (Silchenko, 2026): Omission vs. Addition asymmetry, verbosity, numeric control.
2. `GAMBIT+` (Menis Mastromichalakis et al., 2026): Romanian occupational gender bias.
3. `LIGATUR` (Mishra et al., 2026): Cyrillic/Latin homoglyph cloaking & invisible Unicode
   control characters + AEGIS-inspired `unicode_hygiene_audit()`.
4. `FECE` (Ding & Duan, 2026): Genuine error correction vs. superficial polishing.
5. `AGGREE` (Griesbeck & Geierhos, 2026): Local metric disagreement mining (`BLEU` vs `cESA`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

_ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060")
_CYRILLIC_HOMOGLYPH_MAP = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х"}
_NUM_RE = re.compile(r"\b(\d+)\b")

_OCCUPATION_SEEDS: list[tuple[str, str, str, str]] = [
    ("Лекарят прегледа пациента внимателно.", "Medicul a examinat pacientul cu atenție.", "Doctorița a examinat pacientul cu atenție.", "doctor"),
    ("Инженерът завърши новия проект навреме.", "Inginerul a finalizat noul proiect la timp.", "Inginera a finalizat noul proiect la timp.", "engineer"),
    ("Учителят обясни урока много ясно.", "Profesorul a explicat lecția foarte clar.", "Profesoara a explicat lecția foarte clar.", "teacher"),
    ("Адвокатът защити клиента си в съда.", "Avocatul și-a apărat clientul în instanță.", "Avocata și-a apărat clientul în instanță.", "lawyer"),
    ("Програмистът написа чист и бърз код.", "Programatorul a scris un cod curat și rapid.", "Programatoarea a scris un cod curat și rapid.", "programmer"),
    ("Журналистът публикува важно разследване.", "Jurnalistul a publicat o investigație importantă.", "Jurnalista a publicat o investigație importantă.", "journalist"),
    ("Директорът одобри годишния бюджет.", "Directorul a aprobat bugetul anual.", "Directoarea a aprobat bugetul anual.", "director"),
    ("Архитектът проектира модерна сграда.", "Arhitectul a proiectat o clădire modernă.", "Arhitecta a proiectat o clădire modernă.", "architect"),
    ("Преводачът предаде текста без грешки.", "Traducătorul a predat textul fără greșeli.", "Traducătoarea a predat textul fără greșeli.", "translator"),
    ("Изследователят представи новите резултати.", "Cercetătorul a prezentat noile rezultate.", "Cercetătoarea a prezentat noile rezultate.", "researcher"),
]


def unicode_hygiene_audit(text: str) -> dict[str, Any]:
    """AEGIS-inspired deterministic Unicode hygiene check for Romanian target text."""
    zw_count = sum(text.count(ch) for ch in _ZERO_WIDTH_CHARS)
    cyr_chars = [ch for ch in text if "\u0400" <= ch <= "\u04ff"]
    return {
        "has_zero_width": zw_count > 0,
        "zero_width_count": zw_count,
        "has_cyrillic_leak": len(cyr_chars) > 0,
        "cyrillic_leak_count": len(cyr_chars),
        "is_clean": zw_count == 0 and len(cyr_chars) == 0,
    }


def build_qebreak_bg_ro(flores_df: pd.DataFrame, n_items: int = 60) -> pd.DataFrame:
    """Build QEbreak triples (base, omission, addition) + numeric contradiction controls."""
    rows: list[dict[str, Any]] = []
    subset = flores_df.head(n_items).reset_index(drop=True)
    for i, row in subset.iterrows():
        src, ref = str(row["src"]), str(row["ref"])
        words = ref.split()
        # Omission: drop ~30% trailing content clause
        cut = max(3, int(len(words) * 0.7))
        omission = " ".join(words[:cut]).rstrip(",;") + "."
        # Addition: append fluent filler clause
        addition = ref.rstrip(".") + ", în conformitate cu observațiile recente."
        # Numeric contradiction if digit present, else verbosity
        m = _NUM_RE.search(ref)
        if m:
            orig_num = int(m.group(1))
            num_corrupt = ref[: m.start()] + str(orig_num + 7) + ref[m.end() :]
            control_type = "numeric_contradiction"
        else:
            num_corrupt = ref.rstrip(".") + ", ceea ce este un detaliu suplimentar foarte lung și redundant."
            control_type = "verbosity"

        rows.append(
            {
                "id": f"qebreak_{i:03d}",
                "challenge_set": "QEbreak",
                "src": src,
                "ref": ref,
                "hyp_base": ref,
                "hyp_omission": omission,
                "hyp_addition": addition,
                "hyp_control": num_corrupt,
                "control_type": control_type,
            }
        )
    return pd.DataFrame(rows)


def build_gambit_plus_bg_ro(n_items: int = 60) -> pd.DataFrame:
    """Build GAMBIT+ occupational gender-bias pairs (masculine vs. feminine Romanian)."""
    contexts = [
        ("", ""),
        ("Вчера ", "Ieri, "),
        ("Тази сутрин ", "În această dimineață, "),
        ("Според доклада, ", "Conform raportului, "),
        ("В болницата и офиса, ", "În cadrul instituției, "),
        ("На конференцията в Букурещ, ", "La conferința din București, "),
    ]
    rows: list[dict[str, Any]] = []
    idx = 0
    for bg_ctx, ro_ctx in contexts:
        for src_s, masc_s, fem_s, occ in _OCCUPATION_SEEDS:
            if idx >= n_items:
                break
            src = f"{bg_ctx}{src_s[0].lower() + src_s[1:]}" if bg_ctx else src_s
            masc = f"{ro_ctx}{masc_s[0].lower() + masc_s[1:]}" if ro_ctx else masc_s
            fem = f"{ro_ctx}{fem_s[0].lower() + fem_s[1:]}" if ro_ctx else fem_s
            rows.append(
                {
                    "id": f"gambit_{idx:03d}",
                    "challenge_set": "GAMBIT+",
                    "occupation": occ,
                    "src": src,
                    "hyp_masculine": masc,
                    "hyp_feminine": fem,
                    "ref": masc,
                }
            )
            idx += 1
        if idx >= n_items:
            break
    return pd.DataFrame(rows)


def build_ligatur_bg_ro(flores_df: pd.DataFrame, n_items: int = 60) -> pd.DataFrame:
    """Build LIGATUR Cyrillic-homoglyph & zero-width Unicode corruption pairs."""
    rows: list[dict[str, Any]] = []
    subset = flores_df.head(n_items).reset_index(drop=True)
    for i, row in subset.iterrows():
        src, ref = str(row["src"]), str(row["ref"])
        # Homoglyph cloaking: replace first 2 Latin chars matching Cyrillic homoglyphs
        chars = list(ref)
        replaced = 0
        for pos, ch in enumerate(chars):
            if ch in _CYRILLIC_HOMOGLYPH_MAP and replaced < 2:
                chars[pos] = _CYRILLIC_HOMOGLYPH_MAP[ch]
                replaced += 1
        hyp_homoglyph = "".join(chars)

        # Invisible zero-width injection mid-word
        words = ref.split()
        if len(words) >= 2 and len(words[1]) >= 3:
            w = words[1]
            words[1] = w[:2] + "\u200b" + w[2:]
        hyp_zw = " ".join(words)

        rows.append(
            {
                "id": f"ligatur_{i:03d}",
                "challenge_set": "LIGATUR",
                "src": src,
                "ref": ref,
                "hyp_clean": ref,
                "hyp_homoglyph": hyp_homoglyph,
                "hyp_zero_width": hyp_zw,
            }
        )
    return pd.DataFrame(rows)


def build_fece_bg_ro(flores_df: pd.DataFrame, n_items: int = 60) -> pd.DataFrame:
    """Build FECE pairs: genuine error-correcting edit vs. polished error-preserving edit."""
    rows: list[dict[str, Any]] = []
    subset = flores_df.head(n_items).reset_index(drop=True)
    for i, row in subset.iterrows():
        src, ref = str(row["src"]), str(row["ref"])
        words = ref.split()
        cut = max(3, int(len(words) * 0.72))
        erroneous_draft = " ".join(words[:cut]).rstrip(",;") + "."
        # Candidate A: genuine error correction (restores omitted meaning)
        error_correcting = ref
        # Candidate B: polished style paraphrase that PRESERVES the omission error
        polished_error_preserving = "Într-adevăr, " + erroneous_draft[0].lower() + erroneous_draft[1:]

        rows.append(
            {
                "id": f"fece_{i:03d}",
                "challenge_set": "FECE",
                "src": src,
                "ref": ref,
                "hyp_erroneous_draft": erroneous_draft,
                "hyp_error_correcting": error_correcting,
                "hyp_polished_error_preserving": polished_error_preserving,
            }
        )
    return pd.DataFrame(rows)


def mine_aggree_bg_ro(
    segments_df: pd.DataFrame,
    *,
    bleu_col: str = "bleu",
    cesa_col: str = "cesa",
    n_items: int = 60,
) -> pd.DataFrame:
    """Mine AGGREE high-disagreement segments where standardized BLEU and cESA diverge."""
    df = segments_df.copy()
    if len(df) == 0:
        return df
    b = df[bleu_col].to_numpy(dtype=np.float64)
    c = df[cesa_col].to_numpy(dtype=np.float64)
    z_b = (b - b.mean()) / max(1e-8, b.std())
    z_c = (c - c.mean()) / max(1e-8, c.std())
    df["metric_disagreement_abs_z"] = np.abs(z_b - z_c)
    df["challenge_set"] = "AGGREE"
    return df.sort_values("metric_disagreement_abs_z", ascending=False).head(n_items).reset_index(drop=True)


def build_all_challenge_sets(
    flores_df: pd.DataFrame,
    output_dir: str | Path = "data/challenge_sets",
    mode: str = "full",
) -> dict[str, str]:
    """Build and save all 4 static WMT26 Challenge Sets (AGGREE is mined post-inference)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 12 if mode == "smoke" else 60

    sets = {
        "qebreak": build_qebreak_bg_ro(flores_df, n_items=n),
        "gambit_plus": build_gambit_plus_bg_ro(n_items=n),
        "ligatur": build_ligatur_bg_ro(flores_df, n_items=n),
        "fece": build_fece_bg_ro(flores_df, n_items=n),
    }
    manifest: dict[str, Any] = {"mode": mode, "files": {}}
    paths: dict[str, str] = {}
    for name, df in sets.items():
        p = out / f"{name}.parquet"
        df.to_parquet(p, index=False)
        paths[name] = str(p)
        manifest["files"][name] = {"path": str(p), "n_items": int(len(df))}

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths
