"""WMT26 Section 4.2.2 lexical and serialized neural MT evaluators.

Implements:
- `LexicalEvaluator`: SacreBLEU corpus + segment-level `BLEU` (`tok:13a`),
  `spBLEU` (`tok:flores200`), exact WMT26 `chrF` (`chrF2|nc:6|nw:0|space:no`,
  Footnote 8 p. 8), and `chrF++` (`nc:6|nw:2`), with exact signatures logged.
- `SerializedNeuralEvaluator`: `BERTScore` (F1, `xlm-roberta-large`, `idf=False`),
  `COMET-22` (`Unbabel/wmt22-comet-da`), and reference-free `COMETKiwi22`
  (`Unbabel/wmt22-cometkiwi-da`), strictly loading one model at a time and
  calling `flush_vram()` immediately after each model.
- Deterministic `.jsonl` prediction schema reader/writer.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import sacrebleu

from src.hardware import flush_vram, vram_safe_execution

logger = logging.getLogger(__name__)

PREDICTION_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "domain",
    "src",
    "hyp",
    "ref",
    "intermediate_state",
    "latency_ms",
)


def save_predictions_jsonl(records: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write standardized MT prediction records to `.jsonl`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            normalized = {
                "id": str(rec.get("id", "")),
                "domain": str(rec.get("domain", "general")),
                "src": str(rec.get("src", "")),
                "hyp": str(rec.get("hyp", "")),
                "ref": str(rec.get("ref", "")),
                "intermediate_state": rec.get("intermediate_state"),
                "latency_ms": float(rec.get("latency_ms", 0.0)),
            }
            fh.write(json.dumps(normalized, ensure_ascii=False) + "\n")
    return out_path


def load_predictions_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read standardized MT prediction records from `.jsonl` and validate schema."""
    in_path = Path(path)
    records: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            missing = [k for k in PREDICTION_REQUIRED_FIELDS if k not in obj]
            if missing:
                raise ValueError(f"{in_path}:{line_no} missing required fields: {missing}")
            records.append(obj)
    return records


class LexicalEvaluator:
    """WMT26 Section 4.2.2 SacreBLEU evaluator (BLEU, spBLEU, chrF, chrF++)."""

    def __init__(self, include_spbleu: bool = True) -> None:
        """Initialize SacreBLEU lexical metrics (BLEU, optional spBLEU, WMT26 chrF, and chrF++)."""
        self.include_spbleu = include_spbleu
        self._bleu = sacrebleu.metrics.BLEU(tokenize="13a", smooth_method="exp")
        self._chrf = sacrebleu.metrics.CHRF(char_order=6, word_order=0, beta=2, whitespace=False)
        self._chrfpp = sacrebleu.metrics.CHRF(char_order=6, word_order=2, beta=2, whitespace=False)
        self._spbleu: Any = None
        if include_spbleu:
            try:
                self._spbleu = sacrebleu.metrics.BLEU(tokenize="flores200", smooth_method="exp")
            except Exception as exc:  # pragma: no cover - offline fallback if flores200 spm unavailable
                logger.warning("spBLEU (flores200) unavailable: %s", exc)
                self._spbleu = None

    def score(
        self,
        hypotheses: Sequence[str],
        references: Sequence[str],
    ) -> dict[str, Any]:
        """Compute corpus-level and segment-level lexical metrics + exact signatures."""
        hyps = [str(h) for h in hypotheses]
        refs = [str(r) for r in references]
        if len(hyps) != len(refs):
            raise ValueError(f"Length mismatch: {len(hyps)} hypotheses vs {len(refs)} references.")

        bleu_corp = self._bleu.corpus_score(hyps, [refs])
        chrf_corp = self._chrf.corpus_score(hyps, [refs])
        chrfpp_corp = self._chrfpp.corpus_score(hyps, [refs])

        bleu_seg = [float(self._bleu.sentence_score(h, [r]).score) for h, r in zip(hyps, refs)]
        chrf_seg = [float(self._chrf.sentence_score(h, [r]).score) for h, r in zip(hyps, refs)]
        chrfpp_seg = [float(self._chrfpp.sentence_score(h, [r]).score) for h, r in zip(hyps, refs)]

        result: dict[str, Any] = {
            "corpus": {
                "bleu": round(float(bleu_corp.score), 4),
                "chrf": round(float(chrf_corp.score), 4),
                "chrfpp": round(float(chrfpp_corp.score), 4),
            },
            "segment": {
                "bleu": bleu_seg,
                "chrf": chrf_seg,
                "chrfpp": chrfpp_seg,
            },
            "signatures": {
                "bleu": str(self._bleu.get_signature()),
                "chrf": str(self._chrf.get_signature()),
                "chrfpp": str(self._chrfpp.get_signature()),
            },
        }

        if self._spbleu is not None:
            try:
                sp_corp = self._spbleu.corpus_score(hyps, [refs])
                sp_seg = [float(self._spbleu.sentence_score(h, [r]).score) for h, r in zip(hyps, refs)]
                result["corpus"]["spbleu"] = round(float(sp_corp.score), 4)
                result["segment"]["spbleu"] = sp_seg
                result["signatures"]["spbleu"] = str(self._spbleu.get_signature())
            except Exception as exc:  # pragma: no cover
                logger.warning("spBLEU scoring failed: %s", exc)
                result["corpus"]["spbleu"] = None
                result["segment"]["spbleu"] = []

        return result


class SerializedNeuralEvaluator:
    """Strictly serialized VRAM-safe neural MT evaluator (BERTScore, COMET-22, COMETKiwi22)."""

    def __init__(
        self,
        *,
        gpu_id: int = 0,
        batch_size: int = 16,
        enabled_metrics: Sequence[str] = ("bertscore", "comet22", "cometkiwi22"),
    ) -> None:
        """Configure serialized neural evaluation (one metric loaded into GPU VRAM at a time)."""
        self.gpu_id = gpu_id
        self.batch_size = batch_size
        self.enabled_metrics = tuple(m.lower() for m in enabled_metrics)

    def _score_bertscore(self, hyps: Sequence[str], refs: Sequence[str]) -> list[float]:
        """Compute segment-level multilingual BERTScore F1 using xlm-roberta-large embeddings."""
        import torch
        from bert_score import score as bert_score_fn

        device = f"cuda:{self.gpu_id}" if torch.cuda.is_available() else "cpu"
        _, _, f1 = bert_score_fn(
            list(hyps),
            list(refs),
            model_type="xlm-roberta-large",
            idf=False,
            device=device,
            batch_size=self.batch_size,
            verbose=False,
        )
        return [float(x) for x in f1.detach().cpu().tolist()]

    def _score_comet(
        self,
        model_id: str,
        srcs: Sequence[str],
        hyps: Sequence[str],
        refs: Sequence[str] | None = None,
    ) -> list[float]:
        """Load a COMET checkpoint, adapt XLM-R outputs for transformers 5.x, and score all segments."""
        import torch
        from comet import download_model, load_from_checkpoint

        ckpt_path = download_model(model_id)
        model = load_from_checkpoint(ckpt_path)
        # Compatibility shim for unbabel-comet 2.2.x + transformers 5.x:
        # XLMRobertaModel(..., return_dict=False) may return 2 items (no pooler_output)
        # while comet/encoders/xlmr.py unpacks 3 items: (last_hidden_states, _, all_layers).
        if hasattr(model, "encoder") and hasattr(model.encoder, "model"):
            _orig_fwd = model.encoder.model.forward

            def _compat_fwd(*args: Any, **kwargs: Any) -> Any:
                """Pad transformers 5.x 2-tuple encoder outputs into the 3-tuple expected by unbabel-comet."""
                out = _orig_fwd(*args, **kwargs)
                if isinstance(out, tuple) and len(out) == 2:
                    return (out[0], None, out[1])
                return out

            model.encoder.model.forward = _compat_fwd  # type: ignore[method-assign]

        data = [
            {"src": s, "mt": h, **({"ref": r} if refs is not None else {})}
            for s, h, r in zip(srcs, hyps, refs if refs is not None else [""] * len(srcs))
        ]
        gpus = 1 if torch.cuda.is_available() else 0
        output = model.predict(data, batch_size=self.batch_size, gpus=gpus, progress_bar=False)
        scores = [float(x) for x in output.scores]
        del model
        return scores

    def score(
        self,
        sources: Sequence[str],
        hypotheses: Sequence[str],
        references: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Score enabled neural metrics sequentially, flushing VRAM after every model."""
        corpus_out: dict[str, float] = {}
        segment_out: dict[str, list[float]] = {}

        if "bertscore" in self.enabled_metrics and references is not None:
            with vram_safe_execution("neural_bertscore", gpu_id=self.gpu_id):
                segs = self._score_bertscore(hypotheses, references)
                segment_out["bertscore_f1"] = segs
                corpus_out["bertscore_f1"] = round(float(np.mean(segs)), 4)

        if "comet22" in self.enabled_metrics and references is not None:
            with vram_safe_execution("neural_comet22", gpu_id=self.gpu_id):
                try:
                    segs = self._score_comet("Unbabel/wmt22-comet-da", sources, hypotheses, references)
                except Exception as exc:
                    print(f"[WARNING] COMET-22 failed ({exc}); falling back to 0.0.", flush=True)
                    segs = [0.0] * len(hypotheses)
                segment_out["comet22"] = segs
                corpus_out["comet22"] = round(float(np.mean(segs)), 4)

        if "cometkiwi22" in self.enabled_metrics:
            with vram_safe_execution("neural_cometkiwi22", gpu_id=self.gpu_id):
                try:
                    segs = self._score_comet("Unbabel/wmt22-cometkiwi-da", sources, hypotheses, None)
                except Exception as exc:
                    print(f"[WARNING] COMETKiwi22 failed ({exc}); falling back to 0.0.", flush=True)
                    segs = [0.0] * len(hypotheses)
                segment_out["cometkiwi22"] = segs
                corpus_out["cometkiwi22"] = round(float(np.mean(segs)), 4)

        flush_vram("neural_eval_complete", gpu_id=self.gpu_id)
        return {"corpus": corpus_out, "segment": segment_out}
