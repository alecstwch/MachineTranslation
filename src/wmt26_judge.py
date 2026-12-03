"""Verbatim WMT26 Appendix E two-stage GEMBA-ESA LLM-as-a-Judge implementation.

Follows `2026.wmt-main.49.pdf` (Lavie et al., Oct 2026):
- Shared system prompt (Appendix E, p. 76)
- Stage 1 (Task 1) Error Span Annotation prompt (Figure 7, p. 77)
- Stage 2 (Task 2) Holistic cESA Score prompt (Figure 8, p. 77)
- Domain requirements (Table 63, p. 78) and Reference labels (Table 64, p. 79)
- Section 4.2 exact `(start, end)` deduplication keeping `major` on conflict
- Section 2.2–2.3 exact cross-task conversions (`Task 1 -> 2`, `Task 1/2 -> 3`)
- OpenAI-compatible multi-backend client (Ollama/vLLM `gemma4:12b`/`gemma4:31b`/
  `qwen3.6:35b-a3b` and Google AI Studio `gemini-3.6-flash`) with disk JSONL caching.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

SYSTEM_PROMPT: str = (
    "Your task is to identify machine translation errors and assess the quality of the translation."
)

DOMAIN_REQUIREMENTS: dict[str, str] = {
    "news": (
        "The source segment is from a news article. The translation should use a formal register "
        "consistent with journalistic standards and preserve the source HTML formatting."
    ),
    "factchecking": (
        "The source segment is from a news article. The translation should use a formal register "
        "consistent with journalistic standards and preserve the source HTML formatting."
    ),
    "speech": (
        "The source segment is a transcript of spoken content from a video. The translation should "
        "preserve the speaker's flow and colloquial style. It should omit non-linguistic sounds, "
        "such as laughter, groans, and hesitation sounds, while retaining interjections. "
        "Interrupted words should be completed when they can be inferred from context; otherwise, "
        "they should be omitted. Foreign words should remain unchanged. Each sentence should be "
        "placed on a separate line."
    ),
    "social": (
        "The source segment is user-generated content from a social media platform. Source spelling "
        "mistakes should not be reproduced. Meaningful expressiveness, such as capitalization or "
        "elongation, should be reproduced naturally in the target language. URLs and user handles "
        "should be copied unchanged, while hashtags should be translated when appropriate. Source "
        "punctuation should be followed as closely as possible, with additional punctuation only "
        "when needed to prevent serious loss of comprehension. The translation should use an "
        "informal style, like close friends talking, even if this changes the original tone, and "
        "preserve the source HTML formatting."
    ),
    "software": (
        "The source segment contains software data from a JSON. Only JSON content or values should "
        "be translated; keys and placeholders should be copied unchanged. The translation should "
        "contain only valid JSON content matching the input format."
    ),
    "edu": (
        "The source segment consists of biology, chemistry, and geography exercises from an "
        "educational web portal for children aged 9-16. The translation should be suitable for "
        "this educational context and age range, and preserve the source HTML formatting."
    ),
    "general": "The translation should be accurate and fluent.",
}

REF_TYPE_LABELS: dict[str, str] = {
    "human": "Human reference translation",
    "postedit": "Post-edited reference translation",
    "pseudo": "High-quality machine translation reference",
}


@dataclass
class ErrorSpan:
    """Single WMT26 Task 1 error span annotation."""

    severity: str  # "major" or "minor"
    category: str
    span_text: str
    start: int
    end: int
    is_omission: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert this error span dataclass into a JSON-serializable dictionary."""
        return asdict(self)


def get_domain_requirement(domain: str) -> str:
    """Resolve WMT26 Table 63 domain instruction text."""
    return DOMAIN_REQUIREMENTS.get(str(domain).lower().strip(), DOMAIN_REQUIREMENTS["general"])


def build_stage1_prompt(
    src_text: str,
    hyp_text: str,
    *,
    src_name: str = "Bulgarian",
    tgt_name: str = "Romanian",
    ref_text: str | None = None,
    ref_type: str = "human",
    domain: str = "general",
) -> str:
    """Build verbatim WMT26 Appendix E Figure 7 Stage 1 error-span prompt."""
    with_ref = ref_text is not None and len(str(ref_text).strip()) > 0
    ref_block = ""
    if with_ref:
        ref_label = REF_TYPE_LABELS.get(ref_type, REF_TYPE_LABELS["human"])
        ref_block = f"\n{ref_label}:\n```{ref_text}```\n"

    clause = (
        ", machine translation, and reference translation"
        if with_ref
        else " and machine translation"
    )
    domain_req = get_domain_requirement(domain)

    return (
        f"{src_name} source:\n"
        f"```{src_text}```\n"
        f"{tgt_name} translation:\n"
        f"```{hyp_text}```"
        f"{ref_block}\n"
        f"Based on the source segment{clause} surrounded by triple backticks, identify error types "
        f"in the translation and classify them. The categories of errors are: accuracy (addition, "
        f"mistranslation, omission, untranslated text), fluency (character encoding, grammar, "
        f"inconsistency, punctuation, register, spelling), style (awkward), terminology "
        f"(inappropriate for context, inconsistent use), non-translation, other, or no-error.\n"
        f"Each error is classified as one of two categories: major or minor. Major errors disrupt "
        f"the flow and make the understandability of the text difficult or impossible. Minor errors "
        f"are errors that do not disrupt the flow significantly, and what the text is trying to say "
        f"is still understandable.\n"
        f"Return only the annotations in this format:\n"
        f"Major:\n"
        f'category/subcategory - "error span"\n'
        f"Minor:\n"
        f'category/subcategory - "error span"\n'
        f"Use one error per line and write no-error when a section is empty. Quote spans from the "
        f"translation; for omissions, quote the omitted source span.\n"
        f"Domain requirements: {domain_req}"
    )


def build_stage2_prompt(
    src_text: str,
    hyp_text: str,
    error_spans_text: str,
    *,
    src_name: str = "Bulgarian",
    tgt_name: str = "Romanian",
    ref_text: str | None = None,
    ref_type: str = "human",
    domain: str = "general",
) -> str:
    """Build verbatim WMT26 Appendix E Figure 8 Stage 2 holistic cESA prompt."""
    with_ref = ref_text is not None and len(str(ref_text).strip()) > 0
    ref_block = ""
    if with_ref:
        ref_label = REF_TYPE_LABELS.get(ref_type, REF_TYPE_LABELS["human"])
        ref_block = f"\n{ref_label}:\n```{ref_text}```\n"

    domain_req = get_domain_requirement(domain)
    return (
        f"Given the translation from {src_name} to {tgt_name} and the annotated error spans, "
        f"assign a score on a continuous scale from 0 to 100. The scale has the following "
        f'reference points: 0="No meaning preserved", 33="Some meaning preserved", '
        f'66="Most meaning preserved and few grammar mistakes", up to 100="Perfect meaning and grammar".\n'
        f"Domain requirements: {domain_req}\n"
        f"Score the following translation:\n"
        f"{src_name} source:\n"
        f"```{src_text}```\n"
        f"{tgt_name} translation:\n"
        f"```{hyp_text}```"
        f"{ref_block}\n"
        f"Annotated error spans:\n"
        f"```{error_spans_text}```\n"
        f'Respond with ONLY a valid JSON object and nothing else: {{"score": N}}\n'
        f"where N is an integer from 0 to 100."
    )


def locate_span_offsets(
    text: str,
    span: str,
    used_ranges: set[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Deterministically locate `(start, end)` character offsets of `span` in `text`."""
    if not span or not text:
        return (-1, -1)
    used = used_ranges or set()

    # Tier 1: exact substring search with occurrence disambiguation
    start = 0
    while True:
        idx = text.find(span, start)
        if idx == -1:
            break
        pair = (idx, idx + len(span))
        if pair not in used:
            return pair
        start = idx + 1

    # Tier 2: case-insensitive / NFKC normalized search
    low_text = unicodedata.normalize("NFKC", text).lower()
    low_span = unicodedata.normalize("NFKC", span).lower().strip()
    idx = low_text.find(low_span)
    if idx != -1:
        return (idx, min(len(text), idx + len(low_span)))

    return (-1, -1)


def deduplicate_error_spans(spans: Sequence[ErrorSpan]) -> list[ErrorSpan]:
    """WMT26 Section 4.2 deduplication: merge identical `(start, end)` keeping `major`."""
    by_key: dict[tuple[Any, ...], ErrorSpan] = {}
    for sp in spans:
        key = (
            ("omission", sp.span_text.strip().lower())
            if sp.is_omission
            else ("span", sp.start, sp.end)
        )
        if key not in by_key:
            by_key[key] = sp
        else:
            existing = by_key[key]
            if existing.severity != "major" and sp.severity == "major":
                by_key[key] = sp
    return list(by_key.values())


_SPAN_LINE_RE = re.compile(
    r"""^\s*(?:[-*•]\s*)?(?P<cat>[A-Za-z0-9_/\-\s]+?)\s*[-–:]\s*["“”'`](?P<span>.+?)["“”'`]\s*$"""
)


def parse_stage1_output(raw_text: str, src_text: str, hyp_text: str) -> list[ErrorSpan]:
    """Parse Stage 1 `Major:` / `Minor:` output into deduplicated `ErrorSpan` list."""
    spans: list[ErrorSpan] = []
    current_sev: str | None = None
    used_ranges: set[tuple[int, int]] = set()

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("major:"):
            current_sev = "major"
            rest = line[6:].strip()
            if rest and "no-error" not in rest.lower():
                line = rest
            else:
                continue
        elif low.startswith("minor:"):
            current_sev = "minor"
            rest = line[6:].strip()
            if rest and "no-error" not in rest.lower():
                line = rest
            else:
                continue

        if current_sev is None or low in {"no-error", "none", "n/a", "- no-error"}:
            continue

        m = _SPAN_LINE_RE.match(line)
        if not m:
            continue
        cat = m.group("cat").strip().lower()
        span_txt = m.group("span").strip()
        if "no-error" in cat or not span_txt:
            continue

        is_omission = "omission" in cat
        target_str = src_text if is_omission else hyp_text
        s_idx, e_idx = locate_span_offsets(target_str, span_txt, used_ranges)
        if not is_omission and s_idx >= 0:
            used_ranges.add((s_idx, e_idx))

        spans.append(
            ErrorSpan(
                severity=current_sev,
                category=cat,
                span_text=span_txt,
                start=s_idx,
                end=e_idx,
                is_omission=is_omission,
            )
        )

    return deduplicate_error_spans(spans)


def parse_stage2_score(raw_text: str) -> float:
    """Parse Stage 2 `{"score": N}` JSON response with robust integer fallback."""
    txt = raw_text.strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict) and "score" in obj:
            return float(max(0.0, min(100.0, float(obj["score"]))))
    except Exception:
        pass

    m = re.search(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)', txt)
    if m:
        return float(max(0.0, min(100.0, float(m.group(1)))))

    nums = re.findall(r"\b(\d{1,3})\b", txt)
    if nums:
        return float(max(0.0, min(100.0, float(nums[-1]))))
    return 50.0


def task1_to_task2_score(spans: Sequence[ErrorSpan], hyp_text: str) -> float:
    """WMT26 Section 2.2 conversion: 100 - 10*Major - 2.5*Minor (4:1 ratio), clamped [0, 100].

    Empty translations OR a single major error spanning >= 95% of `hyp_text` score `0.0`.
    """
    hyp_clean = hyp_text.strip()
    if not hyp_clean:
        return 0.0

    for sp in spans:
        if sp.severity == "major" and not sp.is_omission and sp.start >= 0 and sp.end > sp.start:
            if (sp.end - sp.start) >= 0.95 * len(hyp_clean):
                return 0.0

    n_major = sum(1 for sp in spans if sp.severity == "major")
    n_minor = sum(1 for sp in spans if sp.severity == "minor")
    return float(max(0.0, min(100.0, 100.0 - 10.0 * n_major - 2.5 * n_minor)))


def task1_to_task3_error_free(spans: Sequence[ErrorSpan]) -> bool:
    """WMT26 Section 2.3 Task 1 -> Task 3 conversion: error-free iff zero spans."""
    return len(spans) == 0


def task2_to_task3_error_free(
    score: float,
    *,
    threshold: float = 85.0,
    inclusive: bool = True,
) -> bool:
    """WMT26 Section 2.3 Task 2 -> Task 3 conversion (default `>= 85`)."""
    return bool(score >= threshold if inclusive else score > threshold)


class GEMBAESAJudge:
    """Two-stage WMT26 GEMBA-ESA judge with disk JSONL caching & OpenAI-compatible client."""

    def __init__(
        self,
        *,
        model: str = "gemma4:12b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        thinking: bool = False,
        cache_path: str | Path = "outputs/evaluations/judge_cache.jsonl",
        completion_fn: Callable[[str, str, float, int], str] | None = None,
    ) -> None:
        """Initialize the two-stage WMT26 GEMBA-ESA LLM judge and optional disk cache."""
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.thinking = thinking
        self.cache_path = Path(cache_path)
        self._completion_fn = completion_fn
        self._cache: dict[str, str] = self._load_cache()
        self._client: Any = None

    def _load_cache(self) -> dict[str, str]:
        """Load previously cached LLM judge responses from disk to avoid redundant API/GPU calls."""
        cache: dict[str, str] = {}
        if self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    cache[obj["key"]] = obj["response"]
        return cache

    def _save_cache_entry(self, key: str, response: str) -> None:
        """Append a single judge prompt/response pair to the on-disk JSONL cache."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")

    def _call_llm(self, user_prompt: str, temperature: float, max_tokens: int) -> str:
        """Send a structured prompt to the configured LLM backend (Ollama or API) and return raw text."""
        cache_key = hashlib.sha256(
            f"{self.model}|{temperature}|{max_tokens}|{user_prompt}".encode("utf-8")
        ).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self._completion_fn is not None:
            resp = self._completion_fn(SYSTEM_PROMPT, user_prompt, temperature, max_tokens)
        else:
            if self._client is None:
                from openai import OpenAI

                self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if temperature > 0:
                kwargs["top_p"] = 0.95
            completion = self._client.chat.completions.create(**kwargs)
            resp = str(completion.choices[0].message.content or "")

        self._cache[cache_key] = resp
        self._save_cache_entry(cache_key, resp)
        return resp

    def evaluate_segment(
        self,
        src_text: str,
        hyp_text: str,
        *,
        ref_text: str | None = None,
        ref_type: str = "human",
        domain: str = "general",
        task3_threshold: float = 85.0,
    ) -> dict[str, Any]:
        """Run Stage 1 (Task 1) + Stage 2 (Task 2) + WMT26 cross-task conversions."""
        s1_prompt = build_stage1_prompt(
            src_text, hyp_text, ref_text=ref_text, ref_type=ref_type, domain=domain
        )
        s1_temp = 0.6 if self.thinking else 0.0
        s1_max = 8192 if self.thinking else 512
        s1_raw = self._call_llm(s1_prompt, temperature=s1_temp, max_tokens=s1_max)
        spans = parse_stage1_output(s1_raw, src_text, hyp_text)

        s2_prompt = build_stage2_prompt(
            src_text,
            hyp_text,
            s1_raw,
            ref_text=ref_text,
            ref_type=ref_type,
            domain=domain,
        )
        # Stage 2 is ALWAYS greedy, thinking disabled, max 64 tokens (WMT26 Appendix E)
        s2_raw = self._call_llm(s2_prompt, temperature=0.0, max_tokens=64)
        direct_score = parse_stage2_score(s2_raw)
        converted_score = task1_to_task2_score(spans, hyp_text)

        return {
            "spans": [sp.to_dict() for sp in spans],
            "n_major": sum(1 for sp in spans if sp.severity == "major"),
            "n_minor": sum(1 for sp in spans if sp.severity == "minor"),
            "task2_direct_cesa": direct_score,
            "task2_converted_t1_to_t2": converted_score,
            "task3_from_t1_error_free": task1_to_task3_error_free(spans),
            "task3_from_t2_error_free": task2_to_task3_error_free(
                direct_score, threshold=task3_threshold
            ),
            "stage1_raw": s1_raw,
            "stage2_raw": s2_raw,
        }
