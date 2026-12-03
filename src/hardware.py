"""Dual-hardware profile manager, VRAM hygiene, seed locking, and GPU mutex.

Targets two hardware environments seamlessly without hardcoded precision flags:
1. Laptop (`LAPTOP_RTX4070_8GB`): AMD Ryzen AI 9 HX 370 (64 GB RAM) + NVIDIA RTX 4070
   Mobile (8 GB VRAM, SM 8.9 -> native bfloat16, sdpa, 4-bit NF4).
2. Workstation (`WORKSTATION_3xV100_32GB`): AMD Threadripper (32 cores, 128 GB RAM) +
   3x NVIDIA V100 (32 GB VRAM each, SM 7.0 -> float16 ONLY, eager attention, fp32
   RMSNorm/logit-softcap stability guard, 3x parallel GPU locks).
"""

from __future__ import annotations

import gc
import json
import logging
import os
import random
import socket
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows CPU unit testing before torch install
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROJECT_SUBDIRS: tuple[str, ...] = (
    "data",
    "data/challenge_sets",
    "outputs",
    "outputs/checkpoints",
    "outputs/predictions",
    "outputs/evaluations",
    "outputs/figures",
    "scripts",
    "notebooks",
)


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or overridden compute profile driving precision and batch sizing."""

    name: str
    device: str
    gpu_id: int
    gpu_name: str
    gpu_count: int
    vram_gb: float
    compute_capability: tuple[int, int]
    supports_bf16: bool
    compute_dtype_name: str
    use_bf16: bool
    use_fp16: bool
    attn_implementation: str
    needs_fp32_norm_guard: bool
    use_4bit_default: bool
    num_cpu_workers: int
    default_per_device_batch_size: int
    default_grad_accum: int
    default_judge_model: str
    default_mode: str

    @property
    def compute_dtype(self) -> Any:
        """Return the matching `torch.dtype` object (or string if torch is absent)."""
        if torch is None:
            return self.compute_dtype_name
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping[self.compute_dtype_name]

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to JSON-safe dictionary."""
        data = asdict(self)
        data["compute_capability"] = list(self.compute_capability)
        return data


def ensure_project_dirs(root: str | Path = ".") -> list[Path]:
    """Create all standard project directories idempotently."""
    base = Path(root)
    created: list[Path] = []
    for rel in PROJECT_SUBDIRS:
        target = base / rel
        target.mkdir(parents=True, exist_ok=True)
        created.append(target)
    return created


def set_all_seeds(seed: int = 42) -> None:
    """Lock Python, NumPy, and PyTorch RNG states for deterministic reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)


def _build_profile_from_specs(
    *,
    gpu_id: int,
    gpu_name: str,
    gpu_count: int,
    vram_gb: float,
    compute_capability: tuple[int, int],
    cpu_count: int,
    override_profile: str | None = None,
) -> HardwareProfile:
    """Pure builder mapping raw device specs into a validated `HardwareProfile`."""
    major, minor = compute_capability
    effective_cpu_workers = max(2, min(16, cpu_count // 2 if cpu_count >= 4 else cpu_count))

    if override_profile == "CPU_ONLY" or gpu_count == 0:
        return HardwareProfile(
            name="CPU_ONLY",
            device="cpu",
            gpu_id=-1,
            gpu_name="CPU",
            gpu_count=0,
            vram_gb=0.0,
            compute_capability=(0, 0),
            supports_bf16=False,
            compute_dtype_name="float32",
            use_bf16=False,
            use_fp16=False,
            attn_implementation="eager",
            needs_fp32_norm_guard=False,
            use_4bit_default=False,
            num_cpu_workers=effective_cpu_workers,
            default_per_device_batch_size=1,
            default_grad_accum=32,
            default_judge_model="gemma4:12b",
            default_mode="smoke",
        )

    # NVIDIA Volta / Turing (SM 7.x, e.g. V100 32GB): NO native bfloat16, NO FlashAttention-2
    is_v100_class = (
        override_profile == "WORKSTATION_3xV100_32GB"
        or (major == 7 and vram_gb >= 20.0)
        or "V100" in gpu_name.upper()
    )
    if is_v100_class:
        return HardwareProfile(
            name="WORKSTATION_3xV100_32GB",
            device=f"cuda:{gpu_id}",
            gpu_id=gpu_id,
            gpu_name=gpu_name,
            gpu_count=gpu_count,
            vram_gb=round(vram_gb, 2),
            compute_capability=(major, minor),
            supports_bf16=False,
            compute_dtype_name="float16",
            use_bf16=False,
            use_fp16=True,
            attn_implementation="eager",
            needs_fp32_norm_guard=True,
            use_4bit_default=True,
            num_cpu_workers=min(16, max(8, effective_cpu_workers)),
            default_per_device_batch_size=8,
            default_grad_accum=4,  # effective batch size = 32
            default_judge_model="gemma4:31b",
            default_mode="full",
        )

    # Modern Ampere / Ada / Hopper (SM >= 8.0, e.g. RTX 4070 Mobile 8GB)
    supports_bf16 = major >= 8
    low_vram = vram_gb <= 12.5 or override_profile == "LAPTOP_RTX4070_8GB"
    profile_name = (
        override_profile
        if override_profile
        else ("LAPTOP_RTX4070_8GB" if low_vram else "WORKSTATION_MODERN_GPU")
    )
    per_device_bs = 4 if low_vram else 8
    grad_accum = 32 // per_device_bs  # strictly preserves effective batch size = 32

    return HardwareProfile(
        name=profile_name,
        device=f"cuda:{gpu_id}",
        gpu_id=gpu_id,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        vram_gb=round(vram_gb, 2),
        compute_capability=(major, minor),
        supports_bf16=supports_bf16,
        compute_dtype_name="bfloat16" if supports_bf16 else "float16",
        use_bf16=supports_bf16,
        use_fp16=not supports_bf16,
        attn_implementation="sdpa" if supports_bf16 else "eager",
        needs_fp32_norm_guard=not supports_bf16,
        use_4bit_default=True,
        num_cpu_workers=min(8, effective_cpu_workers) if low_vram else min(16, effective_cpu_workers),
        default_per_device_batch_size=per_device_bs,
        default_grad_accum=grad_accum,
        default_judge_model="gemma4:12b" if low_vram else "gemma4:31b",
        default_mode="smoke" if low_vram else "full",
    )


def get_hardware_profile(
    gpu_id: int = 0,
    override_profile: str | None = None,
) -> HardwareProfile:
    """Auto-detect active GPU/CPU environment and return a safe `HardwareProfile`.

    Never hardcodes `bf16=True` or `flash_attention_2`. Automatically detects
    RTX 4070 Mobile (SM 8.9, bf16, sdpa) vs. V100 (SM 7.0, fp16, eager, fp32 norm guard).
    """
    cpu_count = os.cpu_count() or 4

    if override_profile == "CPU_ONLY" or torch is None or not torch.cuda.is_available():
        return _build_profile_from_specs(
            gpu_id=-1,
            gpu_name="CPU",
            gpu_count=0,
            vram_gb=0.0,
            compute_capability=(0, 0),
            cpu_count=cpu_count,
            override_profile="CPU_ONLY",
        )

    gpu_count = int(torch.cuda.device_count())
    resolved_gpu_id = min(max(0, gpu_id), max(0, gpu_count - 1))
    props = torch.cuda.get_device_properties(resolved_gpu_id)
    vram_gb = float(props.total_memory) / (1024**3)
    cc = (int(props.major), int(props.minor))

    return _build_profile_from_specs(
        gpu_id=resolved_gpu_id,
        gpu_name=str(props.name),
        gpu_count=gpu_count,
        vram_gb=vram_gb,
        compute_capability=cc,
        cpu_count=cpu_count,
        override_profile=override_profile,
    )


def get_run_tag(
    mode: str,
    profile: HardwareProfile | None = None,
    tier: str | None = None,
) -> str:
    """Return canonical artifact suffix: `standard` (smoke), `medium`, or `large` (full/V100)."""
    mode_norm = str(mode).lower().strip()
    if mode_norm == "medium":
        return "medium"
    if tier == "large" or mode_norm == "full":
        return "large"
    if tier == "standard":
        return "standard"
    if profile is not None and "V100" in profile.name.upper():
        return "large"
    return "standard"


def get_data_dir(root: str | Path, mode: str, tier: str | None = None) -> Path:
    """Return mode-isolated parquet data directory (`data/<tag>/`), falling back to `data/` if needed."""
    base = Path(root)
    tag = get_run_tag(mode, tier=tier)
    tagged_dir = base / "data" / tag
    tagged_dir.mkdir(parents=True, exist_ok=True)
    return tagged_dir


def resolve_data_file(root: str | Path, filename: str, mode: str, tier: str | None = None) -> Path:
    """Locate a parquet split inside `data/<tag>/<filename>`, with fallback to legacy `data/<filename>`."""
    base = Path(root)
    tag = get_run_tag(mode, tier=tier)
    tagged = base / "data" / tag / filename
    if tagged.exists():
        return tagged
    return base / "data" / filename


def get_checkpoint_dir(root: str | Path, mode: str, tier: str, sys_id: str) -> Path:
    """Return mode-and-tier isolated LoRA checkpoint directory (`outputs/checkpoints/<tag>/<sys_id>`)."""
    tag = get_run_tag(mode, tier=tier)
    return Path(root) / "outputs" / "checkpoints" / tag / sys_id


def get_cache_dir(root: str | Path, mode: str, tier: str = "standard") -> Path:
    """Return shared cross-experiment prediction & neural-evaluation cache directory (`outputs/cache/<tag>`)."""
    tag = get_run_tag(mode, tier=tier)
    cache_dir = Path(root) / "outputs" / "cache" / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def tag_jsonl_path(path: str | Path, tier: str = "standard") -> Path:
    """Append `_<tier>` to a `.jsonl` prediction path unless already present."""
    p = Path(path)
    suffix_tag = f"_{tier}"
    if p.stem.endswith(suffix_tag):
        return p
    return p.with_name(f"{p.stem}{suffix_tag}{p.suffix}")


def save_dual_eval_json(
    payload: dict[str, Any],
    base_stem: str,
    mode: str,
    profile: HardwareProfile | None = None,
    eval_dir: str | Path = "outputs/evaluations",
    tier: str | None = None,
) -> tuple[Path, Path]:
    """Write both canonical `<stem>.json` and tagged `<stem>_<standard|large>.json`."""
    root = Path(eval_dir)
    root.mkdir(parents=True, exist_ok=True)
    tag = get_run_tag(mode, profile, tier=tier)
    payload_with_tag = {**payload, "run_tag": tag}
    serialized = json.dumps(payload_with_tag, indent=2, ensure_ascii=False)
    tagged_path = root / f"{base_stem}_{tag}.json"
    tagged_path.write_text(serialized, encoding="utf-8")
    return tagged_path, tagged_path


def get_bnb_4bit_config(
    profile: HardwareProfile,
    force_fp32_compute: bool = False,
) -> Any:
    """Build a 4-bit NF4 `BitsAndBytesConfig` matched to the active hardware profile.

    Args:
        profile: Active `HardwareProfile`.
        force_fp32_compute: If True, forces `bnb_4bit_compute_dtype=torch.float32`
            (useful as a fallback on V100 if fp16 matmuls overflow).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to construct BitsAndBytesConfig.")
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.float32 if force_fp32_compute else profile.compute_dtype
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def get_vram_stats(gpu_id: int = 0) -> dict[str, float]:
    """Return current allocated, reserved, and peak CUDA memory in MB."""
    if torch is None or not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}
    dev = f"cuda:{gpu_id}"
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(dev) / (1024**2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved(dev) / (1024**2), 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2),
    }


def flush_vram(tag: str = "", gpu_id: int = 0) -> dict[str, float]:
    """Aggressively reclaim Python and CUDA memory and log remaining VRAM usage."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    stats = get_vram_stats(gpu_id=gpu_id)
    prefix = f"[{tag}] " if tag else ""
    logger.info(
        "%sVRAM flushed -> allocated=%.2f MB, reserved=%.2f MB",
        prefix,
        stats["allocated_mb"],
        stats["reserved_mb"],
    )
    return stats


@contextmanager
def vram_safe_execution(label: str, gpu_id: int = 0) -> Iterator[dict[str, Any]]:
    """Context manager logging start/peak/end VRAM and always flushing on exit."""
    telemetry: dict[str, Any] = {"label": label, "gpu_id": gpu_id}
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(gpu_id)
    telemetry["start_vram"] = get_vram_stats(gpu_id=gpu_id)
    t0 = time.perf_counter()
    try:
        yield telemetry
    finally:
        telemetry["elapsed_s"] = round(time.perf_counter() - t0, 3)
        telemetry["peak_vram"] = get_vram_stats(gpu_id=gpu_id)
        telemetry["end_vram"] = flush_vram(tag=label, gpu_id=gpu_id)


@contextmanager
def gpu_lock(
    gpu_id: int = 0,
    lock_dir: str | Path = "outputs",
    timeout_s: float = 3600.0,
    poll_interval_s: float = 0.25,
) -> Iterator[Path]:
    """Acquire an exclusive per-GPU lockfile (`outputs/.gpu_<id>.lock`).

    Uses atomic `O_CREAT | O_EXCL` creation so parallel agents (Antigravity + Cursor)
    or multi-GPU workstation runners never collide on the same GPU.
    """
    lock_root = Path(lock_dir)
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f".gpu_{gpu_id}.lock"
    deadline = time.monotonic() + timeout_s
    acquired = False

    while not acquired:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                payload = json.dumps(
                    {
                        "pid": os.getpid(),
                        "host": socket.gethostname(),
                        "gpu_id": gpu_id,
                        "acquired_at": time.time(),
                    }
                )
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout_s}s waiting for GPU lock {lock_path}."
                )
            time.sleep(poll_interval_s)

    try:
        yield lock_path
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove GPU lockfile %s", lock_path)
