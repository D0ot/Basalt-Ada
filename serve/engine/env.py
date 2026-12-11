"""Typed BASALT_* runtime environment helpers shared across the Python server."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping

_TRUE_TOKENS = frozenset({"1", "true", "on", "yes"})
_FALSE_TOKENS = frozenset({"0", "false", "off", "no"})
REDACTED_VALUE = "***REDACTED***"
_SECRET_SEGMENTS = frozenset({
    "key", "keys", "token", "tokens", "secret", "secrets",
    "password", "passwd", "credential", "credentials", "private", "bearer",
})
_PATH_SUFFIX_SEGMENTS = frozenset({"file", "path", "dir"})
_NON_ENGINE_PREFIXES = (
    "BASALT_GRAMMAR_",
    "BASALT_BENCH_",
    "BASALT_BATCH_IDENTITY_",
    "BASALT_STDIN_STOP_",
    "BASALT_TOKENIZER_",
    "BASALT_TEST_",
    "BASALT_REVIEW_APP_",
    "BASALT_MODEL_",
)
_NON_ENGINE_EXACT = frozenset({
    "BASALT_VERSION",
    "BASALT_API_KEY",
    "BASALT_API_KEY_FILE",
    "BASALT_ALLOW_UNAUTHENTICATED",
    "BASALT_ALLOW_LOCAL_FILES",
    "BASALT_ALLOW_EMPTY_AUTHORIZED_KEYS",
    "BASALT_MAX_HTTP_THREADS",
    "BASALT_PRECISION_MODE",
    "BASALT_MODEL",
    "BASALT_MODELS",
    "BASALT_PLE_MODEL",
    "BASALT_DIR",
    "BASALT_BUILD",
    "BASALT_BIN",
    "BASALT_PYTHON",
    "BASALT_VENV",
    "BASALT_TESTING",
    "BASALT_RUNTIME_OUTPUT_DIR",
    "BASALT_SOURCE_DIR",
    "BASALT_CMAKE_ROOT",
})

KNOWN_ENGINE_ENV_KNOBS: dict[str, tuple[str, str]] = {
    "BASALT_ADA_FP4_PREFILL": ("1", "enable sm_89 4-bit expert prefill kernels"),
    "BASALT_ADA_READAHEAD": ("0", "enable L2 streaming read-ahead below sm_90"),
    "BASALT_ASYNC_LOAN_RETURN": ("1", "return borrowed prompt-workspace slots asynchronously"),
    "BASALT_BF16_MMA": ("0", "use BF16 Tensor Core MMA on multi-column BF16 projections"),
    "BASALT_BM3_ZHA": ("", "MLA-ZHA reference archive (.zhar) path"),
    "BASALT_BM3_ZHA_BUDGET": ("0.16", "MLA-ZHA selection budget fraction"),
    "BASALT_BM3_ZHA_MAX": ("256", "MLA-ZHA max selected chunks"),
    "BASALT_BM3_ZHA_POOL": ("384", "MLA-ZHA resident chunk pool size"),
    "BASALT_BM3_ZHA_RECENT": ("1024", "MLA-ZHA recent window tokens"),
    "BASALT_BM3_ZHA_STICK": ("1.0", "MLA-ZHA stickiness weight"),
    "BASALT_DF2_DYN_HEAD": ("1", "adaptively score 4 vs 7 listed draft-head columns"),
    "BASALT_DFLASH2_GRAPH": ("1", "capture block-drafter step as a CUDA graph"),
    "BASALT_DFLASH2_HEAD": ("listed", "block-drafter LM head mode (listed|whole)"),
    "BASALT_DFLASH2_SHIFT": ("1", "block-drafter position shift"),
    "BASALT_DTC_MASK": ("arch", "bitmask of decode stages routed to dense_tc"),
    "BASALT_DTC_TILE": ("arch", "dense_tc shared-memory tile cap (0|1|auto)"),
    "BASALT_DTC_TYPES": ("511", "bitmask of quantization formats routed to dense_tc"),
    "BASALT_DUAL_MTP_TH": ("auto", "multi-slot adaptive MTP cutoff (auto|off|<float>)"),
    "BASALT_GDN_PAIR": ("auto", "pair GDN qkv + gate projections in dense_tc_pair"),
    "BASALT_HC8_ATTN_Q8": ("1", "fuse inline Q8_1 quantization into Half-0 hc8_up"),
    "BASALT_HC8_FFN_Q8": ("1", "fuse inline Q8_1 quantization into Half-1 hc8_up"),
    "BASALT_HC_FFN": ("auto", "fuse Half-1 hyper-connection read in verify graph"),
    "BASALT_HC_FUSED": ("auto", "enable fused hyper-connection read kernel"),
    "BASALT_INK_ZHA": ("", "ZHA reference archive (.zhar) path"),
    "BASALT_INK_ZHA_BUDGET": ("0.16", "ZHA selection budget fraction"),
    "BASALT_INK_ZHA_MAX": ("512", "ZHA max selected chunks"),
    "BASALT_INK_ZHA_POOL": ("600", "ZHA resident chunk pool size"),
    "BASALT_L2_PERSIST": ("0", "pin hot score/KV scratch windows in GPU persisting L2 cache"),
    "BASALT_MMAP_PREFETCH": ("1", "prefetch memory-mapped spilled expert ranges"),
    "BASALT_NVFP4_ROT": ("0", "apply Walsh-Hadamard rotation to NVFP4 KV cells"),
    "BASALT_NVFP4_VBIAS": ("1", "apply 16x E4M3 scale bias on NVFP4 V micro-blocks"),
    "BASALT_QSA_DEC_TC": ("0", "use BF16 Tensor Core MMA in sparse decode attention"),
    "BASALT_QSA_FP8_MMA": ("1", "use sm_89+ FP8 E4M3 Tensor Core MMA on --qsa-idx fp8 prompt scoring"),
    "BASALT_QSA_IDX_FP8": ("0", "default --qsa-idx auto to FP8 E4M3 pooled keys"),
    "BASALT_QSA_PREFILL_FP32": ("auto", "3xTF32 block threshold for FP32 sparse indexer"),
    "BASALT_SH_DEFER_GATE": ("1", "defer shared-expert gate multiply after down projection"),
    "BASALT_SH_DTC": ("auto", "route shared expert through dense_tc vs MMVQ"),
    "BASALT_SUB8_GY": ("auto", "sub-8-token IQ expert grid.y split cap (auto|<int>)"),
    "BASALT_VISION_CPU": ("0", "run in-engine vision tower lazily on CPU"),
    "BASALT_WARM_ALL_BATCH_GRAPHS": ("1", "eagerly capture all 1..max_t batch verify graphs"),
    "BASALT_ZHA_GRAPHS": ("1", "capture ZHA decode attention CUDA graphs"),
    "BASALT_ZHA_PREFILL_CACHE": ("1", "cache ZHA prefill intermediate blocks"),
    "BASALT_ZHA_PREFILL_OVERLAP": ("1", "overlap ZHA prefill group scoring"),
}


def is_sensitive_name(name: str) -> bool:
    """Matches C++ basalt::platform::env::is_sensitive_name."""
    s = (name or "").strip()
    if not s or s.upper().startswith("BASALT_ALLOW_"):
        return False
    segs = [seg.lower() for seg in s.split("_") if seg]
    if not segs:
        return False
    if not any(seg in _SECRET_SEGMENTS for seg in segs):
        return False
    if segs[-1] in _PATH_SUFFIX_SEGMENTS:
        return False
    return True


def redact_for_log(name: str, value: str) -> str:
    return REDACTED_VALUE if is_sensitive_name(name) else value


def is_non_engine_var(name: str) -> bool:
    if len(name) > 5 and name.endswith("_PACK"):
        return True
    if name.startswith(_NON_ENGINE_PREFIXES):
        return True
    return name in _NON_ENGINE_EXACT


def parse_bool_opt(raw: str | None) -> bool | None:
    """Matches C++ basalt::platform::env::parse_bool_opt."""
    if raw is None:
        return None
    s = raw.strip().lower()
    if not s:
        return None
    if s in _TRUE_TOKENS:
        return True
    if s in _FALSE_TOKENS:
        return False
    try:
        return int(s, 10) != 0
    except ValueError:
        return None


def get_bool(name: str, default: bool = False, environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    parsed = parse_bool_opt(env.get(name))
    return default if parsed is None else parsed


def get_int(name: str, default: int, min_val: int | None = None, max_val: int | None = None,
            environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip(), 10)
    except ValueError:
        return default
    if min_val is not None and val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def get_float(name: str, default: float, min_val: float | None = None, max_val: float | None = None,
              environ: Mapping[str, str] | None = None) -> float:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    if min_val is not None and val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def set_vision_cpu(env: dict[str, str], enabled: bool = True) -> None:
    if enabled:
        env["BASALT_VISION_CPU"] = "1"
    else:
        env.pop("BASALT_VISION_CPU", None)


def active_overrides(environ: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """Sorted `(name, redacted_trimmed_value)` pairs for active runtime `BASALT_*` engine overrides."""
    env = os.environ if environ is None else environ
    items: list[tuple[str, str]] = []
    for k, v in env.items():
        if not k.startswith("BASALT_") or is_non_engine_var(k):
            continue
        trimmed = v.strip()
        if trimmed:
            items.append((k, redact_for_log(k, trimmed)))
    items.sort()
    return items


def allow_unauthenticated() -> bool:
    return get_bool("BASALT_ALLOW_UNAUTHENTICATED", False)


def allow_local_files() -> bool:
    return get_bool("BASALT_ALLOW_LOCAL_FILES", False)


def max_http_threads(default: int = 64) -> int:
    return get_int("BASALT_MAX_HTTP_THREADS", default, min_val=1)
