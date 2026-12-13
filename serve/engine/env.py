"""Unified environment-variable parsing helpers mirroring include/basalt/platform/env.hpp.

All parsers trim ASCII whitespace first, treat unset or empty strings ("") as unspecified (returning `default`),
perform strict full-string matching, and emit a single deduplicated warning on stderr before falling back to `default`.
"""
from __future__ import annotations

import math
import os
import re
import sys
from typing import Mapping, Sequence, TypeVar

T = TypeVar("T")

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", "n", "f"})
_AUTO_TOKENS = frozenset({"auto", "default", "-1"})
_INT_RE = re.compile(r"^[+-]?(?:[0-9]+|0[xX][0-9a-fA-F]+)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_WARNED: set[str] = set()


def _warn_once(name: str, msg: str) -> None:
    if name not in _WARNED:
        _WARNED.add(name)
        sys.stderr.write(f"basalt env: warning: {msg}\n")
        sys.stderr.flush()


def reset_env_warnings_for_testing() -> None:
    _WARNED.clear()


def get_env_trimmed(name: str, environ: Mapping[str, str] | None = None) -> str | None:
    src = os.environ if environ is None else environ
    raw = src.get(name)
    if raw is None:
        return None
    trimmed = raw.strip(" \t\r\n")
    return trimmed if trimmed else None


def env_bool(name: str, default: bool, environ: Mapping[str, str] | None = None) -> bool:
    raw = get_env_trimmed(name, environ)
    if raw is None:
        return default
    lo = raw.lower()
    if lo in _TRUE_TOKENS:
        return True
    if lo in _FALSE_TOKENS:
        return False
    _warn_once(
        name,
        f"invalid boolean {name}='{raw}' (expected 0/1/true/false/on/off/yes/no); "
        f"using default {'true' if default else 'false'}",
    )
    return default


def env_tristate(name: str, default: int = -1, environ: Mapping[str, str] | None = None) -> int:
    """Returns -1 (Auto), 0 (Off), or 1 (On)."""
    raw = get_env_trimmed(name, environ)
    if raw is None:
        return default
    lo = raw.lower()
    if lo in _AUTO_TOKENS:
        return -1
    if lo in _TRUE_TOKENS:
        return 1
    if lo in _FALSE_TOKENS:
        return 0
    dname = "auto" if default < 0 else ("true" if default > 0 else "false")
    _warn_once(
        name,
        f"invalid tristate {name}='{raw}' (expected auto/0/1/true/false/on/off/yes/no); using default {dname}",
    )
    return default


def env_int(
    name: str,
    default: int,
    min_val: int,
    max_val: int,
    environ: Mapping[str, str] | None = None,
) -> int:
    raw = get_env_trimmed(name, environ)
    if raw is None:
        return default
    ok = _INT_RE.fullmatch(raw) is not None
    val = default
    if ok:
        s = raw
        neg = False
        if s[0] in "+-":
            neg = s[0] == "-"
            s = s[1:]
        base = 16 if s.startswith(("0x", "0X")) else 10
        if base == 16:
            s = s[2:]
        try:
            mag = int(s, base)
            val = -mag if neg else mag
        except ValueError:
            ok = False
    if ok and min_val <= val <= max_val:
        return val
    _warn_once(
        name,
        f"invalid integer {name}='{raw}' (expected integer in [{min_val}, {max_val}]); using default {default}",
    )
    return default


def env_float(
    name: str,
    default: float,
    min_val: float,
    max_val: float,
    environ: Mapping[str, str] | None = None,
) -> float:
    raw = get_env_trimmed(name, environ)
    if raw is None:
        return default
    ok = _FLOAT_RE.fullmatch(raw) is not None
    val = default
    if ok:
        try:
            val = float(raw)
            mantissa = raw.split("e", 1)[0].split("E", 1)[0]
            has_nonzero_digit = any("1" <= ch <= "9" for ch in mantissa)
            # Match C++ std::from_chars ERANGE rejection on nonzero-mantissa underflow to 0.0 (e.g. '1e-400').
            ok = math.isfinite(val) and not (val == 0.0 and has_nonzero_digit)
        except ValueError:
            ok = False
    if ok and min_val <= val <= max_val:
        return val
    _warn_once(
        name,
        f"invalid float {name}='{raw}' (expected finite number in [{min_val:g}, {max_val:g}]); using default {default:g}",
    )
    return default


def env_enum(
    name: str,
    default: T,
    entries: Sequence[tuple[str, T]],
    environ: Mapping[str, str] | None = None,
) -> T:
    raw = get_env_trimmed(name, environ)
    if raw is None:
        return default
    lo = raw.lower()
    for token, value in entries:
        if lo == token.lower():
            return value
    allowed = "/".join(t for t, _ in entries)
    _warn_once(name, f"invalid enum {name}='{raw}' (expected one of {allowed}); using default")
    return default
