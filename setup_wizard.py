#!/usr/bin/env python3
"""Setup wizard, config writer, budget formatting and auth probe for colabctl.

Stdlib only (Python 3.9+).  This module is imported lazily by colabctl so
``setup --dry-run`` can set ``sys.dont_write_bytecode = True`` before importing
it and can avoid touching state, credentials, the network or a worker.
"""

from __future__ import annotations

import json
import os
import re
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import termios
import tty
from pathlib import Path

SCHEMA_VERSION = 1
AUTH_SCHEMA_VERSION = 1
AUTH_COMMAND = "colab usage"
AUTH_TIMEOUT = 20
AUTH_STATUSES = ("authenticated", "unauthenticated", "AUTH_UNKNOWN")
ENV_BACKUP_SUFFIX = ".bak"

# Keep in sync with colab.env.example.  Used to reject typos before any write.
DEFAULT_KNOWN_KEYS = {
    "COLAB_SESSION", "COLAB_GPU", "COLAB_HIGH_MEM", "COLAB_PROJECT",
    "POLY_DATA", "POLY_REPO", "POLY_REF", "HF_TOKEN", "POLY_FAMILY", "POLY_MODEL",
    "POLY_CONTEXT", "POLY_KV", "POLY_PORT", "POLY_MTP", "POLY_DRAFTER",
    "POLY_ARGS", "FREE_FAMILY", "FREE_MODEL", "FREE_CONTEXT",
    "PRO_MIN_RAM_GB", "TIER", "POLY_PREFETCH", "OVERRIDE_HF_REPO",
    "OVERRIDE_VARIANT", "OVERRIDE_SHA256", "OVERRIDE_ALLOW_UNVERIFIED",
    "KEEP_ORIGINAL", "TUNNEL_IDENTITY", "AUTO_KEYGEN", "TUNNEL_PORT",
    "CU_BUDGET_SOFT", "CU_BUDGET_HARD", "IDLE_MIN", "MAX_SESSION_MIN",
    "WATCH_POLL", "UNREACHABLE_STOP_MIN", "HEALTH_TIMEOUT",
    "CLEANUP_ON_FAILURE", "RENDER_CLIENTS", "CLIENTS_OUT",
}

SECRET_CONFIG_KEYS = ("HF_TOKEN", "TUNNEL_IDENTITY")

BOOL_KEYS = {
    "COLAB_HIGH_MEM", "OVERRIDE_ALLOW_UNVERIFIED", "KEEP_ORIGINAL",
    "AUTO_KEYGEN", "CLEANUP_ON_FAILURE", "RENDER_CLIENTS",
}

INT_RULES = {
    "POLY_CONTEXT": (1024, 1048576),
    "FREE_CONTEXT": (1024, 1048576),
    "PRO_MIN_RAM_GB": (4, 1024),
    "CU_BUDGET_SOFT": (0, None),
    "CU_BUDGET_HARD": (1, None),
    "IDLE_MIN": (0, 10080),
    "MAX_SESSION_MIN": (1, 10080),
    "WATCH_POLL": (5, 600),
    "UNREACHABLE_STOP_MIN": (1, 1440),
    "HEALTH_TIMEOUT": (120, 7200),
}

# Time-valued config keys also accept duration strings such as `1h`, `1.5h`,
# `90m`, `2h`, `1h30m` or `7d` (and `45m`/`2700s` for second-valued keys).
# Values are normalized to the integer unit stored in colab.env.
MINUTE_DURATION_KEYS = {"IDLE_MIN", "MAX_SESSION_MIN", "UNREACHABLE_STOP_MIN"}
SECOND_DURATION_KEYS = {"WATCH_POLL", "HEALTH_TIMEOUT"}
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-z]+)")
_DURATION_FULL_RE = re.compile(r"(?:\s*\d+(?:\.\d+)?\s*[A-Za-z]+\s*)+")
_DURATION_UNIT_SECONDS = {
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
}


def _parse_duration(value, unit: str) -> int:
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if not text or not _DURATION_FULL_RE.fullmatch(text):
        raise ValueError(f"invalid duration: {value!r}")
    total_seconds = 0.0
    for number, suffix in _DURATION_PART_RE.findall(text):
        factor = _DURATION_UNIT_SECONDS.get(suffix.lower())
        if factor is None:
            raise ValueError(f"unknown duration unit: {suffix!r}")
        total_seconds += float(number) * factor
    divisor = 60.0 if unit == "minutes" else 1.0
    total = total_seconds / divisor
    if abs(total - round(total)) > 1e-9:
        raise ValueError(f"duration must be a whole number of {unit}")
    return int(round(total))


def parse_duration_minutes(value) -> int:
    """Parse minutes or a duration like 1h, 2h, 90m, 1.5h, 1h30m or 7d."""
    return _parse_duration(value, "minutes")


def parse_duration_seconds(value) -> int:
    """Parse seconds or a duration like 45m, 5m, 1h or 2700s."""
    return _parse_duration(value, "seconds")

# Keep in sync with remote/patch_config.py ALLOWED_KV.
ALLOWED_KV = {"int8", "q4_0", "k8v4", "fp16", "q8_0", "int8k", "fp8",
              "nvfp4", "fp4"}

KNOWN_MODELS = {
    "qwen4": ["UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS",
              "UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"],
    "qwen4-gsq": ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"],
    "inkling": ["UD-Q2_K_XL", "UD-Q3_K_XL", "IQ3_S", "UD-Q4_K_XL"],
    "tiel": ["UD-IQ3_XXS", "UD-Q3_K_XL", "UD-Q4_K_XL"],
    "qwen36": ["UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL"],
    "lfm25": ["UD-Q4_K_XL", "UD-Q3_K_XL", "QAD-Q4_0", "UD-Q6_K_XL", "Q8_0"],
    "gemma4": ["UD-Q4_K_XL"],
    "ornith": ["APEX-I-COMPACT", "APEX-I-MINI", "APEX-I-QUALITY"],
}

# `config set` is deliberately narrower than the env schema: no secrets, no
# credential/key paths and no arbitrary repository overrides.
CONFIG_SET_ALLOWLIST = {
    "COLAB_SESSION", "COLAB_GPU", "COLAB_HIGH_MEM", "POLY_FAMILY",
    "POLY_MODEL", "POLY_CONTEXT", "POLY_KV", "POLY_PORT", "POLY_REF",
    "POLY_MTP",
    "POLY_DRAFTER", "FREE_FAMILY", "FREE_MODEL", "FREE_CONTEXT",
    "PRO_MIN_RAM_GB", "TIER", "CU_BUDGET_SOFT", "CU_BUDGET_HARD",
    "IDLE_MIN", "MAX_SESSION_MIN", "WATCH_POLL", "UNREACHABLE_STOP_MIN",
    "HEALTH_TIMEOUT", "CLEANUP_ON_FAILURE", "RENDER_CLIENTS", "CLIENTS_OUT",
}

# `config apply --json` is used by the native TUI Settings screens (validated
# JSON on stdin with a backup). It extends config set with the non-secret
# custom/abliterated GGUF overlay keys; secrets stay out of both allowlists.
CONFIG_APPLY_ALLOWLIST = CONFIG_SET_ALLOWLIST | {
    "OVERRIDE_HF_REPO", "OVERRIDE_VARIANT", "OVERRIDE_SHA256",
    "OVERRIDE_ALLOW_UNVERIFIED", "KEEP_ORIGINAL",
}

BUDGET_CHOICES = {
    "light": {"soft": 5, "hard": 10},
    "standard": {"soft": 20, "hard": 40},
}
GPU_RATES_CU_HR = {"T4": 2.17, "L4": 2.72}
GPU_BUDGET_HOURS = {
    10: {"T4": 4.6, "L4": 3.7},
    40: {"T4": 18.4, "L4": 14.7},
}
SPEND_ESTIMATE_MINUTES = 10
# With POLY_REF=latest-release the ready-made strata-poly engine is used, so a
# fresh Free-shaped start observed ~4 min (weights download + setup on 2 vCPU).
# Keep a generous 45-minute health window for slower 2-vCPU setup, downloads
# and network variance while still allowing explicit cancellation.
FREE_HEALTH_TIMEOUT = 2700

PLAN_INFO = {
    "free": {
        "plan": "Free-shaped",
        "tier": "free",
        "gpu": "T4",
        "high_mem": False,
        "tradeoff": "12 GB T4; small inkling profile; CU metering depends on your Colab account",
    },
    "paid-t4": {
        "plan": "Paid T4",
        "tier": "pro",
        "gpu": "T4",
        "high_mem": True,
        "tradeoff": "paid compute units (~2.17 CU/hr); High-RAM T4; qwen4 profile",
    },
    "paid-l4": {
        "plan": "Paid L4",
        "tier": "pro",
        "gpu": "L4",
        "high_mem": True,
        "tradeoff": "paid compute units (~2.72 CU/hr); faster L4; qwen4 profile",
    },
}

# GPUs the setup wizard offers as validated paid choices. Other schema values
# (G4/H100/A100) remain manual colab.env settings until rates/availability are
# verified. Costs come from GPU_RATES_CU_HR/GPU_BUDGET_HOURS above.
SETUP_GPU_CHOICES = ("T4", "L4")
GPU_DESCRIPTIONS = {
    "T4": "High-RAM T4, 15 GiB VRAM",
    "L4": "24 GiB VRAM, faster",
}


def _model_entry(family, model, context, detail, status="measured",
                 default_for=()):
    return {
        "family": family,
        "model": model,
        "context": context,
        "detail": detail,
        "status": status,
        "default_for": tuple(default_for),
    }


# Curated setup choices. Paid covers every family/tier in KNOWN_MODELS (with
# unmeasured profiles clearly marked); Free lists the measured profile plus
# upstream-estimated fits for the 15 GiB T4 / 12 GB RAM Free-shaped profile
# (unmeasured entries are marked and warn in review). Contexts are
# recommendations (L4 entries can use a larger window where measured) and can
# be overridden with --context or colabctl config set POLY_CONTEXT=... /
# FREE_CONTEXT=....
PAID_MODEL_CHOICES = [
    _model_entry("qwen4", "UD-Q2_K_XL", 65536,
                 "27.7 GB · RAM floor ~20 GB · 88.8-90% resident on T4 · 54-71 tok/s · measured",
                 default_for=("T4",)),
    _model_entry("qwen4", "UD-IQ2_XS", 131072,
                 "24.5 GB · RAM floor ~16 GB · 100% resident on T4 · 69-90 tok/s · measured"),
    _model_entry("qwen4", "UD-Q3_K_XL", {"T4": 65536, "L4": 131072},
                 "30.9 GB · RAM floor ~24 GB · 72.6% resident on T4, 100% on L4 · 53-68 tok/s · measured",
                 default_for=("L4",)),
    _model_entry("qwen4", "UD-IQ4_XS", 65536,
                 "32.0 GB · RAM floor ~24 GB · 68.9% resident on T4 · 63-77 tok/s · measured"),
    _model_entry("qwen4", "UD-Q4_K_XL", 65536,
                 "36.2 GB · RAM floor ~32 GB · 55.2% resident on T4 · 43-58 tok/s · measured"),
    _model_entry("qwen4", "UD-Q6_K_XL", 65536,
                 "larger qwen4 tier · slower/heavier than Q4 · unmeasured here",
                 status="unmeasured"),
    _model_entry("qwen4", "UD-Q8_K_XL", 32768,
                 "largest qwen4 tier · may exceed Pro RAM/VRAM · unmeasured here",
                 status="unmeasured"),
    _model_entry("qwen4-gsq", "IQ2_S", 65536,
                 "35.1 GB incl. table · RAM floor ~16 GB · ISTA published scores; not measured here",
                 status="unmeasured"),
    _model_entry("qwen4-gsq", "Q2_K_XL", 65536,
                 "36.2 GB incl. table · RAM floor ~20 GB · ISTA published scores; not measured here",
                 status="unmeasured"),
    _model_entry("qwen4-gsq", "IQ3_XXS", 65536,
                 "37.3 GB incl. table · RAM floor ~24 GB · ISTA published scores (100.2%); not measured here",
                 status="unmeasured"),
    _model_entry("qwen4-gsq", "IQ3_S", 65536,
                 "38.4 GB incl. table · RAM floor ~32 GB · ISTA published scores; not measured here",
                 status="unmeasured"),
    _model_entry("tiel", "UD-IQ3_XXS", 65536,
                 "14 GB · RAM floor ~18 GB · 100% resident on T4 · 41-59 tok/s · measured"),
    _model_entry("tiel", "UD-Q3_K_XL", 65536,
                 "larger tiel tier · unmeasured here", status="unmeasured"),
    _model_entry("tiel", "UD-Q4_K_XL", 65536,
                 "largest tiel tier · unmeasured here", status="unmeasured"),
    _model_entry("qwen36", "UD-IQ2_XS", 65536,
                 "13 GB · RAM floor ~17 GB · mature 35B-A3B fallback · not measured here",
                 status="unmeasured"),
    _model_entry("qwen36", "UD-Q2_K_XL", 65536,
                 "qwen36 fallback tier · unmeasured here", status="unmeasured"),
    _model_entry("qwen36", "UD-Q3_K_XL", 65536,
                 "qwen36 fallback tier · unmeasured here", status="unmeasured"),
    _model_entry("qwen36", "UD-Q4_K_XL", 65536,
                 "qwen36 fallback tier · unmeasured here", status="unmeasured"),
    _model_entry("inkling", "UD-Q2_K_XL", 32768,
                 "9.7 GB · 100% resident on T4 · 24.6 tok/s measured on free T4"),
    _model_entry("inkling", "IQ3_S", 32768,
                 "12.0 GB · fits T4 · not free-tier measured", status="unmeasured"),
    _model_entry("inkling", "UD-Q3_K_XL", 32768,
                 "14.2 GB · fits T4 · unmeasured here", status="unmeasured"),
    _model_entry("inkling", "UD-Q4_K_XL", 32768,
                 "18.2 GB · fits T4, borderline VRAM · unmeasured here",
                 status="unmeasured"),
    _model_entry("lfm25", "UD-Q4_K_XL", 32768,
                 "14.9 GB · 24B-A2B · RAM ~20 GB beside 8 GB card · unmeasured here",
                 status="unmeasured"),
    _model_entry("lfm25", "UD-Q3_K_XL", 32768,
                 "10.9 GB · 24B-A2B · fits 15 GiB T4 whole by upstream estimate; unmeasured on free T4",
                 status="unmeasured"),
    _model_entry("lfm25", "QAD-Q4_0", 32768,
                 "13.6 GB · Liquid AI 4-bit file · RAM ~18 GB beside 8 GB card · unmeasured here",
                 status="unmeasured"),
    _model_entry("lfm25", "UD-Q6_K_XL", 32768,
                 "21.9 GB · 24B-A2B · RAM ~27 GB beside 8 GB card · unmeasured here",
                 status="unmeasured"),
    _model_entry("lfm25", "Q8_0", 32768,
                 "25.5 GB · 24B-A2B · RAM ~31 GB beside 8 GB card · unmeasured here",
                 status="unmeasured"),
    _model_entry("gemma4", "UD-Q4_K_XL", 65536,
                 "~16 GB · 4B active · unverified/unmeasured here", status="unmeasured"),
    _model_entry("ornith", "APEX-I-COMPACT", 65536,
                 "14.4 GB · leanest VRAM footprint · unmeasured here", status="unmeasured"),
    _model_entry("ornith", "APEX-I-MINI", 65536,
                 "ornith APEX tier · unmeasured here", status="unmeasured"),
    _model_entry("ornith", "APEX-I-QUALITY", 65536,
                 "ornith APEX tier · unmeasured here", status="unmeasured"),
]

FREE_MODEL_CHOICES = [
    _model_entry("inkling", "UD-Q2_K_XL", 32768,
                 "9.7 GB · 100% resident on free T4 · 24.6 tok/s · measured; qwen4 needs 16-20+ GB RAM",
                 default_for=("T4",)),
    _model_entry("inkling", "IQ3_S", 32768,
                 "12.0 GB · 3.5-bit GSQ-RCO · fits 12/16 GB cards whole per upstream; unmeasured on free T4",
                 status="unmeasured"),
    _model_entry("lfm25", "UD-Q3_K_XL", 32768,
                 "10.9 GB · 24B-A2B · fits 15 GiB T4 whole by upstream estimate; unmeasured on free T4",
                 status="unmeasured"),
]


class SetupError(Exception):
    """A safe, user-facing setup/config error."""


# ───────────────────────────────────────────────────────────────────────────
# env parsing / validation / atomic writer
# ───────────────────────────────────────────────────────────────────────────

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _strip_comment(val: str) -> str:
    marker = re.search(r"(?:^|\s)#", val)
    return val[: marker.start()].rstrip() if marker else val.strip()


def _unquote(val: str) -> str:
    out = []
    i = 0
    quote = val[0]
    i = 1
    while i < len(val):
        ch = val[i]
        if ch == "\\" and i + 1 < len(val):
            out.append(val[i + 1])
            i += 2
            continue
        if ch == quote:
            return "".join(out)
        out.append(ch)
        i += 1
    raise ValueError("unclosed quote")


def parse_env_text(text: str, strict: bool = False) -> tuple:
    """Return (values, errors). Matches colabctl's parser; never executes."""
    values: dict = {}
    errors: list = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            if strict:
                errors.append(f"line {lineno}: not KEY=value")
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not _KEY_RE.fullmatch(key):
            if strict:
                errors.append(f"line {lineno}: invalid key {key!r}")
            continue
        try:
            if val and val[0] in "\"'":
                parsed = _unquote(val)
                rest = val[len(parsed) + 2:].strip()
                if rest and not rest.startswith("#") and strict:
                    errors.append(f"line {lineno}: trailing text after quote")
            else:
                parsed = _strip_comment(val)
        except ValueError:
            if strict:
                errors.append(f"line {lineno}: unclosed quote")
            parsed = ""
        values[key] = parsed
    return values, errors


def parse_env_file(path: Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    return parse_env_text(text)[0]


def _normalize_bool(value: str) -> str:
    low = str(value).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return "true"
    if low in ("0", "false", "no", "off"):
        return "false"
    raise SetupError(f"expected true/false, got {value!r}")


def validate_config_value(key: str, value, known_keys=None) -> str:
    """Validate one schema value and return its normalized string form."""
    known = set(known_keys or DEFAULT_KNOWN_KEYS)
    if key not in known:
        raise SetupError(f"unknown configuration key: {key}")
    raw = "" if value is None else str(value)
    if "\n" in raw or "\r" in raw or "\x00" in raw:
        raise SetupError(f"{key} must be a single line without NUL bytes")

    if key in BOOL_KEYS:
        return _normalize_bool(raw)

    if key in INT_RULES:
        text = raw.strip()
        if key in MINUTE_DURATION_KEYS:
            try:
                number = parse_duration_minutes(text)
            except ValueError:
                raise SetupError(
                    f"{key} must be minutes or a duration like 1h or 90m, "
                    f"got {raw!r}")
        elif key in SECOND_DURATION_KEYS:
            try:
                number = parse_duration_seconds(text)
            except ValueError:
                raise SetupError(
                    f"{key} must be seconds or a duration like 45m or 2700s, "
                    f"got {raw!r}")
        else:
            if not re.fullmatch(r"-?\d+", text):
                raise SetupError(f"{key} must be an integer, got {raw!r}")
            number = int(text)
        low, high = INT_RULES[key]
        if number < low or (high is not None and number > high):
            bound = f">= {low}" if high is None else f"{low}-{high}"
            raise SetupError(f"{key} must be {bound}, got {number}")
        return str(number)

    if key == "POLY_PORT":
        if raw.strip().lower() == "auto":
            return "auto"
        if not re.fullmatch(r"\d+", raw.strip()):
            raise SetupError(f"POLY_PORT must be a port number or auto, got {raw!r}")
        port = int(raw.strip())
        if not 1 <= port <= 65535:
            raise SetupError(f"POLY_PORT must be 1-65535, got {port}")
        if port == 8080:
            raise SetupError("POLY_PORT=8080 is taken by Colab's node process")
        return str(port)

    if key == "TUNNEL_PORT":
        if not re.fullmatch(r"\d+", raw.strip()):
            raise SetupError(f"TUNNEL_PORT must be a port number, got {raw!r}")
        port = int(raw.strip())
        if not 1024 <= port <= 65535:
            raise SetupError(
                f"TUNNEL_PORT must be 1024-65535 (non-root local listener), got {port}")
        if port == 8080:
            raise SetupError("TUNNEL_PORT=8080 is taken by Colab's node process")
        return str(port)

    if key == "TIER":
        low = raw.strip().lower()
        if low not in ("auto", "free", "pro"):
            raise SetupError("TIER must be auto, free or pro")
        return low

    if key == "COLAB_GPU":
        up = raw.strip().upper()
        if up not in ("T4", "L4", "G4", "H100", "A100"):
            raise SetupError("COLAB_GPU must be T4, L4, G4, H100 or A100")
        return up

    if key in ("POLY_FAMILY", "FREE_FAMILY"):
        fam = raw.strip()
        if fam not in KNOWN_MODELS:
            raise SetupError(f"{key} must be one of: {', '.join(KNOWN_MODELS)}")
        return fam

    if key in ("POLY_MODEL", "FREE_MODEL"):
        model = raw.strip()
        if not model or not re.fullmatch(r"[A-Za-z0-9._+-]+", model):
            raise SetupError(f"{key} must be a model token, got {raw!r}")
        return model

    if key == "POLY_KV":
        kv = raw.strip()
        if kv not in ALLOWED_KV:
            raise SetupError(
                f"POLY_KV must be one of: {', '.join(sorted(ALLOWED_KV))}")
        return kv

    if key == "POLY_MTP":
        val = raw.strip().lower()
        if val not in ("on", "off"):
            raise SetupError("POLY_MTP must be on or off")
        return val

    if key == "POLY_DRAFTER":
        val = raw.strip()
        if val not in ("mtp", "dflash2", "dfly2"):
            raise SetupError("POLY_DRAFTER must be mtp, dflash2 or dfly2")
        return val

    if key in ("COLAB_PROJECT", "POLY_DATA"):
        path = raw.strip()
        if not path.startswith("/"):
            raise SetupError(f"{key} must be an absolute path")
        if path.rstrip("/") in ("", "/content") or ".." in path.split("/"):
            raise SetupError(
                f"{key} must be a safe absolute path (not / or /content, "
                "and without '..' segments)")
        return path

    if key == "COLAB_SESSION":
        val = raw.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", val):
            raise SetupError(
                "COLAB_SESSION must be a simple session name "
                "(letters/digits/._-, max 64 chars)")
        return val

    if key == "POLY_REPO":
        val = raw.strip()
        if not val:
            raise SetupError("POLY_REPO must not be empty")
        return val

    if key == "OVERRIDE_HF_REPO":
        val = raw.strip()
        if not val:
            return ""
        if (len(val) > 200 or ".." in val or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}",
                val)):
            raise SetupError(
                "OVERRIDE_HF_REPO must be a Hugging Face owner/repo id or empty")
        return val

    if key == "OVERRIDE_VARIANT":
        val = raw.strip()
        if not val:
            return ""
        if (len(val) > 200 or ".." in val or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._/+-]*", val)):
            raise SetupError(
                "OVERRIDE_VARIANT must be a safe path prefix or filename "
                "selector or empty")
        return val

    if key == "OVERRIDE_SHA256":
        val = raw.strip().lower()
        if not val:
            return ""
        if not re.fullmatch(r"[0-9a-f]{64}", val):
            raise SetupError(
                "OVERRIDE_SHA256 must be a 64-character hex SHA-256 or empty")
        return val

    if key == "POLY_REF":
        val = raw.strip()
        if val == "latest-release":
            return val
        if (not val or len(val) > 128 or val.startswith("-") or
                ".." in val or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9._-]+)*",
                    val)):
            raise SetupError(
                "POLY_REF must be latest-release or a safe git tag/branch "
                "(for example v0.2.20-poly.15 or main)")
        return val

    if key == "CLIENTS_OUT":
        val = raw.strip()
        if not val:
            raise SetupError("CLIENTS_OUT must not be empty")
        return val

    return raw.strip()


def validate_env_values(values: dict, known_keys=None) -> None:
    known = set(known_keys or DEFAULT_KNOWN_KEYS)
    normalized = {}
    for key, value in values.items():
        if key not in known:
            raise SetupError(f"unknown configuration key: {key}")
        normalized[key] = validate_config_value(key, value, known)
    if "CU_BUDGET_SOFT" in normalized and "CU_BUDGET_HARD" in normalized:
        if int(normalized["CU_BUDGET_SOFT"]) > int(normalized["CU_BUDGET_HARD"]):
            raise SetupError("CU_BUDGET_SOFT must not exceed CU_BUDGET_HARD")
    if "IDLE_MIN" in normalized and "MAX_SESSION_MIN" in normalized:
        idle = int(normalized["IDLE_MIN"])
        wall = int(normalized["MAX_SESSION_MIN"])
        if idle > 0 and idle > wall:
            raise SetupError(
                "IDLE_MIN must not exceed MAX_SESSION_MIN "
                "(idle cap could never trigger before the wall cap)")
    if "POLY_FAMILY" in normalized and "POLY_MODEL" in normalized:
        family, model = normalized["POLY_FAMILY"], normalized["POLY_MODEL"]
        if family in KNOWN_MODELS and model not in KNOWN_MODELS[family]:
            raise SetupError(
                f"POLY_MODEL {model!r} is not valid for POLY_FAMILY {family!r}; "
                f"see `colabctl models {family}`"
            )
    if "FREE_FAMILY" in normalized and "FREE_MODEL" in normalized:
        family, model = normalized["FREE_FAMILY"], normalized["FREE_MODEL"]
        if family in KNOWN_MODELS and model not in KNOWN_MODELS[family]:
            raise SetupError(
                f"FREE_MODEL {model!r} is not valid for FREE_FAMILY {family!r}"
            )


def _format_env_value(value: str, quote: str = "") -> str:
    if value == "":
        return ""
    if not quote and re.fullmatch(r"[A-Za-z0-9_./:@+%,\-]+", value):
        return value
    q = quote if quote in ("'", '"') else '"'
    escaped = value.replace("\\", "\\\\")
    if q == '"':
        escaped = escaped.replace('"', '\\"')
    else:
        escaped = escaped.replace("'", "\\'")
    return f"{q}{escaped}{q}"


def _split_value_suffix(rest: str) -> tuple:
    """Split raw value text into (first_quote, suffix_after_value)."""
    if rest and rest[0] in "\"'":
        quote = rest[0]
        i = 1
        while i < len(rest):
            ch = rest[i]
            if ch == "\\" and i + 1 < len(rest):
                i += 2
                continue
            if ch == quote:
                return quote, rest[i + 1:]
            i += 1
        # parse_env_text's strict validator will reject this line anyway.
        return quote, ""
    # Preserve all whitespace before an inline comment on a changed line.
    for index, ch in enumerate(rest):
        if ch == "#" and (index == 0 or rest[index - 1].isspace()):
            value_part = rest[:index].rstrip()
            suffix = rest[len(value_part):]
            return "", suffix
    return "", ""


def apply_env_updates_text(text: str, updates: dict) -> str:
    """Update KEY=value lines, preserving unrelated bytes/comments and line endings."""
    if not updates:
        return text
    lines = text.splitlines(keepends=True)
    newline_style = "\r\n" if "\r\n" in text else "\n"
    seen = set()
    out = []
    pattern = re.compile(
        r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*=\s*)(.*)$"
    )
    for raw in lines:
        body = raw
        newline = ""
        if body.endswith("\r\n"):
            body, newline = body[:-2], "\r\n"
        elif body.endswith("\n"):
            body, newline = body[:-1], "\n"
        elif body.endswith("\r"):
            body, newline = body[:-1], "\r"
        stripped = body.lstrip()
        if stripped.startswith("#"):
            out.append(raw)
            continue
        match = pattern.match(body)
        if not match:
            out.append(raw)
            continue
        prefix, key, sep, rest = match.groups()
        if key not in updates:
            out.append(raw)
            continue
        quote, suffix = _split_value_suffix(rest)
        value = _format_env_value(str(updates[key]), quote)
        out.append(prefix + key + sep + value + suffix + newline)
        seen.add(key)

    missing = [key for key in updates if key not in seen]
    if missing:
        if out and not out[-1].endswith(("\n", "\r")):
            out.append(newline_style)
        for key in missing:
            value = _format_env_value(str(updates[key]))
            out.append(f"{key}={value}{newline_style}")
    return "".join(out)


def _refuse_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise SetupError(f"refusing symlink for {label}: {path.name}")
    if path.exists() and not path.is_file():
        raise SetupError(f"{label} is not a regular file: {path.name}")


def _stage_file(path: Path, data: bytes, mode: int = 0o600) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                    dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return tmp


def atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Same-directory temp file + fsync + atomic replace, with 0600 mode."""
    path = Path(path)
    _refuse_symlink(path, "file")
    if not path.parent.is_dir():
        raise SetupError(f"parent directory does not exist: {path.parent.name}")
    tmp = _stage_file(path, data, mode)
    try:
        os.replace(str(tmp), str(path))
        try:
            os.chmod(path, mode)
        except OSError:
            pass
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def backup_path_for(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ENV_BACKUP_SUFFIX)


def update_env_file(path: Path, updates: dict, template_text: "str | None" = None,
                    known_keys=None) -> dict:
    """Atomically apply a single transaction of KEY -> value updates.

    - Validates the updates and the complete resulting file before replacing.
    - Preserves unrelated bytes/comments; updates one matching KEY line.
    - Refuses symlinks for config and backup.
    - Keeps the previous file as colab.env.bak with mode 0600.
    """
    path = Path(path)
    known = set(known_keys or DEFAULT_KNOWN_KEYS)
    _refuse_symlink(path, "config file")
    backup = backup_path_for(path)
    _refuse_symlink(backup, "backup file")

    normalized = {}
    for key, value in updates.items():
        if key not in known:
            raise SetupError(f"unknown configuration key: {key}")
        normalized[key] = validate_config_value(key, value, known)

    existed = path.exists()
    if existed:
        data = path.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SetupError("colab.env is not valid UTF-8") from exc
    else:
        data = None
        text = template_text or ""

    values, errors = parse_env_text(text, strict=True)
    if errors:
        raise SetupError("invalid colab.env before update: " + errors[0])
    unknown = sorted(set(values) - known)
    if unknown:
        raise SetupError("unknown colab.env key(s): " + ", ".join(unknown))
    validate_env_values(values, known)
    merged = dict(values)
    merged.update(normalized)
    validate_env_values(merged, known)

    new_text = apply_env_updates_text(text, normalized)
    new_values, new_errors = parse_env_text(new_text, strict=True)
    if new_errors:
        raise SetupError("would create invalid colab.env: " + new_errors[0])
    unknown = sorted(set(new_values) - known)
    if unknown:
        raise SetupError("would create unknown colab.env key(s): " + ", ".join(unknown))
    validate_env_values(new_values, known)
    new_data = new_text.encode("utf-8")

    changed = (not existed) or (new_data != data)
    if not changed:
        return {"changed": False, "created": False, "backup_created": False,
                "path": path, "backup": backup}

    # Stage both files in the same directory before publishing either one.
    new_tmp = _stage_file(path, new_data, 0o600)
    backup_tmp = None
    try:
        if existed:
            backup_tmp = _stage_file(backup, data, 0o600)
            os.replace(str(backup_tmp), str(backup))
            backup_tmp = None
        os.replace(str(new_tmp), str(path))
        new_tmp = None
        try:
            os.chmod(path, 0o600)
            if existed:
                os.chmod(backup, 0o600)
        except OSError:
            pass
    finally:
        for tmp in (new_tmp, backup_tmp):
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return {"changed": True, "created": not existed,
            "backup_created": bool(existed), "path": path, "backup": backup}


def restore_env_file(path: Path, known_keys=None) -> dict:
    """Restore colab.env from colab.env.bak after validation; refuse symlinks."""
    path = Path(path)
    known = set(known_keys or DEFAULT_KNOWN_KEYS)
    _refuse_symlink(path, "config file")
    backup = backup_path_for(path)
    _refuse_symlink(backup, "backup file")
    if not backup.exists():
        raise SetupError("no colab.env.bak to restore")
    data = backup.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SetupError("colab.env.bak is not valid UTF-8") from exc
    values, errors = parse_env_text(text, strict=True)
    if errors:
        raise SetupError("colab.env.bak is invalid: " + errors[0])
    unknown = sorted(set(values) - known)
    if unknown:
        raise SetupError("colab.env.bak has unknown key(s): " + ", ".join(unknown))
    validate_env_values(values, known)
    atomic_write_bytes(path, data, 0o600)
    return {
        "restored": True,
        "source": backup.name,
        "destination": path.name,
        "backup_kept": True,
        "keys": len(values),
        "message": (
            f"Restored {path.name} from {backup.name} (mode 0600; "
            f"{len(values)} keys; backup kept)."
        ),
    }


def safe_config_payload(cfg: dict, defaults: dict, env_path: Path,
                        unknown: "list | None" = None) -> dict:
    """Safe effective values for `config --json`: no secret values or paths."""
    settings = {}
    secret_fields = {}
    for key in sorted(defaults):
        if key in SECRET_CONFIG_KEYS:
            value = cfg.get(key)
            secret_fields[key] = {"configured": bool(str(value or "").strip())}
        else:
            settings[key] = cfg.get(key, defaults.get(key, ""))
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "config",
        "config_file": Path(env_path).name,
        "config_exists": Path(env_path).exists(),
        "settings": settings,
        "secret_fields": secret_fields,
        "unknown_keys": sorted(unknown or []),
    }


# ───────────────────────────────────────────────────────────────────────────
# budgets and spend wording
# ───────────────────────────────────────────────────────────────────────────

def read_ledger_usage(ledger_jsonl: Path) -> float:
    total = 0.0
    path = Path(ledger_jsonl)
    if not path.exists():
        return 0.0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(record, dict):
            try:
                total += float(record.get("cu_used") or 0)
            except (TypeError, ValueError):
                pass
    return round(total, 2)


def budget_choice_for(soft: int, hard: int) -> str:
    for name, values in BUDGET_CHOICES.items():
        if values["soft"] == soft and values["hard"] == hard:
            return name
    return "custom"


def gpu_rate(gpu: str) -> float:
    return GPU_RATES_CU_HR.get(str(gpu).upper(), 5.0)


def estimated_hours(hard: int, gpu: str) -> float:
    gpu_up = str(gpu).upper()
    if hard in GPU_BUDGET_HOURS and gpu_up in GPU_BUDGET_HOURS[hard]:
        return float(GPU_BUDGET_HOURS[hard][gpu_up])
    return round(float(hard) / gpu_rate(gpu_up), 1)


def budget_estimates_text() -> str:
    return (
        "Conservative runtime estimates: about 10 CU = 4.6 T4 h or 3.7 L4 h; "
        "about 40 CU = 18.4 T4 h or 14.7 L4 h."
    )


def gpu_cost_text(gpu: str) -> str:
    gpu_up = str(gpu).strip().upper()
    return (f"~{gpu_rate(gpu_up):.2f} CU/hr · "
            f"10 CU ≈ {estimated_hours(10, gpu_up):.1f} h · "
            f"40 CU ≈ {estimated_hours(40, gpu_up):.1f} h · "
            "typical cold start ~5-8 min")


def _entry_context(entry: dict, gpu: str) -> int:
    ctx = entry.get("context", 65536)
    gpu_up = str(gpu or "T4").strip().upper()
    if isinstance(ctx, dict):
        return int(ctx.get(gpu_up, ctx.get("T4", next(iter(ctx.values())))))
    return int(ctx)


def _format_context(ctx) -> str:
    try:
        tokens = int(ctx)
    except (TypeError, ValueError):
        return str(ctx)
    if tokens and tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return str(tokens)


def format_budget_lines(budget: str, soft: "int | None", hard: "int | None",
                        gpu: str, ledger_used: float = 0.0,
                        free: bool = False) -> list:
    lines = []
    if free:
        lines.append("Budget: Free-shaped profile — no local CU soft/hard "
                     "limits; CU metering depends on your Colab account "
                     "(verify with `colab usage`).")
        lines.append("Warning: Google Colab may stop the Free-shaped VM "
                     "without warning; save work often and verify teardown.")
        lines.append("Historical ledger usage is shown for reference only: "
                     f"{ledger_used:.2f} CU (not a budget limit)")
        return lines

    lines.append(f"Historical ledger usage: {ledger_used:.2f} CU "
                 "(not counted; budgets are per session)")
    if soft is None or hard is None:
        return lines
    label = budget_choice_for(int(soft), int(hard)).capitalize()
    lines.append(f"Budget choice: {label} — {hard} CU hard / {soft} CU soft per session")
    lines.append(
        f"Soft {soft} CU is a warning threshold only (TUI home warns when "
        "approaching/over); hard "
        f"{hard} CU auto-stops the running session. Each new session starts at "
        "0 CU."
    )
    lines.append(
        f"Hard {hard} CU is a local per-session stop threshold over the current "
        "session's accrued CU only (historical ledger spend is not counted), "
        "not a guaranteed account cap; polling or balance-settlement delay can "
        "overshoot it."
    )
    lines.append(budget_estimates_text())
    hours = estimated_hours(int(hard), gpu)
    lines.append(
        f"Selected GPU estimate: {hard} CU ≈ {hours:.1f} h per session on "
        f"{str(gpu).upper()} at ~{gpu_rate(gpu):.2f} CU/hr "
        "(conservative; actual varies)."
    )
    return lines


def spend_confirmation(plan: str, gpu: str) -> dict:
    """Profile-aware spend text; Free never mentions a paid GPU."""
    plan_key = str(plan).lower().replace("_", "-")
    if plan_key == "free":
        return {
            "is_paid": False,
            "headline": ("Free-shaped profile: no high-memory GPU shape requested; "
                         "no local CU limits; CU metering depends on your Colab "
                         "account."),
            "detail": ("Uses a T4 (12 GB RAM) and the inkling profile; Google "
                       "Colab may stop the Free-shaped VM without warning. Save "
                       "work often, verify with `colab usage` before/after and "
                       "stop with verified teardown."),
            "startup_estimate_cu": 0.0,
            "rates_cu_hr": {},
            "confirm_prompt": "Start now on the Free-shaped profile? [y/N]: ",
        }
    gpu_up = str(gpu).upper()
    rate = gpu_rate(gpu_up)
    estimate = round(rate * SPEND_ESTIMATE_MINUTES / 60.0, 2)
    other = "L4" if gpu_up == "T4" else "T4"
    other_rate = gpu_rate(other)
    other_estimate = round(other_rate * SPEND_ESTIMATE_MINUTES / 60.0, 2)
    return {
        "is_paid": True,
        "headline": (
            f"Paid {gpu_up} compute units: ~{rate:.2f} CU/hr; "
            f"startup estimate about {estimate:.2f} CU "
            f"(a {SPEND_ESTIMATE_MINUTES}-minute conservative window)."
        ),
        "detail": (
            f"Separate startup estimate: {other} about {other_estimate:.2f} CU "
            f"({SPEND_ESTIMATE_MINUTES} minutes at ~{other_rate:.2f} CU/hr). "
            "Billing continues until teardown is verified; actual startup time "
            "can be longer."
        ),
        "startup_estimate_cu": estimate,
        "rates_cu_hr": {gpu_up: rate, other: other_rate},
        "confirm_prompt": (
            f"Start paid {gpu_up} now (~{estimate:.2f} CU startup estimate; "
            "billing continues until verified stop)? [y/N]: "
        ),
    }


def confirm_spend(plan: str, gpu: str, assume_yes: bool = False,
                  interactive: "bool | None" = None,
                  input_fn=None, out=None) -> bool:
    """Return True only with explicit confirmation (--yes or interactive yes)."""
    info = spend_confirmation(plan, gpu)
    if info["is_paid"] and assume_yes:
        return True
    if not info["is_paid"]:
        return True
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        return False
    stream = out or sys.stdout
    print(info["headline"], file=stream)
    print(info["detail"], file=stream)
    reader = input_fn or (lambda prompt: input(prompt))
    try:
        answer = reader(info["confirm_prompt"])
    except (EOFError, KeyboardInterrupt, StopIteration):
        print("", file=stream)
        return False
    return str(answer).strip().lower() in ("y", "yes")


# ───────────────────────────────────────────────────────────────────────────
# prerequisites / detection
# ───────────────────────────────────────────────────────────────────────────

def _which(binary: str, env=None) -> "str | None":
    path = None if env is None else env.get("PATH")
    return shutil.which(binary, path=path)


def local_port_available(port) -> bool:
    """Read-only availability probe for the local 127.0.0.1 tunnel port."""
    try:
        value = int(port)
    except (TypeError, ValueError):
        return False
    if not 1024 <= value <= 65535:
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", value))
            return True
    except OSError:
        return False


def next_free_local_port(start: int = 18081, span: int = 20) -> "int | None":
    low = max(1024, int(start))
    high = min(65536, int(start) + int(span))
    for port in range(low, high):
        if local_port_available(port):
            return port
    return None


def _is_read_only(path: Path) -> bool:
    try:
        stat_result = os.statvfs(str(path))
        flag = getattr(os, "ST_RDONLY", 1)
        if getattr(stat_result, "f_flag", 0) & flag:
            return True
    except (OSError, AttributeError):
        pass
    try:
        st = path.stat()
        if path.is_dir() and (st.st_mode & 0o222) == 0:
            return True
    except OSError:
        pass
    try:
        return not os.access(str(path), os.W_OK)
    except OSError:
        return True


def _keyring_status(env=None, dry_run: bool = False) -> dict:
    if dry_run:
        return {"status": "not checked in dry-run", "available": None}
    env_map = env if env is not None else os.environ
    if sys.platform == "darwin":
        if _which("security", env):
            return {"status": "available (macOS Keychain; not unlocked)", "available": True}
        return {"status": "unknown (Keychain tool not detected; not unlocked)", "available": None}
    if env_map.get("DBUS_SESSION_BUS_ADDRESS"):
        if _which("secret-tool", env) or _which("gnome-keyring-daemon", env):
            return {"status": "available (Secret Service; not unlocked)", "available": True}
        return {"status": "unknown (Secret Service not detected; not unlocked)", "available": None}
    return {"status": "unknown (no desktop keyring session detected; not unlocked)",
            "available": None}


def detect_environment(paths, dry_run: bool = False, offline_flag: bool = False,
                       env=None) -> dict:
    """Read-only local detection. No subprocess, network, keyring or keygen."""
    env_map = env if env is not None else os.environ
    path_values = {
        name: _which(name, env_map)
        for name in ("uv", "colab", "ssh", "ssh-keygen", "python3", "brew",
                     "security", "secret-tool")
    }
    py_version = ".".join(str(part) for part in sys.version_info[:3])
    offline = bool(dry_run or offline_flag or
                   str(env_map.get("COLABCTL_OFFLINE", "")).strip().lower()
                   in ("1", "true", "yes", "on"))
    readonly = _is_read_only(Path(paths.root))
    if Path(paths.env_file).exists():
        readonly = readonly or _is_read_only(Path(paths.env_file).parent)
    keyring = _keyring_status(env_map, dry_run=dry_run)
    detection = {
        "offline": offline,
        "dry_run": bool(dry_run),
        "read_only": bool(readonly),
        "platform": sys.platform,
        "python": {
            "version": py_version,
            "required": "3.12+ for Colab CLI (colabctl itself supports 3.9+)",
            "ok": sys.version_info >= (3, 12),
        },
        "tools": {
            "uv": {"found": bool(path_values["uv"]), "path": path_values["uv"]},
            "colab": {"found": bool(path_values["colab"]),
                      "path": path_values["colab"],
                      "version_check": ("not checked in dry-run" if dry_run
                                        else "detected; run `colab version` to verify 0.8.1")},
            "ssh": {"found": bool(path_values["ssh"]), "path": path_values["ssh"]},
            "ssh-keygen": {"found": bool(path_values["ssh-keygen"]),
                           "path": path_values["ssh-keygen"]},
            "PATH": {
                "colab_on_path": bool(path_values["colab"]),
                "uv_on_path": bool(path_values["uv"]),
            },
        },
        "keyring": keyring,
        "auth": {
            "status": "AUTH_UNKNOWN",
            "code": "DRY_RUN_NO_AUTH" if dry_run else "OFFLINE_NO_AUTH",
            "checked": False,
            "message": ("not checked in dry-run" if dry_run
                        else "not checked (offline)"),
        },
    }
    checks = []
    tools = detection["tools"]
    checks.append({
        "name": "Python 3.12+",
        "ok": bool(detection["python"]["ok"]),
        "detail": f"found {py_version}; {detection['python']['required']}",
    })
    checks.append({
        "name": "uv",
        "ok": bool(tools["uv"]["found"]),
        "detail": tools["uv"]["path"] or "not found on PATH",
    })
    checks.append({
        "name": "Colab CLI (colab 0.8.1)",
        "ok": bool(tools["colab"]["found"]),
        "detail": (tools["colab"]["path"] or "not found on PATH") +
                  ("" if dry_run else "; version not invoked by detection"),
    })
    checks.append({
        "name": "SSH client",
        "ok": bool(tools["ssh"]["found"]),
        "detail": tools["ssh"]["path"] or "not found on PATH",
    })
    checks.append({
        "name": "ssh-keygen",
        "ok": bool(tools["ssh-keygen"]["found"]),
        "detail": tools["ssh-keygen"]["path"] or "not found on PATH",
    })
    checks.append({
        "name": "PATH",
        "ok": bool(tools["PATH"]["uv_on_path"] and tools["PATH"]["colab_on_path"]),
        "detail": ("uv and colab resolvable through PATH"
                   if tools["PATH"]["uv_on_path"] and tools["PATH"]["colab_on_path"]
                   else "install binaries or add ~/.local/bin to PATH"),
    })
    checks.append({
        "name": "keyring",
        "ok": True,
        "detail": keyring["status"],
    })
    checks.append({
        "name": "auth",
        "ok": True,
        "detail": ("not checked in dry-run" if dry_run
                   else ("not checked (offline)" if offline else "checked separately before Start")),
    })
    detection["checks"] = checks
    detection["prepared_host"] = all(
        item["ok"] for item in checks
        if item["name"] not in ("keyring", "auth")
    )
    detection["missing"] = [item["name"] for item in checks
                            if not item["ok"] and item["name"] not in ("keyring", "auth")]
    return detection


def prerequisite_guidance(detection: dict) -> dict:
    """Exact safe commands for missing prerequisites; never curl | sh."""
    checks = {item["name"]: item for item in detection.get("checks", [])}
    commands = {}
    if not checks.get("Python 3.12+", {}).get("ok", True):
        commands["Python 3.12+"] = [
            "uv python install 3.12",
            "python3 --version  # must report 3.12+",
        ]
    if not checks.get("uv", {}).get("ok", True):
        if detection.get("platform") == "darwin":
            commands["uv"] = [
                "brew install uv",
                "uv --version",
            ]
        else:
            commands["uv"] = [
                "python3 -m pip install --user uv",
                "~/.local/bin/uv --version",
            ]
    if not checks.get("Colab CLI (colab 0.8.1)", {}).get("ok", True) or \
            not checks.get("PATH", {}).get("ok", True):
        commands["Colab CLI (colab 0.8.1)"] = [
            "uv tool install google-colab-cli",
            "uv tool update-shell",
            "export PATH=\"$HOME/.local/bin:$PATH\"  # then restart the shell",
            "colab version  # expect: Version: 0.8.1",
            "colab usage    # complete Google sign-in in a real terminal",
        ]
    if not checks.get("SSH client", {}).get("ok", True) or \
            not checks.get("ssh-keygen", {}).get("ok", True):
        if detection.get("platform") == "darwin":
            commands["SSH client"] = ["xcode-select --install"]
        else:
            commands["SSH client"] = ["sudo apt install -y openssh-client"]
    if detection.get("keyring", {}).get("available") is None:
        commands["keyring"] = [
            "# Linux: unlock a desktop Secret Service keyring, or authenticate "
            "on a desktop; macOS uses Keychain.",
            "# `setup --dry-run` never unlocks or checks credentials.",
        ]
    commands["auth"] = [
        AUTH_COMMAND,
        "# run in a separate terminal, complete sign-in, then Retry:",
        "./colabctl auth",
        "# if Retry still reports AUTH_UNKNOWN, run the explicit foreground check:",
        "./colabctl auth --verify",
    ]
    return commands


# ───────────────────────────────────────────────────────────────────────────
# auth probe (H2)
# ───────────────────────────────────────────────────────────────────────────

_AUTH_USAGE_RE = re.compile(
    r"(?im)^\s*(?:Current balance:\s*[\d.,-]+(?:\s+compute units)?|"
    r"Usage rate:\s*[\d.,-]+\s*(?:/|per\s*)h|Active assignments:\s*\d+)\s*$"
)
_AUTH_FLOW_RE = re.compile(
    r"(?i)(?:to authorize colab-cli|enter the authorization code|"
    r"authorization url|accounts\.google\.com/o/oauth|eof when reading a line|"
    r"not authenticated|unauthenticated|authentication (?:failed|required|error)|"
    r"unable to authenticate|\bauthenticate\b|please (?:log|sign) in|not logged in|"
    r"invalid_grant|could not read the oauth token|no valid default credentials|"
    r"no (?:auth|oauth) token|no credentials|"
    r"credentials (?:not found|missing|expired|invalid|required)|"
    r"run [^\n]*colab usage|failed to fetch compute-unit info:\s*(?:eof|"
    r".*(?:401|403|unauthor|forbidden|credential|auth|token|expired))|"
    r"\b(?:401|403)\b|unauthorized|forbidden|login required|sign[- ]?in)"
)
_AUTH_UNKNOWN_HINT_RE = re.compile(
    r"(?i)(?:timed out|timeout|network|connection|name or service|dns|proxy|"
    r"temporarily unavailable|service unavailable|keyring|dbus|"
    r"failed to fetch compute-unit info)"
)
_AUTH_KEYRING_RE = re.compile(r"(?i)\b(?:keyring|keychain|secret service|dbus)\b")


def classify_auth_output(returncode: int, stdout: str, stderr: str = "") -> tuple:
    """Return (status, code, safe_message) without including raw account data."""
    combined = f"{stdout or ''}\n{stderr or ''}"
    if returncode == 0:
        if _AUTH_USAGE_RE.search(combined):
            return "authenticated", "AUTH_OK", "Google sign-in verified via `colab usage`."
        if _AUTH_FLOW_RE.search(combined):
            return "unauthenticated", "NO_AUTH", (
                "Google sign-in is not available non-interactively; "
                "run `colab usage` in a separate terminal."
            )
        return "AUTH_UNKNOWN", "AUTH_UNKNOWN", (
            "Could not safely classify the non-interactive `colab usage` output; "
            "run `colab usage` in a separate terminal, then Retry."
        )
    if _AUTH_FLOW_RE.search(combined):
        return "unauthenticated", "NO_AUTH", (
            "Google sign-in is missing or expired; run `colab usage` in a "
            "separate terminal, then Retry."
        )
    if _AUTH_KEYRING_RE.search(combined):
        return "AUTH_UNKNOWN", "KEYRING", (
            "The OS keyring/credential store could not be used; unlock it or "
            "sign in with `colab usage` in a real terminal, then Retry."
        )
    if _AUTH_UNKNOWN_HINT_RE.search(combined):
        return "AUTH_UNKNOWN", "AUTH_UNKNOWN", (
            "The read-only auth probe could not verify sign-in; run `colab usage` "
            "in a separate terminal, then Retry or use `colabctl auth --verify`."
        )
    return "AUTH_UNKNOWN", "AUTH_UNKNOWN", (
        "The read-only auth probe could not verify sign-in; run `colab usage` "
        "in a separate terminal, then Retry or use `colabctl auth --verify`."
    )


def probe_auth(env=None, timeout: int = AUTH_TIMEOUT) -> dict:
    """Read-only non-interactive `colab usage` probe.

    Fixed argv, stdin=DEVNULL, no controlling TTY, BROWSER=/bin/false,
    DISPLAY="", bounded timeout. Never uses shell=True and never includes raw
    account output in the result.
    """
    probe_env = dict(os.environ if env is None else env)
    probe_env["BROWSER"] = "/bin/false"
    probe_env["DISPLAY"] = ""
    probe_env.pop("WAYLAND_DISPLAY", None)
    meta = {
        "argv": ["colab", "usage"],
        "non_interactive": True,
        "stdin": "DEVNULL",
        "browser_blocked": True,
        "timeout_seconds": int(timeout),
    }
    try:
        proc = subprocess.run(
            ["colab", "usage"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            env=probe_env,
            timeout=timeout,
            check=False,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "AUTH_UNKNOWN",
            "code": "AUTH_UNKNOWN",
            "checked": True,
            "message": "The read-only auth probe timed out; run `colab usage` "
                       "in a separate terminal, then Retry or use `colabctl auth --verify`.",
            "probe": meta,
        }
    except FileNotFoundError:
        return {
            "status": "AUTH_UNKNOWN",
            "code": "NO_CLI",
            "checked": True,
            "message": "Colab CLI not found on PATH; install it, then run `colab usage`.",
            "probe": meta,
        }
    except OSError as exc:
        return {
            "status": "AUTH_UNKNOWN",
            "code": "AUTH_UNKNOWN",
            "checked": True,
            "message": f"Could not run the Colab CLI safely ({type(exc).__name__}); "
                       "run `colab usage` in a separate terminal.",
            "probe": meta,
        }
    status, code, message = classify_auth_output(
        proc.returncode, proc.stdout or "", proc.stderr or "")
    return {"status": status, "code": code, "checked": True,
            "message": message, "probe": meta}


def auth_payload(result: dict, verify_available: bool = True) -> dict:
    status = result.get("status", "AUTH_UNKNOWN")
    return {
        "schema_version": AUTH_SCHEMA_VERSION,
        "status": status,
        "code": result.get("code", "AUTH_UNKNOWN"),
        "authenticated": status == "authenticated",
        "checked": bool(result.get("checked", True)),
        "message": result.get("message", ""),
        "auth_command": AUTH_COMMAND,
        "retry_command": "colabctl auth",
        "foreground_verify_command": "colabctl auth --verify",
        "foreground_verify_available": bool(verify_available),
        "probe": result.get("probe", {
            "argv": ["colab", "usage"],
            "non_interactive": True,
            "timeout_seconds": AUTH_TIMEOUT,
        }),
    }


def foreground_verify(env=None) -> dict:
    """Explicit user-triggered foreground `colab usage` with inherited TTY."""
    if not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        return {
            "status": "AUTH_UNKNOWN",
            "code": "AUTH_UNKNOWN",
            "checked": True,
            "message": (
                "`colabctl auth --verify` needs an interactive terminal. "
                "Run `colab usage` in a separate terminal, then run `colabctl auth`."
            ),
            "probe": {"argv": ["colab", "usage"], "non_interactive": False,
                      "inherited_tty": False, "timeout_seconds": None},
        }
    print("Running `colab usage` in the foreground. If it asks for an authorization "
          "code, complete the sign-in, then return here.")
    try:
        subprocess.run(["colab", "usage"], check=False,
                       env=(os.environ if env is None else env))
    except FileNotFoundError:
        return {
            "status": "AUTH_UNKNOWN",
            "code": "NO_CLI",
            "checked": True,
            "message": "Colab CLI not found on PATH; install it, then run `colab usage`.",
            "probe": {"argv": ["colab", "usage"], "non_interactive": False,
                      "inherited_tty": True, "timeout_seconds": None},
        }
    except OSError as exc:
        return {
            "status": "AUTH_UNKNOWN",
            "code": "AUTH_UNKNOWN",
            "checked": True,
            "message": f"Foreground `colab usage` could not run ({type(exc).__name__}).",
            "probe": {"argv": ["colab", "usage"], "non_interactive": False,
                      "inherited_tty": True, "timeout_seconds": None},
        }
    result = probe_auth(env=env)
    result["foreground_verified"] = True
    return result


def run_auth_flow(probe_fn=None, verify_fn=None, input_fn=None, out=None,
                  interactive: bool = True, assume_yes: bool = False) -> dict:
    """Visible progress + Retry + explicit foreground fallback; never provisions.

    Retry only re-runs the read-only probe. Foreground verification runs only
    after an explicit user choice (or `colabctl auth --verify`).
    """
    stream = out or sys.stdout
    probe_fn = probe_fn or probe_auth
    verify_fn = verify_fn or foreground_verify
    reader = input_fn or (lambda prompt: input(prompt))

    def show(result: dict) -> None:
        print(f"Checking Google sign-in (read-only non-interactive probe)...",
              file=stream, flush=True)
        print(f"Auth status: {result['status']} ({result.get('code', '')})",
              file=stream, flush=True)
        print(result.get("message", ""), file=stream, flush=True)

    print("Checking Google sign-in (read-only non-interactive probe)...",
          file=stream, flush=True)
    result = probe_fn()
    print(f"Auth status: {result['status']} ({result.get('code', '')})",
          file=stream, flush=True)
    print(result.get("message", ""), file=stream, flush=True)

    if result.get("status") == "authenticated":
        return result

    print("", file=stream)
    print("In a separate terminal, run this exact command and complete Google "
          "sign-in there:", file=stream)
    print(f"    {AUTH_COMMAND}", file=stream)
    print("The harness never opens a browser or starts OAuth automatically. "
          "Start stays blocked until sign-in is verified.", file=stream)

    if not interactive:
        return result

    unknown_streak = 0
    while True:
        print("", file=stream)
        if result.get("status") == "AUTH_UNKNOWN" and unknown_streak:
            print("Still AUTH_UNKNOWN after Retry. You can run `colab usage` "
                  "in a separate terminal, or verify explicitly in the foreground "
                  "with `./colabctl auth --verify` (runs `colab usage` here).",
                  file=stream)
        print("Choose: [r] Retry check  [v] Foreground verification  [s] Skip",
              file=stream)
        try:
            choice = str(reader("Select [r/v/s]: ")).strip().lower()
        except (EOFError, KeyboardInterrupt, StopIteration):
            print("", file=stream)
            return result
        if choice in ("r", "retry", ""):
            print("Checking Google sign-in again...", file=stream, flush=True)
            result = probe_fn()
            print(f"Auth status: {result['status']} ({result.get('code', '')})",
                  file=stream, flush=True)
            print(result.get("message", ""), file=stream, flush=True)
            if result.get("status") == "authenticated":
                return result
            if result.get("status") == "AUTH_UNKNOWN":
                unknown_streak += 1
            continue
        if choice in ("v", "verify", "foreground"):
            result = verify_fn()
            print(f"Auth status: {result['status']} ({result.get('code', '')})",
                  file=stream, flush=True)
            print(result.get("message", ""), file=stream, flush=True)
            if result.get("status") == "authenticated":
                return result
            if result.get("status") == "AUTH_UNKNOWN":
                unknown_streak += 1
            continue
        if choice in ("s", "skip", "n", "no", "q"):
            return result
        print("Please choose r, v or s.", file=stream)


# ───────────────────────────────────────────────────────────────────────────
# selection / review / apply
# ───────────────────────────────────────────────────────────────────────────

class Paths:
    def __init__(self, root: Path, env_file: Path, env_example: Path,
                 ledger_jsonl: Path):
        self.root = Path(root)
        self.env_file = Path(env_file)
        self.env_example = Path(env_example)
        self.ledger_jsonl = Path(ledger_jsonl)


def _bool_value(raw) -> bool:
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def short_wall_cap_warning(selection: dict) -> "str | None":
    """Warn when MAX_SESSION_MIN cannot outlast a typical cold start."""
    try:
        wall = int(selection.get("max_session_min") or 0)
    except (TypeError, ValueError):
        return None
    if selection.get("free"):
        limit = 6
        typical = "~4-6 min Free-shaped (2 vCPU)"
    else:
        limit = 8
        gpu = str(selection.get("gpu") or "T4").strip().upper()
        typical = f"~5-8 min paid {gpu}"
    if wall <= limit:
        return (f"Wall cap ({wall} min) is not longer than the typical cold "
                f"start ({typical}); cold start counts toward MAX_SESSION_MIN, "
                "so the session may stop immediately after becoming ready or "
                "abort during startup. Choose a larger wall cap (e.g. 180 min).")
    return None


def _default_selection(cfg: dict) -> dict:
    tier = str(cfg.get("TIER", "auto")).strip().lower()
    gpu = str(cfg.get("COLAB_GPU", "T4")).strip().upper()
    if tier == "free":
        plan = "free"
    elif tier == "pro":
        plan = "paid-l4" if gpu == "L4" else "paid-t4"
    else:
        plan = "free"
    try:
        soft = int(str(cfg.get("CU_BUDGET_SOFT", "20")).strip())
        hard = int(str(cfg.get("CU_BUDGET_HARD", "40")).strip())
    except ValueError:
        soft, hard = 20, 40
    budget = budget_choice_for(soft, hard)
    try:
        idle = parse_duration_minutes(cfg.get("IDLE_MIN", "30"))
        wall = parse_duration_minutes(cfg.get("MAX_SESSION_MIN", "180"))
    except ValueError:
        idle, wall = 30, 180
    return {"plan": plan, "budget": budget, "soft": soft, "hard": hard,
            "idle_min": idle, "max_session_min": wall, "autostart": False}


def _choose(prompt: str, default: str, reader, out) -> str:
    try:
        answer = str(reader(prompt)).strip()
    except (EOFError, KeyboardInterrupt, StopIteration):
        print("", file=out)
        return default
    return answer or default


def _option_text(opt: dict) -> str:
    label = str(opt.get("label", "")).strip()
    detail = str(opt.get("detail", "")).strip()
    return f"{label} — {detail}" if detail else label


def _wrap_menu_text(text, width, prefix="", cont_prefix=None) -> list:
    width = max(20, int(width))
    if cont_prefix is None:
        cont_prefix = " " * len(prefix)
    text = str(text).replace("\r", " ").replace("\n", " ").strip()
    if not text:
        return [prefix.rstrip(" ")] if prefix else [""]
    lines = []
    cur_prefix = prefix
    cur = ""
    cur_limit = max(8, width - len(cur_prefix))
    cont_limit = max(8, width - len(cont_prefix))
    for word in text.split(" "):
        if not word:
            continue
        while word:
            if not cur:
                if len(word) <= cur_limit:
                    cur = word
                    word = ""
                else:
                    lines.append(cur_prefix + word[:cur_limit])
                    word = word[cur_limit:]
                    cur_prefix = cont_prefix
                    cur_limit = cont_limit
            elif len(cur) + 1 + len(word) <= cur_limit:
                cur += " " + word
                word = ""
            else:
                lines.append(cur_prefix + cur)
                cur = ""
                cur_prefix = cont_prefix
                cur_limit = cont_limit
    if cur or not lines:
        lines.append(cur_prefix + cur)
    return lines


def _parse_menu_answer(answer, options: list, default_idx: int):
    ans = str(answer or "").strip()
    if not ans:
        return default_idx
    if ans.isdigit():
        num = int(ans)
        if 1 <= num <= len(options):
            return num - 1
        return None
    low = ans.lower()
    for idx, opt in enumerate(options):
        oid = str(opt.get("id", "")).strip()
        if oid and low == oid.lower():
            return idx
    matches = []
    for idx, opt in enumerate(options):
        oid = str(opt.get("id", "")).strip()
        if "/" in oid and oid.split("/", 1)[1].lower() == low:
            matches.append(idx)
    if len(matches) == 1:
        return matches[0]
    return None


def _menu_enabled(stdin, out, env) -> bool:
    if str(env.get("COLABCTL_PLAIN_MENU", "")).strip().lower() in (
            "1", "true", "yes", "on"):
        return False
    term = str(env.get("TERM", "")).strip().lower()
    if term in ("", "dumb", "unknown"):
        return False
    try:
        return bool(getattr(stdin, "isatty")() and getattr(out, "isatty")())
    except (AttributeError, OSError, ValueError):
        return False


def _menu_size(out) -> tuple:
    cols, rows = 0, 0
    try:
        size = os.get_terminal_size(out.fileno())
        cols, rows = int(size.columns), int(size.lines)
    except Exception:
        pass
    if cols <= 0 or rows <= 0:
        try:
            size = shutil.get_terminal_size((88, 24))
            cols, rows = int(size.columns), int(size.lines)
        except Exception:
            cols, rows = 88, 24
    return max(40, cols or 88), max(6, rows or 24)


def _read_menu_key(fd: int) -> str:
    try:
        data = os.read(fd, 1)
    except OSError:
        return "eof"
    if not data:
        return "eof"
    if data == b"\x1b":
        seq = b""
        while len(seq) < 3:
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
            except (OSError, ValueError):
                break
            if not ready:
                break
            try:
                chunk = os.read(fd, 1)
            except OSError:
                break
            if not chunk:
                break
            seq += chunk
            if seq in (b"[A", b"[B", b"[H", b"[F", b"OA", b"OB",
                       b"OH", b"OF", b"[5~", b"[6~"):
                break
            if len(seq) >= 2 and not (seq.startswith(b"[") or
                                      seq.startswith(b"O")):
                break
        if seq in (b"[A", b"OA"):
            return "up"
        if seq in (b"[B", b"OB"):
            return "down"
        if seq in (b"[H", b"OH"):
            return "home"
        if seq in (b"[F", b"OF"):
            return "end"
        if seq == b"[5~":
            return "pageup"
        if seq == b"[6~":
            return "pagedown"
        return "unknown"
    if data in (b"\r", b"\n"):
        return "enter"
    if data in (b"\x03", b"\x04"):
        return "cancel"
    if data in (b"k", b"K"):
        return "up"
    if data in (b"j", b"J"):
        return "down"
    if data in b"123456789":
        return "digit:" + data.decode("ascii")
    return "unknown"


def _run_tty_menu(prompt: str, options: list, default: int, out, stdin) -> int:
    n = len(options)
    default = max(0, min(int(default), n - 1))
    fd = stdin.fileno()
    cols, rows = _menu_size(out)
    visible = max(3, min(n, max(3, rows - 4)))
    selected = default
    printed = 0
    saved = None
    try:
        saved = termios.tcgetattr(fd)
        # cbreak keeps OPOST/ONLCR so newlines return to column 0 (matching
        # the TUI fix); no echo/canonical line buffering during the menu.
        tty.setcbreak(fd)
        out.write("\x1b[?25l")
        out.flush()

        def build_lines() -> list:
            if n <= visible:
                start = 0
            else:
                start = max(0, min(selected - visible // 2, n - visible))
            end = min(n, start + visible)
            lines = _wrap_menu_text(prompt, cols)
            for idx in range(start, end):
                prefix = f" {'>' if idx == selected else ' '} {idx + 1}) "
                lines.extend(_wrap_menu_text(
                    _option_text(options[idx]), cols, prefix=prefix,
                    cont_prefix=" " * len(prefix)))
            lines.extend(_wrap_menu_text("── INPUT ──", cols))
            hint = "  Up/Down or j/k move · 1-9 jump · Enter select · Esc cancel"
            if n > visible:
                hint += f" (showing {start + 1}-{end} of {n})"
            lines.extend(_wrap_menu_text(hint, cols))
            return lines

        def paint() -> None:
            nonlocal printed
            lines = build_lines()
            if printed:
                out.write(f"\x1b[{printed}A")
            total = max(len(lines), printed)
            for idx in range(total):
                text = lines[idx] if idx < len(lines) else ""
                out.write("\r\x1b[2K" + text + "\n")
            printed = total
            out.flush()

        def finish() -> None:
            chosen = options[selected]
            if printed:
                out.write(f"\x1b[{printed}A")
                for idx in range(printed):
                    out.write("\r\x1b[2K" + ("\n" if idx < printed - 1 else ""))
                if printed > 1:
                    out.write(f"\x1b[{printed - 1}A")
                out.write("\r\x1b[2K")
            final_lines = _wrap_menu_text(
                f"{prompt} {_option_text(chosen)}", cols)
            out.write("\n".join(final_lines) + "\n")
            out.flush()

        paint()
        page = max(1, visible - 1)
        while True:
            key = _read_menu_key(fd)
            if key == "enter":
                finish()
                return selected
            if key in ("cancel", "eof"):
                selected = default
                finish()
                return default
            if key == "up":
                selected = (selected - 1) % n
                paint()
            elif key == "down":
                selected = (selected + 1) % n
                paint()
            elif key == "home":
                selected = 0
                paint()
            elif key == "end":
                selected = n - 1
                paint()
            elif key == "pageup":
                selected = max(0, selected - page)
                paint()
            elif key == "pagedown":
                selected = min(n - 1, selected + page)
                paint()
            elif key.startswith("digit:"):
                num = int(key.split(":", 1)[1]) - 1
                if 0 <= num < n:
                    selected = num
                    paint()
    finally:
        try:
            out.write("\x1b[?25h")
            out.flush()
        except Exception:
            pass
        if saved is not None:
            try:
                # TCSANOW: restore immediately; TCSADRAIN can block on macOS
                # if the PTY output queue has not been drained by its reader.
                termios.tcsetattr(fd, termios.TCSANOW, saved)
            except (OSError, termios.error, ValueError):
                pass


def interactive_menu(prompt: str, options: list, default: int = 0,
                     reader=None, out=None, stdin=None, env=None,
                     input_fn=None) -> int:
    """Choose one menu option: arrow keys on a TTY, numbered prompt otherwise."""
    options = list(options or [])
    if not options:
        raise SetupError("menu has no options")
    default = max(0, min(int(default), len(options) - 1))
    out = out or sys.stdout
    stdin = sys.stdin if stdin is None else stdin
    env = dict(os.environ if env is None else env)
    reader = reader or input_fn or (lambda prompt: input(prompt))
    if input_fn is None and _menu_enabled(stdin, out, env):
        try:
            return _run_tty_menu(prompt, options, default, out, stdin)
        except (KeyboardInterrupt, OSError, termios.error, ValueError):
            try:
                print("", file=out)
            except Exception:
                pass
            return default
    print("", file=out)
    print(prompt, file=out)
    for idx, opt in enumerate(options, 1):
        print(f"  {idx}) {_option_text(opt)}", file=out)
    print(f"  INPUT: type a number 1-{len(options)} (or an option id) "
          "and press Enter.", file=out)
    while True:
        answer = _choose(
            f"Choose [1-{len(options)}] (default {default + 1}): ",
            str(default + 1), reader, out)
        chosen = _parse_menu_answer(answer, options, default)
        if chosen is not None:
            return chosen
        print(f"  Choose a number 1-{len(options)} or an option id.", file=out)


def _current_model_values(cfg: dict, free: bool) -> tuple:
    prefix = "FREE" if free else "POLY"
    family = str(cfg.get(f"{prefix}_FAMILY") or
                 ("inkling" if free else "qwen4")).strip()
    model = str(cfg.get(f"{prefix}_MODEL") or "UD-Q2_K_XL").strip()
    context = str(cfg.get(f"{prefix}_CONTEXT") or
                  ("32768" if free else "65536")).strip()
    return family, model, context


def _model_table(free: bool) -> list:
    return FREE_MODEL_CHOICES if free else PAID_MODEL_CHOICES


def _find_model_entry(table: list, family: str, model: str):
    for idx, entry in enumerate(table):
        if entry["family"] == family and entry["model"] == model:
            return idx
    return None


def _default_model_index(table: list, cfg: dict, free: bool, gpu: str) -> int:
    if not table:
        return 0
    gpu_up = str(gpu or "T4").strip().upper()
    cur_family, cur_model, _ctx = _current_model_values(cfg, free)
    match = _find_model_entry(table, cur_family, cur_model)
    if free:
        return match if match is not None else 0
    cfg_gpu = str(cfg.get("COLAB_GPU", "T4")).strip().upper()
    if match is not None and cfg_gpu == gpu_up:
        return match
    for idx, entry in enumerate(table):
        if gpu_up in entry.get("default_for", ()):
            return idx
    return match if match is not None else 0


def _model_menu_options(table: list, free: bool, gpu: str) -> list:
    gpu_up = str(gpu or "T4").strip().upper()
    options = []
    for entry in table:
        ctx = _entry_context(entry, gpu_up)
        label = f"{entry['family']} / {entry['model']} @ {_format_context(ctx)}"
        if gpu_up in entry.get("default_for", ()):
            label += f" [default {gpu_up}]"
        options.append({
            "id": f"{entry['family']}/{entry['model']}",
            "label": label,
            "detail": entry.get("detail", ""),
            "value": entry,
        })
    return options


def _choose_model_interactive(cfg: dict, free: bool, gpu: str, args,
                              reader, out, input_fn) -> tuple:
    table = _model_table(free)
    default_idx = _default_model_index(table, cfg, free, gpu)
    if free:
        prompt = ("Choose the Free-shaped model (12 GB T4; measured default "
                  "plus upstream-estimated fits):")
    else:
        prompt = f"Choose the model for paid {gpu}:"
    idx = interactive_menu(
        prompt, _model_menu_options(table, free, gpu), default=default_idx,
        reader=reader, out=out, input_fn=input_fn)
    entry = table[idx]
    ctx = _entry_context(entry, gpu)
    ctx_arg = getattr(args, "context", None)
    if ctx_arg is not None:
        ctx = ctx_arg
    else:
        cur_family, cur_model, cur_ctx = _current_model_values(cfg, free)
        cfg_gpu = str(cfg.get("COLAB_GPU", "T4")).strip().upper()
        same_hw = free or cfg_gpu == str(gpu).strip().upper()
        if same_hw and entry["family"] == cur_family and \
                entry["model"] == cur_model:
            try:
                old = int(cur_ctx)
            except (TypeError, ValueError):
                old = None
            if old is not None and 1024 <= old <= 1048576:
                ctx = old
    prefix = "FREE" if free else "POLY"
    validate_env_values({
        f"{prefix}_FAMILY": entry["family"],
        f"{prefix}_MODEL": entry["model"],
        f"{prefix}_CONTEXT": str(ctx),
    })
    return (entry["family"], entry["model"], str(ctx),
            entry.get("status", "measured"))


def _resolve_model_noninteractive(cfg: dict, free: bool, gpu: str,
                                  args) -> tuple:
    table = _model_table(free)
    prefix = "FREE" if free else "POLY"
    cur_family, cur_model, cur_ctx = _current_model_values(cfg, free)
    family_arg = getattr(args, "family", None)
    model_arg = getattr(args, "model", None)
    context_arg = getattr(args, "context", None)
    if model_arg and "/" in str(model_arg):
        fam_part, mod_part = str(model_arg).split("/", 1)
        fam_part, mod_part = fam_part.strip(), mod_part.strip()
        if family_arg and str(family_arg).strip() != fam_part:
            raise SetupError("--family conflicts with --model FAMILY/MODEL")
        family_arg, model_arg = fam_part, mod_part
    if family_arg is not None:
        family_arg = str(family_arg).strip()
    if model_arg is not None:
        model_arg = str(model_arg).strip()

    if not family_arg and not model_arg:
        family = cur_family or ("inkling" if free else "qwen4")
        model = cur_model or "UD-Q2_K_XL"
        ctx = (str(context_arg) if context_arg is not None
               else cur_ctx or ("32768" if free else "65536"))
        entry_idx = _find_model_entry(table, family, model)
        status = (table[entry_idx].get("status", "measured")
                  if entry_idx is not None else "custom")
        validate_env_values({
            f"{prefix}_FAMILY": family,
            f"{prefix}_MODEL": model,
            f"{prefix}_CONTEXT": str(ctx),
        })
        return family, model, str(ctx), status

    if family_arg and model_arg:
        entry_idx = _find_model_entry(table, family_arg, model_arg)
        if entry_idx is None:
            if family_arg in KNOWN_MODELS and \
                    model_arg in KNOWN_MODELS[family_arg]:
                if free:
                    raise SetupError(
                        f"model {family_arg}/{model_arg} is not supported for the "
                        "Free-shaped profile (12 GB RAM); qwen4 needs a 16-20 GB "
                        "RAM floor. Free choices: inkling/UD-Q2_K_XL, "
                        "inkling/IQ3_S, lfm25/UD-Q3_K_XL.")
                raise SetupError(
                    f"model {family_arg}/{model_arg} is not in the setup catalog")
            if family_arg not in KNOWN_MODELS:
                raise SetupError(
                    f"unknown model family {family_arg!r}; known: "
                    f"{', '.join(KNOWN_MODELS)}")
            raise SetupError(
                f"unknown model {model_arg!r} for family {family_arg!r}; "
                f"see `colabctl models {family_arg}`")
        entry = table[entry_idx]
    elif family_arg:
        fam_entries = [(idx, e) for idx, e in enumerate(table)
                       if e["family"] == family_arg]
        if not fam_entries:
            if family_arg in KNOWN_MODELS:
                if free:
                    raise SetupError(
                        f"family {family_arg!r} is not supported for the "
                        "Free-shaped profile (12 GB RAM); Free choices: "
                        "inkling/UD-Q2_K_XL, inkling/IQ3_S, lfm25/UD-Q3_K_XL. "
                        "Choose a paid plan for larger models.")
                raise SetupError(
                    f"family {family_arg!r} is not in the setup catalog")
            raise SetupError(
                f"unknown model family {family_arg!r}; known: "
                f"{', '.join(KNOWN_MODELS)}")
        gpu_up = str(gpu).strip().upper()
        preferred = [idx for idx, e in fam_entries
                     if gpu_up in e.get("default_for", ())]
        if preferred:
            entry_idx = preferred[0]
        else:
            cur = [idx for idx, e in fam_entries if e["model"] == cur_model]
            entry_idx = cur[0] if cur else fam_entries[0][0]
        entry = table[entry_idx]
    else:
        matches = [(idx, e) for idx, e in enumerate(table)
                   if e["model"] == model_arg]
        if not matches:
            valid_fams = [fam for fam, tiers in KNOWN_MODELS.items()
                          if model_arg in tiers]
            if valid_fams:
                if free:
                    raise SetupError(
                        f"model {valid_fams[0]}/{model_arg} is not supported for "
                        "the Free-shaped profile (12 GB RAM); qwen4 and larger "
                        "families need 16-20+ GB RAM. Free choices: "
                        "inkling/UD-Q2_K_XL, inkling/IQ3_S, lfm25/UD-Q3_K_XL.")
                raise SetupError(
                    f"model {model_arg!r} is not in the setup catalog")
            raise SetupError(
                f"unknown model {model_arg!r}; see `colabctl models`")
        if len(matches) > 1:
            cur = [(idx, e) for idx, e in matches if e["family"] == cur_family]
            if cur:
                entry_idx = cur[0][0]
            else:
                fams = ", ".join(e["family"] for _idx, e in matches)
                raise SetupError(
                    f"model token {model_arg!r} is shared by families ({fams}); "
                    "use --family or --model FAMILY/MODEL")
        else:
            entry_idx = matches[0][0]
        entry = table[entry_idx]

    ctx = (str(context_arg) if context_arg is not None
           else str(_entry_context(entry, gpu)))
    validate_env_values({
        f"{prefix}_FAMILY": entry["family"],
        f"{prefix}_MODEL": entry["model"],
        f"{prefix}_CONTEXT": ctx,
    })
    return (entry["family"], entry["model"], ctx,
            entry.get("status", "measured"))


def collect_selection(paths, cfg, args, detection: dict, interactive: bool = True,
                      input_fn=None, out=None) -> dict:
    """Resolve plan/budget/caps. Interactive prompts or noninteractive flags."""
    out = out or sys.stdout
    reader = input_fn or (lambda prompt: input(prompt))
    defaults = _default_selection(cfg)
    plan_arg = getattr(args, "plan", None)
    gpu_arg = getattr(args, "gpu", None)
    budget_arg = getattr(args, "budget", None)
    soft_arg = getattr(args, "soft", None)
    hard_arg = getattr(args, "hard", None)
    idle_arg = getattr(args, "idle_min", None)
    wall_arg = getattr(args, "max_session_min", None)
    autostart = getattr(args, "autostart", None)
    if gpu_arg is not None:
        gpu_arg = str(gpu_arg).strip().upper()
        if gpu_arg not in SETUP_GPU_CHOICES:
            raise SetupError(
                "--gpu must be T4 or L4 (other GPUs are manual colab.env settings)")
    if plan_arg is not None and plan_arg not in PLAN_INFO:
        raise SetupError(f"unknown plan: {plan_arg}")
    if plan_arg == "free" and gpu_arg and gpu_arg != "T4":
        raise SetupError(
            "Free-shaped profile uses the 12 GB T4; choose a paid plan for L4")
    if plan_arg in ("paid-t4", "paid-l4") and gpu_arg:
        implied = "L4" if plan_arg == "paid-l4" else "T4"
        if gpu_arg != implied:
            raise SetupError(f"--plan {plan_arg} conflicts with --gpu {gpu_arg}")

    if interactive:
        print("", file=out)
        if plan_arg:
            default_plan = plan_arg
        elif gpu_arg:
            default_plan = "paid-l4" if gpu_arg == "L4" else "paid-t4"
        else:
            default_plan = defaults["plan"]
        default_paid = default_plan != "free"
        default_gpu = gpu_arg or PLAN_INFO.get(default_plan, {}).get("gpu", "T4")
        if default_gpu not in SETUP_GPU_CHOICES:
            default_gpu = "T4"
        account_options = [
            {"id": "free",
             "label": "Free-shaped",
             "detail": "12 GB T4; small inkling profile; CU metering depends on your Colab account"},
            {"id": "paid",
             "label": "Paid (Pro/Pro+)",
             "detail": "choose GPU and CU budget below"},
        ]
        chosen = interactive_menu(
            "Choose your Colab account / plan:", account_options,
            default=1 if default_paid else 0, reader=reader, out=out,
            input_fn=input_fn)
        account = account_options[chosen]["id"]
        if account == "free":
            plan = "free"
            gpu = "T4"
        else:
            gpu_options = []
            for gpu_name in SETUP_GPU_CHOICES:
                gpu_options.append({
                    "id": gpu_name,
                    "label": f"Paid {gpu_name} ({GPU_DESCRIPTIONS.get(gpu_name, gpu_name)})",
                    "detail": gpu_cost_text(gpu_name),
                })
            gi = interactive_menu(
                "Choose the paid GPU:", gpu_options,
                default=(1 if default_gpu == "L4" else 0), reader=reader,
                out=out, input_fn=input_fn)
            gpu = gpu_options[gi]["id"]
            plan = "paid-l4" if gpu == "L4" else "paid-t4"
    else:
        if plan_arg:
            plan = plan_arg
        elif gpu_arg:
            plan = "paid-l4" if gpu_arg == "L4" else "paid-t4"
        else:
            plan = defaults["plan"]
        if plan not in PLAN_INFO:
            raise SetupError(f"unknown plan: {plan}")
        if PLAN_INFO[plan]["tier"] == "free":
            if gpu_arg and gpu_arg != "T4":
                raise SetupError(
                    "Free-shaped profile uses the 12 GB T4; choose a paid plan for L4")
            plan = "free"
        else:
            gpu = gpu_arg or PLAN_INFO[plan]["gpu"]
            if gpu not in SETUP_GPU_CHOICES:
                raise SetupError(
                    "paid setup GPU must be T4 or L4; set other GPUs manually in colab.env")
            plan = "paid-l4" if gpu == "L4" else "paid-t4"
    if plan not in PLAN_INFO:
        raise SetupError(f"unknown plan: {plan}")

    info = PLAN_INFO[plan]
    gpu = info["gpu"]
    free = info["tier"] == "free"

    if interactive:
        family, model, context, model_status = _choose_model_interactive(
            cfg, free, gpu, args, reader, out, input_fn)
    else:
        family, model, context, model_status = _resolve_model_noninteractive(
            cfg, free, gpu, args)

    ledger_used = read_ledger_usage(paths.ledger_jsonl)
    if free:
        # Free-shaped profile: keep existing budget values; actual metering is
        # decided by the Colab account tier.
        soft, hard = defaults["soft"], defaults["hard"]
        budget_name = "none"
        if interactive:
            print("", file=out)
            for line in format_budget_lines("none", soft, hard, gpu,
                                            ledger_used, free=True):
                print(line, file=out)
    else:
        if interactive:
            print("", file=out)
            print(f"Historical ledger usage: {ledger_used:.2f} CU "
                  "(not counted; budgets are per session)", file=out)
            for name, values in (("light", BUDGET_CHOICES["light"]),
                                 ("standard", BUDGET_CHOICES["standard"])):
                print(f"  {name.capitalize()}: {values['hard']} CU hard / "
                      f"{values['soft']} CU soft per session", file=out)
            print("  custom: choose your own per-session soft/hard CU thresholds", file=out)
            print("  Soft warns only; hard auto-stops the running session. Local "
                  "per-session thresholds, not guaranteed account caps; "
                  "polling/settlement can overshoot.", file=out)
            print(" ", budget_estimates_text(), file=out)
            default_choice = budget_arg or defaults["budget"]
            if default_choice == "custom":
                default_choice = "3"
            else:
                default_choice = {"light": "1", "standard": "2"}.get(default_choice, "2")
            answer = _choose(
                f"Budget choice — [1] Light 10/5 CU  [2] Standard 40/20 CU  "
                f"[3] Custom (default {default_choice}): ",
                default_choice, reader, out)
            budget_arg = {"1": "light", "2": "standard", "3": "custom",
                          "light": "light", "standard": "standard",
                          "custom": "custom"}.get(answer.strip().lower())
            if not budget_arg:
                raise SetupError("budget choice must be 1, 2 or 3")
        else:
            if soft_arg is not None or hard_arg is not None:
                budget_arg = budget_arg or "custom"
            budget_arg = budget_arg or defaults["budget"]

        if budget_arg == "custom":
            if interactive and soft_arg is None:
                while True:
                    ans = _choose(f"Soft threshold in CU (default {defaults['soft']}): ",
                                  str(defaults["soft"]), reader, out)
                    try:
                        soft_arg = int(ans)
                    except ValueError:
                        print("  Soft threshold must be an integer >= 0.", file=out)
                        continue
                    if soft_arg < 0:
                        print("  Soft threshold must be >= 0.", file=out)
                        continue
                    break
            if interactive and hard_arg is None:
                while True:
                    ans = _choose(f"Hard threshold in CU (default {defaults['hard']}): ",
                                  str(defaults["hard"]), reader, out)
                    try:
                        hard_arg = int(ans)
                    except ValueError:
                        print("  Hard threshold must be an integer >= 1.", file=out)
                        continue
                    if hard_arg < 1:
                        print("  Hard threshold must be >= 1.", file=out)
                        continue
                    if soft_arg is not None and soft_arg > hard_arg:
                        print(f"  Hard threshold must be >= soft threshold "
                              f"({soft_arg} CU).", file=out)
                        continue
                    break
            soft = int(soft_arg if soft_arg is not None else defaults["soft"])
            hard = int(hard_arg if hard_arg is not None else defaults["hard"])
            budget_name = "custom"
        elif budget_arg in BUDGET_CHOICES:
            budget_name = budget_arg
            soft = int(BUDGET_CHOICES[budget_arg]["soft"])
            hard = int(BUDGET_CHOICES[budget_arg]["hard"])
        else:
            raise SetupError(f"unknown budget choice: {budget_arg}")
        # Validate the pair using the same writer rules.
        validate_env_values({"CU_BUDGET_SOFT": str(soft),
                             "CU_BUDGET_HARD": str(hard)})

    if interactive:
        if idle_arg is None:
            print("  Idle cap: stop the session after this many minutes with no "
                  "requests; 0 = no idle stop (max 10080).", file=out)
            while True:
                ans = _choose(f"Idle cap in minutes or hours (e.g. 30m, 1h; "
                              f"default {defaults['idle_min']}): ",
                              str(defaults["idle_min"]), reader, out)
                try:
                    idle_arg = parse_duration_minutes(ans)
                except ValueError:
                    print("  Idle cap must be an integer >= 0 (0 = no idle stop). "
                          "You can also enter hours, e.g. 1h, 2h or 90m.",
                          file=out)
                    continue
                if idle_arg < 0 or idle_arg > 10080:
                    print("  Idle cap must be 0 (no idle stop) or 1-10080 "
                          "minutes.", file=out)
                    continue
                break
        try:
            idle_min = parse_duration_minutes(
                idle_arg if idle_arg is not None else defaults["idle_min"])
        except ValueError:
            raise SetupError(
                "--idle-min must be minutes or a duration like 1h or 90m")
        if wall_arg is None:
            print("  Wall cap: maximum session duration in minutes, even while "
                  "requests keep arriving (required, 1-10080).", file=out)
            while True:
                ans = _choose(f"Wall cap in minutes or hours (e.g. 90m, 2h; "
                              f"default {defaults['max_session_min']}): ",
                              str(defaults["max_session_min"]), reader, out)
                try:
                    wall_arg = parse_duration_minutes(ans)
                except ValueError:
                    print("  Wall cap must be an integer >= 1. You can also "
                          "enter hours, e.g. 1h, 2h or 90m.", file=out)
                    continue
                if wall_arg < 1:
                    print("  Wall cap must be at least 1 minute (0 is not "
                          "allowed; the wall cap cannot be disabled).", file=out)
                    continue
                if wall_arg > 10080:
                    print("  Wall cap must be at most 10080 minutes (7 days).",
                          file=out)
                    continue
                if idle_min > 0 and wall_arg < idle_min:
                    print(f"  Wall cap must be at least the idle cap ({idle_min} "
                          "min); shorten the idle cap or enter a larger wall cap.",
                          file=out)
                    continue
                break
        if autostart is None:
            ans = _choose("Start automatically after setup? [y/N]: ",
                          "n", reader, out)
            autostart = str(ans).strip().lower() in ("y", "yes")
    else:
        if autostart is None:
            autostart = bool(getattr(args, "autostart", False))
    try:
        idle_min = parse_duration_minutes(
            idle_arg if idle_arg is not None else defaults["idle_min"])
    except ValueError:
        raise SetupError(
            "--idle-min must be minutes or a duration like 1h or 90m")
    try:
        wall_min = parse_duration_minutes(
            wall_arg if wall_arg is not None else defaults["max_session_min"])
    except ValueError:
        raise SetupError(
            "--max-session-min must be minutes or a duration like 1h or 90m")
    validate_env_values({"IDLE_MIN": str(idle_min),
                         "MAX_SESSION_MIN": str(wall_min)})
    if interactive and idle_min == 0:
        if free:
            print("  Warning: no idle stop — if your Colab account is metered, the "
                  "session can keep billing while idle until the wall cap or you Stop.",
                  file=out)
        else:
            print(f"  Warning: no idle stop — this paid {gpu} session can keep "
                  f"consuming compute units while idle until the wall cap ({wall_min} min) "
                  "or the hard budget threshold stops it; use Stop when done.", file=out)
    if interactive and (wall_min > 1440 or idle_min > 1440):
        if free:
            print("  Warning: long cap (over 24 h) — if your Colab account is "
                  "metered, the session can keep billing until the cap or you Stop.",
                  file=out)
        else:
            print(f"  Warning: long cap (over 24 h; idle {idle_min} min / wall "
                  f"{wall_min} min) — this paid {gpu} session can keep consuming "
                  "compute units until the cap or hard budget threshold; use Stop "
                  "when done.", file=out)
    short_wall = short_wall_cap_warning(
        {"free": free, "gpu": gpu, "max_session_min": wall_min})
    if interactive and short_wall:
        print(f"  Warning: {short_wall}", file=out)

    return {
        "plan": plan,
        "plan_label": info["plan"],
        "tier": info["tier"],
        "gpu": gpu,
        "high_mem": info["high_mem"],
        "family": family,
        "model": model,
        "context": context,
        "model_status": model_status,
        "budget": budget_name,
        "soft": soft if not free else None,
        "hard": hard if not free else None,
        "free": free,
        "idle_min": idle_min,
        "max_session_min": wall_min,
        "autostart": bool(autostart),
    }


def selection_profile(cfg: dict, selection: dict) -> dict:
    if selection["free"]:
        family = selection.get("family", cfg.get("FREE_FAMILY", "inkling"))
        model = selection.get("model", cfg.get("FREE_MODEL", "UD-Q2_K_XL"))
        context = str(selection.get("context",
                                    cfg.get("FREE_CONTEXT", "32768")))
        return {
            "family": family,
            "model": model,
            "context": context,
            "tier": "free",
        }
    family = selection.get("family", cfg.get("POLY_FAMILY", "qwen4"))
    model = selection.get("model", cfg.get("POLY_MODEL", "UD-Q2_K_XL"))
    context = str(selection.get("context", cfg.get("POLY_CONTEXT", "65536")))
    return {
        "family": family,
        "model": model,
        "context": context,
        "tier": "pro",
    }


def updates_for_selection(selection: dict, cfg: dict, args) -> dict:
    updates = {
        "TIER": selection["tier"],
        "COLAB_GPU": selection["gpu"],
        "COLAB_HIGH_MEM": "true" if selection["high_mem"] else "false",
    }
    if selection.get("family") and selection.get("model"):
        prefix = "FREE" if selection["free"] else "POLY"
        updates[f"{prefix}_FAMILY"] = selection["family"]
        updates[f"{prefix}_MODEL"] = selection["model"]
        if selection.get("context") is not None:
            updates[f"{prefix}_CONTEXT"] = str(selection["context"])
    if selection["free"]:
        updates["HEALTH_TIMEOUT"] = str(FREE_HEALTH_TIMEOUT)
    else:
        updates["CU_BUDGET_SOFT"] = str(selection["soft"])
        updates["CU_BUDGET_HARD"] = str(selection["hard"])
    # Always apply the resolved caps (interactive answers included); effective
    # updates later drops unchanged values from the preview/apply diff.
    if "idle_min" in selection:
        updates["IDLE_MIN"] = str(selection["idle_min"])
    if "max_session_min" in selection:
        updates["MAX_SESSION_MIN"] = str(selection["max_session_min"])
    # P2.9 gate: P2.8 verified teardown / death-recovery tests pass, so
    # wizard-written configs enable verified cleanup on failure.  The manual
    # colab.env.example default deliberately remains false.
    updates["CLEANUP_ON_FAILURE"] = "true"
    return updates


def effective_updates(updates: dict, cfg: dict, existing_values: dict,
                      creating: bool) -> dict:
    """Only keys that actually change; preview and apply use this same dict."""
    result = {}
    for key, value in updates.items():
        normalized = validate_config_value(key, value)
        if creating:
            # The new file starts from colab.env.example; skip no-op edits.
            if str(cfg.get(key, "")) != normalized:
                result[key] = normalized
        else:
            old = existing_values.get(key)
            if old is None:
                old = str(cfg.get(key, ""))
            if str(old) != normalized:
                result[key] = normalized
    return result


def build_env_diff(updates: dict, cfg: dict, existing_values: dict) -> list:
    diff = []
    for key, new in updates.items():
        old = existing_values.get(key)
        if old is None:
            old = cfg.get(key, "")
        diff.append({"key": key, "old": str(old), "new": str(new)})
    return diff


def build_review(paths, cfg, selection: dict, updates: dict,
                 diff: list, detection: dict, creating: bool) -> dict:
    profile = selection_profile(cfg, selection)
    ledger_used = read_ledger_usage(paths.ledger_jsonl)
    if selection["free"]:
        budget_review = {
            "choice": "none",
            "scope": "session",
            "soft": None,
            "hard": None,
            "free_metering": True,
            "ledger_used_cu": ledger_used,
            "lines": format_budget_lines("none", None, None, selection["gpu"],
                                         ledger_used, free=True),
        }
        spend = spend_confirmation("free", selection["gpu"])
    else:
        budget_review = {
            "choice": selection["budget"],
            "scope": "session",
            "soft": selection["soft"],
            "hard": selection["hard"],
            "free_metering": False,
            "ledger_used_cu": ledger_used,
            "remaining_cu": round(float(selection["hard"]), 2),
            "lines": format_budget_lines(selection["budget"], selection["soft"],
                                         selection["hard"], selection["gpu"],
                                         ledger_used, free=False),
        }
        spend = spend_confirmation("paid-" + selection["gpu"].lower(),
                                   selection["gpu"])
    files = []
    if creating:
        files.append({"path": paths.env_file.name, "action": "create"})
    elif updates:
        files.append({"path": paths.env_file.name, "action": "update"})
    else:
        files.append({"path": paths.env_file.name, "action": "unchanged"})
    if paths.env_file.exists() and updates:
        files.append({"path": backup_path_for(paths.env_file).name,
                      "action": "create backup (mode 0600)"})
    warnings = []
    if detection.get("read_only"):
        warnings.append("The checkout directory is read-only; setup cannot write colab.env.")
    if not detection.get("prepared_host"):
        warnings.append("Fresh host / missing prerequisites: " +
                        ", ".join(detection.get("missing", [])))
    if selection["free"]:
        warnings.append("Free-shaped profile: CU metering depends on your Colab "
                        "account (verify with `colab usage`); existing CU budget "
                        "values are unchanged. HEALTH_TIMEOUT is set to "
                        f"{FREE_HEALTH_TIMEOUT}s as a generous bound for slower "
                        "2-vCPU setup and model downloads.")
    if selection.get("model_status") == "unmeasured":
        warnings.append(
            f"Model {profile['family']}/{profile['model']} is unmeasured/"
            "unverified on this harness; verify fit/speed on the VM before "
            "relying on it.")
    if selection["idle_min"] == 0:
        if selection["free"]:
            warnings.append(
                "No idle stop (IDLE_MIN=0): if your Colab account is metered "
                "(Free-shaped profiles can be metered on Pro/Pro+), the session "
                "can keep billing while idle until the wall cap or you Stop; "
                "local CU thresholds do not gate this profile.")
        else:
            warnings.append(
                f"No idle stop (IDLE_MIN=0): this paid {selection['gpu']} session "
                "can keep consuming compute units while idle until the wall cap "
                f"({selection['max_session_min']} min) or hard budget threshold "
                "stops it. Check cost/time-left and Stop when done.")
    if selection["max_session_min"] > 1440 or selection["idle_min"] > 1440:
        if selection["free"]:
            warnings.append(
                f"Long cap (over 24 h; idle {selection['idle_min']} min / wall "
                f"{selection['max_session_min']} min): if your Colab account is "
                "metered, the session can keep billing until the cap or you Stop.")
        else:
            warnings.append(
                f"Long cap (over 24 h; idle {selection['idle_min']} min / wall "
                f"{selection['max_session_min']} min): this paid {selection['gpu']} "
                "session can keep consuming compute units until the cap or hard "
                "budget threshold; check cost/time-left and Stop when done.")
    short_wall = short_wall_cap_warning(selection)
    if short_wall:
        warnings.append(short_wall)
    # Warn when POLY_PORT and TUNNEL_PORT overlap numerically (different hosts,
    # but often a copy/paste mistake).
    poly_port = str(cfg.get("POLY_PORT", "")).strip()
    tunnel_port_raw = str(cfg.get("TUNNEL_PORT", "")).strip()
    if poly_port.isdigit() and tunnel_port_raw.isdigit() and poly_port == tunnel_port_raw:
        warnings.append(
            f"POLY_PORT and TUNNEL_PORT are both {poly_port} (remote VM vs local "
            "host; verify this is intentional).")
    try:
        tunnel_port = int(tunnel_port_raw)
    except ValueError:
        tunnel_port = None
    tunnel_detail = "invalid"
    if tunnel_port is not None:
        if local_port_available(tunnel_port):
            tunnel_detail = f"{tunnel_port} free locally"
        else:
            alt = next_free_local_port(tunnel_port + 1, 20)
            tunnel_detail = f"{tunnel_port} in use locally"
            if alt is not None:
                tunnel_detail += f"; next free: {alt}"
            warnings.append(
                f"Local TUNNEL_PORT {tunnel_port} is in use; `up` will fail with "
                "PORT_BUSY unless the port is freed or TUNNEL_PORT is changed "
                "deliberately"
                + (f" (next free local port: {alt})" if alt is not None else "")
                + ". If an existing colabctl tunnel owns it, check "
                "`./colabctl status`.")
    if poly_port.lower() == "auto":
        poly_detail = "auto (probed 8081-8099 inside the VM at Start)"
    else:
        poly_detail = f"{poly_port} (fixed; checked inside the VM at Start)"
    warnings.append("CLEANUP_ON_FAILURE=true is enabled for wizard-written configs: Start failures use the same verified teardown (manual colab.env.example default stays false).")
    return {
        "plan": selection["plan_label"],
        "profile": profile,
        "gpu": selection["gpu"],
        "high_mem": selection["high_mem"],
        "gpu_cost": None if selection["free"] else {
            "gpu": selection["gpu"],
            "rate_cu_hr": gpu_rate(selection["gpu"]),
            "hours_10_cu": estimated_hours(10, selection["gpu"]),
            "hours_40_cu": estimated_hours(40, selection["gpu"]),
        },
        "budget": budget_review,
        "port_check": {
            "tunnel_port": tunnel_port,
            "tunnel_detail": tunnel_detail,
            "poly_port": poly_port,
            "poly_detail": poly_detail,
        },
        "idle_cap_min": selection["idle_min"],
        "wall_cap_min": selection["max_session_min"],
        "env_diff": diff,
        "files": files,
        "spend": {
            "is_paid": spend["is_paid"],
            "headline": spend["headline"],
            "detail": spend["detail"],
            "startup_estimate_cu": spend["startup_estimate_cu"],
            "rates_cu_hr": spend["rates_cu_hr"],
            "confirmation_required": spend["is_paid"],
        },
        "autostart": selection["autostart"],
        "warnings": warnings,
    }


def render_review_lines(review: dict, detection: dict,
                        commands: dict) -> list:
    lines = []
    lines.append("")
    lines.append("Prerequisites (read-only detection):")
    for item in detection.get("checks", []):
        mark = "ok  " if item["ok"] else "MISS"
        lines.append(f"  {mark}  {item['name']} — {item['detail']}")
    if commands:
        lines.append("")
        lines.append("Prerequisite / auth commands (nothing is auto-run):")
        for name, cmds in commands.items():
            for cmd in cmds:
                lines.append(f"  [{name}] {cmd}")
    lines.append("")
    lines.append("Review")
    lines.append(f"  Plan/GPU:      {review['plan']} (GPU {review['gpu']}, "
                 f"high-memory={'yes' if review['high_mem'] else 'no'})")
    profile = review["profile"]
    lines.append(f"  Profile:       {profile['tier']} / {profile['family']} / "
                 f"{profile['model']} ctx={profile['context']}")
    gpu_cost = review.get("gpu_cost")
    if gpu_cost:
        lines.append(
            f"  GPU cost:      {gpu_cost['gpu']} ~{gpu_cost['rate_cu_hr']:.2f} CU/hr; "
            f"10 CU ≈ {gpu_cost['hours_10_cu']:.1f} h; "
            f"40 CU ≈ {gpu_cost['hours_40_cu']:.1f} h")
    idle_cap = ("0 min (disabled — no idle stop)"
                if review["idle_cap_min"] == 0 else
                f"{review['idle_cap_min']} min (stop after no requests)")
    lines.append(f"  Idle cap:      {idle_cap}")
    lines.append(f"  Wall cap:      {review['wall_cap_min']} min (maximum session duration)")
    ports = review.get("port_check") or {}
    if ports:
        lines.append(f"  Local port:    TUNNEL_PORT {ports.get('tunnel_detail')}")
        lines.append(f"  Remote port:   POLY_PORT {ports.get('poly_detail')}")
    lines.append("  Change caps later: ./colabctl config set IDLE_MIN=45 MAX_SESSION_MIN=120")
    lines.append("                     (example values; applies to the next session)")
    for line in review["budget"]["lines"]:
        lines.append(f"  {line}")
    lines.append(f"  Spend:         {review['spend']['headline']}")
    lines.append(f"                 {review['spend']['detail']}")
    lines.append("  Allowed colab.env diff (only listed keys change; other bytes/comments kept):")
    if review["env_diff"]:
        for item in review["env_diff"]:
            lines.append(f"    {item['key']}: {item['old']} -> {item['new']}")
    else:
        lines.append("    (no key changes)")
    lines.append("  Files created/changed:")
    for item in review["files"]:
        lines.append(f"    {item['path']} ({item['action']})")
    for warning in review["warnings"]:
        lines.append(f"  Note: {warning}")
    lines.append(f"  Autostart after setup: {'yes' if review['autostart'] else 'no'}")
    return lines


def _read_existing(paths: Paths) -> tuple:
    env_file = Path(paths.env_file)
    if env_file.is_symlink():
        raise SetupError("refusing symlink for config file: " + env_file.name)
    if env_file.exists() and not env_file.is_file():
        raise SetupError("config file is not a regular file: " + env_file.name)
    if env_file.exists():
        data = env_file.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SetupError("colab.env is not valid UTF-8") from exc
        values, errors = parse_env_text(text, strict=True)
        if errors:
            raise SetupError("invalid colab.env: " + errors[0])
        return text, values, True
    return "", {}, False


def _load_defaults(paths: Paths) -> tuple:
    example = Path(paths.env_example)
    if not example.exists():
        raise SetupError("missing colab.env.example; the harness has no defaults")
    text = example.read_text(encoding="utf-8", errors="replace")
    values, errors = parse_env_text(text, strict=True)
    if errors:
        raise SetupError("invalid colab.env.example: " + errors[0])
    return text, values


def _install_cli(paths: Paths, detection: dict, args, interactive: bool,
                 input_fn, out, env=None) -> bool:
    if not getattr(args, "install_cli", False) or getattr(args, "dry_run", False):
        return False
    if detection.get("offline"):
        print("Offline mode: skipping `uv tool install google-colab-cli`.",
              file=out)
        return False
    uv = detection["tools"]["uv"].get("path")
    if not uv:
        print("Cannot install Colab CLI: `uv` is not on PATH. Install uv first.",
              file=out)
        return False
    if not (getattr(args, "yes", False) and not interactive):
        reader = input_fn or (lambda prompt: input(prompt))
        answer = _choose("Run `uv tool install google-colab-cli` now? [y/N]: ",
                         "n", reader, out)
        if str(answer).strip().lower() not in ("y", "yes"):
            print("Skipped CLI install.", file=out)
            return False
    try:
        proc = subprocess.run([uv, "tool", "install", "google-colab-cli"],
                              stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, errors="replace", env=env,
                              timeout=600, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"CLI install did not complete ({type(exc).__name__}); "
              "run `uv tool install google-colab-cli` manually.", file=out)
        return False
    if proc.returncode != 0:
        print("CLI install failed; run `uv tool install google-colab-cli` "
              "manually and check PATH.", file=out)
        return False
    print("Installed Colab CLI with `uv tool install google-colab-cli`.",
          file=out)
    return True


def _write_output(result: dict, json_mode: bool, out) -> None:
    if json_mode:
        print(json.dumps(result, indent=2), file=out)
    else:
        for line in result.get("_lines", []):
            print(line, file=out)


def run_setup(paths: Paths, args, stdin=None, stdout=None, stderr=None,
              env=None, probe_fn=None, verify_fn=None, input_fn=None,
              start_fn=None) -> int:
    """Run `colabctl setup` (dry-run, interactive or --yes) and return exit code."""
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    dry_run = bool(getattr(args, "dry_run", False))
    json_mode = bool(getattr(args, "json", False))
    if dry_run:
        sys.dont_write_bytecode = True
    env_map = env if env is not None else os.environ
    paths = Paths(paths.root, paths.env_file, paths.env_example, paths.ledger_jsonl)
    try:
        example_text, defaults = _load_defaults(paths)
        _, existing_values, existed = _read_existing(paths)
        cfg = dict(defaults)
        cfg.update(existing_values)
        offline_flag = bool(getattr(args, "offline", False))
        detection = detect_environment(paths, dry_run=dry_run,
                                       offline_flag=offline_flag, env=env_map)
        offline_active = bool(
            detection.get("offline") or offline_flag or dry_run or
            str(env_map.get("COLABCTL_OFFLINE", "")).strip().lower()
            in ("1", "true", "yes", "on")
        )
        detection["offline"] = offline_active

        overridden = []
        if dry_run:
            if getattr(args, "yes", False):
                overridden.append("--yes")
            if getattr(args, "install_cli", False):
                overridden.append("--install-cli")
            if getattr(args, "autostart", None):
                overridden.append("--autostart")
            if getattr(args, "autostart", None) is False:
                pass
        interactive = (not dry_run and not bool(getattr(args, "yes", False)))
        if interactive and json_mode:
            # --json is noninteractive; without --yes it only reports a review.
            interactive = False
        reader = input_fn or (lambda prompt: input(prompt))

        if not dry_run and getattr(args, "install_cli", False):
            installed = _install_cli(paths, detection, args, interactive,
                                     input_fn, out, env=env_map)
            if installed:
                detection = detect_environment(paths, dry_run=False,
                                               offline_flag=offline_flag, env=env_map)

        commands = prerequisite_guidance(detection)
        if interactive:
            # Show detection/fresh-host guidance before asking questions.
            lines = ["", "Colab Controller setup — prerequisites (read-only detection):"]
            for item in detection.get("checks", []):
                mark = "ok  " if item["ok"] else "MISS"
                lines.append(f"  {mark}  {item['name']} — {item['detail']}")
            if commands:
                lines.append("")
                lines.append("Exact commands for missing prerequisites / auth "
                             "(nothing is auto-run; never `curl | sh`):")
                for name, cmds in commands.items():
                    for cmd in cmds:
                        lines.append(f"  [{name}] {cmd}")
            for line in lines:
                print(line, file=out)
            if not detection["prepared_host"]:
                ans = _choose("Missing prerequisites. Continue with configuration-only "
                              "setup and resume later? [y/N]: ", "n", reader, out)
                if str(ans).strip().lower() not in ("y", "yes"):
                    print("Stopped before writing anything. Install the commands above, "
                          "then run `./colabctl setup` again.", file=out)
                    payload = {
                        "schema_version": SCHEMA_VERSION,
                        "command": "setup",
                        "mode": "fresh_host",
                        "dry_run": False,
                        "offline": bool(detection["offline"]),
                        "prepared_host": False,
                        "detection": detection,
                        "commands": commands,
                        "applied": False,
                        "auth": detection["auth"],
                        "next_action": "Install the listed prerequisites, then run `./colabctl setup`.",
                    }
                    if json_mode:
                        print(json.dumps(payload, indent=2), file=out)
                    return 0
        elif not dry_run and not detection["prepared_host"] and not getattr(args, "yes", False):
            print("Fresh host / missing prerequisites: " +
                  ", ".join(detection.get("missing", [])), file=err)
            print("Exact prerequisite commands:", file=err)
            for name, cmds in commands.items():
                for cmd in cmds:
                    print(f"  [{name}] {cmd}", file=err)
            print("No files were written. Install prerequisites, then run "
                  "`./colabctl setup` again (or use --yes for configuration-only).",
                  file=err)
            payload = {
                "schema_version": SCHEMA_VERSION,
                "command": "setup",
                "mode": "fresh_host",
                "dry_run": False,
                "offline": bool(detection["offline"]),
                "prepared_host": False,
                "detection": detection,
                "commands": commands,
                "applied": False,
                "auth": detection["auth"],
                "next_action": "Install the listed prerequisites, then run `./colabctl setup`.",
            }
            if json_mode:
                print(json.dumps(payload, indent=2), file=out)
            return 0

        selection = collect_selection(
            paths, cfg, args, detection,
            interactive=interactive and not dry_run,
            input_fn=input_fn, out=out,
        )
        if dry_run:
            selection["autostart"] = False
        updates_all = updates_for_selection(selection, cfg, args)
        updates = effective_updates(updates_all, cfg,
                                    existing_values if existed else defaults,
                                    creating=not existed)
        diff = build_env_diff(updates, cfg,
                              existing_values if existed else defaults)
        review = build_review(paths, cfg, selection, updates, diff,
                              detection, creating=not existed)
        review["overridden_flags"] = overridden
        if offline_active:
            review["warnings"].append("Offline mode: network/auth/install are not used.")
        commands_for_review = commands if not dry_run else prerequisite_guidance(detection)
        lines = render_review_lines(review, detection, commands_for_review)

        if dry_run:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "command": "setup",
                "mode": "dry_run",
                "dry_run": True,
                "offline": True,
                "prepared_host": bool(detection["prepared_host"]),
                "read_only": bool(detection["read_only"]),
                "detection": detection,
                "selection": selection,
                "review": review,
                "env_diff": diff,
                "files": review["files"],
                "overridden_flags": overridden,
                "commands": commands,
                "auth": {
                    "status": "AUTH_UNKNOWN",
                    "code": "DRY_RUN_NO_AUTH",
                    "checked": False,
                    "message": "not checked in dry-run",
                },
                "applied": False,
                "next_action": "Review the diff, then run `./colabctl setup` to apply.",
            }
            if json_mode:
                print(json.dumps(payload, indent=2), file=out)
            else:
                lines += [
                    "",
                    "Dry run: no files written, no network/Colab call, no auth/OAuth, "
                    "no key generation, no install and no worker start.",
                    "Auth: AUTH_UNKNOWN (DRY_RUN_NO_AUTH) — not checked in dry-run.",
                    "Overridden in dry-run: " + (", ".join(overridden) if overridden else "none"),
                    "Next: run `./colabctl setup` to apply after review.",
                ]
                for line in lines:
                    print(line, file=out)
            return 0

        if not json_mode:
            for line in lines:
                print(line, file=out)
        apply_approved = False
        if interactive:
            ans = _choose("Apply these changes? [y/N]: ", "n", reader, out)
            apply_approved = str(ans).strip().lower() in ("y", "yes")
        elif bool(getattr(args, "yes", False)):
            apply_approved = True
        if not apply_approved:
            if not json_mode:
                print("No changes applied.", file=out)
            payload = {
                "schema_version": SCHEMA_VERSION,
                "command": "setup",
                "mode": "declined" if interactive else "review",
                "dry_run": False,
                "offline": bool(detection["offline"]),
                "prepared_host": bool(detection["prepared_host"]),
                "detection": detection,
                "selection": selection,
                "review": review,
                "env_diff": diff,
                "files": review["files"],
                "commands": commands_for_review,
                "applied": False,
                "auth": detection["auth"],
                "next_action": ("Re-run `./colabctl setup` to review again."
                                if interactive else
                                "Review the preview; re-run with --yes to apply or `./colabctl setup` interactively."),
            }
            if json_mode:
                print(json.dumps(payload, indent=2), file=out)
            return 0
        if detection.get("read_only"):
            raise SetupError("checkout directory is read-only; cannot write colab.env")

        apply_result = update_env_file(
            paths.env_file, updates,
            template_text=(None if existed else example_text),
        )

        if offline_active:
            auth = {
                "status": "AUTH_UNKNOWN",
                "code": "OFFLINE_NO_AUTH",
                "checked": False,
                "message": "not checked (offline)",
            }
        elif not detection["tools"]["colab"]["found"]:
            auth = {
                "status": "AUTH_UNKNOWN",
                "code": "NO_CLI",
                "checked": True,
                "message": "Colab CLI not found on PATH; install it, then run `colab usage`.",
            }
        else:
            probe = probe_fn or (lambda: probe_auth(env=env_map))
            verify = verify_fn or (lambda: foreground_verify(env=env_map))
            if interactive:
                auth = run_auth_flow(probe_fn=probe, verify_fn=verify,
                                     input_fn=input_fn, out=out,
                                     interactive=True,
                                     assume_yes=bool(getattr(args, "yes", False)))
            else:
                auth = probe()
                if not json_mode:
                    print(f"Auth status: {auth['status']} ({auth.get('code', '')})",
                          file=out)
                    print(auth.get("message", ""), file=out)
                    if auth.get("status") != "authenticated":
                        print(f"In a separate terminal run: {AUTH_COMMAND}\n"
                              "Then Retry with `./colabctl auth` (or foreground "
                              "verification: `./colabctl auth --verify`).", file=out)

        started = False
        if selection["autostart"]:
            if auth.get("status") != "authenticated":
                review["warnings"].append(
                    "Autostart skipped: authentication is not verified. "
                    "Run `colab usage`, then `./colabctl auth`, then `./colabctl start`.")
                if not json_mode:
                    print("\nAutostart skipped: authentication is not verified. "
                          "Run `colab usage`, then `./colabctl auth`, then "
                          "`./colabctl start`.", file=out)
            else:
                spend_ok = True
                if selection["plan"] != "free":
                    if interactive and not getattr(args, "yes", False):
                        spend_ok = confirm_spend(
                            selection["plan"], selection["gpu"], assume_yes=False,
                            interactive=True, input_fn=input_fn, out=out)
                    elif getattr(args, "yes", False):
                        # --yes on setup is explicit noninteractive approval.
                        spend_ok = True
                    else:
                        spend_ok = False
                if spend_ok and start_fn is not None:
                    try:
                        started = bool(start_fn(yes=bool(selection["plan"] != "free")))
                    except SystemExit as exc:
                        started = False
                        review["warnings"].append(
                            f"Autostart exited with status {exc.code}.")
                    if not json_mode:
                        print("Autostart finished." if started else "Autostart failed; "
                              "see output above.", file=out)
                elif not spend_ok:
                    review["warnings"].append(
                        "Autostart skipped: paid start was not confirmed.")
                    if not json_mode:
                        print("Autostart skipped: paid start was not confirmed.",
                              file=out)

        if apply_result["changed"]:
            if not json_mode:
                if apply_result["created"]:
                    print(f"\nCreated {paths.env_file.name} (mode 0600).", file=out)
                else:
                    print(f"\nUpdated {paths.env_file.name} (mode 0600).", file=out)
                if apply_result["backup_created"]:
                    print(f"Backup kept as {backup_path_for(paths.env_file).name} "
                          "(mode 0600).", file=out)
        else:
            if not json_mode:
                print("\nNo configuration changes were needed.", file=out)

        if not json_mode:
            if auth.get("status") == "authenticated":
                next_action = "Ready. Next: ./colabctl start"
            else:
                next_action = ("Next: run `colab usage` in a separate terminal, "
                               "then `./colabctl auth` (foreground fallback: "
                               "`./colabctl auth --verify`).")
            print(f"\nSetup complete. {next_action}", file=out)
            print("Change idle/wall caps later with `./colabctl config set "
                  "IDLE_MIN=45 MAX_SESSION_MIN=120` (0 disables idle stop; "
                  "example values; applies to the next session), or edit "
                  "colab.env directly.", file=out)

        payload = {
            "schema_version": SCHEMA_VERSION,
            "command": "setup",
            "mode": "apply",
            "dry_run": False,
            "offline": bool(detection["offline"]),
            "prepared_host": bool(detection["prepared_host"]),
            "detection": detection,
            "selection": selection,
            "review": review,
            "env_diff": diff,
            "files": review["files"],
            "commands": commands_for_review,
            "applied": bool(apply_result["changed"] or apply_result["created"]),
            "applied_files": {
                "changed": bool(apply_result["changed"]),
                "created": bool(apply_result["created"]),
                "backup_created": bool(apply_result["backup_created"]),
            },
            "auth": auth,
            "started": started,
            "next_action": (
                "Ready. Next: ./colabctl start" if auth.get("status") == "authenticated"
                else "Run `colab usage` in a separate terminal, then `./colabctl auth`."
            ),
        }
        if json_mode:
            print(json.dumps(payload, indent=2), file=out)
        return 0
    except SetupError as exc:
        print(f"setup: {exc}", file=err)
        return 1


def run_restore(paths: Paths, json_mode: bool = False, stdout=None) -> int:
    out = stdout or sys.stdout
    try:
        result = restore_env_file(paths.env_file)
    except SetupError as exc:
        print(f"setup --restore: {exc}", file=sys.stderr)
        return 1
    if json_mode:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "command": "setup",
            "mode": "restore",
            "restored": True,
            "source": result["source"],
            "destination": result["destination"],
            "backup_kept": result["backup_kept"],
            "keys": result["keys"],
            "message": result["message"],
        }
        print(json.dumps(payload, indent=2), file=out)
    else:
        print(result["message"], file=out)
    return 0


def auth_human_lines(result: dict) -> list:
    lines = [
        f"Auth status: {result.get('status')} ({result.get('code', '')})",
        result.get("message", ""),
        f"Auth command (separate terminal): {AUTH_COMMAND}",
        "Retry: colabctl auth",
        "Foreground verification (explicit, interactive): colabctl auth --verify",
    ]
    if result.get("status") != "authenticated":
        lines.append(
            "If Retry persists with AUTH_UNKNOWN, run `colabctl auth --verify` "
            "in an interactive terminal; Start remains blocked until sign-in verifies."
        )
    return [line for line in lines if line]


def run_auth_cli(args, env=None, stdout=None, stderr=None) -> int:
    """Implement `colabctl auth [--json] [--verify]`."""
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    json_mode = bool(getattr(args, "json", False))
    verify = bool(getattr(args, "verify", False))
    if verify and json_mode:
        print("auth: --verify cannot be combined with --json "
              "(foreground verification uses the terminal).", file=err)
        return 2
    if verify:
        result = foreground_verify(env=env)
    else:
        result = probe_auth(env=env)
    if json_mode:
        print(json.dumps(auth_payload(result), indent=2), file=out)
    else:
        for line in auth_human_lines(result):
            print(line, file=out)
    if result.get("status") == "authenticated":
        return 0
    if result.get("status") == "unauthenticated":
        return 1
    return 2
