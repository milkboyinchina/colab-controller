#!/usr/bin/env python3
"""Terminal UI for colab-controller (Phase 3 / `colabctl app`).

Stdlib only (Python 3.9+). No HTTP server, listening socket, browser
dependency, external assets or third-party imports.

Architecture (H1 / D13):
- One UI thread owns terminal rendering and input, using nonblocking/timeout
  polling (never blocking ``input()``).
- Lifecycle Start/Stop go through fixed-argv thin CLI clients; this module
  never acquires ``state/colabctl.lock`` and never writes the request queue.
- Status/config/auth/cost JSON and Start event streams are collected in worker
  threads and delivered through a bounded queue.
- Chat streams directly to the literal loopback endpoint with proxies and
  redirects disabled, no credentials, bounded input/scrollback and
  cancellation-aware timeouts.
- Untrusted text (model output, status/errors, journal fields) is sanitized
  before rendering. Only trusted UI code emits ANSI screen/OSC 52 controls.
"""

from __future__ import annotations

import base64
import codecs
import errno
import fcntl
import http.client
import json
import os
import queue
import re
import select
import selectors
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
import tty
import unicodedata
from collections import deque
from pathlib import Path

APP_LOCK_NAME = "app-instance.lock"
MAX_INPUT_CHARS = 2000
MAX_SCROLLBACK_LINES = 200
MAX_SCROLLBACK_CHARS = 80000
DEFAULT_SESSION_NAME = "colab-gpu"
MAX_CHAT_RESPONSE_CHARS = 24000
MAX_CHAT_REQUEST_BYTES = 64 * 1024
MAX_CHAT_LINE_BYTES = 64 * 1024
MAX_EVENT_LINE_BYTES = 64 * 1024
MAX_JSON_STDOUT_BYTES = 1024 * 1024
MAX_JSON_STDERR_BYTES = 256 * 1024
MAX_JSON_EVENTS = 1000
DEFAULT_POLL_INTERVAL = 15.0
JOURNAL_POLL_INTERVAL = 0.2
UI_TICK = 0.05
CHAT_CONNECT_TIMEOUT = 5.0
CHAT_READ_TIMEOUT = 120.0
CHAT_SOCKET_POLL = 0.25
EVENT_QUEUE_SIZE = 256
TUI_SPINNER_FRAMES = ("|", "/", "-", "\\")
TUI_ANIMATION_INTERVAL = 0.2
TUI_BELL_COOLDOWN = 1.0
MAX_PROGRESS_LINES = 6
MAX_CHAT_HISTORY_MESSAGES = 12
MAX_CHAT_HISTORY_CHARS = 12000
BENCHMARK_DEFAULT_MAX_TOKENS = 96
BENCHMARK_MAX_TOKENS = 512
BENCHMARK_RUNS_LIMIT = 5
BENCHMARK_DEFAULT_TIMEOUT = 120.0
BENCHMARK_PROBE_TIMEOUT = 5.0
BENCHMARK_MAX_PROBE_BYTES = 256 * 1024
BENCHMARK_PROMPT = (
    "Write one short plain paragraph (about 80 words) describing what a GPU "
    "does. Do not use markdown or lists."
)

MAX_UNTRUSTED_CHARS = 4096
MAX_UNTRUSTED_LINE = 1000

BILLING_WARNING = (
    "Closing this terminal or quitting does not stop the Colab session; "
    "the detached lifecycle worker, watchdog and/or supervisor may continue "
    "and billing may continue."
)
CHAT_BILLING_WARNING = (
    "[WARNING] Closing or quitting does not stop session or billing."
)
ENDPOINT_SELECT_HINT = (
    "Press 4 to copy (OSC 52 opt-in), or select the endpoint text manually."
)
SECTION_RULE_CHAR = "─"
FIELD_LABEL_WIDTH = 13
MAX_SECTION_WIDTH = 110
ANSI_STYLES = {
    "title": "1;36",
    "section": "1;36",
    "warning": "33",
    "good": "32",
    "warn": "33",
    "error": "1;91",
    "dim": "2",
    "notice_info": "36",
    "notice_warning": "33",
    "notice_error": "1;91",
    "input": "1;37",
}

# Curated settings catalog (kept in sync with setup_wizard.KNOWN_MODELS /
# model menus). Settings screens stay inside tui.py and use the same visual
# sections/input box as the rest of the TUI.
TUI_PLANS = {
    "free": {
        "label": "Free-shaped",
        "tier": "free",
        "gpu": "T4",
        "detail": "12 GB T4; small inkling profile; CU metering depends on your Colab account",
        "default_family": "inkling",
        "default_model": "UD-Q2_K_XL",
        "default_context": 32768,
    },
    "paid-t4": {
        "label": "Paid T4",
        "tier": "pro",
        "gpu": "T4",
        "detail": "High-RAM T4; ~2.17 CU/hr; paid compute units",
        "default_family": "qwen4",
        "default_model": "UD-Q2_K_XL",
        "default_context": 65536,
    },
    "paid-l4": {
        "label": "Paid L4",
        "tier": "pro",
        "gpu": "L4",
        "detail": "faster L4; ~2.72 CU/hr; paid compute units",
        "default_family": "qwen4",
        "default_model": "UD-Q3_K_XL",
        "default_context": 131072,
    },
}
TUI_MODEL_FAMILIES = {
    "qwen4": ["UD-Q2_K_XL", "UD-IQ2_XS", "UD-Q3_K_XL", "UD-IQ4_XS",
              "UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"],
    "qwen4-gsq": ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"],
    "tiel": ["UD-IQ3_XXS", "UD-Q3_K_XL", "UD-Q4_K_XL"],
    "qwen36": ["UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL"],
    "inkling": ["UD-Q2_K_XL", "UD-Q3_K_XL", "IQ3_S", "UD-Q4_K_XL"],
    "lfm25": ["UD-Q4_K_XL", "UD-Q3_K_XL", "QAD-Q4_0", "UD-Q6_K_XL", "Q8_0"],
    "gemma4": ["UD-Q4_K_XL"],
    "ornith": ["APEX-I-COMPACT", "APEX-I-MINI", "APEX-I-QUALITY"],
}
TUI_FREE_MODELS = {
    "inkling": ["UD-Q2_K_XL", "IQ3_S"],
    "lfm25": ["UD-Q3_K_XL"],
}
TUI_FAMILY_NOTES = {
    "qwen4": "Qwen4-35B-A3B; paid High-RAM; ~20 GB RAM floor",
    "qwen4-gsq": "qwen4 GSQ-RCO builds; paid High-RAM",
    "tiel": "Tiel Coder 35B-A3B; paid",
    "qwen36": "Qwen3.6-35B-A3B; paid; mature fallback",
    "inkling": "Inkling 2 Mini; Free-shaped default or paid",
    "lfm25": "LFM2.5-24B-A2B; Free-shaped or paid; LFM licence cap",
    "gemma4": "Gemma 4 26B-A4B; paid; KV must be int8/int8k",
    "ornith": "Ornith 1.5 35B-A3B; paid; APEX tiers",
}
# Concise model notes from MODELS.md (sizes/status shown in the picker).
TUI_MODEL_DETAILS = {
    ("qwen4", "UD-Q2_K_XL"): "27.7 GB · measured",
    ("qwen4", "UD-IQ2_XS"): "24.5 GB · measured",
    ("qwen4", "UD-Q3_K_XL"): "30.9 GB · measured",
    ("qwen4", "UD-IQ4_XS"): "32.0 GB · measured",
    ("qwen4", "UD-Q4_K_XL"): "36.2 GB · measured",
    ("qwen4", "UD-Q6_K_XL"): "52.2 GB · unmeasured",
    ("qwen4", "UD-Q8_K_XL"): "62.3 GB · unmeasured · may exceed RAM",
    ("qwen4-gsq", "IQ2_S"): "35.1 GB · unmeasured",
    ("qwen4-gsq", "Q2_K_XL"): "36.2 GB · unmeasured",
    ("qwen4-gsq", "IQ3_XXS"): "37.3 GB · unmeasured",
    ("qwen4-gsq", "IQ3_S"): "38.4 GB · unmeasured",
    ("tiel", "UD-IQ3_XXS"): "14 GB · measured",
    ("tiel", "UD-Q3_K_XL"): "~17.2 GB · unmeasured",
    ("tiel", "UD-Q4_K_XL"): "~22.7 GB · unmeasured",
    ("qwen36", "UD-IQ2_XS"): "~13 GB · unmeasured",
    ("qwen36", "UD-Q2_K_XL"): "~12.6 GB · unmeasured · tight on free T4",
    ("qwen36", "UD-Q3_K_XL"): "~17 GB · unmeasured",
    ("qwen36", "UD-Q4_K_XL"): "~23 GB · unmeasured",
    ("inkling", "UD-Q2_K_XL"): "9.7 GB · measured",
    ("inkling", "IQ3_S"): "12.0 GB · upstream-estimated",
    ("inkling", "UD-Q3_K_XL"): "14.2 GB · unmeasured",
    ("inkling", "UD-Q4_K_XL"): "18.2 GB · unmeasured",
    ("lfm25", "UD-Q4_K_XL"): "14.9 GB · unmeasured",
    ("lfm25", "UD-Q3_K_XL"): "10.9 GB · upstream-estimated",
    ("lfm25", "QAD-Q4_0"): "13.6 GB · unmeasured",
    ("lfm25", "UD-Q6_K_XL"): "21.9 GB · unmeasured",
    ("lfm25", "Q8_0"): "25.5 GB · unmeasured",
    ("gemma4", "UD-Q4_K_XL"): "~16 GB · unmeasured · KV caveat",
    ("ornith", "APEX-I-COMPACT"): "17.4 GB · unmeasured",
    ("ornith", "APEX-I-MINI"): "14.4 GB · unmeasured",
    ("ornith", "APEX-I-QUALITY"): "23.7 GB · unmeasured",
}
# VM memory/GPU fit used to validate Settings context selections. Paid plans
# assume the High-RAM (~50 GB) Pro VM; Free-shaped is the 12 GB T4 profile.
TUI_VM_FIT = {
    "free": {"ram_gb": 12, "gpu": "T4", "vram_gb": 15},
    "paid-t4": {"ram_gb": 50, "gpu": "T4", "vram_gb": 15},
    "paid-l4": {"ram_gb": 50, "gpu": "L4", "vram_gb": 24},
}
# (host RAM floor GB, MODELS.md recommended max context tokens, optional L4
# max context). Used for the recommended/unvalidated note; Settings blocks
# only when the weight+KV+overhead estimate overflows combined GPU+VM memory.
TUI_MODEL_FIT = {
    ("qwen4", "UD-Q2_K_XL"): (20, 65536),
    ("qwen4", "UD-IQ2_XS"): (16, 131072),
    ("qwen4", "UD-Q3_K_XL"): (24, 65536, 131072),
    ("qwen4", "UD-IQ4_XS"): (24, 65536),
    ("qwen4", "UD-Q4_K_XL"): (32, 65536),
    ("qwen4", "UD-Q6_K_XL"): (44, 65536),
    ("qwen4", "UD-Q8_K_XL"): (56, 32768),
    ("qwen4-gsq", "IQ2_S"): (16, 65536),
    ("qwen4-gsq", "Q2_K_XL"): (20, 65536),
    ("qwen4-gsq", "IQ3_XXS"): (24, 65536),
    ("qwen4-gsq", "IQ3_S"): (32, 65536),
    ("tiel", "UD-IQ3_XXS"): (18, 65536),
    ("tiel", "UD-Q3_K_XL"): (22, 65536),
    ("tiel", "UD-Q4_K_XL"): (26, 65536),
    ("qwen36", "UD-IQ2_XS"): (17, 65536),
    ("qwen36", "UD-Q2_K_XL"): (17, 65536),
    ("qwen36", "UD-Q3_K_XL"): (21, 65536),
    ("qwen36", "UD-Q4_K_XL"): (27, 65536),
    ("inkling", "UD-Q2_K_XL"): (12, 32768),
    ("inkling", "IQ3_S"): (12, 32768),
    ("inkling", "UD-Q3_K_XL"): (14, 32768),
    ("inkling", "UD-Q4_K_XL"): (16, 32768),
    ("lfm25", "UD-Q4_K_XL"): (20, 32768),
    ("lfm25", "UD-Q3_K_XL"): (12, 32768),
    ("lfm25", "QAD-Q4_0"): (18, 32768),
    ("lfm25", "UD-Q6_K_XL"): (27, 32768),
    ("lfm25", "Q8_0"): (31, 32768),
    ("gemma4", "UD-Q4_K_XL"): (20, 65536),
    ("ornith", "APEX-I-COMPACT"): (18, 65536),
    ("ornith", "APEX-I-MINI"): (15, 65536),
    ("ornith", "APEX-I-QUALITY"): (24, 65536),
}
# Approximate weight footprint (GB, from MODELS.md download sizes) and KV
# cache estimate used only to detect real GPU+VM memory overflow in Settings.
# Contexts above the MODELS.md validated/recommended max are allowed with an
# unvalidated warning when the estimate fits combined GPU+VM memory.
TUI_MODEL_WEIGHT_GB = {
    ("qwen4", "UD-Q2_K_XL"): 27.7,
    ("qwen4", "UD-IQ2_XS"): 24.5,
    ("qwen4", "UD-Q3_K_XL"): 30.9,
    ("qwen4", "UD-IQ4_XS"): 32.0,
    ("qwen4", "UD-Q4_K_XL"): 36.2,
    ("qwen4", "UD-Q6_K_XL"): 52.2,
    ("qwen4", "UD-Q8_K_XL"): 62.3,
    ("qwen4-gsq", "IQ2_S"): 35.1,
    ("qwen4-gsq", "Q2_K_XL"): 36.2,
    ("qwen4-gsq", "IQ3_XXS"): 37.3,
    ("qwen4-gsq", "IQ3_S"): 38.4,
    ("tiel", "UD-IQ3_XXS"): 14.0,
    ("tiel", "UD-Q3_K_XL"): 17.2,
    ("tiel", "UD-Q4_K_XL"): 22.7,
    ("qwen36", "UD-IQ2_XS"): 13.0,
    ("qwen36", "UD-Q2_K_XL"): 12.6,
    ("qwen36", "UD-Q3_K_XL"): 17.0,
    ("qwen36", "UD-Q4_K_XL"): 23.0,
    ("inkling", "UD-Q2_K_XL"): 9.7,
    ("inkling", "IQ3_S"): 12.0,
    ("inkling", "UD-Q3_K_XL"): 14.2,
    ("inkling", "UD-Q4_K_XL"): 18.2,
    ("lfm25", "UD-Q4_K_XL"): 14.9,
    ("lfm25", "UD-Q3_K_XL"): 10.9,
    ("lfm25", "QAD-Q4_0"): 13.6,
    ("lfm25", "UD-Q6_K_XL"): 21.9,
    ("lfm25", "Q8_0"): 25.5,
    ("gemma4", "UD-Q4_K_XL"): 16.0,
    ("ornith", "APEX-I-COMPACT"): 17.4,
    ("ornith", "APEX-I-MINI"): 14.4,
    ("ornith", "APEX-I-QUALITY"): 23.7,
}
TUI_FAMILY_KV_MIB_PER_1K = {
    "qwen4": 64.0,
    "qwen4-gsq": 64.0,
    "tiel": 64.0,
    "qwen36": 64.0,
    "ornith": 64.0,
    "gemma4": 64.0,
    "inkling": 64.0,
    "lfm25": 48.0,
}
TUI_MEMORY_OVERHEAD_GB = 2.0
TUI_MIN_CONTEXT = 1024
OOM_RECOVERY_HINT = (
    "OOM recovery: if the Colab VM runs out of memory (engine killed, /health "
    "times out, or SSH stops responding), stop and verify billing with "
    "`colabctl down` (use `colabctl down --all` if teardown cannot be "
    "verified), check `colabctl logs`, then reopen Settings after the session "
    "is stopped and lower Context or choose a smaller model/quantization; "
    "each Start is a fresh VM."
)
TUI_BUDGET_SOFT_WARN_RATIO = 0.8
# Uncensored / abliterated overlay catalog from MODELS.md. Each entry names
# its closest compatible base family/model; free=True entries also work on the
# Free-shaped profile using free_family/free_model when provided.
TUI_OVERLAY_GROUPS = {
    "qwen4": {
        "title": "qwen4 / qwen4-gsq — paid High-RAM T4/L4",
        "entries": [
            {
                "repo": "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF",
                "variant": "IQ2_S", "family": "qwen4-gsq",
                "model": "IQ2_S", "context": 65536, "free": False,
                "note": "GSQ-RCO shard 1; RAM floor ~16 GB; unmeasured",
            },
            {
                "repo": "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF",
                "variant": "unsloth/UD-Q2_K_XL", "family": "qwen4",
                "model": "UD-Q2_K_XL", "context": 65536, "free": False,
                "note": "Unsloth Dynamic; keeps base PLE shard; unmeasured",
            },
        ],
    },
    "inkling": {
        "title": "inkling — Free-shaped T4 or paid",
        "entries": [
            {
                "repo": "SC117/Inkling-2-Mini-abliterated-FIT-GGUF",
                "variant": "FIT-BALANCED-9G-IQ2_XXS", "family": "inkling",
                "model": "UD-Q2_K_XL", "context": 32768, "free": True,
                "note": "Closest size to Free default; unmeasured; larger files paid T4",
            },
            {
                "repo": "jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF",
                "variant": "Q2_K_XL", "family": "inkling",
                "model": "UD-Q2_K_XL", "context": 32768, "free": True,
                "note": "GSQ-RCO quant; Free T4 candidate; unmeasured",
            },
            {
                "repo": "huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF",
                "variant": "UD-Q2_K_XL", "family": "inkling",
                "model": "UD-Q2_K_XL", "context": 32768, "free": True,
                "note": "Same quant name as Free default; unmeasured",
            },
            {
                "repo": "orcarouter/Inkling-2-Mini-abliterated-GGUF",
                "variant": "Mix-12G", "family": "inkling",
                "model": "UD-Q2_K_XL", "context": 32768, "free": True,
                "note": "Mix-12G; Free T4 fit unmeasured",
            },
        ],
    },
    "lfm25": {
        "title": "lfm25 — Free-shaped T4 or paid",
        "entries": [
            {
                "repo": "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF",
                "variant": "Q4_K_M", "family": "lfm25",
                "model": "UD-Q4_K_XL", "free_model": "UD-Q3_K_XL",
                "context": 32768, "free": True,
                "note": "Q4_K_M; Free T4 fit unmeasured",
            },
            {
                "repo": "OS-Software/LFM2.5-24B-A2B-Uncensored-Heretic-GGUF",
                "variant": "QAD-Q2_K_L", "family": "lfm25",
                "model": "UD-Q4_K_XL", "free_model": "UD-Q3_K_XL",
                "context": 32768, "free": True,
                "note": "QAD-Q2_K_L smaller than Free base; unmeasured",
            },
            {
                "repo": "mradermacher/LFM2.5-24B-A2B-uncensored-GGUF",
                "variant": "Q3_K_M", "family": "lfm25",
                "model": "UD-Q4_K_XL", "free_model": "UD-Q3_K_XL",
                "context": 32768, "free": True,
                "note": "Q3_K_M uncensored quant; unmeasured",
            },
        ],
    },
    "qwen36": {
        "title": "qwen36 — paid T4/L4",
        "entries": [
            {
                "repo": "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
                "variant": "IQ2_M", "family": "qwen36",
                "model": "UD-Q2_K_XL", "context": 65536, "free": False,
                "note": "IQ2_M; paid T4; unmeasured",
            },
            {
                "repo": "llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF",
                "variant": "Q4_K_M", "family": "qwen36",
                "model": "UD-Q2_K_XL", "context": 65536, "free": False,
                "note": "Native MTP preserved; unmeasured",
            },
            {
                "repo": "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF",
                "variant": "Q2_K", "family": "qwen36",
                "model": "UD-Q2_K_XL", "context": 65536, "free": False,
                "note": "Abliterated with MTP; unmeasured",
            },
            {
                "repo": "SC117/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-APEX-GGUF",
                "variant": "APEX-I-MINI", "family": "qwen36",
                "model": "UD-Q2_K_XL", "context": 65536, "free": False,
                "note": "APEX quant with native MTP; unmeasured",
            },
        ],
    },
    "ornith": {
        "title": "ornith — paid T4/L4",
        "entries": [
            {
                "repo": "gbuzhf/Ornith-1.5-35B-A3B-Abliterated-MTP-UD-APEX-GGUF",
                "variant": "MTPv2-APEX-I-Mini", "family": "ornith",
                "model": "APEX-I-MINI", "context": 65536, "free": False,
                "note": "MTP-preserving abliterated; unmeasured",
            },
            {
                "repo": "PocketAiHub/Ornith-1.5-35B-A3B-Abliterated-GGUF",
                "variant": "Q4_K_M", "family": "ornith",
                "model": "APEX-I-COMPACT", "context": 65536, "free": False,
                "note": "Q4_K_M; draft/MTP support unverified",
            },
            {
                "repo": "mradermacher/Ornith-1.5-35B-A3B-abliterated-GGUF",
                "variant": "Q4_K_M", "family": "ornith",
                "model": "APEX-I-COMPACT", "context": 65536, "free": False,
                "note": "Q4_K_M; unmeasured",
            },
        ],
    },
    "gemma4": {
        "title": "gemma4 — paid T4/L4 (KV int8 caveat)",
        "entries": [
            {
                "repo": "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
                "variant": "QAT-Uncensored", "family": "gemma4",
                "model": "UD-Q4_K_XL", "context": 65536, "free": False,
                "note": "Needs POLY_KV=int8/int8k; unmeasured",
            },
            {
                "repo": "HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced",
                "variant": "Q4_K_M", "family": "gemma4",
                "model": "UD-Q4_K_XL", "context": 65536, "free": False,
                "note": "Needs POLY_KV=int8/int8k; unmeasured",
            },
        ],
    },
}
TUI_CONTEXT_PRESETS = [
    (32768, "32K (32,768 tokens)"),
    (65536, "64K (65,536 tokens)"),
    (131072, "128K (131,072 tokens)"),
    (262144, "256K (262,144 tokens)"),
]
TUI_BUDGET_PRESETS = [
    ("light", 5, 10, "Light — 5 CU soft / 10 CU hard per session"),
    ("standard", 20, 40, "Standard — 20 CU soft / 40 CU hard per session"),
]
TUI_CAPS_PRESETS = [
    ("short", 15, 60, "Short — idle 15m / wall 1h"),
    ("standard", 30, 180, "Standard — idle 30m / wall 3h"),
    ("long", 60, 240, "Long — idle 1h / wall 4h"),
    ("no_idle", 0, 240, "No idle stop — wall 4h only (paid cost warning)"),
]


def _tui_int(value, default: int) -> int:
    try:
        text = str(value).strip()
        return int(text) if text else int(default)
    except (TypeError, ValueError):
        try:
            return int(float(str(value).strip()))
        except (TypeError, ValueError):
            return int(default)


def _tui_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _tui_context_label(context: int) -> str:
    if int(context) % 1024 == 0:
        return f"{int(context) // 1024}K ({int(context)})"
    return str(int(context))


def _tui_model_fit(family: str, model: str, plan_key: str):
    data = TUI_MODEL_FIT.get((family, model))
    if not data:
        return None
    ram_gb, max_ctx = data[0], data[1]
    if plan_key == "paid-l4" and len(data) > 2:
        max_ctx = data[2]
    if plan_key == "free":
        max_ctx = min(max_ctx, 32768)
    return ram_gb, max_ctx


def _tui_memory_estimate(draft: dict, context: int) -> dict:
    plan_key = draft.get("plan", "paid-t4")
    family = str(draft.get("family") or "?")
    model = str(draft.get("model") or "?")
    vm = TUI_VM_FIT.get(plan_key, TUI_VM_FIT["paid-t4"])
    plan_label = TUI_PLANS.get(plan_key, {}).get("label", plan_key)
    try:
        ctx_num = int(context)
    except (TypeError, ValueError):
        ctx_num = 0
    weight_gb = TUI_MODEL_WEIGHT_GB.get((family, model))
    if weight_gb is None:
        weight_gb = 0.0
    kv_rate = TUI_FAMILY_KV_MIB_PER_1K.get(family, 64.0)
    kv_gb = (ctx_num / 1024.0) * kv_rate / 1024.0
    overhead_gb = TUI_MEMORY_OVERHEAD_GB
    required_gb = weight_gb + kv_gb + overhead_gb
    available_gb = float(vm["ram_gb"]) + float(vm["vram_gb"])
    fit = _tui_model_fit(family, model, plan_key)
    recommended_max = fit[1] if fit is not None else (
        32768 if plan_key == "free" else 65536)
    return {
        "plan_key": plan_key,
        "plan_label": plan_label,
        "family": family,
        "model": model,
        "vm": vm,
        "context": ctx_num,
        "weight_gb": weight_gb,
        "kv_rate": kv_rate,
        "kv_gb": kv_gb,
        "overhead_gb": overhead_gb,
        "required_gb": required_gb,
        "available_gb": available_gb,
        "recommended_max": recommended_max,
        "known": (family, model) in TUI_MODEL_WEIGHT_GB,
    }


def _tui_context_fit_problem(draft: dict, context: int) -> "str | None":
    try:
        int(context)
    except (TypeError, ValueError):
        return "context must be an integer token count"
    est = _tui_memory_estimate(draft, context)
    if est["weight_gb"] and est["required_gb"] > est["available_gb"] + 1e-9:
        vm = est["vm"]
        return (
            f"estimated memory ~{est['required_gb']:.1f} GB (weights "
            f"~{est['weight_gb']:.1f} GB + KV ~{est['kv_gb']:.1f} GB @ "
            f"{_tui_context_label(est['context'])} + "
            f"{est['overhead_gb']:.1f} GB overhead) exceeds "
            f"{est['plan_label']} combined GPU VRAM + VM RAM "
            f"~{est['available_gb']:.0f} GB ({vm['ram_gb']} GB RAM + "
            f"{vm['gpu']} {vm['vram_gb']} GiB VRAM); choose a smaller context "
            "or model/GPU")
    return None


def _tui_context_unvalidated(draft: dict, context: int) -> "str | None":
    if _tui_context_fit_problem(draft, context):
        return None
    est = _tui_memory_estimate(draft, context)
    if est["context"] > est["recommended_max"]:
        return (
            f"context {_tui_context_label(est['context'])} exceeds "
            f"MODELS.md validated/recommended "
            f"{_tui_context_label(est['recommended_max'])} for "
            f"{est['family']}/{est['model']} on {est['plan_label']}; it fits "
            "estimated combined GPU+VM memory but is unmeasured")
    return None


def _tui_fit_summary(draft: dict) -> str:
    est = _tui_memory_estimate(draft, draft.get("context", 0))
    vm = est["vm"]
    base = (
        f"{est['family']}/{est['model']}: ~{est['weight_gb']:.1f} GB weights + "
        f"KV ~{est['kv_gb']:.1f} GB @ "
        f"{_tui_context_label(est['context'])} + {est['overhead_gb']:.1f} GB "
        f"overhead = ~{est['required_gb']:.1f} GB of ~{est['available_gb']:.0f} "
        f"GB combined ({est['plan_label']}: {vm['ram_gb']} GB RAM + "
        f"{vm['gpu']} {vm['vram_gb']} GiB VRAM); MODELS.md recommended max "
        f"{_tui_context_label(est['recommended_max'])}")
    if est["weight_gb"] and est["required_gb"] > est["available_gb"] + 1e-9:
        base += " — exceeds combined memory"
    return base


def _tui_vram_warning_for(draft: dict, context=None) -> "str | None":
    """Warn when model weights exceed GPU VRAM but may fit combined memory."""
    try:
        ctx = int(draft.get("context", 0) if context is None else context)
    except (TypeError, ValueError):
        ctx = 0
    est = _tui_memory_estimate(draft, ctx)
    weight = float(est["weight_gb"] or 0.0)
    vram = float(est["vm"]["vram_gb"])
    if weight > vram + 1e-9:
        return (
            f"model {est['family']}/{est['model']} (~{weight:.1f} GB) is larger "
            f"than GPU VRAM {vram:.0f} GiB on {est['plan_label']}; allowed only "
            f"if combined GPU+VM memory fits (~{est['available_gb']:.0f} GB) — "
            "expect slower generation and possible instability or VM OOM; if "
            "the VM OOMs, stop with `colabctl down`, then lower Context or "
            "choose a smaller model")
    return None


def _tui_model_min_fit_problem(draft: dict, family: str, model: str) -> "str | None":
    probe = dict(draft)
    probe["family"] = family
    probe["model"] = model
    est = _tui_memory_estimate(probe, TUI_MIN_CONTEXT)
    if est["weight_gb"] and est["required_gb"] > est["available_gb"] + 1e-9:
        vm = est["vm"]
        return (
            f"estimated minimum memory for {family}/{model} "
            f"~{est['required_gb']:.1f} GB (weights ~{est['weight_gb']:.1f} GB "
            f"+ KV ~{est['kv_gb']:.2f} GB @ 1K + {est['overhead_gb']:.1f} GB "
            f"overhead) exceeds {est['plan_label']} combined GPU VRAM + VM RAM "
            f"~{est['available_gb']:.0f} GB ({vm['ram_gb']} GB RAM + "
            f"{vm['gpu']} {vm['vram_gb']} GiB VRAM); choose a smaller "
            "model/quantization or larger-memory plan")
    return None


def _tui_model_fit_badge(draft: dict, family: str, model: str) -> str:
    if _tui_model_min_fit_problem(draft, family, model):
        return " [does not fit]"
    ctx = _tui_default_context(family, model, draft.get("gpu", "T4"))
    probe = dict(draft)
    probe["family"] = family
    probe["model"] = model
    probe["context"] = ctx
    if _tui_context_fit_problem(probe, ctx):
        if _tui_vram_warning_for(probe, ctx):
            return " [lower ctx; >VRAM risk]"
        return " [lower ctx]"
    if _tui_vram_warning_for(probe, ctx):
        return " [>VRAM risk]"
    return ""


def _tui_bool(value, default: bool = False) -> bool:
    if value is None or value == "":
        return bool(default)
    if isinstance(value, bool):
        return value
    low = str(value).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return bool(default)


_TUI_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-z]+)")
_TUI_DURATION_FULL_RE = re.compile(r"(?:\s*\d+(?:\.\d+)?\s*[A-Za-z]+\s*)+")
_TUI_DURATION_UNIT_SECONDS = {
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
}


def _tui_parse_minutes(value) -> int:
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if not text or not _TUI_DURATION_FULL_RE.fullmatch(text):
        raise ValueError("expected minutes or a duration like 1h, 90m or 1h30m")
    total_seconds = 0.0
    for number, suffix in _TUI_DURATION_PART_RE.findall(text):
        factor = _TUI_DURATION_UNIT_SECONDS.get(suffix.lower())
        if factor is None:
            raise ValueError(f"unknown duration unit: {suffix!r}")
        total_seconds += float(number) * factor
    total_minutes = total_seconds / 60.0
    if abs(total_minutes - round(total_minutes)) > 1e-9:
        raise ValueError("duration must be a whole number of minutes")
    return int(round(total_minutes))


def _tui_parse_caps_input(text) -> tuple:
    raw = str(text).strip()
    if not raw:
        raise ValueError("enter both idle and wall caps")
    normalized = re.sub(r"[=:,/;]+", " ", raw.lower())
    tokens = normalized.split()
    idle_keys = {"idle", "idle_min", "idlemin", "id"}
    wall_keys = {"wall", "wall_min", "wallmin", "max", "max_session",
                 "max_session_min", "maxsession", "maxsessionmin"}
    idle_raw = wall_raw = None
    if len(tokens) == 2 and tokens[0] not in idle_keys | wall_keys \
            and tokens[1] not in idle_keys | wall_keys:
        idle_raw, wall_raw = tokens
    elif len(tokens) == 4:
        pairs = [(tokens[0], tokens[1]), (tokens[2], tokens[3])]
        for key, val in pairs:
            if key in idle_keys and idle_raw is None:
                idle_raw = val
            elif key in wall_keys and wall_raw is None:
                wall_raw = val
            else:
                raise ValueError("use idle=<duration> wall=<duration> or two durations")
    else:
        raise ValueError("enter idle and wall caps like idle=45m wall=3h or 45m 3h")
    if idle_raw is None or wall_raw is None:
        raise ValueError("provide both idle and wall caps")
    try:
        idle = _tui_parse_minutes(idle_raw)
        wall = _tui_parse_minutes(wall_raw)
    except ValueError as exc:
        raise ValueError(str(exc))
    if not 0 <= idle <= 10080:
        raise ValueError("idle cap must be 0-10080 minutes (7 days); 0 disables idle stop")
    if not 1 <= wall <= 10080:
        raise ValueError("wall cap must be 1-10080 minutes (7 days)")
    if idle > 0 and idle > wall:
        raise ValueError("idle cap must not exceed wall cap when idle stop is enabled")
    return idle, wall


def _tui_parse_context_input(text) -> int:
    raw = str(text).strip().lower().replace(",", "")
    match = re.fullmatch(r"(\d+)\s*([km])", raw)
    if match:
        value = int(match.group(1)) * (1024 if match.group(2) == "k"
                                       else 1024 * 1024)
    elif re.fullmatch(r"\d+", raw):
        value = int(raw)
    else:
        raise ValueError("enter a token count like 98304, 96K or 1M")
    if not 1024 <= value <= 1048576:
        raise ValueError("context must be 1024-1048576 tokens")
    return value


def _tui_parse_budget_input(text) -> tuple:
    raw = str(text).strip()
    if not raw:
        raise ValueError("enter both soft and hard CU budget values")
    tokens = re.sub(r"[=:,/;]+", " ", raw.lower()).split()
    soft_keys = {"soft", "cu_budget_soft", "soft_budget"}
    hard_keys = {"hard", "cu_budget_hard", "hard_budget"}
    soft_raw = hard_raw = None
    if len(tokens) == 2 and tokens[0] not in soft_keys | hard_keys \
            and tokens[1] not in soft_keys | hard_keys:
        soft_raw, hard_raw = tokens
    elif len(tokens) == 4:
        for key, val in ((tokens[0], tokens[1]), (tokens[2], tokens[3])):
            if key in soft_keys and soft_raw is None:
                soft_raw = val
            elif key in hard_keys and hard_raw is None:
                hard_raw = val
            else:
                raise ValueError("use soft=<cu> hard=<cu> or two integers")
    else:
        raise ValueError("enter soft and hard CU budget like soft=15 hard=30 or 15 30")
    if soft_raw is None or hard_raw is None:
        raise ValueError("provide both soft and hard CU budget values")
    if not re.fullmatch(r"\d+", soft_raw) or not re.fullmatch(r"\d+", hard_raw):
        raise ValueError("soft and hard CU budget must be whole numbers")
    soft, hard = int(soft_raw), int(hard_raw)
    if soft < 0 or hard < 1:
        raise ValueError("soft must be >= 0 and hard must be >= 1")
    if soft > hard:
        raise ValueError("soft CU budget must not exceed hard CU budget")
    return soft, hard


def _tui_parse_session_input(text) -> str:
    value = str(text).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise ValueError(
            "session name must start with a letter/digit and use letters, "
            "digits, '.', '_' or '-' (max 64 characters)")
    return value


def _tui_parse_overlay_input(text) -> tuple:
    parts = str(text).strip().split()
    if not 1 <= len(parts) <= 3:
        raise ValueError("enter owner/repo [variant] [sha256]")
    repo, variant, sha = parts[0], "", ""
    if len(parts) >= 2:
        variant = parts[1]
    if len(parts) == 3:
        sha = parts[2]
    if (len(repo) > 200 or ".." in repo or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}",
            repo)):
        raise ValueError("repo must be a Hugging Face id like owner/repo")
    if variant and (len(variant) > 200 or ".." in variant or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._/+-]*", variant)):
        raise ValueError("variant must be a safe path prefix or filename selector")
    if sha and not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise ValueError("sha256 must be 64 hex characters or omitted")
    return repo, variant, sha.lower()


def _tui_default_context(family: str, model: str, gpu: str) -> int:
    if family in ("inkling", "lfm25"):
        return 32768
    if family == "qwen4":
        if model == "UD-IQ2_XS":
            return 131072
        if model == "UD-Q8_K_XL":
            return 32768
        if model == "UD-Q3_K_XL" and str(gpu).upper() == "L4":
            return 131072
        return 65536
    return 65536

# Fixed-argv thin-client allowlist. No arbitrary args, shell, URLs or paths.
CLI_ARGS_ALLOWLIST = (
    ("config", "--json"),
    ("auth", "--json"),
    ("auth", "--verify"),
    ("status", "--json"),
    ("cost", "--json"),
    ("start", "--json-events"),
    ("start", "--json-events", "--yes"),
    ("stop", "--json"),
    ("down", "--all", "--json"),
    ("config", "apply", "--json"),
)

_LOOPBACK_ENDPOINT_RE = re.compile(r"^http://127\.0\.0\.1:(\d{1,5})/v1$")


def validate_cli_args(args) -> tuple:
    """Validate a fixed-argv thin-client command; raise ValueError otherwise."""
    if not isinstance(args, (list, tuple)):
        raise ValueError("CLI args must be a list")
    values = tuple(str(a) for a in args)
    if values not in CLI_ARGS_ALLOWLIST:
        raise ValueError("CLI command is not in the fixed allowlist")
    return values


# ───────────────────────────────────────────────────────────────────────────
# untrusted text sanitizer
# ───────────────────────────────────────────────────────────────────────────

def _is_c1(ch: str) -> bool:
    return len(ch) == 1 and 0x80 <= ord(ch) <= 0x9F


def _is_unsafe_unicode(ch: str) -> bool:
    cp = ord(ch)
    if cp in (0x2028, 0x2029):
        return False  # handled as newline by caller
    if cp == 0x061C or 0x200E <= cp <= 0x200F or 0x202A <= cp <= 0x202E \
            or 0x2066 <= cp <= 0x2069:
        return True
    if 0xE0001 <= cp <= 0xE007F:  # Unicode tag characters
        return True
    try:
        cat = unicodedata.category(ch)
    except (TypeError, ValueError):
        return True
    return cat in ("Cf", "Cs", "Co", "Cc")


class TextSanitizer:
    """Streaming sanitizer for untrusted model/log/status text.

    Strips 7-bit and 8-bit ANSI/OSC/DCS/APC/PM/SOS sequences (including
    unterminated ones), C0/C1 controls, CR rewrites and Unicode bidi/format
    controls; replaces invalid UTF-8 safely. Output is bounded per line and
    overall. Escape state is retained across chunks and dropped on flush.
    """

    def __init__(self, max_chars: int = MAX_UNTRUSTED_CHARS,
                 max_line_chars: int = MAX_UNTRUSTED_LINE,
                 decode_bytes: bool = True):
        self.max_chars = int(max_chars)
        self.max_line_chars = int(max_line_chars)
        self.state = "normal"
        self.out_chars = 0
        self.line_chars = 0
        self._decoder = (codecs.getincrementaldecoder("utf-8")(errors="replace")
                         if decode_bytes else None)
        self._line_truncated = False

    def _append(self, out: list, ch: str) -> bool:
        if self.out_chars >= self.max_chars:
            return False
        if ch == "\n":
            out.append(ch)
            self.out_chars += 1
            self.line_chars = 0
            self._line_truncated = False
            return True
        if self.line_chars >= self.max_line_chars:
            if not self._line_truncated and self.line_chars < self.max_line_chars:
                out.append("\u2026")
                self.line_chars += 1
                self.out_chars += 1
                self._line_truncated = True
            return False
        out.append(ch)
        self.out_chars += 1
        self.line_chars += 1
        return True

    def _emit_normal(self, out: list, ch: str) -> None:
        if ch == "\r":
            self._append(out, "\n")
            return
        if ch == "\n":
            self._append(out, "\n")
            return
        if ch == "\t":
            self._append(out, " ")
            return
        if ch == "\x1b":
            self.state = "esc"
            return
        if _is_c1(ch):
            cp = ord(ch)
            if cp == 0x9B:
                self.state = "csi"
            elif cp == 0x9D:
                self.state = "osc"
            elif cp in (0x90, 0x98, 0x9E, 0x9F):
                self.state = "string"
            return
        cp = ord(ch)
        if cp < 0x20 or cp == 0x7F:
            return
        if cp in (0x2028, 0x2029):
            self._append(out, "\n")
            return
        if _is_unsafe_unicode(ch):
            return
        self._append(out, ch)

    def feed(self, data) -> str:
        if isinstance(data, bytes):
            if self._decoder is not None:
                text = self._decoder.decode(data, final=False)
            else:
                text = data.decode("utf-8", errors="replace")
        else:
            text = data if isinstance(data, str) else str(data)
        out: list = []
        for ch in text:
            state = self.state
            if state == "normal":
                self._emit_normal(out, ch)
            elif state == "esc":
                if ch == "[":
                    self.state = "csi"
                elif ch == "]":
                    self.state = "osc"
                elif ch in ("P", "X", "^", "_"):
                    self.state = "string"
                elif ch in "()*+-./#":
                    self.state = "charset"
                elif ch == "\x1b":
                    self.state = "esc"
                else:
                    self.state = "normal"
            elif state == "csi":
                if ch == "\x1b":
                    self.state = "esc"
                elif ch == "\n":
                    self.state = "normal"
                    self._append(out, "\n")
                elif 0x40 <= ord(ch) <= 0x7E or ch == "\x9c":
                    self.state = "normal"
            elif state == "osc":
                if ch in ("\x07", "\x9c"):
                    self.state = "normal"
                elif ch == "\x1b":
                    self.state = "osc_esc"
            elif state == "osc_esc":
                if ch == "\\":
                    self.state = "normal"
                elif ch == "\x1b":
                    self.state = "osc_esc"
                else:
                    self.state = "osc"
            elif state == "string":
                if ch == "\x9c":
                    self.state = "normal"
                elif ch == "\x1b":
                    self.state = "string_esc"
            elif state == "string_esc":
                if ch == "\\":
                    self.state = "normal"
                elif ch == "\x1b":
                    self.state = "string_esc"
                else:
                    self.state = "string"
            elif state == "charset":
                self.state = "normal"
            else:
                self.state = "normal"
        return "".join(out)

    def finish(self) -> str:
        tail = self._decoder.decode(b"", final=True) if self._decoder is not None else ""
        self.state = "normal"
        if not tail:
            return ""
        remaining = self.max_chars - self.out_chars
        if remaining <= 0:
            return ""
        return TextSanitizer(remaining, self.max_line_chars,
                             decode_bytes=False).feed(tail)


def sanitize_untrusted(value, max_chars: int = MAX_UNTRUSTED_CHARS,
                       max_line_chars: int = MAX_UNTRUSTED_LINE) -> str:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    else:
        text = str(value)
    san = TextSanitizer(max_chars=max_chars, max_line_chars=max_line_chars)
    return san.feed(text) + san.finish()


# ───────────────────────────────────────────────────────────────────────────
# endpoint / OSC 52 helpers
# ───────────────────────────────────────────────────────────────────────────

def validate_loopback_endpoint(url, expected_port=None):
    """Accept only http://127.0.0.1:<port>/v1 (literal loopback, /v1)."""
    if not isinstance(url, str):
        return None
    m = _LOOPBACK_ENDPOINT_RE.fullmatch(url.strip())
    if not m:
        return None
    try:
        port = int(m.group(1))
    except (TypeError, ValueError):
        return None
    if port < 1 or port > 65535:
        return None
    if expected_port is not None:
        try:
            if int(expected_port) != port:
                return None
        except (TypeError, ValueError):
            return None
    return f"http://127.0.0.1:{port}/v1"


def endpoint_from_config(config_doc) -> "str | None":
    if not isinstance(config_doc, dict):
        return None
    settings = config_doc.get("settings")
    if not isinstance(settings, dict):
        return None
    raw_port = settings.get("TUNNEL_PORT")
    try:
        port = int(str(raw_port).strip())
    except (TypeError, ValueError):
        return None
    return validate_loopback_endpoint(f"http://127.0.0.1:{port}/v1", port)


def terminal_supports_osc52(env=None) -> bool:
    """Capability gate: opt-in env plus a known, non-dumb TERM."""
    env = os.environ if env is None else env
    opt_in = str(env.get("COLABCTL_OSC52", "")).strip().lower()
    if opt_in not in ("1", "true", "yes", "on"):
        return False
    term = str(env.get("TERM", "")).strip().lower()
    if not term or term in ("dumb", "unknown"):
        return False
    return True


def terminal_supports_bell(env=None) -> bool:
    """Capability gate: bell/chime is opt-in and only for ANSI terminals."""
    env = os.environ if env is None else env
    opt_in = str(env.get("COLABCTL_BELL", "")).strip().lower()
    if opt_in not in ("1", "true", "yes", "on"):
        return False
    term = str(env.get("TERM", "")).strip().lower()
    if not term or term in ("dumb", "unknown"):
        return False
    return True


def osc52_sequence(endpoint, env=None):
    """Return an OSC 52 sequence ONLY for an explicit validated loopback URL."""
    validated = validate_loopback_endpoint(endpoint)
    if validated is None or not terminal_supports_osc52(env):
        return None
    encoded = base64.b64encode(validated.encode("utf-8")).decode("ascii")
    return f"\x1b]52;c;{encoded}\x07"


# ───────────────────────────────────────────────────────────────────────────
# terminal abstraction
# ───────────────────────────────────────────────────────────────────────────

class Terminal:
    """Thin, testable terminal wrapper. All blocking avoided in the UI loop."""

    def __init__(self, stdin=None, stdout=None, env=None):
        self.stdin = sys.stdin if stdin is None else stdin
        self.stdout = sys.stdout if stdout is None else stdout
        self.env = dict(os.environ if env is None else env)
        self._in_fd = None
        try:
            self._in_fd = self.stdin.fileno()
        except Exception:
            self._in_fd = None
        self.is_tty = bool(
            hasattr(self.stdin, "isatty") and self.stdin.isatty() and
            hasattr(self.stdout, "isatty") and self.stdout.isatty())
        term = str(self.env.get("TERM", "")).strip().lower()
        self.ansi = bool(self.is_tty and term not in ("", "dumb", "unknown"))
        self._saved_attrs = None
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def enter(self) -> None:
        if not (self.is_tty and self.ansi and self._in_fd is not None):
            return
        try:
            self._saved_attrs = termios.tcgetattr(self._in_fd)
            # cbreak: no echo/canonical line buffering, but keep OPOST+ONLCR
            # output processing so '\n' moves to column 0. Raw mode disables
            # OPOST and makes every screen line stair-step/garbled.
            tty.setcbreak(self._in_fd)
        except (OSError, termios.error, ValueError):
            self._saved_attrs = None

    def leave(self) -> None:
        if self._saved_attrs is not None and self._in_fd is not None:
            try:
                termios.tcsetattr(self._in_fd, termios.TCSADRAIN, self._saved_attrs)
            except (OSError, termios.error, ValueError):
                pass
            self._saved_attrs = None
            self.write("\x1b[0m")

    def size(self) -> tuple:
        cols, rows = 80, 24
        try:
            sz = os.get_terminal_size()
            cols, rows = int(sz.columns), int(sz.lines)
        except OSError:
            try:
                cols = int(str(self.env.get("COLUMNS", "")).strip() or 80)
                rows = int(str(self.env.get("LINES", "")).strip() or 24)
            except (TypeError, ValueError):
                pass
        return max(20, cols), max(5, rows)

    def read_chunk(self, timeout: float):
        """Return decoded text, '' on timeout, or None on EOF."""
        if self._in_fd is None:
            return None
        try:
            ready, _, _ = select.select([self._in_fd], [], [], max(0.0, float(timeout)))
        except (OSError, ValueError, select.error):
            return ""
        if not ready:
            return ""
        try:
            data = os.read(self._in_fd, 4096)
        except BlockingIOError:
            return ""
        except OSError:
            return None
        if not data:
            tail = self._decoder.decode(b"", final=True)
            return None if not tail else tail
        return self._decoder.decode(data, final=False)

    def write(self, text: str) -> None:
        try:
            self.stdout.write(text)
            self.stdout.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass


# ───────────────────────────────────────────────────────────────────────────
# bounded event queue / command runner
# ───────────────────────────────────────────────────────────────────────────

class EventQueue:
    """Bounded queue from workers to the single UI thread; never blocks."""

    def __init__(self, maxsize: int = EVENT_QUEUE_SIZE):
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(maxsize)))

    def put(self, event: dict) -> None:
        try:
            self._q.put_nowait(event)
            return
        except queue.Full:
            pass
        try:
            self._q.get_nowait()
        except queue.Empty:
            return
        try:
            self._q.put_nowait(event)
        except queue.Full:
            pass

    def drain(self, limit: "int | None" = None) -> list:
        items = []
        while limit is None or len(items) < limit:
            try:
                items.append(self._q.get_nowait())
            except queue.Empty:
                break
        return items

    def qsize(self) -> int:
        return self._q.qsize()


class CommandError(Exception):
    def __init__(self, message: str, code: str = "COMMAND_FAILED"):
        super().__init__(message)
        self.code = code


def _kill_process_group(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=0.5)
        return
    except Exception:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=0.5)
    except Exception:
        pass


class SubprocessRunner:
    """Fixed-argv thin CLI runner: captured stdout/stderr, bounded, cancellable."""

    def __init__(self, cli_path, env=None, python_executable=None):
        self.cli_path = Path(cli_path)
        self.env = dict(os.environ if env is None else env)
        self.python = python_executable or sys.executable

    def _argv(self, args) -> list:
        values = validate_cli_args(args)
        return [self.python, "-B", str(self.cli_path), *values]

    def _spawn(self, args, input_text=None) -> subprocess.Popen:
        argv = self._argv(args)
        env = dict(self.env)
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        return subprocess.Popen(
            argv,
            stdin=(subprocess.PIPE if input_text is not None
                   else subprocess.DEVNULL),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, cwd=str(self.cli_path.parent),
            start_new_session=True, close_fds=True, bufsize=0)

    def _capture(self, args, timeout: float, cancel_event=None,
                 max_stdout: int = MAX_JSON_STDOUT_BYTES,
                 max_stderr: int = MAX_JSON_STDERR_BYTES,
                 input_text=None) -> tuple:
        try:
            proc = self._spawn(args, input_text=input_text)
        except FileNotFoundError:
            raise CommandError("colabctl executable not found", "NO_CLI")
        except OSError as exc:
            raise CommandError(f"could not start colabctl ({type(exc).__name__})")
        if input_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(str(input_text).encode("utf-8"))
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        selector = selectors.DefaultSelector()
        out_parts: list = []
        err_parts: list = []
        out_len = err_len = 0
        out_eof = err_eof = False
        deadline = time.monotonic() + float(timeout)
        cancelled = False
        timed_out = False
        try:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_READ)
            while not (out_eof and err_eof):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                for key, _mask in selector.select(min(0.1, remaining)):
                    stream = key.fileobj
                    try:
                        chunk = os.read(stream.fileno(), 8192)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        try:
                            selector.unregister(stream)
                        except Exception:
                            pass
                        if stream is proc.stdout:
                            out_eof = True
                        else:
                            err_eof = True
                        continue
                    if stream is proc.stdout:
                        if out_len < max_stdout:
                            keep = chunk[:max_stdout - out_len]
                            out_parts.append(keep)
                            out_len += len(keep)
                    elif err_len < max_stderr:
                        keep = chunk[:max_stderr - err_len]
                        err_parts.append(keep)
                        err_len += len(keep)
                if proc.poll() is not None:
                    for stream in (proc.stdout, proc.stderr):
                        if stream is None:
                            continue
                        try:
                            while True:
                                chunk = os.read(stream.fileno(), 8192)
                                if not chunk:
                                    break
                                if stream is proc.stdout and out_len < max_stdout:
                                    keep = chunk[:max_stdout - out_len]
                                    out_parts.append(keep)
                                    out_len += len(keep)
                                elif stream is proc.stderr and err_len < max_stderr:
                                    keep = chunk[:max_stderr - err_len]
                                    err_parts.append(keep)
                                    err_len += len(keep)
                        except (BlockingIOError, OSError):
                            pass
                    out_eof = err_eof = True
        finally:
            try:
                selector.close()
            except Exception:
                pass
            if cancelled or timed_out:
                _kill_process_group(proc)
            else:
                try:
                    proc.wait(timeout=max(0.1, deadline - time.monotonic()))
                except Exception:
                    timed_out = True
                    _kill_process_group(proc)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        stdout = b"".join(out_parts).decode("utf-8", errors="replace")
        stderr = b"".join(err_parts).decode("utf-8", errors="replace")
        return proc.returncode, stdout, stderr, timed_out, cancelled

    def run_json(self, args, timeout: float = 30.0, cancel_event=None,
                 input_text=None) -> dict:
        if input_text is not None and len(str(input_text).encode("utf-8")) > 64 * 1024:
            raise CommandError("command input is too large", "INPUT_TOO_LARGE")
        rc, stdout, stderr, timed_out, cancelled = self._capture(
            args, timeout, cancel_event=cancel_event, input_text=input_text)
        if cancelled:
            raise CommandError("command cancelled", "CANCELLED")
        if timed_out:
            raise CommandError(f"command timed out after {int(timeout)}s", "TIMEOUT")
        # Several versioned contracts intentionally exit nonzero while still
        # emitting valid JSON (auth unauthenticated/unknown, down unverified).
        doc = None
        try:
            parsed = json.loads(stdout)
            if isinstance(parsed, dict):
                doc = parsed
        except (json.JSONDecodeError, TypeError):
            doc = None
        if doc is not None:
            if rc != 0:
                # Preserve command exit metadata without changing the schema.
                doc.setdefault("_exit_code", rc)
            return doc
        if rc != 0:
            text = (stderr or stdout or "").strip()
            last = text.splitlines()[-1] if text else "no output"
            detail = sanitize_untrusted(last, 300, 300)
            raise CommandError(
                f"{' '.join(validate_cli_args(args))} exited {rc}"
                + (f": {detail}" if detail else ""), "COMMAND_FAILED")
        raise CommandError("invalid JSON from colabctl", "INVALID_JSON")

    @staticmethod
    def _parse_event_line(line: bytes):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        if not isinstance(rec, dict) or not isinstance(rec.get("phase"), str):
            return None
        try:
            seq = int(rec.get("seq"))
        except (TypeError, ValueError):
            return None
        if seq < 1:
            return None
        rec["seq"] = seq
        return rec

    def stream_json_events(self, args, on_event, cancel_event,
                           timeout: float = 45 * 60.0) -> dict:
        validate_cli_args(args)
        try:
            proc = self._spawn(args)
        except FileNotFoundError:
            raise CommandError("colabctl executable not found", "NO_CLI")
        except OSError as exc:
            raise CommandError(f"could not start colabctl ({type(exc).__name__})")
        selector = selectors.DefaultSelector()
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ)
        out_buf = b""
        err_parts: list = []
        err_len = 0
        malformed = 0
        events_seen = 0
        terminal = None
        timed_out = False
        cancelled = False
        deadline = time.monotonic() + float(timeout)
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                map_size = len(selector.get_map())
                if map_size == 0:
                    break
                fired = selector.select(min(0.2, remaining))
                if not fired and proc.poll() is not None:
                    # Drain pipes quickly after process exit.
                    fired = list(selector.get_map().values())
                for key, _mask in fired:
                    stream = key.fileobj
                    try:
                        chunk = os.read(stream.fileno(), 8192)
                    except BlockingIOError:
                        if proc.poll() is not None:
                            try:
                                selector.unregister(stream)
                            except Exception:
                                pass
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        try:
                            selector.unregister(stream)
                        except Exception:
                            pass
                        if stream is proc.stdout and out_buf:
                            line, out_buf = out_buf, b""
                            if len(line) > MAX_EVENT_LINE_BYTES:
                                malformed += 1
                            else:
                                rec = self._parse_event_line(line)
                                if rec is None:
                                    malformed += 1
                                else:
                                    events_seen += 1
                                    if rec.get("terminal"):
                                        terminal = rec
                                    try:
                                        on_event(rec)
                                    except Exception:
                                        pass
                        continue
                    if stream is proc.stderr:
                        if err_len < MAX_JSON_STDERR_BYTES:
                            keep = chunk[:MAX_JSON_STDERR_BYTES - err_len]
                            err_parts.append(keep)
                            err_len += len(keep)
                        continue
                    out_buf += chunk
                    while b"\n" in out_buf:
                        line, out_buf = out_buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        if len(line) > MAX_EVENT_LINE_BYTES:
                            malformed += 1
                            continue
                        rec = self._parse_event_line(line)
                        if rec is None:
                            malformed += 1
                            continue
                        events_seen += 1
                        if rec.get("terminal"):
                            terminal = rec
                        try:
                            on_event(rec)
                        except Exception:
                            pass
                if proc.poll() is not None and not fired and len(selector.get_map()) == 0:
                    break
            if out_buf.strip() and len(out_buf) <= MAX_EVENT_LINE_BYTES:
                rec = self._parse_event_line(out_buf)
                if rec is not None and rec.get("terminal"):
                    terminal = rec
        finally:
            try:
                selector.close()
            except Exception:
                pass
            if cancelled or timed_out:
                _kill_process_group(proc)
            else:
                try:
                    proc.wait(timeout=max(0.2, deadline - time.monotonic()))
                except Exception:
                    timed_out = True
                    _kill_process_group(proc)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        return {
            "exit_code": proc.returncode,
            "terminal": terminal,
            "success": bool(not cancelled and not timed_out and terminal is not None
                            and int(terminal.get("exit_code", 1)) == 0),
            "malformed": malformed,
            "cancelled": cancelled,
            "timed_out": timed_out,
            "stderr": b"".join(err_parts).decode("utf-8", errors="replace"),
        }

    def run_foreground(self, args, timeout=None) -> int:
        values = validate_cli_args(args)
        if values != ("auth", "--verify"):
            raise CommandError("foreground execution only allows auth --verify",
                               "NOT_ALLOWED")
        argv = [self.python, "-B", str(self.cli_path), *values]
        env = dict(self.env)
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        try:
            proc = subprocess.run(argv, env=env, cwd=str(self.cli_path.parent),
                                  check=False, timeout=timeout)
            return int(proc.returncode)
        except FileNotFoundError:
            raise CommandError("colabctl executable not found", "NO_CLI")
        except subprocess.TimeoutExpired:
            raise CommandError("foreground verification timed out", "TIMEOUT")


# ───────────────────────────────────────────────────────────────────────────
# journal reader / chat client
# ───────────────────────────────────────────────────────────────────────────

def read_journal_events(state_dir, after_seq: int = 0,
                        max_events: int = 100) -> list:
    """Read bounded lifecycle journal records read-only (malformed tails safe)."""
    ldir = Path(state_dir) / "lifecycle"
    paths = [ldir / f"journal.jsonl.{i}" for i in (2, 1)] + [ldir / "journal.jsonl"]
    events = []
    seen = set()
    after_seq = int(after_seq)
    for path in paths:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for raw in handle:
                    if len(raw) > MAX_EVENT_LINE_BYTES:
                        continue
                    try:
                        rec = json.loads(raw)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if not isinstance(rec, dict):
                        continue
                    try:
                        seq = int(rec.get("seq"))
                    except (TypeError, ValueError):
                        continue
                    if seq <= after_seq or seq in seen:
                        continue
                    if not isinstance(rec.get("phase"), str):
                        continue
                    seen.add(seq)
                    events.append(rec)
        except OSError:
            continue
    events.sort(key=lambda r: int(r.get("seq", 0)))
    if max_events is not None:
        events = events[-int(max_events):]
    return events


class ChatCancelled(Exception):
    pass


class ChatError(Exception):
    def __init__(self, message: str, code: str = "CHAT_ERROR"):
        super().__init__(message)
        self.code = code


def build_chat_request(model, messages, max_tokens: int = 256) -> bytes:
    """Build bounded OpenAI-compatible request bytes (no credentials)."""
    if not isinstance(messages, list) or not messages:
        raise ChatError("chat message list is empty", "INVALID_REQUEST")
    safe_messages = []
    total = 0
    for item in messages[-MAX_CHAT_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = sanitize_untrusted(content, MAX_INPUT_CHARS * 2, MAX_INPUT_CHARS)
        total += len(content)
        if total > MAX_CHAT_HISTORY_CHARS:
            raise ChatError("chat history is too large", "REQUEST_TOO_LARGE")
        safe_messages.append({"role": role, "content": content})
    if not safe_messages:
        raise ChatError("no valid chat messages", "INVALID_REQUEST")
    model_name = sanitize_untrusted(model or "default", 120, 120).strip() or "default"
    payload = {
        "model": model_name,
        "messages": safe_messages,
        "stream": True,
        "max_tokens": int(max_tokens),
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(data) > MAX_CHAT_REQUEST_BYTES:
        raise ChatError("chat request exceeds size limit", "REQUEST_TOO_LARGE")
    return data


class ChatClient:
    """Direct loopback chat stream: no proxy env, no redirects, no credentials."""

    def __init__(self, endpoint, timeout: float = CHAT_READ_TIMEOUT,
                 max_response_chars: int = MAX_CHAT_RESPONSE_CHARS,
                 clock=None):
        validated = validate_loopback_endpoint(endpoint)
        if validated is None:
            raise ChatError("invalid loopback endpoint", "INVALID_ENDPOINT")
        m = _LOOPBACK_ENDPOINT_RE.fullmatch(validated)
        self.endpoint = validated
        self.host = "127.0.0.1"
        self.port = int(m.group(1))
        self.timeout = float(timeout)
        self.max_response_chars = int(max_response_chars)
        self.clock = clock or time.monotonic
        self._conn = None
        self._sock = None
        self._closed = False
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conn = self._conn
            sock = self._sock or (getattr(conn, "sock", None) if conn else None)
            self._conn = None
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
        for target in (sock, conn):
            if target is None:
                continue
            try:
                target.close()
            except Exception:
                pass

    def stream_chat(self, body: bytes, cancel_event, on_delta,
                    on_warning=None, on_reasoning=None) -> dict:
        if len(body) > MAX_CHAT_REQUEST_BYTES:
            raise ChatError("chat request exceeds size limit", "REQUEST_TOO_LARGE")
        warnings: list = []
        emitted_chars = 0
        reasoning_chars = 0
        reasoning_truncated = False
        completion_tokens = None
        reasoning_tokens = None
        saw_done = False
        disconnected = False
        truncated = False
        sse_seen = False

        def warn(msg: str) -> None:
            text = sanitize_untrusted(msg, 300, 300)
            warnings.append(text)
            if on_warning is not None:
                try:
                    on_warning(text)
                except Exception:
                    pass

        def emit(text: str) -> bool:
            nonlocal emitted_chars, truncated
            if not text:
                return True
            remaining = self.max_response_chars - emitted_chars
            if remaining <= 0:
                truncated = True
                return False
            if len(text) > remaining:
                text = text[:remaining]
                truncated = True
            emitted_chars += len(text)
            try:
                on_delta(text)
            except Exception:
                return False
            return not truncated

        def emit_reasoning(text: str) -> None:
            nonlocal reasoning_chars, reasoning_truncated
            if not text:
                return
            remaining = self.max_response_chars - reasoning_chars
            if remaining <= 0:
                reasoning_truncated = True
                return
            if len(text) > remaining:
                text = text[:remaining]
                reasoning_truncated = True
            reasoning_chars += len(text)
            if on_reasoning is not None:
                try:
                    on_reasoning(text)
                except Exception:
                    pass

        def read_usage(usage) -> None:
            nonlocal completion_tokens, reasoning_tokens
            if not isinstance(usage, dict):
                return
            ct = usage.get("completion_tokens")
            if isinstance(ct, int) and ct >= 0:
                completion_tokens = ct
            rt = None
            details = usage.get("completion_tokens_details")
            if isinstance(details, dict):
                candidate = details.get("reasoning_tokens")
                if isinstance(candidate, int) and candidate >= 0:
                    rt = candidate
            if rt is None:
                candidate = usage.get("reasoning_tokens")
                if isinstance(candidate, int) and candidate >= 0:
                    rt = candidate
            if rt is not None:
                reasoning_tokens = rt

        def delta_parts(obj: dict):
            delta = obj.get("delta")
            if not isinstance(delta, dict):
                delta = obj.get("message")
            if not isinstance(delta, dict):
                return None, None
            reasoning = delta.get("reasoning_content")
            if not isinstance(reasoning, str):
                r_alt = delta.get("reasoning")
                reasoning = r_alt if isinstance(r_alt, str) else None
            content = delta.get("content")
            if not isinstance(content, str):
                content = None
            return reasoning, content

        conn = http.client.HTTPConnection(self.host, self.port,
                                          timeout=CHAT_CONNECT_TIMEOUT)
        with self._lock:
            if self._closed:
                raise ChatCancelled("chat cancelled")
            self._conn = conn
        resp = None
        sock = None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        line_buf = ""
        deadline = self.clock() + self.timeout

        def handle_line(line: str) -> bool:
            nonlocal completion_tokens, saw_done, sse_seen
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                return True
            if line.startswith("data:"):
                sse_seen = True
                payload = line[5:].strip()
                if payload == "[DONE]":
                    saw_done = True
                    return False
                if not payload:
                    return True
                if len(payload) > MAX_CHAT_LINE_BYTES:
                    warn("oversized SSE line ignored")
                    return True
                try:
                    obj = json.loads(payload)
                except (json.JSONDecodeError, TypeError):
                    warn("malformed SSE chunk ignored")
                    return True
                if not isinstance(obj, dict):
                    warn("malformed SSE chunk ignored")
                    return True
                if isinstance(obj.get("error"), (dict, str)):
                    err = obj.get("error")
                    if isinstance(err, dict):
                        msg = str(err.get("message") or err.get("code") or "upstream error")
                    else:
                        msg = str(err)
                    raise ChatError(sanitize_untrusted(msg, 300, 300), "UPSTREAM_ERROR")
                read_usage(obj.get("usage"))
                choices = obj.get("choices")
                if isinstance(choices, list):
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        reasoning, content = delta_parts(choice)
                        if reasoning:
                            emit_reasoning(reasoning)
                        if content:
                            if not emit(content):
                                return False
                return True
            stripped = line.strip()
            if stripped.startswith("{"):
                # Accept a complete non-streaming JSON response too.
                if len(stripped) > MAX_CHAT_LINE_BYTES:
                    warn("oversized response line ignored")
                    return True
                try:
                    obj = json.loads(stripped)
                except (json.JSONDecodeError, TypeError):
                    warn("malformed response line ignored")
                    return True
                if isinstance(obj, dict):
                    choices = obj.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        reasoning, content = delta_parts(choices[0])
                        if reasoning:
                            emit_reasoning(reasoning)
                        if content:
                            emit(content)
                    read_usage(obj.get("usage"))
                return True
            return True

        try:
            try:
                conn.connect()
            except (OSError, socket.timeout) as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise ChatCancelled("chat cancelled")
                raise ChatError(f"could not connect to endpoint ({type(exc).__name__})",
                                "CONNECT_FAILED")
            sock = getattr(conn, "sock", None)
            with self._lock:
                if self._closed:
                    try:
                        if sock is not None:
                            sock.close()
                    except Exception:
                        pass
                    raise ChatCancelled("chat cancelled")
                self._sock = sock
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            }
            sent = False
            while resp is None:
                if (cancel_event is not None and cancel_event.is_set()) or self._closed:
                    raise ChatCancelled("chat cancelled")
                if self.clock() > deadline:
                    raise ChatError("chat request timed out", "CHAT_TIMEOUT")
                if sock is not None:
                    try:
                        sock.settimeout(CHAT_CONNECT_TIMEOUT if not sent
                                        else CHAT_SOCKET_POLL)
                    except OSError:
                        pass
                try:
                    if not sent:
                        conn.request("POST", "/v1/chat/completions", body=body,
                                     headers=headers)
                        sent = True
                    resp = conn.getresponse()
                except socket.timeout:
                    # Response headers may take longer than the poll interval
                    # while the engine prefills; retry until the deadline or
                    # cancellation instead of treating it as a timeout.
                    continue
                except (OSError, http.client.HTTPException) as exc:
                    if (cancel_event is not None and cancel_event.is_set()) or self._closed:
                        raise ChatCancelled("chat cancelled")
                    raise ChatError(f"upstream request failed ({type(exc).__name__})",
                                    "UPSTREAM_ERROR")
            if sock is not None:
                try:
                    # Wait up to the request deadline for the first/next SSE
                    # bytes. Cancellation calls shutdown()+close() from the UI
                    # thread; do not reuse a socket timeout (Python's buffered
                    # socket reader becomes unusable after a timeout).
                    sock.settimeout(max(0.1, deadline - self.clock()))
                except OSError:
                    pass
            status = int(resp.status)
            if 300 <= status < 400:
                try:
                    resp.read(512)
                except Exception:
                    pass
                raise ChatError("upstream redirect rejected", "REDIRECT_REJECTED")
            if status != 200:
                detail = ""
                try:
                    raw = resp.read(2048)
                    detail = sanitize_untrusted(raw, 300, 300).strip()
                except Exception:
                    pass
                msg = f"engine returned HTTP {status}"
                if detail:
                    msg += f": {detail}"
                raise ChatError(msg, "ENGINE_ERROR")
            content_type = str(resp.getheader("Content-Type") or "").lower()
            stream_done = False
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ChatCancelled("chat cancelled")
                if self._closed:
                    raise ChatCancelled("chat closed")
                if self.clock() > deadline:
                    warn("chat stream timed out; response may be incomplete")
                    disconnected = True
                    break
                try:
                    if hasattr(resp, "read1"):
                        chunk = resp.read1(1024)
                    else:
                        chunk = resp.read(1024)
                except socket.timeout:
                    warn("chat stream timed out; response may be incomplete")
                    disconnected = True
                    break
                except getattr(http.client, "IncompleteRead", Exception) as exc:
                    partial = getattr(exc, "partial", b"") or b""
                    if partial:
                        line_buf += decoder.decode(partial, final=False)
                    disconnected = True
                    warn("upstream disconnected; response may be incomplete")
                    break
                except (OSError, http.client.HTTPException) as exc:
                    if (cancel_event is not None and cancel_event.is_set()) or self._closed:
                        raise ChatCancelled("chat cancelled")
                    disconnected = True
                    warn(f"upstream disconnected ({type(exc).__name__}); "
                         "response may be incomplete")
                    break
                if not chunk:
                    break
                line_buf += decoder.decode(chunk, final=False)
                if len(line_buf) > MAX_CHAT_LINE_BYTES and "\n" not in line_buf:
                    line_buf = ""
                    warn("oversized response line ignored")
                    continue
                while "\n" in line_buf:
                    line, line_buf = line_buf.split("\n", 1)
                    if len(line) > MAX_CHAT_LINE_BYTES:
                        warn("oversized response line ignored")
                        continue
                    if not handle_line(line):
                        stream_done = True
                        break
                if stream_done:
                    break
            if not stream_done:
                line_buf += decoder.decode(b"", final=True)
                if line_buf.strip() and len(line_buf) <= MAX_CHAT_LINE_BYTES:
                    handle_line(line_buf)
            if not saw_done and sse_seen and emitted_chars > 0 and not disconnected:
                disconnected = True
                warn("upstream disconnected before [DONE]; response may be incomplete")
            if emitted_chars == 0 and reasoning_chars > 0 and not disconnected:
                warn("model returned reasoning only (no final answer content)")
            elif not sse_seen and not saw_done and emitted_chars == 0 and not disconnected:
                warn("upstream returned no content")
            if reasoning_truncated:
                warn("reasoning display truncated at the UI output limit")
            if truncated:
                warn("response truncated at the UI output limit")
            return {
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "saw_done": saw_done,
                "disconnected": disconnected,
                "truncated": truncated,
                "warnings": warnings,
                "output_chars": emitted_chars,
                "reasoning_chars": reasoning_chars,
                "content_type": content_type,
            }
        finally:
            with self._lock:
                if self._sock is sock:
                    self._sock = None
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            try:
                conn.close()
            except Exception:
                pass
            with self._lock:
                if self._conn is conn:
                    self._conn = None


# ───────────────────────────────────────────────────────────────────────────
# Light benchmark: loopback reachability + one bounded streaming completion
# ───────────────────────────────────────────────────────────────────────────

def _bench_err(value, limit: int = 300) -> str:
    return sanitize_untrusted(str(value or ""), limit, limit).strip()


def _bench_int(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def summarize_engine_metrics(snapshot) -> dict:
    """Pull the few engine/hardware fields the benchmark reports."""
    if not isinstance(snapshot, dict):
        return {}
    engine = snapshot.get("engine") if isinstance(snapshot.get("engine"), dict) else {}
    hardware = snapshot.get("hardware") if isinstance(snapshot.get("hardware"), dict) else {}
    live = snapshot.get("live") if isinstance(snapshot.get("live"), dict) else {}
    totals = snapshot.get("totals") if isinstance(snapshot.get("totals"), dict) else {}
    used = _bench_int(hardware.get("gpu_mem_used"))
    total = _bench_int(hardware.get("gpu_mem_total"))
    state = live.get("state")
    model = engine.get("model")
    return {
        "engine_state": _bench_err(state, 60) if state is not None else None,
        "engine_model": _bench_err(model, 120) if model is not None else None,
        "context": _bench_int(engine.get("max_context")),
        "requests": _bench_int(totals.get("requests")),
        "vram_used_mib": max(0, used // (1024 * 1024)) if used is not None else None,
        "vram_total_mib": max(0, total // (1024 * 1024)) if total is not None else None,
        "experts_resident": _bench_int(engine.get("expert_slots")),
        "experts_total": _bench_int(engine.get("experts")),
        "gpu_temp_c": _bench_int(hardware.get("gpu_temp")),
        "gpu_power_w": _bench_int(hardware.get("gpu_power")),
    }


def benchmark_http_get(endpoint: str, path: str, *,
                       timeout: float = BENCHMARK_PROBE_TIMEOUT,
                       expect_json: bool = False, clock=None) -> dict:
    """Small bounded GET to the validated loopback endpoint (no proxy/redirect)."""
    validated = validate_loopback_endpoint(endpoint)
    if validated is None:
        return {"ok": False, "status": None, "latency_ms": None,
                "error": "invalid loopback endpoint", "json": None}
    if (not isinstance(path, str) or not path.startswith("/")
            or path.startswith("//") or "\r" in path or "\n" in path):
        return {"ok": False, "status": None, "latency_ms": None,
                "error": "invalid probe path", "json": None}
    m = _LOOPBACK_ENDPOINT_RE.fullmatch(validated)
    port = int(m.group(1))
    clock = clock or time.monotonic
    start = clock()
    conn = http.client.HTTPConnection(
        "127.0.0.1", port, timeout=max(0.1, float(timeout)))
    try:
        conn.request("GET", path, headers={
            "Accept": "application/json",
            "Connection": "close",
        })
        resp = conn.getresponse()
        raw = resp.read(BENCHMARK_MAX_PROBE_BYTES + 1)
        status = int(resp.status)
        elapsed = max(0.0, clock() - start)
        result = {"ok": False, "status": status,
                  "latency_ms": round(elapsed * 1000.0, 1),
                  "error": None, "json": None}
        if len(raw) > BENCHMARK_MAX_PROBE_BYTES:
            result["error"] = "response too large"
            return result
        if status != 200:
            result["error"] = f"HTTP {status}"
            return result
        if expect_json:
            try:
                obj = json.loads(raw.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, TypeError):
                result["error"] = "invalid JSON response"
                return result
            if not isinstance(obj, dict):
                result["error"] = "unexpected JSON response"
                return result
            result["json"] = obj
        result["ok"] = True
        return result
    except (OSError, socket.timeout, http.client.HTTPException) as exc:
        elapsed = max(0.0, clock() - start)
        return {"ok": False, "status": None,
                "latency_ms": round(elapsed * 1000.0, 1),
                "error": _bench_err(type(exc).__name__, 80), "json": None}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def probe_benchmark_endpoint(endpoint: str, *,
                             timeout: float = BENCHMARK_PROBE_TIMEOUT,
                             clock=None) -> dict:
    """Check /health (must be 200) and best-effort /metrics on loopback."""
    validated = validate_loopback_endpoint(endpoint)
    if validated is None:
        failed = {"ok": False, "status": None, "latency_ms": None,
                  "error": "invalid loopback endpoint"}
        return {"ok": False, "endpoint": None,
                "health": dict(failed), "metrics": dict(failed),
                "engine": {}}
    health = benchmark_http_get(validated, "/health", timeout=timeout,
                                expect_json=False, clock=clock)
    metrics = benchmark_http_get(validated, "/metrics", timeout=timeout,
                                 expect_json=True, clock=clock)
    public_health = {key: health.get(key)
                     for key in ("ok", "status", "latency_ms", "error")}
    public_metrics = {key: metrics.get(key)
                      for key in ("ok", "status", "latency_ms", "error")}
    engine = (summarize_engine_metrics(metrics.get("json"))
              if metrics.get("ok") else {})
    public_metrics["engine"] = engine
    return {
        "ok": bool(health.get("ok")),
        "endpoint": validated,
        "health": public_health,
        "metrics": public_metrics,
        "engine": engine,
    }


def run_light_benchmark(endpoint: str, *, model: str = "default",
                        max_tokens: int = BENCHMARK_DEFAULT_MAX_TOKENS,
                        prompt: str = BENCHMARK_PROMPT,
                        timeout: float = BENCHMARK_DEFAULT_TIMEOUT,
                        client_factory=None, clock=None,
                        cancel_event=None) -> dict:
    """Run one bounded streaming completion and report TTFT/decode speed."""
    base = {
        "ok": False,
        "error": None,
        "ttft_seconds": None,
        "total_seconds": None,
        "completion_tokens": None,
        "visible_tokens": None,
        "reasoning_tokens": None,
        "tokens_estimated": False,
        "decode_tokens_per_second": None,
        "overall_tokens_per_second": None,
        "output_chars": 0,
        "reasoning_chars": 0,
        "saw_done": False,
        "disconnected": False,
        "warnings": [],
    }
    validated = validate_loopback_endpoint(endpoint)
    if validated is None:
        base["error"] = "invalid loopback endpoint"
        return base
    if (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
            or max_tokens < 1 or max_tokens > BENCHMARK_MAX_TOKENS):
        base["error"] = f"max_tokens must be 1-{BENCHMARK_MAX_TOKENS}"
        return base
    safe_model = _bench_err(model or "default", 120) or "default"
    clock = clock or time.monotonic
    cancel_event = cancel_event or threading.Event()
    try:
        body = build_chat_request(
            safe_model, [{"role": "user", "content": prompt}],
            max_tokens=max_tokens)
    except ChatError as exc:
        base["error"] = _bench_err(exc, 200) or "invalid request"
        return base

    first_at = None
    content_chars = 0
    reasoning_chars = 0

    def note(text, visible: bool) -> None:
        nonlocal first_at, content_chars, reasoning_chars
        if not text:
            return
        if first_at is None:
            first_at = clock()
        if visible:
            content_chars += len(text)
        else:
            reasoning_chars += len(text)

    def on_delta(text):
        note(text, True)

    def on_reasoning(text):
        note(text, False)

    factory = client_factory or (
        lambda ep: ChatClient(ep, timeout=max(0.1, float(timeout))))
    client = None
    start = clock()
    try:
        client = factory(validated)
        meta = client.stream_chat(body, cancel_event, on_delta,
                                  on_reasoning=on_reasoning)
        if not isinstance(meta, dict):
            meta = {}
    except ChatCancelled:
        end = clock()
        base.update({
            "error": "cancelled",
            "ttft_seconds": round(max(0.0, first_at - start), 4)
            if first_at is not None else None,
            "total_seconds": round(max(0.0, end - start), 4),
        })
        return base
    except Exception as exc:
        end = clock()
        base.update({
            "error": _bench_err(exc, 300) or type(exc).__name__,
            "ttft_seconds": round(max(0.0, first_at - start), 4)
            if first_at is not None else None,
            "total_seconds": round(max(0.0, end - start), 4),
        })
        return base
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    end = clock()
    total = max(0.0, end - start)
    ttft = max(0.0, first_at - start) if first_at is not None else None
    decode_span = max(0.001, end - (first_at if first_at is not None else start))
    usage_ct = meta.get("completion_tokens")
    if isinstance(usage_ct, int) and not isinstance(usage_ct, bool) and usage_ct > 0:
        completion_tokens = usage_ct
        estimated = False
    else:
        chars = content_chars + reasoning_chars
        completion_tokens = max(1, (chars + 3) // 4) if chars else 0
        estimated = bool(chars)
    usage_rt = meta.get("reasoning_tokens")
    if isinstance(usage_rt, int) and not isinstance(usage_rt, bool) and usage_rt >= 0:
        reasoning_tokens = usage_rt
    else:
        reasoning_tokens = (max(1, (reasoning_chars + 3) // 4)
                            if reasoning_chars else 0)
    if completion_tokens > 0 and reasoning_tokens > completion_tokens:
        reasoning_tokens = completion_tokens
    visible_tokens = max(0, completion_tokens - reasoning_tokens)
    if estimated:
        visible_tokens = (max(1, (content_chars + 3) // 4)
                          if content_chars else 0)
        if not reasoning_chars:
            reasoning_tokens = 0
    speed_tokens = visible_tokens if content_chars else reasoning_tokens
    decode_speed = (speed_tokens / decode_span
                    if (speed_tokens > 0 and first_at is not None) else None)
    overall_speed = (completion_tokens / total
                     if (completion_tokens > 0 and total > 0) else None)
    raw_warnings = meta.get("warnings")
    warnings = ([_bench_err(item, 200) for item in raw_warnings[:10]
                 if isinstance(item, str) and item.strip()]
                if isinstance(raw_warnings, list) else [])
    saw_any = bool(content_chars or reasoning_chars or completion_tokens)
    disconnected = bool(meta.get("disconnected"))
    error = None
    if not saw_any:
        error = warnings[0] if warnings else "no completion content returned"
    elif disconnected:
        error = warnings[0] if warnings else "stream disconnected before completion"
    base.update({
        "ok": error is None,
        "error": error,
        "ttft_seconds": round(ttft, 4) if ttft is not None else None,
        "total_seconds": round(total, 4),
        "completion_tokens": int(completion_tokens),
        "visible_tokens": int(visible_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "tokens_estimated": estimated,
        "decode_tokens_per_second": round(decode_speed, 2)
        if decode_speed is not None else None,
        "overall_tokens_per_second": round(overall_speed, 2)
        if overall_speed is not None else None,
        "output_chars": int(content_chars),
        "reasoning_chars": int(reasoning_chars),
        "saw_done": bool(meta.get("saw_done")),
        "disconnected": disconnected,
        "warnings": warnings,
    })
    return base


def _benchmark_median(values):
    vals = sorted(float(v) for v in values
                  if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not vals:
        return None
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def _benchmark_summary(runs: list) -> dict:
    valid = [run for run in runs if isinstance(run, dict) and run.get("ok")]

    def collect(key):
        return [run.get(key) for run in valid
                if isinstance(run.get(key), (int, float))
                and not isinstance(run.get(key), bool)]

    med_ttft = _benchmark_median(collect("ttft_seconds"))
    med_total = _benchmark_median(collect("total_seconds"))
    med_tokens = _benchmark_median(collect("completion_tokens"))
    med_decode = _benchmark_median(collect("decode_tokens_per_second"))
    med_overall = _benchmark_median(collect("overall_tokens_per_second"))
    return {
        "runs": len(runs),
        "ok_runs": len(valid),
        "median_ttft_seconds": (round(med_ttft, 4)
                                if med_ttft is not None else None),
        "median_total_seconds": (round(med_total, 4)
                                 if med_total is not None else None),
        "median_completion_tokens": (int(round(med_tokens))
                                     if med_tokens is not None else None),
        "median_decode_tokens_per_second": (round(med_decode, 2)
                                            if med_decode is not None else None),
        "median_overall_tokens_per_second": (round(med_overall, 2)
                                             if med_overall is not None else None),
    }


def run_benchmark_suite(endpoint: str, *, model: str = "default",
                        runs: int = 1,
                        max_tokens: int = BENCHMARK_DEFAULT_MAX_TOKENS,
                        timeout: float = BENCHMARK_DEFAULT_TIMEOUT,
                        probe_timeout: float = BENCHMARK_PROBE_TIMEOUT,
                        client_factory=None, clock=None,
                        cancel_event=None) -> dict:
    """Probe loopback /health + /metrics, then run bounded completion(s)."""
    try:
        run_count = int(runs)
    except (TypeError, ValueError):
        run_count = 1
    run_count = max(1, min(BENCHMARK_RUNS_LIMIT, run_count))
    safe_model = _bench_err(model or "default", 120) or "default"
    validated = validate_loopback_endpoint(endpoint)
    suite = {
        "ok": False,
        "endpoint": validated,
        "model": safe_model,
        "probes": {},
        "engine": {},
        "runs": [],
        "summary": _benchmark_summary([]),
        "error": None,
    }
    if validated is None:
        suite["error"] = "invalid loopback endpoint"
        return suite
    probe = probe_benchmark_endpoint(validated, timeout=probe_timeout,
                                     clock=clock)
    suite["probes"] = {"health": probe["health"], "metrics": probe["metrics"]}
    suite["engine"] = probe["engine"]
    if not probe["ok"]:
        health = probe["health"]
        detail = (health.get("error")
                  or (f"HTTP {health.get('status')}"
                      if health.get("status") is not None else "unreachable"))
        suite["error"] = (
            f"health check failed: {detail} "
            "(is the session running? try `colabctl status`)")
        return suite
    for index in range(run_count):
        if cancel_event is not None and cancel_event.is_set():
            run = {"ok": False, "error": "cancelled"}
        else:
            run = run_light_benchmark(
                validated, model=safe_model, max_tokens=max_tokens,
                timeout=timeout, client_factory=client_factory,
                clock=clock, cancel_event=cancel_event)
        run = dict(run)
        run["run"] = index + 1
        suite["runs"].append(run)
        if not run.get("ok"):
            break
    valid = [run for run in suite["runs"] if run.get("ok")]
    suite["summary"] = _benchmark_summary(suite["runs"])
    suite["ok"] = bool(valid) and len(valid) == run_count
    if not suite["ok"] and not suite.get("error"):
        failed = next((run for run in suite["runs"]
                       if not run.get("ok")), None)
        suite["error"] = (failed or {}).get("error") or "benchmark failed"
    return suite


def format_benchmark_notice(result: dict) -> str:
    """One-line TUI notice summary for a benchmark suite result."""
    if not isinstance(result, dict) or not result.get("ok"):
        err = (result or {}).get("error") if isinstance(result, dict) else None
        return f"Benchmark failed: {_bench_err(err or 'unknown error', 300)}"
    probes = result.get("probes") if isinstance(result.get("probes"), dict) else {}
    health = probes.get("health") if isinstance(probes.get("health"), dict) else {}
    engine = result.get("engine") if isinstance(result.get("engine"), dict) else {}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    parts = []
    latency = health.get("latency_ms")
    lat_text = (f", {float(latency):.0f}ms"
                if isinstance(latency, (int, float)) and not isinstance(latency, bool)
                else "")
    parts.append(f"VM/engine reachable (health 200{lat_text})")
    state = engine.get("engine_state")
    if state:
        ctx = engine.get("context")
        parts.append(f"engine {state}" + (f" ctx={ctx}" if ctx is not None else ""))
    ttft = summary.get("median_ttft_seconds")
    speed = summary.get("median_decode_tokens_per_second")
    total = summary.get("median_total_seconds")
    tokens = summary.get("median_completion_tokens")
    if ttft is not None:
        parts.append(f"TTFT {float(ttft):.2f}s")
    if speed is not None:
        parts.append(f"decode {float(speed):.1f} tok/s")
    if tokens is not None and total is not None:
        parts.append(f"{int(tokens)} tokens in {float(total):.2f}s")
    runs = result.get("runs") if isinstance(result.get("runs"), list) else []
    if len(runs) > 1:
        parts.append(f"{summary.get('ok_runs', 0)}/{len(runs)} runs")
    return "Benchmark OK: " + " · ".join(parts)


# ───────────────────────────────────────────────────────────────────────────
# UI helpers
# ───────────────────────────────────────────────────────────────────────────

def format_duration(seconds) -> str:
    try:
        total = int(max(0, float(seconds)))
    except (TypeError, ValueError):
        return "unknown"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _truncate_plain(text: str, limit: int) -> str:
    safe = sanitize_untrusted(text, max_chars=max(limit * 2, 64),
                              max_line_chars=max(limit, 16)).replace("\n", " ")
    if len(safe) <= limit:
        return safe
    if limit <= 1:
        return "\u2026"
    return safe[:limit - 1] + "\u2026"


def _safe(value, limit: int = 300) -> str:
    return _truncate_plain(str(value), limit)


def _wrap_plain(text: str, width: int) -> list:
    """Greedy word-wrap already-sanitized text; hard-split long tokens."""
    limit = max(8, int(width))
    raw = str(text).replace("\n", " ")
    if not raw.strip():
        return [""]
    lines = []
    current = ""
    for word in raw.split(" "):
        if not word:
            continue
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            lines.append(current)
        while len(word) > limit:
            lines.append(word[:limit])
            word = word[limit:]
        current = word
    if current or not lines:
        lines.append(current)
    return lines


def _wrap_chat_line(text: str, width: int) -> list:
    """Wrap one sanitized chat line, hanging continuation under the speaker."""
    limit = max(12, int(width))
    raw = str(text)
    if not raw:
        return [""]
    if len(raw) <= limit:
        return [raw]
    hang = "  "
    for marker in ("you> ", "assistant> [thinking] ", "assistant> "):
        if raw.startswith(marker) and len(marker) <= max(4, limit // 2):
            hang = " " * len(marker)
            break
    lines = []
    rest = raw
    first = True
    while rest:
        avail = limit if first else max(8, limit - len(hang))
        if len(rest) <= avail:
            lines.append((("" if first else hang) + rest).rstrip())
            break
        cut = rest.rfind(" ", 0, avail + 1)
        if cut <= 0:
            cut = avail
        chunk = rest[:cut].rstrip()
        lines.append((("" if first else hang) + chunk))
        rest = rest[cut:].lstrip(" ")
        first = False
    return lines or [""]


def _ansi_style_line(style: str, text: str) -> str:
    code = ANSI_STYLES.get(style)
    if not code or not text or not text.strip():
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


class TuiApp:
    """Single-UI-thread terminal app with background workers and bounded queues."""

    def __init__(self, *, root=None, state_dir=None, cli_path=None, env=None,
                 terminal=None, runner=None, clock=None,
                 poll_interval: float = DEFAULT_POLL_INTERVAL,
                 auto_refresh: bool = True,
                 event_queue_size: int = EVENT_QUEUE_SIZE,
                 install_signals: bool = True, chat_client_factory=None):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent
        self.state_dir = Path(state_dir) if state_dir is not None else self.root / "state"
        self.cli_path = Path(cli_path) if cli_path is not None else self.root / "colabctl"
        self.env = dict(os.environ if env is None else env)
        self.terminal = terminal if terminal is not None else Terminal(env=self.env)
        self.runner = runner if runner is not None else SubprocessRunner(
            self.cli_path, env=self.env)
        self.clock = clock or time.monotonic
        self.poll_interval = float(poll_interval) if poll_interval else 0.0
        self.auto_refresh = bool(auto_refresh)
        self.install_signals = bool(install_signals)
        self.chat_client_factory = chat_client_factory or (
            lambda endpoint: ChatClient(endpoint, clock=self.clock))
        self.events = EventQueue(event_queue_size)

        self.auth_doc = None
        self.config_doc = None
        self.status_doc = None
        self.cost_doc = None
        self.data_errors: dict = {}
        self.notice = ""
        self.notice_kind = "info"
        self.screen = "home"
        self.previous_screen = "home"
        self.input_buffer = ""
        self.line_buffer = ""
        self.auth_retry_count = 0

        self.start_in_progress = False
        self.stop_in_progress = False
        self.quit_after_stop = False
        self.settings_draft = None
        self.settings_original = None
        self.settings_family = None
        self.settings_page = 0
        self.settings_overlay_group = None
        self.settings_apply_in_progress = False
        self.active_operation_id = None
        self.operation_progress = deque(maxlen=MAX_PROGRESS_LINES)
        self.operation_active = False
        self.active_operation_started_at = None
        self._last_bell_at = None
        self.seen_event_seqs = set()
        self.journal_seq = 0
        self.resume_seq = 0
        self.last_event_at = None

        self.chat_messages: list = []
        self.chat_scrollback = deque()
        self.chat_scrollback_chars = 0
        self._chat_line_open = False
        self.chat_follow_tail = True
        self.chat_scroll_top = 0
        self._chat_view_rows = 10
        self._chat_total_wrapped = 0
        self.chat_mouse_enabled = False
        self._input_escape_buffer = ""
        self.chat_in_progress = False
        self.chat_cancel_event = threading.Event()
        self.chat_client = None
        self.chat_stats = ""
        self.chat_worker = None
        self.chat_had_reasoning = False
        self.chat_had_content = False
        self.benchmark_in_progress = False
        self.benchmark_cancel_event = threading.Event()

        self.tasks: dict = {}
        self.worker_threads: list = []
        self._shutdown_event = threading.Event()
        self._start_cancel_event = threading.Event()
        self._running = False
        self._lock_handle = None
        self._old_handlers = {}
        self._exit_signal = None
        self._quit_confirm_requested = False
        self._resize_flag = False
        self.exit_reason = None
        self.stop_verified = None
        self._dirty = True

    # ── locking / lifecycle ──────────────────────────────────────────────

    def acquire_app_lock(self):
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.state_dir, 0o700)
            except OSError:
                pass
            path = self.state_dir / APP_LOCK_NAME
            fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            handle = os.fdopen(fd, "a+")
        except OSError as exc:
            raise CommandError(f"could not open app instance lock ({type(exc).__name__})")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        self._lock_handle = handle
        return handle

    def release_app_lock(self) -> None:
        handle = self._lock_handle
        self._lock_handle = None
        if handle is None:
            return
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            handle.close()
        except OSError:
            pass

    # ── signals ──────────────────────────────────────────────────────────

    def handle_signal(self, signum: int) -> None:
        if signum == signal.SIGWINCH:
            self._resize_flag = True
        elif signum == signal.SIGINT:
            self._quit_confirm_requested = True
        elif signum in (signal.SIGHUP, signal.SIGTERM):
            self._exit_signal = int(signum)
        self._dirty = True

    def _install_signal_handlers(self) -> None:
        if not self.install_signals:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        for name in ("SIGWINCH", "SIGINT", "SIGHUP", "SIGTERM"):
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            try:
                self._old_handlers[signum] = signal.getsignal(signum)

                def _handler(sig, _frame):
                    self.handle_signal(sig)

                signal.signal(signum, _handler)
            except (ValueError, OSError):
                pass

    def _restore_signal_handlers(self) -> None:
        if not self.install_signals:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        for signum, old in list(self._old_handlers.items()):
            try:
                signal.signal(signum, old)
            except (ValueError, OSError):
                pass
        self._old_handlers.clear()

    # ── background task scheduling ───────────────────────────────────────

    def _task_spec(self, name: str):
        return {
            "config": (("config", "--json"), 15.0),
            "auth": (("auth", "--json"), 45.0),
            "status": (("status", "--json"), 60.0),
            "cost": (("cost", "--json"), 60.0),
        }[name]

    def _schedule_task(self, name: str) -> None:
        if name not in ("config", "auth", "status", "cost"):
            return
        entry = self.tasks.get(name)
        if entry and entry.get("running"):
            entry["pending"] = True
            return
        self.tasks[name] = {"running": True, "pending": False}
        args, timeout = self._task_spec(name)

        def worker():
            try:
                doc = self.runner.run_json(
                    args, timeout=timeout,
                    cancel_event=self._shutdown_event)
                self.events.put({"type": "task_done", "name": name,
                                 "ok": True, "doc": doc})
            except Exception as exc:
                detail = sanitize_untrusted(str(exc), 400, 400)
                self.events.put({"type": "task_done", "name": name,
                                 "ok": False, "error": detail})

        thread = threading.Thread(target=worker, daemon=True,
                                  name=f"tui-refresh-{name}")
        self.worker_threads.append(thread)
        thread.start()

    def refresh_all(self) -> None:
        for name in ("config", "status", "cost", "auth"):
            self._schedule_task(name)

    def refresh_status_cost(self) -> None:
        for name in ("status", "cost"):
            self._schedule_task(name)

    # ── journal reconnect / polling ──────────────────────────────────────

    def load_resume_journal(self) -> None:
        events = read_journal_events(self.state_dir, after_seq=0, max_events=200)
        for rec in events:
            self._record_operation_event(rec, from_journal=True)
        if events:
            self.resume_seq = max(int(r.get("seq", 0)) for r in events)
            self.journal_seq = self.resume_seq
            self._dirty = True

    def poll_journal(self) -> bool:
        events = read_journal_events(self.state_dir, after_seq=self.journal_seq,
                                     max_events=100)
        changed = False
        for rec in events:
            self.journal_seq = max(self.journal_seq, int(rec.get("seq", 0)))
            self.resume_seq = max(self.resume_seq, int(rec.get("seq", 0)))
            if self._record_operation_event(rec, from_journal=True):
                changed = True
        if changed:
            self._dirty = True
        return changed

    def _record_operation_event(self, rec: dict, from_journal: bool = False) -> bool:
        try:
            seq = int(rec.get("seq"))
        except (TypeError, ValueError):
            return False
        if seq in self.seen_event_seqs:
            return False
        self.seen_event_seqs.add(seq)
        if len(self.seen_event_seqs) > 2000:
            self.seen_event_seqs = set(sorted(self.seen_event_seqs)[-1000:])
        opid = rec.get("operation_id")
        if isinstance(opid, str) and opid:
            if opid != self.active_operation_id:
                self.active_operation_started_at = None
                # Do not mix stale terminal lines from a previous operation
                # with the new operation's progress.
                self.operation_progress.clear()
            self.active_operation_id = opid
        if self.active_operation_started_at is None:
            try:
                self.active_operation_started_at = float(rec.get("at"))
            except (TypeError, ValueError):
                pass
        phase = _safe(rec.get("phase"), 40)
        message = _safe(rec.get("message") or "", 200)
        line = phase + (f": {message}" if message else "")
        if not self.operation_progress or self.operation_progress[-1] != line:
            self.operation_progress.append(line)
        self.last_event_at = rec.get("at")
        if from_journal:
            self.resume_seq = max(self.resume_seq, seq)
        if rec.get("terminal"):
            self.operation_active = False
            self._schedule_task("status")
            self._schedule_task("cost")
            if not from_journal:
                self._maybe_bell("operation finished")
        else:
            self.operation_active = True
        self._dirty = True
        return True

    # ── event pump ───────────────────────────────────────────────────────

    def pump_events(self, limit: "int | None" = None) -> bool:
        events = self.events.drain(limit=limit)
        if not events:
            return False
        for event in events:
            self._handle_event(event)
        self._dirty = True
        return True

    def _resolve_task(self, name: str) -> None:
        entry = self.tasks.get(name)
        if not entry:
            return
        entry["running"] = False
        if entry.get("pending"):
            entry["pending"] = False
            self._schedule_task(name)

    def _handle_event(self, event: dict) -> None:
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "task_done":
            name = event.get("name")
            if name not in ("config", "auth", "status", "cost"):
                return
            if event.get("ok") and isinstance(event.get("doc"), dict):
                doc = event["doc"]
                self.data_errors.pop(name, None)
                if name == "config":
                    self.config_doc = doc
                elif name == "auth":
                    self.auth_doc = doc
                    if doc.get("status") == "authenticated":
                        self.notice = "Google sign-in verified."
                        self.notice_kind = "info"
                elif name == "status":
                    old_doc = self.status_doc if isinstance(
                        self.status_doc, dict) else {}
                    old_state = old_doc.get("state")
                    old_reason = old_doc.get("reason")
                    self.status_doc = doc
                    new_state = doc.get("state")
                    if (old_state == "ERROR" and
                            old_reason == "TEARDOWN_UNVERIFIED" and
                            new_state == "STOPPED"):
                        self._set_notice(
                            "Status refreshed: teardown confirmed stopped "
                            "(0 active assignments, no sessions listed).",
                            "info")
                    if old_state and new_state and old_state != new_state:
                        self._maybe_bell(f"state {old_state}->{new_state}")
                elif name == "cost":
                    self.cost_doc = doc
            else:
                err = sanitize_untrusted(event.get("error") or "failed", 400, 400)
                self.data_errors[name] = err
                self.notice = f"Could not refresh {name}: {err}"
                self.notice_kind = "error"
            self._resolve_task(name)
            return
        if kind == "op_event":
            rec = event.get("event")
            if isinstance(rec, dict):
                self._record_operation_event(rec, from_journal=False)
            return
        if kind == "start_done":
            self.start_in_progress = False
            self._maybe_bell("start finished")
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            exit_code = result.get("exit_code")
            terminal = result.get("terminal")
            if result.get("cancelled"):
                self._set_notice("Start request was cancelled in the UI; the detached "
                                 "worker continues safe cancellation and verified teardown.",
                                 "warning")
            elif result.get("timed_out"):
                self._set_notice("Timed out waiting for Start events; check status and "
                                 "use Stop if needed.", "error")
            elif isinstance(terminal, dict):
                term_code = int(terminal.get("exit_code", 1))
                if term_code == 0:
                    self._set_notice("Start completed. Refreshing status...", "info")
                else:
                    err = terminal.get("error") if isinstance(terminal.get("error"), dict) else {}
                    data = terminal.get("data") if isinstance(terminal.get("data"), dict) else {}
                    code = str(err.get("code") or data.get("code") or "").strip()
                    msg = err.get("what_happened") or terminal.get("message") or "Start failed"
                    prefix = f"{code}: " if code and code not in str(msg) else ""
                    self._set_notice(f"Start failed: {prefix}{msg}", "error")
            elif exit_code not in (0, None):
                self._set_notice(f"Start client exited {exit_code}; check the operation log.",
                                 "error")
            else:
                stderr = result.get("stderr")
                if isinstance(stderr, str) and stderr.strip():
                    self._set_notice(
                        f"Start client ended: {stderr.strip().splitlines()[-1]}", "error")
                else:
                    self._set_notice("Start client ended. Refreshing status...", "info")
            self._schedule_task("status")
            self._schedule_task("cost")
            return
        if kind == "stop_done":
            self.stop_in_progress = False
            self._maybe_bell("stop finished")
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            doc = result.get("doc") if isinstance(result.get("doc"), dict) else result
            if not isinstance(doc, dict):
                doc = {}
            verified = bool(doc.get("verified") is True and
                            (doc.get("code") in (None, "OK")))
            if result.get("error"):
                verified = False
                self._set_notice(
                    f"Stop failed: {sanitize_untrusted(result.get('error'), 300, 300)}. "
                    "Billing may still be active.", "error")
            elif verified:
                self._set_notice(
                    "STOP CONFIRMED: 0 active assignments, no sessions listed. Billing stopped.",
                    "info")
            else:
                err = doc.get("error") or doc.get("message") or "teardown could not be verified"
                self._set_notice(
                    f"TEARDOWN_UNVERIFIED: {sanitize_untrusted(err, 300, 300)}. "
                    "Billing may still be active; check the Colab dashboard or run "
                    "`colabctl down --all`.", "error")
            self.stop_verified = verified
            self._schedule_task("status")
            self._schedule_task("cost")
            if self.quit_after_stop:
                self.quit_after_stop = False
                self.exit_reason = "stopped_verified" if verified else "teardown_unverified"
                self._running = False
            return
        if kind == "settings_apply_done":
            self.settings_apply_in_progress = False
            self._maybe_bell("settings applied")
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            if result.get("error"):
                self._set_notice(
                    f"Settings apply failed: "
                    f"{sanitize_untrusted(result.get('error'), 300, 300)}",
                    "error")
                return
            doc = result.get("doc") if isinstance(result.get("doc"), dict) else {}
            exit_code = doc.get("_exit_code")
            if not doc or (exit_code not in (None, 0)) or doc.get("error"):
                detail = (doc.get("error") or doc.get("message")
                          or f"exit {exit_code if exit_code is not None else '?'}")
                self._set_notice(
                    f"Settings apply failed: "
                    f"{sanitize_untrusted(detail, 300, 300)}", "error")
                return
            keys = doc.get("keys") if isinstance(doc.get("keys"), list) else []
            keys_text = ", ".join(_safe(k, 40) for k in keys) if keys else "no changes"
            self.settings_draft = None
            self.settings_original = None
            self.settings_family = None
            self.settings_page = 0
            self.settings_overlay_group = None
            self.screen = "home"
            self._set_notice(
                f"Settings saved ({keys_text}); applies to the next Start.",
                "info")
            self.refresh_all()
            return
        if kind == "chat_reasoning":
            text = event.get("text") or ""
            if text:
                if not self.chat_had_reasoning:
                    self.append_chat_fragment("assistant> [thinking] ")
                    self.chat_had_reasoning = True
                self.append_chat_fragment(text)
            return
        if kind == "chat_chunk":
            text = event.get("text") or ""
            if text:
                if not self.chat_had_content:
                    if self.chat_had_reasoning:
                        self.append_chat_fragment("\nassistant> ")
                    else:
                        self.append_chat_fragment("assistant> ")
                    self.chat_had_content = True
                self.append_chat_fragment(text)
            return
        if kind == "chat_warning":
            text = event.get("text") or ""
            if text:
                self.append_chat(text)
            return
        if kind == "chat_done":
            self.chat_in_progress = False
            meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
            self.chat_stats = self.format_chat_stats(meta)
            if meta.get("cancelled"):
                self.append_chat("\n[chat cancelled]\n")
            elif meta.get("error"):
                self._set_notice(
                    f"Chat error: {sanitize_untrusted(meta.get('error'), 300, 300)}",
                    "error")
            else:
                if (self.chat_had_reasoning and not self.chat_had_content and
                        not meta.get("reasoning_only_warned")):
                    self.append_chat("\n[no final answer content]\n")
            return
        if kind == "chat_error":
            self.chat_in_progress = False
            self._set_notice(
                f"Chat error: {sanitize_untrusted(event.get('error') or 'failed', 300, 300)}",
                "error")
            return
        if kind == "bench_done":
            self.benchmark_in_progress = False
            if self.stop_in_progress:
                return
            self._maybe_bell("benchmark finished")
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            if result.get("ok"):
                self._set_notice(format_benchmark_notice(result), "info")
                self._schedule_task("status")
                self._schedule_task("cost")
            else:
                self._set_notice(
                    f"Benchmark failed: "
                    f"{sanitize_untrusted(result.get('error') or 'unknown error', 300, 300)}",
                    "error")
            return

    def operation_is_running(self) -> bool:
        state, _reason = self.status_summary()
        return bool(self.start_in_progress or self.stop_in_progress or
                    self.operation_active or state in ("STARTING", "STOPPING"))

    def _spinner_glyph(self) -> str:
        try:
            step = int(self.clock() / TUI_ANIMATION_INTERVAL)
        except (TypeError, ValueError):
            step = 0
        return TUI_SPINNER_FRAMES[step % len(TUI_SPINNER_FRAMES)]

    def _operation_elapsed_text(self) -> str:
        started = self.active_operation_started_at
        if (not isinstance(started, (int, float))
                or isinstance(started, bool)):
            return ""
        try:
            elapsed = max(0.0, time.time() - float(started))
        except (TypeError, ValueError):
            return ""
        return format_duration(elapsed)

    def _bell_enabled(self) -> bool:
        return bool(self.terminal.ansi and terminal_supports_bell(self.env))

    def _maybe_bell(self, reason: str = "") -> None:
        if not self._bell_enabled():
            return
        now = self.clock()
        if self._last_bell_at is not None:
            try:
                if now - self._last_bell_at < TUI_BELL_COOLDOWN:
                    return
            except (TypeError, ValueError):
                pass
        self._last_bell_at = now
        try:
            self.terminal.write("\x07")
        except Exception:
            pass

    def _progress_entries(self, cols: int) -> list:
        entries = []
        total = len(self.operation_progress)
        width = max(20, int(cols) - 6)
        for idx, item in enumerate(self.operation_progress):
            pieces = _wrap_plain(_safe(item, 1000), width)
            for p_idx, piece in enumerate(pieces):
                prefix = "    · " if p_idx == 0 else "      "
                entries.append(("" if idx == total - 1 else "dim",
                                prefix + piece, "progress"))
        return entries

    def _progress_header_entry(self, cols: int, *, state: str = "") -> tuple:
        running = self.operation_is_running()
        total = len(self.operation_progress)
        elapsed = self._operation_elapsed_text()
        if total:
            text = f"{total} recent step(s)"
        else:
            label = state.lower() if state in ("STARTING", "STOPPING") else (
                "starting" if self.start_in_progress else "stopping")
            text = f"{label}..."
        if running:
            text += f" — [{self._spinner_glyph()}] running"
            if elapsed:
                text += f" ({elapsed} elapsed)"
        return ("warn" if running else "",
                "  " + "Progress:".ljust(FIELD_LABEL_WIDTH) + " " + text,
                "progress_header")

    def _set_notice(self, text: str, kind: str = "info") -> None:
        self.notice = sanitize_untrusted(text, 600, 600)
        self.notice_kind = kind
        self._dirty = True

    # ── data formatting ──────────────────────────────────────────────────

    def endpoint(self) -> "str | None":
        return endpoint_from_config(self.config_doc)

    def endpoint_live_status(self) -> tuple:
        """Return (is_live, label) for the configured loopback endpoint."""
        endpoint = self.endpoint()
        if endpoint is None:
            return False, "[OFFLINE: no endpoint configured]"
        state, _reason = self.status_summary()
        doc = self.status_doc if isinstance(self.status_doc, dict) else {}
        session = doc.get("session") if isinstance(doc.get("session"), dict) else {}
        tunnel = doc.get("tunnel") if isinstance(doc.get("tunnel"), dict) else {}
        live = bool(session.get("live"))
        tunnel_up = bool(tunnel.get("up"))
        if self.stop_in_progress or state == "STOPPING":
            return False, "[OFFLINE: stopping]"
        if live and tunnel_up and state == "READY":
            return True, "[LIVE: tunnel up, session ready]"
        if live and tunnel_up:
            return False, f"[NOT READY: state {state}; tunnel up]"
        if tunnel_up:
            return False, "[OFFLINE: tunnel up, session not running]"
        if live:
            return False, "[OFFLINE: session running, tunnel down]"
        return False, "[OFFLINE: session not running, tunnel down]"

    def current_plan(self) -> dict:
        status_plan = (self.status_doc or {}).get("plan")
        if isinstance(status_plan, dict) and status_plan:
            return status_plan
        cost_plan = (self.cost_doc or {}).get("plan")
        if isinstance(cost_plan, dict) and cost_plan:
            return cost_plan
        settings = (self.config_doc or {}).get("settings")
        settings = settings if isinstance(settings, dict) else {}
        tier = str(settings.get("TIER") or "auto").strip().lower()
        gpu = str(settings.get("COLAB_GPU") or "T4").strip().upper()
        free = tier == "free"
        return {"key": "free" if free else f"paid-{gpu.lower()}",
                "gpu": gpu, "free": free,
                "metering": "none" if free else "compute_units"}

    def _configured_profile(self):
        settings = (self.config_doc or {}).get("settings")
        if not isinstance(settings, dict):
            return None
        tier = str(settings.get("TIER") or "").strip().lower()
        free = tier == "free" or bool(self.current_plan().get("free"))
        prefixes = ("FREE", "POLY") if free else ("POLY", "FREE")

        def pick(suffix: str) -> str:
            for prefix in prefixes:
                value = settings.get(f"{prefix}_{suffix}")
                if value not in (None, ""):
                    return str(value).strip()
            return ""

        family = pick("FAMILY")
        model = pick("MODEL")
        context = pick("CONTEXT")
        if not family and not model:
            return None
        return family or "?", model or "?", context

    def profile_text(self) -> str:
        profile = (self.status_doc or {}).get("profile")
        state, _reason = self.status_summary()
        live_state = state not in ("STOPPED", "ERROR", "UNKNOWN", "STARTING")
        if isinstance(profile, dict) and profile and live_state:
            return (f"{_safe(profile.get('family') or '?', 60)} / "
                    f"{_safe(profile.get('model') or '?', 100)} "
                    f"(ctx {_safe(profile.get('context') or '?', 40)})")
        configured = self._configured_profile()
        if configured is not None:
            family, model, _context = configured
            return (f"{_safe(family, 60)} / {_safe(model, 100)} "
                    "(configured)")
        if isinstance(profile, dict) and profile:
            return (f"{_safe(profile.get('family') or '?', 60)} / "
                    f"{_safe(profile.get('model') or '?', 100)} "
                    f"(ctx {_safe(profile.get('context') or '?', 40)})")
        return "unknown"

    def model_id(self) -> str:
        """Return the served model id clients should use at /v1."""
        profile = (self.status_doc or {}).get("profile")
        state, _reason = self.status_summary()
        live_state = state not in ("STOPPED", "ERROR", "UNKNOWN", "STARTING")
        if isinstance(profile, dict) and profile.get("model") and live_state:
            return _safe(profile.get("model"), 120)
        configured = self._configured_profile()
        if configured is not None and configured[1]:
            return _safe(configured[1], 120)
        if isinstance(profile, dict) and profile.get("model"):
            return _safe(profile.get("model"), 120)
        return "unknown"

    def status_summary(self) -> tuple:
        doc = self.status_doc
        if not isinstance(doc, dict):
            return "UNKNOWN", "status not loaded yet"
        return (_safe(doc.get("state") or "UNKNOWN", 30),
                _safe(doc.get("reason") or "none", 120))

    def auth_summary(self) -> tuple:
        auth = self.auth_doc
        if not isinstance(auth, dict):
            return "AUTH_UNKNOWN", "auth check not loaded yet", "colab usage"
        status = _safe(auth.get("status") or "AUTH_UNKNOWN", 30)
        code = _safe(auth.get("code") or "", 40)
        message = _safe(auth.get("message") or "", 300)
        cmd = _safe(auth.get("auth_command") or "colab usage", 120)
        return status, f"{code}: {message}" if code else message, cmd

    def auth_authenticated(self) -> bool:
        auth = self.auth_doc
        return isinstance(auth, dict) and auth.get("status") == "authenticated"

    def start_disabled_reason(self) -> "str | None":
        if self.start_in_progress:
            return "Start already in progress"
        if self.stop_in_progress:
            return "Stop is in progress"
        state, _reason = self.status_summary()
        if state in ("STARTING", "STOPPING"):
            return f"session is {state}"
        if not self.auth_authenticated():
            return "auth not verified"
        return None

    def settings_disabled_reason(self) -> "str | None":
        if self.start_in_progress:
            return "start in progress"
        if self.stop_in_progress:
            return "stop in progress"
        if not isinstance(self.status_doc, dict):
            return "status not loaded yet"
        state, _reason = self.status_summary()
        if state in ("STARTING", "STOPPING"):
            return f"session is {state}"
        doc = self.status_doc if isinstance(self.status_doc, dict) else {}
        session = doc.get("session") if isinstance(doc.get("session"), dict) else {}
        if session.get("live"):
            return "session is running"
        if state not in ("STOPPED", "ERROR"):
            return f"session state is {state}"
        return None

    def _budget_alert(self):
        """Return (style, message) when the session approaches/over soft/hard."""
        doc = self.cost_doc
        if not isinstance(doc, dict):
            return None
        if bool(self.current_plan().get("free")):
            return None
        budget = doc.get("budget") if isinstance(doc.get("budget"), dict) else {}
        spent = _tui_float(budget.get("spent", doc.get("accrued_cu")))
        soft = _tui_float(budget.get("soft", doc.get("soft_total")))
        hard = _tui_float(budget.get("hard", doc.get("hard_total")))
        if spent is None or hard is None:
            return None
        if spent >= hard:
            return (
                "error",
                f"Hard per-session budget reached: session {spent:.2f} / "
                f"{hard:g} CU — supervisor will stop it; stop and verify "
                "teardown now.")
        if soft is not None and soft > 0:
            if spent >= soft:
                return (
                    "warn",
                    f"Over soft per-session budget: session {spent:.2f} / "
                    f"{soft:g} CU soft (hard stop {hard:g} CU) — finish soon "
                    "or Stop.")
            if spent >= soft * TUI_BUDGET_SOFT_WARN_RATIO:
                return (
                    "warn",
                    f"Approaching soft per-session budget: session {spent:.2f} / "
                    f"{soft:g} CU soft (hard stop {hard:g} CU) — finish soon "
                    "or Stop.")
        return None

    def format_cost_parts(self) -> tuple:
        """Return (summary, caveat) for the home-screen Cost field."""
        doc = self.cost_doc
        free = bool(self.current_plan().get("free"))
        caveat = (
            "CU metering depends on your Colab account; verify with colab usage"
            if free else
            "per-session limits: soft warns only, hard auto-stops; each new "
            "session starts at 0; history ledger is not a limit")
        if not isinstance(doc, dict):
            err = self.data_errors.get("cost")
            text = "unknown" + (f" ({err})" if err else " (check pending)")
            return text, caveat
        budget = doc.get("budget") if isinstance(doc.get("budget"), dict) else {}
        spent = budget.get("spent", doc.get("accrued_cu"))
        if free:
            parts = []
            if spent is not None:
                parts.append(f"session spent {_safe(spent, 30)} CU")
            parts.append("no local CU soft/hard limits (account-dependent metering)")
            return (" · ".join(parts)
                    if parts else "no local CU limits"), caveat
        soft = budget.get("soft", doc.get("soft_total"))
        hard = budget.get("hard", doc.get("hard_total"))
        remaining = budget.get("remaining_hard")
        state = budget.get("state")
        parts = []
        if spent is not None:
            parts.append(f"session spent {_safe(spent, 30)} CU")
        if soft is not None or hard is not None:
            parts.append(f"per-session {_safe(soft, 30) if soft is not None else '?'}/"
                         f"{_safe(hard, 30) if hard is not None else '?'} soft/hard CU")
        if remaining is not None:
            parts.append(f"{_safe(remaining, 30)} CU before hard stop")
        if state:
            parts.append(f"state {_safe(state, 30)}")
        return (" · ".join(parts) if parts else "unknown"), caveat

    def format_cost(self) -> str:
        doc = self.cost_doc
        free = bool(self.current_plan().get("free"))
        if not isinstance(doc, dict):
            err = self.data_errors.get("cost")
            if free:
                return ("Free-shaped profile; CU metering depends on your Colab "
                        "account (verify with colab usage); cost "
                        + ("unknown" if not err else f"unknown ({err})"))
            return "unknown" + (f" ({err})" if err else " (check pending)")
        budget = doc.get("budget") if isinstance(doc.get("budget"), dict) else {}
        spent = budget.get("spent", doc.get("accrued_cu"))
        if free:
            parts = []
            if spent is not None:
                parts.append(f"session spent {_safe(spent, 30)} CU")
            parts.append("no local CU soft/hard limits (account-dependent metering)")
            return ("Free-shaped profile; CU metering depends on your Colab account "
                    "(verify with colab usage); " + "; ".join(parts)
                    + "; Google Colab may stop the Free-shaped VM without warning")
        soft = budget.get("soft", doc.get("soft_total"))
        hard = budget.get("hard", doc.get("hard_total"))
        remaining = budget.get("remaining_hard")
        state = budget.get("state")
        parts = []
        if spent is not None:
            parts.append(f"session spent {_safe(spent, 30)} CU")
        if soft is not None or hard is not None:
            parts.append(f"per-session {_safe(soft, 30) if soft is not None else '?'} soft / "
                         f"{_safe(hard, 30) if hard is not None else '?'} hard CU")
        if remaining is not None:
            parts.append(f"{_safe(remaining, 30)} CU before hard stop")
        if state:
            parts.append(f"state {_safe(state, 30)}")
        text = "; ".join(parts) if parts else "unknown"
        return (text + " (per-session local stop thresholds, not a guaranteed "
                "account cap; history ledger is not counted)")

    def format_time_left(self) -> str:
        doc = self.status_doc
        if not isinstance(doc, dict):
            return "unknown"
        tl = doc.get("time_left")
        if not isinstance(tl, dict) or not tl.get("known") or tl.get("seconds") is None:
            unknown = doc.get("unknown_fields")
            suffix = (" (" + ", ".join(_safe(x, 40) for x in unknown) + ")"
                      if isinstance(unknown, list) and unknown else "")
            return f"unknown{suffix}"
        text = f"~{format_duration(tl.get('seconds'))} ({_safe(tl.get('source') or 'unknown', 40)})"
        if doc.get("idle_cap_disabled"):
            text += " — idle stop disabled; wall cap only"
        return text

    def format_engine(self) -> str:
        doc = self.status_doc
        if not isinstance(doc, dict):
            return "unknown"
        eng = doc.get("engine")
        if not isinstance(eng, dict):
            return "unreachable/unknown"
        return (f"{_safe(eng.get('state') or 'unknown', 30)} "
                f"requests={_safe(eng.get('requests'), 20)} "
                f"ctx={_safe(eng.get('context'), 20)}")

    def format_chat_stats(self, meta: dict) -> str:
        first = meta.get("first_token_seconds")
        speed = meta.get("decode_tokens_per_second")
        visible = meta.get("visible_tokens")
        total = meta.get("completion_tokens")
        reasoning = meta.get("reasoning_tokens")
        parts = []
        if first is not None:
            try:
                parts.append(f"first token {float(first):.2f}s")
            except (TypeError, ValueError):
                parts.append("first token unknown")
        else:
            parts.append("first token n/a")
        if speed is not None:
            try:
                parts.append(f"decode {float(speed):.1f} tok/s")
            except (TypeError, ValueError):
                pass
        if reasoning:
            if visible:
                parts.append(f"{_safe(visible, 20)} visible (+{_safe(reasoning, 20)} reasoning) tokens")
            else:
                parts.append(f"reasoning only ({_safe(reasoning, 20)} tokens, no final content)")
        elif visible is not None:
            parts.append(f"{_safe(visible, 20)} tokens")
        elif total is not None:
            parts.append(f"{_safe(total, 20)} tokens")
        if meta.get("truncated"):
            parts.append("truncated")
        if meta.get("disconnected"):
            parts.append("incomplete stream")
        return " | ".join(parts)

    # ── actions ──────────────────────────────────────────────────────────

    def request_start(self) -> None:
        reason = self.start_disabled_reason()
        if reason:
            if reason == "auth not verified":
                self._set_notice(
                    "Start disabled: Google sign-in is not verified. In a separate "
                    "terminal run `colab usage`, complete sign-in, then select Retry "
                    "auth. If AUTH_UNKNOWN persists, use Foreground verify auth.",
                    "error")
            else:
                self._set_notice(f"Start disabled: {reason}.", "warning")
            return
        self.previous_screen = self.screen if self.screen != "confirm_start" else "home"
        self.screen = "confirm_start"
        self.input_buffer = ""
        self._set_notice("", "info")

    def cancel_confirm_start(self) -> None:
        self.screen = "home"
        self.input_buffer = ""
        self._set_notice("Start cancelled; nothing was provisioned.", "info")

    def confirm_start_yes(self) -> None:
        if self.screen != "confirm_start":
            return
        reason = self.start_disabled_reason()
        if reason:
            self._set_notice(f"Start is no longer allowed: {reason}", "error")
            self.screen = "home"
            return
        plan = self.current_plan()
        is_free = bool(plan.get("free"))
        args = ["start", "--json-events"]
        if not is_free:
            # The explicit TUI confirmation is the paid-start confirmation.
            args.append("--yes")
        self.start_in_progress = True
        self.active_operation_started_at = time.time()
        self.screen = "home"
        self.input_buffer = ""
        self._start_cancel_event = threading.Event()
        settings = (self.config_doc or {}).get("settings")
        settings = settings if isinstance(settings, dict) else {}
        try:
            health_timeout = int(str(settings.get("HEALTH_TIMEOUT") or "2700"))
        except (TypeError, ValueError):
            health_timeout = 2700
        wait_timeout = max(45 * 60.0, float(max(1, health_timeout)) + 15 * 60.0)
        timeout_min = max(1, int(round(health_timeout / 60.0)))
        estimate = ("Free-shaped cold start ETA ~4-6 min (ready-made engine)"
                    if is_free else
                    "paid cold start ETA ~5-8 min (ready-made engine + model download)")
        self._set_notice(
            f"Start requested; {estimate}; engine timeout {timeout_min} min. "
            "Provisioning progress will appear below.", "info")
        cancel_event = self._start_cancel_event

        def worker():
            try:
                result = self.runner.stream_json_events(
                    args,
                    lambda rec: self.events.put({"type": "op_event", "event": rec}),
                    cancel_event, timeout=wait_timeout)
                self.events.put({"type": "start_done", "result": result})
            except Exception as exc:
                self.events.put({
                    "type": "start_done",
                    "result": {"exit_code": 1,
                               "error": sanitize_untrusted(str(exc), 400, 400)},
                })

        thread = threading.Thread(target=worker, daemon=True,
                                  name="tui-start-client")
        self.worker_threads.append(thread)
        thread.start()

    def trigger_stop(self, *, quit_after: bool = False) -> None:
        if quit_after:
            self.quit_after_stop = True
        self.cancel_chat()
        self.benchmark_cancel_event.set()
        if self.stop_in_progress:
            self._set_notice("Stop already in progress (duplicate request ignored).",
                             "info")
            return
        self.stop_in_progress = True
        self.stop_verified = None
        self.active_operation_started_at = time.time()
        # Clear stale progress from an earlier failed/terminal operation so the
        # retry shows only the current Stop steps.
        self.operation_progress.clear()
        self.last_event_at = None
        self._schedule_task("status")
        if quit_after:
            self._set_notice("Stopping session and verifying teardown before exit. "
                             "Billing may continue until verification completes.",
                             "warning")
        else:
            self._set_notice("Stop requested; verifying teardown. Billing may continue "
                             "until verification completes.", "warning")
        if self.screen in ("confirm_quit", "confirm_start"):
            self.screen = "home"

        def worker():
            try:
                doc = self.runner.run_json(
                    ("stop", "--json"), timeout=45 * 60.0,
                    cancel_event=self._shutdown_event)
                self.events.put({"type": "stop_done",
                                 "result": {"doc": doc, "exit_code": 0}})
            except Exception as exc:
                self.events.put({
                    "type": "stop_done",
                    "result": {"error": sanitize_untrusted(str(exc), 400, 400),
                               "exit_code": 1},
                })

        thread = threading.Thread(target=worker, daemon=True,
                                  name="tui-stop-client")
        self.worker_threads.append(thread)
        thread.start()

    def retry_auth(self) -> None:
        if self.tasks.get("auth", {}).get("running"):
            self._set_notice("Auth check is already running; retrying after it completes.",
                             "info")
            self._schedule_task("auth")
            return
        self.auth_retry_count += 1
        self._set_notice("Retrying read-only auth check (never launches OAuth)...",
                         "info")
        self._schedule_task("auth")

    def _initial_settings_draft(self) -> dict:
        settings = (self.config_doc or {}).get("settings")
        settings = settings if isinstance(settings, dict) else {}
        profile = (self.status_doc or {}).get("profile")
        profile = profile if isinstance(profile, dict) else {}
        plan = self.current_plan()
        free = bool(plan.get("free"))
        gpu = str(settings.get("COLAB_GPU") or plan.get("gpu") or "T4").upper()
        if free:
            plan_key, tier, gpu = "free", "free", "T4"
        else:
            gpu = "L4" if gpu == "L4" else "T4"
            plan_key = "paid-l4" if gpu == "L4" else "paid-t4"
            tier = "pro"

        def pick(*values, default=""):
            for value in values:
                if value not in (None, ""):
                    return value
            return default

        prefix = "FREE" if free else "POLY"
        default_family = "inkling" if free else "qwen4"
        default_model = "UD-Q2_K_XL"
        default_ctx = 32768 if free else 65536
        family = str(pick(settings.get(f"{prefix}_FAMILY"),
                          profile.get("family"), default=default_family)).strip()
        model = str(pick(settings.get(f"{prefix}_MODEL"),
                         profile.get("model"), default=default_model)).strip()
        context = _tui_int(
            pick(settings.get(f"{prefix}_CONTEXT"),
                 profile.get("context")), default_ctx)
        budget = (self.cost_doc or {}).get("budget") if isinstance(
            self.cost_doc, dict) else None
        budget = budget if isinstance(budget, dict) else {}
        soft = _tui_int(pick(settings.get("CU_BUDGET_SOFT"),
                             budget.get("soft")), 20)
        hard = _tui_int(pick(settings.get("CU_BUDGET_HARD"),
                             budget.get("hard")), 40)
        idle_min = _tui_int(settings.get("IDLE_MIN"), 30)
        max_min = _tui_int(settings.get("MAX_SESSION_MIN"), 180)
        if idle_min > 0 and idle_min > max_min:
            idle_min = max_min
        return {
            "plan": plan_key,
            "tier": tier,
            "gpu": gpu,
            "session": str(pick(settings.get("COLAB_SESSION"),
                                default=DEFAULT_SESSION_NAME)).strip(),
            "family": family,
            "model": model,
            "context": context,
            "soft": soft,
            "hard": hard,
            "idle_min": idle_min,
            "max_session_min": max_min,
            "override_repo": str(settings.get("OVERRIDE_HF_REPO") or "").strip(),
            "override_variant": str(settings.get("OVERRIDE_VARIANT") or "").strip(),
            "override_sha256": str(settings.get("OVERRIDE_SHA256") or "").strip().lower(),
            "override_allow_unverified": _tui_bool(
                settings.get("OVERRIDE_ALLOW_UNVERIFIED"), False),
            "keep_original": _tui_bool(settings.get("KEEP_ORIGINAL"), True),
        }

    def _settings_old_map(self) -> dict:
        settings = (self.config_doc or {}).get("settings")
        settings = settings if isinstance(settings, dict) else {}
        profile = (self.status_doc or {}).get("profile")
        profile = profile if isinstance(profile, dict) else {}
        orig = self.settings_original or self._initial_settings_draft()
        free = orig["plan"] == "free"

        def pick(*values, default=""):
            for value in values:
                if value not in (None, ""):
                    return value
            return default

        free_family = str(pick(
            settings.get("FREE_FAMILY"),
            orig["family"] if free else None,
            profile.get("family") if free else None,
            default="inkling")).strip()
        free_model = str(pick(
            settings.get("FREE_MODEL"),
            orig["model"] if free else None,
            profile.get("model") if free else None,
            default="UD-Q2_K_XL")).strip()
        free_ctx = _tui_int(pick(
            settings.get("FREE_CONTEXT"),
            orig["context"] if free else None,
            profile.get("context") if free else None), 32768)
        paid_family = str(pick(
            settings.get("POLY_FAMILY"),
            orig["family"] if not free else None,
            profile.get("family") if not free else None,
            default="qwen4")).strip()
        paid_model = str(pick(
            settings.get("POLY_MODEL"),
            orig["model"] if not free else None,
            profile.get("model") if not free else None,
            default="UD-Q2_K_XL")).strip()
        paid_ctx = _tui_int(pick(
            settings.get("POLY_CONTEXT"),
            orig["context"] if not free else None,
            profile.get("context") if not free else None), 65536)
        return {
            "TIER": orig["tier"],
            "COLAB_GPU": orig["gpu"],
            "COLAB_SESSION": str(orig.get("session") or DEFAULT_SESSION_NAME),
            "COLAB_HIGH_MEM": "true" if orig["tier"] == "pro" else "false",
            "FREE_FAMILY": free_family,
            "FREE_MODEL": free_model,
            "FREE_CONTEXT": str(free_ctx),
            "POLY_FAMILY": paid_family,
            "POLY_MODEL": paid_model,
            "POLY_CONTEXT": str(paid_ctx),
            "CU_BUDGET_SOFT": str(orig["soft"]),
            "CU_BUDGET_HARD": str(orig["hard"]),
            "IDLE_MIN": str(orig["idle_min"]),
            "MAX_SESSION_MIN": str(orig["max_session_min"]),
            "OVERRIDE_HF_REPO": orig.get("override_repo", ""),
            "OVERRIDE_VARIANT": orig.get("override_variant", ""),
            "OVERRIDE_SHA256": orig.get("override_sha256", ""),
            "OVERRIDE_ALLOW_UNVERIFIED": (
                "true" if orig.get("override_allow_unverified") else "false"),
        }

    def _settings_new_map(self, draft: dict) -> dict:
        prefix = "FREE" if draft["plan"] == "free" else "POLY"
        result = {
            "TIER": draft["tier"],
            "COLAB_GPU": draft["gpu"],
            "COLAB_SESSION": str(draft.get("session") or DEFAULT_SESSION_NAME),
            "COLAB_HIGH_MEM": "true" if draft["tier"] == "pro" else "false",
            f"{prefix}_FAMILY": draft["family"],
            f"{prefix}_MODEL": draft["model"],
            f"{prefix}_CONTEXT": str(draft["context"]),
            "IDLE_MIN": str(draft["idle_min"]),
            "MAX_SESSION_MIN": str(draft["max_session_min"]),
            "OVERRIDE_HF_REPO": draft.get("override_repo", ""),
            "OVERRIDE_VARIANT": draft.get("override_variant", ""),
            "OVERRIDE_SHA256": draft.get("override_sha256", ""),
            "OVERRIDE_ALLOW_UNVERIFIED": (
                "true" if draft.get("override_allow_unverified") else "false"),
        }
        if draft["plan"] != "free":
            result["CU_BUDGET_SOFT"] = str(draft["soft"])
            result["CU_BUDGET_HARD"] = str(draft["hard"])
        return result

    def settings_diff(self) -> list:
        if not self.settings_draft or not self.settings_original:
            return []
        old_map = self._settings_old_map()
        new_map = self._settings_new_map(self.settings_draft)
        return [(key, old_map.get(key, ""), new_map[key])
                for key in new_map
                if str(new_map[key]) != str(old_map.get(key, ""))]

    def _settings_pending_updates(self) -> dict:
        return {key: new for key, _old, new in self.settings_diff()}

    def _settings_notify_draft(self, message: str, kind: str = "info") -> None:
        self.screen = "settings"
        self._set_notice(message, kind)

    def _settings_cancel(self) -> None:
        if self.settings_apply_in_progress:
            self._set_notice("Settings are being applied; wait for completion.",
                             "warning")
            return
        had_pending = False
        if self.settings_draft and self.settings_original:
            had_pending = bool(self.settings_diff())
        self.settings_draft = None
        self.settings_original = None
        self.settings_family = None
        self.settings_page = 0
        self.settings_overlay_group = None
        self.screen = "home"
        self.input_buffer = ""
        self.line_buffer = ""
        self._set_notice(
            "Settings cancelled; no changes applied." if had_pending
            else "Settings closed; no pending changes.", "info")
        self._dirty = True

    def _settings_back(self) -> None:
        if self.screen == "settings":
            self._settings_cancel()
            return
        targets = {
            "settings_model": "settings_family",
            "settings_overlay_groups": "settings_family",
            "settings_overlay_repo": "settings_overlay_groups",
            "settings_overlay_custom": "settings_family",
            "settings_caps_custom": "settings_caps",
            "settings_context_custom": "settings_context",
            "settings_budget_custom": "settings_budget",
            "settings_session_custom": "settings_account",
            "settings_account": "settings",
            "settings_family": "settings",
            "settings_context": "settings",
            "settings_budget": "settings",
            "settings_caps": "settings",
            "settings_review": "settings",
        }
        target = targets.get(self.screen)
        if target:
            self.screen = target
        self.settings_page = 0
        self.input_buffer = ""
        self.line_buffer = ""
        self._dirty = True

    def _settings_choose_plan(self, plan_key: str) -> None:
        info = TUI_PLANS[plan_key]
        draft = self.settings_draft
        if draft["plan"] == plan_key:
            self._settings_notify_draft(f"Account remains {info['label']}.")
            return
        had_overlay = bool(
            draft.get("override_repo") or draft.get("override_variant") or
            draft.get("override_sha256") or draft.get("override_allow_unverified"))
        draft.update({
            "plan": plan_key, "tier": info["tier"], "gpu": info["gpu"],
            "family": info["default_family"],
            "model": info["default_model"],
            "context": info["default_context"],
            "override_repo": "",
            "override_variant": "",
            "override_sha256": "",
            "override_allow_unverified": False,
        })
        self.settings_page = 0
        self.settings_overlay_group = None
        message = (
            f"Account set to {info['label']}; default model "
            f"{info['default_family']}/{info['default_model']}. "
            "Choose 6 Review & apply to save.")
        if had_overlay:
            message += " Existing overlay was cleared."
        self._settings_notify_draft(message)

    def _settings_families(self) -> list:
        # Free-shaped and paid users both see every curated family; model
        # memory fit is validated per plan/context instead of hiding families.
        return list(TUI_MODEL_FAMILIES)

    def _settings_models(self, family: str) -> list:
        return list(TUI_MODEL_FAMILIES.get(family, []))

    def _settings_overlay_groups(self) -> list:
        free = (self.settings_draft or {}).get("plan", "paid-t4") == "free"
        groups = []
        for key, group in TUI_OVERLAY_GROUPS.items():
            entries = [entry for entry in group["entries"]
                       if (not free or entry.get("free"))]
            if entries:
                groups.append((key, group["title"], entries))
        return groups

    def _settings_overlay_group_entries(self, group_key: str) -> list:
        group = TUI_OVERLAY_GROUPS.get(group_key)
        if not group:
            return []
        free = (self.settings_draft or {}).get("plan", "paid-t4") == "free"
        return [entry for entry in group["entries"]
                if (not free or entry.get("free"))]

    def _settings_overlay_base(self, entry: dict) -> tuple:
        free = (self.settings_draft or {}).get("plan", "paid-t4") == "free"
        if free and entry.get("free"):
            family = entry.get("free_family", entry["family"])
            model = entry.get("free_model", entry["model"])
        else:
            family, model = entry["family"], entry["model"]
        return family, model, int(entry.get("context", 65536))

    def _settings_choose_overlay(self, entry: dict) -> None:
        draft = self.settings_draft
        free = draft["plan"] == "free"
        if free and not entry.get("free"):
            self._set_notice(
                "This overlay requires a paid plan; switch 1 Account type / GPU "
                "first.", "warning")
            return
        family, model, context = self._settings_overlay_base(entry)
        if family not in self._settings_families() or \
                model not in self._settings_models(family):
            self._set_notice(
                f"Overlay base {family}/{model} is not available for this plan.",
                "warning")
            return
        draft.update({
            "family": family, "model": model, "context": context,
            "override_repo": entry["repo"],
            "override_variant": entry["variant"],
            "override_sha256": "",
            "override_allow_unverified": False,
        })
        self.settings_page = 0
        self.settings_overlay_group = None
        self._settings_notify_draft(
            f"Overlay set: {entry['repo']} "
            f"[{entry['variant']}] on {family}/{model} @ {context}. "
            "Unmeasured; choose 6 Review & apply to save.")

    def _settings_clear_overlay(self) -> None:
        draft = self.settings_draft
        active = bool(
            draft.get("override_repo") or draft.get("override_variant") or
            draft.get("override_sha256") or draft.get("override_allow_unverified"))
        if not active:
            self.settings_overlay_group = None
            self._settings_notify_draft(
                "No overlay is set; the official base model is used.")
            return
        draft.update({
            "override_repo": "",
            "override_variant": "",
            "override_sha256": "",
            "override_allow_unverified": False,
        })
        self.settings_overlay_group = None
        self._settings_notify_draft(
            "Overlay cleared; official base weights will be used on the next "
            "Start. Choose 6 Review & apply to save.")

    def _settings_open_text_screen(self, screen: str, notice: str) -> None:
        self.screen = screen
        self.settings_page = 0
        self.input_buffer = ""
        self.line_buffer = ""
        self._set_notice(notice, "info")
        self._dirty = True

    def _settings_text_submit(self, raw: str) -> None:
        text = str(raw).strip()
        draft = self.settings_draft
        if self.screen == "settings_session_custom":
            try:
                session = _tui_parse_session_input(text)
            except ValueError as exc:
                self._set_notice(f"Session name not changed: {exc}.", "warning")
                return
            draft["session"] = session
            self._settings_notify_draft(
                f"Session name set to {session} (applies to the next Start; "
                "stop an existing old-name session first). Choose 6 Review & "
                "apply to save.")
            return
        if self.screen == "settings_caps_custom":
            try:
                idle, wall = _tui_parse_caps_input(text)
            except ValueError as exc:
                self._set_notice(f"Caps not changed: {exc}.", "warning")
                return
            self._settings_choose_caps(idle, wall)
            return
        if self.screen == "settings_context_custom":
            try:
                context = _tui_parse_context_input(text)
            except ValueError as exc:
                self._set_notice(f"Context not changed: {exc}.", "warning")
                return
            self._settings_choose_context(context)
            return
        if self.screen == "settings_budget_custom":
            try:
                soft, hard = _tui_parse_budget_input(text)
            except ValueError as exc:
                self._set_notice(f"CU budget not changed: {exc}.", "warning")
                return
            self._settings_choose_budget(soft, hard)
            return
        if self.screen == "settings_overlay_custom":
            try:
                repo, variant, sha = _tui_parse_overlay_input(text)
            except ValueError as exc:
                self._set_notice(f"Overlay not changed: {exc}.", "warning")
                return
            draft.update({
                "override_repo": repo,
                "override_variant": variant,
                "override_sha256": sha,
                "override_allow_unverified": False,
            })
            self.settings_page = 0
            base = f"{draft['family']}/{draft['model']}"
            label = f"{repo} [{variant}]" if variant else repo
            self._settings_notify_draft(
                f"Custom overlay set: {label} on base {base}. Unmeasured; "
                "checksum must resolve (or set OVERRIDE_ALLOW_UNVERIFIED "
                "manually in colab.env). Choose 6 Review & apply to save.")

    def _settings_choose_family(self, family: str) -> None:
        if family not in self._settings_families():
            self._set_notice(f"Family {family} is not available for this plan.",
                             "warning")
            return
        self.settings_family = family
        self.settings_page = 0
        self.screen = "settings_model"
        self._set_notice(f"Choose a model for {family}.", "info")

    def _settings_choose_model(self, model: str) -> None:
        family = self.settings_family or (self.settings_draft or {}).get("family")
        options = self._settings_models(family or "")
        if model not in options:
            self._set_notice(f"Model {model} is not available for {family}.",
                             "warning")
            return
        draft = self.settings_draft
        min_problem = _tui_model_min_fit_problem(draft, family, model)
        if min_problem:
            self._set_notice(
                f"Model {family}/{model} not selected: {min_problem}.",
                "warning")
            return
        same = (draft["family"] == family and draft["model"] == model)
        had_overlay = bool(
            draft.get("override_repo") or draft.get("override_variant") or
            draft.get("override_sha256") or draft.get("override_allow_unverified"))
        draft["family"] = family
        draft["model"] = model
        if not same:
            draft["context"] = _tui_default_context(family, model, draft["gpu"])
        if had_overlay:
            draft.update({
                "override_repo": "",
                "override_variant": "",
                "override_sha256": "",
                "override_allow_unverified": False,
            })
        self.settings_page = 0
        message = (
            f"Model set to {family}/{model} @ context {draft['context']}. "
            "Choose 6 Review & apply to save.")
        fit_problem = _tui_context_fit_problem(draft, draft["context"])
        if fit_problem:
            message += f" Warning: {fit_problem}."
        vram_warning = _tui_vram_warning_for(draft)
        if vram_warning:
            message += f" Warning: {vram_warning}."
        if had_overlay:
            message += " Overlay cleared (official base weights)."
        self._settings_notify_draft(
            message,
            "warning" if (fit_problem or vram_warning) else "info")

    def _settings_choose_context(self, context: int) -> bool:
        draft = self.settings_draft
        problem = _tui_context_fit_problem(draft, int(context))
        if problem:
            self._set_notice(f"Context not changed: {problem}.", "warning")
            return False
        draft["context"] = int(context)
        unvalidated = _tui_context_unvalidated(draft, int(context))
        vram_warning = _tui_vram_warning_for(draft)
        message = (
            f"Context set to {draft['context']} tokens. "
            "Choose 6 Review & apply to save.")
        if unvalidated:
            message += f" Warning: {unvalidated}."
        if vram_warning:
            message += f" Warning: {vram_warning}."
        self.screen = "settings"
        self._set_notice(
            message, "warning" if (unvalidated or vram_warning) else "info")
        self._dirty = True
        return True

    def _settings_choose_budget(self, soft: int, hard: int) -> None:
        draft = self.settings_draft
        if draft["plan"] == "free":
            self._settings_notify_draft(
                "Free-shaped profile has no local CU budget gate or soft/hard "
                "limits.")
            return
        draft["soft"] = int(soft)
        draft["hard"] = int(hard)
        self._settings_notify_draft(
            f"Per-session CU budget set to soft {soft} CU (warning only) / "
            f"hard {hard} CU (auto-stop). Choose 6 Review & apply to save.")

    def _settings_choose_caps(self, idle_min: int, max_min: int) -> None:
        draft = self.settings_draft
        draft["idle_min"] = int(idle_min)
        draft["max_session_min"] = int(max_min)
        self._settings_notify_draft(
            f"Caps set to idle {idle_min}m / wall {max_min}m. "
            "Choose 6 Review & apply to save.")

    def open_settings(self) -> None:
        reason = self.settings_disabled_reason()
        if reason:
            self._set_notice(
                f"Settings unavailable: {reason}. Stop the session first; "
                "account/GPU/model/limit changes apply to the next Start.",
                "warning")
            return
        self.settings_draft = self._initial_settings_draft()
        self.settings_original = dict(self.settings_draft)
        self.settings_family = None
        self.settings_page = 0
        self.settings_overlay_group = None
        self.screen = "settings"
        self.input_buffer = ""
        self.line_buffer = ""
        self._set_notice(
            "Settings are local to colab.env and apply to the next Start. "
            "Choose an option, then 6 Review & apply.", "info")
        self._dirty = True

    def apply_settings(self) -> None:
        if self.settings_apply_in_progress:
            self._set_notice("Settings update is already in progress.", "info")
            return
        updates = self._settings_pending_updates()
        if not updates:
            self._set_notice("No pending settings changes to apply.", "info")
            return
        draft = self.settings_draft or {}
        fit_problem = _tui_context_fit_problem(draft, draft.get("context", 0))
        if fit_problem:
            self.screen = "settings_review"
            self._set_notice(
                f"Settings not applied: {fit_problem}. Choose 3 Context and "
                "select a fitting context.", "error")
            return
        reason = self.settings_disabled_reason()
        if reason:
            self._set_notice(f"Settings unavailable: {reason}.", "warning")
            self.screen = "settings"
            return
        self.settings_apply_in_progress = True
        self._set_notice("Applying settings to colab.env...", "info")
        payload = json.dumps({"updates": updates})

        def worker():
            try:
                doc = self.runner.run_json(
                    ("config", "apply", "--json"), timeout=15.0,
                    input_text=payload)
                self.events.put({
                    "type": "settings_apply_done",
                    "result": {"doc": doc},
                })
            except Exception as exc:
                self.events.put({
                    "type": "settings_apply_done",
                    "result": {"error": sanitize_untrusted(str(exc), 400, 400)},
                })

        thread = threading.Thread(target=worker, daemon=True,
                                  name="tui-settings-apply")
        self.worker_threads.append(thread)
        thread.start()

    def _settings_model_page_size(self) -> int:
        _cols, rows = self.terminal.size()
        return max(2, min(8, int(rows) - 18))

    def _settings_overlay_page_size(self) -> int:
        _cols, rows = self.terminal.size()
        return max(1, min(4, max(1, int(rows) - 16) // 3))

    def _handle_settings_text_key(self, ch: str) -> None:
        if ch in ("\r", "\n"):
            text = self.input_buffer.strip()
            self.input_buffer = ""
            if not text:
                self._settings_back()
                return
            self._settings_text_submit(text)
            return
        if ch in ("\x7f", "\b"):
            self.input_buffer = self.input_buffer[:-1]
            self._dirty = True
            return
        if ch == "\t":
            return
        if len(ch) == 1 and ord(ch) >= 0x20 and ch != "\x7f":
            if len(self.input_buffer) < 400:
                cleaned = sanitize_untrusted(ch, 4, 4)
                if cleaned:
                    self.input_buffer += cleaned
            self._dirty = True

    def _handle_settings_key(self, ch: str) -> None:
        if self.settings_apply_in_progress:
            return
        if ch == "\x1b":
            self._settings_cancel()
            return
        if self.screen in ("settings_caps_custom", "settings_context_custom",
                           "settings_budget_custom", "settings_overlay_custom",
                           "settings_session_custom"):
            self._handle_settings_text_key(ch)
            return
        if ch in ("b", "B"):
            self._settings_back()
            return
        if self.screen == "settings_review":
            if ch in ("1", "y", "Y"):
                self.apply_settings()
            elif ch == "2":
                self.screen = "settings"
                self._set_notice("Returned to settings; pending changes kept.",
                                 "info")
            elif ch in ("3", "n", "N", "c", "C"):
                self._settings_cancel()
            return
        if self.screen == "settings":
            if ch == "1":
                self.screen = "settings_account"
                self._dirty = True
            elif ch == "2":
                self.screen = "settings_family"
                self.settings_page = 0
                self._dirty = True
            elif ch == "3":
                self.screen = "settings_context"
                self._dirty = True
            elif ch == "4":
                self.screen = "settings_budget"
                self._dirty = True
            elif ch == "5":
                self.screen = "settings_caps"
                self._dirty = True
            elif ch == "6":
                if not self._settings_pending_updates():
                    self._set_notice("No pending settings changes to apply.",
                                     "info")
                else:
                    self.screen = "settings_review"
                    self._dirty = True
            return
        if self.screen == "settings_account":
            if ch == "1":
                self._settings_choose_plan("free")
            elif ch == "2":
                self._settings_choose_plan("paid-t4")
            elif ch == "3":
                self._settings_choose_plan("paid-l4")
            elif ch == "4":
                self._settings_open_text_screen(
                    "settings_session_custom",
                    "Enter a Colab CLI session name (letters/digits/._-, max "
                    "64). Neutral default: colab-gpu.")
            return
        if self.screen == "settings_family":
            draft = self.settings_draft or {}
            if ch in ("u", "U"):
                self.screen = "settings_overlay_groups"
                self.settings_page = 0
                self.settings_overlay_group = None
                self._set_notice("Choose an uncensored / abliterated overlay "
                                 "group.", "info")
                self._dirty = True
                return
            if ch in ("c", "C"):
                self._settings_open_text_screen(
                    "settings_overlay_custom",
                    f"Custom HF GGUF overlay on base "
                    f"{draft.get('family', '?')}/{draft.get('model', '?')}. "
                    "Enter owner/repo [variant] [sha256].")
                return
            if ch == "0":
                self._settings_clear_overlay()
                return
            families = self._settings_families()
            if ch.isdigit():
                idx = int(ch) - 1
                if 0 <= idx < len(families):
                    self._settings_choose_family(families[idx])
            return
        if self.screen == "settings_model":
            family = self.settings_family or ""
            models = self._settings_models(family)
            page_size = self._settings_model_page_size()
            pages = max(1, (len(models) + page_size - 1) // page_size)
            if ch in ("n", "N") and pages > 1:
                self.settings_page = (self.settings_page + 1) % pages
                self._dirty = True
                return
            if ch in ("p", "P") and pages > 1:
                self.settings_page = (self.settings_page - 1) % pages
                self._dirty = True
                return
            if ch.isdigit():
                idx = int(ch) - 1
                if 0 <= idx < len(models):
                    self._settings_choose_model(models[idx])
            return
        if self.screen == "settings_overlay_groups":
            groups = self._settings_overlay_groups()
            if ch.isdigit():
                idx = int(ch) - 1
                if 0 <= idx < len(groups):
                    key, title, _entries = groups[idx]
                    self.settings_overlay_group = key
                    self.settings_page = 0
                    self.screen = "settings_overlay_repo"
                    self._set_notice(
                        f"Choose an overlay for {title} (unmeasured).", "info")
                    self._dirty = True
            return
        if self.screen == "settings_overlay_repo":
            entries = self._settings_overlay_group_entries(
                self.settings_overlay_group or "")
            page_size = self._settings_overlay_page_size()
            pages = max(1, (len(entries) + page_size - 1) // page_size)
            if ch in ("n", "N") and pages > 1:
                self.settings_page = (self.settings_page + 1) % pages
                self._dirty = True
                return
            if ch in ("p", "P") and pages > 1:
                self.settings_page = (self.settings_page - 1) % pages
                self._dirty = True
                return
            if ch.isdigit():
                idx = int(ch) - 1
                if 0 <= idx < len(entries):
                    self._settings_choose_overlay(entries[idx])
            return
        if self.screen == "settings_context":
            if ch in ("5", "c", "C"):
                self._settings_open_text_screen(
                    "settings_context_custom",
                    "Enter a context token count 1024-1048576 (for example "
                    "98304 or 96K).")
                return
            if ch.isdigit() and 1 <= int(ch) <= len(TUI_CONTEXT_PRESETS):
                self._settings_choose_context(
                    TUI_CONTEXT_PRESETS[int(ch) - 1][0])
            return
        if self.screen == "settings_budget":
            if ch in ("3", "c", "C") and \
                    (self.settings_draft or {}).get("plan") != "free":
                self._settings_open_text_screen(
                    "settings_budget_custom",
                    "Enter soft/hard CU budget, for example soft=15 hard=30 "
                    "or 15 30.")
                return
            if ch.isdigit() and 1 <= int(ch) <= len(TUI_BUDGET_PRESETS):
                _name, soft, hard, _label = TUI_BUDGET_PRESETS[int(ch) - 1]
                self._settings_choose_budget(soft, hard)
            return
        if self.screen == "settings_caps":
            if ch in ("5", "c", "C"):
                self._settings_open_text_screen(
                    "settings_caps_custom",
                    "Enter idle and wall caps, for example idle=45m wall=3h "
                    "or 45m 3h.")
                return
            if ch.isdigit() and 1 <= int(ch) <= len(TUI_CAPS_PRESETS):
                _name, idle_min, max_min, _label = TUI_CAPS_PRESETS[
                    int(ch) - 1]
                self._settings_choose_caps(idle_min, max_min)
            return

    def _handle_settings_line(self, raw: str) -> None:
        if self.settings_apply_in_progress:
            return
        value = str(raw).strip()
        lower = value.lower()
        if lower in ("esc", "escape", "cancel", "discard"):
            self._settings_cancel()
            return
        if self.screen in ("settings_caps_custom", "settings_context_custom",
                           "settings_budget_custom", "settings_overlay_custom",
                           "settings_session_custom"):
            if lower == "":
                self._settings_back()
                return
            self._settings_text_submit(value)
            return
        if lower in ("", "b", "back"):
            self._settings_back()
            return
        if self.screen == "settings_review":
            if lower in ("1", "y", "yes", "apply"):
                self.apply_settings()
            elif lower == "2":
                self.screen = "settings"
                self._set_notice("Returned to settings; pending changes kept.",
                                 "info")
            elif lower in ("3", "n", "no"):
                self._settings_cancel()
            return
        if self.screen == "settings":
            if lower in ("1", "account", "plan", "gpu"):
                self.screen = "settings_account"
            elif lower in ("2", "model", "overlay"):
                self.screen = "settings_family"
                self.settings_page = 0
            elif lower in ("3", "context"):
                self.screen = "settings_context"
            elif lower in ("4", "budget"):
                self.screen = "settings_budget"
            elif lower in ("5", "caps", "limits"):
                self.screen = "settings_caps"
            elif lower in ("6", "review", "apply"):
                if not self._settings_pending_updates():
                    self._set_notice("No pending settings changes to apply.",
                                     "info")
                else:
                    self.screen = "settings_review"
            return
        if self.screen == "settings_account":
            if lower in ("4", "session", "name", "session-name",
                         "session_name"):
                self._settings_open_text_screen(
                    "settings_session_custom",
                    "Enter a Colab CLI session name (letters/digits/._-, max "
                    "64). Neutral default: colab-gpu.")
                return
            mapping = {"1": "free", "free": "free",
                       "2": "paid-t4", "paid-t4": "paid-t4", "t4": "paid-t4",
                       "3": "paid-l4", "paid-l4": "paid-l4", "l4": "paid-l4"}
            plan_key = mapping.get(lower)
            if plan_key:
                self._settings_choose_plan(plan_key)
            else:
                self._set_notice(
                    "Choose 1 Free-shaped, 2 Paid T4, 3 Paid L4, or 4 "
                    "Session name.", "warning")
            return
        if self.screen == "settings_family":
            draft = self.settings_draft or {}
            if lower in ("u", "uncensored", "overlay", "overlays", "catalog"):
                self.screen = "settings_overlay_groups"
                self.settings_page = 0
                self.settings_overlay_group = None
                self._set_notice(
                    "Choose an uncensored / abliterated overlay group.",
                    "info")
                return
            if lower in ("c", "custom", "custom-overlay", "custom_overlay",
                         "gguf"):
                self._settings_open_text_screen(
                    "settings_overlay_custom",
                    f"Custom HF GGUF overlay on base "
                    f"{draft.get('family', '?')}/{draft.get('model', '?')}. "
                    "Enter owner/repo [variant] [sha256].")
                return
            if lower in ("0", "clear", "clear-overlay", "clear_overlay",
                         "none", "official"):
                self._settings_clear_overlay()
                return
            families = self._settings_families()
            chosen = None
            if lower.isdigit() and 1 <= int(lower) <= len(families):
                chosen = families[int(lower) - 1]
            elif lower in families:
                chosen = lower
            if chosen:
                self._settings_choose_family(chosen)
            else:
                self._set_notice(
                    f"Choose a family 1-{len(families)}, u uncensored catalog, "
                    "c custom overlay, or 0 clear overlay.", "warning")
            return
        if self.screen == "settings_model":
            family = self.settings_family or ""
            models = self._settings_models(family)
            page_size = self._settings_model_page_size()
            pages = max(1, (len(models) + page_size - 1) // page_size)
            if lower in ("n", "next", "next-page", "next_page"):
                self.settings_page = (self.settings_page + 1) % pages
                return
            if lower in ("p", "prev", "previous", "prev-page", "prev_page"):
                self.settings_page = (self.settings_page - 1) % pages
                return
            chosen = None
            if lower.isdigit() and 1 <= int(lower) <= len(models):
                chosen = models[int(lower) - 1]
            elif lower in models:
                chosen = lower
            elif "/" in lower:
                fam_part, mod_part = lower.split("/", 1)
                if fam_part == family and mod_part in models:
                    chosen = mod_part
            if chosen:
                self._settings_choose_model(chosen)
            else:
                self._set_notice(
                    f"Choose a model 1-{len(models)} for {family}"
                    + (" (n/p for pages)." if pages > 1 else "."),
                    "warning")
            return
        if self.screen == "settings_overlay_groups":
            groups = self._settings_overlay_groups()
            chosen = None
            if lower.isdigit() and 1 <= int(lower) <= len(groups):
                chosen = groups[int(lower) - 1]
            else:
                for group in groups:
                    if lower == group[0].lower():
                        chosen = group
                        break
            if chosen:
                key, title, _entries = chosen
                self.settings_overlay_group = key
                self.settings_page = 0
                self.screen = "settings_overlay_repo"
                self._set_notice(
                    f"Choose an overlay for {title} (unmeasured).", "info")
            else:
                self._set_notice(
                    f"Choose an overlay group 1-{len(groups)}.", "warning")
            return
        if self.screen == "settings_overlay_repo":
            entries = self._settings_overlay_group_entries(
                self.settings_overlay_group or "")
            page_size = self._settings_overlay_page_size()
            pages = max(1, (len(entries) + page_size - 1) // page_size)
            if lower in ("n", "next", "next-page", "next_page"):
                self.settings_page = (self.settings_page + 1) % pages
                return
            if lower in ("p", "prev", "previous", "prev-page", "prev_page"):
                self.settings_page = (self.settings_page - 1) % pages
                return
            chosen = None
            if lower.isdigit() and 1 <= int(lower) <= len(entries):
                chosen = entries[int(lower) - 1]
            else:
                for entry in entries:
                    if lower in (entry["repo"].lower(),
                                 entry["variant"].lower()):
                        chosen = entry
                        break
            if chosen:
                self._settings_choose_overlay(chosen)
            else:
                self._set_notice(
                    f"Choose an overlay 1-{len(entries)}"
                    + (" (n/p for pages)." if pages > 1 else "."),
                    "warning")
            return
        if self.screen == "settings_context":
            if lower in ("5", "c", "custom", "custom-context",
                         "custom_context"):
                self._settings_open_text_screen(
                    "settings_context_custom",
                    "Enter a context token count 1024-1048576 (for example "
                    "98304 or 96K).")
                return
            chosen = None
            try:
                if lower.isdigit():
                    num = int(lower)
                    if 1 <= num <= len(TUI_CONTEXT_PRESETS):
                        chosen = TUI_CONTEXT_PRESETS[num - 1][0]
                    elif 1024 <= num <= 1048576:
                        chosen = num
                elif lower.endswith("k") or "/" in lower:
                    chosen = _tui_parse_context_input(value)
            except ValueError:
                chosen = None
            if chosen is not None:
                self._settings_choose_context(chosen)
            else:
                self._set_notice(
                    f"Choose 1-{len(TUI_CONTEXT_PRESETS)} or 5 Custom for a "
                    "context 1024-1048576.", "warning")
            return
        if self.screen == "settings_budget":
            if lower in ("3", "c", "custom", "custom-budget",
                         "custom_budget") and \
                    (self.settings_draft or {}).get("plan") != "free":
                self._settings_open_text_screen(
                    "settings_budget_custom",
                    "Enter soft/hard CU budget, for example soft=15 hard=30 "
                    "or 15 30.")
                return
            mapping = {"1": (5, 10), "light": (5, 10),
                       "2": (20, 40), "standard": (20, 40)}
            values = mapping.get(lower)
            if values:
                self._settings_choose_budget(values[0], values[1])
                return
            if (self.settings_draft or {}).get("plan") != "free":
                try:
                    soft, hard = _tui_parse_budget_input(value)
                except ValueError as exc:
                    self._set_notice(
                        f"Choose 1 Light, 2 Standard, or 3 Custom: {exc}.",
                        "warning")
                    return
                self._settings_choose_budget(soft, hard)
            else:
                self._set_notice("Choose 1 Light or 2 Standard.", "warning")
            return
        if self.screen == "settings_caps":
            if lower in ("5", "c", "custom", "custom-caps", "custom_caps"):
                self._settings_open_text_screen(
                    "settings_caps_custom",
                    "Enter idle and wall caps, for example idle=45m wall=3h "
                    "or 45m 3h.")
                return
            mapping = {
                "1": (15, 60), "short": (15, 60),
                "2": (30, 180), "standard": (30, 180),
                "3": (60, 240), "long": (60, 240),
                "4": (0, 240), "no_idle": (0, 240), "no-idle": (0, 240),
            }
            values = mapping.get(lower)
            if values:
                self._settings_choose_caps(values[0], values[1])
                return
            try:
                idle, wall = _tui_parse_caps_input(value)
            except ValueError as exc:
                self._set_notice(
                    f"Choose 1-{len(TUI_CAPS_PRESETS)}, 5 Custom, or enter "
                    f"idle/wall caps: {exc}.", "warning")
                return
            self._settings_choose_caps(idle, wall)
            return

    def foreground_verify(self) -> None:
        if self.auth_authenticated():
            self._set_notice("Google sign-in is already verified.", "info")
            return
        auth = self.auth_doc if isinstance(self.auth_doc, dict) else {}
        available = auth.get("foreground_verify_available", True)
        status = auth.get("status") or "AUTH_UNKNOWN"
        if not available or status != "AUTH_UNKNOWN":
            self._set_notice(
                "Foreground verification is offered when the non-interactive probe "
                "reports AUTH_UNKNOWN. Run `colab usage` in a separate terminal, "
                "then select Retry.", "info")
            return
        self.terminal.leave()
        try:
            self.terminal.write(
                "\nRunning explicit foreground verification: colabctl auth --verify\n"
                "If `colab usage` asks for authorization, complete it here, then "
                "return to the TUI.\n\n")
            try:
                rc = self.runner.run_foreground(("auth", "--verify"))
                self._set_notice(
                    f"Foreground verification finished (exit {rc}); re-checking auth.",
                    "info" if rc == 0 else "warning")
            except Exception as exc:
                self._set_notice(
                    f"Foreground verification failed: "
                    f"{sanitize_untrusted(str(exc), 300, 300)}", "error")
        finally:
            self.terminal.enter()
        self.auth_retry_count += 1
        self._schedule_task("auth")
        self._dirty = True

    def copy_endpoint(self) -> None:
        endpoint = self.endpoint()
        if endpoint is None:
            self._set_notice("No valid loopback endpoint to copy (TUNNEL_PORT invalid "
                             "or unavailable).", "error")
            return
        seq = osc52_sequence(endpoint, self.env)
        if seq is None:
            reason = ("terminal OSC 52 support is unknown/disabled"
                      if terminal_supports_osc52(self.env) else
                      "OSC 52 clipboard is opt-in and currently off (set "
                      "COLABCTL_OSC52=1 in a supported terminal)")
            self._set_notice(
                f"Copy not sent: {reason}. Raw endpoint text to copy: {endpoint}",
                "info")
            return
        self.terminal.write(seq)
        self._set_notice("Copied validated loopback endpoint via OSC 52.", "info")

    def open_chat(self) -> None:
        endpoint = self.endpoint()
        state, _reason = self.status_summary()
        session = (self.status_doc or {}).get("session") if isinstance(self.status_doc, dict) else {}
        live = bool(isinstance(session, dict) and session.get("live"))
        if endpoint is None:
            self._set_notice("Chat unavailable: no valid loopback endpoint.", "error")
            return
        if self.stop_in_progress or state == "STOPPING":
            self._set_notice("Chat unavailable while stopping.", "warning")
            return
        if state != "READY" or not live:
            self._set_notice(
                f"Chat unavailable: session is {state}, not READY/running. Start the "
                "session and wait for READY.", "warning")
            return
        self.previous_screen = "home"
        self.screen = "chat"
        self.input_buffer = ""
        self.line_buffer = ""
        self.chat_follow_tail = True
        self.chat_scroll_top = 0
        self._input_escape_buffer = ""
        self._enable_chat_mouse()
        self._set_notice("Chat ready. Enter sends; Esc returns.", "info")

    def leave_chat(self) -> None:
        self._disable_chat_mouse()
        self.cancel_chat()
        if self.screen == "chat":
            self.screen = "home"
        self.input_buffer = ""
        self.line_buffer = ""
        self._input_escape_buffer = ""
        self._dirty = True

    def _enable_chat_mouse(self) -> None:
        if self.terminal.ansi and not self.chat_mouse_enabled:
            self.terminal.write("\x1b[?1000h\x1b[?1006h")
            self.chat_mouse_enabled = True

    def _disable_chat_mouse(self) -> None:
        if self.chat_mouse_enabled:
            self.terminal.write("\x1b[?1006l\x1b[?1000l")
            self.chat_mouse_enabled = False

    def cancel_chat(self) -> None:
        self.chat_cancel_event.set()
        client = self.chat_client
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if self.chat_in_progress and self.chat_worker is not None:
            self.chat_worker.join(timeout=0.2)

    def _chat_wrap_width(self, cols=None) -> int:
        layout_cols = self._layout_cols(cols)
        return max(20, int(layout_cols) - 4)

    def _chat_wrapped_lines(self, cols=None) -> list:
        width = self._chat_wrap_width(cols)
        lines = []
        for raw in self.chat_scrollback:
            lines.extend(_wrap_chat_line(raw, width))
        return lines

    def _chat_trim_scrollback(self) -> None:
        width = self._chat_wrap_width()
        while (len(self.chat_scrollback) > MAX_SCROLLBACK_LINES or
               self.chat_scrollback_chars > MAX_SCROLLBACK_CHARS):
            if not self.chat_scrollback:
                break
            old = self.chat_scrollback.popleft()
            self.chat_scrollback_chars = max(
                0, self.chat_scrollback_chars - len(old) - 1)
            if not self.chat_follow_tail and self.chat_scroll_top > 0:
                removed = len(_wrap_chat_line(old, width))
                self.chat_scroll_top = max(0, self.chat_scroll_top - removed)
        if not self.chat_scrollback:
            self.chat_scrollback_chars = 0
            self._chat_line_open = False
            self.chat_scroll_top = 0
            self.chat_follow_tail = True

    def _chat_push_line(self, line: str) -> None:
        self.chat_scrollback.append(line)
        self.chat_scrollback_chars += len(line) + 1
        self._chat_line_open = False
        self._chat_trim_scrollback()

    def _chat_append_to_last(self, text: str) -> None:
        if not text:
            return
        if not self.chat_scrollback:
            self._chat_push_line(text)
            return
        last = self.chat_scrollback.pop()
        self.chat_scrollback_chars = max(
            0, self.chat_scrollback_chars - len(last) - 1)
        merged = last + text
        self.chat_scrollback.append(merged)
        self.chat_scrollback_chars += len(merged) + 1
        self._chat_trim_scrollback()

    def append_chat(self, text: str) -> None:
        """Append line-oriented chat text (user turns, warnings, status)."""
        if not text:
            return
        safe = sanitize_untrusted(text, max_chars=4000, max_line_chars=1000)
        if not safe:
            return
        self._chat_line_open = False
        pieces = safe.split("\n")
        if pieces and pieces[-1] == "":
            pieces.pop()
        for piece in pieces:
            self._chat_push_line(piece)
        self._dirty = True

    def append_chat_fragment(self, text: str) -> None:
        """Append streamed text to the current line; split only on newline."""
        if not text:
            return
        safe = sanitize_untrusted(text, max_chars=4000, max_line_chars=1000)
        if not safe:
            return
        parts = safe.split("\n")
        for idx, part in enumerate(parts):
            has_newline = idx < len(parts) - 1
            if not self._chat_line_open:
                if part or has_newline:
                    self._chat_push_line(part)
                    self._chat_line_open = not has_newline
            else:
                self._chat_append_to_last(part)
                if has_newline:
                    self._chat_line_open = False
        self._dirty = True

    def chat_scroll_lines(self, lines: int) -> None:
        """Scroll the chat message viewport; positive scrolls toward older."""
        if self.screen != "chat":
            return
        total = len(self._chat_wrapped_lines())
        viewport = max(1, int(self._chat_view_rows or 1))
        max_start = max(0, total - viewport)
        if self.chat_follow_tail or total <= viewport:
            current = max_start
        else:
            current = max(0, min(int(self.chat_scroll_top), max_start))
        try:
            delta = int(lines)
        except (TypeError, ValueError):
            return
        new_start = max(0, min(max_start, current - delta))
        if new_start >= max_start:
            self.chat_follow_tail = True
            self.chat_scroll_top = max_start
        else:
            self.chat_follow_tail = False
            self.chat_scroll_top = new_start
        self._dirty = True

    def chat_scroll_page(self, direction: int) -> None:
        page = max(1, int(self._chat_view_rows or 1) - 1)
        self.chat_scroll_lines(page * (1 if direction >= 0 else -1))

    def chat_scroll_home(self) -> None:
        total = len(self._chat_wrapped_lines())
        self.chat_scroll_lines(max(1, total))

    def chat_scroll_end(self) -> None:
        self.chat_follow_tail = True
        self.chat_scroll_top = 0
        self._dirty = True

    def submit_chat(self, text: str) -> None:
        if self.chat_in_progress:
            self._set_notice("A chat response is still streaming; wait or press Esc to cancel.",
                             "info")
            return
        cleaned = sanitize_untrusted(text, MAX_INPUT_CHARS, MAX_INPUT_CHARS).strip()
        if not cleaned:
            return
        if len(cleaned) > MAX_INPUT_CHARS:
            cleaned = cleaned[:MAX_INPUT_CHARS]
        endpoint = self.endpoint()
        state, _reason = self.status_summary()
        session = (self.status_doc or {}).get("session") if isinstance(self.status_doc, dict) else {}
        live = bool(isinstance(session, dict) and session.get("live"))
        if endpoint is None or state != "READY" or not live:
            self._set_notice("Chat unavailable: session is not READY/running.", "warning")
            return
        model = "default"
        profile = (self.status_doc or {}).get("profile")
        if isinstance(profile, dict) and profile.get("model"):
            model = str(profile["model"])
        history = list(self.chat_messages[-MAX_CHAT_HISTORY_MESSAGES:])
        history.append({"role": "user", "content": cleaned})
        try:
            body = build_chat_request(model, history)
        except ChatError as exc:
            self._set_notice(f"Chat request rejected: {exc}", "error")
            return
        prefix = "\n" if self.chat_scrollback else ""
        self.append_chat(f"{prefix}you> {cleaned}\n")
        self.chat_messages.append({"role": "user", "content": cleaned})
        self.input_buffer = ""
        self.line_buffer = ""
        self.chat_follow_tail = True
        self.chat_scroll_top = 0
        self.chat_in_progress = True
        self.chat_stats = ""
        self.chat_had_reasoning = False
        self.chat_had_content = False
        self.chat_cancel_event = threading.Event()
        cancel_event = self.chat_cancel_event
        try:
            client = self.chat_client_factory(endpoint)
        except Exception as exc:
            self.chat_in_progress = False
            self._set_notice(f"Chat unavailable: {sanitize_untrusted(str(exc), 300, 300)}",
                             "error")
            return
        self.chat_client = client
        start = self.clock()
        meta_box: dict = {"first_token_seconds": None,
                          "decode_tokens_per_second": None}
        sanitizer = TextSanitizer(max_chars=MAX_CHAT_RESPONSE_CHARS,
                                  max_line_chars=1000)
        output_chars = [0]
        first_tokens = [None]
        reasoning_sanitizer = TextSanitizer(max_chars=MAX_CHAT_RESPONSE_CHARS,
                                            max_line_chars=1000)
        assistant_parts: list = []
        warnings_seen: list = []

        def mark_first() -> None:
            if first_tokens[0] is None:
                first_tokens[0] = self.clock() - start
                meta_box["first_token_seconds"] = first_tokens[0]

        def on_reasoning(text_part: str) -> None:
            mark_first()
            safe = reasoning_sanitizer.feed(text_part)
            if safe:
                self.events.put({"type": "chat_reasoning", "text": safe})

        def on_delta(text_part: str) -> None:
            mark_first()
            output_chars[0] += len(text_part)
            assistant_parts.append(text_part)
            safe = sanitizer.feed(text_part)
            if safe:
                self.events.put({"type": "chat_chunk", "text": safe})

        def on_warning(msg: str) -> None:
            safe_msg = sanitize_untrusted(msg, 300, 300)
            warnings_seen.append(safe_msg)
            self.events.put({
                "type": "chat_warning",
                "text": f"\n[stream warning] {safe_msg}\n",
            })

        def worker():
            try:
                meta = client.stream_chat(body, cancel_event, on_delta,
                                          on_warning=on_warning,
                                          on_reasoning=on_reasoning)
                tail = reasoning_sanitizer.finish()
                if tail:
                    self.events.put({"type": "chat_reasoning", "text": tail})
                tail = sanitizer.finish()
                if tail:
                    self.events.put({"type": "chat_chunk", "text": tail})
                now = self.clock()
                elapsed_decode = max(
                    0.001, (now - start) - (first_tokens[0] or (now - start)))
                total_tokens = meta.get("completion_tokens")
                reasoning_chars = int(meta.get("reasoning_chars") or 0)
                reasoning_est = (max(1, (reasoning_chars + 3) // 4)
                                 if reasoning_chars else None)
                reasoning_tokens = meta.get("reasoning_tokens")
                if not isinstance(reasoning_tokens, int) or reasoning_tokens < 0:
                    reasoning_tokens = reasoning_est
                if (isinstance(total_tokens, int) and total_tokens > 0 and
                        reasoning_tokens is not None):
                    visible_tokens = max(0, total_tokens - reasoning_tokens)
                elif (isinstance(total_tokens, int) and total_tokens > 0 and
                      not reasoning_chars):
                    visible_tokens = total_tokens
                elif output_chars[0]:
                    visible_tokens = max(1, (output_chars[0] + 3) // 4)
                else:
                    visible_tokens = 0
                if (reasoning_tokens is not None and reasoning_tokens > 0 and
                        isinstance(total_tokens, int) and total_tokens >= reasoning_tokens and
                        visible_tokens == 0 and output_chars[0] > 0):
                    visible_tokens = 1
                speed = (visible_tokens / elapsed_decode
                         if (visible_tokens and output_chars[0]) else None)
                meta.update(meta_box)
                meta["visible_tokens"] = visible_tokens
                meta["reasoning_tokens"] = reasoning_tokens
                meta["completion_tokens"] = total_tokens
                meta["decode_tokens_per_second"] = (round(speed, 2)
                                                    if speed is not None else None)
                meta["output_chars"] = output_chars[0]
                if not output_chars[0] and reasoning_chars:
                    meta["reasoning_only_warned"] = any(
                        "reasoning only" in w for w in warnings_seen)
                if assistant_parts:
                    self.chat_messages.append({
                        "role": "assistant",
                        "content": sanitize_untrusted(
                            "".join(assistant_parts), MAX_INPUT_CHARS,
                            MAX_INPUT_CHARS),
                    })
                    self.chat_messages = self.chat_messages[-MAX_CHAT_HISTORY_MESSAGES:]
                self.events.put({"type": "chat_done", "meta": meta})
            except ChatCancelled:
                tail = reasoning_sanitizer.finish()
                if tail:
                    self.events.put({"type": "chat_reasoning", "text": tail})
                tail = sanitizer.finish()
                if tail:
                    self.events.put({"type": "chat_chunk", "text": tail})
                self.events.put({
                    "type": "chat_done",
                    "meta": {"cancelled": True,
                             "first_token_seconds": first_tokens[0],
                             "decode_tokens_per_second": None,
                             "completion_tokens": None}})
            except Exception as exc:
                self.events.put({
                    "type": "chat_done",
                    "meta": {"error": sanitize_untrusted(str(exc), 400, 400),
                             "first_token_seconds": first_tokens[0],
                             "decode_tokens_per_second": None,
                             "completion_tokens": None}})
            finally:
                try:
                    client.close()
                except Exception:
                    pass
                if self.chat_client is client:
                    self.chat_client = None

        thread = threading.Thread(target=worker, daemon=True,
                                  name="tui-chat-stream")
        self.chat_worker = thread
        self.worker_threads.append(thread)
        thread.start()

    def run_benchmark(self) -> None:
        if self.benchmark_in_progress:
            self._set_notice("A benchmark is already running; wait for it to finish.",
                             "info")
            return
        endpoint = self.endpoint()
        if endpoint is None:
            self._set_notice("Benchmark unavailable: no valid loopback endpoint.",
                             "error")
            return
        state, _reason = self.status_summary()
        session = (self.status_doc or {}).get("session") if isinstance(
            self.status_doc, dict) else {}
        live = bool(isinstance(session, dict) and session.get("live"))
        if self.stop_in_progress or state == "STOPPING":
            self._set_notice("Benchmark unavailable while stopping.", "warning")
            return
        if state != "READY" or not live:
            self._set_notice(
                f"Benchmark unavailable: session is {state}, not READY/running. "
                "Start the session and wait for READY.", "warning")
            return
        model = self.model_id()
        if not model or model == "unknown":
            model = "default"
        self.benchmark_in_progress = True
        self.benchmark_cancel_event = threading.Event()
        cancel_event = self.benchmark_cancel_event
        self._set_notice(
            f"Running light benchmark ({BENCHMARK_DEFAULT_MAX_TOKENS} max tokens) "
            "against the loopback endpoint...", "info")

        def worker():
            try:
                result = run_benchmark_suite(
                    endpoint, model=model,
                    max_tokens=BENCHMARK_DEFAULT_MAX_TOKENS,
                    timeout=BENCHMARK_DEFAULT_TIMEOUT,
                    cancel_event=cancel_event)
                self.events.put({"type": "bench_done", "result": result})
            except Exception as exc:
                self.events.put({
                    "type": "bench_done",
                    "result": {"ok": False,
                               "error": sanitize_untrusted(str(exc), 300, 300)},
                })

        thread = threading.Thread(target=worker, daemon=True,
                                  name="tui-benchmark")
        self.worker_threads.append(thread)
        thread.start()

    def request_quit(self) -> None:
        if self.screen != "confirm_quit":
            self.previous_screen = self.screen
        self.screen = "confirm_quit"
        self.input_buffer = ""
        self.line_buffer = ""
        self._dirty = True

    def quit_keep_running(self) -> None:
        self.exit_reason = "quit_keep_running"
        self._running = False

    def quit_cancel(self) -> None:
        self.screen = (self.previous_screen
                       if self.previous_screen != "confirm_quit" else "home")
        self.input_buffer = ""
        self.line_buffer = ""
        self._dirty = True

    def quit_with_stop(self) -> None:
        self.screen = "quitting_stop"
        self.input_buffer = ""
        self.line_buffer = ""
        if self.stop_in_progress:
            self.quit_after_stop = True
            self._set_notice("Stop already in progress; waiting for verified "
                             "teardown before exit...", "warning")
            self._dirty = True
            return
        self.trigger_stop(quit_after=True)

    # ── input handling ───────────────────────────────────────────────────

    def _handle_ansi_chunk(self, chunk: str) -> None:
        """Split ANSI input into keys and CSI/SS3 escape sequences."""
        buf = self._input_escape_buffer + chunk
        self._input_escape_buffer = ""
        i = 0
        while i < len(buf):
            ch = buf[i]
            if ch != "\x1b":
                self._handle_key(ch)
                i += 1
                continue
            if i + 1 >= len(buf):
                # A lone ESC (standalone Esc key) is handled immediately.
                self._handle_key("\x1b")
                i += 1
                continue
            nxt = buf[i + 1]
            if nxt == "[":
                # Legacy X10 mouse report: ESC [ M Cb Cx Cy.
                if i + 2 < len(buf) and buf[i + 2] == "M":
                    if i + 6 <= len(buf):
                        self._handle_escape_sequence(buf[i:i + 6])
                        i += 6
                        continue
                    self._input_escape_buffer = buf[i:]
                    break
                j = i + 2
                while j < len(buf) and not ("@" <= buf[j] <= "~"):
                    j += 1
                if j < len(buf):
                    self._handle_escape_sequence(buf[i:j + 1])
                    i = j + 1
                    continue
                self._input_escape_buffer = buf[i:]
                break
            if nxt == "O":
                if i + 2 < len(buf):
                    self._handle_escape_sequence(buf[i:i + 3])
                    i += 3
                    continue
                self._input_escape_buffer = buf[i:]
                break
            # Alt+key or double Esc: treat ESC as standalone Esc and process
            # the following character normally.
            self._handle_key("\x1b")
            i += 1

    def _handle_escape_sequence(self, seq: str) -> None:
        if self.screen == "quitting_stop":
            return
        if self.screen == "chat":
            self._handle_chat_escape(seq)
        # Other screens ignore navigation sequences (their keys are direct).

    def _chat_mouse_button(self, button: int) -> None:
        if not (button & 64):
            return
        low = button & 3
        if low == 0:
            self.chat_scroll_lines(3)
        elif low == 1:
            self.chat_scroll_lines(-3)

    def _handle_chat_escape(self, seq: str) -> None:
        if seq.startswith("\x1b[M") and len(seq) >= 6:
            self._chat_mouse_button(ord(seq[3]) - 32)
            return
        if seq.startswith("\x1b[<") and seq.endswith(("M", "m")):
            parts = seq[3:-1].split(";")
            if len(parts) == 3 and parts[0].isdigit():
                self._chat_mouse_button(int(parts[0]))
            return
        if seq in ("\x1bOA", "\x1b[A"):
            self.chat_scroll_lines(1)
            return
        if seq in ("\x1bOB", "\x1b[B"):
            self.chat_scroll_lines(-1)
            return
        if seq in ("\x1bOH", "\x1b[H", "\x1b[1~", "\x1b[7~"):
            self.chat_scroll_home()
            return
        if seq in ("\x1bOF", "\x1b[F", "\x1b[4~", "\x1b[8~"):
            self.chat_scroll_end()
            return
        if seq in ("\x1b[5~",):
            self.chat_scroll_page(1)
            return
        if seq in ("\x1b[6~",):
            self.chat_scroll_page(-1)
            return
        if seq.startswith("\x1b[") and len(seq) >= 3:
            final = seq[-1]
            if final == "A":
                self.chat_scroll_lines(1)
            elif final == "B":
                self.chat_scroll_lines(-1)
            elif final == "H":
                self.chat_scroll_home()
            elif final == "F":
                self.chat_scroll_end()
            elif final == "~":
                param = seq[2:-1].split(";")[0]
                if param == "5":
                    self.chat_scroll_page(1)
                elif param == "6":
                    self.chat_scroll_page(-1)
                elif param in ("1", "7"):
                    self.chat_scroll_home()
                elif param in ("4", "8"):
                    self.chat_scroll_end()

    def handle_input_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        if self.terminal.ansi:
            self._handle_ansi_chunk(chunk)
        else:
            for ch in chunk:
                if ch == "\x18":
                    self.trigger_stop()
                    continue
                if ch == "\x03":
                    self.request_quit()
                    continue
                self.line_buffer += ch
                while "\n" in self.line_buffer or "\r" in self.line_buffer:
                    candidates = [i for i in (self.line_buffer.find("\n"),
                                              self.line_buffer.find("\r"))
                                  if i >= 0]
                    idx = min(candidates)
                    line = self.line_buffer[:idx]
                    rest = self.line_buffer[idx + 1:]
                    if self.line_buffer[idx] == "\r" and rest.startswith("\n"):
                        rest = rest[1:]
                    self.line_buffer = rest
                    self._handle_line(line)
        self._dirty = True

    def _handle_key(self, ch: str) -> None:
        if ch == "\x18":  # Ctrl-X: global Stop from every screen
            self.trigger_stop()
            return
        if self.screen == "quitting_stop":
            # Dedicated stop-before-quit screen owns the flow until teardown
            # verifies (or fails) and the UI exits automatically.
            return
        if ch == "\x03":  # Ctrl-C in raw mode: deliberate quit confirmation
            self.request_quit()
            return
        if self.screen.startswith("settings"):
            self._handle_settings_key(ch)
            return
        if self.screen == "confirm_quit":
            if ch in ("\r", "\n", "k", "K"):
                self.quit_keep_running()
            elif ch in ("s", "S"):
                self.quit_with_stop()
            elif ch in ("c", "C", "\x1b"):
                self.quit_cancel()
            return
        if self.screen == "confirm_start":
            if ch in ("y", "Y"):
                self.confirm_start_yes()
            elif ch in ("n", "N", "\r", "\n", "\x1b"):
                self.cancel_confirm_start()
            elif ch in ("3", "s", "S"):
                self.trigger_stop()
            return
        if self.screen == "chat":
            if ch in ("\r", "\n"):
                text = self.input_buffer
                self.input_buffer = ""
                self.submit_chat(text)
            elif ch in ("\x7f", "\b"):
                self.input_buffer = self.input_buffer[:-1]
            elif ch == "\x1b":
                if self.chat_in_progress:
                    self.cancel_chat()
                    self._set_notice("Cancelling chat stream...", "info")
                else:
                    self.leave_chat()
            elif ch == "\t":
                pass
            elif ord(ch) >= 0x20 and ch != "\x7f":
                if len(self.input_buffer) < MAX_INPUT_CHARS:
                    cleaned = sanitize_untrusted(ch, 4, 4)
                    if cleaned:
                        self.input_buffer += cleaned
            return
        # home screen
        if ch == "1":
            self.request_start()
        elif ch == "2":
            self.open_chat()
        elif ch in ("3", "s", "S"):
            self.trigger_stop()
        elif ch == "4":
            self.copy_endpoint()
        elif ch == "5":
            self.retry_auth()
        elif ch == "6":
            self.foreground_verify()
        elif ch == "7":
            self.open_settings()
        elif ch == "8":
            self.run_benchmark()
        elif ch in ("r", "R"):
            self.refresh_all()
            self._set_notice("Refreshing status, cost, config and auth...", "info")
        elif ch in ("q", "Q"):
            self.request_quit()

    def _handle_line(self, line: str) -> None:
        value = line.strip()
        lower = value.lower()
        if self.screen == "quitting_stop":
            return
        if self.screen.startswith("settings"):
            self._handle_settings_line(line)
            self._dirty = True
            return
        if self.screen == "confirm_quit":
            if lower in ("", "k", "keep"):
                self.quit_keep_running()
            elif lower in ("s", "stop"):
                self.quit_with_stop()
            elif lower in ("c", "cancel"):
                self.quit_cancel()
            return
        if self.screen == "confirm_start":
            if lower in ("y", "yes"):
                self.confirm_start_yes()
            elif lower in ("3", "s", "stop"):
                self.trigger_stop()
            else:
                self.cancel_confirm_start()
            return
        if self.screen == "chat":
            if lower == "/stop":
                self.trigger_stop()
            elif lower == "/back":
                self.leave_chat()
            elif lower == "/quit":
                self.request_quit()
            elif lower == "/cancel":
                self.cancel_chat()
                self._set_notice("Cancelling chat stream...", "info")
            elif lower in ("/up", "/scroll"):
                self.chat_scroll_lines(1)
            elif lower == "/down":
                self.chat_scroll_lines(-1)
            elif lower in ("/pgup", "/pageup"):
                self.chat_scroll_page(1)
            elif lower in ("/pgdown", "/pagedown"):
                self.chat_scroll_page(-1)
            elif lower in ("/top", "/home"):
                self.chat_scroll_home()
            elif lower in ("/bottom", "/latest", "/end"):
                self.chat_scroll_end()
            else:
                self.input_buffer = line
                self.submit_chat(line)
                self.input_buffer = ""
            return
        if lower in ("1", "start"):
            self.request_start()
        elif lower in ("2", "chat"):
            self.open_chat()
        elif lower in ("3", "s", "stop"):
            self.trigger_stop()
        elif lower in ("4", "copy"):
            self.copy_endpoint()
        elif lower in ("5", "retry", "auth"):
            self.retry_auth()
        elif lower in ("6", "verify", "foreground"):
            self.foreground_verify()
        elif lower in ("7", "setup", "settings"):
            self.open_settings()
        elif lower in ("8", "bench", "benchmark", "speed", "speedtest"):
            self.run_benchmark()
        elif lower in ("r", "refresh"):
            self.refresh_all()
            self._set_notice("Refreshing status, cost, config and auth...", "info")
        elif lower in ("q", "quit", "exit"):
            self.request_quit()

    # ── rendering ────────────────────────────────────────────────────────

    # ── layout helpers ──────────────────────────────────────────────────

    def _layout_cols(self, cols=None) -> int:
        if cols is None:
            cols, _rows = self.terminal.size()
        return max(38, min(int(cols), MAX_SECTION_WIDTH))

    def _section_entry(self, title: str, cols: int, group: str = "normal") -> tuple:
        width = max(30, min(int(cols), MAX_SECTION_WIDTH))
        prefix = f"{SECTION_RULE_CHAR * 2} {title} "
        fill = max(2, width - len(prefix))
        return ("section", prefix + SECTION_RULE_CHAR * fill, group)

    def _field_entries(self, label: str, value, cols: int, *,
                       style: str = "", group: str = "normal") -> list:
        prefix = "  " + label.ljust(FIELD_LABEL_WIDTH) + " "
        safe = _safe(value, 1000)
        width = max(12, int(cols) - len(prefix))
        chunks = _wrap_plain(safe, width)
        return [
            (style, ((prefix if idx == 0 else " " * len(prefix)) + chunk).rstrip(),
             group)
            for idx, chunk in enumerate(chunks)
        ]

    def _indented_entries(self, text, cols: int, *, style: str = "",
                          indent: int = 4, group: str = "normal") -> list:
        pad = " " * indent
        chunks = _wrap_plain(_safe(text, 1000), max(12, int(cols) - indent))
        return [(style, (pad + chunk).rstrip(), group) for chunk in chunks]

    def _state_style(self, state: str) -> str:
        if state in ("READY", "STOPPED"):
            return "good"
        if state == "ERROR":
            return "error"
        if state in ("STARTING", "STOPPING", "DEGRADED"):
            return "warn"
        return "dim"

    def _notice_entries(self, cols: int) -> list:
        if not self.notice:
            return []
        kind = self.notice_kind if self.notice_kind in (
            "info", "warning", "error") else "info"
        entries = [self._section_entry("NOTICE", cols, "essential")]
        entries.extend(self._indented_entries(
            f"[{kind}] {self.notice}", cols,
            style=f"notice_{kind}", indent=2, group="essential"))
        return entries

    def _action_input_entries(self, cols: int, *, how_ansi: str,
                              how_plain: str, input_label: str = "Action",
                              ansi_buffer: bool = False) -> list:
        entries = [self._section_entry("ACTION INPUT", cols, "essential")]
        if self.terminal.ansi:
            how = how_ansi
            typed = _safe(self.input_buffer, 80) if ansi_buffer else ""
        else:
            how = how_plain
            typed = _safe(self.line_buffer, 80)
        entries += self._indented_entries(how, cols, indent=2,
                                          style="dim", group="essential")
        entries.append(("input",
                        f"  {input_label}: [ {typed if typed else '_'} ]",
                        "essential"))
        return entries

    def _action_entries(self, cols: int) -> list:
        disabled = self.start_disabled_reason()
        start_label = "Start session"
        if disabled:
            short = {
                "auth not verified": "auth",
                "Start already in progress": "busy",
                "Stop is in progress": "stopping",
            }.get(disabled)
            if short is None:
                if disabled.startswith("session is "):
                    short = _safe(disabled.split(" ", 2)[-1], 20)
                else:
                    short = "disabled"
            start_label += f" [disabled: {short}]"
        stop_label = "Stop session (verified teardown)"
        if self.stop_in_progress:
            stop_label += " [stopping]"
        settings_disabled = self.settings_disabled_reason()
        settings_label = "Settings (plan/GPU/model/limits)"
        if settings_disabled:
            short_settings = {
                "start in progress": "busy",
                "stop in progress": "stopping",
                "session is running": "live",
                "status not loaded yet": "loading",
            }.get(settings_disabled)
            if short_settings is None:
                if settings_disabled.startswith("session is "):
                    short_settings = settings_disabled.split(" ", 2)[-1]
                elif settings_disabled.startswith("session state is "):
                    short_settings = settings_disabled.split(" is ", 1)[-1]
                else:
                    short_settings = "disabled"
            settings_label += f" [disabled: {short_settings}]"
        bench_label = "Speed check (light benchmark)"
        if self.benchmark_in_progress:
            bench_label += " [running]"
        items = [
            ("1", start_label),
            ("2", "Open chat"),
            ("3", stop_label),
            ("4", "Copy endpoint"),
            ("5", "Retry auth check (read-only)"),
            ("6", "Foreground verify auth"),
            ("7", settings_label),
            ("8", bench_label),
            ("r", "Refresh status/cost/auth"),
            ("q", "Quit (keep running default or Stop)"),
        ]
        cells = [f"{key} {label}" for key, label in items]
        rows = [(cells[i], cells[i + 1] if i + 1 < len(cells) else "")
                for i in range(0, len(cells), 2)]
        left_w = max(len(left) for left, _right in rows)
        right_w = max(len(right) for _left, right in rows)
        gap = 3
        entries = []
        if 2 + left_w + gap + right_w <= int(cols):
            for lcell, rcell in rows:
                line = ("  " + lcell.ljust(left_w) + " " * gap + rcell).rstrip()
                entries.append(("", line, "essential"))
        else:
            for cell in cells:
                entries.append(("", _safe("  " + cell, int(cols)), "essential"))
        entries.append(("dim",
                        "  Ctrl-X = Stop session from any screen (verified teardown)",
                        "hint"))
        return entries

    # ── screen entries ──────────────────────────────────────────────────

    def _confirm_quit_entries(self, cols: int) -> list:
        entries = [
            ("title", "Colab Controller — Terminal UI", "essential"),
            ("warning", "[WARNING] " + BILLING_WARNING, "essential"),
            self._section_entry("QUIT CONFIRMATION", cols, "essential"),
            ("warn", "  Quit Colab Controller?", "essential"),
            ("warn", "  The session may still be running and billing.", "essential"),
            ("", "  k / Enter  Keep running and exit (default)", "essential"),
            ("", "  s          Stop session, verify teardown, then exit", "essential"),
            ("", "  c / Esc    Cancel and return", "essential"),
        ]
        entries.extend(self._action_input_entries(
            cols,
            how_ansi=("How: press a key (k, s, or c); it runs immediately on "
                      "this terminal."),
            how_plain=("How: type k, s, or c (or keep/stop/cancel), then "
                       "press Enter.")))
        entries.extend(self._notice_entries(cols))
        return entries

    def _confirm_start_entries(self, cols: int) -> list:
        plan = self.current_plan()
        plan_text = ("Free-shaped (account-dependent CU metering)" if plan.get("free")
                     else f"Paid profile ({_safe(plan.get('gpu') or '?', 30)})")
        entries = [
            ("title", "Colab Controller — Terminal UI", "essential"),
            ("warning", "[WARNING] " + BILLING_WARNING, "essential"),
            self._section_entry("START CONFIRMATION", cols, "essential"),
        ]
        entries += self._field_entries("Plan:", plan_text, cols, group="essential")
        entries += self._field_entries("Model:", self.profile_text(), cols,
                                       group="essential")
        if plan.get("free"):
            entries += self._indented_entries(
                "Free-shaped profile: requests a 12 GB T4 (no High-RAM shape).",
                cols, indent=2, group="essential")
            entries += self._indented_entries(
                "CU metering depends on your Colab account; verify with "
                "`colab usage` before/after Start.",
                cols, indent=2, group="essential")
            entries += self._indented_entries(
                "Warning: Google Colab may stop the Free-shaped VM without "
                "warning; save work often and verify teardown.", cols,
                indent=2, style="warn", group="essential")
        else:
            entries += self._indented_entries(
                "Paid start: provisioning a paid Colab GPU may consume compute units.",
                cols, indent=2, style="warn", group="essential")
            entries += self._indented_entries(
                "Budgets are local per-session thresholds: soft warns only; hard "
                "auto-stops this session; each new session starts at 0; history "
                "ledger is not counted. Not a guaranteed account cap.", cols,
                indent=2, group="essential")
            next_action = (self.cost_doc or {}).get("next_action") if isinstance(
                self.cost_doc, dict) else None
            if isinstance(next_action, dict) and next_action.get("text"):
                entries += self._indented_entries(
                    next_action.get("text"), cols, indent=2, style="dim",
                    group="essential")
        entries += [
            ("", "  Confirm?  y = Start   n / Enter / Esc = Cancel (default No)",
             "essential"),
            ("", "  Global Stop: Ctrl-X or 3", "essential"),
        ]
        entries.extend(self._action_input_entries(
            cols,
            how_ansi=("How: press y to Start, or n / Enter / Esc to Cancel "
                      "(default No)."),
            how_plain=("How: type y then Enter to Start, or n then Enter to "
                       "Cancel (default No).")))
        entries.extend(self._notice_entries(cols))
        return entries

    def _chat_input_line(self, cols: int) -> str:
        prefix = f"  Chat input ({len(self.input_buffer)}/{MAX_INPUT_CHARS}): "
        suffix = "_"
        width = min(int(cols), MAX_SECTION_WIDTH)
        max_text = max(8, width - len(prefix) - len(suffix))
        text = _safe(self.input_buffer, MAX_INPUT_CHARS)
        if len(text) > max_text:
            text = ("\u2026" + text[-(max_text - 1):]
                    if max_text > 1 else text[-1:])
        return prefix + text + suffix

    def _chat_bottom_rule(self, cols: int, total: int, start: int,
                          end: int, viewport_rows: int) -> tuple:
        width = min(int(cols), MAX_SECTION_WIDTH)
        if total <= viewport_rows:
            return ("dim", SECTION_RULE_CHAR * width, "normal")
        if self.chat_follow_tail:
            style = "dim"
            label = (f"── latest · lines {start + 1}-{end}/{total} · "
                     "Up/PgUp scroll ")
        else:
            style = "warn"
            more = "new below · " if end < total else ""
            label = (f"── scrolled up · lines {start + 1}-{end}/{total} · "
                     f"{more}End=latest ")
        if len(label) >= width:
            return (style, label[:width], "normal")
        return (style, label + SECTION_RULE_CHAR * (width - len(label)),
                "normal")

    def _chat_entries(self, cols: int) -> list:
        state, _reason = self.status_summary()
        endpoint = self.endpoint()
        live, live_label = self.endpoint_live_status()
        width = int(cols)
        _cols, rows = self.terminal.size()
        height = max(5, rows - 1)
        wrap_width = self._chat_wrap_width(cols)
        wrapped = []
        for raw in self.chat_scrollback:
            wrapped.extend(_wrap_chat_line(raw, wrap_width))
        total = len(wrapped)

        header = [
            ("title", "Colab Controller — Terminal UI", "normal"),
        ]
        for piece in _wrap_plain(CHAT_BILLING_WARNING, max(12, width)):
            header.append(("warning", piece, "normal"))
        header.append(self._section_entry("CHAT", cols, "normal"))
        header += self._field_entries(
            "Session:", f"{state}  ·  Model: {self.profile_text()}", cols,
            group="normal")
        header += self._field_entries(
            "Endpoint:", f"{endpoint or 'unavailable'}  {live_label}", cols,
            style="good" if live else "warn", group="normal")
        header += self._field_entries("Model ID:", self.model_id(), cols,
                                      group="normal")
        hint_entries = self._indented_entries(
            ENDPOINT_SELECT_HINT, cols, style="dim", indent=4,
            group="normal")

        footer = []
        if self.chat_in_progress:
            footer += self._indented_entries(
                "Streaming... (Esc cancels; Ctrl-X Stop global)", cols,
                style="warn", indent=2, group="normal")
        elif self.chat_stats:
            footer += self._indented_entries(
                "Last response: " + self.chat_stats, cols, indent=2,
                group="normal")
        footer.append(self._section_entry("CHAT INPUT", cols, "normal"))
        footer += self._indented_entries(
            "How: type a message and press Enter to send.", cols,
            indent=2, style="dim", group="normal")
        footer.append(("input", self._chat_input_line(cols), "normal"))
        if self.terminal.ansi:
            keys_text = ("Keys: Enter send | Up/Down PgUp/PgDn | Home/End | "
                         "Esc back | Ctrl-X Stop")
        else:
            keys_text = ("Commands: /up /down /pgup /pagedown /top /bottom | "
                         "/back | /stop | /quit")
        footer += self._indented_entries(keys_text, cols, indent=2,
                                         style="dim", group="normal")
        footer += self._notice_entries(cols)

        rule = ("dim",
                SECTION_RULE_CHAR * min(int(cols), MAX_SECTION_WIDTH),
                "normal")

        def viewport_for(head):
            return height - len(head) - 2 - len(footer)

        head = header + hint_entries
        if viewport_for(head) < 3:
            head = header
        avail = viewport_for(head)
        viewport_rows = max(1, avail)

        if total == 0:
            view = []
            start = end = 0
        else:
            max_start = max(0, total - viewport_rows)
            if self.chat_follow_tail or total <= viewport_rows:
                self.chat_follow_tail = True
                start = max_start
            else:
                start = max(0, min(int(self.chat_scroll_top or 0), max_start))
                self.chat_scroll_top = start
            end = min(total, start + viewport_rows)
            view = wrapped[start:end]
        self._chat_view_rows = viewport_rows
        self._chat_total_wrapped = total

        entries = list(head)
        entries.append(rule)
        if not view:
            view = ["(no messages yet)"]
        shown = view[:viewport_rows]
        for line in shown:
            entries.append(("", ("  " + line).rstrip() if line else "",
                            "normal"))
        for _ in range(max(0, viewport_rows - len(shown))):
            entries.append(("", "", "normal"))
        entries.append(self._chat_bottom_rule(
            cols, total, start, end, viewport_rows))
        entries += footer
        return entries

    def _quitting_stop_entries(self, cols: int) -> list:
        state, reason = self.status_summary()
        entries = [
            ("title", "Colab Controller — Terminal UI", "essential"),
            ("warning", "[WARNING] " + BILLING_WARNING, "essential"),
            self._section_entry("STOPPING SESSION", cols, "essential"),
        ]
        entries += self._indented_entries(
            "Stopping session and verifying teardown before exit...",
            cols, indent=2, style="warn", group="essential")
        entries += self._indented_entries(
            "Waiting for verified teardown; the TUI will exit automatically "
            "when confirmed.", cols, indent=2, group="essential")
        state_text = state if (not reason or reason == state) else f"{state} ({reason})"
        entries += self._field_entries("State:", state_text, cols,
                                       style=self._state_style(state), group="normal")
        op_text = (f"{_safe(self.active_operation_id or 'none', 80)}  ·  "
                   f"Last event: {_safe(self.last_event_at or 'none', 30)}")
        entries += self._field_entries("Operation:", op_text, cols, group="optional")
        if self.operation_progress or self.operation_is_running():
            entries.append(self._progress_header_entry(cols, state=state))
            entries.extend(self._progress_entries(cols))
        entries.append(self._section_entry("ACTION INPUT", cols, "essential"))
        entries += self._indented_entries(
            "How: no input is needed here; keys are ignored while teardown "
            "is verified. The TUI exits automatically when confirmed.",
            cols, indent=2, style="dim", group="essential")
        entries.append(("input",
                        "  Action: [ locked — stopping, exiting automatically ]",
                        "essential"))
        return entries

    def _home_entries(self, cols: int) -> list:
        state, reason = self.status_summary()
        status_doc = self.status_doc if isinstance(self.status_doc, dict) else {}
        session = status_doc.get("session") if isinstance(
            status_doc.get("session"), dict) else {}
        tunnel = status_doc.get("tunnel") if isinstance(
            status_doc.get("tunnel"), dict) else {}
        plan = self.current_plan()
        plan_text = ("Free-shaped (account-dependent CU metering)" if plan.get("free")
                     else f"Paid profile ({_safe(plan.get('gpu') or '?', 30)})")
        entries = [
            ("title", "Colab Controller — Terminal UI", "essential"),
            ("warning", "[WARNING] " + BILLING_WARNING, "essential"),
            self._section_entry("STATUS", cols, "normal"),
        ]
        state_text = state if (not reason or reason == state) else f"{state} ({reason})"
        entries += self._field_entries("State:", state_text, cols,
                                       style=self._state_style(state), group="normal")
        session_text = (
            f"{_safe(session.get('name') or 'unknown', 80)} "
            f"{'running' if session.get('live') else 'not running'} · "
            f"tunnel {'up' if tunnel.get('up') else 'down'} · "
            f"engine {self.format_engine()}")
        entries += self._field_entries("Session:", session_text, cols, group="normal")
        if state == "ERROR" and reason == "TEARDOWN_UNVERIFIED":
            interval = max(1, int(self.poll_interval or DEFAULT_POLL_INTERVAL))
            entries += self._field_entries(
                "Next:", f"press r to refresh now (auto-refresh checks every "
                f"~{interval}s); if still unverified after a few minutes, run "
                "`colab usage` (0 active assignments) and `colab sessions` "
                "(no sessions listed) to confirm stopped, or `colabctl down --all`.",
                cols, style="warn", group="normal")
        auth_status, auth_detail, auth_cmd = self.auth_summary()
        entries += self._field_entries(
            "Auth:", f"{auth_status} — {auth_detail}", cols,
            style="good" if self.auth_authenticated() else "warn", group="normal")
        if not self.auth_authenticated():
            guidance = (f"Run `{auth_cmd}` in a separate terminal, sign in, then "
                        "select 5 Retry auth.")
            if auth_status == "AUTH_UNKNOWN":
                guidance += (" If AUTH_UNKNOWN persists, select 6 Foreground verify "
                             "auth (`colabctl auth --verify`).")
            entries += self._field_entries("Next:", guidance, cols,
                                           style="warn", group="extra")
        entries.append(self._section_entry("CONNECTION", cols, "normal"))
        entries += self._field_entries(
            "Endpoint:", self.endpoint() or "unavailable (invalid/missing TUNNEL_PORT)",
            cols, group="essential")
        live, live_label = self.endpoint_live_status()
        entries.append(("good" if live else "warn",
                        " " * (2 + FIELD_LABEL_WIDTH + 1) + _safe(live_label, 200),
                        "essential"))
        entries += self._field_entries("Model ID:", self.model_id(), cols,
                                       group="essential")
        entries += self._indented_entries(ENDPOINT_SELECT_HINT, cols,
                                          style="dim", indent=4, group="hint")
        entries += self._field_entries(
            "Auth command:", f"{auth_cmd}  (run in a separate terminal)",
            cols, group="normal")
        entries.append(self._section_entry("USAGE", cols, "normal"))
        entries += self._field_entries("Model:", self.profile_text(), cols,
                                       group="normal")
        entries += self._field_entries("Plan:", plan_text, cols, group="normal")
        cost_main, cost_note = self.format_cost_parts()
        entries += self._field_entries("Cost:", cost_main, cols, group="normal")
        entries += self._field_entries("", cost_note, cols, style="dim",
                                       group="normal")
        budget_rule = (
            "Free-shaped — no local CU budget gate or soft/hard limits; "
            "metering depends on account"
            if plan.get("free") else
            "per-session CU caps — soft = warning only; hard = auto-stop "
            "threshold; each new session starts at 0")
        entries += self._field_entries("Budget rules:", budget_rule, cols,
                                       group="normal")
        if plan.get("free"):
            entries += self._indented_entries(
                "Warning: Google Colab may stop the Free-shaped VM without "
                "warning; save work often and verify teardown with "
                "`colab usage`.", cols, style="warn", indent=2,
                group="essential")
        alert = self._budget_alert()
        if alert:
            alert_style, alert_text = alert
            entries += self._indented_entries(
                f"Warning: {alert_text}", cols, style=alert_style, indent=2,
                group="essential")
        entries += self._field_entries("Time left:", self.format_time_left(), cols,
                                       group="normal")
        entries.append(self._section_entry("ACTIVITY", cols, "normal"))
        op_text = (f"{_safe(self.active_operation_id or 'none', 80)}  ·  "
                   f"Last event: {_safe(self.last_event_at or 'none', 30)}")
        entries += self._field_entries("Operation:", op_text, cols, group="optional")
        if self.operation_progress or self.operation_is_running():
            entries.append(self._progress_header_entry(cols, state=state))
            entries.extend(self._progress_entries(cols))
        entries.append(self._section_entry("ACTIONS", cols, "essential"))
        entries.extend(self._action_entries(cols))
        entries.extend(self._action_input_entries(
            cols,
            how_ansi=("How: type an action number or key (1-8, r, q); it runs "
                      "immediately on this terminal."),
            how_plain=("How: type an action number or key (for example 1 or start), "
                       "then press Enter.")))
        entries.extend(self._notice_entries(cols))
        return entries

    def _settings_screen(self, title: str, body: list, cols: int, *,
                         how_ansi: str, how_plain: str,
                         text_input: bool = False) -> list:
        entries = [
            ("title", "Colab Controller — Terminal UI", "normal"),
            ("warning", "[WARNING] " + BILLING_WARNING, "normal"),
            self._section_entry(title, cols, "normal"),
        ]
        entries.extend(body)
        entries.extend(self._action_input_entries(
            cols, how_ansi=how_ansi, how_plain=how_plain,
            input_label="Input" if text_input else "Action",
            ansi_buffer=text_input))
        entries.extend(self._notice_entries(cols))
        return entries

    def _settings_option_lines(self, rows: list, cols: int) -> list:
        cells = [(left, right) for left, right in rows]
        left_w = max(len(left) for left, _right in cells)
        lines = []
        for left, right in cells:
            text = ("  " + left.ljust(left_w)
                    + (("   " + right) if right else "")).rstrip()
            lines.append(("", _safe(text, cols), "essential"))
        return lines

    def _settings_context_text(self, context: int) -> str:
        if context % 1024 == 0:
            return f"{context // 1024}K ({context})"
        return str(context)

    def _settings_entries(self, cols: int) -> list:
        draft = self.settings_draft or self._initial_settings_draft()
        if self.screen == "settings":
            plan_info = TUI_PLANS[draft["plan"]]
            budget_text = (
                "Free-shaped — no local CU soft/hard limits or budget gate; "
                "CU metering depends on your Colab account"
                if draft["plan"] == "free" else
                f"{draft['soft']} CU soft / {draft['hard']} CU hard per "
                "session — soft warns only; hard auto-stops this session; "
                "history ledger is not a limit")
            idle = (f"{draft['idle_min']}m" if draft["idle_min"] > 0
                    else "disabled")
            wall = f"{draft['max_session_min']}m"
            diff = self.settings_diff()
            body = []
            body += self._field_entries(
                "Account:", f"{plan_info['label']} — {plan_info['detail']}",
                cols, group="normal")
            body += self._field_entries(
                "Session:", f"{draft['session']} — Colab CLI session name "
                "(change in 1 Account type / GPU; applies next Start)", cols,
                group="normal")
            body += self._field_entries(
                "Model:", f"{draft['family']} / {draft['model']} @ context "
                f"{self._settings_context_text(draft['context'])}", cols,
                group="essential")
            vram_warning = _tui_vram_warning_for(draft)
            if vram_warning:
                body += self._indented_entries(
                    f"Warning: {vram_warning}.", cols, indent=2,
                    style="warn", group="normal")
            if draft.get("override_repo"):
                variant = draft.get("override_variant", "")
                label = (f"{draft['override_repo']} [{variant}]" if variant
                         else draft["override_repo"])
                if draft.get("override_sha256"):
                    label += f" · sha256 {draft['override_sha256'][:12]}…"
                else:
                    label += " · auto checksum"
                body += self._field_entries(
                    "Overlay:", f"{label} — uncensored/custom (unmeasured)",
                    cols, group="essential")
            body += self._field_entries("Budget:", budget_text, cols,
                                        group="normal")
            body += self._field_entries("Caps:", f"idle {idle} · wall {wall}",
                                        cols, group="normal")
            body += self._field_entries(
                "Pending:", f"{len(diff)} change(s) — choose 6 Review & apply"
                if diff else "none (choose an option below)", cols,
                group="normal")
            body += self._settings_option_lines([
                ("1 Account type / GPU", "4 CU budget"),
                ("2 Model / overlay", "5 Idle / wall caps"),
                ("3 Context", "6 Review & apply changes"),
                ("b / Esc Back to home (discard all changes)", ""),
            ], cols)
            return self._settings_screen(
                "SETTINGS", body, cols,
                how_ansi=("How: type 1-6; runs immediately. b/Esc = back "
                          "(discard changes)."),
                how_plain=("How: type 1-6, b/back, or esc/cancel (discard "
                           "changes), then press Enter."))
        if self.screen == "settings_account":
            body = []
            body += self._field_entries(
                "Current:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            body += self._field_entries(
                "Session:", f"{draft['session']} — Colab CLI session name "
                f"(default {DEFAULT_SESSION_NAME}, not tied to a model)",
                cols, group="normal")
            rows = []
            for idx, key in enumerate(("free", "paid-t4", "paid-l4"), 1):
                info = TUI_PLANS[key]
                mark = " [current]" if key == draft["plan"] else ""
                rows.append((idx, key, info, mark))
            for idx, key, info, mark in rows:
                body += self._indented_entries(
                    f"{idx} {info['label']}{mark} — {info['detail']}",
                    cols, indent=2, group="essential")
            body += self._indented_entries(
                "4 Change session name — Colab CLI session name (simple "
                "letters/digits/._-; neutral default colab-gpu; applies to "
                "next Start; stop an old-name session first)",
                cols, indent=2, group="essential")
            body.append(("", "  b Back to settings   Esc Cancel all changes",
                         "essential"))
            return self._settings_screen(
                "SETTINGS — ACCOUNT / GPU", body, cols,
                how_ansi="How: type 1-4; b = back; Esc = cancel all changes.",
                how_plain=("How: type 1-4 (or free/paid-t4/paid-l4/session), "
                           "b/back, or esc/cancel, then press Enter."))
        if self.screen == "settings_session_custom":
            body = []
            body += self._field_entries(
                "Current:", draft["session"], cols, group="normal")
            body += self._field_entries(
                "Format:", "simple name: starts with letter/digit then "
                "letters/digits/._- (max 64 chars); used by `colab ssh -s "
                "NAME` and `colab stop -s NAME`", cols, group="normal")
            body += self._field_entries(
                "Notes:", "Default is neutral colab-gpu (not tied to a model "
                "or GPU). The change applies to the next Start; it does not "
                "rename an already-running old session — stop that session "
                "first.", cols, group="normal")
            return self._settings_screen(
                "SETTINGS — SESSION NAME", body, cols,
                how_ansi=("How: type a session name; Enter = apply; Backspace "
                          "= edit; empty Enter = back; Esc = cancel all changes."),
                how_plain=("How: type a session name then press Enter (empty "
                           "Enter = back); Esc/cancel discards all changes."),
                text_input=True)
        if self.screen == "settings_family":
            families = self._settings_families()
            overlay_active = bool(draft.get("override_repo"))
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            body += self._field_entries(
                "Current:", f"{draft['family']} / {draft['model']}", cols,
                group="normal")
            if overlay_active:
                variant = draft.get("override_variant", "")
                overlay_label = draft["override_repo"] + (
                    f" [{variant}]" if variant else "")
                body += self._field_entries(
                    "Overlay:", f"{overlay_label} (unmeasured)", cols,
                    group="normal")
            if draft["plan"] == "free":
                body += self._indented_entries(
                    "Free-shaped: all families shown. A model is selectable "
                    "only if estimated weights+KV+overhead fit combined "
                    "12 GB RAM + 15 GiB VRAM (~27 GB); models larger than GPU "
                    "VRAM are allowed with a slower/unstable/OOM warning.",
                    cols, indent=2, style="warn", group="normal")
            for idx, family in enumerate(families, 1):
                note = TUI_FAMILY_NOTES.get(family, "")
                body += self._indented_entries(
                    f"{idx} {family}" + (f" — {note}" if note else ""),
                    cols, indent=2, group="essential")
            body += self._settings_option_lines([
                ("u Uncensored / abliterated catalog",
                 "c Custom HF GGUF overlay"),
                ("0 Clear overlay" + (" (active)" if overlay_active
                                      else " (none set)"),
                 "b Back to settings · Esc Cancel all"),
            ], cols)
            return self._settings_screen(
                "SETTINGS — MODEL FAMILY", body, cols,
                how_ansi=("How: type 1-8 for family; u = uncensored catalog; "
                          "c = custom overlay; 0 = clear overlay; b = back; "
                          "Esc = cancel all changes."),
                how_plain=("How: type a family number/id, u/uncensored, "
                           "c/custom, 0/clear, b/back, or esc/cancel, then "
                           "press Enter."))
        if self.screen == "settings_model":
            family = self.settings_family or draft["family"]
            models = self._settings_models(family)
            page_size = self._settings_model_page_size()
            pages = max(1, (len(models) + page_size - 1) // page_size)
            page = max(0, min(self.settings_page, pages - 1))
            start = page * page_size
            visible = models[start:start + page_size]
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            body += self._field_entries(
                "Family:", family, cols, group="normal")
            if draft["family"] == family:
                body += self._field_entries(
                    "Current:", f"{draft['model']} @ context "
                    f"{self._settings_context_text(draft['context'])}", cols,
                    group="normal")
            if draft.get("override_repo"):
                body += self._field_entries(
                    "Overlay:", f"{draft['override_repo']} (replaced when you "
                    "choose an official model)", cols, group="normal")
            for offset, model in enumerate(visible):
                idx = start + offset + 1
                ctx = _tui_default_context(family, model, draft["gpu"])
                mark = (" [current]" if draft["family"] == family
                        and draft["model"] == model else "")
                detail = TUI_MODEL_DETAILS.get((family, model), "")
                line = (f"{idx} {family} / {model} @ "
                        f"{self._settings_context_text(ctx)}{mark}")
                if detail:
                    line += f" — {detail}"
                line += _tui_model_fit_badge(draft, family, model)
                body += self._indented_entries(
                    line, cols, indent=2, group="essential")
            body += self._indented_entries(
                "Fit: models larger than GPU VRAM are allowed only when "
                "estimated combined GPU+VM memory fits — slower generation and "
                "possible instability/OOM. If OOM: `colabctl down`, then lower "
                "Context or choose a smaller model.", cols, indent=2,
                style="dim", group="normal")
            if pages > 1:
                body += self._indented_entries(
                    f"Page {page + 1}/{pages} — n next page · p previous page",
                    cols, indent=2, style="dim", group="essential")
            body.append(("", "  b Back to families · "
                         + (f"Page {page + 1}/{pages} · " if pages > 1 else "")
                         + "Esc Cancel all changes", "essential"))
            page_help_ansi = " or n/p for pages" if pages > 1 else ""
            page_help_plain = ", n/next or p/prev page" if pages > 1 else ""
            return self._settings_screen(
                "SETTINGS — MODEL", body, cols,
                how_ansi=(f"How: type a model number{page_help_ansi}; b = back; "
                          "Esc = cancel all changes."),
                how_plain=(f"How: type a model number{page_help_plain} (or "
                           "family/model id), b/back, or esc/cancel, then "
                           "press Enter."))
        if self.screen == "settings_context":
            body = []
            body += self._field_entries(
                "Model:", f"{draft['family']} / {draft['model']}", cols,
                group="normal")
            body += self._field_entries(
                "Current:", self._settings_context_text(draft["context"]),
                cols, group="normal")
            body += self._field_entries(
                "Fit:", _tui_fit_summary(draft), cols, group="essential")
            vram_warning = _tui_vram_warning_for(draft)
            if vram_warning:
                body += self._indented_entries(
                    f"Warning: {vram_warning}.", cols, indent=2,
                    style="warn", group="essential")
            for idx, (ctx, label) in enumerate(TUI_CONTEXT_PRESETS, 1):
                mark = " [current]" if int(ctx) == int(draft["context"]) else ""
                if _tui_context_fit_problem(draft, int(ctx)):
                    badge = " [does not fit memory]"
                elif _tui_context_unvalidated(draft, int(ctx)):
                    badge = " [fits memory; unvalidated]"
                else:
                    badge = ""
                body += self._indented_entries(
                    f"{idx} {label}{mark}{badge}", cols, indent=2,
                    group="essential")
            body += self._indented_entries(
                "5 Custom — enter a token count (blocked only if estimated "
                "weights+KV exceed combined GPU VRAM + VM RAM)", cols,
                indent=2, group="essential")
            body.append(("", "  b Back to settings   Esc Cancel all changes",
                         "essential"))
            return self._settings_screen(
                "SETTINGS — CONTEXT", body, cols,
                how_ansi=("How: type 1-5; b = back; Esc = cancel all changes."),
                how_plain=("How: type 1-5 (or a token count like 98304/96K), "
                           "b/back, or esc/cancel, then press Enter."))
        if self.screen == "settings_budget":
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            if draft["plan"] == "free":
                body += self._field_entries(
                    "Scope:", "Free-shaped profile has no local CU soft/hard "
                    "limits or budget gate; metering depends on your Colab "
                    "account", cols, group="essential")
                body += self._indented_entries(
                    "Warning: Google Colab may stop the Free-shaped VM without "
                    "warning; save work often and verify teardown with "
                    "`colab usage`.", cols, indent=2, style="warn",
                    group="essential")
            else:
                body += self._field_entries(
                    "Scope:", "per-SESSION only — each new session starts at "
                    "0 CU; historical ledger is not a total limit", cols,
                    group="essential")
                body += self._field_entries(
                    "Current:", f"{draft['soft']} CU soft / {draft['hard']} CU "
                    "hard per session", cols, group="essential")
                body += self._field_entries(
                    "Soft:", "warning threshold only — no automatic stop; TUI "
                    "home warns when approaching/over", cols, group="normal")
                body += self._field_entries(
                    "Hard:", "auto-stop threshold for the running session "
                    "(supervisor stops it); polling/settlement can overshoot; "
                    "not a guaranteed account cap", cols, group="normal")
                for idx, (_name, soft, hard, label) in enumerate(
                        TUI_BUDGET_PRESETS, 1):
                    mark = (" [current]" if (draft["soft"] == soft and
                                             draft["hard"] == hard) else "")
                    body += self._indented_entries(
                        f"{idx} {label}{mark}", cols, indent=2,
                        group="essential")
                body += self._indented_entries(
                    "3 Custom — enter per-session soft/hard CU budget "
                    "(e.g. soft=15 hard=30)", cols, indent=2,
                    group="essential")
            body.append(("", "  b Back to settings   Esc Cancel all changes",
                         "essential"))
            return self._settings_screen(
                "SETTINGS — CU BUDGET", body, cols,
                how_ansi=("How: type 1-3; b = back; Esc = cancel all changes."
                          if draft["plan"] != "free" else
                          "How: b = back; Esc = cancel all changes."),
                how_plain=("How: type 1-3 (or light/standard, or soft=15 "
                           "hard=30), b/back, or esc/cancel, then press Enter."
                           if draft["plan"] != "free" else
                           "How: type b/back or esc/cancel, then press Enter."))
        if self.screen == "settings_caps":
            body = []
            body += self._field_entries(
                "Current:", f"idle {draft['idle_min']}m · wall "
                f"{draft['max_session_min']}m", cols, group="normal")
            for idx, (_name, idle_min, max_min, label) in enumerate(
                    TUI_CAPS_PRESETS, 1):
                mark = (" [current]" if (draft["idle_min"] == idle_min and
                                         draft["max_session_min"] == max_min)
                        else "")
                body += self._indented_entries(
                    f"{idx} {label}{mark}", cols, indent=2, group="essential")
            body += self._indented_entries(
                "5 Custom — enter idle/wall durations (e.g. idle=45m wall=3h "
                "or 45m 3h)", cols, indent=2, group="essential")
            body.append(("", "  b Back to settings   Esc Cancel all changes",
                         "essential"))
            return self._settings_screen(
                "SETTINGS — IDLE / WALL CAPS", body, cols,
                how_ansi=("How: type 1-5; b = back; Esc = cancel all changes."),
                how_plain=("How: type 1-5 (or short/standard/long/no_idle or "
                           "idle=45m wall=3h), b/back, or esc/cancel, then "
                           "press Enter."))
        if self.screen == "settings_caps_custom":
            body = []
            body += self._field_entries(
                "Current:", f"idle {draft['idle_min']}m · wall "
                f"{draft['max_session_min']}m", cols, group="normal")
            body += self._field_entries(
                "Format:", "idle=45m wall=3h (or 45m 3h); durations accept "
                "m/h/d like 90m, 1h30m, 7d", cols, group="normal")
            body += self._field_entries(
                "Limits:", "idle 0-10080 min (0 disables idle stop); wall "
                "1-10080 min; idle <= wall when enabled", cols, group="normal")
            return self._settings_screen(
                "SETTINGS — IDLE / WALL CAPS (CUSTOM)", body, cols,
                how_ansi=("How: type idle/wall caps; Enter = apply; Backspace "
                          "= edit; empty Enter = back; Esc = cancel all changes."),
                how_plain=("How: type idle/wall caps then press Enter (empty "
                           "Enter = back); Esc/cancel discards all changes."),
                text_input=True)
        if self.screen == "settings_context_custom":
            body = []
            body += self._field_entries(
                "Model:", f"{draft['family']} / {draft['model']}", cols,
                group="normal")
            body += self._field_entries(
                "Current:", self._settings_context_text(draft["context"]),
                cols, group="normal")
            body += self._field_entries(
                "Fit:", _tui_fit_summary(draft), cols, group="essential")
            body += self._field_entries(
                "Format:", "token count (e.g. 98304 or 96K); only blocked when "
                "estimated weights+KV exceed combined GPU VRAM + VM RAM; "
                "above recommended max warns as unvalidated", cols,
                group="normal")
            return self._settings_screen(
                "SETTINGS — CONTEXT (CUSTOM)", body, cols,
                how_ansi=("How: type a token count; Enter = apply; Backspace "
                          "= edit; empty Enter = back; Esc = cancel all changes."),
                how_plain=("How: type a token count then press Enter (empty "
                           "Enter = back); Esc/cancel discards all changes."),
                text_input=True)
        if self.screen == "settings_budget_custom":
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            body += self._field_entries(
                "Current:", f"{draft['soft']} CU soft / {draft['hard']} CU hard "
                "per session", cols, group="normal")
            body += self._field_entries(
                "Scope:", "per-SESSION only (each new session starts at 0 CU; "
                "history ledger is not counted)", cols, group="normal")
            body += self._field_entries(
                "Rules:", "soft = warning only; hard = auto-stop for the "
                "running session; polling/settlement can overshoot", cols,
                group="normal")
            body += self._field_entries(
                "Format:", "soft=15 hard=30 (or 15 30); soft >= 0, hard >= 1, "
                "soft <= hard", cols, group="normal")
            return self._settings_screen(
                "SETTINGS — CU BUDGET (CUSTOM)", body, cols,
                how_ansi=("How: type soft/hard CU budget; Enter = apply; "
                          "Backspace = edit; empty Enter = back; Esc = cancel "
                          "all changes."),
                how_plain=("How: type soft/hard CU budget then press Enter "
                           "(empty Enter = back); Esc/cancel discards all "
                           "changes."),
                text_input=True)
        if self.screen == "settings_overlay_groups":
            groups = self._settings_overlay_groups()
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            if draft.get("override_repo"):
                body += self._field_entries(
                    "Overlay:", f"{draft['override_repo']} (active, unmeasured)",
                    cols, group="normal")
            for idx, (_key, title, entries) in enumerate(groups, 1):
                body += self._indented_entries(
                    f"{idx} {title} ({len(entries)} overlay"
                    f"{'s' if len(entries) != 1 else ''})",
                    cols, indent=2, group="essential")
            body.append(("", "  Catalog: MODELS.md uncensored/abliterated list "
                         "(all unmeasured)", "essential"))
            body.append(("", "  b Back to families   Esc Cancel all changes",
                         "essential"))
            return self._settings_screen(
                "SETTINGS — UNCENSORED / ABLITERATED OVERLAYS", body, cols,
                how_ansi=("How: type a group number; b = back; Esc = cancel "
                          "all changes."),
                how_plain=("How: type a group number (or group id), b/back, "
                           "or esc/cancel, then press Enter."))
        if self.screen == "settings_overlay_repo":
            group_key = self.settings_overlay_group or ""
            group = TUI_OVERLAY_GROUPS.get(group_key) or {}
            entries = self._settings_overlay_group_entries(group_key)
            page_size = self._settings_overlay_page_size()
            pages = max(1, (len(entries) + page_size - 1) // page_size)
            page = max(0, min(self.settings_page, pages - 1))
            start = page * page_size
            visible = entries[start:start + page_size]
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            body += self._field_entries(
                "Group:", group.get("title", group_key), cols, group="normal")
            if draft.get("override_repo"):
                body += self._field_entries(
                    "Overlay:", f"{draft['override_repo']} (active, unmeasured)",
                    cols, group="normal")
            for offset, entry in enumerate(visible):
                idx = start + offset + 1
                family, model, ctx = self._settings_overlay_base(entry)
                mark = (" [current]" if draft.get("override_repo") == entry["repo"]
                        and draft.get("override_variant") == entry["variant"]
                        else "")
                body += self._indented_entries(
                    f"{idx} {entry['repo']}{mark}", cols, indent=2,
                    group="essential")
                body += self._indented_entries(
                    f"variant {entry['variant']} · base {family}/{model} @ "
                    f"{self._settings_context_text(ctx)} — {entry.get('note', '')}",
                    cols, indent=4, style="dim", group="normal")
            if pages > 1:
                body += self._indented_entries(
                    f"Page {page + 1}/{pages} — n next page · p previous page",
                    cols, indent=2, style="dim", group="essential")
            body.append(("", "  b Back to groups · "
                         + (f"Page {page + 1}/{pages} · " if pages > 1 else "")
                         + "Esc Cancel all changes", "essential"))
            page_help_ansi = " or n/p for pages" if pages > 1 else ""
            page_help_plain = ", n/next or p/prev page" if pages > 1 else ""
            return self._settings_screen(
                "SETTINGS — UNCENSORED / ABLITERATED OVERLAY", body, cols,
                how_ansi=(f"How: type an overlay number{page_help_ansi}; b = "
                          "back; Esc = cancel all changes."),
                how_plain=(f"How: type an overlay number{page_help_plain}, "
                           "b/back, or esc/cancel, then press Enter."))
        if self.screen == "settings_overlay_custom":
            body = []
            body += self._field_entries(
                "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
                group="normal")
            body += self._field_entries(
                "Base:", f"{draft['family']} / {draft['model']} @ "
                f"{self._settings_context_text(draft['context'])}", cols,
                group="normal")
            body += self._field_entries(
                "Format:", "owner/repo [variant] [sha256] — e.g. "
                "some-org/some-GGUF Q4_K_M", cols, group="normal")
            body += self._field_entries(
                "Notes:", "same-architecture GGUF overlay; unmeasured; "
                "checksum must resolve unless OVERRIDE_ALLOW_UNVERIFIED is set "
                "manually; use 0 Clear overlay to remove", cols, group="normal")
            return self._settings_screen(
                "SETTINGS — CUSTOM HF GGUF OVERLAY", body, cols,
                how_ansi=("How: type owner/repo [variant] [sha256]; Enter = "
                          "apply; Backspace = edit; empty Enter = back; Esc = "
                          "cancel all changes."),
                how_plain=("How: type owner/repo [variant] [sha256] then press "
                           "Enter (empty Enter = back); Esc/cancel discards all "
                           "changes."),
                text_input=True)
        # settings_review (and any future settings screen falls back here)
        diff = self.settings_diff()
        body = []
        body += self._field_entries(
            "Account:", TUI_PLANS[draft["plan"]]["label"], cols,
            group="normal")
        body += self._field_entries(
            "Session:", draft["session"], cols, group="normal")
        body += self._field_entries(
            "Model:", f"{draft['family']} / {draft['model']} @ context "
            f"{self._settings_context_text(draft['context'])}", cols,
            group="normal")
        fit_problem = _tui_context_fit_problem(draft, draft["context"])
        if fit_problem:
            body += self._indented_entries(
                f"Error: {fit_problem}. Choose 3 Context and select a fitting "
                "context; apply is blocked until fixed.", cols, indent=2,
                style="error", group="essential")
        else:
            unvalidated = _tui_context_unvalidated(draft, draft["context"])
            if unvalidated:
                body += self._indented_entries(
                    f"Warning: {unvalidated}.", cols, indent=2,
                    style="warn", group="normal")
        vram_warning = _tui_vram_warning_for(draft)
        if vram_warning:
            body += self._indented_entries(
                f"Warning: {vram_warning}.", cols, indent=2,
                style="warn", group="essential")
            body += self._indented_entries(
                OOM_RECOVERY_HINT, cols, indent=2, style="dim",
                group="normal")
        if draft.get("override_repo"):
            variant = draft.get("override_variant", "")
            label = (f"{draft['override_repo']} [{variant}]" if variant
                     else draft["override_repo"])
            body += self._field_entries(
                "Overlay:", f"{label} (unmeasured uncensored/custom)",
                cols, group="normal")
        if not diff:
            body += self._indented_entries(
                "No pending changes. Return to settings with b.", cols,
                indent=2, group="normal")
        else:
            body.append(("", "  Pending colab.env changes (backup kept as "
                         "colab.env.bak):", "normal"))
            for key, old, new in diff:
                body += self._indented_entries(
                    f"{key}: {old or '(unset)'} -> {new}", cols,
                    indent=4, group="normal")
            if draft["plan"] == "free":
                body += self._indented_entries(
                    "Note: Free-shaped requests a 12 GB T4; CU metering "
                    "depends on your Colab account.", cols, indent=2,
                    style="dim", group="normal")
            else:
                body += self._indented_entries(
                    "Note: paid GPU usage may consume compute units; soft/hard "
                    "budgets are local per-session thresholds (each new session "
                    "starts at 0; history ledger not counted).", cols, indent=2,
                    style="dim", group="normal")
            if draft["idle_min"] == 0:
                body += self._indented_entries(
                    "Warning: IDLE_MIN=0 disables idle stop; the wall cap or "
                    "manual Stop is the backstop.", cols, indent=2,
                    style="warn", group="normal")
        if draft.get("override_repo"):
            if draft["family"] == "gemma4":
                body += self._indented_entries(
                    "Warning: Gemma 4 requires POLY_KV=int8 or int8k in "
                    "colab.env; the harness default q8_0 is not Gemma 4's KV "
                    "format.", cols, indent=2, style="warn", group="normal")
            if draft.get("override_sha256"):
                body += self._indented_entries(
                    "Overlay checksum pinned to OVERRIDE_SHA256; official base "
                    "shard stays per KEEP_ORIGINAL.", cols, indent=2,
                    style="dim", group="normal")
            else:
                body += self._indented_entries(
                    "Overlay checksum resolves from SHA256SUMS.txt/SHA256SUMS "
                    "or HF LFS metadata; bootstrap refuses if none is found.",
                    cols, indent=2, style="dim", group="normal")
            if draft.get("override_allow_unverified"):
                body += self._indented_entries(
                    "Warning: OVERRIDE_ALLOW_UNVERIFIED=true accepts "
                    "unverified overlay files (risk).", cols, indent=2,
                    style="warn", group="normal")
        elif draft["family"] == "gemma4":
            body += self._indented_entries(
                "Warning: Gemma 4 requires POLY_KV=int8 or int8k in colab.env; "
                "the harness default q8_0 is not Gemma 4's KV format.", cols,
                indent=2, style="warn", group="normal")
        if self.settings_apply_in_progress:
            body.append(("warn", "  Applying settings to colab.env...",
                         "essential"))
        body += self._settings_option_lines([
            ("1 / y Apply changes (writes colab.env; applies to next Start)", ""),
            ("2 / b Back to settings (keep pending changes)", ""),
            ("3 / n Cancel — discard all changes and return home (Esc)", ""),
        ], cols)
        return self._settings_screen(
            "SETTINGS — REVIEW & APPLY", body, cols,
            how_ansi=("How: press 1/y = apply, 2/b = back, 3/n or Esc = "
                      "cancel & discard all changes."),
            how_plain=("How: type 1/y to apply, 2/b to keep editing, or "
                       "3/n/cancel/esc to discard all changes, then Enter."))

    def _render_entries(self) -> list:
        cols = self._layout_cols()
        if self.screen.startswith("settings"):
            return self._settings_entries(cols)
        if self.screen == "confirm_quit":
            return self._confirm_quit_entries(cols)
        if self.screen == "confirm_start":
            return self._confirm_start_entries(cols)
        if self.screen == "chat":
            return self._chat_entries(cols)
        if self.screen == "quitting_stop":
            return self._quitting_stop_entries(cols)
        return self._home_entries(cols)

    def _tidy_entries(self, items: list) -> list:
        """Drop section headers left without any visible content."""
        cleaned = []
        for idx, item in enumerate(items):
            if item[0] == "section":
                next_item = items[idx + 1] if idx + 1 < len(items) else None
                if next_item is None or next_item[0] == "section":
                    continue
            cleaned.append(item)
        return cleaned

    def _fit_entries(self, entries: list, height: int) -> list:
        if len(entries) <= height:
            return entries
        if self.screen == "chat":
            if height <= 3:
                return entries[:height]
            return entries[:3] + entries[-(height - 3):]
        items = list(entries)
        items = [entry for entry in items if entry[2] != "hint"]
        if len(items) <= height:
            return self._tidy_entries(items)
        items = [entry for entry in items if entry[2] != "extra"]
        if len(items) <= height:
            return self._tidy_entries(items)
        while len(items) > height:
            progress_idxs = [i for i, entry in enumerate(items)
                             if entry[2] == "progress"]
            if len(progress_idxs) > 1:
                del items[progress_idxs[0]]
                continue
            break
        if len(items) > height:
            items = [entry for entry in items
                     if entry[2] not in ("progress", "progress_header")]
        if len(items) <= height:
            return self._tidy_entries(items)
        while len(items) > height:
            idx = next((i for i in range(len(items) - 1, -1, -1)
                        if items[i][2] == "optional"), None)
            if idx is None:
                break
            del items[idx]
        if len(items) <= height:
            return self._tidy_entries(items)
        while len(items) > height:
            idx = next((i for i in range(len(items) - 1, -1, -1)
                        if items[i][2] == "normal"), None)
            if idx is None:
                break
            del items[idx]
        if len(items) > height:
            items = (items[:2] + items[-(height - 2):]
                     if height > 2 else items[:height])
        return self._tidy_entries(items)

    def render_lines(self) -> list:
        return [text for _style, text, _group in self._render_entries()]

    def render(self) -> str:
        cols, rows = self.terminal.size()
        if cols < 40 or rows < 10:
            text = ("Terminal too small. Need at least 40x10.\n"
                    "[WARNING] " + BILLING_WARNING + "\n"
                    "Resize the terminal, or press Ctrl-C / q to quit.")
        else:
            # All dynamic text is sanitized before any trusted ANSI styling is
            # added, so untrusted payloads can never emit control sequences.
            line_limit = 240
            height = max(5, rows - 1)
            entries = self._fit_entries(self._render_entries(), height)
            safe_entries = [
                (_safe(text if text else " ", line_limit), style)
                for style, text, _group in entries
            ]
            if self.terminal.ansi:
                safe_lines = [
                    _ansi_style_line(style, text)
                    for text, style in safe_entries
                ]
            else:
                safe_lines = [text for text, _style in safe_entries]
            text = "\n".join(safe_lines) + "\n"
        if self.terminal.ansi:
            self.terminal.write("\x1b[2J\x1b[H" + text)
        else:
            self.terminal.write(text)
        return text

    # ── pump helper / shutdown / run loop ────────────────────────────────

    def pump_until(self, predicate, timeout: float = 2.0,
                   interval: float = 0.01) -> bool:
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            self.pump_events()
            self.poll_journal()
            if predicate():
                return True
            time.sleep(interval)
        self.pump_events()
        self.poll_journal()
        return bool(predicate())

    def _shutdown_workers(self) -> None:
        self._shutdown_event.set()
        self._start_cancel_event.set()
        self.benchmark_cancel_event.set()
        self.cancel_chat()
        for _ in range(2):
            pass
        for thread in list(self.worker_threads):
            if thread is threading.current_thread():
                continue
            try:
                thread.join(timeout=0.1)
            except RuntimeError:
                pass
        self.worker_threads = [t for t in self.worker_threads if t.is_alive()]
        client = self.chat_client
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def exit_message(self) -> str:
        reason = self.exit_reason
        if reason == "stopped_verified":
            return ("Verified teardown complete: 0 active assignments, no sessions "
                    "listed. Billing stopped.")
        if reason == "teardown_unverified":
            return ("TEARDOWN_UNVERIFIED: billing may still be active. Check the "
                    "Colab dashboard or run `colabctl down --all`; do not assume "
                    "billing stopped.")
        label = {
            "quit_keep_running": "TUI closed (keep-running chosen).",
            "eof": "Terminal input closed (EOF); TUI exited only.",
        }.get(reason or "", f"TUI closed ({reason or 'exit'}).")
        return (f"{label} {BILLING_WARNING} Reopen with `colabctl app` to "
                "reconnect/reconcile, or run `colabctl stop` for verified teardown.")

    def run(self) -> int:
        try:
            lock = self.acquire_app_lock()
        except CommandError as exc:
            self.terminal.write(f"\n[colabctl] ERROR: {sanitize_untrusted(exc, 300, 300)}\n")
            return 1
        if lock is None:
            self.terminal.write(
                "\nAnother `colabctl app` instance is already running for this "
                "checkout. Close it first, or use the CLI commands.\n")
            return 1
        self._running = True
        self._exit_signal = None
        self.exit_reason = None
        self._install_signal_handlers()
        self.terminal.enter()
        try:
            self.load_resume_journal()
            if self.auto_refresh:
                self.refresh_all()
            last_journal = self.clock()
            last_poll = self.clock()
            last_render = self.clock() - 1.0
            force_render = True
            while self._running:
                if self._exit_signal is not None:
                    self.exit_reason = f"signal_{self._exit_signal}"
                    break
                if self._quit_confirm_requested:
                    self._quit_confirm_requested = False
                    self.request_quit()
                changed = self.pump_events()
                now = self.clock()
                chunk = self.terminal.read_chunk(UI_TICK)
                if chunk is None:
                    self.exit_reason = "eof"
                    break
                if chunk:
                    self.handle_input_chunk(chunk)
                    changed = True
                if self.clock() - last_journal >= JOURNAL_POLL_INTERVAL:
                    if self.poll_journal():
                        changed = True
                    last_journal = self.clock()
                if (self.auto_refresh and self.poll_interval > 0 and
                        self.clock() - last_poll >= self.poll_interval):
                    self.refresh_status_cost()
                    last_poll = self.clock()
                if self._resize_flag:
                    self._resize_flag = False
                    changed = True
                animated = self.terminal.ansi and self.operation_is_running()
                render_interval = (TUI_ANIMATION_INTERVAL if animated else 1.0)
                if (self._dirty or changed or force_render or
                        (self.terminal.ansi and
                         self.clock() - last_render >= render_interval)):
                    self._dirty = False
                    force_render = False
                    last_render = self.clock()
                    self.render()
        finally:
            self._shutdown_workers()
            self._disable_chat_mouse()
            self.terminal.leave()
            self._restore_signal_handlers()
            self.release_app_lock()
        message = self.exit_message()
        if message:
            self.terminal.write("\n" + message + "\n")
        if self.exit_reason == "teardown_unverified":
            return 1
        return 0


NON_TTY_FALLBACK = (
    "`colabctl app` needs an interactive terminal (TTY). No UI was started.\n"
    "Use the CLI equivalents instead:\n"
    "  ./colabctl setup\n"
    "  ./colabctl auth --json\n"
    "  ./colabctl start\n"
    "  ./colabctl status --plain\n"
    "  ./colabctl stop\n"
)


def run_app() -> int:
    stdin_ok = bool(hasattr(sys.stdin, "isatty") and sys.stdin.isatty())
    stdout_ok = bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty())
    if not (stdin_ok and stdout_ok):
        print(NON_TTY_FALLBACK, end="", file=sys.stderr)
        return 2
    app = TuiApp()
    return app.run()


def main(argv=None) -> int:
    return run_app()


if __name__ == "__main__":
    sys.exit(main())
