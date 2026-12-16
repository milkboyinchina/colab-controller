#!/usr/bin/env python3
"""Pre-publication private-data scanner for the tracked tree and Git history.

Stdlib only. Excludes untracked/local generated files (state/, telemetry/,
colab.env, ledger files, clients-out/, __pycache__, logs, ...). Findings are
reported by location and category only; matched values are never printed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "Hugging Face token"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "GitHub token"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "API key (sk-)"),
    (re.compile(r"AIza[0-9A-Za-z_-]{35}"), "Google API key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key id"),
    (re.compile(r"ya29\.[0-9A-Za-z_-]{20,}"), "Google OAuth token"),
    (re.compile(r"\b1//0[A-Za-z0-9_-]{20,}"), "Google OAuth refresh token"),
    (re.compile(r"(?i)\b(?:google[_-]?client[_-]?secret|client_secret|"
                r"refresh_token|colab[_-]?token)\b\s*[:=]\s*[\"']?"
                r"[A-Za-z0-9._~+/-]{12,}"), "Google OAuth/Colab credential"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
    (re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"), "UUID-shaped key/token"),
]

IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
COPYRIGHT_RE = re.compile(r"(?i)^\s*Copyright\s+(?:\(c\)\s*)?\d{4}\s+(.+)$")

HOME_PATH_PATTERNS = [
    (re.compile(r"(?<![\w.])/(?:home|Users)/[A-Za-z0-9_.-]+/"), "absolute home path"),
    (re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9_. -]+\\"), "Windows home path"),
]

BALANCE_PATTERNS = [
    (re.compile(r"(?i)\b(?:current\s+)?balance\s*[:=]\s*\d+(?:\.\d+)?"), "balance value"),
    (re.compile(r"(?i)\b\d+(?:\.\d+)?\s*CU\s+balance\b"), "balance value"),
    (re.compile(r"(?i)\"balance\"\s*:\s*-?\d+(?:\.\d+)?"), "balance field"),
    (re.compile(r"(?i)\bactive\s+assignments\s*:\s*\d+"), "colab usage output"),
]

USAGE_TRACE_PATTERNS = [
    (re.compile(r"(?i)\b\d+(?:\.\d+)?\s*CU\s*(?:/|over|in|for)\s*"
                r"\d+(?:\.\d+)?\s*(?:h|hr|hrs|hours?|min|minutes?)\b"),
     "session usage/cost trace"),
    (re.compile(r"^\s*\{.*\"(?:cu_used|vram_mib|tok_s|ptok|otok)\"\s*:.*\}\s*$"),
     "local telemetry/ledger record"),
    (re.compile(r"^\s*\{\s*\"v\"\s*:\s*1\s*,\s*\"date\".*\}\s*$"), "ledger record"),
]

PRIVATE_PATH_PATTERNS = [
    (re.compile(r"^(?:state|telemetry|clients-out|models|logs|node_modules)/"),
     "local generated/private directory tracked"),
    (re.compile(r"(^|/)(?:colab\.env|\.env|lint\.allow|ledger\.jsonl|ledger\.md)$"),
     "local config/ledger file tracked"),
    (re.compile(r"(^|/)__pycache__/|\.pyc$"), "bytecode tracked"),
    (re.compile(r"\.(?:log|jsonl|bak[^/]*|swp)$"), "generated/log/backup file tracked"),
    (re.compile(r"\.(?:key|pem)$"), "key file tracked"),
]

SKIP_DIRS = {".git", "__pycache__", "state", "telemetry", "models", "logs",
             "clients-out", "node_modules"}
SKIP_SUFFIX = {".pyc", ".gguf", ".safetensors", ".tgz", ".zip", ".gz"}

# Explicit owner-approved publication exceptions (2026-12-15).
# The owner approved author/committer names and emails and session usage/cost
# traces, conditional on no Google Colab credential being leaked. Secrets and
# credentials are never allowlisted.
OWNER_APPROVED_FILE_RULES = {
    ("LICENSE", "personal identifier",
     "copyright holder name (personal identifier candidate)"),
    ("README.md", "measurement trace", "session usage/cost trace"),
    ("docs/OPERATIONS.md", "measurement trace", "session usage/cost trace"),
    ("TIERS.md", "measurement trace", "session usage/cost trace"),
    ("TIERS.md", "balance/usage", "balance value"),
    # Public repository URL uses the owner-approved GitHub handle in the docs.
    ("README.md", "personal identifier", "derived personal identifier token"),
    ("docs/INSTALL.md", "personal identifier",
     "derived personal identifier token"),
    ("REQUIREMENTS.md", "personal identifier", "derived personal identifier token"),
}
OWNER_APPROVED_METADATA_LABELS = {
    "commit author name (personal identifier candidate)",
    "commit committer name (personal identifier candidate)",
    "commit author email",
    "commit committer email",
}


def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True,
                          text=True, check=False)


def git_identity_tokens(root: Path) -> list:
    """Derive personal identifier tokens from commit metadata."""
    tokens = []
    proc = _git(root, "log", "--all", "--format=%an%x00%ae%x00%cn%x00%ce")
    if proc.returncode != 0:
        return tokens
    for value in proc.stdout.replace("\n", "\x00").split("\x00"):
        value = value.strip()
        if not value:
            continue
        candidates = [value]
        if "@" in value:
            candidates.append(value.split("@", 1)[0])
        for candidate in candidates:
            if len(candidate) >= 4 and candidate not in tokens:
                tokens.append(candidate)
    return tokens


def is_private_path(rel: str) -> "str | None":
    for pattern, label in PRIVATE_PATH_PATTERNS:
        if pattern.search(rel):
            return label
    return None


def _add_finding(findings: list, seen: set, category: str, label: str,
                 location: str) -> None:
    key = (category, label, location)
    if key in seen:
        return
    seen.add(key)
    findings.append({"category": category, "label": label,
                     "location": location})


def _is_private_ip(value: str) -> bool:
    try:
        octets = [int(part) for part in value.split(".")]
    except ValueError:
        return False
    if len(octets) != 4 or any(octet < 0 or octet > 255 for octet in octets):
        return False
    a, b = octets[0], octets[1]
    if a == 10:
        return True
    if a == 172 and 16 <= b <= 31:
        return True
    if a == 192 and b == 168:
        return True
    if a == 100 and 64 <= b <= 127:
        return True
    if a == 169 and b == 254:
        return True
    return False


def scan_text(text: str, location: str, identifiers: "list | None" = None) -> list:
    """Scan one text blob; return finding dicts with redacted values."""
    findings: list = []
    seen: set = set()
    identifiers = identifiers or []
    for lineno, line in enumerate(text.splitlines(), 1):
        loc = f"{location}:{lineno}"
        for pattern, label in SECRET_PATTERNS:
            if pattern.search(line):
                _add_finding(findings, seen, "secret/token", label, loc)
        for match in IPV4_RE.finditer(line):
            if _is_private_ip(match.group(0)):
                _add_finding(findings, seen, "private/CGNAT IP", "private or CGNAT IP", loc)
        for pattern, label in HOME_PATH_PATTERNS:
            if pattern.search(line):
                _add_finding(findings, seen, "home path", label, loc)
        for pattern, label in BALANCE_PATTERNS:
            if pattern.search(line):
                _add_finding(findings, seen, "balance/usage", label, loc)
        for pattern, label in USAGE_TRACE_PATTERNS:
            if pattern.search(line):
                _add_finding(findings, seen, "measurement trace", label, loc)
        if EMAIL_RE.search(line):
            _add_finding(findings, seen, "personal identifier", "email address", loc)
        if COPYRIGHT_RE.match(line):
            _add_finding(findings, seen, "personal identifier",
                         "copyright holder name (personal identifier candidate)", loc)
        for token in identifiers:
            if re.search(rf"(?i)(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", line):
                _add_finding(findings, seen, "personal identifier",
                             "derived personal identifier token", loc)
    return findings


def tracked_files(root: Path) -> list:
    proc = _git(root, "ls-files", "-z")
    if proc.returncode == 0 and proc.stdout:
        return [name for name in proc.stdout.split("\0") if name]
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if path.suffix in SKIP_SUFFIX:
            continue
        files.append(rel.as_posix())
    return files


def scan_tree(root: Path, identifiers: "list | None" = None) -> list:
    findings: list = []
    seen: set = set()
    identifiers = identifiers or []
    for rel in tracked_files(root):
        path_label = is_private_path(rel)
        if path_label:
            _add_finding(findings, seen, "local state/path", path_label, rel)
        path = root / rel
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in data:
            continue
        findings.extend(scan_text(data.decode("utf-8", errors="replace"), rel,
                                  identifiers))
    return findings


def scan_history(root: Path, identifiers: "list | None" = None) -> list:
    findings: list = []
    seen: set = set()
    identifiers = identifiers or []
    if _git(root, "rev-parse", "--is-inside-work-tree").returncode != 0:
        return findings

    proc = _git(root, "log", "--all", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%s%x1e")
    for record in proc.stdout.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        fields = record.split("\x1f")
        if len(fields) < 6:
            continue
        sha, author_name, author_email, committer_name, committer_email, subject = fields[:6]
        short = sha[:8]
        findings.extend(scan_text(subject, f"history commit {short} message", identifiers))
        for role, name, email in (("author", author_name, author_email),
                                  ("committer", committer_name, committer_email)):
            if name.strip():
                _add_finding(findings, seen, "personal identifier",
                             f"commit {role} name (personal identifier candidate)",
                             f"history commit {short} {role} name")
            if EMAIL_RE.search(email):
                _add_finding(findings, seen, "personal identifier",
                             f"commit {role} email", f"history commit {short} {role} email")

    objects = _git(root, "rev-list", "--all", "--objects")
    seen_blobs = set()
    for raw in objects.stdout.splitlines():
        parts = raw.split(" ", 1)
        sha = parts[0]
        path = parts[1] if len(parts) > 1 else ""
        if not path:
            continue
        if (sha, path) in seen_blobs:
            continue
        seen_blobs.add((sha, path))
        kind = _git(root, "cat-file", "-t", sha).stdout.strip()
        if kind != "blob":
            continue
        short = sha[:8]
        path_label = is_private_path(path)
        if path_label:
            _add_finding(findings, seen, "local state/path", path_label,
                         f"history {short}:{path}")
        blob = subprocess.run(["git", "cat-file", "-p", sha], cwd=str(root),
                              capture_output=True, check=False)
        if blob.returncode != 0 or b"\x00" in blob.stdout:
            continue
        text = blob.stdout.decode("utf-8", errors="replace")
        findings.extend(scan_text(text, f"history {short}:{path}", identifiers))
    return findings


def dedupe_sorted(findings: list) -> list:
    seen = set()
    out = []
    for item in findings:
        key = (item["category"], item["label"], item["location"])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return sorted(out, key=lambda item: (item["location"], item["category"], item["label"]))


def _source_path(location: str) -> "str | None":
    if location.startswith("history commit "):
        return None
    if location.startswith("history "):
        rest = location[len("history "):]
        if ":" not in rest:
            return None
        rest = rest.split(":", 1)[1]
        return rest.rsplit(":", 1)[0] if ":" in rest else rest
    return location.rsplit(":", 1)[0] if ":" in location else None


def is_owner_approved(item: dict) -> bool:
    if item.get("category") in ("secret/token", "local state/path"):
        return False
    if (item.get("location", "").startswith("history commit ")
            and item.get("label") in OWNER_APPROVED_METADATA_LABELS):
        return True
    path = _source_path(item.get("location", ""))
    return (path, item.get("category"), item.get("label")) in OWNER_APPROVED_FILE_RULES


def format_finding(item: dict) -> str:
    prefix = "ALLOWED (owner-approved) " if is_owner_approved(item) else ""
    return f"{prefix}{item['location']}: {item['category']}: {item['label']}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT),
                        help="repository root (default: this checkout)")
    parser.add_argument("--no-tree", action="store_true",
                        help="skip current tracked tree")
    parser.add_argument("--no-history", action="store_true",
                        help="skip Git history")
    parser.add_argument("--json", action="store_true",
                        help="emit findings as JSON (values still redacted)")
    parser.add_argument("--identifier", action="append", default=[],
                        help="extra personal identifier token to flag (repeatable)")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    identifiers = list(args.identifier)
    for token in git_identity_tokens(root):
        if token not in identifiers:
            identifiers.append(token)

    findings: list = []
    if not args.no_tree:
        findings.extend(scan_tree(root, identifiers))
    if not args.no_history:
        findings.extend(scan_history(root, identifiers))
    findings = dedupe_sorted(findings)

    blocking = [item for item in findings if not is_owner_approved(item)]
    approved = [item for item in findings if is_owner_approved(item)]

    if args.json:
        payload = [{**item, "owner_approved": is_owner_approved(item)}
                   for item in findings]
        print(json.dumps(payload, indent=1))
    else:
        for item in findings:
            print(format_finding(item))
        print(f"{len(blocking)} blocking finding(s), {len(approved)} owner-approved "
              f"(values redacted)")
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
