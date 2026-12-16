#!/usr/bin/env python3
"""AST/import allowlist and no-listening-server check.

Scans Git-tracked Python sources (`colabctl`, `setup_wizard.py`, `tui.py`,
`remote/patch_config.py` and `tests/*.py`), falling back to a tree walk in an
extracted archive. Verifies:

- imports are limited to the explicit stdlib/local allowlist (no third-party
  dependencies);
- forbidden server/browser modules are never imported;
- `tui.py` imports only its explicit stdlib allowlist, never creates a
  listening socket or HTTP server, and no web/browser assets are tracked;
- `colabctl` (including the detached lifecycle worker/watchdog) uses no
  listening socket for IPC; its only `socket()`/`bind()` use is the
  `port_free()` probe. The existing SSH loopback tunnel forward is external to
  `colabctl` and out of scope.

Stdlib only. Python 3.9+. Findings print file and line only.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Explicit allowlist of every stdlib top-level module currently imported by
# shipped code, remote helpers, checks and tests.
ALLOWED_STDLIB = frozenset({
    "__future__",
    "argparse",
    "ast",
    "base64",
    "builtins",
    "codecs",
    "collections",
    "contextlib",
    "errno",
    "fcntl",
    "http",
    "importlib",
    "io",
    "json",
    "os",
    "pathlib",
    "platform",
    "queue",
    "re",
    "select",
    "selectors",
    "shlex",
    "shutil",
    "signal",
    "socket",
    "subprocess",
    "sys",
    "tempfile",
    "termios",
    "threading",
    "time",
    "tty",
    "unicodedata",
    "unittest",
    "urllib",
})
LOCAL_MODULES = frozenset({"setup_wizard", "tui", "fakes"})
ALLOWED_GENERAL = ALLOWED_STDLIB | LOCAL_MODULES

# tui.py is stricter: terminal-only, direct loopback http.client chat, no
# lifecycle/CLI helper imports.
TUI_ALLOWED = frozenset({
    "__future__",
    "base64",
    "codecs",
    "collections",
    "errno",
    "fcntl",
    "http",
    "json",
    "os",
    "pathlib",
    "queue",
    "re",
    "select",
    "selectors",
    "signal",
    "socket",
    "subprocess",
    "sys",
    "termios",
    "threading",
    "time",
    "tty",
    "unicodedata",
})

FORBIDDEN_MODULE_PREFIXES = (
    "http.server",
    "socketserver",
    "webbrowser",
    "wsgiref",
    "cgi",
)
TUI_FORBIDDEN_CALLS = frozenset({"bind", "listen", "accept"})
SERVER_CALLS = frozenset({"listen", "accept"})
TUI_FORBIDDEN_TEXT = (
    "http.server",
    "HTTPServer",
    "webbrowser",
    "urllib.request",
    ".listen(",
    ".bind(",
)
WEB_ASSET_SUFFIXES = frozenset({".html", ".htm", ".js", ".css", ".svg"})
SKIP_DIRS = frozenset({
    ".git", "state", "telemetry", "clients-out", "logs", "models",
    "__pycache__", "node_modules",
})


def _git_ls_files(root: Path) -> "list | None":
    proc = subprocess.run(
        ["git", "ls-files", "-z"], cwd=str(root), capture_output=True,
        text=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return [name for name in proc.stdout.split("\0") if name]


def tracked_files(root: Path) -> list:
    rels = _git_ls_files(root)
    if rels is None:
        rels = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part in SKIP_DIRS for part in rel.parts[:-1]):
                continue
            rels.append(rel.as_posix())
    return [rel for rel in rels if (root / rel).is_file()]


def source_files(root: Path) -> list:
    return [rel for rel in tracked_files(root)
            if rel == "colabctl" or rel.endswith(".py")]


class _CallCollector(ast.NodeVisitor):
    """Record call nodes with the enclosing function name stack."""

    def __init__(self):
        self.stack = []
        self.calls = []

    def visit_FunctionDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node):
        self.calls.append((node, tuple(self.stack)))
        self.generic_visit(node)


def _finding(rel: str, line: int, message: str) -> dict:
    return {"file": rel, "line": line, "message": message}


def _check_module(rel: str, line: int, name: str, allowed,
                  findings: list) -> None:
    if any(name == prefix or name.startswith(prefix + ".")
           for prefix in FORBIDDEN_MODULE_PREFIXES):
        findings.append(_finding(
            rel, line, f"forbidden server/browser module import: {name}"))
        return
    top = name.split(".")[0]
    if top not in allowed:
        findings.append(_finding(
            rel, line, f"module not in stdlib allowlist: {name}"))


def scan_source(rel: str, text: str) -> list:
    findings: list = []
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [_finding(rel, exc.lineno or 1,
                         f"syntax error: {exc.msg}")]

    is_tui = rel == "tui.py"
    is_colabctl = rel == "colabctl"
    allowed = TUI_ALLOWED if is_tui else ALLOWED_GENERAL

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(rel, node.lineno, alias.name, allowed, findings)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                findings.append(_finding(
                    rel, node.lineno, "relative import is not allowlisted"))
            elif node.module:
                _check_module(rel, node.lineno, node.module, allowed, findings)

    collector = _CallCollector()
    collector.visit(tree)
    for node, functions in collector.calls:
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        attr = func.attr
        owner_is_socket = (isinstance(func.value, ast.Name) and
                           func.value.id == "socket")
        if is_tui and attr in TUI_FORBIDDEN_CALLS:
            findings.append(_finding(
                rel, node.lineno,
                f"tui.py must not call .{attr}() (listening socket/server)"))
        if is_colabctl and attr in SERVER_CALLS:
            findings.append(_finding(
                rel, node.lineno,
                f"colabctl must not call .{attr}() (lifecycle IPC uses "
                "files/queues; SSH tunnel forward is external)"))
        in_port_probe = bool(functions) and functions[-1] == "port_free"
        if attr == "bind" and is_colabctl and not in_port_probe:
            findings.append(_finding(
                rel, node.lineno,
                "bind() is allowed in colabctl only inside port_free()"))
        if owner_is_socket and attr in ("socket", "create_server"):
            if is_tui:
                findings.append(_finding(
                    rel, node.lineno,
                    f"socket.{attr}() is not allowed here"))
            elif is_colabctl and not in_port_probe:
                findings.append(_finding(
                    rel, node.lineno,
                    f"socket.{attr}() is allowed in colabctl only inside "
                    "port_free()"))

    if is_tui:
        for token in TUI_FORBIDDEN_TEXT:
            idx = text.find(token)
            if idx != -1:
                line = text.count("\n", 0, idx) + 1
                findings.append(_finding(
                    rel, line,
                    f"tui.py contains forbidden server/browser marker: {token}"))

    return findings


def collect_findings(root: Path) -> list:
    findings: list = []
    files = source_files(root)
    if not files:
        findings.append(_finding(".", 1, "no Python sources found"))
    for rel in files:
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except OSError:
            findings.append(_finding(rel, 1, "could not read source file"))
            continue
        findings.extend(scan_source(rel, text))
    for rel in tracked_files(root):
        if Path(rel).suffix.lower() in WEB_ASSET_SUFFIXES:
            findings.append(_finding(
                rel, 1, "web/browser asset tracked; TUI must remain "
                "terminal-only"))
    # Deduplicate and order deterministically.
    unique = {(item["file"], item["line"], item["message"])
              for item in findings}
    return [{"file": f, "line": line, "message": msg}
            for f, line, msg in sorted(unique)]


def format_finding(item: dict) -> str:
    return f"{item['file']}:{item['line']}: {item['message']}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT),
                        help="repository root (default: this checkout)")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    findings = collect_findings(root)
    if findings:
        for item in findings:
            print(format_finding(item))
        print(f"\n{len(findings)} import/allowlist finding(s).")
        return 1
    count = len(source_files(root))
    print(f"clean: {count} source file(s) scanned; stdlib-only imports, "
          "no TUI/lifecycle listening-server surface")
    return 0


if __name__ == "__main__":
    sys.exit(main())
