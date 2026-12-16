#!/usr/bin/env python3
"""Self-check for the import allowlist / AST server-surface check (P5.3)."""

from __future__ import annotations

import importlib.util
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECK_PATH = REPO / "tests" / "check_imports.py"


def load_checker():
    loader = SourceFileLoader("check_imports", str(CHECK_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class ImportAllowlistTests(unittest.TestCase):
    def setUp(self):
        self.checker = load_checker()

    def test_flags_third_party_and_server_imports(self):
        findings = self.checker.scan_source(
            "tui.py", "import requests\nimport http.server\n")
        messages = "\n".join(item["message"] for item in findings)
        self.assertIn("module not in stdlib allowlist: requests", messages)
        self.assertIn(
            "forbidden server/browser module import: http.server", messages)

    def test_flags_tui_listening_socket_and_bind(self):
        source = (
            "import socket\n"
            "def run():\n"
            "    sock = socket.socket()\n"
            "    sock.bind(('127.0.0.1', 1))\n"
            "    sock.listen()\n"
        )
        findings = self.checker.scan_source("tui.py", source)
        messages = "\n".join(item["message"] for item in findings)
        self.assertIn("must not call .bind()", messages)
        self.assertIn("must not call .listen()", messages)
        self.assertIn("socket.socket() is not allowed here", messages)

    def test_colabctl_allows_port_free_probe_only(self):
        clean = (
            "import socket\n"
            "def port_free(port):\n"
            "    sock = socket.socket()\n"
            "    sock.bind(('127.0.0.1', port))\n"
        )
        self.assertEqual(self.checker.scan_source("colabctl", clean), [])
        unsafe = (
            "import socket\n"
            "def lifecycle_ipc():\n"
            "    sock = socket.socket()\n"
            "    sock.bind(('127.0.0.1', 9999))\n"
            "    sock.listen()\n"
        )
        findings = self.checker.scan_source("colabctl", unsafe)
        messages = "\n".join(item["message"] for item in findings)
        self.assertIn("must not call .listen()", messages)
        self.assertIn("bind() is allowed in colabctl only inside port_free()",
                      messages)
        self.assertIn("socket.socket() is allowed in colabctl only inside "
                      "port_free()", messages)

    def test_repository_passes_allowlist(self):
        self.assertEqual(self.checker.collect_findings(REPO), [])


if __name__ == "__main__":
    unittest.main()
