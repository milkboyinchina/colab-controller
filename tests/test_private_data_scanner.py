#!/usr/bin/env python3
"""Self-check for the pre-publication private-data scanner (P0.8)."""

from __future__ import annotations

import importlib.util
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCANNER_PATH = REPO / "tests" / "check_private_data.py"


def load_scanner():
    loader = SourceFileLoader("check_private_data", str(SCANNER_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _s(*parts):
    return "".join(parts)


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.scanner = load_scanner()

    def test_detects_private_data_without_leaking_values(self):
        samples = {
            "Hugging Face token": _s("hf_", "a" * 24),
            "GitHub token": _s("ghp_", "b" * 28),
            "private or CGNAT IP": _s("100", ".100", ".7", ".9"),
            "absolute home path": _s("/ho", "me/alice/project/file"),
            "balance value": _s("Current ", "balance: ", "123.45"),
            "session usage/cost trace": _s("spent ", "2.92", " CU/", "1.36", " h"),
            "email address": _s("alice", "@", "example.com"),
            "Google OAuth token": _s("ya29.", "c" * 24),
            "Google OAuth refresh token": _s("1//0", "d" * 24),
            "Google OAuth/Colab credential": _s("client_", "secret = ", "abcdefghijklmnop"),
            "copyright holder name (personal identifier candidate)":
                _s("Copyright ", "(c) 2026 ", "alice"),
        }
        text = "\n".join(samples.values()) + "\n"
        findings = self.scanner.scan_text(text, "fixture.txt")
        labels = {item["label"] for item in findings}
        for expected in samples:
            self.assertIn(expected, labels)
        # Also catch a macOS home path and another private range.
        more = self.scanner.scan_text(
            _s("/Us", "ers/bob/work") + "\n" + _s("10", ".0.0.5") + "\n",
            "more.txt")
        more_labels = {item["label"] for item in more}
        self.assertIn("absolute home path", more_labels)
        self.assertIn("private or CGNAT IP", more_labels)

        rendered = "\n".join(self.scanner.format_finding(item) for item in findings)
        for value in samples.values():
            self.assertNotIn(value, rendered)
        self.assertNotIn("alice", rendered)
        self.assertNotIn("123.45", rendered)

    def test_public_examples_and_loopback_are_clean(self):
        clean = (
            "Endpoint is http://127.0.0.1:18081/v1\n"
            "The balance delta is authoritative; rates are 2.14 CU/hr.\n"
            "See version 0.8.1 and SSH key ~/.ssh/colabctl_ed25519.\n"
        )
        self.assertEqual(self.scanner.scan_text(clean, "clean.md"), [])

    def test_generated_private_paths_are_flagged(self):
        for rel in ("state/started_at", "telemetry/a.jsonl", "colab.env",
                    "ledger.jsonl", "ledger.md", "__pycache__/x.pyc",
                    "clients-out/aider/env", "logs/x.log", "id_ed25519.key"):
            self.assertIsNotNone(self.scanner.is_private_path(rel), rel)
        for rel in ("colab.env.example", "ledger.md.example", "tests/test_x.py",
                    "clients/aider/env", "README.md"):
            self.assertIsNone(self.scanner.is_private_path(rel), rel)

    def test_owner_approved_exceptions_do_not_hide_secrets(self):
        approved = [
            {"category": "measurement trace", "label": "session usage/cost trace",
             "location": "README.md:239"},
            {"category": "measurement trace", "label": "session usage/cost trace",
             "location": "history 94dc640f:TIERS.md:260"},
            {"category": "personal identifier",
             "label": "commit author email",
             "location": "history commit efc13196 author email"},
            {"category": "personal identifier",
             "label": "derived personal identifier token",
             "location": "README.md:82"},
        ]
        for item in approved:
            self.assertTrue(self.scanner.is_owner_approved(item), item)
        blocking = [
            {"category": "secret/token", "label": "Hugging Face token",
             "location": "README.md:1"},
            {"category": "bytecode", "label": "confidential value",
             "location": "README.md:1"},
            {"category": "balance/usage", "label": "balance value",
             "location": "README.md:1"},
            {"category": "personal identifier", "label": "email address",
             "location": "README.md:1"},
            {"category": "personal identifier",
             "label": "derived personal identifier token",
             "location": "docs/usability-test.md:1"},
        ]
        for item in blocking:
            self.assertFalse(self.scanner.is_owner_approved(item), item)
        rendered = self.scanner.format_finding(approved[0])
        self.assertTrue(rendered.startswith("ALLOWED (owner-approved)"))

    def test_scanner_source_itself_is_clean(self):
        text = SCANNER_PATH.read_text(encoding="utf-8")
        self.assertEqual(self.scanner.scan_text(text, "tests/check_private_data.py"), [])


if __name__ == "__main__":
    unittest.main()
