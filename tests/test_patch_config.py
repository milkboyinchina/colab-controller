#!/usr/bin/env python3
"""Offline tests for remote/patch_config.py override resolution and checksums."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import unittest
import urllib.error
from importlib.machinery import SourceFileLoader
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PATCH_PATH = REPO / "remote" / "patch_config.py"


def load_patch_config():
    loader = SourceFileLoader("patch_config_test", str(PATCH_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class PatchConfigTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_patch_config()

    def _resolve(self, entries, variant=""):
        tree = json.dumps(entries).encode("utf-8")
        original = self.mod.request
        self.mod.request = lambda _url: tree
        try:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = self.mod.cmd_resolve(argparse.Namespace(
                    repo="owner/repo", variant=variant))
            return rc, out.getvalue(), err.getvalue()
        finally:
            self.mod.request = original

    def test_variant_selects_filename_token_for_single_file_repos(self):
        entries = [
            {"path": "Model-Q3_K_M.gguf"},
            {"path": "Model-Q4_K_M.gguf"},
            {"path": "mmproj-F16.gguf"},
        ]
        rc, out, _err = self._resolve(entries, "Q4_K_M")
        self.assertEqual(rc, 0)
        self.assertEqual(
            out.strip(),
            "https://huggingface.co/owner/repo/resolve/main/Model-Q4_K_M.gguf")
        with self.assertRaises(SystemExit):
            self._resolve(entries, "")

    def test_variant_directory_prefix_selects_first_shard(self):
        entries = [
            {"path": "unsloth/UD-Q2_K_XL/Model-UD-Q2_K_XL-00001-of-00002.gguf"},
            {"path": "unsloth/UD-Q2_K_XL/Model-UD-Q2_K_XL-00002-of-00002.gguf"},
            {"path": "other/Model-Q4_K_M.gguf"},
        ]
        rc, out, _err = self._resolve(entries, "unsloth/UD-Q2_K_XL")
        self.assertEqual(rc, 0)
        self.assertIn("Model-UD-Q2_K_XL-00001-of-00002.gguf", out)

    def test_checksum_falls_back_to_sha256sums_without_txt_and_lfs_oid(self):
        calls = []

        def fake_request(url):
            calls.append(url)
            if url.endswith("/SHA256SUMS.txt"):
                raise urllib.error.HTTPError(url, 404, "not found", {}, None)
            if url.endswith("/SHA256SUMS"):
                return ("a" * 64 + "  Model-Q4_K_M.gguf\n").encode("utf-8")
            if "/tree/main" in url:
                return json.dumps([
                    {"path": "Model-Q3_K_M.gguf",
                     "lfs": {"oid": "b" * 64}},
                ]).encode("utf-8")
            raise AssertionError(url)

        original = self.mod.request
        self.mod.request = fake_request
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = self.mod.cmd_sha(argparse.Namespace(
                    repo="owner/repo", url="", path="Model-Q4_K_M.gguf"))
            self.assertEqual(rc, 0)
            self.assertEqual(out.getvalue().strip(), "a" * 64)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = self.mod.cmd_sha(argparse.Namespace(
                    repo="owner/repo", url="", path="Model-Q3_K_M.gguf"))
            self.assertEqual(rc, 0)
            self.assertEqual(out.getvalue().strip(), "b" * 64)
        finally:
            self.mod.request = original


if __name__ == "__main__":
    unittest.main()
