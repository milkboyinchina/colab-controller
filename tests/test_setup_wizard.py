#!/usr/bin/env python3
"""Offline tests for Phase 1: setup wizard, writer, spend/budget and auth probe.

No real Colab/network/OAuth/keygen installation is performed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import termios
import threading
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
CTL_PATH = REPO / "colabctl"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import setup_wizard as sw


def _s(*parts):
    return "".join(parts)


def load_colabctl():
    loader = SourceFileLoader("colabctl_phase1", str(CTL_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def prepared_detection():
    return {
        "offline": False,
        "dry_run": False,
        "read_only": False,
        "platform": "linux",
        "python": {"version": "3.12.3", "required": "3.12+", "ok": True},
        "tools": {
            "uv": {"found": True, "path": "/fake/uv"},
            "colab": {"found": True, "path": "/fake/colab",
                      "version_check": "detected"},
            "ssh": {"found": True, "path": "/fake/ssh"},
            "ssh-keygen": {"found": True, "path": "/fake/ssh-keygen"},
            "PATH": {"colab_on_path": True, "uv_on_path": True},
        },
        "keyring": {"status": "available (test; not unlocked)", "available": True},
        "auth": {"status": "AUTH_UNKNOWN", "code": "AUTH_UNKNOWN",
                 "checked": False, "message": "checked separately"},
        "checks": [
            {"name": "Python 3.12+", "ok": True, "detail": "found 3.12.3"},
            {"name": "uv", "ok": True, "detail": "/fake/uv"},
            {"name": "Colab CLI (colab 0.8.1)", "ok": True, "detail": "/fake/colab"},
            {"name": "SSH client", "ok": True, "detail": "/fake/ssh"},
            {"name": "ssh-keygen", "ok": True, "detail": "/fake/ssh-keygen"},
            {"name": "PATH", "ok": True, "detail": "uv and colab resolvable"},
            {"name": "keyring", "ok": True, "detail": "available (test)"},
            {"name": "auth", "ok": True, "detail": "checked separately before Start"},
        ],
        "prepared_host": True,
        "missing": [],
    }


def missing_detection():
    det = prepared_detection()
    det["tools"]["uv"] = {"found": False, "path": None}
    det["tools"]["colab"] = {"found": False, "path": None,
                             "version_check": "not checked in dry-run"}
    det["tools"]["PATH"] = {"colab_on_path": False, "uv_on_path": False}
    for item in det["checks"]:
        if item["name"] in ("uv", "Colab CLI (colab 0.8.1)", "PATH"):
            item["ok"] = False
            item["detail"] = "not found"
    det["prepared_host"] = False
    det["missing"] = ["uv", "Colab CLI (colab 0.8.1)", "PATH"]
    return det


def authenticated_result():
    return {
        "status": "authenticated",
        "code": "AUTH_OK",
        "checked": True,
        "message": "Google sign-in verified via `colab usage`.",
        "probe": {"argv": ["colab", "usage"], "non_interactive": True,
                  "timeout_seconds": sw.AUTH_TIMEOUT},
    }


class FakeTTY:
    def __init__(self, tty=True):
        self._tty = tty

    def isatty(self):
        return self._tty


class WriterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.env = self.root / "colab.env"
        self.example = self.root / "colab.env.example"
        shutil.copyfile(REPO / "colab.env.example", self.example)

    def tearDown(self):
        self._tmp.cleanup()

    def test_roundtrip_preserves_comments_backup_permissions_and_restore(self):
        original = (
            "# unrelated header\n"
            "COLAB_GPU=T4                  # inline gpu comment\n"
            "TIER=auto\n"
            "HF_TOKEN=not-a-real-secret\n"
            "CU_BUDGET_SOFT=20\n"
            "CU_BUDGET_HARD=40\n"
            "\n"
            "# trailing comment\n"
        ).replace("not-a-real-secret", _s("placeholder", "-", "value"))
        self.env.write_text(original, encoding="utf-8")
        os.chmod(self.env, 0o644)
        result = sw.update_env_file(self.env, {
            "COLAB_GPU": "L4", "TIER": "pro",
            "CU_BUDGET_SOFT": "5", "CU_BUDGET_HARD": "10",
        })
        self.assertTrue(result["changed"])
        self.assertTrue(result["backup_created"])
        updated = self.env.read_text(encoding="utf-8")
        self.assertIn("# unrelated header", updated)
        self.assertIn("# trailing comment", updated)
        self.assertIn("# inline gpu comment", updated)
        self.assertIn("COLAB_GPU=L4", updated)
        self.assertIn("TIER=pro", updated)
        self.assertIn("HF_TOKEN=placeholder-value", updated)
        self.assertEqual(self.env.stat().st_mode & 0o777, 0o600)
        bak = self.root / "colab.env.bak"
        self.assertEqual(bak.stat().st_mode & 0o777, 0o600)
        self.assertEqual(bak.read_text(encoding="utf-8"), original)
        restored = sw.restore_env_file(self.env)
        self.assertTrue(restored["restored"])
        self.assertTrue(restored["backup_kept"])
        self.assertIn("colab.env.bak", restored["message"])
        self.assertEqual(self.env.read_text(encoding="utf-8"), original)
        self.assertEqual(self.env.stat().st_mode & 0o777, 0o600)
        self.assertTrue(bak.exists())

    def test_new_file_from_template_mode_and_valid(self):
        result = sw.update_env_file(
            self.env, {"TIER": "free", "COLAB_HIGH_MEM": "false"},
            template_text=self.example.read_text(encoding="utf-8"))
        self.assertTrue(result["created"])
        self.assertFalse(result["backup_created"])
        self.assertEqual(self.env.stat().st_mode & 0o777, 0o600)
        values = sw.parse_env_text(self.env.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["TIER"], "free")
        self.assertEqual(values["COLAB_HIGH_MEM"], "false")
        self.assertIn("# colabctl configuration", self.env.read_text(encoding="utf-8"))

    def test_validation_before_replace_leaves_original_untouched(self):
        original = self.example.read_text(encoding="utf-8")
        self.env.write_text(original, encoding="utf-8")
        before = self.env.read_bytes()
        bad_updates = [
            {"NOT_A_KEY": "x"},
            {"TIER": "bogus"},
            {"CU_BUDGET_SOFT": "99", "CU_BUDGET_HARD": "10"},
            {"COLAB_GPU": "BOGUS"},
            {"POLY_PORT": "8080"},
            {"POLY_MODEL": "NOPE"},
            {"IDLE_MIN": "zero"},
            {"MAX_SESSION_MIN": "0"},
            {"IDLE_MIN": "-1"},
            {"IDLE_MIN": "20000"},
            {"MAX_SESSION_MIN": "20000"},
            {"IDLE_MIN": "600", "MAX_SESSION_MIN": "300"},
            {"WATCH_POLL": "1"},
            {"UNREACHABLE_STOP_MIN": "0"},
            {"HEALTH_TIMEOUT": "30"},
            {"PRO_MIN_RAM_GB": "1"},
            {"POLY_CONTEXT": "512"},
            {"TUNNEL_PORT": "80"},
            {"POLY_KV": "bogus"},
            {"COLAB_PROJECT": "/"},
            {"COLAB_PROJECT": "/content"},
            {"POLY_DATA": "/content/../etc"},
            {"POLY_REF": ""},
            {"POLY_REF": "bad ref"},
            {"POLY_REF": "-evil"},
            {"POLY_REF": "a..b"},
            {"POLY_REF": "bad;command"},
            {"POLY_REF": "x" * 129},
        ]
        for updates in bad_updates:
            with self.subTest(updates=updates):
                with self.assertRaises(sw.SetupError):
                    sw.update_env_file(self.env, updates)
                self.assertEqual(self.env.read_bytes(), before)
                self.assertFalse((self.root / "colab.env.bak").exists())
        self.assertFalse(list(self.root.glob(".*.tmp")))

    def test_symlink_refusal_target_backup_and_restore(self):
        real = self.root / "real.env"
        real.write_text(self.example.read_text(encoding="utf-8"), encoding="utf-8")
        os.symlink(real, self.env)
        for call in (
            lambda: sw.update_env_file(self.env, {"TIER": "free"}),
            lambda: sw.restore_env_file(self.env),
        ):
            with self.assertRaises(sw.SetupError) as ctx:
                call()
            self.assertIn("symlink", str(ctx.exception))

        self.env.unlink()
        self.env.write_text(self.example.read_text(encoding="utf-8"), encoding="utf-8")
        bak_target = self.root / "real.bak"
        bak_target.write_text(self.env.read_text(encoding="utf-8"), encoding="utf-8")
        os.symlink(bak_target, self.root / "colab.env.bak")
        with self.assertRaises(sw.SetupError) as ctx:
            sw.update_env_file(self.env, {"TIER": "free"})
        self.assertIn("symlink", str(ctx.exception))
        with self.assertRaises(sw.SetupError) as ctx:
            sw.restore_env_file(self.env)
        self.assertIn("symlink", str(ctx.exception))

    def test_restore_missing_and_invalid_backup(self):
        with self.assertRaises(sw.SetupError):
            sw.restore_env_file(self.env)
        bak = self.root / "colab.env.bak"
        bak.write_text("TIER=bogus\n", encoding="utf-8")
        with self.assertRaises(sw.SetupError):
            sw.restore_env_file(self.env)
        self.assertFalse(self.env.exists())

    def test_no_temp_files_after_success(self):
        sw.update_env_file(self.env, {"TIER": "free"},
                           template_text=self.example.read_text(encoding="utf-8"))
        leftovers = [p.name for p in self.root.iterdir()
                     if p.name.startswith(".") and p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])


class SafeConfigTests(unittest.TestCase):
    def test_config_json_omits_secret_values_and_unknown_keys(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        env = root / "colab.env"
        secret = _s("hf_", "a" * 24)
        env.write_text(f"HF_TOKEN={secret}\nTUNNEL_IDENTITY=/tmp/key\n", encoding="utf-8")
        defaults = sw.parse_env_text((REPO / "colab.env.example").read_text(encoding="utf-8"))[0]
        cfg = dict(defaults)
        cfg.update(sw.parse_env_text(env.read_text(encoding="utf-8"))[0])
        payload = sw.safe_config_payload(cfg, defaults, env, unknown=["WEIRD_KEY"])
        text = json.dumps(payload)
        self.assertNotIn(secret, text)
        self.assertNotIn("TUNNEL_IDENTITY", payload["settings"])
        self.assertTrue(payload["secret_fields"]["HF_TOKEN"]["configured"])
        self.assertEqual(payload["unknown_keys"], ["WEIRD_KEY"])
        self.assertEqual(payload["schema_version"], 1)


class BudgetSpendTests(unittest.TestCase):
    def test_budget_formatting_light_standard_custom_and_free(self):
        light = "\n".join(sw.format_budget_lines("light", 5, 10, "T4", 2.0, False))
        self.assertIn("5 CU", light)
        self.assertIn("10 CU", light)
        self.assertIn("Historical ledger usage: 2.00 CU", light)
        self.assertIn("not counted; budgets are per session", light)
        self.assertIn("local per-session stop threshold", light)
        self.assertIn("historical ledger spend is not counted", light)
        self.assertIn("Soft 5 CU is a warning threshold only", light)
        self.assertIn("hard 10 CU auto-stops the running session", light)
        self.assertIn("Each new session starts at 0 CU", light)
        self.assertIn("overshoot", light)
        self.assertIn("not a guaranteed account cap", light)
        self.assertNotIn("Remaining under", light)
        self.assertNotIn("8.00 CU", light)
        self.assertIn("4.6", sw.budget_estimates_text())
        self.assertIn("3.7", sw.budget_estimates_text())
        self.assertIn("18.4", sw.budget_estimates_text())
        self.assertIn("14.7", sw.budget_estimates_text())
        self.assertEqual(sw.estimated_hours(10, "T4"), 4.6)
        self.assertEqual(sw.estimated_hours(10, "L4"), 3.7)
        self.assertEqual(sw.estimated_hours(40, "T4"), 18.4)
        self.assertEqual(sw.estimated_hours(40, "L4"), 14.7)
        standard = "\n".join(sw.format_budget_lines("standard", 20, 40, "L4", 0.0, False))
        self.assertIn("20 CU", standard)
        self.assertIn("40 CU", standard)
        custom = "\n".join(sw.format_budget_lines("custom", 7, 17, "T4", 1.0, False))
        self.assertIn("Custom", custom)
        self.assertIn("17 CU hard / 7 CU soft per session", custom)
        self.assertIn("Historical ledger usage: 1.00 CU", custom)
        # High historical ledger spend is informational only (not a total limit).
        high_ledger = "\n".join(
            sw.format_budget_lines("light", 5, 10, "T4", 12.0, False))
        self.assertIn("Historical ledger usage: 12.00 CU", high_ledger)
        self.assertIn("not counted; budgets are per session", high_ledger)
        self.assertNotIn("already reached", high_ledger)
        self.assertNotIn("refuse", high_ledger)
        free = "\n".join(sw.format_budget_lines("none", None, None, "T4", 0.0, True))
        self.assertIn("CU metering depends", free)
        self.assertIn("no local CU soft/hard limits", free)
        self.assertIn("Google Colab may stop the Free-shaped VM without warning",
                      free)
        self.assertIn("not a budget limit", free)
        self.assertNotIn("no CU metering", free)
        self.assertNotIn("guaranteed account cap", free)

    def test_spend_confirmation_profile_aware(self):
        free = sw.spend_confirmation("free", "T4")
        self.assertFalse(free["is_paid"])
        self.assertNotIn("paid gpu", (free["headline"] + " " + free["detail"]).lower())
        self.assertNotIn("paid", free["headline"].lower())
        self.assertIn("CU metering depends", free["headline"])
        t4 = sw.spend_confirmation("paid-t4", "T4")
        l4 = sw.spend_confirmation("paid-l4", "L4")
        self.assertTrue(t4["is_paid"] and l4["is_paid"])
        self.assertNotEqual(t4["startup_estimate_cu"], l4["startup_estimate_cu"])
        self.assertIn("T4", t4["headline"])
        self.assertIn("L4", l4["headline"])
        self.assertTrue(sw.confirm_spend("free", "T4", assume_yes=False,
                                         interactive=False))
        self.assertFalse(sw.confirm_spend("paid-t4", "T4", assume_yes=False,
                                          interactive=False))
        self.assertTrue(sw.confirm_spend("paid-t4", "T4", assume_yes=True,
                                         interactive=False))
        out = io.StringIO()
        self.assertTrue(sw.confirm_spend(
            "paid-l4", "L4", assume_yes=False, interactive=True,
            input_fn=lambda _p: "y", out=out))
        self.assertIn("L4", out.getvalue())

    def test_model_catalog_covers_known_models_and_gpu_costs(self):
        paid_pairs = {(e["family"], e["model"])
                      for e in sw.PAID_MODEL_CHOICES}
        known_pairs = {(fam, model) for fam, models in sw.KNOWN_MODELS.items()
                       for model in models}
        self.assertEqual(paid_pairs, known_pairs)
        self.assertEqual(len(paid_pairs), len(sw.PAID_MODEL_CHOICES))
        free_pairs = {(e["family"], e["model"])
                      for e in sw.FREE_MODEL_CHOICES}
        self.assertEqual(free_pairs, {
            ("inkling", "UD-Q2_K_XL"), ("inkling", "IQ3_S"),
            ("lfm25", "UD-Q3_K_XL")})
        for entry in sw.PAID_MODEL_CHOICES + sw.FREE_MODEL_CHOICES:
            for gpu in ("T4", "L4"):
                self.assertGreaterEqual(sw._entry_context(entry, gpu), 1024)
        t4 = sw.gpu_cost_text("T4")
        l4 = sw.gpu_cost_text("L4")
        self.assertIn("2.17 CU/hr", t4)
        self.assertIn("4.6 h", t4)
        self.assertIn("18.4 h", t4)
        self.assertIn("2.72 CU/hr", l4)
        self.assertIn("3.7 h", l4)
        self.assertIn("14.7 h", l4)
        self.assertIn("~5-8 min", t4)
        self.assertNotEqual(t4, l4)

    def test_plain_menu_fallback_number_id_and_invalid_reprompt(self):
        options = [
            {"id": "qwen4/UD-Q2_K_XL", "label": "qwen4 / UD-Q2_K_XL"},
            {"id": "tiel/UD-IQ3_XXS", "label": "tiel / UD-IQ3_XXS"},
        ]
        out = io.StringIO()
        answers = iter(["bogus", "2"])
        idx = sw.interactive_menu(
            "Pick:", options, default=0,
            reader=lambda _p: next(answers), out=out)
        self.assertEqual(idx, 1)
        self.assertIn("Choose a number 1-2 or an option id", out.getvalue())
        self.assertIn("INPUT: type a number 1-2", out.getvalue())
        self.assertNotIn("\x1b[", out.getvalue())
        out2 = io.StringIO()
        idx2 = sw.interactive_menu(
            "Pick:", options, default=0,
            reader=lambda _p: "qwen4/UD-Q2_K_XL", out=out2)
        self.assertEqual(idx2, 0)
        out3 = io.StringIO()
        idx3 = sw.interactive_menu(
            "Pick:", options, default=1,
            reader=lambda _p: "", out=out3)
        self.assertEqual(idx3, 1)

    def test_menu_plain_overrides_and_dumb_term(self):
        class TtyStringIO(io.StringIO):
            def isatty(self):
                return True

        stream = TtyStringIO()
        self.assertTrue(sw._menu_enabled(stream, stream,
                                         {"TERM": "xterm-256color"}))
        self.assertFalse(sw._menu_enabled(stream, stream, {"TERM": "dumb"}))
        self.assertFalse(sw._menu_enabled(stream, stream,
                                          {"TERM": "xterm-256color",
                                           "COLABCTL_PLAIN_MENU": "1"}))
        self.assertFalse(sw._menu_enabled(io.StringIO(), io.StringIO(),
                                          {"TERM": "xterm-256color"}))


class AuthProbeTests(unittest.TestCase):
    def _env_with_fake_colab(self, tmp: Path):
        bindir = tmp / "bin"
        bindir.mkdir()
        colab = bindir / "colab"
        colab.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(colab, 0o755)
        env = dict(os.environ)
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        return env

    def test_probe_fixed_argv_env_stdin_and_timeout(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp = Path(temp.name)
        env = self._env_with_fake_colab(tmp)
        out = _s("Current balance: ", "1.00", " compute units\n") + \
            "Usage rate: 0.00/hr\nActive assignments: 0\n"
        completed = subprocess.CompletedProcess(["colab", "usage"], 0, out, "")
        with mock.patch.object(sw.subprocess, "run", return_value=completed) as run:
            result = sw.probe_auth(env=env, timeout=7)
        self.assertEqual(result["status"], "authenticated")
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["colab", "usage"])
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["timeout"], 7)
        self.assertFalse(kwargs.get("shell", False))
        self.assertEqual(kwargs["env"]["BROWSER"], "/bin/false")
        self.assertEqual(kwargs["env"]["DISPLAY"], "")
        self.assertEqual(result["probe"]["argv"], ["colab", "usage"])

    def test_probe_missing_cli_timeout_and_unknown(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp = Path(temp.name)
        empty = dict(os.environ)
        empty["PATH"] = str(tmp)
        missing = sw.probe_auth(env=empty)
        self.assertEqual(missing["status"], "AUTH_UNKNOWN")
        self.assertEqual(missing["code"], "NO_CLI")

        env = self._env_with_fake_colab(tmp)
        with mock.patch.object(sw.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired(["colab"], 1)):
            timed = sw.probe_auth(env=env, timeout=1)
        self.assertEqual(timed["status"], "AUTH_UNKNOWN")

        completed = subprocess.CompletedProcess(["colab", "usage"], 1, "", "mystery")
        with mock.patch.object(sw.subprocess, "run", return_value=completed):
            unknown = sw.probe_auth(env=env)
        self.assertEqual(unknown["status"], "AUTH_UNKNOWN")

    def test_classification_authenticated_unauthenticated_unknown(self):
        good = _s("Current balance: ", "1.00", " compute units\n") + \
            "Usage rate: 0.00/hr\n"
        self.assertEqual(sw.classify_auth_output(0, good, "")[0], "authenticated")
        auth_url = _s("To authorize colab-cli, visit this URL: ",
                      "https://accounts.google.com/o/oauth2/auth\n")
        self.assertEqual(sw.classify_auth_output(
            1, "Enter the authorization code: ", auth_url)[0], "unauthenticated")
        self.assertEqual(sw.classify_auth_output(
            1, "", "network timeout")[0], "AUTH_UNKNOWN")

    def test_payload_never_contains_account_output(self):
        result = authenticated_result()
        payload = sw.auth_payload(result)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["auth_command"], "colab usage")
        self.assertEqual(payload["retry_command"], "colabctl auth")
        self.assertEqual(payload["foreground_verify_command"], "colabctl auth --verify")
        text = json.dumps(payload)
        self.assertNotIn("Current balance", text)
        self.assertNotIn("compute units", text)

    def test_foreground_verify_non_tty_and_tty(self):
        with mock.patch.object(sys, "stdin", FakeTTY(False)):
            with mock.patch.object(sw.subprocess, "run") as run:
                result = sw.foreground_verify()
        self.assertFalse(result["probe"]["inherited_tty"])
        run.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            env = self._env_with_fake_colab(Path(tmp))
            with mock.patch.object(sys, "stdin", FakeTTY(True)), \
                    contextlib.redirect_stdout(io.StringIO()):
                with mock.patch.object(sw.subprocess, "run",
                                       return_value=subprocess.CompletedProcess([], 0)) as run:
                    with mock.patch.object(sw, "probe_auth",
                                           return_value=authenticated_result()):
                        result = sw.foreground_verify(env=env)
            self.assertEqual(result["status"], "authenticated")
            self.assertEqual(run.call_args[0][0], ["colab", "usage"])

    def test_retry_and_foreground_fallback_never_provision(self):
        calls = {"probe": 0, "verify": 0}

        def probe():
            calls["probe"] += 1
            if calls["probe"] == 1:
                return {"status": "AUTH_UNKNOWN", "code": "AUTH_UNKNOWN",
                        "checked": True, "message": "unknown"}
            return {"status": "authenticated", "code": "AUTH_OK",
                    "checked": True, "message": "ok"}

        def verify():
            calls["verify"] += 1
            return {"status": "authenticated", "code": "AUTH_OK",
                    "checked": True, "message": "ok"}

        answers = iter(["r"])
        out = io.StringIO()
        result = sw.run_auth_flow(probe_fn=probe, verify_fn=verify,
                                  input_fn=lambda _p: next(answers), out=out,
                                  interactive=True)
        self.assertEqual(result["status"], "authenticated")
        self.assertEqual(calls, {"probe": 2, "verify": 0})
        text = out.getvalue()
        self.assertIn("colab usage", text)
        self.assertIn("Retry", text)
        self.assertIn("AUTH_UNKNOWN", text)

        calls = {"probe": 0, "verify": 0}

        def probe_unknown():
            calls["probe"] += 1
            return {"status": "AUTH_UNKNOWN", "code": "AUTH_UNKNOWN",
                    "checked": True, "message": "unknown"}

        def verify_ok():
            calls["verify"] += 1
            return {"status": "authenticated", "code": "AUTH_OK",
                    "checked": True, "message": "ok"}

        with mock.patch.object(sys, "stdin", FakeTTY(True)):
            out2 = io.StringIO()
            answers = iter(["v"])
            result2 = sw.run_auth_flow(probe_fn=probe_unknown,
                                       verify_fn=verify_ok,
                                       input_fn=lambda _p: next(answers),
                                       out=out2, interactive=True)
        self.assertEqual(result2["status"], "authenticated")
        self.assertEqual(calls, {"probe": 1, "verify": 1})
        self.assertIn("Foreground verification", out2.getvalue())

    def test_auth_cli_json_and_verify_json_rejected(self):
        mod = load_colabctl()
        out = io.StringIO()
        with mock.patch.object(sw, "probe_auth", return_value=authenticated_result()):
            with contextlib.redirect_stdout(out):
                code = mod.main(["auth", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["schema_version"], 1)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(err):
            code = mod.main(["auth", "--verify", "--json"])
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", err.getvalue())


class SetupCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.mod.ROOT = self.root
        self.mod.ENV_FILE = self.root / "colab.env"
        self.mod.ENV_EXAMPLE = REPO / "colab.env.example"
        self.mod.STATE = self.root / "state"
        self.mod.TELEMETRY = self.root / "telemetry"
        self.mod.LEDGER_JSONL = self.root / "ledger.jsonl"
        self.mod.LEDGER_MD = self.root / "ledger.md"
        self.mod.LEDGER_EXAMPLE = REPO / "ledger.md.example"
        self.mod.CLIENTS_SRC = REPO / "clients"
        self.mod.CLIENTS_OUT = self.root / "clients-out"

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, argv, answers=None, detection=None, probe=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            if detection is not None:
                stack.enter_context(mock.patch.object(
                    sw, "detect_environment", return_value=detection))
            if probe is not None:
                stack.enter_context(mock.patch.object(
                    sw, "probe_auth", return_value=probe))
            if answers is not None:
                iterator = iter(answers)

                def fake_input(prompt=""):
                    sys.stdout.write(prompt)
                    sys.stdout.flush()
                    return next(iterator)

                stack.enter_context(mock.patch("builtins.input",
                                               side_effect=fake_input))
            try:
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    code = self.mod.main(argv)
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_offline_no_side_effects_json_and_overrides(self):
        copy = self.root / "checkout"
        copy.mkdir()
        shutil.copy2(REPO / "colabctl", copy / "colabctl")
        shutil.copy2(REPO / "setup_wizard.py", copy / "setup_wizard.py")
        shutil.copy2(REPO / "colab.env.example", copy / "colab.env.example")
        home = self.root / "fake-home"
        home.mkdir()
        env = dict(os.environ)
        env["HOME"] = str(home)
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        env["COLABCTL_OFFLINE"] = "1"

        def snapshot():
            items = []
            for base in (copy, home):
                for path in sorted(base.rglob("*")):
                    rel = str(path.relative_to(base))
                    if path.is_file():
                        items.append(("f", str(base.name), rel,
                                      path.read_bytes(), path.stat().st_mode & 0o777))
                    elif path.is_dir():
                        items.append(("d", str(base.name), rel, b"", 0))
            return items

        before = snapshot()
        argv = [sys.executable, str(copy / "colabctl"), "setup", "--dry-run",
                "--json", "--yes", "--install-cli", "--autostart"]
        proc1 = subprocess.run(argv, cwd=str(copy), env=env, text=True,
                               capture_output=True, timeout=30)
        proc2 = subprocess.run(argv, cwd=str(copy), env=env, text=True,
                               capture_output=True, timeout=30)
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        self.assertEqual(proc1.stdout, proc2.stdout)
        payload = json.loads(proc1.stdout)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["offline"])
        self.assertFalse(payload["applied"])
        self.assertFalse(payload["selection"]["autostart"])
        self.assertEqual(payload["auth"]["status"], "AUTH_UNKNOWN")
        self.assertEqual(payload["auth"]["code"], "DRY_RUN_NO_AUTH")
        self.assertFalse(payload["auth"]["checked"])
        self.assertEqual(set(payload["overridden_flags"]),
                         {"--yes", "--install-cli", "--autostart"})
        self.assertIn("detection", payload)
        self.assertIn("review", payload)
        self.assertIn("env_diff", payload)
        self.assertEqual(snapshot(), before)
        self.assertFalse((copy / "colab.env").exists())
        self.assertFalse((copy / "colab.env.bak").exists())
        self.assertFalse((copy / "state").exists())
        self.assertFalse((copy / "__pycache__").exists())

    def test_review_no_writes_and_yes_applies_exact_previewed_diff(self):
        self.mod.ENV_FILE.write_text(
            (REPO / "colab.env.example").read_text(encoding="utf-8"),
            encoding="utf-8")
        os.chmod(self.mod.ENV_FILE, 0o644)
        original = self.mod.ENV_FILE.read_bytes()
        # Paid, T4, default model, Light, default caps, no autostart, No.
        answers = ["2", "1", "", "1", "", "", "n", "n"]
        code, out, err = self.run_cli(["setup"], answers=answers,
                                      detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertEqual(self.mod.ENV_FILE.read_bytes(), original)
        self.assertFalse((self.root / "colab.env.bak").exists())
        self.assertFalse((self.root / "state").exists())
        self.assertIn("Allowed colab.env diff", out)
        self.assertIn("Apply these changes? [y/N]", out)
        self.assertIn("TIER: auto -> pro", out)
        self.assertIn("CU_BUDGET_HARD: 40 -> 10", out)
        self.assertIn("Not a guaranteed account cap".lower(), out.lower())
        self.assertIn("Idle cap: stop the session after this many minutes with no requests; 0 = no idle stop (max 10080).", out)
        self.assertIn("Wall cap: maximum session duration in minutes, even while requests keep arriving (required, 1-10080).", out)
        self.assertIn("Idle cap:      30 min (stop after no requests)", out)
        self.assertIn("Wall cap:      180 min (maximum session duration)", out)
        self.assertIn("Change caps later: ./colabctl config set "
                      "IDLE_MIN=45 MAX_SESSION_MIN=120", out)

        answers = ["2", "1", "", "1", "", "", "n", "y"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection(),
            probe=authenticated_result())
        self.assertEqual(code, 0, err)
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["TIER"], "pro")
        self.assertEqual(values["COLAB_GPU"], "T4")
        self.assertEqual(values["CU_BUDGET_SOFT"], "5")
        self.assertEqual(values["CU_BUDGET_HARD"], "10")
        self.assertEqual(values["CLEANUP_ON_FAILURE"], "true")
        self.assertEqual(self.mod.ENV_FILE.stat().st_mode & 0o777, 0o600)
        bak = self.root / "colab.env.bak"
        self.assertTrue(bak.exists())
        self.assertEqual(bak.read_bytes(), original)
        self.assertEqual(out.count("TIER: auto -> pro"), 1)
        self.assertIn("Setup complete.", out)
        self.assertIn("Change idle/wall caps later with", out)
        self.assertIn("config set IDLE_MIN=45 MAX_SESSION_MIN=120", out)

    def test_apply_yes_offline_json_and_files(self):
        code, out, err = self.run_cli(
            ["setup", "--yes", "--offline", "--plan", "paid-l4",
             "--budget", "custom", "--soft", "7", "--hard", "17",
             "--no-autostart", "--json"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["applied"])
        self.assertEqual(payload["auth"]["code"], "OFFLINE_NO_AUTH")
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["COLAB_GPU"], "L4")
        self.assertEqual(values["CU_BUDGET_SOFT"], "7")
        self.assertEqual(values["CU_BUDGET_HARD"], "17")
        self.assertEqual(values["CLEANUP_ON_FAILURE"], "true")
        self.assertFalse((self.root / "state").exists())

    def test_idle_zero_disables_idle_stop_warns_paid_cost_and_wall_required(self):
        self.assertEqual(sw.validate_config_value("IDLE_MIN", "0"), "0")
        with self.assertRaises(sw.SetupError):
            sw.validate_config_value("MAX_SESSION_MIN", "0")

        # Interactive: idle 0 + wall 120 prints the paid cost warning and review.
        answers = ["2", "1", "", "1", "0", "120", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("0 = no idle stop", out)
        self.assertIn("Warning: no idle stop", out)
        self.assertIn("paid T4 session can keep consuming compute units while idle",
                      out)
        self.assertIn("Idle cap:      0 min (disabled — no idle stop)", out)
        self.assertIn("Wall cap:      120 min", out)
        self.assertIn("No idle stop (IDLE_MIN=0)", out)
        self.assertFalse((self.root / "colab.env").exists())

        # Noninteractive apply records IDLE_MIN=0 and rejects wall 0.
        code, out, err = self.run_cli(
            ["setup", "--yes", "--offline", "--plan", "paid-t4",
             "--budget", "light", "--idle-min", "0", "--max-session-min", "120",
             "--no-autostart", "--json"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["applied"])
        warnings = "\n".join(payload["review"]["warnings"])
        self.assertIn("No idle stop (IDLE_MIN=0)", warnings)
        self.assertIn("paid T4 session can keep consuming compute units", warnings)
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["IDLE_MIN"], "0")
        self.assertEqual(values["MAX_SESSION_MIN"], "120")

        code, out, err = self.run_cli(
            ["setup", "--yes", "--offline", "--plan", "paid-t4",
             "--max-session-min", "0", "--no-autostart"],
            detection=prepared_detection())
        self.assertNotEqual(code, 0)
        self.assertIn("MAX_SESSION_MIN must be 1-10080", err)

    def test_short_wall_cap_warns_about_cold_start_interaction(self):
        code, out, err = self.run_cli(
            ["setup", "--yes", "--offline", "--plan", "paid-t4",
             "--budget", "light", "--idle-min", "5", "--max-session-min", "8",
             "--no-autostart", "--json"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        warnings = "\n".join(payload["review"]["warnings"])
        self.assertIn("Wall cap (8 min) is not longer than the typical cold start",
                      warnings)
        self.assertIn("cold start counts toward MAX_SESSION_MIN", warnings)

        answers = ["1", "", "5", "6", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Warning: Wall cap (6 min) is not longer than the typical cold start",
                      out)
        self.assertIn("~4-6 min Free-shaped", out)

    def test_interactive_wall_zero_reprompts_until_valid(self):
        answers = ["2", "1", "", "1", "", "0", "120", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Wall cap must be at least 1 minute (0 is not allowed; "
                      "the wall cap cannot be disabled).", out)
        self.assertEqual(out.count("Wall cap in minutes"), 2)
        self.assertIn("Wall cap:      120 min", out)
        self.assertFalse((self.root / "colab.env").exists())

    def test_cap_bounds_and_order_reprompt(self):
        answers = ["2", "1", "", "1", "20000", "600", "300", "20000", "10080", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Idle cap must be 0 (no idle stop) or 1-10080 minutes.",
                      out)
        self.assertIn("Wall cap must be at least the idle cap (600 min)", out)
        self.assertIn("Wall cap must be at most 10080 minutes (7 days).", out)
        self.assertIn("Warning: long cap (over 24 h; idle 600 min / wall 10080 min)",
                      out)
        self.assertIn("Wall cap:      10080 min", out)
        self.assertFalse((self.root / "colab.env").exists())

    def test_custom_budget_reprompts_negative_and_hard_below_soft(self):
        answers = ["2", "1", "", "3", "bad", "-1", "20", "0", "10", "60", "", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Soft threshold must be an integer >= 0.", out)
        self.assertIn("Soft threshold must be >= 0.", out)
        self.assertIn("Hard threshold must be >= 1.", out)
        self.assertIn("Hard threshold must be >= soft threshold (20 CU).", out)
        self.assertIn("Budget choice: Custom — 60 CU hard / 20 CU soft", out)
        self.assertFalse((self.root / "colab.env").exists())

    def test_interactive_idle_negative_and_invalid_require_reentry(self):
        answers = ["2", "1", "", "1", "-5", "bad", "30", "120", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Idle cap must be 0 (no idle stop) or 1-10080 minutes.",
                      out)
        self.assertIn("Idle cap must be an integer >= 0 (0 = no idle stop).", out)
        self.assertIn("Idle cap:      30 min (stop after no requests)", out)
        self.assertFalse((self.root / "colab.env").exists())

    def test_duration_inputs_accept_hours_minutes_and_combined_units(self):
        for raw, expected in (("30", 30), ("1h", 60), ("2h", 120),
                              ("1.5h", 90), ("90m", 90), ("1h30m", 90),
                              ("7d", 10080), ("60s", 1), ("0h", 0)):
            with self.subTest(raw=raw):
                self.assertEqual(sw.parse_duration_minutes(raw), expected)
        self.assertEqual(sw.parse_duration_seconds("45m"), 2700)
        self.assertEqual(sw.parse_duration_seconds("1h"), 3600)
        self.assertEqual(sw.parse_duration_seconds("30s"), 30)
        for bad in ("abc", "1.5m", "2h-", "1h30", "", "-1h"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sw.parse_duration_minutes(bad)

        # Interactive setup: enter idle/wall caps as hours.
        answers = ["2", "1", "", "1", "1h", "2h", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Idle cap:      60 min (stop after no requests)", out)
        self.assertIn("Wall cap:      120 min (maximum session duration)", out)
        self.assertIn("Idle cap in minutes or hours", out)
        self.assertIn("Wall cap in minutes or hours", out)

        # Noninteractive setup flags accept the same duration forms.
        code, out, err = self.run_cli(
            ["setup", "--yes", "--offline", "--plan", "paid-t4",
             "--budget", "light", "--idle-min", "1h",
             "--max-session-min", "2h", "--no-autostart", "--json"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["selection"]["idle_min"], 60)
        self.assertEqual(payload["selection"]["max_session_min"], 120)
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["IDLE_MIN"], "60")
        self.assertEqual(values["MAX_SESSION_MIN"], "120")

    def test_setup_reports_local_port_availability_and_next_free_suggestion(self):
        with mock.patch.object(sw, "local_port_available", return_value=True):
            code, out, err = self.run_cli(
                ["setup", "--dry-run", "--plan", "free"],
                detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Local port:    TUNNEL_PORT 18081 free locally", out)
        self.assertIn("Remote port:   POLY_PORT auto (probed 8081-8099 inside the VM at Start)", out)

        with mock.patch.object(sw, "local_port_available", return_value=False), \
                mock.patch.object(sw, "next_free_local_port", return_value=18082):
            code, out, err = self.run_cli(
                ["setup", "--dry-run", "--plan", "free"],
                detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Local port:    TUNNEL_PORT 18081 in use locally; next free: 18082", out)
        self.assertIn("Local TUNNEL_PORT 18081 is in use", out)
        self.assertIn("next free local port: 18082", out)
        self.assertIn("changed deliberately", out)

    def test_free_setup_idle_zero_warns_about_metered_accounts(self):
        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--plan", "free", "--idle-min", "0"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Idle cap:      0 min (disabled — no idle stop)", out)
        self.assertIn("Free-shaped profile", out)
        self.assertIn("No idle stop (IDLE_MIN=0)", out)
        self.assertIn("metered", out)
        self.assertIn("local CU thresholds do not gate", out)

    def test_free_setup_review_no_paid_gpu_and_account_dependent_metering(self):
        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--plan", "free"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("CU metering depends", out)
        self.assertNotIn("no CU metering", out)
        self.assertNotIn("paid GPU", out)
        self.assertIn("HEALTH_TIMEOUT is set to 2700s", out)

    def test_fresh_host_guidance_and_config_only_resume(self):
        code, out, err = self.run_cli(
            ["setup", "--yes", "--plan", "free", "--no-autostart",
             "--offline", "--json"],
            detection=missing_detection())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["applied"])
        self.assertFalse(payload["prepared_host"])
        free_values = sw.parse_env_text(
            self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(free_values["TIER"], "free")
        self.assertEqual(free_values["HEALTH_TIMEOUT"], "2700")
        self.assertIn("commands", payload)
        commands = "\n".join(cmd for cmds in payload["commands"].values() for cmd in cmds)
        self.assertIn("uv tool install google-colab-cli", commands)
        self.assertNotIn("curl", commands)
        self.assertTrue(self.mod.ENV_FILE.exists())

        self.mod.ENV_FILE.unlink()
        code, out, err = self.run_cli(
            ["setup"], answers=["n"], detection=missing_detection())
        self.assertEqual(code, 0)
        self.assertFalse(self.mod.ENV_FILE.exists())
        self.assertIn("Continue with configuration-only setup", out)
        self.assertIn("Stopped before writing anything", out)

    def test_setup_model_and_gpu_selection_noninteractive(self):
        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--json", "--plan", "paid-l4",
             "--model", "qwen4/UD-Q3_K_XL"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        selection = payload["selection"]
        self.assertEqual(selection["plan"], "paid-l4")
        self.assertEqual(selection["gpu"], "L4")
        self.assertEqual(selection["family"], "qwen4")
        self.assertEqual(selection["model"], "UD-Q3_K_XL")
        self.assertEqual(selection["context"], "131072")
        self.assertEqual(payload["review"]["profile"],
                         {"family": "qwen4", "model": "UD-Q3_K_XL",
                          "context": "131072", "tier": "pro"})
        self.assertEqual(payload["review"]["gpu_cost"]["gpu"], "L4")
        self.assertEqual(payload["review"]["gpu_cost"]["rate_cu_hr"], 2.72)
        diff_map = {item["key"]: (item["old"], item["new"])
                    for item in payload["env_diff"]}
        self.assertEqual(diff_map["COLAB_GPU"], ("T4", "L4"))
        self.assertEqual(diff_map["POLY_MODEL"],
                         ("UD-Q2_K_XL", "UD-Q3_K_XL"))
        self.assertEqual(diff_map["POLY_CONTEXT"], ("65536", "131072"))
        self.assertEqual(diff_map["TIER"], ("auto", "pro"))

        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--json", "--gpu", "l4",
             "--family", "tiel", "--model", "UD-IQ3_XXS"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        selection = json.loads(out)["selection"]
        self.assertEqual((selection["plan"], selection["gpu"],
                          selection["family"], selection["model"],
                          selection["context"]),
                         ("paid-l4", "L4", "tiel", "UD-IQ3_XXS", "65536"))

        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--json", "--plan", "paid-t4",
             "--model", "qwen4/UD-IQ2_XS", "--context", "32768"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        selection = json.loads(out)["selection"]
        self.assertEqual((selection["family"], selection["model"],
                          selection["context"]),
                         ("qwen4", "UD-IQ2_XS", "32768"))

        # Without model flags, existing config model values are preserved.
        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--json", "--plan", "paid-t4"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        selection = json.loads(out)["selection"]
        self.assertEqual((selection["family"], selection["model"],
                          selection["context"]),
                         ("qwen4", "UD-Q2_K_XL", "65536"))
        diff_keys = {item["key"] for item in json.loads(out)["env_diff"]}
        self.assertNotIn("POLY_MODEL", diff_keys)
        self.assertNotIn("POLY_CONTEXT", diff_keys)

        code, out, err = self.run_cli(
            ["setup", "--dry-run", "--json", "--plan", "paid-t4",
             "--model", "gemma4/UD-Q4_K_XL"],
            detection=prepared_detection())
        self.assertEqual(code, 0, err)
        warnings = "\n".join(json.loads(out)["review"]["warnings"])
        self.assertIn("unmeasured/unverified", warnings)

    def test_setup_rejects_incompatible_free_model_and_gpu_conflicts(self):
        for argv, needle in (
            (["setup", "--yes", "--offline", "--plan", "free",
              "--model", "qwen4/UD-Q2_K_XL"], "Free-shaped"),
            (["setup", "--yes", "--offline", "--plan", "free",
              "--family", "qwen4"], "Free-shaped"),
            (["setup", "--yes", "--offline", "--plan", "free",
              "--gpu", "L4"], "Free-shaped"),
            (["setup", "--yes", "--offline", "--plan", "paid-t4",
              "--gpu", "L4"], "conflicts"),
        ):
            with self.subTest(argv=argv):
                code, out, err = self.run_cli(argv,
                                               detection=prepared_detection())
                self.assertNotEqual(code, 0)
                self.assertIn(needle, err)
                self.assertFalse((self.root / "colab.env").exists())

    def test_interactive_paid_l4_menu_shows_gpu_cost_and_model(self):
        answers = ["2", "2", "3", "1", "", "", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Choose your Colab account / plan:", out)
        self.assertIn("Choose the paid GPU:", out)
        self.assertIn("~2.72 CU/hr", out)
        self.assertIn("10 CU ≈ 3.7 h", out)
        self.assertIn("Choose the model for paid L4:", out)
        self.assertIn("qwen4 / UD-Q3_K_XL @ 128K [default L4]", out)
        self.assertIn("GPU cost:      L4 ~2.72 CU/hr", out)
        self.assertIn("Profile:       pro / qwen4 / UD-Q3_K_XL ctx=131072", out)
        self.assertIn("COLAB_GPU: T4 -> L4", out)
        self.assertIn("POLY_MODEL: UD-Q2_K_XL -> UD-Q3_K_XL", out)
        self.assertIn("POLY_CONTEXT: 65536 -> 131072", out)
        self.assertFalse((self.root / "colab.env").exists())

    def test_interactive_model_choice_by_id_and_free_menu(self):
        answers = ["2", "1", "tiel/UD-IQ3_XXS", "1", "", "", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Profile:       pro / tiel / UD-IQ3_XXS ctx=65536", out)
        self.assertIn("POLY_FAMILY: qwen4 -> tiel", out)
        self.assertIn("POLY_MODEL: UD-Q2_K_XL -> UD-IQ3_XXS", out)
        self.assertIn("~2.17 CU/hr", out)
        self.assertIn("10 CU ≈ 4.6 h", out)

        answers = ["1", "", "", "", "n", "n"]
        code, out, err = self.run_cli(
            ["setup"], answers=answers, detection=prepared_detection())
        self.assertEqual(code, 0, err)
        self.assertIn("Choose the Free-shaped model", out)
        self.assertIn("measured default plus upstream-estimated fits", out)
        self.assertIn("inkling / UD-Q2_K_XL @ 32K [default T4]", out)
        self.assertIn("inkling / IQ3_S @ 32K", out)
        self.assertIn("lfm25 / UD-Q3_K_XL @ 32K", out)
        self.assertIn("Profile:       free / inkling / UD-Q2_K_XL ctx=32768", out)
        self.assertNotIn("paid GPU", out)
        self.assertNotIn("GPU cost:", out)
        self.assertFalse((self.root / "colab.env").exists())

    def test_free_additional_models_select_and_warn_unmeasured(self):
        for model in ("inkling/IQ3_S", "lfm25/UD-Q3_K_XL", "UD-Q3_K_XL"):
            with self.subTest(model=model):
                code, out, err = self.run_cli(
                    ["setup", "--dry-run", "--json", "--plan", "free",
                     "--model", model],
                    detection=prepared_detection())
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                selection = payload["selection"]
                self.assertEqual(selection["tier"], "free")
                self.assertEqual(selection["free"], True)
                self.assertEqual(selection["plan"], "free")
                self.assertIn((selection["family"], selection["model"]),
                              {("inkling", "IQ3_S"), ("lfm25", "UD-Q3_K_XL")})
                self.assertEqual(selection["model_status"], "unmeasured")
                warnings = "\n".join(payload["review"]["warnings"])
                self.assertIn("unmeasured/unverified", warnings)
                diff_map = {item["key"]: item["new"]
                            for item in payload["env_diff"]}
                self.assertEqual(diff_map["TIER"], "free")
                self.assertEqual(diff_map["COLAB_HIGH_MEM"], "false")
                if selection["family"] != "inkling":
                    self.assertEqual(diff_map["FREE_FAMILY"],
                                     selection["family"])
                if selection["model"] != "UD-Q2_K_XL":
                    self.assertEqual(diff_map["FREE_MODEL"],
                                     selection["model"])
                self.assertNotIn("FREE_CONTEXT", diff_map)
                self.assertEqual(selection["context"], "32768")
                self.assertIsNone(payload["review"]["gpu_cost"])
                self.assertNotIn("paid GPU", out)

        # Free choice list still rejects paid-only models/families.
        for argv in (
            ["setup", "--yes", "--offline", "--plan", "free",
             "--model", "lfm25/UD-Q4_K_XL"],
            ["setup", "--yes", "--offline", "--plan", "free",
             "--model", "tiel/UD-IQ3_XXS"],
        ):
            code, out, err = self.run_cli(argv,
                                          detection=prepared_detection())
            self.assertNotEqual(code, 0)
            self.assertIn("Free choices", err)

    def test_tty_menu_arrow_keys_select_and_restore_terminal(self):
        master, slave = os.openpty()
        try:
            before = [list(part) if isinstance(part, list) else part
                      for part in termios.tcgetattr(slave)]
            infile = os.fdopen(os.dup(slave), "r", encoding="utf-8",
                               errors="replace")
            outfile = os.fdopen(os.dup(slave), "w", encoding="utf-8",
                                errors="replace")
            gate = threading.Event()

            def feeder():
                # Event.wait uses a lock timeout, not time.sleep (other tests
                # in the full suite monkeypatch the time module's sleep).
                gate.wait(0.15)
                os.write(master, b"\x1b[B\r")
            thread = threading.Thread(target=feeder)
            thread.start()
            idx = sw.interactive_menu(
                "Pick:",
                [{"id": "a", "label": "A", "detail": "first"},
                 {"id": "b", "label": "B", "detail": "second"}],
                default=0, out=outfile, stdin=infile,
                env={"TERM": "xterm-256color"})
            thread.join(2)
            infile.close()
            outfile.close()
            self.assertEqual(idx, 1)
            after = [list(part) if isinstance(part, list) else part
                     for part in termios.tcgetattr(slave)]
            # Compare the user-visible mode bits (macOS tcsetattr may normalize
            # unrelated platform-specific lflag bits).
            relevant = (termios.OPOST | termios.ONLCR | termios.ECHO |
                        termios.ICANON | termios.ISIG)
            self.assertEqual(after[3] & relevant, before[3] & relevant)
            self.assertTrue(after[3] & termios.OPOST)
            os.set_blocking(master, False)
            data = b""
            while True:
                try:
                    chunk = os.read(master, 4096)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                data += chunk
            self.assertIn(b"\x1b[?25l", data)
            self.assertIn(b"\x1b[?25h", data)
            self.assertIn(b"INPUT", data)
            self.assertIn(b"Enter select", data)
            self.assertIn("Pick: B".encode("utf-8"), data)
        finally:
            os.close(master)
            os.close(slave)

    def test_setup_restore_cli(self):
        original = (REPO / "colab.env.example").read_text(encoding="utf-8")
        self.mod.ENV_FILE.write_text(original, encoding="utf-8")
        sw.update_env_file(self.mod.ENV_FILE, {"TIER": "free"})
        self.assertNotEqual(self.mod.ENV_FILE.read_text(encoding="utf-8"), original)
        code, out, err = self.run_cli(["setup", "--restore"])
        self.assertEqual(code, 0, err)
        self.assertIn("Restored colab.env from colab.env.bak", out)
        self.assertEqual(self.mod.ENV_FILE.read_text(encoding="utf-8"), original)
        code, out, err = self.run_cli(["setup", "--restore", "--dry-run"])
        self.assertNotEqual(code, 0)
        self.assertIn("cannot be combined", err)


class ConfigCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.mod.ROOT = self.root
        self.mod.ENV_FILE = self.root / "colab.env"
        self.mod.ENV_EXAMPLE = REPO / "colab.env.example"
        self.mod.STATE = self.root / "state"
        self.mod.TELEMETRY = self.root / "telemetry"
        self.mod.LEDGER_JSONL = self.root / "ledger.jsonl"
        self.mod.LEDGER_MD = self.root / "ledger.md"
        self.mod.LEDGER_EXAMPLE = REPO / "ledger.md.example"
        self.mod.CLIENTS_SRC = REPO / "clients"
        self.mod.CLIENTS_OUT = self.root / "clients-out"

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = self.mod.main(argv)
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_config_json_safe_and_config_set_allowlist_writer(self):
        secret = _s("hf_", "a" * 24)
        self.mod.ENV_FILE.write_text(
            "# keep\nTIER=auto # tier comment\nHF_TOKEN=" + secret + "\n",
            encoding="utf-8")
        code, out, err = self.run_main(["config", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["settings"]["TIER"], "auto")
        self.assertNotIn(secret, out)
        self.assertNotIn("HF_TOKEN", payload["settings"])

        code, out, err = self.run_main(
            ["config", "set", "TIER=pro", "CU_BUDGET_SOFT=5", "CU_BUDGET_HARD=10"])
        self.assertEqual(code, 0, err)
        text = self.mod.ENV_FILE.read_text(encoding="utf-8")
        self.assertIn("# keep", text)
        self.assertIn("# tier comment", text)
        self.assertIn("TIER=pro", text)
        self.assertIn("CU_BUDGET_SOFT=5", text)
        self.assertIn("CU_BUDGET_HARD=10", text)
        self.assertEqual(self.mod.ENV_FILE.stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.root / "colab.env.bak").stat().st_mode & 0o777, 0o600)

        for bad in ("HF_TOKEN=abc", "TUNNEL_IDENTITY=/tmp/key",
                    "UNKNOWN_KEY=1", "TIER=bogus", "CU_BUDGET_SOFT=99"):
            with self.subTest(bad=bad):
                code, out, err = self.run_main(["config", "set", bad])
                self.assertNotEqual(code, 0)
                self.assertIn("ERROR", err)

    def test_config_apply_json_stdin_validates_and_writes(self):
        self.mod.ENV_FILE.write_text(
            (REPO / "colab.env.example").read_text(encoding="utf-8"),
            encoding="utf-8")
        payload = json.dumps({"updates": {
            "TIER": "pro", "COLAB_GPU": "L4", "COLAB_HIGH_MEM": "true",
            "POLY_FAMILY": "qwen4", "POLY_MODEL": "UD-Q3_K_XL",
            "POLY_CONTEXT": "131072", "CU_BUDGET_SOFT": "20",
            "CU_BUDGET_HARD": "40", "IDLE_MIN": "30",
            "MAX_SESSION_MIN": "180",
        }})
        with mock.patch.object(self.mod.sys, "stdin", io.StringIO(payload)):
            code, out, err = self.run_main(["config", "apply", "--json"])
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["action"], "apply")
        self.assertTrue(result["changed"])
        self.assertIn("POLY_MODEL", result["keys"])
        values = sw.parse_env_text(
            self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["COLAB_GPU"], "L4")
        self.assertEqual(values["POLY_MODEL"], "UD-Q3_K_XL")
        self.assertEqual(values["POLY_CONTEXT"], "131072")
        self.assertEqual((self.root / "colab.env.bak").stat().st_mode & 0o777,
                         0o600)

        overlay_payload = json.dumps({"updates": {
            "OVERRIDE_HF_REPO": "SC117/Inkling-2-Mini-abliterated-FIT-GGUF",
            "OVERRIDE_VARIANT": "unsloth/UD-Q2_K_XL",
            "OVERRIDE_SHA256": "A" * 64,
            "OVERRIDE_ALLOW_UNVERIFIED": "false",
            "KEEP_ORIGINAL": "false",
        }})
        with mock.patch.object(self.mod.sys, "stdin",
                               io.StringIO(overlay_payload)):
            code, out, err = self.run_main(["config", "apply", "--json"])
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertIn("OVERRIDE_HF_REPO", result["keys"])
        values = sw.parse_env_text(
            self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(
            values["OVERRIDE_HF_REPO"],
            "SC117/Inkling-2-Mini-abliterated-FIT-GGUF")
        self.assertEqual(values["OVERRIDE_VARIANT"], "unsloth/UD-Q2_K_XL")
        self.assertEqual(values["OVERRIDE_SHA256"], "a" * 64)
        self.assertEqual(values["OVERRIDE_ALLOW_UNVERIFIED"], "false")
        self.assertEqual(values["KEEP_ORIGINAL"], "false")

        # OVERRIDE_* remains deliberately outside `config set`.
        code, out, err = self.run_main(
            ["config", "set", "OVERRIDE_HF_REPO=owner/repo"])
        self.assertNotEqual(code, 0)
        self.assertIn("not allowlisted", err)

        bad_payloads = [
            "{not-json",
            json.dumps({}),
            json.dumps({"updates": {"HF_TOKEN": "secret"}}),
            json.dumps({"updates": {"TUNNEL_IDENTITY": "/tmp/key"}}),
            json.dumps({"updates": {"UNKNOWN_KEY": "1"}}),
            json.dumps({"updates": {"TIER": "bogus"}}),
            json.dumps({"updates": {"POLY_FAMILY": "qwen4",
                                    "POLY_MODEL": "UD-IQ3_XXS"}}),
            json.dumps({"updates": {"IDLE_MIN": "600",
                                    "MAX_SESSION_MIN": "300"}}),
            json.dumps({"updates": {"OVERRIDE_HF_REPO": "not-a-repo"}}),
            json.dumps({"updates": {"OVERRIDE_HF_REPO": "https://x/y"}}),
            json.dumps({"updates": {"OVERRIDE_VARIANT": "bad variant"}}),
            json.dumps({"updates": {"OVERRIDE_VARIANT": "../evil"}}),
            json.dumps({"updates": {"OVERRIDE_SHA256": "xyz"}}),
            json.dumps({"updates": {"OVERRIDE_ALLOW_UNVERIFIED": "maybe"}}),
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad[:60]):
                with mock.patch.object(self.mod.sys, "stdin",
                                       io.StringIO(bad)):
                    code, out, err = self.run_main(["config", "apply", "--json"])
                self.assertNotEqual(code, 0)
                self.assertIn("ERROR", err)
        code, out, err = self.run_main(
            ["config", "apply", "TIER=free"])
        self.assertNotEqual(code, 0)
        self.assertIn("no positional assignments", err)

    def test_config_set_creates_from_example(self):
        code, out, err = self.run_main(["config", "set", "TIER=free"])
        self.assertEqual(code, 0, err)
        self.assertTrue(self.mod.ENV_FILE.exists())
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["TIER"], "free")
        self.assertIn("# colabctl configuration", self.mod.ENV_FILE.read_text(encoding="utf-8"))

    def test_config_set_validates_cross_field_and_new_bounds(self):
        self.mod.ENV_FILE.write_text(
            (REPO / "colab.env.example").read_text(encoding="utf-8"),
            encoding="utf-8")
        for bad in (
            "POLY_MODEL=UD-IQ3_XXS",       # not valid for qwen4
            "MAX_SESSION_MIN=20000",
            "WATCH_POLL=1",
            "POLY_KV=bogus",
            "POLY_CONTEXT=512",
            "UNREACHABLE_STOP_MIN=0",
            "HEALTH_TIMEOUT=30",
        ):
            with self.subTest(bad=bad):
                code, out, err = self.run_main(["config", "set", bad])
                self.assertNotEqual(code, 0)
                self.assertIn("ERROR", err)
        self.assertEqual(sw.validate_config_value("TUNNEL_PORT", "19000"),
                         "19000")
        with self.assertRaises(sw.SetupError):
            sw.validate_config_value("TUNNEL_PORT", "80")
        for ref in ("latest-release", "v0.2.20-poly.15", "main",
                    "release/test-1"):
            self.assertEqual(sw.validate_config_value("POLY_REF", ref), ref)
        for bad_ref in ("", "bad ref", "-evil", "a..b", "bad;command"):
            with self.assertRaises(sw.SetupError):
                sw.validate_config_value("POLY_REF", bad_ref)
        for key, value in (("COLAB_PROJECT", "/content"),
                           ("POLY_DATA", "/content/../etc")):
            with self.assertRaises(sw.SetupError):
                sw.validate_config_value(key, value)
        code, out, err = self.run_main(
            ["config", "set", "POLY_MODEL=UD-Q3_K_XL", "POLY_KV=q4_0",
             "WATCH_POLL=30", "POLY_REF=v0.2.20-poly.15"])
        self.assertEqual(code, 0, err)
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["POLY_MODEL"], "UD-Q3_K_XL")
        self.assertEqual(values["POLY_KV"], "q4_0")
        self.assertEqual(values["POLY_REF"], "v0.2.20-poly.15")
        self.assertEqual(values["WATCH_POLL"], "30")
        code, out, err = self.run_main(
            ["config", "set", "IDLE_MIN=600", "MAX_SESSION_MIN=300"])
        self.assertNotEqual(code, 0)
        self.assertIn("IDLE_MIN must not exceed MAX_SESSION_MIN", err)

    def test_config_set_and_watch_pause_accept_hours(self):
        self.mod.ENV_FILE.write_text(
            (REPO / "colab.env.example").read_text(encoding="utf-8"),
            encoding="utf-8")
        code, out, err = self.run_main(
            ["config", "set", "IDLE_MIN=45m", "MAX_SESSION_MIN=2h",
             "UNREACHABLE_STOP_MIN=30m", "WATCH_POLL=1m",
             "HEALTH_TIMEOUT=45m"])
        self.assertEqual(code, 0, err)
        values = sw.parse_env_text(self.mod.ENV_FILE.read_text(encoding="utf-8"))[0]
        self.assertEqual(values["IDLE_MIN"], "45")
        self.assertEqual(values["MAX_SESSION_MIN"], "120")
        self.assertEqual(values["UNREACHABLE_STOP_MIN"], "30")
        self.assertEqual(values["WATCH_POLL"], "60")
        self.assertEqual(values["HEALTH_TIMEOUT"], "2700")
        self.assertEqual(sw.validate_config_value("IDLE_MIN", "1h30m"), "90")

        with mock.patch.object(self.mod.time, "time", return_value=1000):
            code, out, err = self.run_main(["watch", "pause", "3h"])
        self.assertEqual(code, 0, err)
        self.assertIn("paused for 180m", out)
        self.assertEqual((self.root / "state" / "pause_until").read_text(
            encoding="utf-8"), str(1000 + 3 * 3600))
        code, out, err = self.run_main(["watch", "pause", "not-a-duration"])
        self.assertNotEqual(code, 0)
        self.assertIn("ERROR", err)

        # A hand-edited colab.env with duration strings is also understood by
        # the runtime config reader (normalized to minutes).
        self.mod.ENV_FILE.write_text("IDLE_MIN=1h\nMAX_SESSION_MIN=2h\n",
                                     encoding="utf-8")
        cfg = self.mod.load_cfg()
        self.assertEqual(self.mod.cfg_supervision_caps(cfg), (60, 120))


class StartAliasSafetyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.mod.ROOT = self.root
        self.mod.ENV_FILE = self.root / "colab.env"
        self.mod.ENV_EXAMPLE = REPO / "colab.env.example"
        self.mod.STATE = self.root / "state"
        self.mod.TELEMETRY = self.root / "telemetry"
        self.mod.LEDGER_JSONL = self.root / "ledger.jsonl"
        self.mod.LEDGER_MD = self.root / "ledger.md"
        self.mod.LEDGER_EXAMPLE = REPO / "ledger.md.example"
        self.mod.CLIENTS_SRC = REPO / "clients"
        self.mod.CLIENTS_OUT = self.root / "clients-out"

    def tearDown(self):
        self._tmp.cleanup()

    def test_start_stop_aliases_parse(self):
        parser = self.mod.build_parser()
        self.assertIs(parser.parse_args(["up"]).func, self.mod.cmd_up)
        self.assertIs(parser.parse_args(["start"]).func, self.mod.cmd_up)
        self.assertIs(parser.parse_args(["down"]).func, self.mod.cmd_down)
        stop_args = parser.parse_args(["stop", "--all", "--json"])
        self.assertIs(stop_args.func, self.mod.cmd_down)
        self.assertTrue(stop_args.all and stop_args.json)

    def test_noninteractive_paid_start_fails_before_auth_or_provision(self):
        cfg = sw.parse_env_text((REPO / "colab.env.example").read_text(encoding="utf-8"))[0]
        cfg.update({"TIER": "pro", "COLAB_GPU": "T4"})
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "auth_probe") as probe, \
                mock.patch.object(sys, "stdin", FakeTTY(False)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                self.mod.main(["start"])
        self.assertEqual(ctx.exception.code, 2)
        probe.assert_not_called()
        self.assertFalse((self.root / "state").exists())
        self.assertIn("explicit approval", err.getvalue())
        self.assertIn("no GPU was started", err.getvalue())

    def test_auth_gate_blocks_before_lock_or_provision(self):
        cfg = sw.parse_env_text((REPO / "colab.env.example").read_text(encoding="utf-8"))[0]
        cfg.update({"TIER": "free"})
        out, err = io.StringIO(), io.StringIO()
        unauth = {"status": "unauthenticated", "code": "NO_AUTH",
                  "checked": True, "message": "sign in"}
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "auth_probe", return_value=unauth), \
                mock.patch.object(self.mod, "acquire_lock") as lock, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.mod.main(["start"])
        self.assertEqual(code, 1)
        lock.assert_not_called()
        self.assertFalse((self.root / "state").exists())
        self.assertIn("no GPU was started", err.getvalue())
        self.assertIn("colab usage", err.getvalue())

        unknown = {"status": "AUTH_UNKNOWN", "code": "AUTH_UNKNOWN",
                   "checked": True, "message": "unknown"}
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "auth_probe", return_value=unknown), \
                mock.patch.object(self.mod, "acquire_lock") as lock, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            code = self.mod.main(["start"])
        self.assertEqual(code, 2)
        lock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
