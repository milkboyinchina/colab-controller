#!/usr/bin/env python3
"""Offline fixture tests for session discovery and verified teardown (P0.5).

No live Colab CLI, network, OAuth, provisioning or GPU call is made: the module
under test is loaded from the repository and its `colab` subprocess helper is
replaced with an in-process fake. A guard also fails if the real runner or HTTP
helper is reached.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CTL_PATH = REPO / "colabctl"


def load_colabctl():
    loader = SourceFileLoader("colabctl_p0_5", str(CTL_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class FakeColab:
    """In-memory stand-in for the `colab` command."""

    def __init__(self, sessions=None, assignments=0, balance_cu=10.0,
                 stop_rc=0, stop_effect=True, sessions_rc=0, usage_rc=0,
                 sessions_output=None, usage_output=None, lag_after_stop=0):
        self.sessions = list(sessions or [])
        self.assignments = assignments
        self.balance = balance_cu
        self.stop_rc = stop_rc
        self.stop_effect = stop_effect
        self.sessions_rc = sessions_rc
        self.usage_rc = usage_rc
        self.sessions_output = sessions_output
        self.usage_output = usage_output
        self.lag_after_stop = int(lag_after_stop)
        self._lag_remaining = 0
        self.calls = []

    @staticmethod
    def line(name):
        return (f"[{name}] ep-{name} | Hardware: T4 | Shape: Standard | "
                "Variant: GPU")

    def __call__(self, args, check=True, timeout=None):
        args = list(args)
        self.calls.append(args)
        if not args:
            raise AssertionError("empty colab argv")
        if args[0] == "sessions":
            if self.sessions_rc:
                return subprocess.CompletedProcess(["colab", *args],
                                                   self.sessions_rc, "", "sessions failed")
            if self.sessions_output is not None:
                out = self.sessions_output
            elif not self.sessions:
                out = "[colab] No active sessions found on server.\n"
            else:
                out = "\n".join(self.line(name) for name in self.sessions) + "\n"
            return subprocess.CompletedProcess(["colab", *args], 0, out, "")
        if args[0] == "usage":
            if self.usage_rc:
                return subprocess.CompletedProcess(["colab", *args],
                                                   self.usage_rc, "", "usage failed")
            if self.usage_output is not None:
                out = self.usage_output
            else:
                reported = self.assignments
                if self._lag_remaining > 0:
                    reported = max(1, self.assignments + 1)
                    self._lag_remaining -= 1
                out = (f"Current balance: {self.balance:.2f} compute units\n"
                       f"Active assignments: {reported}\n")
            return subprocess.CompletedProcess(["colab", *args], 0, out, "")
        if args[0] == "stop":
            if self.stop_rc:
                return subprocess.CompletedProcess(["colab", *args],
                                                   self.stop_rc, "", "stop failed")
            if self.stop_effect:
                if "--all" in args:
                    self.sessions = []
                    self.assignments = 0
                else:
                    name = args[args.index("-s") + 1] if "-s" in args else None
                    if name in self.sessions:
                        self.sessions.remove(name)
                    self.assignments = max(0, self.assignments - 1)
                    if not self.sessions:
                        self.assignments = 0
                self._lag_remaining = self.lag_after_stop
            return subprocess.CompletedProcess(["colab", *args], 0, "ok\n", "")
        raise AssertionError(f"unexpected colab call: {args!r}")


class BaseCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.mod.ROOT = self.root
        self.mod.ENV_FILE = self.root / "colab.env"
        self.mod.ENV_FILE.write_text("COLAB_SESSION=qwen4-t4\n",
                                     encoding="utf-8")
        self.mod.ENV_EXAMPLE = REPO / "colab.env.example"
        self.mod.STATE = self.root / "state"
        self.mod.TELEMETRY = self.root / "telemetry"
        self.mod.LEDGER_JSONL = self.root / "ledger.jsonl"
        self.mod.LEDGER_MD = self.root / "ledger.md"
        self.mod.LEDGER_EXAMPLE = REPO / "ledger.md.example"
        self.mod.CLIENTS_SRC = REPO / "clients"
        self.mod.CLIENTS_OUT = self.root / "clients-out"
        self.mod.time.sleep = lambda _seconds: None

        def forbidden(*_args, **_kwargs):
            raise AssertionError("real Colab CLI or network path reached")

        self.mod.run = forbidden
        self.mod.http_json = forbidden
        self.mod.http_code = forbidden
        self._forbidden = forbidden

    def tearDown(self):
        self._tmp.cleanup()

    def seed_state(self):
        state = self.root / "state"
        state.mkdir(parents=True, exist_ok=True)
        values = {
            "started_at": str(int(time.time()) - 3600),
            "balance_at_start": "12.50",
            "profile": json.dumps({
                "family": "qwen4", "model": "UD-Q2_K_XL",
                "context": "65536", "tier": "pro",
            }),
            "ports": json.dumps({"poly": 8081, "tunnel": 18081}),
            "gpu": "Tesla T4, 15360 MiB",
        }
        for name, value in values.items():
            (state / name).write_text(value, encoding="utf-8")
        return values

    def run_down(self, fake, argv=("--json",)):
        # P0.5 verified-teardown core (the worker calls this same function
        # under the lifecycle lock; thin-client behaviour is tested in
        # tests/test_lifecycle.py).
        self.mod.colab = fake
        args = argparse.Namespace(all="--all" in argv,
                                  operation_id="op-p05-test-0001")
        out, err = io.StringIO(), io.StringIO()
        if "--json" in argv:
            with contextlib.redirect_stdout(err), contextlib.redirect_stderr(err):
                payload, code = self.mod._cmd_down(args)
            out.write(json.dumps(payload, indent=1) + "\n")
        else:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                _payload, code = self.mod._cmd_down(args)
        return code, out.getvalue(), err.getvalue()


class ParseSessionsTests(BaseCase):
    def test_example_default_session_name_is_neutral(self):
        env = self.mod.parse_env(REPO / "colab.env.example")
        self.assertEqual(env["COLAB_SESSION"], "colab-gpu")
        self.assertNotIn("qwen", env["COLAB_SESSION"])

    def test_bracketed_line_and_orphan_assignment(self):
        text = (
            "[qwen4-t4] ep-1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
            "[?] orphan-ep | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\n"
        )
        names, malformed = self.mod.parse_sessions_output(text)
        self.assertEqual(names, ["qwen4-t4", "?"])
        self.assertEqual(malformed, [])

    def test_unbracketed_formats(self):
        text = (
            "qwen4-t4 ep-1 | Hardware: T4 | Variant: GPU\n"
            "plain-session\n"
            "other:name | Hardware: CPU | Variant: DEFAULT\n"
            "legacy-name endpoint-id\n"
        )
        names, malformed = self.mod.parse_sessions_output(text)
        self.assertEqual(names, ["qwen4-t4", "plain-session", "other:name", "legacy-name"])
        self.assertEqual(malformed, [])

    def test_duplicate_name_prefixes_are_distinct_and_exact(self):
        text = (
            "[qwen4-t4] ep-1 | Hardware: T4 | Variant: GPU\n"
            "[qwen4-t4-2] ep-2 | Hardware: T4 | Variant: GPU\n"
            "[qwen4-t4] [qwen4-t4] ep-3 | Hardware: L4 | Variant: GPU\n"
        )
        names, malformed = self.mod.parse_sessions_output(text)
        self.assertEqual(names, ["qwen4-t4", "qwen4-t4-2"])
        self.assertEqual(malformed, [])
        self.mod.colab = FakeColab(sessions=["qwen4-t4", "qwen4-t4-2"])
        self.assertTrue(self.mod.session_exists("qwen4-t4"))
        self.assertTrue(self.mod.session_exists("qwen4-t4-2"))
        self.assertFalse(self.mod.session_exists("qwen4"))
        self.assertFalse(self.mod.session_exists("qwen4-t4-"))

    def test_no_active_messages_and_cli_diagnostics(self):
        for text in ("[colab] No active sessions found on server.\n",
                     "No active sessions.\n",
                     "[colab] Pruned 1 stale local session(s).\n"):
            names, malformed = self.mod.parse_sessions_output(text)
            self.assertEqual(names, [])
            self.assertEqual(malformed, [])
        names, malformed = self.mod.parse_sessions_output(
            "[colab] Pruned 1 stale local session(s).\n"
            "[qwen4-t4] ep-1 | Hardware: T4 | Variant: GPU\n"
        )
        self.assertEqual(names, ["qwen4-t4"])
        self.assertEqual(malformed, [])

    def test_malformed_lines_are_reported(self):
        text = (
            "[unclosed\n"
            "[] ep | Hardware: T4\n"
            "some random words here\n"
            "[qwen4-t4] ep-1 | Hardware: T4 | Variant: GPU\n"
        )
        names, malformed = self.mod.parse_sessions_output(text)
        self.assertEqual(names, ["qwen4-t4"])
        self.assertEqual(len(malformed), 3)

    def test_snapshot_fails_closed_on_command_error_or_malformed_output(self):
        self.mod.colab = FakeColab(sessions_rc=1)
        snap = self.mod.sessions_snapshot()
        self.assertFalse(snap["ok"])
        self.assertEqual(snap["names"], [])
        self.assertIn("colab sessions failed", snap["error"])

        self.mod.colab = FakeColab(sessions_output="[unclosed\n")
        snap = self.mod.sessions_snapshot()
        self.assertFalse(snap["ok"])
        self.assertTrue(snap["malformed"])
        self.assertIn("unparseable", snap["error"])


class DownTests(BaseCase):
    def assert_json_only(self, stdout):
        payload = json.loads(stdout)
        for key in ("stop_requested", "assignment_count", "remaining_sessions",
                    "verified", "error"):
            self.assertIn(key, payload)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["command"], "down")
        self.assertEqual(payload["operation_id"], "op-p05-test-0001")
        return payload

    def test_down_json_verified_records_and_clears(self):
        before = self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, balance_cu=10.0,
                         stop_effect=True)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 0)
        self.assertTrue(payload["stop_requested"])
        self.assertEqual(payload["assignment_count"], 0)
        self.assertEqual(payload["remaining_sessions"], [])
        self.assertTrue(payload["verified"])
        self.assertIsNone(payload["error"])
        self.assertIn(["stop", "-s", "qwen4-t4"], fake.calls)
        self.assertIn("stop requested", err)
        self.assertNotIn("STOP CONFIRMED", err.split("stop requested")[0])
        self.assertIn("STOP CONFIRMED", err)

        state = self.root / "state"
        for name in before:
            self.assertFalse((state / name).exists(), name)
        self.assertFalse((state / "teardown_unverified").exists())

        ledger = self.root / "ledger.jsonl"
        self.assertTrue(ledger.exists())
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["session"], "qwen4-t4")
        self.assertEqual(rows[0]["cu_used"], 2.5)
        self.assertEqual(rows[0]["accounting"], "cu")
        self.assertEqual(rows[0]["settlement"], "pending")
        self.assertEqual(rows[0]["balance_start"], 12.5)
        self.assertEqual(rows[0]["balance_end_seen"], 10.0)
        ledger_md = (self.root / "ledger.md").read_text(encoding="utf-8")
        self.assertIn("Provisional cost", ledger_md)

    def test_ledger_pending_settlement_reconciles_late_balance_drop(self):
        self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1,
                         balance_cu=12.45)
        self.mod.colab = fake
        code, _out, _err = self.run_down(fake, ("--json",))
        self.assertEqual(code, 0)
        rows = self.mod.read_ledger()
        self.assertEqual(rows[0]["cu_used"], 0.05)
        self.assertEqual(rows[0]["settlement"], "pending")

        # A late settlement drops the balance further (12.45 -> 12.28).
        settled_balance = 12.28
        fake.balance = settled_balance
        state = self.root / "state"
        (state / "started_at").write_text(str(int(time.time())),
                                          encoding="utf-8")
        self.assertEqual(self.mod.reconcile_pending_settlements(now=1000), [])
        self.assertEqual(self.mod.read_ledger()[0]["cu_used"], 0.05)
        (state / "started_at").unlink()

        changed = self.mod.reconcile_pending_settlements(now=1000)
        self.assertTrue(changed)
        row = self.mod.read_ledger()[0]
        self.assertEqual(row["cu_used"], 0.22)
        self.assertEqual(row["settlement"], "pending")
        self.assertEqual(row["balance_end_seen"], 12.28)
        self.assertGreater(row["rate_cu_hr"], 0.1)
        # Unchanged balance before the confirmation window keeps it pending.
        self.assertEqual(
            self.mod.reconcile_pending_settlements(now=1000 + 10), [])
        settled = self.mod.reconcile_pending_settlements(
            now=1000 + self.mod.SETTLEMENT_CONFIRM_SECONDS)
        self.assertTrue(settled)
        row = self.mod.read_ledger()[0]
        self.assertEqual(row["settlement"], "settled")
        self.assertEqual(row["cu_used"], 0.22)
        self.assertIn("settlement_settled_at", row)
        self.assertNotIn("Provisional cost",
                         (self.root / "ledger.md").read_text(encoding="utf-8"))

    def test_down_unverified_preserves_state_and_does_not_finalize_ledger(self):
        before = self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, balance_cu=10.0,
                         stop_effect=False)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 1)
        self.assertTrue(payload["stop_requested"])
        self.assertEqual(payload["assignment_count"], 1)
        self.assertEqual(payload["remaining_sessions"], ["qwen4-t4"])
        self.assertFalse(payload["verified"])
        self.assertTrue(payload["error"])
        self.assertIn("TEARDOWN_UNVERIFIED", err)
        self.assertNotIn("STOP CONFIRMED", err)

        state = self.root / "state"
        for name, value in before.items():
            self.assertEqual((state / name).read_text(encoding="utf-8"), value, name)
        marker = json.loads((state / "teardown_unverified").read_text(encoding="utf-8"))
        self.assertEqual(marker["state"], "TEARDOWN_UNVERIFIED")
        self.assertEqual(marker["remaining_sessions"], ["qwen4-t4"])
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_down_stop_failure_is_nonzero_and_preserves_state(self):
        before = self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, stop_rc=1,
                         stop_effect=False)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 1)
        self.assertFalse(payload["verified"])
        self.assertIn("colab stop -s qwen4-t4 failed", payload["error"])
        state = self.root / "state"
        for name, value in before.items():
            self.assertEqual((state / name).read_text(encoding="utf-8"), value, name)
        self.assertTrue((state / "teardown_unverified").exists())
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_down_usage_failure_is_unverified(self):
        before = self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, stop_effect=True,
                         usage_rc=1)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 1)
        self.assertIsNone(payload["assignment_count"])
        self.assertEqual(payload["remaining_sessions"], [])
        self.assertFalse(payload["verified"])
        self.assertIn("could not verify assignments", payload["error"])
        state = self.root / "state"
        for name, value in before.items():
            self.assertEqual((state / name).read_text(encoding="utf-8"), value, name)
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_down_malformed_sessions_output_is_unverified(self):
        before = self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1,
                         sessions_output="[unclosed\n", stop_effect=True)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 1)
        self.assertFalse(payload["verified"])
        self.assertIn("unparseable", payload["error"])
        self.assertTrue(payload["stop_requested"])
        state = self.root / "state"
        for name, value in before.items():
            self.assertEqual((state / name).read_text(encoding="utf-8"), value, name)
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_unverified_then_verified_finalizes_once(self):
        self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1,
                         stop_effect=False)
        code1, out1, _ = self.run_down(fake, ("--json",))
        self.assertEqual(code1, 1)
        self.assertFalse(json.loads(out1)["verified"])
        self.assertFalse((self.root / "ledger.jsonl").exists())

        fake.stop_effect = True
        code2, out2, _ = self.run_down(fake, ("--json",))
        payload2 = self.assert_json_only(out2)
        self.assertEqual(code2, 0)
        self.assertTrue(payload2["verified"])
        rows = [json.loads(line) for line in
                (self.root / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertFalse((self.root / "state" / "teardown_unverified").exists())
        self.assertFalse((self.root / "state" / "started_at").exists())

    def test_down_waits_for_assignment_lag_when_sessions_are_gone(self):
        self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, stop_effect=True,
                         lag_after_stop=3)
        self.mod.colab = fake
        sleeps = []
        self.mod.time.sleep = lambda seconds: sleeps.append(seconds)
        args = argparse.Namespace(all=False, operation_id="op-lag-test-0001")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            payload, code = self.mod._cmd_down(args)
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue(payload["verified"])
        self.assertEqual(payload["assignment_count"], 0)
        self.assertEqual(payload["remaining_sessions"], [])
        self.assertFalse((self.root / "state" / "teardown_unverified").exists())
        self.assertFalse((self.root / "state" / "started_at").exists())
        self.assertIn("waiting for the Colab assignment meter to settle",
                      out.getvalue() + err.getvalue())
        # Initial 5s settle + three lagging polls (5s each).
        self.assertEqual(len(sleeps), 4)

    def test_down_assignment_lag_wait_is_bounded(self):
        self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, stop_effect=True,
                         lag_after_stop=100)
        self.mod.colab = fake
        sleeps = []
        self.mod.time.sleep = lambda seconds: sleeps.append(seconds)
        args = argparse.Namespace(all=False, operation_id="op-lag-test-0002")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            payload, code = self.mod._cmd_down(args)
        self.assertEqual(code, 1)
        self.assertFalse(payload["verified"])
        self.assertEqual(payload["assignment_count"], 1)
        self.assertIn("1 active assignment(s) remain", payload["error"])
        self.assertEqual(len(sleeps),
                         1 + self.mod.TEARDOWN_SETTLE_POLLS)
        self.assertTrue((self.root / "state" / "teardown_unverified").exists())
        self.assertTrue((self.root / "state" / "started_at").exists())

    def test_down_no_live_session_is_verified_noop(self):
        fake = FakeColab(sessions=[], assignments=0)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 0)
        self.assertFalse(payload["stop_requested"])
        self.assertEqual(payload["assignment_count"], 0)
        self.assertEqual(payload["remaining_sessions"], [])
        self.assertTrue(payload["verified"])
        self.assertIsNone(payload["error"])
        self.assertFalse(any(call and call[0] == "stop" for call in fake.calls))
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_down_no_listed_session_but_active_assignment_requests_stop_all(self):
        self.seed_state()
        fake = FakeColab(sessions=[], assignments=1, stop_effect=True)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 0, err)
        self.assertTrue(payload["stop_requested"])
        self.assertTrue(payload["verified"])
        self.assertEqual(payload["assignment_count"], 0)
        self.assertIn(["stop", "--all"], fake.calls)
        self.assertIn("requesting colab stop --all", err)
        self.assertFalse((self.root / "state" / "teardown_unverified").exists())
        self.assertFalse((self.root / "state" / "started_at").exists())

    def test_down_stop_all_error_in_orphan_case_is_nonfatal_to_verification(self):
        self.seed_state()
        fake = FakeColab(sessions=[], assignments=1, stop_rc=1,
                         stop_effect=False)
        code, out, err = self.run_down(fake, ("--json",))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 1)
        self.assertFalse(payload["verified"])
        self.assertIn(["stop", "--all"], fake.calls)
        self.assertIn("1 active assignment(s) remain", payload["error"])
        self.assertIn("colab stop --all returned exit 1", err)
        self.assertIn("verifying assignments/sessions anyway", err)
        self.assertTrue((self.root / "state" / "teardown_unverified").exists())

    def test_down_all_json(self):
        self.seed_state()
        fake = FakeColab(sessions=["a", "b"], assignments=2, stop_effect=True)
        code, out, _ = self.run_down(fake, ("--all", "--json"))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 0)
        self.assertTrue(payload["stop_requested"])
        self.assertTrue(payload["verified"])
        self.assertEqual(payload["remaining_sessions"], [])
        self.assertIn(["stop", "--all"], fake.calls)
        rows = [json.loads(line) for line in
                (self.root / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)

    def test_down_all_forces_stop_when_sessions_empty_but_assignments_lag(self):
        self.seed_state()
        fake = FakeColab(sessions=[], assignments=1, stop_effect=True)
        code, out, err = self.run_down(fake, ("--all", "--json"))
        payload = self.assert_json_only(out)
        self.assertEqual(code, 0)
        self.assertTrue(payload["stop_requested"])
        self.assertTrue(payload["verified"])
        self.assertIn(["stop", "--all"], fake.calls)

    def test_human_output_says_stop_requested_before_verification(self):
        self.seed_state()
        fake = FakeColab(sessions=["qwen4-t4"], assignments=1, stop_effect=True)
        self.mod.colab = fake
        out, err = io.StringIO(), io.StringIO()
        snapshots = []
        self.mod.time.sleep = lambda _seconds: snapshots.append(out.getvalue())
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            _payload, code = self.mod._cmd_down(
                argparse.Namespace(all=False, operation_id="op-p05-test-0002"))
        self.assertEqual(code, 0)
        self.assertTrue(snapshots)
        before_verify = snapshots[0].lower()
        self.assertIn("stop requested", before_verify)
        self.assertNotIn("stopped", before_verify)
        self.assertNotIn("stop confirmed", before_verify)
        self.assertIn("STOP CONFIRMED", out.getvalue())


if __name__ == "__main__":
    unittest.main()
