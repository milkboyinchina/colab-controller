#!/usr/bin/env python3
"""Offline Phase 2 lifecycle tests: worker, thin clients, watchdog, journal.

No live Colab CLI, network, OAuth or GPU call is made.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
CTL_PATH = REPO / "colabctl"


def load_colabctl():
    loader = SourceFileLoader("colabctl_lifecycle", str(CTL_PATH))
    spec = spec_from_loader(loader.name, loader)
    module = module_from_spec(spec)
    loader.exec_module(module)
    return module


def wait_until(predicate, timeout=3.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class LifecycleBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.real_pid_alive = self.mod.pid_alive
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
        self.cfg = self.mod.parse_env(REPO / "colab.env.example")
        self.mod._DEFAULTS = dict(self.cfg)
        self.patches = [
            mock.patch.object(self.mod, "load_cfg", return_value=self.cfg),
            mock.patch.object(self.mod, "pid_alive", return_value=True),
            mock.patch.object(self.mod, "ensure_worker", return_value=123),
            mock.patch.object(self.mod, "CLIENT_POLL_INTERVAL", 0.02),
        ]
        for patcher in self.patches:
            patcher.start()
        self.workers = []
        self.releases = []

    def tearDown(self):
        for event in self.releases:
            event.set()
        for worker, thread in self.workers:
            try:
                if worker.active:
                    worker.active["token"].request_cancel("test_cleanup")
                worker.shutdown.set()
                thread.join(timeout=2.0)
                if thread.is_alive():
                    worker.request_signal(signal.SIGTERM)
                    thread.join(timeout=2.0)
            except Exception:
                pass
        for patcher in reversed(self.patches):
            patcher.stop()
        self._tmp.cleanup()

    def make_worker(self, start_executor=None, stop_executor=None,
                    heartbeat_interval=0.05):
        journal = self.mod.EventJournal()
        worker = self.mod.LifecycleWorker(
            start_executor=start_executor, stop_executor=stop_executor,
            journal=journal, poll_interval=0.01,
            heartbeat_interval=heartbeat_interval)
        thread = threading.Thread(target=worker.run, daemon=True,
                                  name="test-lifecycle-worker")
        thread.start()
        self.assertTrue(wait_until(
            lambda: self.mod.worker_state_path().exists() and
            self.mod.read_worker_state().get("pid") == os.getpid(), 3.0))
        self.workers.append((worker, thread))
        return worker, thread, journal

    def enqueue(self, action, args=None):
        return self.mod.enqueue_lifecycle_request(
            action, args or {}, source="test")

    def wait_terminal(self, opid, timeout=5.0, **kwargs):
        return self.mod.wait_for_operation_client(
            opid, timeout=timeout, **kwargs)

    def stop_result(self, opid, data=None):
        payload = {
            "schema_version": 1,
            "command": "down",
            "operation_id": opid,
            "stop_requested": False,
            "assignment_count": 0,
            "remaining_sessions": [],
            "verified": True,
            "error": None,
            "code": "OK",
            "message": "STOP CONFIRMED: 0 active assignments, no sessions listed",
            "error_info": None,
        }
        if data:
            payload.update(data)
        return {"exit_code": 0 if payload["verified"] else 1,
                "phase": "completed" if payload["verified"] else "failed",
                "message": payload["message"],
                "error_code": None if payload["verified"] else "TEARDOWN_UNVERIFIED",
                "detail": payload.get("error") or payload["message"],
                "data": payload}

    def success_start(self, calls=None):
        def execute(cfg, request, ctx):
            if calls is not None:
                calls.append(("start", request["operation_id"]))
            ctx.emit("provisioning", "fake provisioning")
            ctx.emit("bootstrapping", "fake bootstrap")
            return {
                "exit_code": 0, "phase": "completed",
                "message": "ready: http://127.0.0.1:18081/v1",
                "data": {
                    "url": "http://127.0.0.1:18081/v1",
                    "verified": True, "stop_requested": False,
                    "assignment_count": None, "remaining_sessions": [],
                },
            }
        return execute

    def cancelling_start(self, calls):
        def execute(cfg, request, ctx):
            calls.append(("start", request["operation_id"]))
            try:
                while True:
                    ctx.check()
                    time.sleep(0.01)
            except self.mod.OperationCancelled as exc:
                calls.append(("cancelled", exc.reason))
                return {
                    "exit_code": 130, "phase": "cancelled",
                    "message": "Start cancelled; verified teardown completed",
                    "error_code": "OPERATION_CANCELLED",
                    "detail": exc.reason,
                    "data": {"cancelled": True, "reason": exc.reason,
                             "verified": True, "teardown_verified": True},
                }
        return execute

    def success_stop(self, calls=None):
        def execute(cfg, request, ctx):
            if calls is not None:
                calls.append(("stop", request["operation_id"]))
            return self.stop_result(request["operation_id"])
        return execute


class ThinClientAndArbiterTests(LifecycleBase):
    def test_thin_client_attach_wait_exit_code_and_event_replay(self):
        calls = []
        self.make_worker(self.success_start(calls), self.success_stop())
        opid = self.enqueue("start")
        terminal = self.wait_terminal(opid)
        self.assertIsNotNone(terminal)
        self.assertEqual(terminal["exit_code"], 0)
        self.assertTrue(terminal["terminal"])
        self.assertEqual(calls, [("start", opid)])
        events = self.mod.EventJournal().read_events(operation_id=opid)
        phases = [e["phase"] for e in events]
        self.assertEqual(phases[0], "started")
        self.assertIn("provisioning", phases)
        self.assertEqual(phases[-1], "completed")
        self.assertEqual(events[-1]["data"]["url"], "http://127.0.0.1:18081/v1")
        self.assertEqual(json.loads((self.root / "state" / "status.json").read_text())["state"],
                         "READY")
        # Reconnect from the last sequence: only newer events are replayed.
        before_last = int(events[-2]["seq"])
        replay = self.mod.EventJournal().read_events(operation_id=opid,
                                                     after_seq=before_last)
        self.assertEqual([e["seq"] for e in replay], [events[-1]["seq"]])
        # A client joining after terminal receives the terminal event immediately.
        late = self.wait_terminal(opid, after_seq=before_last)
        self.assertEqual(late["exit_code"], 0)
        self.assertTrue(self.mod.worker_alive())
        self.assertIsNotNone(self.mod._find_terminal_event(
            self.mod.EventJournal(), opid))

    def test_up_json_events_and_exit_code_contract(self):
        calls = []
        self.make_worker(self.success_start(calls), self.success_stop())
        out = io.StringIO()
        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}
        with mock.patch.object(self.mod, "confirm_start_spend"), \
                mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["up", "--yes", "--json-events"])
        self.assertEqual(code, 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        self.assertTrue(lines)
        self.assertTrue(all(line["schema_version"] == 1 for line in lines))
        self.assertTrue(all("seq" in line and "operation_id" in line for line in lines))
        self.assertEqual(lines[-1]["terminal"], True)
        self.assertEqual(lines[-1]["exit_code"], 0)
        self.assertEqual(lines[0]["phase"], "started")
        self.assertEqual(calls[0][0], "start")

    def test_up_progress_shows_step_expectation_and_no_spinner_when_not_tty(self):
        self.make_worker(self.success_start(), self.success_stop())
        out = io.StringIO()
        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}
        with mock.patch.object(self.mod, "confirm_start_spend"), \
                mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["up", "--yes"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertNotIn("\r", text)
        self.assertIn("cold start typically", text)
        self.assertIn("HEALTH_TIMEOUT", text)
        self.assertIn("[colabctl] Provisioning VM: fake provisioning", text)
        self.assertIn("[colabctl] Bootstrapping: fake bootstrap", text)
        self.assertIn("ready: http://127.0.0.1:18081/v1", text)

    def test_up_verbose_streams_steps_and_rejects_json_events_combo(self):
        self.make_worker(self.success_start(), self.success_stop())
        out = io.StringIO()
        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}
        with mock.patch.object(self.mod, "confirm_start_spend"), \
                mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["up", "--yes", "--verbose"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertNotIn("\r", text)
        self.assertRegex(text, r"\[colabctl\] \+0:0[01] Provisioning VM: fake provisioning")
        self.assertRegex(text, r"\[colabctl\] \+0:0[01] Bootstrapping: fake bootstrap")
        self.assertEqual(text.count("ready: http://127.0.0.1:18081/v1"), 1)

        err = io.StringIO()
        with mock.patch.object(self.mod, "confirm_start_spend") as confirm, \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                self.mod.main(["up", "--yes", "--verbose", "--json-events"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--verbose cannot be combined with --json-events", err.getvalue())
        confirm.assert_not_called()

    def test_up_progress_animates_current_step_on_tty(self):
        release = threading.Event()
        self.releases.append(release)
        calls = []

        def start_block(cfg, request, ctx):
            calls.append(request["operation_id"])
            ctx.emit("provisioning", "fake slow provisioning")
            while not release.is_set():
                time.sleep(0.01)
            return self.success_start()(cfg, request, ctx)

        self.make_worker(start_block, self.success_stop())

        class FakeTTY(io.StringIO):
            def isatty(self):
                return True

        out = FakeTTY()
        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}

        def releaser():
            time.sleep(0.2)
            release.set()

        timer = threading.Thread(target=releaser, daemon=True)
        timer.start()
        with mock.patch.object(self.mod, "confirm_start_spend"), \
                mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                mock.patch.dict(os.environ, {"TERM": "xterm", "COLUMNS": "160"}), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["up", "--yes"])
        timer.join(timeout=1.0)
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("\r", text)
        self.assertRegex(text, r"\[[|/\\-]\] \d+:\d\d / \d+:\d\d")
        self.assertIn("/ 45:00", text)
        self.assertNotIn("1:00:00", text)
        self.assertIn("Provisioning VM: fake slow provisioning", text)
        self.assertIn("ready: http://127.0.0.1:18081/v1", text)

    def test_down_progress_animates_current_step_on_tty(self):
        release = threading.Event()
        self.releases.append(release)
        calls = []

        def stop_block(cfg, request, ctx):
            ctx.emit("stopping",
                     "stop operation executing; verified teardown is authoritative")
            ctx.emit("teardown_verifying", "fake slow teardown")
            while not release.is_set():
                time.sleep(0.01)
            return self.success_stop(calls)(cfg, request, ctx)

        self.make_worker(self.success_start(), stop_block)

        class FakeTTY(io.StringIO):
            def isatty(self):
                return True

        out = FakeTTY()

        def releaser():
            time.sleep(0.2)
            release.set()

        timer = threading.Thread(target=releaser, daemon=True)
        timer.start()
        with mock.patch.dict(os.environ, {"TERM": "xterm", "COLUMNS": "160"}), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["down"])
        timer.join(timeout=1.0)
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("\r", text)
        self.assertRegex(text, r"\[[|/\\-]\] \d+:\d\d / \d+:\d\d")
        self.assertIn("Stopping: stop operation executing", text)
        self.assertIn("Teardown verifying: fake slow teardown", text)
        self.assertIn("STOP CONFIRMED", text)

    def test_down_json_is_versioned_and_thin_client_exit_code(self):
        calls = []
        self.make_worker(self.success_start(), self.success_stop(calls))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.mod.main(["down", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        for key in ("stop_requested", "assignment_count", "remaining_sessions",
                    "verified", "error", "schema_version", "command",
                    "operation_id", "code", "message", "error_info"):
            self.assertIn(key, payload)
        self.assertEqual(payload["schema_version"], 1)
        self.assertTrue(payload["verified"])
        self.assertEqual(payload["code"], "OK")
        self.assertEqual(payload["operation_id"], calls[0][1])
        self.assertIn("STOP CONFIRMED", err.getvalue())

    def test_stop_priority_cancels_start_then_verified_stop_runs(self):
        calls = []
        worker, _thread, _journal = self.make_worker(
            self.cancelling_start(calls), self.success_stop(calls))
        start_id = self.enqueue("start")
        self.assertTrue(wait_until(
            lambda: calls and calls[0][0] == "start", 3.0))
        stop_id = self.enqueue("stop")
        start_terminal = self.wait_terminal(start_id)
        self.assertEqual(start_terminal["exit_code"], 130)
        self.assertEqual(start_terminal["phase"], "cancelled")
        self.assertTrue(start_terminal["data"]["cancelled"])
        stop_terminal = self.wait_terminal(stop_id)
        self.assertEqual(stop_terminal["exit_code"], 0)
        self.assertTrue(stop_terminal["data"]["verified"])
        self.assertEqual([c[0] for c in calls], ["start", "cancelled", "stop"])
        self.assertEqual(calls[2][1], stop_id)
        self.assertEqual(json.loads(
            (self.root / "state" / "status.json").read_text())["state"], "STOPPED")
        self.assertTrue(self.mod.worker_alive())

    def test_idempotent_duplicate_start_and_stop_attach_once(self):
        calls = []
        release_start = threading.Event()
        release_stop = threading.Event()
        self.releases.extend([release_start, release_stop])

        def start_block(cfg, request, ctx):
            calls.append(("start", request["operation_id"]))
            while not release_start.is_set():
                time.sleep(0.01)
            return self.success_start()(cfg, request, ctx)

        def stop_block(cfg, request, ctx):
            calls.append(("stop", request["operation_id"]))
            while not release_stop.is_set():
                time.sleep(0.01)
            return self.success_stop()(cfg, request, ctx)

        self.make_worker(start_block, stop_block)
        op1 = self.enqueue("start")
        self.assertTrue(wait_until(lambda: calls and calls[0][0] == "start", 3.0))
        op2 = self.enqueue("start")
        journal = self.mod.EventJournal()
        self.assertTrue(wait_until(
            lambda: any(e["operation_id"] == op2 and e["phase"] == "duplicate"
                        for e in journal.read_events()), 3.0))
        release_start.set()
        t1 = self.wait_terminal(op1)
        t2 = self.wait_terminal(op2)
        self.assertEqual(t1["exit_code"], 0)
        self.assertEqual(t2["exit_code"], 0)
        self.assertEqual(t2["data"].get("duplicate_of"), op1)
        self.assertEqual([c for c in calls if c[0] == "start"], [("start", op1)])

        s1 = self.enqueue("stop")
        self.assertTrue(wait_until(
            lambda: any(c[0] == "stop" for c in calls), 3.0))
        s2 = self.enqueue("stop")
        self.assertTrue(wait_until(
            lambda: any(e["operation_id"] == s2 and e["phase"] == "duplicate"
                        for e in journal.read_events()), 3.0))
        release_stop.set()
        st1 = self.wait_terminal(s1)
        st2 = self.wait_terminal(s2)
        self.assertEqual(st1["exit_code"], 0)
        self.assertEqual(st2["exit_code"], 0)
        self.assertEqual(st2["data"].get("duplicate_of"), s1)
        self.assertEqual(len([c for c in calls if c[0] == "stop"]), 1)

    def test_start_sigint_enqueues_cancel_reports_130_and_worker_survives(self):
        calls = []
        self.make_worker(self.cancelling_start(calls), self.success_stop())
        opid = self.enqueue("start")
        self.assertTrue(wait_until(lambda: calls and calls[0][0] == "start", 3.0))
        timer = threading.Timer(0.1, lambda: os.kill(os.getpid(), signal.SIGINT))
        timer.daemon = True
        timer.start()
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                result = self.mod.wait_for_operation_client(
                    opid, interrupt_mode="start", timeout=4.0)
        finally:
            timer.join(timeout=1.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["exit_code"], 130)
        self.assertTrue(result.get("client_interrupted"))
        self.assertEqual(result["operation_id"], opid)
        self.assertIn(opid, err.getvalue())
        self.assertIn("cancel requested", err.getvalue())
        # Worker remains alive; cancellation reaches terminal at a safe point.
        self.assertTrue(self.mod.worker_alive())
        terminal = self.wait_terminal(opid)
        self.assertEqual(terminal["exit_code"], 130)
        self.assertIn("cancelled", [c[0] for c in calls])
        # The CLI process didn't die and non-start operations still work.
        stop_id = self.enqueue("stop")
        self.assertEqual(self.wait_terminal(stop_id)["exit_code"], 0)

    def test_stop_sigint_lets_verified_teardown_finish(self):
        calls = []
        release = threading.Event()
        self.releases.append(release)

        def stop_block(cfg, request, ctx):
            calls.append(("stop", request["operation_id"]))
            while not release.is_set():
                time.sleep(0.01)
            return self.success_stop()(cfg, request, ctx)

        self.make_worker(self.success_start(), stop_block)
        opid = self.enqueue("stop")
        self.assertTrue(wait_until(lambda: calls, 3.0))
        timer = threading.Timer(0.1, lambda: os.kill(os.getpid(), signal.SIGINT))
        timer.daemon = True
        timer.start()
        releaser = threading.Timer(0.35, release.set)
        releaser.daemon = True
        releaser.start()
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                result = self.wait_terminal(opid, timeout=5.0,
                                            interrupt_mode="stop")
        finally:
            timer.join(timeout=1.0)
            releaser.join(timeout=1.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result.get("client_interrupted"))
        self.assertIn("interrupt ignored", err.getvalue())
        self.assertIn("verified teardown", err.getvalue())

    def test_supervisor_auto_stop_uses_thin_client_protocol(self):
        calls = []
        self.make_worker(self.success_start(), self.success_stop(calls))
        code = self.mod.supervisor_request_stop("watch_idle")
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][0], "stop")

    def test_thin_client_death_does_not_affect_worker_or_active_operation(self):
        release = threading.Event()
        self.releases.append(release)
        calls = []

        def start_block(cfg, request, ctx):
            calls.append(request["operation_id"])
            while not release.is_set():
                time.sleep(0.01)
            return self.success_start()(cfg, request, ctx)

        self.make_worker(start_block, self.success_stop())
        opid = self.enqueue("start")
        self.assertTrue(wait_until(lambda: calls, 3.0))
        # Simulate a TUI/CLI client dying: simply stop tailing and never touch
        # the worker or lock. The worker keeps the operation alive.
        st = self.mod.read_worker_state()
        self.assertEqual(st["active_operation_id"], opid)
        release.set()
        terminal = self.wait_terminal(opid)
        self.assertEqual(terminal["exit_code"], 0)
        self.assertTrue(self.mod.worker_alive())

    def test_stale_requests_expire_with_operation_id_validation(self):
        calls = []
        self.make_worker(self.success_start(), self.success_stop())
        old = time.time() - 700
        rdir = self.mod.lifecycle_requests_dir()
        self.mod.ensure_lifecycle_dirs()
        opid = self.mod.new_operation_id("start")
        payload = self.mod._request_payload("start", {}, opid, "test")
        payload["created_at"] = old
        path = rdir / f"req-{int(old * 1e6):020d}-{opid}.json"
        self.mod.atomic_write_json(path, payload)
        os.utime(path, (old, old))
        bad = rdir / "req-malformed.json"
        bad.write_text(json.dumps({"operation_id": "bad", "action": "start"}),
                       encoding="utf-8")
        os.utime(bad, (old, old))
        terminal = self.wait_terminal(opid)
        self.assertIsNotNone(terminal)
        self.assertEqual(terminal["exit_code"], 124)
        self.assertEqual(terminal["error"]["code"], "OPERATION_TIMEOUT")
        self.assertTrue(terminal["data"]["expired"])
        self.assertTrue(bad.exists())
        self.assertEqual(calls, [])


class WorkerContractTests(LifecycleBase):
    def test_heartbeat_and_lease_contract_constants(self):
        self.assertEqual(self.mod.LIFECYCLE_HEARTBEAT_INTERVAL, 2.0)
        self.assertEqual(self.mod.LIFECYCLE_LEASE_TTL, 15.0)
        self.assertLessEqual(self.mod.WATCHDOG_POLL_INTERVAL, 2.0)
        self.assertEqual(self.mod.STALE_REQUEST_SECONDS, 600.0)
        state = {"pid": os.getpid(), "heartbeat_at": time.time()}
        self.mod.atomic_write_json(self.mod.worker_state_path(), state)
        self.assertTrue(self.mod.worker_alive(now=time.time()))
        self.assertTrue(self.mod.worker_alive())
        stale = {"pid": os.getpid(), "heartbeat_at": time.time() - 16}
        self.mod.atomic_write_json(self.mod.worker_state_path(), stale)
        self.assertFalse(self.mod.worker_alive())

    def test_worker_sigterm_cancels_start_but_not_stop(self):
        token = self.mod.CancelToken("op-signal-0001")
        worker = self.mod.LifecycleWorker()
        worker.active = {"action": "start", "operation_id": "op-signal-0001",
                         "token": token}
        worker.request_signal(signal.SIGTERM)
        self.assertTrue(token.is_set())
        self.assertEqual(token.reason, "worker_sigterm")
        stop_token = self.mod.CancelToken("op-signal-0002")
        worker.active = {"action": "stop", "operation_id": "op-signal-0002",
                         "token": stop_token}
        worker.request_signal(signal.SIGTERM)
        self.assertFalse(stop_token.is_set())
        worker.request_signal(signal.SIGHUP)
        worker.active = None
        worker.request_signal(signal.SIGTERM)
        self.assertTrue(worker.shutdown.is_set())

    def test_reconcile_on_worker_start_after_worker_or_both_death(self):
        state = self.root / "state"
        state.mkdir()
        (state / "started_at").write_text(str(int(time.time()) - 100), encoding="utf-8")
        worker = self.mod.LifecycleWorker()
        # After activation with supervisor alive: reconnect READY, still no
        # false billing-stop claim.
        with mock.patch.object(self.mod, "supervisor_is_active", return_value=True):
            worker.reconcile_on_start()
        doc = json.loads((state / "status.json").read_text())
        self.assertEqual(doc["state"], "READY")
        self.assertEqual(doc["reason"], "WORKER_RECONNECTED")
        # Both worker and supervisor dead after activation: DEGRADED recovery
        # required, never STOPPED.
        with mock.patch.object(self.mod, "supervisor_is_active", return_value=False):
            worker.reconcile_on_start()
        doc = json.loads((state / "status.json").read_text())
        self.assertEqual(doc["state"], "DEGRADED")
        self.assertEqual(doc["reason"], "RECOVERY_REQUIRED")
        # Unfinished STARTING operation from a dead worker gets a terminal
        # failed journal event for clients/reconnect.
        self.mod.write_status_state("STARTING", "op-recovery-0001", "START_REQUESTED")
        worker.reconcile_on_start()
        events = self.mod.EventJournal().read_events(operation_id="op-recovery-0001")
        self.assertTrue(events and events[-1]["terminal"])
        self.assertEqual(events[-1]["error"]["code"], "WORKER_DIED")
        self.assertTrue(events[-1]["data"]["reconciliation_required"])
        doc = json.loads((state / "status.json").read_text())
        self.assertEqual(doc["state"], "ERROR")
        self.assertEqual(doc["reason"], "WORKER_RECOVERED")
        # TEARDOWN_UNVERIFIED marker always wins.
        (state / "teardown_unverified").write_text(
            json.dumps({"state": "TEARDOWN_UNVERIFIED", "error": "remain"}),
            encoding="utf-8")
        worker.reconcile_on_start()
        doc = json.loads((state / "status.json").read_text())
        self.assertEqual(doc["state"], "ERROR")
        self.assertEqual(doc["reason"], "TEARDOWN_UNVERIFIED")

    def test_real_detached_worker_process_session_sighup_sigterm(self):
        copy = self.root / "copy"
        copy.mkdir()
        shutil.copy2(CTL_PATH, copy / "colabctl")
        log_path = copy / "worker-test.log"
        fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-B", str(copy / "colabctl"), "_lifecycle-worker"],
            cwd=str(copy), env=env, stdin=subprocess.DEVNULL,
            stdout=fd, stderr=fd, start_new_session=True, close_fds=True)
        os.close(fd)
        try:
            worker_json = copy / "state" / "lifecycle" / "worker.json"
            self.assertTrue(wait_until(lambda: worker_json.exists(), 5.0))
            state = json.loads(worker_json.read_text(encoding="utf-8"))
            pid = int(state["pid"])
            self.assertEqual(pid, proc.pid)
            self.assertEqual(os.getsid(pid), pid)  # detached new session/group
            self.assertEqual(os.readlink(f"/proc/{pid}/fd/0"), "/dev/null")
            self.assertTrue(os.readlink(f"/proc/{pid}/fd/1").endswith("worker-test.log"))
            # Our hardened pid verification proves this is the colabctl script.
            self.assertTrue(self.real_pid_alive(pid, "colabctl"))
            self.assertFalse(self.real_pid_alive(pid, "ssh"))
            heartbeat1 = float(state["heartbeat_at"])
            os.kill(pid, signal.SIGHUP)
            self.assertTrue(wait_until(
                lambda: not proc.poll() is None or
                float(json.loads(worker_json.read_text())["heartbeat_at"]) > heartbeat1,
                4.0))
            self.assertIsNone(proc.poll())  # SIGHUP ignored
            os.kill(pid, signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=5), 0)
            self.assertTrue(wait_until(lambda: not worker_json.exists(), 1.0))
            # lifecycle lock released after clean worker exit
            lock_path = copy / "state" / "colabctl.lock"
            with lock_path.open("a+") as handle:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if log_path.exists():
                log_path.unlink()

    def test_execute_start_operation_cancel_checkpoint_and_cleanup_gate(self):
        calls = []
        mod = self.mod

        class FakeSession:
            def __init__(self, cfg, cancel=None):
                self.name = "qwen4-t4"
                self.profile = {"family": "qwen4", "model": "UD-Q2_K_XL"}
                self.tunnel_port = 18081
                self.provisioned_here = True
                self.reused_existing = False
                self.cancel = cancel

            def preflight(self):
                pass

            def provision(self):
                calls.append("provision")

            def bootstrap(self):
                raise mod.ColabctlError("HEALTH_TIMEOUT", "fake timeout")

        def make_ctx():
            worker = self.mod.LifecycleWorker()
            token = self.mod.CancelToken("op-start-exec-0001")
            ctx = self.mod.OperationContext(worker, "op-start-exec-0001", token)
            return ctx

        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}
        teardown_payload = {
            "stop_requested": True, "assignment_count": 0,
            "remaining_sessions": [], "verified": True, "error": None,
            "schema_version": 1, "command": "down",
            "operation_id": "op-start-exec-0001", "code": "OK",
            "message": "STOP CONFIRMED", "error_info": None,
        }
        with mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                mock.patch.object(self.mod, "cu_balance", return_value=5.0), \
                mock.patch.object(self.mod, "spawn_startup_watchdog", return_value=777), \
                mock.patch.object(self.mod, "Session", FakeSession), \
                mock.patch.object(self.mod, "_cmd_down",
                                  return_value=(teardown_payload, 0)) as down:
            ctx = make_ctx()
            cfg_true = dict(self.cfg, CLEANUP_ON_FAILURE="true")
            result = self.mod.execute_start_operation(cfg_true, {"action": "start"}, ctx)
            self.assertEqual(result["exit_code"], 1)
            self.assertEqual(result["error_code"], "HEALTH_TIMEOUT")
            self.assertTrue(result["data"]["verified"])
            self.assertTrue(result["data"]["teardown_verified"])
            self.assertFalse(result["data"]["billing_may_be_active"])
            self.assertIn("verified teardown completed", result["message"])
            self.assertNotIn("STILL RUNNING", result["message"])
            down.assert_called_once()
            self.assertTrue(down.call_args.kwargs["lock_held"])
            # CLEANUP_ON_FAILURE=false preserves the manual default warning
            # and does not call teardown.
            down.reset_mock()
            cfg_false = dict(self.cfg, CLEANUP_ON_FAILURE="false")
            ctx2 = make_ctx()
            result2 = self.mod.execute_start_operation(cfg_false, {"action": "start"}, ctx2)
            self.assertEqual(result2["exit_code"], 1)
            self.assertTrue(result2["data"]["billing_may_be_active"])
            self.assertFalse(result2["data"].get("verified", False))
            down.assert_not_called()

        # Cancellation before provisioning returns 130, no remote teardown.
        with mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                mock.patch.object(self.mod, "cu_balance", return_value=5.0), \
                mock.patch.object(self.mod, "spawn_startup_watchdog") as spawn, \
                mock.patch.object(self.mod, "Session", FakeSession), \
                mock.patch.object(self.mod, "_cmd_down") as down:
            ctx3 = make_ctx()
            ctx3.token.request_cancel("test_before_provision")
            result3 = self.mod.execute_start_operation(self.cfg, {"action": "start"}, ctx3)
            self.assertEqual(result3["exit_code"], 130)
            self.assertFalse(result3["data"]["provisioned"])
            self.assertTrue(result3["data"]["cancelled"])
            spawn.assert_not_called()
            down.assert_not_called()


    def test_execute_start_cancel_during_provision_runs_verified_teardown(self):
        mod = self.mod
        calls = []

        class CancelInProvisionSession:
            def __init__(self, cfg, cancel=None):
                self.name = "qwen4-t4"
                self.profile = {}
                self.tunnel_port = 18081
                self.provisioned_here = False
                self.reused_existing = False
                self.cancel = cancel
                self.report = None

            def preflight(self):
                pass

            def provision(self):
                calls.append("provision")
                self.cancel.request_cancel("stop_during_provision")
                raise mod.OperationCancelled("stop_during_provision")

        def make_ctx():
            worker = mod.LifecycleWorker()
            token = mod.CancelToken("op-cancel-provision-0001")
            return mod.OperationContext(worker, "op-cancel-provision-0001", token)

        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}
        teardown_payload = {
            "stop_requested": True, "assignment_count": 0,
            "remaining_sessions": [], "verified": True, "error": None,
            "schema_version": 1, "command": "down",
            "operation_id": "op-cancel-provision-0001", "code": "OK",
            "message": "STOP CONFIRMED", "error_info": None,
        }
        with mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                mock.patch.object(self.mod, "cu_balance", return_value=5.0), \
                mock.patch.object(self.mod, "spawn_startup_watchdog", return_value=777), \
                mock.patch.object(self.mod, "Session", CancelInProvisionSession), \
                mock.patch.object(self.mod, "_cmd_down",
                                  return_value=(teardown_payload, 0)) as down:
            result = self.mod.execute_start_operation(
                self.cfg, {"action": "start"}, make_ctx())
        self.assertEqual(calls, ["provision"])
        self.assertEqual(result["exit_code"], 130)
        self.assertEqual(result["phase"], "cancelled")
        self.assertTrue(result["data"]["cancelled"])
        self.assertTrue(result["data"]["verified"])
        self.assertTrue(result["data"]["teardown_verified"])
        self.assertIn("verified teardown completed", result["message"])
        down.assert_called_once()
        self.assertTrue(down.call_args.kwargs["lock_held"])


class WatchdogTests(LifecycleBase):
    def test_activation_hands_off_and_dead_worker_before_activation_recovers(self):
        with mock.patch.object(self.mod, "supervisor_is_active", return_value=True), \
                mock.patch.object(self.mod, "_watchdog_teardown") as teardown:
            code = self.mod.run_startup_watchdog(
                "op-watchdog-0001", 12345, poll_interval=0.05, max_wait=1.0)
        self.assertEqual(code, 0)
        teardown.assert_not_called()

        with mock.patch.object(self.mod, "supervisor_is_active", return_value=False), \
                mock.patch.object(self.mod, "worker_process_alive", return_value=False), \
                mock.patch.object(self.mod, "_watchdog_teardown",
                                  return_value=1) as teardown:
            code = self.mod.run_startup_watchdog(
                "op-watchdog-0002", 12345, poll_interval=0.05, max_wait=1.0)
        self.assertEqual(code, 1)
        teardown.assert_called_once()
        self.assertEqual(teardown.call_args.args[0], "op-watchdog-0002")
        self.assertEqual(teardown.call_args.args[1], 12345)
        self.assertIn("not alive", teardown.call_args.args[2])

        stale = {"pid": 12345, "heartbeat_at": time.time() - 100}
        with mock.patch.object(self.mod, "supervisor_is_active", return_value=False), \
                mock.patch.object(self.mod, "worker_process_alive", return_value=True), \
                mock.patch.object(self.mod, "read_worker_state", return_value=stale), \
                mock.patch.object(self.mod, "_watchdog_teardown",
                                  return_value=1) as teardown:
            code = self.mod.run_startup_watchdog(
                "op-watchdog-0003", 12345, poll_interval=0.05, max_wait=1.0)
        self.assertEqual(code, 1)
        self.assertIn("heartbeat lease expired", teardown.call_args.args[2])

    def test_watchdog_teardown_verified_and_unverified_truth(self):
        # verified
        payload = self.stop_result("op-watchdog-0010")
        with mock.patch.object(self.mod, "_cmd_down",
                               return_value=(payload["data"], 0)) as down:
            code = self.mod._watchdog_teardown(
                "op-watchdog-0010", 4321, "worker pid is not alive",
                cfg=self.cfg)
        self.assertEqual(code, 0)
        self.assertTrue(down.call_args.kwargs["lock_held"])
        events = self.mod.EventJournal().read_events(operation_id="op-watchdog-0010")
        self.assertTrue(events[-1]["terminal"])
        self.assertEqual(events[-1]["exit_code"], 1)
        self.assertEqual(events[-1]["error"]["code"], "WORKER_DIED")
        self.assertTrue(events[-1]["data"]["watchdog"])
        self.assertTrue(events[-1]["data"]["verified"])
        status = json.loads((self.root / "state" / "status.json").read_text())
        self.assertEqual(status["state"], "ERROR")
        self.assertEqual(status["reason"], "WORKER_DIED")

        # unverified: marker, terminal error, nonzero exit
        bad = {
            "stop_requested": True, "assignment_count": 1,
            "remaining_sessions": ["qwen4-t4"],
            "verified": False, "error": "1 active assignment(s) remain",
            "schema_version": 1, "command": "down",
            "operation_id": "op-watchdog-0011", "code": "TEARDOWN_UNVERIFIED",
            "message": "TEARDOWN_UNVERIFIED", "error_info": None,
        }
        with mock.patch.object(self.mod, "_cmd_down",
                               return_value=(bad, 1)):
            code2 = self.mod._watchdog_teardown(
                "op-watchdog-0011", 4321, "worker pid is not alive",
                cfg=self.cfg)
        self.assertEqual(code2, 1)
        marker = json.loads((self.root / "state" / "teardown_unverified").read_text())
        self.assertEqual(marker["state"], "TEARDOWN_UNVERIFIED")
        self.assertEqual(marker["remaining_sessions"], ["qwen4-t4"])
        events2 = self.mod.EventJournal().read_events(operation_id="op-watchdog-0011")
        self.assertEqual(events2[-1]["error"]["code"], "TEARDOWN_UNVERIFIED")
        status2 = json.loads((self.root / "state" / "status.json").read_text())
        self.assertEqual(status2["state"], "ERROR")
        self.assertEqual(status2["reason"], "TEARDOWN_UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
