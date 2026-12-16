#!/usr/bin/env python3
"""Offline Phase 2 contract tests: status, errors, diagnostics, PID, journal.

No live Colab CLI, network, OAuth or GPU call is made.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
CTL_PATH = REPO / "colabctl"


def _s(*parts):
    return "".join(parts)


def load_colabctl():
    loader = SourceFileLoader("colabctl_phase2", str(CTL_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _balance_value(value):
    return {"balance": value}


class BaseCase(unittest.TestCase):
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

    def cfg(self, **updates):
        defaults = self.mod.parse_env(REPO / "colab.env.example")
        defaults.update(updates)
        return defaults


class StatusContractTests(BaseCase):
    def test_default_status_output_is_byte_for_byte_preserved(self):
        cfg = self.cfg()
        profile = json.dumps({"family": "qwen4", "model": "UD-Q2_K_XL",
                              "context": "65536", "tier": "pro"},
                             sort_keys=True)
        (self.root / "state").mkdir()
        (self.root / "state" / "profile").write_text(profile, encoding="utf-8")
        snap = {
            "engine": {"max_context": 65536, "expert_slots": 500, "experts": 1000},
            "hardware": {"gpu_mem_used": 1000 * 1024 * 1024,
                         "gpu_mem_total": 15360 * 1024 * 1024,
                         "gpu_temp": 55, "gpu_power": 60},
            "live": {"state": "idle"},
            "totals": {"requests": 3},
        }
        out = io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "session_exists", return_value=True), \
                mock.patch.object(self.mod, "tunnel_pid", return_value=123), \
                mock.patch.object(self.mod, "http_json", return_value=snap), \
                mock.patch.object(self.mod, "watch_pid", return_value=456), \
                mock.patch.object(self.mod, "cu_balance", return_value=9.5), \
                mock.patch.object(self.mod, "active_assignments", return_value=1), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["status"])
        expected = (
            "session      colab-gpu: running\n"
            "tunnel       up (pid 123)\n"
            "engine       idle  ctx=65536  requests=3\n"
            "vram         1000 / 15360 MiB (6.5%)\n"
            "experts      500 / 1000 (50.0%)\n"
            "gpu          55C  60W\n"
            "supervisor   pid 456\n"
            f"profile      {profile}\n"
            "balance      9.5 CU  (assignments: 1)\n"
        )
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), expected)

    def _active_supervisor(self, **overrides):
        state = self.root / "state"
        state.mkdir(parents=True, exist_ok=True)
        now = int(time.time())
        sup = {
            "schema_version": 1,
            "pid": os.getpid(),
            "phase": "supervising",
            "heartbeat_at": time.time(),
            "started_at": now - 600,
            "last_activity_at": now - 120,
            "idle_deadline": now + 1680,
            "wall_deadline": now + 10200,
            "idle_min": 30,
            "max_session_min": 180,
            "requests": 2,
            "estimate_source": "supervisor",
        }
        sup.update(overrides)
        (state / "watch.pid").write_text(str(os.getpid()), encoding="utf-8")
        (state / "started_at").write_text(str(now - 600), encoding="utf-8")
        (state / "supervisor.json").write_text(json.dumps(sup), encoding="utf-8")
        return sup

    def test_deadlines_persisted_and_unknown_never_inferred_from_idle_min(self):
        sup = self._active_supervisor()
        cfg = self.cfg()
        probes = {
            "session": {"name": "qwen4-t4", "live": True},
            "tunnel": {"up": True, "pid": 12},
            "engine": {"reachable": True, "state": "idle", "context": 65536,
                       "requests": 2, "vram_used_mib": 100, "vram_total_mib": 200,
                       "experts_resident": 1, "experts_total": 2,
                       "gpu_temp_c": 50, "gpu_power_w": 55},
            "assignments": 1, **_balance_value(float("9.0")),
        }
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            doc = self.mod.build_status_document(cfg, probes)
        self.assertEqual(doc["state"], "READY")
        self.assertEqual(doc["started_at"], sup["started_at"])
        self.assertEqual(doc["last_activity_at"], sup["last_activity_at"])
        self.assertEqual(doc["idle_deadline"], sup["idle_deadline"])
        self.assertEqual(doc["wall_deadline"], sup["wall_deadline"])
        self.assertEqual(doc["estimate_source"], "supervisor")
        self.assertTrue(doc["time_left"]["known"])
        self.assertIn(doc["time_left"]["source"],
                      ("wall_deadline", "idle_deadline"))

        # Missing supervisor state: deadlines are unknown, not inferred.
        (self.root / "state" / "supervisor.json").unlink()
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            doc2 = self.mod.build_status_document(cfg, probes)
        self.assertIsNone(doc2["idle_deadline"])
        self.assertIsNone(doc2["wall_deadline"])
        self.assertIsNone(doc2["last_activity_at"])
        self.assertIn("idle_deadline", doc2["unknown_fields"])
        self.assertIn("wall_deadline", doc2["unknown_fields"])
        self.assertFalse(doc2["time_left"]["known"])
        self.assertEqual(doc2["estimate_source"], "unknown")
        inferred = sup["started_at"] + int(cfg["IDLE_MIN"]) * 60
        self.assertNotEqual(doc2["idle_deadline"], inferred)

        # Stale heartbeat/pid: reported unknown too.
        self._active_supervisor(heartbeat_at=time.time() - 99999)
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            doc3 = self.mod.build_status_document(cfg, probes)
        self.assertIsNone(doc3["idle_deadline"])
        self.assertIsNone(doc3["wall_deadline"])
        self.assertEqual(doc3["estimate_source"], "unknown")

    def test_status_json_and_plain_states_and_stopped_exit_semantics(self):
        cfg = self.cfg()
        stopped_probes = {
            "session": {"name": "qwen4-t4", "live": False},
            "tunnel": {"up": False, "pid": None},
            "engine": None, "assignments": 0, **_balance_value(float("4.0")),
        }
        out = io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "_status_probe_live",
                                  return_value=stopped_probes), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["status", "--json"])
        self.assertEqual(code, 0)  # JSON mode: valid document, even STOPPED
        payload = json.loads(out.getvalue())
        for key in ("schema_version", "state", "session", "tunnel", "engine",
                    "supervisor", "profile", "started_at", "last_activity_at",
                    "idle_deadline", "wall_deadline", "estimate_source",
                    "time_left", "unknown_fields", "poll"):
            self.assertIn(key, payload)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["state"], "STOPPED")
        self.assertEqual(payload["poll"]["coalesced"], False)

        # Human --plain returns nonzero when stopped, zero when live, and
        # renders all six states through the formatter.
        out2 = io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "_status_probe_live",
                                  return_value=stopped_probes), \
                contextlib.redirect_stdout(out2):
            code_plain = self.mod.main(["status", "--plain"])
        self.assertEqual(code_plain, 1)
        text = out2.getvalue()
        self.assertIn("State: STOPPED", text)
        self.assertIn("Idle deadline: unknown", text)
        self.assertIn("Wall deadline: unknown", text)
        self.assertIn("Time left: unknown", text)

        for state in self.mod.STATES:
            doc = self.mod.build_status_document(cfg, stopped_probes)
            doc["state"] = state
            doc["reason"] = "test"
            plain = self.mod.format_status_plain(doc)
            self.assertIn(f"State: {state}", plain)
            self.assertIn("Estimate source:", plain)
        free_cfg = self.cfg(TIER="free")
        free_probes = dict(stopped_probes)
        free_doc = self.mod.build_status_document(free_cfg, free_probes)
        free_plain = self.mod.format_status_plain(free_doc)
        self.assertIn("CU metering depends", free_plain)
        self.assertNotIn("no CU metering", free_plain)
        self.assertEqual(free_doc["plan"]["metering"], "account_dependent")

    def test_status_poll_coalescing_prevents_overlapping_slow_calls(self):
        cfg = self.cfg()
        slow_called = {"n": 0}

        def slow_probe(_cfg):
            slow_called["n"] += 1
            return {
                "session": {"name": "qwen4-t4", "live": False},
                "tunnel": {"up": False, "pid": None},
                "engine": None, "balance": None, "assignments": None,
            }

        # Prime the cache.
        with mock.patch.object(self.mod, "_status_probe_live", side_effect=slow_probe):
            doc1 = self.mod.collect_status_document(cfg)
        self.assertEqual(slow_called["n"], 1)
        self.assertEqual(doc1["state"], "STOPPED")
        # Hold the poll lock: a second poll must not call the slow probe.
        lock_path = self.mod._status_lock_path()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
        handle = os.fdopen(fd, "r+")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with mock.patch.object(self.mod, "_status_probe_live", side_effect=slow_probe):
                doc2 = self.mod.collect_status_document(cfg)
                doc3 = self.mod.collect_status_document(cfg)
            self.assertEqual(doc2["poll"]["coalesced"], True)
            self.assertEqual(doc3["poll"]["coalesced"], True)
            self.assertEqual(slow_called["n"], 1)
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()

    def test_status_refresh_reconciles_stale_teardown_unverified_marker(self):
        cfg = self.cfg()
        state = self.root / "state"
        state.mkdir()
        marker = state / "teardown_unverified"
        marker.write_text(json.dumps({
            "state": "TEARDOWN_UNVERIFIED", "at": int(time.time()),
            "error": "1 active assignment(s) remain",
        }), encoding="utf-8")
        (state / "started_at").write_text(str(int(time.time()) - 60),
                                          encoding="utf-8")
        (state / "profile").write_text(json.dumps({
            "family": "inkling", "model": "UD-Q2_K_XL",
            "context": "32768", "tier": "free"}), encoding="utf-8")
        self.mod.write_status_state("ERROR", "op-stop-old-0001",
                                    "TEARDOWN_UNVERIFIED",
                                    error_code="TEARDOWN_UNVERIFIED")
        probes = {
            "session": {"name": "colab-gpu", "live": False},
            "tunnel": {"up": False, "pid": None},
            "engine": None, "balance": None, "assignments": 0,
            "sessions_ok": True, "remaining_sessions": [],
        }
        with mock.patch.object(self.mod, "_status_probe_live",
                               return_value=probes), \
                mock.patch.object(self.mod, "record_session") as rec:
            doc = self.mod.collect_status_document(cfg, coalesce=False)
        self.assertEqual(doc["state"], "STOPPED")
        rec.assert_called_once()
        self.assertFalse(marker.exists())
        self.assertFalse((state / "started_at").exists())
        self.assertFalse((state / "profile").exists())
        status_state = json.loads((state / "status.json").read_text())
        self.assertEqual(status_state["state"], "STOPPED")

        # Still-active assignment or unverified session listing keeps marker.
        marker.write_text(json.dumps({
            "state": "TEARDOWN_UNVERIFIED", "at": int(time.time()),
        }), encoding="utf-8")
        self.mod.write_status_state("ERROR", "op-stop-old-0002",
                                    "TEARDOWN_UNVERIFIED",
                                    error_code="TEARDOWN_UNVERIFIED")
        active = dict(probes, assignments=1)
        with mock.patch.object(self.mod, "_status_probe_live",
                               return_value=active):
            doc2 = self.mod.collect_status_document(cfg, coalesce=False)
        self.assertEqual(doc2["state"], "ERROR")
        self.assertEqual(doc2["reason"], "TEARDOWN_UNVERIFIED")
        self.assertTrue(marker.exists())

        listing = dict(probes, assignments=0, sessions_ok=False)
        with mock.patch.object(self.mod, "_status_probe_live",
                               return_value=listing):
            doc3 = self.mod.collect_status_document(cfg, coalesce=False)
        self.assertEqual(doc3["state"], "ERROR")
        self.assertTrue(marker.exists())

    def test_status_probe_includes_session_listing_for_teardown_marker(self):
        cfg = self.cfg()
        state = self.root / "state"
        state.mkdir()
        (state / "teardown_unverified").write_text(
            json.dumps({"state": "TEARDOWN_UNVERIFIED"}),
            encoding="utf-8")
        with mock.patch.object(self.mod, "session_exists", return_value=False), \
                mock.patch.object(self.mod, "tunnel_pid", return_value=None), \
                mock.patch.object(self.mod, "http_json", return_value=None), \
                mock.patch.object(self.mod, "cu_balance", return_value=None), \
                mock.patch.object(self.mod, "active_assignments",
                                  return_value=0), \
                mock.patch.object(self.mod, "sessions_snapshot",
                                  return_value={"ok": True, "names": [],
                                                "malformed": [], "raw": ""}):
            probes = self.mod._status_probe_live(cfg)
        self.assertTrue(probes["sessions_ok"])
        self.assertEqual(probes["remaining_sessions"], [])
        self.assertEqual(probes["assignments"], 0)

    def test_supervisor_activation_requires_live_pid_and_state_deadlines(self):
        cfg = self.cfg()
        state = self.root / "state"
        state.mkdir()
        (state / "watch.pid").write_text(str(os.getpid()), encoding="utf-8")
        # pid file alone is not activation
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            self.assertFalse(self.mod.supervisor_is_active())
        # state without wall_deadline is not activation
        (state / "supervisor.json").write_text(json.dumps({
            "pid": os.getpid(), "started_at": 100, "heartbeat_at": time.time(),
        }), encoding="utf-8")
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            self.assertFalse(self.mod.supervisor_is_active())
        self.mod.write_supervisor_state(cfg, 1000, 1100, requests=3, pid=os.getpid())
        saved = json.loads((state / "supervisor.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["started_at"], 1000)
        self.assertEqual(saved["last_activity_at"], 1100)
        self.assertEqual(saved["idle_deadline"], 1100 + int(cfg["IDLE_MIN"]) * 60)
        self.assertEqual(saved["wall_deadline"], 1000 + int(cfg["MAX_SESSION_MIN"]) * 60)
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            self.assertTrue(self.mod.supervisor_is_active())
        with mock.patch.object(self.mod, "pid_alive", return_value=False):
            self.assertFalse(self.mod.supervisor_is_active())

    def test_idle_zero_disables_idle_deadline_but_wall_cap_remains(self):
        cfg = self.cfg(IDLE_MIN="0", MAX_SESSION_MIN="120")
        state = self.root / "state"
        state.mkdir()
        self.mod.write_supervisor_state(cfg, 1000, 1100, requests=3,
                                        pid=os.getpid())
        saved = json.loads((state / "supervisor.json").read_text(encoding="utf-8"))
        self.assertIsNone(saved["idle_deadline"])
        self.assertEqual(saved["idle_min"], 0)
        self.assertEqual(saved["wall_deadline"], 1000 + 120 * 60)
        (state / "watch.pid").write_text(str(os.getpid()), encoding="utf-8")
        (state / "started_at").write_text("1000", encoding="utf-8")
        with mock.patch.object(self.mod, "pid_alive", return_value=True):
            self.assertTrue(self.mod.supervisor_is_active())
            deadlines = self.mod.deadline_snapshot(cfg)
        self.assertTrue(deadlines["idle_cap_disabled"])
        self.assertIsNone(deadlines["idle_deadline"])
        self.assertNotIn("idle_deadline", deadlines["unknown_fields"])
        self.assertEqual(deadlines["estimate_source"], "supervisor")
        self.assertTrue(deadlines["time_left"]["known"])
        self.assertEqual(deadlines["time_left"]["source"], "wall_deadline")
        plain = self.mod.format_status_plain({
            "state": "READY", "reason": "SUPERVISED", "session": {},
            "tunnel": {}, "engine": None, "supervisor": {"active": True},
            "plan": {"free": False}, "idle_cap_disabled": True,
            "idle_deadline": None, "wall_deadline": saved["wall_deadline"],
            "errors": [],
        })
        self.assertIn("Idle deadline: disabled (no idle cap)", plain)
        self.assertFalse(self.mod.idle_stop_due(0, 99999, "idle"))
        self.assertTrue(self.mod.idle_stop_due(30, 31, "idle"))
        self.assertFalse(self.mod.idle_stop_due(30, 31, "busy"))
        self.assertFalse(self.mod.idle_stop_due(30, 29, "idle"))
        with self.assertRaises(SystemExit):
            self.mod.write_supervisor_state(
                self.cfg(MAX_SESSION_MIN="0"), 1000, 1100, pid=os.getpid())

    def test_diagnose_redacts_and_excludes_sensitive_inputs(self):
        secret_hf = _s("hf_", "a" * 24)
        bearer = _s("Bearer ", "b" * 24)
        jwt = _s("eyJ", "c" * 20, ".", "d" * 20, ".", "e" * 12)
        oauth = _s("ya29.", "f" * 24)
        refresh = _s("1//0", "g" * 24)
        query_secret = _s("very", "secret", "query")
        wsl_path = _s("C:", "\\Us", "ers\\alice\\secret\\file")
        unix_path = _s("/ho", "me/alice/project/file")
        balance_text = _s("Current ", "balance: ", "591.80")
        self.mod.ENV_FILE.write_text(
            f"TIER=pro\nHF_TOKEN={secret_hf}\nTUNNEL_IDENTITY={unix_path}\n",
            encoding="utf-8")
        state = self.root / "state"
        ldir = state / "lifecycle"
        ldir.mkdir(parents=True)
        (state / "remote.env").write_text(f"HF_TOKEN={secret_hf}\n", encoding="utf-8")
        (state / "balance_at_start").write_text("123.45", encoding="utf-8")
        (state / "status_cache.json").write_text(
            json.dumps({"balance": float("99.99")}), encoding="utf-8")
        (state / "id_ed25519").write_text("PRIVATE", encoding="utf-8")
        assignments_text = _s("Active ", "assignments: ", "2")
        (state / "watch.log").write_text(
            f"{balance_text}\n{assignments_text}\n{bearer}\n", encoding="utf-8")
        (ldir / "worker.log").write_text(
            f"{jwt}\n{oauth}\n{refresh}\n"
            f"https://example.test/cb?access_token={query_secret}&x=1\n"
            f"{wsl_path}\n{unix_path}\n{secret_hf}\n", encoding="utf-8")
        (ldir / "journal.jsonl").write_text(json.dumps({
            "schema_version": 1, "seq": 1,
            "operation_id": "op-diagnose-0001", "phase": "failed",
            "at": int(time.time()), "terminal": True, "exit_code": 1,
            "message": f"token {secret_hf} at {unix_path}",
            "error": {"code": "INTERNAL", "what_happened": f"{bearer}",
                      "what_it_means": "x", "what_to_do": "y", "detail": None},
            "data": {"reason": f"https://x?token={query_secret}"},
        }) + "\n" + "{truncated-tail\n", encoding="utf-8")

        with mock.patch.object(self.mod, "have", return_value=False):
            bundle = self.mod.build_diagnose_bundle(live=False)
        text = json.dumps(bundle)
        planted = [secret_hf, bearer, jwt, oauth, refresh, query_secret,
                   wsl_path, unix_path, balance_text, "99.99", "123.45",
                   assignments_text]
        for value in planted:
            self.assertNotIn(value, text)
        self.assertEqual(bundle["schema_version"], 1)
        self.assertEqual(bundle["config"]["safe_settings"]["TIER"], "pro")
        names = {item["name"] for item in bundle["state"]["files"]}
        self.assertNotIn("remote.env", names)
        self.assertNotIn("balance_at_start", names)
        self.assertNotIn("status_cache.json", names)
        self.assertNotIn("id_ed25519", names)
        self.assertEqual(bundle["state"]["status"], {
            "state": None, "operation_id": None, "reason": "", "updated_at": None})

        out = io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=self.cfg()), \
                mock.patch.object(self.mod, "have", return_value=False):
            # build_diagnose_bundle does not call load_cfg; keep it offline.
            bundle2 = self.mod.build_diagnose_bundle(live=False)
            out.write(json.dumps(bundle2))
        self.assertNotIn(secret_hf, out.getvalue())

        # CLI JSON + output file mode 0600, and --live only calls safe probe.
        target = self.root / "diag.json"
        out = io.StringIO()
        with mock.patch.object(self.mod, "have", return_value=False), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["diagnose", "--json", "--output", str(target)])
        self.assertEqual(code, 0)
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        parsed = json.loads(out.getvalue())
        self.assertEqual(parsed["schema_version"], 1)
        self.assertNotIn(secret_hf, out.getvalue())
        self.assertNotIn(secret_hf, target.read_text(encoding="utf-8"))
        safe_auth = {"status": "AUTH_UNKNOWN", "code": "AUTH_UNKNOWN",
                     "checked": True, "message": "safe"}
        with mock.patch.object(self.mod, "have", return_value=False), \
                mock.patch.object(self.mod, "auth_probe", return_value=safe_auth):
            live_bundle = self.mod.build_diagnose_bundle(live=True)
        self.assertEqual(live_bundle["auth"]["status"], "AUTH_UNKNOWN")


class ErrorMappingTests(BaseCase):
    def test_stable_codes_and_three_section_text(self):
        for code in ("MISSING_CLI", "NO_AUTH", "AUTH_UNKNOWN", "NO_ENTITLEMENT",
                     "PORT_BUSY", "MODEL_MISMATCH", "HEALTH_TIMEOUT",
                     "STALE_SESSION", "KEYRING", "TEARDOWN_UNVERIFIED",
                     "RUNTIME_NOT_READY"):
            with self.subTest(code=code):
                info = self.mod.error_info(code)
                self.assertEqual(info["code"], code)
                self.assertEqual(info["schema_version"], 1)
                self.assertTrue(info["what_happened"])
                self.assertTrue(info["what_it_means"])
                self.assertTrue(info["what_to_do"])
                lines = "\n".join(self.mod.error_lines(code))
                self.assertIn("What happened:", lines)
                self.assertIn("What it means:", lines)
                self.assertIn("What to do:", lines)
        redacted = self.mod.error_info(
            "INTERNAL", _s("token=", "supersecret", " /ho", "me/alice/x"))
        self.assertNotIn("supersecret", json.dumps(redacted))
        self.assertNotIn("/home/alice", json.dumps(redacted))
        redacted_json = self.mod.redact_text(
            '{"token": "' + "jsonsecret" + '", "Authorization": "Basic abcdef"}')
        self.assertNotIn("jsonsecret", redacted_json)
        self.assertNotIn("abcdef", redacted_json)
        wsl = _s("\\\\wsl$", "\\Ubuntu\\ho", "me\\alice\\file")
        self.assertNotIn("alice", self.mod.redact_text(wsl))
        sw = self.mod.load_setup_wizard()
        status, code, msg = sw.classify_auth_output(
            1, "", "could not unlock OS keyring")
        self.assertEqual(status, "AUTH_UNKNOWN")
        self.assertEqual(code, "KEYRING")
        self.assertIn("keyring", msg.lower())

    def test_classification_and_failure_paths(self):
        cases = {
            "command not found: colab": "MISSING_CLI",
            "colab is not on PATH": "MISSING_CLI",
            "colab sign-in expired oauth": "NO_AUTH",
            "auth_unknown probe": "AUTH_UNKNOWN",
            "--high-mem rejected (no paid entitlement)": "NO_ENTITLEMENT",
            "local port 18081 is busy": "PORT_BUSY",
            "model mismatch for family": "MODEL_MISMATCH",
            "engine did not become healthy": "HEALTH_TIMEOUT",
            "stale session found": "STALE_SESSION",
            "keyring locked": "KEYRING",
            "TEARDOWN_UNVERIFIED: sessions still listed": "TEARDOWN_UNVERIFIED",
            "runtime did not become reachable over ssh": "RUNTIME_NOT_READY",
            "hard budget reached": "BUDGET_REACHED",
            "MAX_SESSION_MIN (5 min) wall cap reached during startup": "WALL_CAP",
        }
        for msg, expected in cases.items():
            self.assertEqual(self.mod.classify_error_message(msg), expected, msg)

        with mock.patch.object(self.mod.subprocess, "run",
                               side_effect=FileNotFoundError("nope")):
            with self.assertRaises(self.mod.ColabctlError) as ctx:
                self.mod.run(["colab", "version"])
        self.assertEqual(ctx.exception.error_code, "MISSING_CLI")

        cfg = self.cfg(POLY_FAMILY="qwen4", POLY_MODEL="NOT_A_TIER")
        sess = self.mod.Session(cfg)
        with mock.patch.object(self.mod, "have", return_value=True), \
                mock.patch.object(self.mod, "ssh_identity", return_value=Path("/tmp/key")), \
                mock.patch.object(self.mod, "port_free", return_value=True), \
                mock.patch.object(self.mod, "tunnel_pid", return_value=None):
            with self.assertRaises(self.mod.ColabctlError) as ctx:
                sess.preflight()
        self.assertEqual(ctx.exception.error_code, "MODEL_MISMATCH")

    def test_preflight_rejects_wall_cap_zero_and_negative_idle(self):
        cases = (
            (self.cfg(MAX_SESSION_MIN="0"), "MAX_SESSION_MIN must be 1-10080, got 0"),
            (self.cfg(IDLE_MIN="-1"), "IDLE_MIN must be 0-10080, got -1"),
        )
        for cfg, expected in cases:
            with self.subTest(expected=expected):
                sess = self.mod.Session(cfg)
                with mock.patch.object(self.mod, "have", return_value=True), \
                        mock.patch.object(self.mod, "port_free", return_value=True), \
                        mock.patch.object(self.mod, "tunnel_pid", return_value=None):
                    with self.assertRaises(self.mod.ColabctlError) as ctx:
                        sess.preflight()
                self.assertEqual(ctx.exception.error_code, "CONFIG_INVALID")
                self.assertIn(expected, ctx.exception.detail)

    def test_port_validation_and_remote_fixed_poly_port_probe(self):
        with self.assertRaises(self.mod.ColabctlError) as ctx:
            self.mod.port_of(self.cfg(TUNNEL_PORT="auto"), "TUNNEL_PORT")
        self.assertEqual(ctx.exception.error_code, "CONFIG_INVALID")
        with self.assertRaises(self.mod.ColabctlError) as ctx:
            self.mod.port_of(self.cfg(TUNNEL_PORT="80"), "TUNNEL_PORT")
        self.assertEqual(ctx.exception.error_code, "CONFIG_INVALID")
        with self.assertRaises(self.mod.ColabctlError) as ctx:
            self.mod.port_of(self.cfg(TUNNEL_PORT="8080"), "TUNNEL_PORT")
        self.assertEqual(ctx.exception.error_code, "PORT_BUSY")
        self.assertEqual(self.mod.port_of(self.cfg(POLY_PORT="auto"), "POLY_PORT"),
                         "auto")
        self.assertEqual(self.mod.port_of(self.cfg(POLY_PORT="8081"), "POLY_PORT"),
                         8081)
        self.assertEqual(self.mod.port_of(self.cfg(TUNNEL_PORT="19000"), "TUNNEL_PORT"),
                         19000)

        sess = self.mod.Session(self.cfg(POLY_PORT="8081"))
        sess.identity = Path("/tmp/key")
        free = subprocess.CompletedProcess(["colab", "ssh"], 0, "free\n", "")
        busy = subprocess.CompletedProcess(["colab", "ssh"], 0, "busy\n", "")
        with mock.patch.object(sess, "_ssh", return_value=free):
            self.assertEqual(sess.resolve_poly_port(), 8081)
        with mock.patch.object(sess, "_ssh", return_value=busy):
            with self.assertRaises(self.mod.ColabctlError) as ctx:
                sess.resolve_poly_port()
        self.assertEqual(ctx.exception.error_code, "PORT_BUSY")
        self.assertIn("POLY_PORT 8081 is busy inside the VM", ctx.exception.detail)

    def test_run_cancels_subprocess_and_raises_operation_cancelled(self):
        token = self.mod.CancelToken("op-cancel-subproc")
        timer = threading.Timer(0.1, lambda: token.request_cancel("stop_priority"))
        timer.daemon = True
        timer.start()
        started = time.time()
        try:
            with self.assertRaises(self.mod.OperationCancelled) as ctx:
                self.mod.run([sys.executable, "-c", "import time; time.sleep(10)"],
                             cancel=token)
        finally:
            timer.join(timeout=1.0)
        self.assertEqual(ctx.exception.reason, "stop_priority")
        self.assertLess(time.time() - started, 4.0)

    def test_status_includes_operation_progress_step(self):
        cfg = self.cfg()
        opid = "op-status-0001"
        journal = self.mod.EventJournal()
        journal.append(opid, phase="started", message="start operation started")
        journal.append(opid, phase="provisioning",
                       message="creating session 'qwen4-t4'")
        self.mod.write_status_state("STARTING", opid, "START_REQUESTED")
        probes = {
            "session": {"name": "qwen4-t4", "live": False},
            "tunnel": {"up": False, "pid": None},
            "engine": None, "assignments": None,
            **_balance_value(float("4.0")),
        }
        doc = self.mod.build_status_document(cfg, probes)
        self.assertEqual(doc["state"], "STARTING")
        self.assertEqual(doc["operation"]["phase"], "provisioning")
        self.assertEqual(doc["operation"]["message"], "creating session 'qwen4-t4'")
        self.assertIsNotNone(doc["operation"]["elapsed_seconds"])
        plain = self.mod.format_status_plain(doc)
        self.assertIn("Operation step: provisioning: creating session 'qwen4-t4'", plain)
        self.assertIn("elapsed", plain)

    def test_session_reports_health_progress_events(self):
        sess = self.mod.Session(self.cfg())
        sess.poly_port = 8081
        events = []
        sess.report = lambda phase, message: events.append((phase, message))
        probing = subprocess.CompletedProcess(["colab", "ssh"], 0, "503", "")
        ok = subprocess.CompletedProcess(["colab", "ssh"], 0, "200", "")
        with mock.patch.object(sess, "_ssh", side_effect=[probing, ok]), \
                mock.patch.object(self.mod.time, "sleep"):
            self.assertTrue(sess.wait_health(2700))
        self.assertEqual(events[0][0], "health")
        self.assertIn("waiting for engine health", events[0][1])
        self.assertIn("timeout 45m", events[0][1])
        self.assertIn("cold start", events[0][1])
        self.assertIn("ETA ~5-8 min", events[0][1])
        paid = self.mod.bootstrap_start_message(self.cfg(TIER="pro"))
        self.assertIn("ETA ~5-8 min", paid)
        self.assertIn("paid cold start", paid)
        free = self.mod.bootstrap_start_message(self.cfg(TIER="free"))
        self.assertIn("ETA ~4-6 min", free)
        self.assertIn("Free-shaped cold start", free)

    def test_wall_cap_aborts_cold_start_with_forced_cleanup(self):
        sess = self.mod.Session(self.cfg(IDLE_MIN="0", MAX_SESSION_MIN="1"))
        sess.poly_port = 8081
        sess.enforce_wall_cap = True
        state = self.root / "state"
        state.mkdir(exist_ok=True)
        (state / "started_at").write_text(str(int(time.time()) - 120),
                                          encoding="utf-8")
        with self.assertRaises(self.mod.ColabctlError) as ctx:
            sess.wait_health(2700)
        self.assertEqual(ctx.exception.error_code, "WALL_CAP")
        self.assertIn("wall cap reached during startup", ctx.exception.detail)

        mod = self.mod

        class FakeSession:
            def __init__(self, cfg, cancel=None):
                self.name = "qwen4-t4"
                self.profile = {}
                self.tunnel_port = 18081
                self.provisioned_here = True
                self.reused_existing = False
                self.cancel = cancel

            def preflight(self):
                pass

            def provision(self):
                pass

            def bootstrap(self):
                raise mod.ColabctlError(
                    "WALL_CAP", "MAX_SESSION_MIN (1 min) wall cap reached during startup")

            def checkpoint(self):
                pass

        auth_ok = {"status": "authenticated", "code": "AUTH_OK",
                   "checked": True, "message": "ok"}
        teardown_payload = {
            "stop_requested": True, "assignment_count": 0,
            "remaining_sessions": [], "verified": True, "error": None,
            "schema_version": 1, "command": "down",
            "operation_id": "op-wall-cap-0001", "code": "OK",
            "message": "STOP CONFIRMED", "error_info": None,
        }
        cfg_no_cleanup = self.cfg(CLEANUP_ON_FAILURE="false")
        worker = self.mod.LifecycleWorker()
        token = self.mod.CancelToken("op-wall-cap-0001")
        ctx = self.mod.OperationContext(worker, "op-wall-cap-0001", token)
        with mock.patch.object(self.mod, "auth_probe", return_value=auth_ok), \
                mock.patch.object(self.mod, "budget_gate"), \
                mock.patch.object(self.mod, "cu_balance", return_value=5.0), \
                mock.patch.object(self.mod, "spawn_startup_watchdog", return_value=777), \
                mock.patch.object(self.mod, "Session", FakeSession), \
                mock.patch.object(self.mod, "_cmd_down",
                                  return_value=(teardown_payload, 0)) as down:
            result = self.mod.execute_start_operation(
                cfg_no_cleanup, {"action": "start"}, ctx)
        self.assertEqual(result["error_code"], "WALL_CAP")
        self.assertTrue(result["data"]["verified"])
        self.assertFalse(result["data"]["billing_may_be_active"])
        self.assertIn("verified teardown completed", result["message"])
        down.assert_called_once()

    def test_poly_ref_validation_remote_env_and_bootstrap_pin(self):
        example = self.mod.parse_env(REPO / "colab.env.example")
        self.assertEqual(example["POLY_REF"], "latest-release")
        cfg = self.cfg(POLY_REF="v0.2.20-poly.15")
        env_text = self.mod.build_remote_env(
            cfg, {"family": "qwen4", "model": "UD-Q2_K_XL",
                  "context": "65536", "tier": "pro"}, 8081)
        self.assertIn("POLY_REF=v0.2.20-poly.15\n", env_text)
        self.assertEqual(
            self.mod.build_remote_env(
                self.cfg(), {"family": "qwen4", "model": "UD-Q2_K_XL",
                             "context": "65536", "tier": "pro"}, 8081),
            env_text.replace("POLY_REF=v0.2.20-poly.15",
                             "POLY_REF=latest-release"))

        for bad in ("-evil", "bad ref", "a..b", "bad;cmd", "x" * 129):
            with self.subTest(bad=bad):
                sess = self.mod.Session(self.cfg(POLY_REF=bad))
                with mock.patch.object(self.mod, "have", return_value=True), \
                        mock.patch.object(self.mod, "port_free", return_value=True), \
                        mock.patch.object(self.mod, "tunnel_pid", return_value=None):
                    with self.assertRaises(self.mod.ColabctlError) as ctx:
                        sess.preflight()
                self.assertEqual(ctx.exception.error_code, "CONFIG_INVALID")
                self.assertIn("POLY_REF", ctx.exception.detail)
        for good in ("latest-release", "v0.2.20-poly.15", "main"):
            self.assertEqual(self.mod.cfg_poly_ref(self.cfg(POLY_REF=good)),
                             good)

        bootstrap = REPO / "remote" / "bootstrap.sh"
        syntax = subprocess.run(["sh", "-n", str(bootstrap)],
                                capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        source = bootstrap.read_text(encoding="utf-8")
        self.assertIn('--branch "$USE_REF"', source)
        self.assertIn("$base/releases/latest", source)
        self.assertIn('POLY_REF="${POLY_REF:-latest-release}"', source)
        self.assertIn("engine-poly/BUILD.json", source)
        start = source.index("resolve_poly_ref() {")
        end = source.index("\n}\n", start) + 3
        func = source[start:end]
        bindir = self.root / "fakebin"
        bindir.mkdir()
        fake_curl = bindir / "curl"
        fake_curl.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' "
            "'https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.15'\n",
            encoding="utf-8")
        fake_curl.chmod(0o755)
        env = dict(os.environ, PATH=f"{bindir}:{os.environ.get('PATH', '')}",
                   POLY_REPO="https://github.com/simplexai-labs/PolyStrata",
                   POLY_REF="latest-release")
        resolved = subprocess.run(
            ["sh", "-c", func + "\nresolve_poly_ref\n"],
            env=env, capture_output=True, text=True)
        self.assertEqual(resolved.returncode, 0, resolved.stderr)
        self.assertEqual(resolved.stdout.strip(), "v0.2.20-poly.15")
        explicit = subprocess.run(
            ["sh", "-c", func + "\nresolve_poly_ref\n"],
            env=dict(env, POLY_REF="main"),
            capture_output=True, text=True)
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertEqual(explicit.stdout.strip(), "main")
        failed = subprocess.run(
            ["sh", "-c", func + "\nresolve_poly_ref\n"],
            env=dict(env, POLY_REPO="https://example.invalid/PolyStrata"),
            capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)

    def test_preflight_enforces_new_config_bounds_and_safe_paths(self):
        cases = (
            ({"IDLE_MIN": "600", "MAX_SESSION_MIN": "300"},
             "IDLE_MIN (600) must not exceed MAX_SESSION_MIN (300)"),
            ({"WATCH_POLL": "1"}, "WATCH_POLL must be 5-600, got 1"),
            ({"HEALTH_TIMEOUT": "30"}, "HEALTH_TIMEOUT must be 120-7200, got 30"),
            ({"PRO_MIN_RAM_GB": "1"}, "PRO_MIN_RAM_GB must be 4-1024, got 1"),
            ({"UNREACHABLE_STOP_MIN": "0"},
             "UNREACHABLE_STOP_MIN must be 1-1440, got 0"),
            ({"POLY_CONTEXT": "512"}, "POLY_CONTEXT must be 1024-1048576, got 512"),
            ({"TUNNEL_PORT": "80"}, "TUNNEL_PORT must be 1024-65535, got 80"),
            ({"COLAB_PROJECT": "/"}, "COLAB_PROJECT must be a safe absolute path"),
            ({"POLY_DATA": "/content/../etc"},
             "POLY_DATA must be a safe absolute path"),
        )
        for updates, expected in cases:
            with self.subTest(expected=expected):
                sess = self.mod.Session(self.cfg(**updates))
                with mock.patch.object(self.mod, "have", return_value=True), \
                        mock.patch.object(self.mod, "port_free", return_value=True), \
                        mock.patch.object(self.mod, "tunnel_pid", return_value=None):
                    with self.assertRaises(self.mod.ColabctlError) as ctx:
                        sess.preflight()
                self.assertEqual(ctx.exception.error_code, "CONFIG_INVALID")
                self.assertIn(expected, ctx.exception.detail)

    def test_runtime_measure_retries_and_die_carries_stable_code(self):
        cfg = self.cfg()
        sess = self.mod.Session(cfg)
        sess.identity = Path("/tmp/key")
        failed = subprocess.CompletedProcess(
            ["colab", "ssh"], 1, "", "Connection refused")
        ok = subprocess.CompletedProcess(
            ["colab", "ssh"], 0, "12\nTesla T4, 15360 MiB\n", "")
        with mock.patch.object(self.mod, "ssh",
                               side_effect=[failed, ok]) as ssh_mock, \
                mock.patch.object(self.mod, "RUNTIME_READY_TIMEOUT", 0.5), \
                mock.patch.object(self.mod, "RUNTIME_PROBE_INTERVAL", 0.01):
            ram, gpu = sess.measure()
        self.assertEqual((ram, gpu), (12, "Tesla T4, 15360 MiB"))
        self.assertEqual(ssh_mock.call_count, 2)
        with mock.patch.object(self.mod, "ssh", return_value=failed), \
                mock.patch.object(self.mod, "RUNTIME_READY_TIMEOUT", 0.0), \
                mock.patch.object(self.mod, "RUNTIME_PROBE_INTERVAL", 0.01):
            with self.assertRaises(self.mod.ColabctlError) as ctx:
                sess.measure()
        self.assertEqual(ctx.exception.error_code, "RUNTIME_NOT_READY")
        self.assertEqual(ctx.exception.exit_code, 1)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(self.mod.ColabctlError) as ctx:
                self.mod.die("could not read RAM from the runtime")
        self.assertEqual(ctx.exception.error_code, "RUNTIME_NOT_READY")
        self.assertEqual(ctx.exception.exit_code, 1)
        self.assertIn("could not read RAM", err.getvalue())
        # Fresh hosts have no default ~/.ssh/id_ed25519: every colab ssh call
        # must pass the dedicated --identity explicitly.
        ok = subprocess.CompletedProcess(["colab", "ssh"], 0, "", "")
        with mock.patch.object(self.mod, "run", return_value=ok) as run_mock:
            self.mod.ssh("qwen4-t4", "true", identity="/tmp/custom_key")
        args = run_mock.call_args.args[0]
        self.assertEqual(args[:2], ["colab", "ssh"])
        self.assertIn("--identity", args)
        self.assertEqual(args[args.index("--identity") + 1], "/tmp/custom_key")
        with mock.patch.object(self.mod, "run"):
            with self.assertRaises(self.mod.ColabctlError) as ctx:
                self.mod.ssh("qwen4-t4", "true")
        self.assertEqual(ctx.exception.error_code, "CONFIG_INVALID")


class BenchCommandTests(BaseCase):
    @classmethod
    def setUpClass(cls):
        tests_dir = str(REPO / "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        import fakes  # noqa: F401
        import tui  # noqa: F401
        cls.fakes = fakes
        cls.tui = tui

    def _cfg(self, port, **updates):
        cfg = self.cfg(TUNNEL_PORT=str(port), **updates)
        return cfg

    def test_bench_human_and_json_contract_with_loopback_server(self):
        server = self.fakes.FakeChatServer(
            mode="ok", chunks=["small ", "reply"],
            usage_completion_tokens=8, delay=0.01)
        try:
            cfg = self._cfg(server.port, TIER="pro",
                            POLY_MODEL="UD-Q2_K_XL")
            out = io.StringIO()
            with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                    contextlib.redirect_stdout(out):
                code = self.mod.main(["bench"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("endpoint     http://127.0.0.1:",
                          text)
            self.assertIn("vm/engine    reachable (HTTP 200", text)
            self.assertIn("engine       state=idle", text)
            self.assertIn("ctx=65536", text)
            self.assertIn("model        UD-Q2_K_XL", text)
            self.assertIn("TTFT", text)
            self.assertIn("decode", text)
            self.assertIn("tok/s", text)
            self.assertIn("8 tokens", text)
            self.assertIn("summary      median TTFT", text)
            lines = [item["line"] for item in server.requests]
            self.assertEqual(lines[0], "GET /health HTTP/1.1")
            self.assertEqual(lines[1], "GET /metrics HTTP/1.1")
            self.assertEqual(lines[2], "POST /v1/chat/completions HTTP/1.1")
            body = json.loads(server.requests[2]["body"].decode("utf-8"))
            self.assertEqual(body["model"], "UD-Q2_K_XL")
            self.assertEqual(body["max_tokens"], 96)
            self.assertTrue(body["stream"])

            out = io.StringIO()
            with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                    contextlib.redirect_stdout(out):
                code = self.mod.main([
                    "bench", "--json", "--runs", "2",
                    "--max-tokens", "32", "--timeout", "30",
                ])
            self.assertEqual(code, 0)
            doc = json.loads(out.getvalue())
            self.assertEqual(doc["schema_version"], 1)
            self.assertEqual(doc["command"], "bench")
            self.assertTrue(doc["ok"])
            self.assertEqual(doc["model"], "UD-Q2_K_XL")
            self.assertEqual(doc["requested"],
                             {"runs": 2, "max_tokens": 32,
                              "timeout_seconds": 30.0})
            self.assertTrue(doc["probes"]["health"]["ok"])
            self.assertTrue(doc["probes"]["metrics"]["ok"])
            self.assertEqual(doc["engine"]["engine_state"], "idle")
            self.assertEqual(len(doc["runs"]), 2)
            self.assertEqual(doc["summary"]["ok_runs"], 2)
            self.assertEqual(doc["summary"]["median_completion_tokens"], 8)
            self.assertEqual(
                sum(1 for item in server.requests
                    if item["line"].startswith("POST ")), 3)
        finally:
            server.stop()

    def test_bench_failure_exit_json_and_human(self):
        server = self.fakes.FakeChatServer(mode="ok", health_status=503)
        try:
            cfg = self._cfg(server.port)
            out = io.StringIO()
            with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                    contextlib.redirect_stdout(out):
                code = self.mod.main(["bench", "--json"])
            self.assertEqual(code, 1)
            doc = json.loads(out.getvalue())
            self.assertFalse(doc["ok"])
            self.assertIn("health check failed: HTTP 503", doc["error"])
            self.assertEqual(doc["runs"], [])
            self.assertFalse(any(item["line"].startswith("POST ")
                                 for item in server.requests))

            out = io.StringIO()
            with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                    contextlib.redirect_stdout(out):
                code = self.mod.main(["bench"])
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertIn("vm/engine    unreachable (HTTP 503)", text)
            self.assertIn("error        health check failed: HTTP 503", text)
        finally:
            server.stop()

    def test_bench_validation_and_model_state_fallback(self):
        cfg = self._cfg(18081, TIER="free",
                        FREE_MODEL="UD-Q2_K_XL", POLY_MODEL="UD-Q3_K_XL")
        self.assertEqual(self.mod._bench_model_id(cfg), "UD-Q2_K_XL")
        state = self.root / "state"
        state.mkdir(parents=True, exist_ok=True)
        (state / "profile").write_text(
            json.dumps({"family": "inkling", "model": "IQ3_S"}),
            encoding="utf-8")
        self.assertEqual(self.mod._bench_model_id(cfg), "IQ3_S")
        for argv in (["bench", "--runs", "0"],
                     ["bench", "--runs", "6"],
                     ["bench", "--max-tokens", "7"],
                     ["bench", "--max-tokens", "513"],
                     ["bench", "--timeout", "4"],
                     ["bench", "--timeout", "601"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), \
                    self.assertRaises(self.mod.ColabctlError):
                self.mod.main(argv)
            self.assertTrue(err.getvalue().strip())


class PidVerificationTests(BaseCase):
    def test_malformed_pids_fail_closed(self):
        for pid in (None, "", "abc", "12;rm", -5, 0, 1, True, 2 ** 40, "1.5"):
            self.assertFalse(self.mod.pid_alive(pid, "colabctl"), repr(pid))

    def _fake_proc(self, pid, stat, cmdline):
        pdir = self.root / "proc" / str(pid)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "stat").write_text(stat, encoding="utf-8")
        (pdir / "cmdline").write_bytes(cmdline)

    def test_linux_identity_zombie_pid_reuse_and_errors(self):
        self._fake_proc(12345, "12345 (python3) S 1 1 1", b"/usr/bin/python3\x00/opt/app/colabctl\x00watch\x00")
        with mock.patch.object(self.mod, "PROC_ROOT", self.root / "proc"), \
                mock.patch.object(self.mod.os, "kill", return_value=None):
            self.assertTrue(self.mod.pid_alive(12345, "colabctl"))
            # substring-only names must not match a recycled process
            self.assertFalse(self.mod.pid_alive(12345, "colab"))
            self.assertFalse(self.mod.pid_alive(12345, "watch"))
        # PID reuse: same pid now runs another script
        self._fake_proc(12345, "12345 (python3) S 1 1 1", b"/usr/bin/python3\x00/tmp/my-colabctl-helper\x00")
        with mock.patch.object(self.mod, "PROC_ROOT", self.root / "proc"), \
                mock.patch.object(self.mod.os, "kill", return_value=None):
            self.assertFalse(self.mod.pid_alive(12345, "colabctl"))
        # Zombie
        self._fake_proc(12345, "12345 (python3) Z 1 1 1", b"/usr/bin/python3\x00/opt/app/colabctl\x00")
        with mock.patch.object(self.mod, "PROC_ROOT", self.root / "proc"), \
                mock.patch.object(self.mod.os, "kill", return_value=None):
            self.assertFalse(self.mod.pid_alive(12345, "colabctl"))
        # Missing/unreadable proc entries fail closed
        with mock.patch.object(self.mod, "PROC_ROOT", self.root / "proc"), \
                mock.patch.object(self.mod.os, "kill", return_value=None):
            self.assertFalse(self.mod.pid_alive(99999, "colabctl"))

    def test_macos_ps_matcher_fails_closed(self):
        ok = subprocess.CompletedProcess([], 0, "/usr/bin/our-script --flag\n", "")
        with mock.patch.object(self.mod.sys, "platform", "darwin"), \
                mock.patch.object(self.mod.os, "kill", return_value=None), \
                mock.patch.object(self.mod.subprocess, "run", return_value=ok) as run:
            self.assertTrue(self.mod.pid_alive(1234, "our-script"))
            self.assertFalse(self.mod.pid_alive(1234, "our"))
            args, kwargs = run.call_args
            self.assertEqual(args[0][0], "ps")
            self.assertIn("-ww", args[0])
            self.assertIn("command=", args[0])
            self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        bad_cases = [
            subprocess.CompletedProcess([], 1, "", "error"),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "[our-script] <defunct>\n", ""),
            subprocess.CompletedProcess([], 0, '"unterminated\n', ""),
        ]
        for proc in bad_cases:
            with mock.patch.object(self.mod.sys, "platform", "darwin"), \
                    mock.patch.object(self.mod.os, "kill", return_value=None), \
                    mock.patch.object(self.mod.subprocess, "run", return_value=proc):
                self.assertFalse(self.mod.pid_alive(1234, "our-script"))
        with mock.patch.object(self.mod.sys, "platform", "darwin"), \
                mock.patch.object(self.mod.os, "kill", return_value=None), \
                mock.patch.object(self.mod.subprocess, "run",
                                  side_effect=subprocess.TimeoutExpired("ps", 1)):
            self.assertFalse(self.mod.pid_alive(1234, "our-script"))


class JournalAndContractsTests(BaseCase):
    def test_journal_rotation_truncated_tail_redaction_and_permissions(self):
        state = self.root / "state"
        journal = self.mod.EventJournal(max_bytes=300, keep_rotated=2)
        secret = _s("hf_", "a" * 24)
        key = _s("/ho", "me/alice/key")
        for i in range(12):
            journal.append("op-journal-0001", f"phase{i}",
                           message=f"event {i} {secret} {key}",
                           data={"reason": f"https://x?token={secret}",
                                 "source": "test"})
        files = sorted((state / "lifecycle").glob("journal.jsonl*"))
        self.assertLessEqual(len(files), 1 + 2)
        for path in files:
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        ldir = state / "lifecycle"
        self.assertEqual(ldir.stat().st_mode & 0o777, 0o700)
        # malformed/truncated tail ignored safely
        with (ldir / "journal.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"seq": 999, "operation_id": "op-journal-0001"')
        events = journal.read_events(operation_id="op-journal-0001")
        self.assertTrue(events)
        seqs = [int(e["seq"]) for e in events]
        self.assertEqual(seqs, sorted(seqs))
        text = json.dumps(events)
        self.assertNotIn(secret, text)
        self.assertNotIn(key, text)
        for ev in events:
            self.assertEqual(ev["schema_version"], 1)
            self.assertEqual(ev["operation_id"], "op-journal-0001")
        after = journal.read_events(operation_id="op-journal-0001",
                                    after_seq=seqs[-2])
        self.assertEqual([e["seq"] for e in after], [seqs[-1]])

    def test_request_queue_permissions_priority_validation_and_expiry(self):
        self.mod.ensure_lifecycle_dirs()
        rdir = self.mod.lifecycle_requests_dir()
        cdir = self.mod.lifecycle_cancels_dir()
        self.assertEqual(rdir.stat().st_mode & 0o777, 0o700)
        self.assertEqual(cdir.stat().st_mode & 0o777, 0o700)
        start_id = self.mod.new_operation_id("start")
        stop_id = self.mod.new_operation_id("stop")
        old = time.time() - 700
        for action, opid, created in (("start", start_id, old + 2),
                                      ("stop", stop_id, old + 1)):
            payload = self.mod._request_payload(action, {"all": False}, opid, "test")
            payload["created_at"] = created
            path = rdir / f"req-{int(created * 1e6):020d}-{opid}.json"
            self.mod.atomic_write_json(path, payload)
            os.utime(path, (old, old))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        # invalid op id and invalid filename are ignored, never acted on
        bad = rdir / "req-bad.json"
        bad.write_text(json.dumps({"schema_version": 1, "operation_id": "bad",
                                   "action": "start", "created_at": 1}),
                       encoding="utf-8")
        os.utime(bad, (old, old))
        cancel = self.mod.enqueue_cancel(start_id, "test")
        self.assertEqual(cancel.stat().st_mode & 0o777, 0o600)
        os.utime(cancel, (old, old))
        pending = [p for p in self.mod.list_pending_requests() if not p.get("_invalid")]
        self.assertEqual(pending[0]["action"], "stop")  # Stop priority
        self.assertEqual(pending[1]["operation_id"], start_id)
        journal = self.mod.EventJournal()
        expired = self.mod.sweep_stale_lifecycle_files(journal=journal, now=time.time())
        ids = {item["operation_id"] for item in expired}
        self.assertIn(start_id, ids)
        self.assertIn(stop_id, ids)
        self.assertFalse(any(p["operation_id"] == "bad"
                             for p in self.mod.list_pending_requests()
                             if not p.get("_invalid")))
        self.assertTrue(bad.exists())  # invalid operation id left untouched/ignored
        terminal = [e for e in journal.read_events(operation_id=start_id)
                    if e.get("terminal")]
        self.assertTrue(terminal)
        self.assertEqual(terminal[0]["exit_code"], 124)
        self.assertEqual(terminal[0]["error"]["code"], "OPERATION_TIMEOUT")

    def test_cost_json_preserves_records_current_additively(self):
        ledger = self.root / "ledger.jsonl"
        rec = {"v": 1, "date": "2026-12-15", "session": "qwen4-t4",
               "gpu": "T4", "family": "qwen4", "model": "UD-Q2_K_XL",
               "hours": 1.0, "accounting": "cu", "cu_used": 2.5,
               "rate_cu_hr": 2.5}
        ledger.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        state = self.root / "state"
        state.mkdir()
        (state / "started_at").write_text(str(int(time.time()) - 3600), encoding="utf-8")
        (state / "balance_at_start").write_text("10.0", encoding="utf-8")
        cfg = self.cfg(TIER="pro", CU_BUDGET_SOFT=5, CU_BUDGET_HARD=10)
        out = io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "cu_balance", return_value=8.0), \
                contextlib.redirect_stdout(out):
            code = self.mod.main(["cost", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["records"], [rec])
        self.assertIn("current", payload)
        self.assertIn("started_at", payload["current"])
        self.assertIn("hours", payload["current"])
        self.assertIn("balance", payload["current"])
        for key in ("budget", "accrued_cu", "estimated_cu", "soft_total",
                    "hard_total", "effective_caps", "next_action"):
            self.assertIn(key, payload)
        self.assertEqual(payload["accrued_cu"], 2.0)
        self.assertEqual(payload["soft_total"], 5)
        self.assertEqual(payload["hard_total"], 10)
        # Per-session budget: only current-session accrual counts; historical
        # ledger spend is reported separately and does not limit this session.
        self.assertEqual(payload["budget"]["spent"], 2.0)
        self.assertEqual(payload["budget"]["session_spent"], 2.0)
        self.assertEqual(payload["budget"]["scope"], "session")
        self.assertEqual(payload["budget_scope"], "session")
        self.assertEqual(payload["budget"]["ledger_cu"], 2.5)
        self.assertEqual(payload["budget"]["current_session_cu"], 2.0)
        self.assertEqual(payload["budget"]["remaining_soft"], 3.0)
        self.assertEqual(payload["budget"]["remaining_hard"], 8.0)
        self.assertEqual(payload["effective_caps"]["source"],
                         "local_session_stop_threshold")
        self.assertIn("per-session", payload["budget"]["note"])
        self.assertEqual(payload["next_action"]["code"], "monitor")

        free_cfg = self.cfg(TIER="free")
        out2 = io.StringIO()
        with mock.patch.object(self.mod, "load_cfg", return_value=free_cfg), \
                mock.patch.object(self.mod, "cu_balance", return_value=8.0), \
                contextlib.redirect_stdout(out2):
            self.mod.main(["cost", "--json"])
        free_payload = json.loads(out2.getvalue())
        self.assertEqual(free_payload["effective_caps"]["metering"],
                         "account_dependent")
        self.assertIn("CU metering depends", free_payload["next_action"]["text"])
        self.assertIn("Google Colab may stop", free_payload["next_action"]["text"])
        self.assertEqual(free_payload["plan"]["metering"], "account_dependent")
        # Free-shaped has no local CU soft/hard limits or limits fields.
        self.assertIsNone(free_payload["budget"]["soft"])
        self.assertIsNone(free_payload["budget"]["hard"])
        self.assertIsNone(free_payload["budget"]["remaining_soft"])
        self.assertIsNone(free_payload["budget"]["remaining_hard"])
        self.assertEqual(free_payload["budget"]["scope"],
                         "account_dependent")
        self.assertEqual(free_payload["budget"]["state"],
                         "account_dependent")
        self.assertEqual(free_payload["budget_scope"], "account_dependent")
        self.assertIsNone(free_payload["soft_total"])
        self.assertIsNone(free_payload["hard_total"])
        self.assertIn("Google Colab may stop",
                      free_payload["budget"]["warning"])
        self.assertIn("records", free_payload)
        self.assertIn("current", free_payload)

    def test_budget_is_per_session_not_ledger_cumulative(self):
        ledger = self.root / "ledger.jsonl"
        ledger.write_text(json.dumps({
            "v": 1, "date": "2026-12-15", "session": "qwen4-t4",
            "gpu": "T4", "family": "qwen4", "model": "UD-Q2_K_XL",
            "hours": 10.0, "accounting": "cu", "cu_used": 99.0,
            "rate_cu_hr": 9.9,
        }) + "\n", encoding="utf-8")
        cfg = self.cfg(TIER="pro", CU_BUDGET_SOFT=5, CU_BUDGET_HARD=10)
        with mock.patch.object(self.mod, "reconcile_pending_settlements"):
            # No current session: historical ledger spend does not count and
            # does not block a new start.
            self.assertEqual(self.mod.budget_total(cfg), (0.0, 5, 10))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.mod.budget_gate(cfg)
            self.assertEqual(err.getvalue(), "")

            # Current session accrual is the only budget spend.
            state = self.root / "state"
            state.mkdir(exist_ok=True)
            (state / "started_at").write_text(
                str(int(time.time()) - 3600), encoding="utf-8")
            (state / "balance_at_start").write_text("10", encoding="utf-8")
            with mock.patch.object(self.mod, "cu_balance", return_value=7.5):
                spent, soft, hard = self.mod.budget_total(cfg)
                self.assertEqual((spent, soft, hard), (2.5, 5, 10))
                # Soft is warning-only; hard stops the current session.
                with self.assertRaises(self.mod.ColabctlError) as ctx:
                    self.mod.budget_gate(self.cfg(
                        TIER="pro", CU_BUDGET_SOFT=2, CU_BUDGET_HARD=2))
                self.assertEqual(ctx.exception.error_code, "BUDGET_REACHED")
                self.assertIn("session hard budget reached",
                              ctx.exception.detail)
                self.assertNotIn("99", ctx.exception.detail)

                # Free-shaped profile has no local CU soft/hard limits at all,
                # even when the running session exceeds configured thresholds.
                free_cfg = self.cfg(
                    TIER="free", CU_BUDGET_SOFT=1, CU_BUDGET_HARD=1)
                self.assertEqual(self.mod.budget_total(free_cfg),
                                 (2.5, None, None))
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.mod.budget_gate(free_cfg)
                self.assertEqual(err.getvalue(), "")

    def test_logs_retries_http_429_and_serializes_ssh_lock(self):
        cfg = self.cfg()
        busy = subprocess.CompletedProcess(
            ["colab", "ssh"], 1, "",
            "HTTP 429: another colab ssh is connected to this runtime")
        ok = subprocess.CompletedProcess(
            ["colab", "ssh"], 0, "bootstrap log tail\n", "")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(self.mod, "run",
                               side_effect=[busy, ok]) as run_mock, \
                mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "tunnel_down"), \
                mock.patch.object(self.mod, "ssh_identity",
                                  return_value=Path("/tmp/key")), \
                mock.patch.object(self.mod.time, "sleep") as sleep_mock, \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = self.mod.main(["logs"])
        self.assertEqual(code, 0)
        self.assertEqual(run_mock.call_count, 2)
        sleep_mock.assert_called_once()
        self.assertIn("bootstrap log tail", out.getvalue())
        self.assertIn("HTTP 429", out.getvalue() + err.getvalue())
        lock_path = self.root / "state" / "colab-ssh.lock"
        self.assertTrue(lock_path.exists())
        self.assertEqual(lock_path.stat().st_mode & 0o777, 0o600)

    def test_logs_detect_oom_and_print_recovery_guidance(self):
        cfg = self.cfg()
        ok = subprocess.CompletedProcess(
            ["colab", "ssh"], 0,
            "--- engine\nCUDA out of memory\nKilled\n", "")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(self.mod, "run", return_value=ok), \
                mock.patch.object(self.mod, "load_cfg", return_value=cfg), \
                mock.patch.object(self.mod, "tunnel_down"), \
                mock.patch.object(self.mod, "ssh_identity",
                                  return_value=Path("/tmp/key")), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = self.mod.main(["logs"])
        self.assertEqual(code, 0)
        self.assertIn("CUDA out of memory", out.getvalue())
        guidance = err.getvalue()
        self.assertIn("out-of-memory (OOM)", guidance)
        self.assertIn("colabctl down", guidance)
        self.assertIn("colabctl down --all", guidance)
        self.assertIn("7 Settings", guidance)
        self.assertIn("lower the context", guidance)
        self.assertIn("fresh VM", guidance)
        self.assertTrue(self.mod.oom_log_detected("std::bad_alloc"))
        self.assertTrue(self.mod.oom_log_detected("exit code 137"))
        self.assertFalse(self.mod.oom_log_detected("bootstrap done"))

    def test_new_stop_operation_overrides_old_teardown_marker_in_status(self):
        cfg = self.cfg()
        state = self.root / "state"
        state.mkdir()
        self.mod.atomic_write_json(state / "teardown_unverified", {
            "state": "TEARDOWN_UNVERIFIED", "at": 1000,
            "error": "1 active assignment(s) remain",
        })
        self.mod.write_status_state("STOPPING", "op-stop-retry-001",
                                    "STOP_REQUESTED")
        probes = {
            "session": {"name": "qwen4-t4", "live": False},
            "tunnel": {"up": False, "pid": None},
            "engine": None, "balance": None, "assignments": 1,
        }
        doc = self.mod.build_status_document(cfg, probes)
        self.assertEqual(doc["state"], "STOPPING")
        self.assertEqual(doc["reason"], "STOP_REQUESTED")
        # Once the retry ends with ERROR, the marker state is authoritative.
        self.mod.write_status_state("ERROR", "op-stop-retry-001",
                                    "TEARDOWN_UNVERIFIED",
                                    error_code="TEARDOWN_UNVERIFIED")
        doc = self.mod.build_status_document(cfg, probes)
        self.assertEqual(doc["state"], "ERROR")
        self.assertEqual(doc["reason"], "TEARDOWN_UNVERIFIED")

    def test_stop_timeout_records_uncertain_and_preserves_state(self):
        state = self.root / "state"
        state.mkdir()
        now = int(time.time())
        for name, value in {
            "started_at": str(now - 60),
            "balance_at_start": "10.0",
            "profile": json.dumps({"family": "qwen4", "model": "UD-Q2_K_XL",
                                   "context": "65536", "tier": "pro"}),
            "ports": json.dumps({"poly": 8081, "tunnel": 18081}),
            "gpu": "Tesla T4, 15360 MiB",
        }.items():
            (state / name).write_text(value, encoding="utf-8")

        def fake_colab(args, check=True, timeout=None):
            args = list(args)
            if args[0] == "sessions":
                return subprocess.CompletedProcess(
                    args, 0,
                    "[colab-gpu] ep-1 | Hardware: T4 | Shape: Standard | Variant: GPU\n",
                    "")
            if args[0] == "usage":
                out = (_s("Current ", "balance: ", "5.00", " compute units\n")
                       + _s("Active ", "assignments: ", "1") + "\n")
                return subprocess.CompletedProcess(args, 0, out, "")
            if args[0] == "stop":
                return subprocess.CompletedProcess(args, 124, "", "timed out")
            raise AssertionError(args)

        events = []
        self.mod.colab = fake_colab
        with mock.patch.object(self.mod.time, "sleep", lambda _s: None):
            payload, code = self.mod._cmd_down(
                argparse.Namespace(all=False, operation_id="op-stop-timeout-001"),
                emit=lambda phase, message, data=None: events.append(
                    (phase, message, data or {})))
        self.assertEqual(code, 1)
        self.assertFalse(payload["verified"])
        self.assertTrue(any(phase == "uncertain" and data.get("uncertain")
                            for phase, _msg, data in events))
        marker = json.loads((state / "teardown_unverified").read_text())
        self.assertEqual(marker["state"], "TEARDOWN_UNVERIFIED")
        self.assertTrue((state / "started_at").exists())
        self.assertFalse((self.root / "ledger.jsonl").exists())

    def test_p2_9_wizard_cleanup_enabled_manual_example_stays_false(self):
        example = self.mod.parse_env(REPO / "colab.env.example")
        self.assertEqual(example["CLEANUP_ON_FAILURE"], "false")
        sw = self.mod.load_setup_wizard()
        args = argparse.Namespace(idle_min=None, max_session_min=None)
        selection = {"tier": "pro", "gpu": "T4", "high_mem": True,
                     "free": False, "soft": 5, "hard": 10}
        updates = sw.updates_for_selection(selection, self.cfg(), args)
        self.assertEqual(updates["CLEANUP_ON_FAILURE"], "true")
        env = self.root / "colab.env"
        env.write_text((REPO / "colab.env.example").read_text(encoding="utf-8"),
                       encoding="utf-8")
        sw.update_env_file(env, {"CLEANUP_ON_FAILURE": updates["CLEANUP_ON_FAILURE"]})
        self.assertEqual(
            sw.parse_env_text(env.read_text(encoding="utf-8"))[0]["CLEANUP_ON_FAILURE"],
            "true")
        # The manual example/template remains false.
        self.assertEqual(sw.parse_env_text(
            (REPO / "colab.env.example").read_text(encoding="utf-8"))[0]
            ["CLEANUP_ON_FAILURE"], "false")

    def test_config_and_auth_json_remain_versioned_and_redacted(self):
        secret = _s("hf_", "a" * 24)
        self.mod.ENV_FILE.write_text(f"TIER=free\nHF_TOKEN={secret}\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.mod.main(["config", "--json"]), 0)
        cfg_payload = json.loads(out.getvalue())
        self.assertEqual(cfg_payload["schema_version"], 1)
        self.assertNotIn(secret, out.getvalue())
        out2 = io.StringIO()
        safe_auth = {"status": "AUTH_UNKNOWN", "code": "AUTH_UNKNOWN",
                     "checked": True, "message": "safe", "probe": {}}
        sw = self.mod.load_setup_wizard()
        with mock.patch.object(sw, "probe_auth", return_value=safe_auth), \
                contextlib.redirect_stdout(out2):
            self.assertEqual(self.mod.main(["auth", "--json"]), 2)
        auth_payload = json.loads(out2.getvalue())
        self.assertEqual(auth_payload["schema_version"], 1)
        self.assertIn("foreground_verify_command", auth_payload)
        self.assertIn("probe", auth_payload)


if __name__ == "__main__":
    unittest.main()
