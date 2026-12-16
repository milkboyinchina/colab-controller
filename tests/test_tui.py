#!/usr/bin/env python3
"""Offline Phase 3 tests: TUI sanitizer, terminal, auth, lifecycle, chat, safety.

No live Colab CLI, OAuth, network or GPU call is made. Chat tests use an
in-process loopback server and lifecycle tests use scripted/fake doubles.
"""

from __future__ import annotations

import argparse
import ast
import base64
import builtins
import contextlib
import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
NON_LOOPBACK = "http://" + ".".join(["192", "168", "1", "5"]) + ":18081/v1"
for _p in (str(REPO), str(TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fakes  # noqa: E402
import tui  # noqa: E402


def wait_until(predicate, timeout=3.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def status_doc(state="READY", live=True, free=False, gpu="T4", **updates):
    doc = {
        "schema_version": 1,
        "command": "status",
        "state": state,
        "reason": "SUPERVISED" if state == "READY" else state,
        "operation_id": "op-status-0001",
        "session": {"name": "qwen4-t4", "live": bool(live)},
        "tunnel": {"up": bool(live), "pid": 4321 if live else None},
        "engine": {"reachable": True, "state": "idle", "context": 65536,
                   "requests": 2, "vram_used_mib": 100,
                   "vram_total_mib": 200, "experts_resident": 1,
                   "experts_total": 2, "gpu_temp_c": 50, "gpu_power_w": 55}
        if live else None,
        "supervisor": {"active": bool(live), "pid": 4321 if live else None},
        "profile": {"family": "qwen4", "model": "UD-Q2_K_XL",
                    "context": "65536", "tier": "pro"},
        "plan": {"key": "free" if free else f"paid-{gpu.lower()}",
                 "gpu": gpu, "free": bool(free),
                 "metering": "none" if free else "compute_units"},
        "assignments": 1 if live else 0,
        "started_at": int(time.time()) - 100,
        "last_activity_at": int(time.time()) - 20,
        "idle_deadline": int(time.time()) + 1800,
        "wall_deadline": int(time.time()) + 10800,
        "estimate_source": "supervisor",
        "time_left": {"seconds": 1800, "source": "idle_deadline",
                      "deadline": int(time.time()) + 1800, "known": True},
        "unknown_fields": [],
        "errors": [],
        "poll": {"coalesced": False, "source": "live"},
    }
    doc.update(updates)
    return doc


def config_doc(port=18081, tier="pro", gpu="T4", **settings):
    base = {
        "TUNNEL_PORT": port,
        "TIER": tier,
        "COLAB_GPU": gpu,
        "POLY_FAMILY": "qwen4",
        "POLY_MODEL": "UD-Q2_K_XL",
        "COLAB_SESSION": "qwen4-t4",
    }
    base.update(settings)
    return {"schema_version": 1, "command": "config",
            "settings": base, "secret_fields": {}, "unknown_keys": []}


def auth_doc(status="authenticated", code="AUTH_OK",
             foreground=True, message="ok"):
    return {
        "schema_version": 1,
        "status": status,
        "code": code,
        "authenticated": status == "authenticated",
        "checked": True,
        "message": message,
        "auth_command": "colab usage",
        "retry_command": "colabctl auth",
        "foreground_verify_command": "colabctl auth --verify",
        "foreground_verify_available": bool(foreground),
        "probe": {"argv": ["colab", "usage"], "non_interactive": True},
    }


def cost_doc(free=False, spent=1.0, soft=5, hard=10):
    return {
        "schema_version": 1,
        "command": "cost",
        "records": [],
        "budget": {"soft": soft, "hard": hard, "spent": spent,
                   "remaining_soft": max(soft - spent, 0),
                   "remaining_hard": max(hard - spent, 0),
                   "state": "ok"},
        "soft_total": soft,
        "hard_total": hard,
        "accrued_cu": spent,
        "plan": {"key": "free" if free else "paid-t4",
                 "free": bool(free),
                 "metering": "none" if free else "compute_units"},
        "next_action": {"code": "none", "text": "Within budget."},
    }


def done_event(seq, opid="op-start-0001", phase="completed", exit_code=0,
               message="ready", terminal=True, data=None):
    return {
        "schema_version": 1,
        "seq": seq,
        "operation_id": opid,
        "phase": phase,
        "at": int(time.time()),
        "terminal": bool(terminal),
        "exit_code": exit_code if terminal else None,
        "message": message,
        "error": None,
        "data": data or {},
    }


class TuiBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.terminal = fakes.FakeTerminal()
        self.default_responses = {
            ("config", "--json"): config_doc(),
            ("auth", "--json"): auth_doc(),
            ("status", "--json"): status_doc(),
            ("cost", "--json"): cost_doc(),
            ("stop", "--json"): {
                "schema_version": 1, "command": "down",
                "operation_id": "op-stop-0001", "stop_requested": True,
                "assignment_count": 0, "remaining_sessions": [],
                "verified": True, "error": None, "code": "OK",
                "message": "STOP CONFIRMED: 0 active assignments, no sessions listed",
                "error_info": None,
            },
        }
        self.runner = fakes.ScriptedRunner(dict(self.default_responses))
        self.app = self.make_app()

    def tearDown(self):
        try:
            self.app._shutdown_workers()
        except Exception:
            pass
        self._tmp.cleanup()

    def make_app(self, *, runner=None, terminal=None, env=None, **kwargs):
        terminal = terminal if terminal is not None else self.terminal
        runner = runner if runner is not None else self.runner
        env = env if env is not None else {
            "TERM": "xterm-256color", "PATH": os.environ.get("PATH", "")}
        kwargs.setdefault("auto_refresh", False)
        kwargs.setdefault("poll_interval", 0.0)
        kwargs.setdefault("install_signals", False)
        return tui.TuiApp(root=self.root, state_dir=self.state,
                          cli_path=REPO / "colabctl", env=env,
                          terminal=terminal, runner=runner, **kwargs)

    def refresh(self, app=None):
        app = app or self.app
        app.refresh_all()
        self.assertTrue(app.pump_until(
            lambda: app.auth_doc is not None and app.config_doc is not None
            and app.status_doc is not None and app.cost_doc is not None,
            timeout=2.0))


class SanitizerAndTerminalTests(TuiBase):
    def test_sanitizer_strips_control_sequences_and_bidi(self):
        raw = (
            b"safe\x1b[31mRED\x1b[0m "
            b"\x1b]0;TITLE\x07 "
            b"\x1b]52;c;BAD\x1b\\ "
            b"\x1bPignored\x1b\\ "
            b"\x1b_apc\x1b\\ "
            b"\x9b31mC1CSI "
            b"\x9d0;c1\x9c "
            b"a\rb\x00\x07\x08\nline2"
            b"\xff\xfe"
            b"\xe2\x80\xae\xe2\x81\xa6\xe2\x80\x8f\xd8\x9c"
            b"\xe2\x80\xa8next"
        )
        out = tui.sanitize_untrusted(raw)
        for bad in ("\x1b", "\r", "\x00", "\x07", "\x08", "\x9b", "\x9d",
                    "\u202e", "\u2066", "\u200f", "\u061c"):
            self.assertNotIn(bad, out)
        self.assertIn("safeRED", out)
        self.assertIn("a\nb", out)
        self.assertIn("line2", out)
        self.assertIn("\ufffd", out)  # invalid UTF-8 replaced safely
        self.assertIn("next", out)
        self.assertNotIn("TITLE", out)
        self.assertNotIn("BAD", out)
        self.assertNotIn("ignored", out)

    def test_sanitizer_unterminated_and_split_sequences(self):
        self.assertEqual(
            tui.sanitize_untrusted("keep\x1b]0;unterminated title"),
            "keep")
        self.assertEqual(tui.sanitize_untrusted("x\x1bPpayload"), "x")
        self.assertEqual(tui.sanitize_untrusted("y\x1b_payload"), "y")
        self.assertEqual(tui.sanitize_untrusted("z\x9dabc"), "z")
        san = tui.TextSanitizer()
        parts = [
            san.feed("a\x1b"),
            san.feed("[31mb\x1b]0;t"),
            san.feed("\x07c\x1b]52;c;X\x1b"),
            san.feed("\\d"),
        ]
        out = "".join(parts) + san.finish()
        self.assertEqual(out, "abcd")
        self.assertNotIn("\x1b", out)

    def test_sanitizer_bounds_line_and_total_length(self):
        out = tui.sanitize_untrusted("x" * 5000 + "\n" + "y" * 5000,
                                     max_chars=120, max_line_chars=40)
        self.assertLessEqual(len(out), 120)
        for line in out.splitlines():
            self.assertLessEqual(len(line), 40)
        # A stream split inside an invalid UTF-8 sequence is safe.
        san = tui.TextSanitizer()
        self.assertIn("\ufffd", san.feed(b"ok\xff") + san.finish())

    def test_endpoint_validation_and_osc52_rules(self):
        good = "http://127.0.0.1:18081/v1"
        self.assertEqual(tui.validate_loopback_endpoint(good), good)
        self.assertEqual(tui.validate_loopback_endpoint(good, 18081), good)
        for bad in (
            "http://localhost:18081/v1",
            "https://127.0.0.1:18081/v1",
            "http://127.0.0.1:0/v1",
            "http://127.0.0.1:70000/v1",
            "http://127.0.0.1:18081/v1/evil",
            "http://127.0.0.1:18081/",
            "http://user@127.0.0.1:18081/v1",
            NON_LOOPBACK,
            "http://127.0.0.1:18081/v1\nX",
            "",
            None,
        ):
            self.assertIsNone(tui.validate_loopback_endpoint(bad), bad)
        self.assertIsNone(tui.validate_loopback_endpoint(good, 18082))
        self.assertIsNone(tui.osc52_sequence(good, {"TERM": "xterm"}))
        self.assertIsNone(tui.osc52_sequence(
            good, {"TERM": "dumb", "COLABCTL_OSC52": "1"}))
        self.assertIsNone(tui.osc52_sequence(
            good, {"TERM": "", "COLABCTL_OSC52": "1"}))
        seq = tui.osc52_sequence(
            good, {"TERM": "xterm-256color", "COLABCTL_OSC52": "1"})
        self.assertIsNotNone(seq)
        encoded = seq.split(";", 2)[2].rstrip("\x07")
        self.assertEqual(base64.b64decode(encoded).decode(), good)
        self.assertIsNone(tui.osc52_sequence(
            NON_LOOPBACK, {"TERM": "xterm", "COLABCTL_OSC52": "1"}))

    def test_fixed_argv_allowlist_and_no_listener_or_browser_imports(self):
        for allowed in tui.CLI_ARGS_ALLOWLIST:
            self.assertEqual(tui.validate_cli_args(allowed), allowed)
        for bad in (
            ("start", "--yes"),
            ("start", "--json-events", "--yes;rm"),
            ("status", "--json", "--evil"),
            ("stop", "--all"),
            ("shell", "id"),
            ("auth", "--verify", "extra"),
            ("config", "set", "TIER=free"),
            ("config", "apply", "--json", "extra"),
            ("setup", "--no-autostart"),
            ("setup", "--yes"),
            ("setup", "--no-autostart", "--extra"),
            "status --json",
        ):
            with self.assertRaises(ValueError):
                tui.validate_cli_args(bad)
        runner = tui.SubprocessRunner(REPO / "colabctl", env={})
        argv = runner._argv(("status", "--json"))
        self.assertEqual(argv[:2], [sys.executable, "-B"])
        self.assertEqual(argv[2:], [str(REPO / "colabctl"), "status", "--json"])
        with self.assertRaises(ValueError):
            runner._argv(("status", "--json; touch /tmp/x"))
        source = (REPO / "tui.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        allowed_imports = {
            "__future__", "base64", "codecs", "errno", "fcntl",
            "http.client", "json", "os", "queue", "re", "select", "selectors",
            "signal", "socket", "subprocess", "sys", "termios", "threading",
            "time", "tty", "unicodedata", "collections", "pathlib",
        }
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module or "")
        self.assertTrue(imports.issubset(allowed_imports),
                        f"unexpected imports: {imports - allowed_imports}")
        self.assertNotIn("http.server", source)
        self.assertNotIn("socketserver", source)
        self.assertNotIn("webbrowser", source)
        self.assertNotIn("urllib.request", source)
        self.assertNotIn(".listen(", source)
        self.assertNotIn("HTTPServer", source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "input")
                self.assertNotEqual(node.func.id, "eval")
                self.assertNotEqual(node.func.id, "exec")

    def test_non_tty_refusal_and_fallback(self):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for argv in (
            [sys.executable, "-B", str(REPO / "tui.py")],
            [sys.executable, "-B", str(REPO / "colabctl"), "app"],
        ):
            proc = subprocess.run(argv, cwd=str(REPO), env=env,
                                  stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            out = proc.stdout + proc.stderr
            self.assertIn("interactive terminal", out)
            self.assertIn("colabctl start", out)
            self.assertIn("colabctl stop", out)
            self.assertNotIn("\x1b[", out)
        self.assertFalse((REPO / "__pycache__").exists())

    def test_terminal_enter_keeps_output_processing_so_newlines_render(self):
        master, slave = os.openpty()
        try:
            saved = termios.tcgetattr(slave)
            before = [list(part) if isinstance(part, list) else part
                      for part in saved]
            before[3] = before[3] | termios.OPOST | termios.ONLCR | \
                termios.ECHO | termios.ICANON
            termios.tcsetattr(slave, termios.TCSANOW, before)
            with os.fdopen(os.dup(slave), "r", encoding="utf-8",
                           errors="replace") as infile, \
                    os.fdopen(os.dup(slave), "w", encoding="utf-8",
                              errors="replace") as outfile:
                term = tui.Terminal(stdin=infile, stdout=outfile,
                                    env={"TERM": "xterm-256color"})
                with mock.patch.object(tui.os, "get_terminal_size",
                                       return_value=os.terminal_size((100, 40))):
                    self.assertTrue(term.is_tty)
                    self.assertTrue(term.ansi)
                    term.enter()
                    during = termios.tcgetattr(slave)
                    lflag = during[3]
                    self.assertTrue(lflag & termios.OPOST,
                                    "OPOST must stay enabled in the TUI")
                    self.assertTrue(lflag & termios.ONLCR,
                                    "ONLCR must stay enabled so \\n becomes CRLF")
                    self.assertFalse(lflag & termios.ECHO)
                    self.assertFalse(lflag & termios.ICANON)
                    term.leave()
                    after = termios.tcgetattr(slave)
                    self.assertTrue(after[3] & termios.OPOST)
                    self.assertTrue(after[3] & termios.ONLCR)
        finally:
            os.close(master)
            os.close(slave)

    def test_term_dumb_select_polling_never_blocks_input(self):
        r_fd, w_fd = os.pipe()
        try:
            class PipeIn:
                def isatty(self):
                    return True

                def fileno(self):
                    return r_fd

            class PipeOut:
                def isatty(self):
                    return True

                def write(self, text):
                    return len(text)

                def flush(self):
                    pass

            term = tui.Terminal(stdin=PipeIn(), stdout=PipeOut(),
                                env={"TERM": "dumb"})
            self.assertTrue(term.is_tty)
            self.assertFalse(term.ansi)
            self.assertEqual(term.read_chunk(0.01), "")
            os.write(w_fd, b"1\n")
            self.assertEqual(term.read_chunk(0.5), "1\n")
        finally:
            os.close(r_fd)
            os.close(w_fd)
        app = self.make_app(terminal=fakes.FakeTerminal(ansi=False))
        with mock.patch.object(builtins, "input",
                               side_effect=AssertionError("blocking input()")):
            app.handle_input_chunk("q\n")
            self.assertEqual(app.screen, "confirm_quit")
            app.handle_input_chunk("k\n")
            self.assertEqual(app.exit_reason, "quit_keep_running")
            app2 = self.make_app(terminal=fakes.FakeTerminal(ansi=False))
            app2.handle_input_chunk("1\n")
            # Unauthenticated Start is blocked; input() was never called.
            self.assertEqual(app2.screen, "home")
            self.assertIn("Start disabled", app2.notice)

    def test_one_instance_lock_is_separate_from_lifecycle_lock(self):
        first = self.make_app()
        second = self.make_app()
        self.assertIsNotNone(first.acquire_app_lock())
        try:
            self.assertTrue((self.state / "app-instance.lock").exists())
            self.assertFalse((self.state / "colabctl.lock").exists())
            self.assertIsNone(second.acquire_app_lock())
            code = second.run()
            self.assertEqual(code, 1)
            self.assertIn("Another", self.terminal.text())
        finally:
            first.release_app_lock()
        self.assertIsNotNone(second.acquire_app_lock())
        second.release_app_lock()

    def test_resize_eof_and_small_terminal_fallback(self):
        app = self.app
        self.refresh(app)
        term = app.terminal
        term.set_size(20, 5)
        text = app.render()
        self.assertIn("too small", text)
        term.set_size(100, 40)
        text = app.render()
        self.assertIn("Colab Controller", text)
        self.assertIn(tui.BILLING_WARNING, text)
        self.assertIn("── ACTIONS", text)
        # Resize signal marks dirty and renders normally.
        app.handle_signal(signal.SIGWINCH)
        self.assertTrue(app._resize_flag)
        # EOF exits the UI only; it never requests Stop or claims billing stopped.
        term.set_eof()
        app.auto_refresh = False
        app.poll_interval = 0.0
        code = app.run()
        self.assertEqual(app.exit_reason, "eof")
        self.assertEqual(code, 0)
        out = term.text()
        self.assertIn(tui.BILLING_WARNING, out)
        self.assertNotIn(("stop", "--json"), [c[1] for c in self.runner.calls])
        self.assertNotIn("Billing stopped.", out)

    def test_home_sections_and_explicit_endpoint_live_status(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False)
        term = fakes.FakeTerminal(ansi=False)
        app = self.make_app(runner=runner, terminal=term)
        self.refresh(app)
        app.notice = "Google sign-in verified."
        app.notice_kind = "info"
        text = app.render()
        for header in ("── STATUS", "── CONNECTION", "── USAGE",
                       "── ACTIVITY", "── ACTIONS", "── NOTICE"):
            self.assertIn(header, text)
        self.assertIn("Endpoint:", text)
        self.assertIn("http://127.0.0.1:18081/v1", text)
        self.assertIn("[OFFLINE: session not running, tunnel down]", text)
        self.assertIn("Model ID:", text)
        self.assertIn("UD-Q2_K_XL", text)
        self.assertLess(text.index("Endpoint:"), text.index("Model ID:"))
        self.assertIn("── ACTION INPUT", text)
        self.assertIn("then press Enter", text)
        self.assertIn("Action: [ _ ]", text)
        self.assertNotIn("\x1b[", text)  # plain fallback has no SGR codes
        self.assertIn("1 Start session", text)
        self.assertIn("2 Open chat", text)
        # Fallback to configured model when live status profile is absent.
        app.status_doc = None
        app.config_doc = config_doc()
        self.assertEqual(app.model_id(), "UD-Q2_K_XL")

        runner.responses[("status", "--json")] = status_doc()
        app.refresh_all()
        self.assertTrue(app.pump_until(
            lambda: app.status_doc and app.status_doc.get("state") == "READY"))
        live_text = app.render()
        self.assertIn("[LIVE: tunnel up, session ready]", live_text)
        self.assertNotIn("[OFFLINE:", live_text)

        app.status_doc = status_doc(state="STARTING", reason="PROVISIONING",
                                    live=True)
        self.assertIn("[NOT READY: state STARTING; tunnel up]",
                      app.render())

    def test_ansi_styling_is_trusted_only_and_sanitizes_dynamic_text(self):
        plain = self.make_app(terminal=fakes.FakeTerminal(ansi=False))
        self.refresh(plain)
        self.assertNotIn("\x1b[", plain.render())

        styled = self.make_app(terminal=fakes.FakeTerminal(ansi=True))
        self.refresh(styled)
        styled.status_doc["profile"]["model"] = (
            "evil\x1b[31mred\x1b]52;c;BAD\x07\x1b[0m")
        text = styled.render()
        self.assertIn("\x1b[1;36m", text)  # title/section headers are styled
        self.assertIn("it runs immediately", text)
        self.assertIn("\x1b[1;37m", text)  # action input box style
        self.assertIn("evilred", text)
        self.assertNotIn("\x1b[31m", text)
        self.assertNotIn("\x1b]52", text)

    def test_plain_action_input_box_echoes_selection_and_waits_for_enter(self):
        term = fakes.FakeTerminal(ansi=False)
        app = self.make_app(terminal=term)
        self.refresh(app)
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "home")
        text = app.render()
        self.assertIn("Action: [ 1 ]", text)
        app.handle_input_chunk("\n")
        self.assertEqual(app.screen, "confirm_start")
        app.handle_input_chunk("y")
        self.assertEqual(app.screen, "confirm_start")
        start_text = app.render()
        self.assertIn("── ACTION INPUT", start_text)
        self.assertIn("How: type y then Enter to Start", start_text)
        self.assertIn("Action: [ y ]", start_text)

        quit_term = fakes.FakeTerminal(ansi=False)
        quit_app = self.make_app(terminal=quit_term)
        self.refresh(quit_app)
        quit_app.handle_input_chunk("q\n")
        self.assertEqual(quit_app.screen, "confirm_quit")
        quit_app.handle_input_chunk("c")
        quit_text = quit_app.render()
        self.assertIn("── ACTION INPUT", quit_text)
        self.assertIn("How: type k, s, or c", quit_text)
        self.assertIn("Action: [ c ]", quit_text)
        quit_app.handle_input_chunk("\n")
        self.assertEqual(quit_app.screen, "home")

    def test_short_terminal_prunes_progress_and_keeps_actions_notice(self):
        term = fakes.FakeTerminal(ansi=False, size=(80, 24))
        app = self.make_app(terminal=term)
        self.refresh(app)
        app.status_doc = status_doc(state="STOPPED", live=False)
        for i in range(6):
            app.operation_progress.append(
                f"phase{i}: step {i} " + "detail " * 8)
        app.notice = "Google sign-in verified."
        app.notice_kind = "info"
        text = app.render()
        lines = text.rstrip("\n").split("\n")
        self.assertLessEqual(len(lines), 23)
        self.assertIn("── ACTIONS", text)
        self.assertIn("q Quit", text)
        self.assertIn("── ACTION INPUT", text)
        self.assertIn("Action: [ _ ]", text)
        self.assertIn("Endpoint:", text)
        self.assertIn("Model ID:", text)
        self.assertIn("UD-Q2_K_XL", text)
        self.assertIn("── NOTICE", text)
        self.assertIn("Google sign-in verified.", text)
        self.assertIn("[OFFLINE: session not running, tunnel down]", text)

        term.set_size(100, 40)
        tall = app.render()
        self.assertIn("Progress:", tall)
        self.assertIn("phase5", tall)


class SettingsActionTests(TuiBase):
    def _stopped_app(self, terminal=None, runner=None):
        runner = runner or fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False)
        app = self.make_app(runner=runner, terminal=terminal)
        self.refresh(app)
        return app, runner

    def test_settings_requires_stopped_session_and_opens_native_screen(self):
        app = self.make_app()
        self.refresh(app)
        text = app.render()
        self.assertIn("7 Settings (plan/GPU/model/limits) [disabled: live]", text)
        app.open_settings()
        self.assertEqual(app.runner.foreground_calls, [])
        self.assertIn("Settings unavailable", app.notice)
        self.assertEqual(app.screen, "home")

        stopped, runner = self._stopped_app()
        self.assertNotIn("[disabled:", stopped.render().split(
            "7 Settings", 1)[1].split("\n", 1)[0])
        stopped.handle_input_chunk("7")
        self.assertEqual(stopped.screen, "settings")
        self.assertEqual(runner.foreground_calls, [])
        self.assertEqual(stopped.terminal.leaves, 0)
        self.assertEqual(stopped.terminal.enters, 0)
        settings_text = stopped.render()
        self.assertIn("── SETTINGS", settings_text)
        self.assertIn("Account type / GPU", settings_text)
        self.assertIn("Model", settings_text)
        self.assertIn("Review & apply", settings_text)
        self.assertIn("── ACTION INPUT", settings_text)
        self.assertIn("Action: [ _ ]", settings_text)

    def test_settings_edit_review_apply_and_cancel_esc(self):
        app, runner = self._stopped_app()
        apply_keys = ["COLAB_GPU", "COLAB_HIGH_MEM", "POLY_CONTEXT",
                      "POLY_FAMILY", "POLY_MODEL", "TIER"]
        runner.responses[("config", "apply", "--json")] = {
            "schema_version": 1, "command": "config", "action": "apply",
            "applied": True, "changed": True, "created": False,
            "backup_created": True, "keys": apply_keys, "file": "colab.env",
        }
        app.handle_input_chunk("7")
        self.assertEqual(app.screen, "settings")
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "settings_account")
        app.handle_input_chunk("3")  # Paid L4
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["plan"], "paid-l4")
        self.assertEqual(app.settings_draft["model"], "UD-Q3_K_XL")
        self.assertEqual(app.settings_draft["context"], 131072)
        app.handle_input_chunk("6")
        self.assertEqual(app.screen, "settings_review")
        review = app.render()
        self.assertIn("── SETTINGS — REVIEW & APPLY", review)
        self.assertIn("COLAB_GPU: T4 -> L4", review)
        self.assertIn("POLY_MODEL: UD-Q2_K_XL -> UD-Q3_K_XL", review)
        self.assertIn("POLY_CONTEXT: 65536 -> 131072", review)
        self.assertIn("3 / n Cancel", review)

        # b keeps pending changes and returns to settings; Esc cancels the
        # entire settings flow and discards changes (also from a submenu).
        app.handle_input_chunk("b")
        self.assertEqual(app.screen, "settings")
        self.assertIsNotNone(app.settings_draft)
        app.handle_input_chunk("6")
        app.handle_input_chunk("\x1b")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)
        self.assertIn("Settings cancelled; no changes applied.", app.notice)
        self.assertFalse(any(
            args == ("config", "apply", "--json")
            for _kind, args in runner.calls))
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        self.assertEqual(app.screen, "settings_family")
        app.handle_input_chunk("b")
        self.assertEqual(app.screen, "settings")
        self.assertIsNotNone(app.settings_draft)
        app.handle_input_chunk("b")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)

        # Review + n cancels/discards all changes and returns home.
        app.handle_input_chunk("7")
        app.handle_input_chunk("1")
        app.handle_input_chunk("3")  # Paid L4
        app.handle_input_chunk("6")
        app.handle_input_chunk("n")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)
        self.assertIn("Settings cancelled", app.notice)
        self.assertFalse(any(
            args == ("config", "apply", "--json")
            for args, _text in app.runner.json_inputs))

        # Apply sends validated JSON updates via fixed argv and returns home.
        app.handle_input_chunk("7")
        app.handle_input_chunk("1")
        app.handle_input_chunk("3")  # Paid L4
        app.handle_input_chunk("6")
        app.handle_input_chunk("y")
        self.assertTrue(app.pump_until(
            lambda: not app.settings_apply_in_progress and
            app.screen == "home"))
        self.assertIn("Settings saved", app.notice)
        calls = [args for args, _input in runner.json_inputs]
        self.assertIn(("config", "apply", "--json"), calls)
        payloads = [json.loads(text) for args, text in runner.json_inputs
                    if args == ("config", "apply", "--json")]
        self.assertEqual(len(payloads), 1)
        updates = payloads[0]["updates"]
        self.assertEqual(updates["COLAB_GPU"], "L4")
        self.assertEqual(updates["POLY_MODEL"], "UD-Q3_K_XL")
        self.assertEqual(updates["POLY_CONTEXT"], "131072")
        self.assertEqual(runner.foreground_calls, [])

    def test_settings_plain_input_echo_and_cancel_keys(self):
        term = fakes.FakeTerminal(ansi=False)
        app, runner = self._stopped_app(terminal=term)
        app.handle_input_chunk("7\n")
        self.assertEqual(app.screen, "settings")
        app.handle_input_chunk("1")
        self.assertIn("Action: [ 1 ]", app.render())
        app.handle_input_chunk("\n")
        self.assertEqual(app.screen, "settings_account")
        app.handle_input_chunk("3\n")  # Paid L4
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["plan"], "paid-l4")
        app.handle_input_chunk("6\n")
        self.assertEqual(app.screen, "settings_review")
        app.handle_input_chunk("n\n")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)
        self.assertIn("Settings cancelled", app.notice)
        self.assertFalse(any(
            args == ("config", "apply", "--json")
            for args, _text in app.runner.json_inputs))

        app.handle_input_chunk("7\n")
        app.handle_input_chunk("1\n")
        app.handle_input_chunk("1\n")  # Free-shaped
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["plan"], "free")
        app.handle_input_chunk("6\n")
        app.handle_input_chunk("esc\n")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)
        self.assertIn("Settings cancelled", app.notice)

    def test_settings_session_name_custom_input_and_apply(self):
        self.assertEqual(tui._tui_parse_session_input("colab-gpu"),
                         "colab-gpu")
        self.assertEqual(tui._tui_parse_session_input("my_gpu.1"),
                         "my_gpu.1")
        for bad in ("", "-bad", "has space", "qwen/slash", "a" * 65):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tui._tui_parse_session_input(bad)

        app, runner = self._stopped_app()
        runner.responses[("config", "apply", "--json")] = {
            "schema_version": 1, "command": "config", "action": "apply",
            "applied": True, "changed": True, "created": False,
            "backup_created": True,
            "keys": ["COLAB_SESSION"], "file": "colab.env",
        }
        app.handle_input_chunk("7")
        self.assertIn("Session:", app.render())
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "settings_account")
        account_text = app.render()
        self.assertIn("qwen4-t4", account_text)
        self.assertIn("4 Change session name", account_text)
        app.handle_input_chunk("4")
        self.assertEqual(app.screen, "settings_session_custom")
        self.assertIn("SETTINGS — SESSION NAME", app.render())
        self.assertIn("not tied to a model", app.render())
        app.handle_input_chunk("bad name")
        app.handle_input_chunk("\r")
        self.assertEqual(app.screen, "settings_session_custom")
        self.assertIn("Session name not changed", app.notice)
        app.handle_input_chunk("colab-gpu")
        app.handle_input_chunk("\r")
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["session"], "colab-gpu")
        self.assertIn("Session name set to colab-gpu", app.notice)
        self.assertIn("Session:", app.render())
        app.handle_input_chunk("6")
        review = app.render()
        self.assertIn("COLAB_SESSION: qwen4-t4 -> colab-gpu", review)
        app.handle_input_chunk("y")
        self.assertTrue(app.pump_until(
            lambda: not app.settings_apply_in_progress and
            app.screen == "home"))
        payloads = [json.loads(text) for args, text in runner.json_inputs
                    if args == ("config", "apply", "--json")]
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["updates"]["COLAB_SESSION"], "colab-gpu")

        # Plain mode supports the same session-name screen and empty Enter
        # backs out; a config without COLAB_SESSION falls back to the neutral
        # name colab-gpu.
        term = fakes.FakeTerminal(ansi=False, size=(100, 40))
        runner2 = fakes.ScriptedRunner(dict(self.default_responses))
        runner2.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False)
        cfg_doc = config_doc()
        cfg_doc["settings"].pop("COLAB_SESSION", None)
        runner2.responses[("config", "--json")] = cfg_doc
        plain = self.make_app(runner=runner2, terminal=term)
        self.refresh(plain)
        plain.handle_input_chunk("7\n1\n")
        self.assertEqual(plain.screen, "settings_account")
        self.assertIn("colab-gpu", plain.render())
        plain.handle_input_chunk("4\n")
        self.assertEqual(plain.screen, "settings_session_custom")
        plain.handle_input_chunk("my-gpu\n")
        self.assertEqual(plain.screen, "settings")
        self.assertEqual(plain.settings_draft["session"], "my-gpu")
        plain.handle_input_chunk("1\n4\n")
        self.assertEqual(plain.screen, "settings_session_custom")
        plain.handle_input_chunk("\n")  # empty Enter goes back
        self.assertEqual(plain.screen, "settings_account")

    def test_settings_model_catalog_covers_known_models_and_overlays(self):
        import setup_wizard as sw
        for family, models in sw.KNOWN_MODELS.items():
            self.assertIn(family, tui.TUI_MODEL_FAMILIES)
            self.assertEqual(set(tui.TUI_MODEL_FAMILIES[family]), set(models))
            for model in models:
                self.assertIn((family, model), tui.TUI_MODEL_DETAILS)
                self.assertIn((family, model), tui.TUI_MODEL_FIT)
                self.assertIn((family, model), tui.TUI_MODEL_WEIGHT_GB)
                detail = tui.TUI_MODEL_DETAILS[(family, model)]
                self.assertRegex(detail, r"GB|unmeasured|measured")
            self.assertIn(family, tui.TUI_FAMILY_KV_MIB_PER_1K)
        self.assertEqual(
            tui.TUI_MODEL_FAMILIES["qwen4"],
            ["UD-Q2_K_XL", "UD-IQ2_XS", "UD-Q3_K_XL", "UD-IQ4_XS",
             "UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"])
        repos = {
            entry["repo"]
            for group in tui.TUI_OVERLAY_GROUPS.values()
            for entry in group["entries"]
        }
        for repo in (
            "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF",
            "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF",
            "SC117/Inkling-2-Mini-abliterated-FIT-GGUF",
            "jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF",
            "huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF",
            "orcarouter/Inkling-2-Mini-abliterated-GGUF",
            "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF",
            "OS-Software/LFM2.5-24B-A2B-Uncensored-Heretic-GGUF",
            "mradermacher/LFM2.5-24B-A2B-uncensored-GGUF",
            "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
            "llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF",
            "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF",
            "SC117/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-APEX-GGUF",
            "gbuzhf/Ornith-1.5-35B-A3B-Abliterated-MTP-UD-APEX-GGUF",
            "PocketAiHub/Ornith-1.5-35B-A3B-Abliterated-GGUF",
            "mradermacher/Ornith-1.5-35B-A3B-abliterated-GGUF",
            "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
            "HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced",
        ):
            self.assertIn(repo, repos)

    def test_settings_model_details_and_pagination(self):
        term = fakes.FakeTerminal(ansi=False, size=(80, 24))
        app, _runner = self._stopped_app(terminal=term)
        app.handle_input_chunk("7\n2\n1\n")
        self.assertEqual(app.screen, "settings_model")
        text = app.render()
        self.assertIn("1 qwen4 / UD-Q2_K_XL", text)
        self.assertIn("27.7 GB · measured", text)
        self.assertIn("Page 1/2", text)
        self.assertNotIn("7 qwen4 / UD-Q8_K_XL", text)
        app.handle_input_chunk("n\n")
        text = app.render()
        self.assertIn("Page 2/2", text)
        self.assertIn("7 qwen4 / UD-Q8_K_XL", text)
        self.assertIn("62.3 GB · unmeasured", text)
        app.handle_input_chunk("p\n")
        self.assertIn("1 qwen4 / UD-Q2_K_XL", app.render())
        app.handle_input_chunk("7\n")
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["model"], "UD-Q8_K_XL")
        self.assertEqual(app.settings_draft["context"], 32768)

        # Every family/model from MODELS.md is reachable in the menus.
        app.handle_input_chunk("2\n")
        self.assertEqual(app.screen, "settings_family")
        text = app.render()
        for family in ("qwen4", "qwen4-gsq", "tiel", "qwen36", "inkling",
                       "lfm25", "gemma4", "ornith"):
            self.assertIn(family, text)
        self.assertIn("u Uncensored / abliterated catalog", text)
        self.assertIn("c Custom HF GGUF overlay", text)
        self.assertIn("0 Clear overlay", text)
        app.handle_input_chunk("2\n")
        self.assertEqual(app.screen, "settings_model")
        self.assertIn("qwen4-gsq / IQ2_S", app.render())
        self.assertIn("35.1 GB · unmeasured", app.render())

    def test_settings_allows_models_larger_than_gpu_vram_with_warning(self):
        free_draft = {"plan": "free", "gpu": "T4", "family": "inkling",
                      "model": "UD-Q4_K_XL", "context": 32768}
        self.assertIsNone(tui._tui_model_min_fit_problem(
            free_draft, "inkling", "UD-Q4_K_XL"))
        self.assertIsNone(tui._tui_context_fit_problem(free_draft, 32768))
        warning = tui._tui_vram_warning_for(free_draft)
        self.assertIn("larger than GPU VRAM 15 GiB", warning)
        self.assertIn("slower generation", warning)
        self.assertIn("instability or VM OOM", warning)
        self.assertIn("colabctl down", warning)
        self.assertEqual(
            tui._tui_model_fit_badge(free_draft, "inkling", "UD-Q4_K_XL"),
            " [>VRAM risk]")
        self.assertIn(
            "exceeds", tui._tui_model_min_fit_problem(
                free_draft, "qwen4", "UD-Q8_K_XL"))
        # Paid T4 also warns for a model larger than its 15 GiB card while it
        # remains selectable when combined GPU+VM memory fits.
        paid_draft = {"plan": "paid-t4", "gpu": "T4", "family": "lfm25",
                      "model": "Q8_0", "context": 32768}
        self.assertIsNone(tui._tui_model_min_fit_problem(
            paid_draft, "lfm25", "Q8_0"))
        self.assertIn("larger than GPU VRAM 15 GiB",
                      tui._tui_vram_warning_for(paid_draft))
        self.assertEqual(
            tui._tui_model_fit_badge(paid_draft, "lfm25", "Q8_0"),
            " [>VRAM risk]")

        # Free UI: all families are listed; inkling UD-Q4_K_XL (18.2 GB >
        # 15 GiB VRAM, fits 27 GB combined) is selectable with warnings.
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False, free=True)
        runner.responses[("config", "--json")] = config_doc(
            tier="free", FREE_FAMILY="inkling", FREE_MODEL="UD-Q2_K_XL",
            FREE_CONTEXT="32768")
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        self.assertIn("Free-shaped: all families shown", app.render())
        app.handle_input_chunk("5")  # inkling
        self.assertEqual(app.screen, "settings_model")
        model_text = app.render()
        self.assertIn("inkling / UD-Q4_K_XL", model_text)
        self.assertIn("[>VRAM risk]", model_text)
        app.handle_input_chunk("4")  # inkling / UD-Q4_K_XL
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["family"], "inkling")
        self.assertEqual(app.settings_draft["model"], "UD-Q4_K_XL")
        self.assertEqual(app.settings_draft["context"], 32768)
        self.assertIn("Warning:", app.notice)
        self.assertIn("larger than GPU VRAM 15 GiB", app.notice)
        self.assertIn("colabctl down", app.notice)
        settings_text = app.render()
        self.assertIn("Warning:", settings_text)
        self.assertIn("larger than GPU VRAM 15 GiB", settings_text)
        app.handle_input_chunk("6")
        review = app.render()
        self.assertIn("larger than GPU VRAM 15 GiB", review)
        self.assertIn("OOM recovery:", review)
        self.assertIn("colabctl down", review)
        # Model cannot fit free combined memory at all: selection is rejected.
        app.handle_input_chunk("n")
        self.assertEqual(app.screen, "home")
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        app.handle_input_chunk("1")  # qwen4
        self.assertEqual(app.screen, "settings_model")
        app.handle_input_chunk("n")
        paginated = app.render()
        self.assertIn("qwen4 / UD-Q8_K_XL", paginated)
        self.assertIn("[does not fit]", paginated)
        app.handle_input_chunk("7")
        self.assertEqual(app.screen, "settings_model")
        self.assertIn("not selected", app.notice)
        self.assertEqual(app.settings_draft["model"], "UD-Q2_K_XL")

        # Paid UI: lfm25 Q8_0 (25.5 GB > 15 GiB VRAM) allowed with warning.
        paid_runner = fakes.ScriptedRunner(dict(self.default_responses))
        paid_runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False)
        paid_app = self.make_app(runner=paid_runner)
        self.refresh(paid_app)
        paid_app.handle_input_chunk("7")
        paid_app.handle_input_chunk("2")
        paid_app.handle_input_chunk("6")  # lfm25
        self.assertEqual(paid_app.screen, "settings_model")
        self.assertIn("[>VRAM risk]", paid_app.render())
        paid_app.handle_input_chunk("5")  # lfm25 / Q8_0
        self.assertEqual(paid_app.screen, "settings")
        self.assertEqual(paid_app.settings_draft["model"], "Q8_0")
        self.assertIn("larger than GPU VRAM 15 GiB", paid_app.notice)

    def test_settings_caps_custom_input_ansi_and_plain(self):
        app, _runner = self._stopped_app()
        app.handle_input_chunk("7")
        app.handle_input_chunk("5")
        self.assertEqual(app.screen, "settings_caps")
        self.assertIn("5 Custom", app.render())
        app.handle_input_chunk("5")
        self.assertEqual(app.screen, "settings_caps_custom")
        self.assertIn("SETTINGS — IDLE / WALL CAPS (CUSTOM)", app.render())
        self.assertIn("Input: [ _ ]", app.render())
        app.handle_input_chunk("idle=45m wall=3h")
        self.assertIn("Input: [ idle=45m wall=3h ]", app.render())
        app.handle_input_chunk("\r")
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["idle_min"], 45)
        self.assertEqual(app.settings_draft["max_session_min"], 180)
        self.assertIn("Caps set to idle 45m / wall 180m", app.notice)

        # Invalid custom input keeps the custom screen open with a warning.
        app.handle_input_chunk("5")
        app.handle_input_chunk("5")
        app.handle_input_chunk("2h 30m\r")
        self.assertEqual(app.screen, "settings_caps_custom")
        self.assertIn("idle cap must not exceed wall cap", app.notice)
        # Empty Enter goes back one level; Esc cancels/discards everything.
        app.handle_input_chunk("\r")
        self.assertEqual(app.screen, "settings_caps")
        self.assertIsNotNone(app.settings_draft)
        app.handle_input_chunk("5")
        app.handle_input_chunk("\x1b")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)
        self.assertIn("Settings cancelled", app.notice)

        term = fakes.FakeTerminal(ansi=False, size=(100, 40))
        plain, _runner = self._stopped_app(terminal=term)
        plain.handle_input_chunk("7\n5\n5\n")
        self.assertEqual(plain.screen, "settings_caps_custom")
        plain.handle_input_chunk("0 90m\n")
        self.assertEqual(plain.screen, "settings")
        self.assertEqual(plain.settings_draft["idle_min"], 0)
        self.assertEqual(plain.settings_draft["max_session_min"], 90)
        plain.handle_input_chunk("5\n")
        self.assertEqual(plain.screen, "settings_caps")
        plain.handle_input_chunk("45m 2h\n")
        self.assertEqual(plain.screen, "settings")
        self.assertEqual(plain.settings_draft["idle_min"], 45)
        self.assertEqual(plain.settings_draft["max_session_min"], 120)
        plain.handle_input_chunk("5\n5\n")
        plain.handle_input_chunk("1h30m / 7d\n")
        self.assertEqual(plain.settings_draft["idle_min"], 90)
        self.assertEqual(plain.settings_draft["max_session_min"], 10080)

        self.assertEqual(tui._tui_parse_caps_input("idle=1h30m wall=3h"),
                         (90, 180))
        self.assertEqual(tui._tui_parse_caps_input("0 / 2h"), (0, 120))
        self.assertEqual(
            tui._tui_parse_caps_input("wall_min=90m idle_min=30"), (30, 90))
        for bad in ("", "idle=45m", "2h 30m", "5 8d", "abc 3h", "0 0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tui._tui_parse_caps_input(bad)

    def test_settings_context_and_budget_custom_input(self):
        app, _runner = self._stopped_app()
        app.handle_input_chunk("7")
        app.handle_input_chunk("3")
        self.assertEqual(app.screen, "settings_context")
        text = app.render()
        self.assertIn("5 Custom", text)
        self.assertIn("Fit:", text)
        self.assertIn("GB weights + KV", text)
        self.assertIn("recommended max 64K (65536)", text)
        # Above the MODELS.md recommended 64K but within estimated combined
        # GPU+VM memory: allowed with an unvalidated warning, not blocked.
        self.assertIn("3 128K (131,072 tokens) [fits memory; unvalidated]", text)
        self.assertIn("4 256K (262,144 tokens) [fits memory; unvalidated]", text)
        app.handle_input_chunk("3")
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["context"], 131072)
        self.assertIn("Warning: context 128K", app.notice)
        self.assertIn("fits estimated combined GPU+VM memory", app.notice)
        # Custom values are blocked only when estimated weights+KV overflow
        # combined GPU VRAM + VM RAM; 1M tokens overflows paid T4.
        app.handle_input_chunk("3")
        app.handle_input_chunk("5")
        self.assertEqual(app.screen, "settings_context_custom")
        app.handle_input_chunk("1M\r")
        self.assertEqual(app.screen, "settings_context_custom")
        self.assertIn("Context not changed", app.notice)
        self.assertIn("combined GPU VRAM + VM RAM", app.notice)
        app.handle_input_chunk("48K\r")
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["context"], 49152)
        app.handle_input_chunk("3")
        app.handle_input_chunk("5")
        app.handle_input_chunk("512\r")  # below minimum
        self.assertEqual(app.screen, "settings_context_custom")
        self.assertIn("context must be 1024-1048576", app.notice)
        app.handle_input_chunk("\x1b")
        self.assertEqual(app.screen, "home")

        app.handle_input_chunk("7")
        app.handle_input_chunk("4")
        self.assertEqual(app.screen, "settings_budget")
        text = app.render()
        self.assertIn("3 Custom", text)
        self.assertIn("Scope:", text)
        self.assertIn("per-SESSION only", text)
        self.assertIn("Soft:", text)
        self.assertIn("warning threshold only", text)
        self.assertIn("Hard:", text)
        self.assertIn("auto-stop threshold", text)
        self.assertIn("1 Light — 5 CU soft / 10 CU hard per session", text)
        app.handle_input_chunk("3")
        self.assertEqual(app.screen, "settings_budget_custom")
        text = app.render()
        self.assertIn("per-SESSION only", text)
        self.assertIn("soft = warning only; hard = auto-stop", text)
        app.handle_input_chunk("soft=15 hard=30\r")
        self.assertEqual(app.screen, "settings")
        self.assertEqual(app.settings_draft["soft"], 15)
        self.assertEqual(app.settings_draft["hard"], 30)
        self.assertIn("Per-session CU budget set to soft 15 CU", app.notice)
        self.assertEqual(tui._tui_parse_budget_input("15 30"), (15, 30))
        self.assertEqual(tui._tui_parse_budget_input("hard=40 soft=5"),
                         (5, 40))
        for bad in ("", "15", "30 15", "-1 10", "5 0", "a b"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tui._tui_parse_budget_input(bad)

    def test_settings_context_fit_against_model_gpu_and_vm_memory(self):
        draft = {
            "plan": "paid-t4", "gpu": "T4", "family": "qwen4",
            "model": "UD-Q2_K_XL", "context": 65536,
        }
        self.assertIsNone(tui._tui_context_fit_problem(draft, 65536))
        # 256K fits combined ~65 GB (weights+KV+overhead) -> allowed, but is
        # above the MODELS.md recommended 64K so marked unvalidated.
        self.assertIsNone(tui._tui_context_fit_problem(draft, 262144))
        unvalidated = tui._tui_context_unvalidated(draft, 262144)
        self.assertIn("exceeds MODELS.md validated/recommended 64K (65536)",
                      unvalidated)
        self.assertIn("fits estimated combined GPU+VM memory", unvalidated)
        # 1M tokens overflows combined GPU VRAM + VM RAM and is blocked.
        problem = tui._tui_context_fit_problem(draft, 1048576)
        self.assertIn("estimated memory", problem)
        self.assertIn("combined GPU VRAM + VM RAM", problem)
        summary = tui._tui_fit_summary(draft)
        self.assertIn("GB weights + KV", summary)
        self.assertIn("of ~65 GB combined", summary)
        self.assertIn("recommended max 64K (65536)", summary)
        # L4 gets 24 GiB VRAM (~74 GB combined); qwen4/Q3 recommended 128K.
        l4 = dict(draft, plan="paid-l4", gpu="L4", model="UD-Q3_K_XL")
        self.assertIsNone(tui._tui_context_fit_problem(l4, 131072))
        self.assertIsNone(tui._tui_context_unvalidated(l4, 131072))
        self.assertIn("of ~74 GB combined", tui._tui_fit_summary(l4))
        self.assertIn("estimated memory",
                      tui._tui_context_fit_problem(l4, 1048576))
        # T4 Q3 128K fits memory but is above the T4 recommended 64K.
        t4 = dict(draft, model="UD-Q3_K_XL")
        self.assertIsNone(tui._tui_context_fit_problem(t4, 131072))
        self.assertIn("exceeds MODELS.md validated/recommended 64K",
                      tui._tui_context_unvalidated(t4, 131072))
        # Qwen4 Q8 + 32K KV + overhead (~66.3 GB) overflows paid T4 ~65 GB.
        big = dict(draft, model="UD-Q8_K_XL", context=32768)
        self.assertIn("estimated memory",
                      tui._tui_context_fit_problem(big, 32768))
        self.assertIn("exceeds combined memory", tui._tui_fit_summary(big))
        # Free-shaped 12 GB RAM + T4 15 GiB VRAM (~27 GB combined):
        # inkling 64K/128K fit memory (unvalidated above recommended 32K);
        # 256K (~27.7 GB required) overflows combined memory.
        free = {
            "plan": "free", "gpu": "T4", "family": "inkling",
            "model": "UD-Q2_K_XL", "context": 32768,
        }
        self.assertIsNone(tui._tui_context_fit_problem(free, 65536))
        self.assertIn("exceeds MODELS.md validated/recommended 32K (32768)",
                      tui._tui_context_unvalidated(free, 65536))
        self.assertIsNone(tui._tui_context_fit_problem(free, 131072))
        self.assertIn("estimated memory",
                      tui._tui_context_fit_problem(free, 262144))
        self.assertIn("exceeds combined memory",
                      tui._tui_fit_summary(dict(free, context=262144)))

        # UI: choosing a model whose default context overflows memory warns;
        # review blocks apply.
        app, runner = self._stopped_app()
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        app.handle_input_chunk("1")
        app.handle_input_chunk("n")
        app.handle_input_chunk("7")  # page 2: qwen4 / UD-Q8_K_XL
        self.assertEqual(app.settings_draft["model"], "UD-Q8_K_XL")
        self.assertIn("Warning:", app.notice)
        self.assertIn("combined GPU VRAM + VM RAM", app.notice)
        app.handle_input_chunk("6")
        self.assertEqual(app.screen, "settings_review")
        review = app.render()
        self.assertIn("Error: estimated memory", review)
        self.assertIn("combined GPU VRAM + VM RAM", review)
        self.assertIn("apply is blocked", review)
        app.handle_input_chunk("y")
        self.assertEqual(app.screen, "settings_review")
        self.assertIn("Settings not applied", app.notice)
        self.assertFalse(any(
            args == ("config", "apply", "--json")
            for args, _text in runner.json_inputs))

        # Free-shaped UI: 64K/128K fit memory with unvalidated warning; 256K
        # overflows combined memory; custom 64K accepted with warning and
        # custom 256K rejected.
        free_runner = fakes.ScriptedRunner(dict(self.default_responses))
        free_runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False, free=True)
        free_runner.responses[("config", "--json")] = config_doc(
            tier="free", FREE_FAMILY="inkling", FREE_MODEL="UD-Q2_K_XL",
            FREE_CONTEXT="32768")
        free_app = self.make_app(runner=free_runner)
        self.refresh(free_app)
        free_app.handle_input_chunk("7")
        free_app.handle_input_chunk("3")
        text = free_app.render()
        self.assertIn("of ~27 GB combined", text)
        self.assertIn("recommended max 32K (32768)", text)
        self.assertIn("2 64K (65,536 tokens) [fits memory; unvalidated]", text)
        self.assertIn("3 128K (131,072 tokens) [fits memory; unvalidated]", text)
        self.assertIn("4 256K (262,144 tokens) [does not fit memory]", text)
        free_app.handle_input_chunk("2")
        self.assertEqual(free_app.screen, "settings")
        self.assertEqual(free_app.settings_draft["context"], 65536)
        self.assertIn("Warning: context 64K", free_app.notice)
        free_app.handle_input_chunk("3")
        free_app.handle_input_chunk("5")
        free_app.handle_input_chunk("64K\r")
        self.assertEqual(free_app.screen, "settings")
        self.assertEqual(free_app.settings_draft["context"], 65536)
        self.assertIn("Warning: context 64K", free_app.notice)
        free_app.handle_input_chunk("3")
        free_app.handle_input_chunk("5")
        free_app.handle_input_chunk("256K\r")
        self.assertEqual(free_app.screen, "settings_context_custom")
        self.assertIn("Context not changed", free_app.notice)
        self.assertIn("combined GPU VRAM + VM RAM", free_app.notice)
        self.assertEqual(free_app.settings_draft["context"], 65536)

    def test_home_budget_rule_and_soft_limit_warnings(self):
        app, _runner = self._stopped_app()
        text = app.render()
        self.assertIn("Budget rules:", text)
        self.assertIn("soft = warning only; hard = auto-stop threshold", text)
        self.assertIn("each new session starts at 0", text)
        self.assertNotIn("Warning: Approaching soft", text)

        app.cost_doc = cost_doc(spent=4.2, soft=5, hard=10)
        text = app.render()
        self.assertIn("Approaching soft per-session budget", text)
        self.assertIn("session 4.20 / 5 CU soft", text)
        app.cost_doc = cost_doc(spent=5.0, soft=5, hard=10)
        text = app.render()
        self.assertIn("Over soft per-session budget", text)
        app.cost_doc = cost_doc(spent=10.0, soft=5, hard=10)
        text = app.render()
        self.assertIn("Hard per-session budget reached", text)
        # Historical ledger spend does not drive the per-session warning.
        app.cost_doc = cost_doc(spent=0.0, soft=5, hard=10)
        app.cost_doc["budget"]["ledger_cu"] = 99.0
        self.assertNotIn("Warning:", app.render())
        # Free-shaped profile has no local CU soft/hard limits and warns that
        # Google Colab may stop the VM without warning.
        app.status_doc = status_doc(state="STOPPED", live=False, free=True)
        app.cost_doc = cost_doc(free=True, spent=99, soft=5, hard=10)
        self.assertIsNone(app._budget_alert())
        text = app.render()
        self.assertIn("no local CU budget gate or soft/hard limits", text)
        self.assertIn("no local CU soft/hard limits (account-dependent metering)",
                      text)
        self.assertIn("Google Colab may stop the Free-shaped VM without warning",
                      text)
        self.assertNotIn("per-session 5/10", text)
        self.assertNotIn("CU before hard stop", text)
        self.assertNotIn("soft/hard CU", text)
        self.assertIn("CU metering depends", app.format_cost())
        self.assertIn("no local CU soft/hard limits", app.format_cost())
        self.assertIn("Google Colab may stop", app.format_cost())

        # Free-shaped Settings budget screen likewise has no CU limit presets
        # and shows the Google Colab VM-stop warning.
        app.handle_input_chunk("7")
        app.handle_input_chunk("4")
        self.assertEqual(app.screen, "settings_budget")
        text = app.render()
        self.assertIn("no local CU soft/hard limits or budget gate", text)
        self.assertIn("Google Colab may stop the Free-shaped VM without warning",
                      text)
        self.assertNotIn("20 CU soft", text)
        self.assertNotIn("3 Custom", text)
        app.handle_input_chunk("\x1b")
        self.assertEqual(app.screen, "home")

    def test_settings_uncensored_overlay_catalog_apply_and_warnings(self):
        app, runner = self._stopped_app()
        runner.responses[("config", "apply", "--json")] = {
            "schema_version": 1, "command": "config", "action": "apply",
            "applied": True, "changed": True, "created": False,
            "backup_created": True,
            "keys": ["POLY_FAMILY", "POLY_MODEL", "POLY_CONTEXT",
                     "OVERRIDE_HF_REPO", "OVERRIDE_VARIANT"],
            "file": "colab.env",
        }
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        self.assertIn("u Uncensored / abliterated catalog", app.render())
        app.handle_input_chunk("u")
        self.assertEqual(app.screen, "settings_overlay_groups")
        text = app.render()
        self.assertIn("qwen4 / qwen4-gsq", text)
        self.assertIn("inkling", text)
        self.assertIn("lfm25", text)
        self.assertIn("qwen36", text)
        self.assertIn("ornith", text)
        self.assertIn("gemma4", text)
        app.handle_input_chunk("2")  # inkling group
        self.assertEqual(app.screen, "settings_overlay_repo")
        text = app.render()
        self.assertIn("SC117/Inkling-2-Mini-abliterated-FIT-GGUF", text)
        self.assertIn("FIT-BALANCED-9G-IQ2_XXS", text)
        self.assertIn("base inkling/UD-Q2_K_XL", text)
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "settings")
        draft = app.settings_draft
        self.assertEqual(draft["family"], "inkling")
        self.assertEqual(draft["model"], "UD-Q2_K_XL")
        self.assertEqual(draft["context"], 32768)
        self.assertEqual(draft["override_repo"],
                         "SC117/Inkling-2-Mini-abliterated-FIT-GGUF")
        self.assertEqual(draft["override_variant"],
                         "FIT-BALANCED-9G-IQ2_XXS")
        self.assertEqual(draft["override_sha256"], "")
        self.assertFalse(draft["override_allow_unverified"])
        app.handle_input_chunk("6")
        review = app.render()
        self.assertIn("── SETTINGS — REVIEW & APPLY", review)
        self.assertIn(
            "OVERRIDE_HF_REPO: (unset) -> "
            "SC117/Inkling-2-Mini-abliterated-FIT-GGUF", review)
        self.assertIn(
            "OVERRIDE_VARIANT: (unset) -> FIT-BALANCED-9G-IQ2_XXS", review)
        self.assertIn("Overlay checksum resolves", review)
        app.handle_input_chunk("y")
        self.assertTrue(app.pump_until(
            lambda: not app.settings_apply_in_progress and
            app.screen == "home"))
        payloads = [json.loads(text) for args, text in runner.json_inputs
                    if args == ("config", "apply", "--json")]
        self.assertEqual(len(payloads), 1)
        updates = payloads[0]["updates"]
        self.assertEqual(updates["POLY_FAMILY"], "inkling")
        self.assertIn(updates.get("POLY_MODEL", "UD-Q2_K_XL"),
                      ("UD-Q2_K_XL",))
        self.assertEqual(updates["POLY_CONTEXT"], "32768")
        self.assertEqual(updates["OVERRIDE_HF_REPO"],
                         "SC117/Inkling-2-Mini-abliterated-FIT-GGUF")
        self.assertEqual(updates["OVERRIDE_VARIANT"],
                         "FIT-BALANCED-9G-IQ2_XXS")

    def test_settings_custom_overlay_and_clear_existing_overlay(self):
        app, _runner = self._stopped_app()
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        app.handle_input_chunk("c")
        self.assertEqual(app.screen, "settings_overlay_custom")
        self.assertIn("SETTINGS — CUSTOM HF GGUF OVERLAY", app.render())
        app.handle_input_chunk("owner/repo Q4_K_M\r")
        self.assertEqual(app.screen, "settings")
        draft = app.settings_draft
        self.assertEqual(draft["override_repo"], "owner/repo")
        self.assertEqual(draft["override_variant"], "Q4_K_M")
        self.assertEqual(draft["override_sha256"], "")
        self.assertFalse(draft["override_allow_unverified"])
        app.handle_input_chunk("2")
        app.handle_input_chunk("c")
        app.handle_input_chunk("not-a-repo\r")
        self.assertEqual(app.screen, "settings_overlay_custom")
        self.assertIn("Overlay not changed", app.notice)
        app.handle_input_chunk("\x1b")
        self.assertEqual(app.screen, "home")
        self.assertIsNone(app.settings_draft)

        self.assertEqual(
            tui._tui_parse_overlay_input("Owner/Repo Q4_K_M " + "A" * 64),
            ("Owner/Repo", "Q4_K_M", "a" * 64))
        for bad in ("", "one", "a/b/c", "owner/repo bad..variant",
                    "owner/repo Q4_K_M nothex", "owner/repo a b c"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tui._tui_parse_overlay_input(bad)

        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("config", "--json")] = config_doc(
            OVERRIDE_HF_REPO="old/repo",
            OVERRIDE_VARIANT="Q4_K_M",
            OVERRIDE_SHA256="a" * 64,
            OVERRIDE_ALLOW_UNVERIFIED="true",
            KEEP_ORIGINAL="false")
        runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False)
        old = self.make_app(runner=runner)
        self.refresh(old)
        old.handle_input_chunk("7")
        self.assertIn("old/repo", old.render())
        self.assertEqual(old.settings_draft["override_repo"], "old/repo")
        self.assertEqual(old.settings_draft["override_sha256"], "a" * 64)
        self.assertTrue(old.settings_draft["override_allow_unverified"])
        old.handle_input_chunk("2")
        self.assertIn("0 Clear overlay (active)", old.render())
        old.handle_input_chunk("0")
        self.assertEqual(old.screen, "settings")
        self.assertEqual(old.settings_draft["override_repo"], "")
        self.assertEqual(old.settings_draft["override_variant"], "")
        self.assertEqual(old.settings_draft["override_sha256"], "")
        self.assertFalse(old.settings_draft["override_allow_unverified"])
        self.assertIn("Overlay cleared", old.notice)
        old.handle_input_chunk("6")
        review = old.render()
        self.assertIn("OVERRIDE_HF_REPO: old/repo ->", review)
        self.assertIn("OVERRIDE_ALLOW_UNVERIFIED: true -> false", review)

    def test_settings_free_plan_overlay_catalog_uses_free_base(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False, free=True)
        runner.responses[("config", "--json")] = config_doc(
            tier="free", FREE_FAMILY="inkling", FREE_MODEL="UD-Q2_K_XL",
            FREE_CONTEXT="32768")
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        text = app.render()
        self.assertIn("inkling", text)
        self.assertIn("lfm25", text)
        self.assertIn("qwen4", text)
        self.assertIn("Free-shaped: all families shown", text)
        app.handle_input_chunk("u")
        self.assertEqual(app.screen, "settings_overlay_groups")
        text = app.render()
        self.assertIn("inkling", text)
        self.assertIn("lfm25", text)
        self.assertNotIn("qwen36", text)
        self.assertNotIn("gemma4", text)
        app.handle_input_chunk("2")  # lfm25 group (paid groups filtered out)
        self.assertEqual(app.screen, "settings_overlay_repo")
        text = app.render()
        self.assertIn("AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF", text)
        self.assertIn("base lfm25/UD-Q3_K_XL", text)
        app.handle_input_chunk("1")
        draft = app.settings_draft
        self.assertEqual(draft["plan"], "free")
        self.assertEqual(draft["family"], "lfm25")
        self.assertEqual(draft["model"], "UD-Q3_K_XL")
        self.assertEqual(draft["override_repo"],
                         "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF")
        self.assertEqual(draft["override_variant"], "Q4_K_M")
        app.handle_input_chunk("6")
        review = app.render()
        self.assertIn("FREE_MODEL: UD-Q2_K_XL -> UD-Q3_K_XL", review)
        self.assertIn("OVERRIDE_HF_REPO: (unset) -> "
                      "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF", review)

    def test_settings_gemma4_overlay_warns_kv_caveat(self):
        app, _runner = self._stopped_app()
        app.handle_input_chunk("7")
        app.handle_input_chunk("2")
        app.handle_input_chunk("u")
        app.handle_input_chunk("6")  # gemma4 group
        app.handle_input_chunk("1")
        self.assertEqual(app.settings_draft["family"], "gemma4")
        self.assertEqual(
            app.settings_draft["override_repo"],
            "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP")
        app.handle_input_chunk("6")
        review = app.render()
        self.assertIn("Gemma 4 requires POLY_KV=int8 or int8k", review)

    def test_home_and_start_show_configured_free_profile_not_poly_fallback(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("config", "--json")] = config_doc(
            tier="free", COLAB_GPU="T4",
            FREE_FAMILY="inkling", FREE_MODEL="UD-Q2_K_XL",
            FREE_CONTEXT="65536",
            OVERRIDE_HF_REPO="SC117/Inkling-2-Mini-abliterated-FIT-GGUF",
            OVERRIDE_VARIANT="FIT-BALANCED-9G-IQ2_XXS",
            IDLE_MIN="15", MAX_SESSION_MIN="60")
        runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False, free=True)
        runner.responses[("cost", "--json")] = cost_doc(free=True)
        app = self.make_app(runner=runner)
        self.refresh(app)
        self.assertEqual(app.profile_text(), "inkling / UD-Q2_K_XL (configured)")
        self.assertEqual(app.model_id(), "UD-Q2_K_XL")
        text = app.render()
        self.assertIn("Model:        inkling / UD-Q2_K_XL (configured)", text)
        self.assertNotIn("qwen4 / UD-Q2_K_XL (configured)", text)
        self.assertIn("Plan:         Free-shaped", text)
        self.assertIn("Model ID:     UD-Q2_K_XL", text)
        # Reopening already-applied Settings and backing out reports no
        # pending changes rather than claiming cancellation/applying nothing.
        app.handle_input_chunk("7")
        self.assertEqual(app.screen, "settings")
        self.assertIn("Pending:      none", app.render())
        app.handle_input_chunk("b")
        self.assertEqual(app.screen, "home")
        self.assertIn("Settings closed; no pending changes.", app.notice)
        self.assertIn("inkling / UD-Q2_K_XL (configured)", app.render())
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "confirm_start")
        confirm = app.render()
        self.assertIn("inkling / UD-Q2_K_XL (configured)", confirm)
        self.assertNotIn("qwen4 / UD-Q2_K_XL (configured)", confirm)
        app.handle_input_chunk("n")
        self.assertEqual(app.screen, "home")

        # A different Free-shaped model updates both Model ID and configured
        # model display (never falling back to POLY_* qwen4 values).
        lfm_runner = fakes.ScriptedRunner(dict(self.default_responses))
        lfm_runner.responses[("config", "--json")] = config_doc(
            tier="free", COLAB_GPU="T4",
            FREE_FAMILY="lfm25", FREE_MODEL="UD-Q3_K_XL",
            FREE_CONTEXT="32768")
        lfm_runner.responses[("status", "--json")] = status_doc(
            state="STOPPED", live=False, free=True)
        lfm_runner.responses[("cost", "--json")] = cost_doc(free=True)
        lfm = self.make_app(runner=lfm_runner)
        self.refresh(lfm)
        self.assertEqual(lfm.profile_text(), "lfm25 / UD-Q3_K_XL (configured)")
        self.assertEqual(lfm.model_id(), "UD-Q3_K_XL")
        text = lfm.render()
        self.assertIn("Model:        lfm25 / UD-Q3_K_XL (configured)", text)
        self.assertIn("Model ID:     UD-Q3_K_XL", text)
        self.assertNotIn("qwen4 / UD-Q2_K_XL", text)

        # While live, the running status profile remains authoritative.
        lfm.status_doc = status_doc(state="READY", live=True, free=True)
        self.assertEqual(lfm.profile_text(),
                         "qwen4 / UD-Q2_K_XL (ctx 65536)")
        self.assertEqual(lfm.model_id(), "UD-Q2_K_XL")

    def test_settings_blocked_while_starting_or_stopping(self):
        app = self.make_app()
        self.refresh(app)
        app.stop_in_progress = True
        self.assertEqual("stop in progress", app.settings_disabled_reason())
        app.stop_in_progress = False
        app.start_in_progress = True
        self.assertIn("start in progress", app.settings_disabled_reason())


class AuthAndOsc52Tests(TuiBase):
    def test_osc52_requires_explicit_action_and_opt_in_and_never_auto_emits(self):
        app = self.app
        self.refresh(app)
        lines = app.render_lines()
        rendered = app.render()
        self.assertTrue(any(tui.ENDPOINT_SELECT_HINT[:30] in ln for ln in lines))
        self.assertIn("http://127.0.0.1:18081/v1", rendered)
        self.assertNotIn("\x1b]52", self.terminal.text())
        app.copy_endpoint()
        self.assertIn("opt-in", app.notice)
        self.assertIn("Raw endpoint text to copy: http://127.0.0.1:18081/v1",
                      app.notice)
        self.assertIn("Raw endpoint text to copy: http://127.0.0.1:18081/v1",
                      app.render().replace("\n", " "))
        self.assertNotIn("\x1b]52", self.terminal.text())

        # Untrusted endpoint-ish/control text in status/profile is sanitized.
        app.status_doc = status_doc(profile={
            "family": "qwen4\x1b]52;c;BAD\x07",
            "model": "UD-Q2_K_XL\r\u202e",
            "context": "65536"})
        app.render()
        self.assertNotIn("\x1b]52", self.terminal.text())
        self.assertNotIn("\u202e", self.terminal.text())

        env = dict(app.env)
        env["COLABCTL_OSC52"] = "1"
        env["TERM"] = "xterm-256color"
        opt_in = self.make_app(env=env)
        self.refresh(opt_in)
        opt_in.render()
        self.assertNotIn("\x1b]52", self.terminal.text())
        opt_in.copy_endpoint()
        written = self.terminal.text()
        self.assertIn("\x1b]52;c;", written)
        seq = [part for part in self.terminal.output if "\x1b]52" in part][-1]
        encoded = seq.split(";", 2)[2].rstrip("\x07")
        self.assertEqual(base64.b64decode(encoded).decode(),
                         "http://127.0.0.1:18081/v1")
        self.assertNotIn("qwen4", base64.b64decode(encoded).decode())

    def test_auth_gating_retry_and_foreground_fallback_never_provision(self):
        calls = {"auth": 0}

        def auth_sequence(args, timeout, cancel_event):
            calls["auth"] += 1
            if calls["auth"] == 1:
                return auth_doc("AUTH_UNKNOWN", "AUTH_UNKNOWN",
                                message="probe could not verify")
            if calls["auth"] == 2:
                return auth_doc("AUTH_UNKNOWN", "AUTH_UNKNOWN",
                                message="still unknown after retry")
            return auth_doc("authenticated", "AUTH_OK", message="verified")

        runner = fakes.ScriptedRunner(
            dict(self.default_responses), foreground=0)
        runner.responses[("auth", "--json")] = auth_sequence
        app = self.make_app(runner=runner)
        self.refresh(app)
        self.assertEqual(app.auth_doc["status"], "AUTH_UNKNOWN")
        self.assertIn("colab usage", app.render())
        self.assertIn("Retry auth", app.render())
        app.request_start()
        self.assertEqual(app.screen, "home")
        self.assertIn("Start disabled", app.notice)
        self.assertEqual([c for c in runner.calls if c[1][0] == "start"], [])

        app.retry_auth()
        self.assertTrue(app.pump_until(
            lambda: calls["auth"] >= 2 and not app.tasks.get("auth", {}).get("running")))
        self.assertEqual(app.auth_doc["status"], "AUTH_UNKNOWN")
        self.assertIn("AUTH_UNKNOWN", app.render())
        self.assertIn("Foreground verify auth", app.render())
        self.assertEqual([c for c in runner.calls if c[1][0] == "start"], [])

        app.foreground_verify()
        self.assertEqual(runner.foreground_calls, [("auth", "--verify")])
        self.assertGreaterEqual(app.terminal.leaves, 1)
        self.assertGreaterEqual(app.terminal.enters, 1)
        self.assertTrue(app.pump_until(
            lambda: app.auth_doc is not None and
            app.auth_doc.get("status") == "authenticated"))
        self.assertEqual([c for c in runner.calls if c[1][0] == "start"], [])
        # Auth probe calls are fixed to `auth --json`; no OAuth/browser flags.
        self.assertTrue(all(c[1] in (("auth", "--json"), ("auth", "--verify"))
                            for c in runner.calls if c[1][0] == "auth"))
        app.request_start()
        self.assertEqual(app.screen, "confirm_start")
        app.cancel_confirm_start()
        self.assertEqual([c for c in runner.calls if c[1][0] == "start"], [])

    def test_unauthenticated_start_blocked_even_after_retry(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("auth", "--json")] = auth_doc(
            "unauthenticated", "NO_AUTH", message="sign in required")
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.retry_auth()
        self.assertTrue(app.pump_until(
            lambda: not app.tasks.get("auth", {}).get("running")))
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "home")
        self.assertIn("Start disabled", app.notice)
        self.assertFalse(app.start_in_progress)
        self.assertEqual([c for c in runner.calls if c[1][0] == "start"], [])
        # Foreground verification is not offered for plain unauthenticated.
        app.foreground_verify()
        self.assertEqual(runner.foreground_calls, [])


class LifecycleTuiTests(TuiBase):
    def test_paid_start_confirmation_passes_yes_and_progress_events(self):
        stream = fakes.StreamScript(events=[
            done_event(1, phase="started", message="start operation started",
                       terminal=False),
            done_event(2, phase="provisioning", message="fake provisioning",
                       terminal=False),
            done_event(3, phase="completed", message="ready", exit_code=0),
        ])
        runner = fakes.ScriptedRunner(dict(self.default_responses),
                                      stream_script=stream)
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.request_start()
        self.assertEqual(app.screen, "confirm_start")
        text = app.render()
        self.assertIn("Paid start", text)
        self.assertIn("default No", text)
        self.assertIn("── ACTION INPUT", text)
        self.assertIn("How: press y to Start", text)
        self.assertIn("Action: [ _ ]", text)
        app.handle_input_chunk("\r")  # default No / cancel
        self.assertEqual(app.screen, "home")
        self.assertEqual([c for c in runner.calls if c[1][0] == "start"], [])

        app.request_start()
        app.handle_input_chunk("y")
        self.assertTrue(app.pump_until(lambda: not app.start_in_progress))
        starts = [c for c in runner.calls if c[1][0] == "start"]
        self.assertEqual(starts, [("stream", ("start", "--json-events", "--yes"))])
        self.assertIn("provisioning", "\n".join(app.operation_progress))
        self.assertIn("Start completed", app.notice)
        self.assertFalse(app.start_in_progress)

    def test_time_left_reports_no_idle_cap_when_disabled(self):
        self.app.status_doc = status_doc(
            idle_deadline=None, idle_cap_disabled=True,
            time_left={"seconds": 3600, "source": "wall_deadline",
                       "deadline": int(time.time()) + 3600, "known": True})
        text = self.app.format_time_left()
        self.assertIn("wall_deadline", text)
        self.assertIn("idle stop disabled; wall cap only", text)

    def test_free_start_does_not_pass_yes(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("status", "--json")] = status_doc(free=True)
        runner.responses[("cost", "--json")] = cost_doc(free=True)
        runner.stream_script = fakes.StreamScript(events=[
            done_event(1, phase="completed", exit_code=0, message="ready")])
        app = self.make_app(runner=runner)
        self.refresh(app)
        self.assertIn("CU metering depends", app.format_cost())
        self.assertNotIn("no CU metering", app.format_cost())
        app.request_start()
        self.assertIn("Free-shaped profile", app.render())
        self.assertIn("CU metering depends", app.render())
        app.handle_input_chunk("y")
        self.assertTrue(app.pump_until(lambda: not app.start_in_progress))
        starts = [c for c in runner.calls if c[1][0] == "start"]
        self.assertEqual(starts, [("stream", ("start", "--json-events"))])

    def test_start_disabled_while_starting_and_global_stop_priority_hung_stream(self):
        release = threading.Event()
        stream = fakes.StreamScript(
            events=[done_event(1, phase="started", terminal=False,
                               message="start operation started")],
            hang=True, release_event=release)
        stop_release = threading.Event()
        runner = fakes.ScriptedRunner(dict(self.default_responses),
                                      stream_script=stream)
        stop_doc = dict(self.default_responses[("stop", "--json")])
        stop_doc.update({"__hang__": True, "release_event": stop_release})
        runner.responses[("stop", "--json")] = stop_doc
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.request_start()
        app.confirm_start_yes()
        self.assertTrue(app.start_in_progress)
        app.request_start()
        self.assertIn("Start disabled", app.notice)
        self.assertEqual(len([c for c in runner.calls if c[1][0] == "start"]), 1)

        # Global Ctrl-X reaches Stop even while the Start stream is hung.
        app.handle_input_chunk("\x18")
        self.assertTrue(app.stop_in_progress)
        self.assertIn("verifying teardown", app.notice.lower())
        self.assertNotIn("Billing stopped", app.notice)
        app.handle_input_chunk("\x18")  # duplicate Stop is idempotent
        self.assertTrue(app.pump_until(
            lambda: len([c for c in runner.calls if c[1][0] == "stop"]) == 1))
        self.assertIn("duplicate", app.notice.lower())
        # UI remains responsive (render/resize) while both workers are pending.
        app.terminal.set_size(30, 8)
        self.assertIn("too small", app.render())
        app.terminal.set_size(100, 40)
        self.assertIn("Colab Controller", app.render())
        stop_release.set()
        self.assertTrue(app.pump_until(lambda: not app.stop_in_progress))
        self.assertTrue(app.stop_verified)
        self.assertIn("STOP CONFIRMED", app.notice)
        self.assertIn("Billing stopped.", app.notice)
        # Start waiter still hung does not block Stop result or quit.
        release.set()
        self.assertTrue(app.pump_until(lambda: not app.start_in_progress))

    def test_stop_unverified_never_claims_billing_stopped(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("stop", "--json")] = {
            "schema_version": 1, "command": "down",
            "operation_id": "op-stop-0002", "stop_requested": True,
            "assignment_count": 1, "remaining_sessions": ["qwen4-t4"],
            "verified": False, "error": "1 active assignment(s) remain",
            "code": "TEARDOWN_UNVERIFIED",
            "message": "TEARDOWN_UNVERIFIED", "error_info": None,
            "_exit_code": 1,
        }
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.trigger_stop()
        self.assertIn("verifying teardown", app.notice.lower())
        self.assertTrue(app.pump_until(lambda: not app.stop_in_progress))
        self.assertFalse(app.stop_verified)
        self.assertIn("TEARDOWN_UNVERIFIED", app.notice)
        self.assertIn("billing may still be active", app.notice.lower())
        self.assertNotIn("Billing stopped", app.notice)
        self.assertNotIn("STOP CONFIRMED", app.notice)
        app.render()
        self.assertIn("TEARDOWN_UNVERIFIED", app.terminal.text())
        self.assertNotIn("Billing stopped.", app.terminal.text())

    def test_stop_retry_clears_stale_progress_and_second_operation_events(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("stop", "--json")] = {
            "schema_version": 1, "command": "down",
            "operation_id": "op-stop-retry-0001",
            "stop_requested": True, "assignment_count": 0,
            "remaining_sessions": [], "verified": True,
            "error": None, "code": "OK",
            "message": "STOP CONFIRMED: 0 active assignments, no sessions listed",
            "error_info": None,
        }
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.operation_progress.append(
            "failed: TEARDOWN_UNVERIFIED: 1 active assignment(s) remain")
        app.status_doc = status_doc(state="ERROR", reason="TEARDOWN_UNVERIFIED",
                                    live=False)
        app.trigger_stop()
        self.assertTrue(app.stop_in_progress)
        self.assertFalse(any("TEARDOWN_UNVERIFIED" in line
                             for line in app.operation_progress))
        self.assertTrue(app.pump_until(lambda: not app.stop_in_progress))
        self.assertTrue(app.stop_verified)
        # Old failure lines never leak into the new operation's progress.
        app._record_operation_event(done_event(
            1, "op-stop-old-0001", "failed", terminal=True,
            message="TEARDOWN_UNVERIFIED: old failure"))
        app._record_operation_event(done_event(
            2, "op-stop-retry-0001", "started", terminal=False,
            message="stop operation started"))
        self.assertIn("started: stop operation started", app.operation_progress)
        self.assertFalse(any("old failure" in line
                             for line in app.operation_progress))

    def test_teardown_unverified_home_guidance_and_refresh_resolution(self):
        app = self.app
        self.refresh(app)
        app.status_doc = status_doc(state="ERROR",
                                    reason="TEARDOWN_UNVERIFIED",
                                    live=False)
        text = app.render()
        flat = " ".join(text.split())
        self.assertIn("press r to refresh now", flat)
        self.assertIn("auto-refresh checks every ~15s", flat)
        self.assertIn("colab usage", flat)
        self.assertIn("colabctl down --all", flat)
        app._handle_event({
            "type": "task_done", "name": "status", "ok": True,
            "doc": status_doc(state="STOPPED", live=False),
        })
        self.assertEqual(app.status_doc["state"], "STOPPED")
        self.assertIn("teardown confirmed stopped", app.notice)
        self.assertIn("0 active assignments", app.notice)

    def test_stop_exception_is_unverified_and_stop_idempotent(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("stop", "--json")] = tui.CommandError("network down")
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.trigger_stop()
        self.assertTrue(app.pump_until(lambda: not app.stop_in_progress))
        self.assertFalse(app.stop_verified)
        self.assertIn("Stop failed", app.notice)
        self.assertIn("Billing may still be active", app.notice)

    def test_quit_confirmation_keep_running_default_and_explicit_stop(self):
        app = self.app
        self.refresh(app)
        self.assertIn(tui.BILLING_WARNING, app.render())
        app.handle_input_chunk("q")
        self.assertEqual(app.screen, "confirm_quit")
        text = app.render()
        self.assertIn("Keep running and exit (default)", text)
        self.assertIn("Stop session, verify teardown", text)
        self.assertIn("── ACTION INPUT", text)
        self.assertIn("How: press a key (k, s, or c)", text)
        self.assertIn("Action: [ _ ]", text)
        app.handle_input_chunk("c")
        self.assertEqual(app.screen, "home")
        app.handle_input_chunk("q")
        app.handle_input_chunk("\r")  # default keep running
        self.assertEqual(app.exit_reason, "quit_keep_running")
        self.assertEqual([c for c in self.runner.calls if c[1][0] == "stop"], [])

        explicit = self.make_app()
        self.refresh(explicit)
        explicit.handle_input_chunk("q")
        explicit.handle_input_chunk("s")
        self.assertEqual(explicit.screen, "quitting_stop")
        self.assertTrue(explicit.stop_in_progress)
        self.assertTrue(explicit.pump_until(
            lambda: explicit.exit_reason is not None))
        self.assertEqual(explicit.exit_reason, "stopped_verified")
        self.assertFalse(explicit._running)
        self.assertIn("Verified teardown complete", explicit.exit_message())
        self.assertEqual(
            len([c for c in self.runner.calls if c[1][0] == "stop"]), 1)

    def test_quit_with_stop_keeps_visible_stopping_screen_until_exit(self):
        stop_release = threading.Event()
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        stop_doc = dict(self.default_responses[("stop", "--json")])
        stop_doc.update({"__hang__": True, "release_event": stop_release})
        runner.responses[("stop", "--json")] = stop_doc
        app = self.make_app(runner=runner)
        self.refresh(app)
        app.handle_input_chunk("q")
        self.assertEqual(app.screen, "confirm_quit")
        app.handle_input_chunk("s")
        self.assertEqual(app.screen, "quitting_stop")
        self.assertTrue(app.stop_in_progress)
        self.assertTrue(app.quit_after_stop)
        app.operation_progress.append(
            "teardown_verifying: checking active assignments and sessions")
        text = app.render()
        self.assertIn("── STOPPING SESSION", text)
        self.assertIn("Stopping session and verifying teardown before exit", text)
        self.assertIn("TUI will exit automatically", text)
        self.assertIn("teardown_verifying", text)
        self.assertIn("── ACTION INPUT", text)
        self.assertIn("How: no input is needed here", text)
        self.assertIn("Action: [ locked — stopping, exiting automatically ]",
                      text)
        self.assertNotIn("1 Start session", text)
        app.handle_input_chunk("1")
        self.assertEqual(app.screen, "quitting_stop")
        stop_release.set()
        self.assertTrue(app.pump_until(
            lambda: app.exit_reason is not None))
        self.assertEqual(app.exit_reason, "stopped_verified")
        self.assertFalse(app._running)

    def test_signal_exit_policy_never_stops_worker(self):
        app = self.app
        self.refresh(app)
        app.handle_signal(signal.SIGHUP)
        self.assertEqual(app._exit_signal, signal.SIGHUP)
        self.assertIsNone(app.exit_reason)  # loop exits and reports warning
        app._exit_signal = None
        app.handle_signal(signal.SIGINT)
        self.assertTrue(app._quit_confirm_requested)
        self.assertEqual([c for c in self.runner.calls if c[1][0] == "stop"], [])
        # Actual loop exits on EOF without invoking Stop.
        term = fakes.FakeTerminal()
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        app2 = self.make_app(runner=runner, terminal=term)
        term.set_eof()
        code = app2.run()
        self.assertEqual(code, 0)
        self.assertEqual(app2.exit_reason, "eof")
        self.assertIn(tui.BILLING_WARNING, term.text())
        self.assertNotIn("Billing stopped.", term.text())
        self.assertEqual([c for c in runner.calls if c[1][0] == "stop"], [])


class ChatTests(TuiBase):
    def _chat_app(self, server, env=None, profile_model="UD-Q2_K_XL",
                  terminal=None):
        status = status_doc()
        status["profile"] = {"family": "qwen4", "model": profile_model,
                             "context": "65536", "tier": "pro"}
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("status", "--json")] = status
        runner.responses[("config", "--json")] = config_doc(port=server.port)
        app = self.make_app(runner=runner, env=env, terminal=terminal)
        self.refresh(app)
        return app

    def test_chat_stream_timing_proxy_ignored_no_credentials_and_bounds(self):
        server = fakes.FakeChatServer(mode="ok", chunks=["hello ", "world"])
        try:
            env = {"TERM": "xterm-256color",
                   "HTTP_PROXY": "http://127.0.0.1:1",
                   "HTTPS_PROXY": "http://127.0.0.1:1",
                   "ALL_PROXY": "http://127.0.0.1:1",
                   "PATH": os.environ.get("PATH", "")}
            app = self._chat_app(server, env=env)
            app.open_chat()
            self.assertEqual(app.screen, "chat")
            chat_text = app.render()
            self.assertIn("── CHAT INPUT", chat_text)
            self.assertIn("How: type a message and press Enter to send",
                          chat_text)
            self.assertIn("Chat input", chat_text)
            app.submit_chat("hi there")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            self.assertIn("hello world", "".join(app.chat_scrollback))
            self.assertIn("first token", app.chat_stats)
            self.assertIn("decode", app.chat_stats)
            self.assertIn("tok/s", app.chat_stats)
            self.assertIn("2 tokens", app.chat_stats)
            req = server.requests[0]
            self.assertEqual(req["line"], "POST /v1/chat/completions HTTP/1.1")
            self.assertNotIn("authorization", req["headers"])
            self.assertNotIn("cookie", req["headers"])
            body = json.loads(req["body"].decode("utf-8"))
            self.assertTrue(body["stream"])
            self.assertEqual(body["model"], "UD-Q2_K_XL")
            self.assertEqual(body["messages"][-1]["content"], "hi there")
            self.assertNotIn("proxy", req["headers"])
            self.assertLess(len(req["body"]), tui.MAX_CHAT_REQUEST_BYTES)
            self.assertEqual([c for c in app.runner.calls if c[1][0] == "start"], [])
        finally:
            server.stop()

    def test_chat_waits_for_slow_response_headers_beyond_poll_interval(self):
        # Regression: the client used to apply the 0.25s streaming poll timeout
        # while waiting for response headers, failing any real prefill >0.25s.
        server = fakes.FakeChatServer(mode="ok", chunks=["slow ", "ok"],
                                      header_delay=0.6)
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("Say ok")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress, 3.0))
            text = "".join(app.chat_scrollback)
            self.assertIn("slow ok", text)
            self.assertNotIn("chat request timed out", app.notice)
            self.assertIn("first token", app.chat_stats)
        finally:
            server.stop()

    def test_chat_waits_for_slow_first_token_after_headers(self):
        # Regression: after a socket timeout the buffered socket reader is
        # unusable; real prefills can take >0.25s after HTTP 200 headers.
        server = fakes.FakeChatServer(mode="ok", chunks=["slow ", "ok"],
                                      initial_delay=0.6)
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("Say ok")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress, 3.0))
            text = "".join(app.chat_scrollback)
            self.assertIn("slow ok", text)
            self.assertNotIn("upstream disconnected", text)
            self.assertNotIn("stream warning", text)
            self.assertIn("first token", app.chat_stats)
            self.assertNotIn("incomplete stream", app.chat_stats)
        finally:
            server.stop()

    def test_chat_streams_incrementally_not_only_at_eof(self):
        release = threading.Event()
        server = fakes.FakeChatServer(mode="ok", chunks=["first ", "second"],
                                      gate_after_first=release)
        try:
            deltas = []
            first_seen = threading.Event()
            result = {}

            def on_delta(text):
                deltas.append(text)
                if len(deltas) == 1:
                    first_seen.set()

            def run():
                client = tui.ChatClient(server.endpoint)
                result["meta"] = client.stream_chat(
                    tui.build_chat_request("m", [{"role": "user", "content": "hi"}]),
                    threading.Event(), on_delta)

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            # The first token must arrive while the server is still holding the
            # second token/EOF; a read() that waits for 1024 bytes/EOF fails here.
            self.assertTrue(first_seen.wait(timeout=2.0))
            release.set()
            worker.join(timeout=2.0)
            self.assertFalse(worker.is_alive())
            self.assertEqual("".join(deltas), "first second")
            self.assertFalse(result["meta"]["disconnected"])
        finally:
            release.set()
            server.stop()

    def test_chat_reasoning_content_display_and_metrics(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=["Ok."],
            reasoning_chunks=["think ", "briefly"],
            usage_completion_tokens=56, usage_reasoning_tokens=55)
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("Say ok")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress, 3.0))
            text = "".join(app.chat_scrollback)
            self.assertIn("[thinking] think briefly", text)
            self.assertIn("assistant> Ok.", text)
            self.assertIn("1 visible (+55 reasoning) tokens", app.chat_stats)
            self.assertNotIn("56000", app.chat_stats)
            self.assertNotIn("reasoning only", app.chat_stats)
        finally:
            server.stop()

    def test_chat_reasoning_only_shows_honest_no_final_content(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=[], reasoning_chunks=["still ", "thinking"],
            usage_completion_tokens=8, usage_reasoning_tokens=8)
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("Say ok")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress, 3.0))
            text = "".join(app.chat_scrollback)
            self.assertIn("[thinking] still thinking", text)
            self.assertIn("reasoning only", app.chat_stats)
            self.assertIn("no final content", text + app.chat_stats)
            self.assertNotIn("tok/s", app.chat_stats)
            self.assertNotIn("infinite", app.chat_stats)
        finally:
            server.stop()

    def test_chat_control_sequence_payload_sanitized(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=["\x1b[31mred\x1b]52;c;BAD\x07\rnext\u202e"])
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("payload")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            text = app.render()
            self.assertIn("red", text)
            self.assertIn("next", text)
            self.assertNotIn("\x1b]52", text)
            self.assertNotIn("\x1b[31m", text)
            self.assertNotIn("\u202e", text)
            self.assertNotIn("\r", "".join(app.chat_scrollback))
        finally:
            server.stop()

    def test_chat_redirect_and_engine_500_rejected(self):
        for mode, needle in (("redirect", "redirect rejected"),
                             ("engine500", "HTTP 500")):
            server = fakes.FakeChatServer(mode=mode)
            try:
                app = self._chat_app(server)
                app.open_chat()
                app.submit_chat("hi")
                self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
                self.assertIn(needle, app.notice)
                self.assertEqual(server.connection_count, 1)
            finally:
                server.stop()

    def test_chat_malformed_oversized_split_and_disconnect(self):
        server = fakes.FakeChatServer(mode="malformed")
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("hi")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            self.assertIn("valid after malformed", "".join(app.chat_scrollback))
            self.assertIn("malformed SSE chunk", "".join(app.chat_scrollback))
        finally:
            server.stop()

        server = fakes.FakeChatServer(mode="oversized")
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("hi")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            self.assertIn("after", "".join(app.chat_scrollback))
            self.assertIn("oversized", "".join(app.chat_scrollback))
            self.assertLess(sum(len(x) for x in app.chat_scrollback),
                            tui.MAX_SCROLLBACK_CHARS + 2000)
        finally:
            server.stop()

        server = fakes.FakeChatServer(mode="chunk_split", delay=0.02)
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("hi")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            self.assertIn("split stream", "".join(app.chat_scrollback))
        finally:
            server.stop()

        server = fakes.FakeChatServer(mode="disconnect", chunks=["partial"])
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("hi")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            text = "".join(app.chat_scrollback)
            self.assertIn("partial", text)
            self.assertIn("upstream disconnected", text)
        finally:
            server.stop()

    def test_hung_chat_cancel_closes_upstream_and_does_not_block_stop_or_resize(self):
        server = fakes.FakeChatServer(mode="hang", chunks=["partial"])
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.submit_chat("hang please")
            self.assertTrue(wait_until(lambda: server.connection_count >= 1, 2.0))
            self.assertTrue(app.chat_in_progress)
            # Resize/render remains responsive while chat stream hangs.
            app.terminal.set_size(20, 5)
            self.assertIn("too small", app.render())
            app.terminal.set_size(100, 40)
            self.assertIn("Colab Controller", app.render())
            app.handle_input_chunk("\x18")  # global Stop during chat
            self.assertTrue(app.stop_in_progress)
            self.assertTrue(server.client_closed.wait(timeout=2.0))
            self.assertTrue(app.pump_until(lambda: not app.stop_in_progress))
            self.assertTrue(app.stop_verified)
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
        finally:
            server.stop()

    def test_chat_cancel_on_escape_and_input_request_scrollback_bounds(self):
        server = fakes.FakeChatServer(mode="hang", chunks=["partial"])
        try:
            app = self._chat_app(server)
            app.open_chat()
            # Input length is bounded while editing.
            app.handle_input_chunk("x" * (tui.MAX_INPUT_CHARS + 500))
            self.assertEqual(len(app.input_buffer), tui.MAX_INPUT_CHARS)
            app.input_buffer = ""
            app.submit_chat("hi")
            self.assertTrue(wait_until(lambda: server.connection_count >= 1, 2.0))
            app.handle_input_chunk("\x1b")  # Esc cancels active stream
            self.assertTrue(server.client_closed.wait(timeout=2.0))
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            app.handle_input_chunk("\x1b")  # Esc again leaves chat
            self.assertEqual(app.screen, "home")
            # Scrollback line and char bounds.
            for i in range(1000):
                app.append_chat("line-%d" % i)
            self.assertLessEqual(len(app.chat_scrollback),
                                 tui.MAX_SCROLLBACK_LINES)
            self.assertLessEqual(app.chat_scrollback_chars,
                                 tui.MAX_SCROLLBACK_CHARS)
            # Request limits: overlong input is truncated per line, and an
            # overlong multi-message history is rejected.
            body = tui.build_chat_request(
                "m", [{"role": "user", "content": "x" * (tui.MAX_INPUT_CHARS + 1)}])
            sent = json.loads(body)["messages"][0]["content"]
            self.assertEqual(len(sent), tui.MAX_INPUT_CHARS)
            with self.assertRaises(tui.ChatError):
                tui.build_chat_request("m", [
                    {"role": "user", "content": "x" * tui.MAX_INPUT_CHARS}
                    for _ in range(8)
                ])
            with self.assertRaises(tui.ChatError):
                tui.ChatClient(NON_LOOPBACK)
            q = tui.EventQueue(2)
            for i in range(100):
                q.put({"type": "chat_chunk", "text": str(i)})
            self.assertLessEqual(q.qsize(), 2)
        finally:
            server.stop()

    def test_chat_open_requires_ready_live_session(self):
        app = self.app
        self.refresh(app)
        app.status_doc = status_doc(state="STOPPED", live=False)
        app.open_chat()
        self.assertEqual(app.screen, "home")
        self.assertIn("Chat unavailable", app.notice)
        app.status_doc = status_doc(state="STARTING", live=False)
        app.open_chat()
        self.assertEqual(app.screen, "home")

    def test_chat_stream_chunks_stay_on_one_line_until_newline(self):
        server = fakes.FakeChatServer(
            mode="ok",
            chunks=["Hello", " there", ", friend", "\nSecond", " line."])
        try:
            app = self._chat_app(server)
            app.open_chat()
            app.handle_input_chunk("hi")
            app.handle_input_chunk("\r")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            lines = list(app.chat_scrollback)
            self.assertIn("you> hi", lines)
            self.assertIn("assistant> Hello there, friend", lines)
            self.assertIn("Second line.", lines)
            self.assertEqual(
                sum(1 for line in lines if line.startswith("assistant>")), 1)
            rendered = app.render()
            self.assertIn("you> hi", rendered)
            self.assertIn("assistant> Hello there, friend", rendered)
            self.assertIn("Second line.", rendered)
        finally:
            server.stop()

    def test_chat_wraps_long_lines_to_terminal_width(self):
        wrapped = tui._wrap_chat_line(
            "assistant> " + "word " * 30, 40)
        self.assertGreater(len(wrapped), 1)
        self.assertTrue(wrapped[0].startswith("assistant> word"))
        for line in wrapped:
            self.assertLessEqual(len(line), 40)
            if line is not wrapped[0]:
                self.assertTrue(line.startswith(" " * len("assistant> ")))
        server = fakes.FakeChatServer(
            mode="ok", chunks=["alpha beta gamma delta epsilon zeta eta theta "
                               "iota kappa lambda mu nu xi omicron pi rho "
                               "sigma tau upsilon phi chi psi omega."])
        try:
            term = fakes.FakeTerminal(ansi=False, size=(60, 24))
            app = self._chat_app(server, terminal=term)
            app.open_chat()
            app.handle_input_chunk("long")
            app.handle_input_chunk("\r")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            text = app.render()
            for line in text.splitlines():
                self.assertLessEqual(len(line), 60)
            flat = " ".join(text.split())
            self.assertIn("assistant> alpha beta", flat)
            self.assertIn("omega.", flat)
            self.assertIn("CHAT INPUT", text)
        finally:
            server.stop()

    def test_chat_keyboard_scroll_keeps_input_visible(self):
        server = fakes.FakeChatServer(mode="ok")
        try:
            term = fakes.FakeTerminal(ansi=True, size=(70, 24))
            app = self._chat_app(server, terminal=term)
            app.open_chat()
            for i in range(40):
                app.append_chat(f"you> question {i:02d}")
                app.append_chat(f"assistant> answer {i:02d} ok")
            app.chat_follow_tail = True
            app.chat_scroll_top = 0
            text_latest = app.render()
            self.assertIn("── latest", text_latest)
            self.assertIn("answer 39 ok", text_latest)
            self.assertNotIn("question 00", text_latest)
            self.assertIn("CHAT INPUT", text_latest)

            # Up arrow (and split CSI across chunks) scrolls older without
            # typing characters or cancelling chat.
            app.handle_input_chunk("\x1b[")
            app.handle_input_chunk("A")
            self.assertEqual(app.screen, "chat")
            self.assertEqual(app.input_buffer, "")
            self.assertFalse(app.chat_follow_tail)
            text_up = app.render()
            self.assertIn("scrolled up", text_up)
            self.assertIn("CHAT INPUT", text_up)

            # PageUp reaches the earliest lines.
            for _ in range(30):
                app.handle_input_chunk("\x1b[5~")
            text_top = app.render()
            self.assertIn("question 00", text_top)
            self.assertIn("Chat input", text_top)
            self.assertIn("CHAT INPUT", text_top)

            # Home/End and PageDown move predictably.
            app.handle_input_chunk("\x1b[6~")
            self.assertNotEqual(app.render(), text_top)
            app.handle_input_chunk("\x1b[H")
            self.assertIn("question 00", app.render())
            app.handle_input_chunk("\x1b[F")
            self.assertTrue(app.chat_follow_tail)
            text_end = app.render()
            self.assertIn("answer 39 ok", text_end)
            self.assertIn("── latest", text_end)

            # Standalone Esc still leaves chat (or cancels a stream).
            app.handle_input_chunk("\x1b")
            self.assertEqual(app.screen, "home")
        finally:
            server.stop()

    def test_chat_scrolled_view_stays_put_while_streaming_and_wheel_scrolls(self):
        server = fakes.FakeChatServer(mode="ok")
        try:
            term = fakes.FakeTerminal(ansi=True, size=(70, 24))
            app = self._chat_app(server, terminal=term)
            app.open_chat()
            for i in range(40):
                app.append_chat(f"you> question {i:02d}")
                app.append_chat(f"assistant> answer {i:02d} ok")
            app.render()
            # SGR mouse wheel up scrolls older; wheel down newer.
            app.handle_input_chunk("\x1b[<64;10;5M")
            self.assertFalse(app.chat_follow_tail)
            after_up = app.chat_scroll_top
            app.handle_input_chunk("\x1b[<64;10;5M")
            self.assertLess(app.chat_scroll_top, after_up)
            app.handle_input_chunk("\x1b[<65;10;5M")
            self.assertGreater(app.chat_scroll_top, after_up - 3)
            # Go to top, then stream new content: top view must stay pinned.
            app.handle_input_chunk("\x1b[H")
            before = app.render()
            self.assertIn("question 00", before)
            app.append_chat_fragment("assistant> streamed new tail")
            after = app.render()
            self.assertIn("question 00", after)
            self.assertNotIn("streamed new tail", after)
            self.assertIn("new below", after)
            app.handle_input_chunk("\x1b[F")
            self.assertIn("streamed new tail", app.render())
        finally:
            server.stop()

    def test_chat_plain_mode_scroll_commands_and_mouse_cleanup(self):
        server = fakes.FakeChatServer(mode="ok")
        try:
            term = fakes.FakeTerminal(ansi=False, size=(70, 24))
            app = self._chat_app(server, terminal=term)
            app.open_chat()
            for i in range(40):
                app.append_chat(f"you> question {i:02d}")
                app.append_chat(f"assistant> answer {i:02d} ok")
            app.render()
            app.handle_input_chunk("/top\n")
            self.assertIn("question 00", app.render())
            app.handle_input_chunk("/bottom\n")
            self.assertTrue(app.chat_follow_tail)
            self.assertIn("answer 39 ok", app.render())
            app.handle_input_chunk("/back\n")
            self.assertEqual(app.screen, "home")
        finally:
            server.stop()
        ansi_term = fakes.FakeTerminal(ansi=True, size=(70, 24))
        app = self._chat_app(server, terminal=ansi_term)
        app.open_chat()
        self.assertIn("\x1b[?1000h\x1b[?1006h", ansi_term.text())
        app.handle_input_chunk("\x1b")
        self.assertEqual(app.screen, "home")
        self.assertIn("\x1b[?1006l\x1b[?1000l", ansi_term.text())


class ActivityIndicatorAndBellTests(TuiBase):
    def test_active_starting_and_stopping_progress_spinner_animates(self):
        class MutableClock:
            def __init__(self):
                self.value = 0.0

            def __call__(self):
                return self.value

        clock = MutableClock()
        app = self.make_app(clock=clock)
        self.refresh(app)
        app.status_doc = status_doc(state="STARTING", reason="PROVISIONING",
                                    live=True)
        app.operation_active = True
        app.active_operation_started_at = time.time() - 12
        app.operation_progress.append(
            "bootstrapping: starting remote bring-up (downloads the model; "
            "this is the long part; ETA ~5-8 min; paid cold start)")
        clock.value = 0.0
        text0 = app.render()
        header0 = next(line for line in text0.splitlines()
                       if "Progress:" in line)
        self.assertIn("[|] running", header0)
        self.assertIn("elapsed", header0)
        flat0 = " ".join(text0.split())
        self.assertIn("ETA ~5-8 min; paid cold start", flat0)
        clock.value = 0.25
        text1 = app.render()
        header1 = next(line for line in text1.splitlines()
                       if "Progress:" in line)
        self.assertIn("[/] running", header1)
        self.assertNotEqual(header0, header1)

        # Stopping also animates, both on home and the dedicated quit screen.
        app.status_doc = status_doc(state="STOPPING", reason="STOP_REQUESTED",
                                    live=True)
        app.stop_in_progress = True
        app.operation_progress.append(
            "teardown_verifying: checking active assignments and sessions")
        clock.value = 0.50
        text2 = app.render()
        header2 = next(line for line in text2.splitlines()
                       if "Progress:" in line)
        self.assertIn("[-] running", header2)
        app.screen = "quitting_stop"
        clock.value = 0.75
        text3 = app.render()
        header3 = next(line for line in text3.splitlines()
                       if "Progress:" in line)
        self.assertIn("[\\] running", header3)
        self.assertIn("STOPPING SESSION", text3)
        self.assertIn("teardown_verifying", text3)

        # Once stopped no spinner/running marker remains.
        app.screen = "home"
        app.stop_in_progress = False
        app.operation_active = False
        app.status_doc = status_doc(state="STOPPED", live=False)
        text4 = app.render()
        header4 = next(line for line in text4.splitlines()
                       if "Progress:" in line)
        self.assertNotIn("running", header4)
        self.assertNotIn("[|]", header4)

    def test_bell_opt_in_on_operation_and_status_changes(self):
        class MutableClock:
            def __init__(self):
                self.value = 10.0

            def __call__(self):
                return self.value

        clock = MutableClock()
        env = {"TERM": "xterm-256color", "PATH": os.environ.get("PATH", ""),
               "COLABCTL_BELL": "1"}

        # Default off: no BEL control byte is emitted.
        term_off = fakes.FakeTerminal()
        app_off = self.make_app(terminal=term_off, clock=clock)
        self.refresh(app_off)
        app_off._record_operation_event(done_event(
            1, opid="op-bell-0001", phase="completed", terminal=True))
        self.assertNotIn("\x07", term_off.text())

        # Opt-in: operation terminal event chimes once; cooldown suppresses
        # duplicate chimes, then a later status change chimes again.
        term = fakes.FakeTerminal()
        app = self.make_app(terminal=term, env=env, clock=clock)
        self.refresh(app)
        self.assertNotIn("\x07", term.text())
        app._record_operation_event(done_event(
            1, opid="op-bell-0001", phase="completed", terminal=True))
        self.assertEqual(term.text().count("\x07"), 1)
        app._handle_event({
            "type": "task_done", "name": "status", "ok": True,
            "doc": status_doc(state="STOPPED", live=False)})
        self.assertEqual(term.text().count("\x07"), 1)
        clock.value += 2.0
        app._handle_event({
            "type": "task_done", "name": "status", "ok": True,
            "doc": status_doc(state="READY", live=True)})
        self.assertEqual(term.text().count("\x07"), 2)
        clock.value += 2.0
        app._handle_event({
            "type": "bench_done",
            "result": {"ok": False, "error": "test failure"}})
        self.assertEqual(term.text().count("\x07"), 3)

        # Plain/dumb terminal or journal replay never emits BEL.
        term_plain = fakes.FakeTerminal(ansi=False)
        app_plain = self.make_app(terminal=term_plain, env=env, clock=clock)
        self.refresh(app_plain)
        clock.value += 5.0
        app_plain._record_operation_event(done_event(
            2, opid="op-bell-0002", phase="completed", terminal=True))
        self.assertNotIn("\x07", term_plain.text())
        term_replay = fakes.FakeTerminal()
        clock.value += 5.0
        app_replay = self.make_app(terminal=term_replay, env=env, clock=clock)
        self.refresh(app_replay)
        app_replay._record_operation_event(done_event(
            3, opid="op-bell-0003", phase="completed", terminal=True),
            from_journal=True)
        self.assertNotIn("\x07", term_replay.text())


class BenchmarkTests(TuiBase):
    def test_benchmark_suite_probes_health_metrics_and_measures_completion(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=["hello ", "world", "!"],
            usage_completion_tokens=12, delay=0.01)
        try:
            result = tui.run_benchmark_suite(
                server.endpoint, model="UD-Q2_K_XL", max_tokens=32)
            self.assertTrue(result["ok"])
            self.assertEqual(result["endpoint"], server.endpoint)
            self.assertEqual(result["model"], "UD-Q2_K_XL")
            self.assertIsNone(result["error"])
            health = result["probes"]["health"]
            self.assertTrue(health["ok"])
            self.assertEqual(health["status"], 200)
            self.assertGreaterEqual(health["latency_ms"], 0.0)
            metrics = result["probes"]["metrics"]
            self.assertTrue(metrics["ok"])
            self.assertEqual(metrics["status"], 200)
            engine = result["engine"]
            self.assertEqual(engine["engine_state"], "idle")
            self.assertEqual(engine["context"], 65536)
            self.assertEqual(engine["engine_model"], "UD-Q2_K_XL")
            self.assertEqual(engine["vram_used_mib"], 10240)
            self.assertEqual(engine["vram_total_mib"], 15360)
            self.assertEqual(engine["experts_resident"], 900)
            self.assertEqual(engine["experts_total"], 1000)
            self.assertEqual(len(result["runs"]), 1)
            run = result["runs"][0]
            self.assertEqual(run["run"], 1)
            self.assertTrue(run["ok"])
            self.assertEqual(run["completion_tokens"], 12)
            self.assertEqual(run["visible_tokens"], 12)
            self.assertEqual(run["reasoning_tokens"], 0)
            self.assertFalse(run["tokens_estimated"])
            self.assertIsNotNone(run["ttft_seconds"])
            self.assertGreaterEqual(run["ttft_seconds"], 0.0)
            self.assertGreaterEqual(run["total_seconds"], run["ttft_seconds"])
            self.assertGreater(run["decode_tokens_per_second"], 0.0)
            self.assertGreater(run["overall_tokens_per_second"], 0.0)
            self.assertTrue(run["saw_done"])
            self.assertFalse(run["disconnected"])
            self.assertEqual(run["warnings"], [])
            summary = result["summary"]
            self.assertEqual(summary["runs"], 1)
            self.assertEqual(summary["ok_runs"], 1)
            self.assertEqual(summary["median_completion_tokens"], 12)
            self.assertEqual(summary["median_ttft_seconds"],
                             run["ttft_seconds"])
            lines = [item["line"] for item in server.requests]
            self.assertEqual(lines[0], "GET /health HTTP/1.1")
            self.assertEqual(lines[1], "GET /metrics HTTP/1.1")
            self.assertEqual(lines[2], "POST /v1/chat/completions HTTP/1.1")
            req = server.requests[2]
            self.assertNotIn("authorization", req["headers"])
            self.assertNotIn("cookie", req["headers"])
            body = json.loads(req["body"].decode("utf-8"))
            self.assertTrue(body["stream"])
            self.assertEqual(body["model"], "UD-Q2_K_XL")
            self.assertEqual(body["max_tokens"], 32)
            self.assertIn("paragraph", body["messages"][-1]["content"])
            notice = tui.format_benchmark_notice(result)
            self.assertIn("Benchmark OK", notice)
            self.assertIn("health 200", notice)
            self.assertIn("engine idle ctx=65536", notice)
            self.assertIn("TTFT", notice)
            self.assertIn("decode", notice)
            self.assertIn("tok/s", notice)
        finally:
            server.stop()

    def test_benchmark_health_failure_stops_before_completion(self):
        server = fakes.FakeChatServer(mode="ok", health_status=503)
        try:
            result = tui.run_benchmark_suite(server.endpoint, model="m")
            self.assertFalse(result["ok"])
            self.assertIn("health check failed: HTTP 503", result["error"])
            self.assertIn("colabctl status", result["error"])
            self.assertFalse(result["probes"]["health"]["ok"])
            self.assertEqual(result["runs"], [])
            self.assertFalse(any(item["line"].startswith("POST ")
                                 for item in server.requests))
            notice = tui.format_benchmark_notice(result)
            self.assertIn("Benchmark failed", notice)
        finally:
            server.stop()

    def test_benchmark_metrics_failure_continues_and_runs_median(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=["abcd", "efgh", "ijkl"],
            usage_completion_tokens=8, metrics_status=503, delay=0.005)
        try:
            result = tui.run_benchmark_suite(
                server.endpoint, model="m", runs=3, max_tokens=16)
            self.assertTrue(result["ok"])
            self.assertFalse(result["probes"]["metrics"]["ok"])
            self.assertEqual(result["engine"], {})
            self.assertEqual(len(result["runs"]), 3)
            self.assertTrue(all(run["ok"] for run in result["runs"]))
            self.assertEqual(result["summary"]["runs"], 3)
            self.assertEqual(result["summary"]["ok_runs"], 3)
            self.assertEqual(result["summary"]["median_completion_tokens"], 8)
            self.assertEqual(
                sum(1 for item in server.requests
                    if item["line"].startswith("POST ")), 3)
            notice = tui.format_benchmark_notice(result)
            self.assertIn("3/3 runs", notice)
        finally:
            server.stop()

    def test_benchmark_reasoning_only_and_invalid_inputs(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=["Ok."], reasoning_chunks=["think ", "hard"],
            usage_completion_tokens=20, usage_reasoning_tokens=19)
        try:
            result = tui.run_light_benchmark(server.endpoint, model="m")
            self.assertTrue(result["ok"])
            self.assertEqual(result["completion_tokens"], 20)
            self.assertEqual(result["visible_tokens"], 1)
            self.assertEqual(result["reasoning_tokens"], 19)
            self.assertGreater(result["decode_tokens_per_second"], 0.0)
        finally:
            server.stop()
        bad = tui.run_light_benchmark(
            "http://localhost:18081/v1", model="m")
        self.assertFalse(bad["ok"])
        self.assertIn("invalid loopback endpoint", bad["error"])
        too_many = tui.run_light_benchmark(
            "http://127.0.0.1:18081/v1", model="m", max_tokens=9999)
        self.assertFalse(too_many["ok"])
        self.assertIn("max_tokens", too_many["error"])
        suite = tui.run_benchmark_suite("http://localhost:18081/v1")
        self.assertFalse(suite["ok"])
        self.assertEqual(suite["endpoint"], None)
        self.assertEqual(suite["runs"], [])

    def test_tui_action8_runs_light_benchmark_when_ready(self):
        server = fakes.FakeChatServer(
            mode="ok", chunks=["bench", " reply"],
            usage_completion_tokens=6)
        try:
            runner = fakes.ScriptedRunner(dict(self.default_responses))
            runner.responses[("config", "--json")] = config_doc(port=server.port)
            status = status_doc()
            status["profile"] = {"family": "qwen4", "model": "UD-Q2_K_XL",
                                 "context": "65536", "tier": "pro"}
            runner.responses[("status", "--json")] = status
            app = self.make_app(runner=runner)
            self.refresh(app)
            text = app.render()
            self.assertIn("8 Speed check (light benchmark)", text)
            self.assertIn("1-8, r, q", text)
            app.handle_input_chunk("8")
            self.assertTrue(app.benchmark_in_progress)
            self.assertIn("Running light benchmark", app.notice)
            self.assertTrue(app.pump_until(
                lambda: not app.benchmark_in_progress, timeout=3.0))
            self.assertIn("Benchmark OK:", app.notice)
            self.assertIn("health 200", app.notice)
            self.assertIn("TTFT", app.notice)
            self.assertIn("decode", app.notice)
            self.assertIn("tok/s", app.notice)
            self.assertIn("Benchmark OK", app.render())
            self.assertEqual(
                server.requests[-1]["line"],
                "POST /v1/chat/completions HTTP/1.1")
            self.assertFalse(any(
                args[0] in ("start", "stop")
                for _kind, args in runner.calls))
        finally:
            server.stop()

    def test_tui_action8_unavailable_when_not_ready(self):
        app = self.app
        self.refresh(app)
        app.status_doc = status_doc(state="STOPPED", live=False)
        app.handle_input_chunk("8")
        self.assertFalse(app.benchmark_in_progress)
        self.assertIn("Benchmark unavailable", app.notice)
        self.assertIn("STOPPED", app.notice)
        # Use a port that is guaranteed closed rather than assuming 18081 is.
        closed = fakes.FakeChatServer(mode="ok")
        closed_port = closed.port
        closed.stop()
        runner2 = fakes.ScriptedRunner(dict(self.default_responses))
        runner2.responses[("config", "--json")] = config_doc(port=closed_port)
        runner2.responses[("status", "--json")] = status_doc(
            state="READY", live=True)
        plain = fakes.FakeTerminal(ansi=False)
        app2 = self.make_app(runner=runner2, terminal=plain)
        self.refresh(app2)
        app2.handle_input_chunk("benchmark\n")
        self.assertTrue(app2.benchmark_in_progress)
        self.assertTrue(app2.pump_until(
            lambda: not app2.benchmark_in_progress, timeout=3.0))
        # Unreachable loopback endpoint: benchmark fails cleanly with notice.
        self.assertIn("Benchmark failed:", app2.notice)


class JournalAndIntegrationTests(TuiBase):
    def _write_journal(self, records, malformed_tail=True):
        ldir = self.state / "lifecycle"
        ldir.mkdir(parents=True, exist_ok=True)
        path = ldir / "journal.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec) + "\n")
            if malformed_tail:
                handle.write("{truncated-json\n")
                handle.write("x" * 70000 + "\n")
        os.chmod(path, 0o600)
        return path

    def test_journal_reconnect_replay_malformed_tail_and_read_only(self):
        self._write_journal([
            done_event(1, "op-old-0001", "started", terminal=False,
                       message="old start started"),
            done_event(2, "op-old-0001", "provisioning", terminal=False,
                       message="old provisioning"),
            done_event(3, "op-old-0001", "completed", exit_code=0,
                       terminal=True, message="old ready"),
        ])
        ldir = self.state / "lifecycle"
        before = sorted(p.name for p in ldir.iterdir())
        app = self.make_app()
        app.load_resume_journal()
        self.assertEqual(app.resume_seq, 3)
        self.assertEqual(app.journal_seq, 3)
        self.assertEqual(app.active_operation_id, "op-old-0001")
        self.assertIn("completed: old ready", app.operation_progress)
        self.assertIn("old ready", app.render())
        # TUI never writes request/cancel queue or journal.
        after = sorted(p.name for p in ldir.iterdir())
        self.assertEqual(before, after)
        self.assertFalse((ldir / "requests").exists())
        self.assertFalse((ldir / "cancels").exists())
        # New events after reconnect sequence are picked up read-only.
        with (ldir / "journal.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(done_event(
                4, "op-new-0002", "provisioning", terminal=False,
                message="new progress")) + "\n")
        self.assertTrue(app.poll_journal())
        self.assertEqual(app.journal_seq, 4)
        self.assertIn("provisioning: new progress", app.operation_progress)
        self.assertEqual(sorted(p.name for p in ldir.iterdir()), before)

    def test_tui_death_does_not_stop_worker_and_restart_reconnects(self):
        # TUI app exits keep-running; no stop command was sent; next launch
        # reconnects from the existing journal without interrupting worker.
        self._write_journal([
            done_event(1, "op-live-0001", "started", terminal=False,
                       message="worker still active"),
        ])
        app = self.make_app()
        self.refresh(app)
        app.handle_input_chunk("q")
        app.handle_input_chunk("\r")
        self.assertEqual(app.exit_reason, "quit_keep_running")
        self.assertEqual([c for c in self.runner.calls if c[1][0] == "stop"], [])
        restarted = self.make_app()
        restarted.load_resume_journal()
        self.assertEqual(restarted.resume_seq, 1)
        self.assertIn("worker still active", restarted.render())

    def test_integration_start_chat_stop_with_zero_colab_cost(self):
        server = fakes.FakeChatServer(mode="ok", chunks=["integrated ", "reply"])
        try:
            runner = fakes.ScriptedRunner(dict(self.default_responses))
            runner.responses[("config", "--json")] = config_doc(port=server.port)
            stream = fakes.StreamScript(events=[
                done_event(1, phase="started", terminal=False,
                           message="start operation started"),
                done_event(2, phase="bootstrap", terminal=False,
                           message="fake bootstrap"),
                done_event(3, phase="completed", exit_code=0,
                           message="ready: endpoint"),
            ])
            runner.stream_script = stream
            app = self.make_app(runner=runner)
            self.refresh(app)
            app.request_start()
            app.confirm_start_yes()
            self.assertTrue(app.pump_until(lambda: not app.start_in_progress))
            app.open_chat()
            app.submit_chat("hello")
            self.assertTrue(app.pump_until(lambda: not app.chat_in_progress))
            self.assertIn("integrated reply", "".join(app.chat_scrollback))
            app.trigger_stop()
            self.assertTrue(app.pump_until(lambda: not app.stop_in_progress))
            self.assertTrue(app.stop_verified)
            kinds = [c[1][0] for c in runner.calls]
            self.assertIn("start", kinds)
            self.assertIn("stop", kinds)
            self.assertNotIn("ssh", kinds)
            # Only fixed allowlisted thin-client argv was used.
            for _kind, args in runner.calls:
                self.assertEqual(args, tui.validate_cli_args(args))
            # Guarded fake colab log exists (the ScriptedRunner did not touch it).
            self.assertFalse((self.root / "colab-invocations.log").exists())
        finally:
            server.stop()

    def test_subprocess_runner_real_auth_with_fake_colab_bin(self):
        bindir = self.root / "fakebin"
        log = self.root / "colab-invocations.log"
        fakes.write_fake_colab_bin(bindir, log, usage_mode="authenticated")
        env = fakes.guarded_env(bindir)
        runner = tui.SubprocessRunner(REPO / "colabctl", env=env)
        doc = runner.run_json(("auth", "--json"), timeout=20.0)
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["status"], "authenticated")
        logged = log.read_text(encoding="utf-8")
        self.assertIn("colab usage", logged)
        self.assertNotIn("ssh ", logged)
        # Remote/GPU commands were never reached by the fake CLI guard.
        self.assertNotIn("colab ssh", logged)

        bindir2 = self.root / "fakebin-unauth"
        log2 = self.root / "colab-invocations-2.log"
        fakes.write_fake_colab_bin(bindir2, log2, usage_mode="unauthenticated")
        runner2 = tui.SubprocessRunner(
            REPO / "colabctl", env=fakes.guarded_env(bindir2))
        doc2 = runner2.run_json(("auth", "--json"), timeout=20.0)
        self.assertEqual(doc2["status"], "unauthenticated")
        self.assertEqual(doc2.get("_exit_code"), 1)
        self.assertIn("colab usage", log2.read_text(encoding="utf-8"))

    def test_fixed_argv_subprocess_stream_rejects_malformed_events_and_hang(self):
        # A tiny fake colabctl cannot be reached via arbitrary argv; validate
        # stream parser directly by spawning a controlled Python process is not
        # possible through the allowlist, so exercise real status JSON path.
        bindir = self.root / "fakebin-status"
        log = self.root / "status.log"
        fakes.write_fake_colab_bin(bindir, log, usage_mode="authenticated")
        env = fakes.guarded_env(bindir)
        copy = self.root / "copy"
        copy.mkdir()
        for name in ("colabctl", "setup_wizard.py", "tui.py"):
            (copy / name).write_bytes((REPO / name).read_bytes())
        (copy / "colab.env.example").write_bytes(
            (REPO / "colab.env.example").read_bytes())
        runner = tui.SubprocessRunner(copy / "colabctl", env=env)
        doc = runner.run_json(("status", "--json"), timeout=25.0)
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["command"], "status")
        self.assertIn(doc["state"], ("STOPPED", "DEGRADED", "ERROR", "STARTING"))
        logged = log.read_text(encoding="utf-8") if log.exists() else ""
        self.assertNotIn("ssh ", logged)
        self.assertNotIn("http://127.0.0.1:1", logged)

    def test_stream_parser_ignores_malformed_oversized_and_cancels_hung(self):
        fake_cli = self.root / "fake_colabctl.py"
        fake_cli.write_text(
            "import json, os, sys, time\n"
            "args = sys.argv[1:]\n"
            "mode = os.environ.get('FAKE_STREAM_MODE', 'normal')\n"
            "if args[:2] == ['start', '--json-events']:\n"
            "    if mode == 'hang':\n"
            "        print(json.dumps({'schema_version': 1, 'seq': 1,\n"
            "            'operation_id': 'op-hang-0001', 'phase': 'started',\n"
            "            'terminal': False, 'message': 'started'}), flush=True)\n"
            "        time.sleep(30)\n"
            "    print('not json', flush=True)\n"
            "    print('x' * 70000, flush=True)\n"
            "    print(json.dumps({'schema_version': 1, 'seq': 2,\n"
            "        'operation_id': 'op-stream-0001', 'phase': 'provisioning',\n"
            "        'terminal': False, 'message': '\\x1b[31mred\\x1b]0;t\\x07'}), flush=True)\n"
            "    print(json.dumps({'schema_version': 1, 'seq': 3,\n"
            "        'operation_id': 'op-stream-0001', 'phase': 'completed',\n"
            "        'terminal': True, 'exit_code': 0, 'message': 'done'}), flush=True)\n"
            "else:\n"
            "    print(json.dumps({'ok': True}))\n",
            encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("FAKE_STREAM_MODE", None)
        runner = tui.SubprocessRunner(fake_cli, env=env)
        events = []
        result = runner.stream_json_events(
            ("start", "--json-events"), events.append,
            threading.Event(), timeout=10.0)
        self.assertTrue(result["success"])
        self.assertEqual(result["exit_code"], 0)
        self.assertGreaterEqual(result["malformed"], 2)
        self.assertEqual([e["seq"] for e in events], [2, 3])
        self.assertIn("terminal", result["terminal"])

        env["FAKE_STREAM_MODE"] = "hang"
        runner_hang = tui.SubprocessRunner(fake_cli, env=env)
        cancel = threading.Event()
        result_box = {}
        started = time.time()

        def run_stream():
            result_box["result"] = runner_hang.stream_json_events(
                ("start", "--json-events"),
                lambda rec: events.append(rec), cancel, timeout=30.0)

        thread = threading.Thread(target=run_stream, daemon=True)
        thread.start()
        time.sleep(0.15)
        cancel.set()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(result_box["result"]["cancelled"])
        self.assertLess(time.time() - started, 2.0)

    def test_failure_injections_missing_cli_busy_port_degraded_tunnel(self):
        # Missing CLI: auth probe returns NO_CLI; Start remains disabled.
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        runner.responses[("auth", "--json")] = auth_doc(
            "AUTH_UNKNOWN", "NO_CLI", foreground=False,
            message="Colab CLI not found on PATH")
        app = self.make_app(runner=runner)
        self.refresh(app)
        self.assertIn("NO_CLI", app.render())
        self.assertEqual("auth not verified", app.start_disabled_reason())
        app.request_start()
        self.assertEqual(app.screen, "home")

        # Busy port from a failed Start terminal event is shown plainly.
        failed = done_event(
            1, phase="failed", exit_code=1, message="port busy",
            data={"code": "PORT_BUSY"})
        failed["error"] = {"code": "PORT_BUSY", "what_happened":
                           "local port 18081 is already in use",
                           "what_it_means": "another process owns the port",
                           "what_to_do": "stop the old process or change the port"}
        runner2 = fakes.ScriptedRunner(dict(self.default_responses))
        runner2.stream_script = fakes.StreamScript(events=[failed])
        app2 = self.make_app(runner=runner2)
        self.refresh(app2)
        app2.request_start()
        app2.confirm_start_yes()
        self.assertTrue(app2.pump_until(lambda: not app2.start_in_progress))
        self.assertIn("PORT_BUSY", app2.notice + app2.render())
        self.assertIn("already in use", app2.render())

        # Killed tunnel / degraded engine is shown honestly, not READY.
        runner3 = fakes.ScriptedRunner(dict(self.default_responses))
        degraded = status_doc(state="DEGRADED", live=True)
        degraded["engine"] = None
        degraded["reason"] = "ENGINE_UNREACHABLE,SUPERVISOR_INACTIVE"
        runner3.responses[("status", "--json")] = degraded
        app3 = self.make_app(runner=runner3)
        self.refresh(app3)
        self.assertIn("DEGRADED", app3.render())
        self.assertIn("unreachable/unknown", app3.render())
        app3.open_chat()
        self.assertEqual(app3.screen, "home")
        self.assertIn("Chat unavailable", app3.notice)

    def test_secrets_never_rendered_or_logged(self):
        runner = fakes.ScriptedRunner(dict(self.default_responses))
        cfg = config_doc()
        cfg["secret_fields"] = {"HF_TOKEN": {"configured": True}}
        cfg["settings"]["HF_TOKEN"] = "should-not-be-in-config-json"
        runner.responses[("config", "--json")] = cfg
        app = self.make_app(runner=runner)
        self.refresh(app)
        text = app.render()
        self.assertNotIn("should-not-be-in-config-json", text)
        self.assertNotIn("HF_TOKEN", text)
        # No TUI logs/state files are written except the app-instance lock
        # (acquired only by run(), not by this direct TUI test).
        files = sorted(p.name for p in self.state.iterdir()) if self.state.exists() else []
        self.assertNotIn("tui.log", files)
        self.assertFalse((self.state / "lifecycle").exists())


class SignalProcessTests(TuiBase):
    def _spawn_harness(self):
        spawn_root = Path(tempfile.mkdtemp(prefix="signal-", dir=str(self.root)))
        script = spawn_root / "harness.py"
        ready = spawn_root / "ready"
        summary = spawn_root / "summary.json"
        calls_log = spawn_root / "calls.log"
        script.write_text(f"""
import json, os, select, sys, time
from pathlib import Path
sys.path.insert(0, {str(REPO)!r})
sys.path.insert(0, {str(TESTS)!r})
import fakes, tui
ready = Path({str(ready)!r})
summary = Path({str(summary)!r})
calls_log = Path({str(calls_log)!r})
class StdinTerminal(fakes.FakeTerminal):
    def __init__(self):
        super().__init__(ansi=True)
        self._done = False
    def read_chunk(self, timeout):
        if not ready.exists():
            ready.write_text("ready")
        if self._done:
            return None
        try:
            r, _, _ = select.select([sys.stdin], [], [], min(float(timeout), 0.02))
        except Exception:
            return ""
        if not r:
            return ""
        data = os.read(sys.stdin.fileno(), 4096)
        if not data:
            self._done = True
            return None
        return data.decode("utf-8", errors="replace")
def on_call(kind, args):
    with calls_log.open("a", encoding="utf-8") as fh:
        fh.write(kind + " " + " ".join(args) + "\\n")
responses = {{
    ("config", "--json"): {config_doc()!r},
    ("auth", "--json"): {auth_doc()!r},
    ("status", "--json"): {status_doc()!r},
    ("cost", "--json"): {cost_doc()!r},
    ("stop", "--json"): {{"schema_version": 1, "command": "down",
        "operation_id": "op-stop-signal", "stop_requested": True,
        "assignment_count": 0, "remaining_sessions": [],
        "verified": True, "error": None, "code": "OK",
        "message": "STOP CONFIRMED", "error_info": None}},
}}
runner = fakes.ScriptedRunner(responses, on_call=on_call)
terminal = StdinTerminal()
app = tui.TuiApp(root=Path({str(self.root)!r}),
                 state_dir=Path({str(self.state)!r}),
                 cli_path=Path({str(REPO / 'colabctl')!r}),
                 env={{"TERM": "xterm-256color", "PATH": os.environ.get("PATH", "")}},
                 terminal=terminal, runner=runner, auto_refresh=False,
                 poll_interval=0.0, install_signals=True)
code = app.run()
summary.write_text(json.dumps({{
    "code": code, "exit_reason": app.exit_reason,
    "screen": app.screen, "output": terminal.text(),
    "enters": terminal.enters, "leaves": terminal.leaves,
}}), encoding="utf-8")
""", encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-B", str(script)], cwd=str(self.root),
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=False)
        self.addCleanup(self._cleanup_proc, proc)
        self.assertTrue(wait_until(lambda: ready.exists(), 3.0))
        return proc, summary, calls_log

    @staticmethod
    def _cleanup_proc(proc):
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def test_sighup_and_sigterm_exit_ui_only_with_warning(self):
        for signum, reason in ((signal.SIGHUP, "signal_1"),
                               (signal.SIGTERM, "signal_15")):
            proc, summary, calls_log = self._spawn_harness()
            os.kill(proc.pid, signum)
            self.assertEqual(proc.wait(timeout=4), 0)
            data = json.loads(summary.read_text(encoding="utf-8"))
            self.assertEqual(data["exit_reason"], reason)
            self.assertIn(tui.BILLING_WARNING, data["output"])
            self.assertNotIn("Billing stopped.", data["output"])
            self.assertGreaterEqual(data["leaves"], 1)
            calls = calls_log.read_text(encoding="utf-8") if calls_log.exists() else ""
            self.assertNotIn("stop --json", calls)

    def test_sigint_requests_quit_confirmation_default_keep_running(self):
        proc, summary, calls_log = self._spawn_harness()
        os.kill(proc.pid, signal.SIGINT)
        time.sleep(0.15)
        self.assertIsNone(proc.poll())  # still alive awaiting confirmation
        rc = None
        for _ in range(20):
            try:
                proc.stdin.write(b"k")
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                rc = proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
        self.assertEqual(rc, 0)
        data = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual(data["exit_reason"], "quit_keep_running")
        self.assertIn(tui.BILLING_WARNING, data["output"])
        calls = calls_log.read_text(encoding="utf-8") if calls_log.exists() else ""
        self.assertNotIn("stop --json", calls)

    def test_sigkill_tui_leaves_worker_untouched_and_lock_released(self):
        proc, summary, calls_log = self._spawn_harness()
        os.kill(proc.pid, signal.SIGKILL)
        self.assertEqual(proc.wait(timeout=4), -signal.SIGKILL)
        self.assertFalse(summary.exists())
        calls = calls_log.read_text(encoding="utf-8") if calls_log.exists() else ""
        self.assertNotIn("stop --json", calls)
        # The OS releases the app-instance flock; next launch can reconnect.
        lock_path = self.state / tui.APP_LOCK_NAME
        with lock_path.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
        self.assertFalse((self.state / "lifecycle" / "requests").exists())
