#!/usr/bin/env python3
"""In-repo Phase 3 test doubles (no live Colab CLI/network/GPU).

Provides:
- FakeTerminal: scripted nonblocking terminal with output capture and resize/EOF.
- ScriptedRunner: fixed-argv thin-client double with failure/hang injection.
- FakeChatServer: loopback HTTP/SSE server with chunking/malformed/hang modes.
- write_fake_colab_bin: guarded fake ``colab``/``ssh`` executables in a temp PATH.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections import deque
from pathlib import Path

import tui


class FakeTerminal:
    def __init__(self, ansi: bool = True, is_tty: bool = True,
                 size=(100, 40), chunks=None):
        self.ansi = bool(ansi)
        self.is_tty = bool(is_tty)
        self._size = tuple(size)
        self._chunks = deque(chunks or [])
        self._eof = False
        self.output = []
        self.enters = 0
        self.leaves = 0
        self.size_calls = 0
        self.read_calls = 0
        self._lock = threading.Lock()

    def enter(self):
        self.enters += 1

    def leave(self):
        self.leaves += 1

    def size(self):
        self.size_calls += 1
        return self._size

    def set_size(self, cols, rows):
        self._size = (cols, rows)

    def feed(self, chunk):
        with self._lock:
            self._chunks.append(chunk)

    def set_eof(self):
        with self._lock:
            self._eof = True

    def read_chunk(self, timeout):
        self.read_calls += 1
        with self._lock:
            if self._chunks:
                return self._chunks.popleft()
            if self._eof:
                return None
        time.sleep(min(max(float(timeout), 0.0), 0.01))
        return ""

    def write(self, text):
        with self._lock:
            self.output.append(str(text))

    def text(self):
        with self._lock:
            return "".join(self.output)

    def clear_output(self):
        with self._lock:
            self.output.clear()


class StreamScript:
    def __init__(self, events=None, result=None, hang: bool = False,
                 release_event=None, wait_event=None, exception=None,
                 hang_before: bool = False):
        self.events = list(events or [])
        self.result = result
        self.hang = bool(hang)
        self.release_event = release_event
        self.wait_event = wait_event
        self.exception = exception
        self.hang_before = bool(hang_before)


class ScriptedRunner:
    """Drop-in CommandRunner double; rejects non-allowlisted argv."""

    def __init__(self, responses=None, stream_script=None, foreground=None,
                 on_call=None):
        self.responses = dict(responses or {})
        self.stream_script = stream_script
        self.foreground = foreground
        self.on_call = on_call
        self.calls = []
        self.foreground_calls = []
        self.json_inputs = []
        self._lock = threading.Lock()
        self.max_concurrent = {}
        self._active = {}

    def _record(self, kind, args):
        args = tuple(args)
        tui.validate_cli_args(args)
        with self._lock:
            self.calls.append((kind, args))
            name = args[0] if args else ""
            self._active[name] = self._active.get(name, 0) + 1
            self.max_concurrent[name] = max(
                self.max_concurrent.get(name, 0), self._active[name])
            if self.on_call is not None:
                self.on_call(kind, args)
        return args

    def _done(self, args):
        with self._lock:
            name = args[0] if args else ""
            self._active[name] = max(0, self._active.get(name, 1) - 1)

    def _lookup(self, args):
        args = tuple(args)
        if args in self.responses:
            return self.responses[args]
        for key, val in self.responses.items():
            if isinstance(key, tuple) and key and key[0] == args[0] and len(key) == 1:
                return val
        if args and args[0] in self.responses:
            return self.responses[args[0]]
        return None

    def run_json(self, args, timeout: float = 30.0, cancel_event=None,
                 input_text=None):
        args = self._record("json", args)
        with self._lock:
            self.json_inputs.append((args, input_text))
        try:
            script = self._lookup(args)
            if isinstance(script, dict) and script.get("__hang__"):
                wait_on = script.get("release_event")
                if wait_on is not None:
                    while not wait_on.is_set():
                        if cancel_event is not None and cancel_event.is_set():
                            raise tui.CommandError("command cancelled", "CANCELLED")
                        time.sleep(0.01)
                else:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise tui.CommandError("command cancelled", "CANCELLED")
                        time.sleep(0.01)
            if isinstance(script, Exception):
                raise script
            if callable(script):
                return script(args, timeout, cancel_event)
            if isinstance(script, dict):
                doc = dict(script)
                doc.pop("__hang__", None)
                doc.pop("release_event", None)
                return doc
            if script is None:
                return {"schema_version": 1, "command": args[0], "ok": True}
            return script
        finally:
            self._done(args)

    def stream_json_events(self, args, on_event, cancel_event,
                           timeout: float = 45 * 60.0):
        args = self._record("stream", args)
        try:
            script = self.stream_script
            if isinstance(script, Exception):
                raise script
            if callable(script):
                script = script(args, timeout, cancel_event)
            if not isinstance(script, StreamScript):
                script = StreamScript()
            if script.exception is not None:
                raise script.exception
            if script.hang and script.hang_before:
                self._wait_hang(script, cancel_event, on_event)
                return {"exit_code": 130, "terminal": None, "success": False,
                        "cancelled": cancel_event.is_set(), "timed_out": False,
                        "malformed": 0, "stderr": ""}
            terminal = None
            for rec in script.events:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if isinstance(rec, str):
                    try:
                        rec = json.loads(rec)
                    except Exception:
                        continue
                if isinstance(rec, dict):
                    if rec.get("terminal"):
                        terminal = rec
                    on_event(rec)
            if script.hang:
                self._wait_hang(script, cancel_event, on_event)
                return {"exit_code": 130, "terminal": terminal, "success": False,
                        "cancelled": cancel_event.is_set(), "timed_out": False,
                        "malformed": 0, "stderr": ""}
            if script.result is not None:
                return script.result
            exit_code = int(terminal.get("exit_code", 0)) if terminal else 0
            return {"exit_code": exit_code, "terminal": terminal,
                    "success": exit_code == 0, "cancelled": False,
                    "timed_out": False, "malformed": 0, "stderr": ""}
        finally:
            self._done(args)

    @staticmethod
    def _wait_hang(script, cancel_event, on_event):
        release = script.release_event
        wait = script.wait_event or release
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return
            if wait is not None and wait.is_set():
                # Optional events emitted after release.
                for rec in script.events:
                    if isinstance(rec, dict):
                        on_event(rec)
                return
            time.sleep(0.01)

    def run_foreground(self, args, timeout=None):
        args = tuple(args)
        tui.validate_cli_args(args)
        if args != ("auth", "--verify"):
            raise tui.CommandError("foreground only allows auth --verify",
                                   "NOT_ALLOWED")
        with self._lock:
            self.foreground_calls.append(args)
        script = self.foreground
        if isinstance(script, Exception):
            raise script
        if callable(script):
            return script(args)
        return int(script if script is not None else 0)


class FakeChatServer:
    """Tiny raw loopback HTTP server for deterministic streaming-chat tests."""

    def __init__(self, mode: str = "ok", chunks=None, delay: float = 0.0,
                 content: str = "hello world", include_done: bool = True,
                 header_delay: float = 0.0, initial_delay: float = 0.0,
                 gate_after_first=None, reasoning_chunks=None,
                 usage_completion_tokens=None, usage_reasoning_tokens=None,
                 health_status: int = 200, metrics_status: int = 200,
                 metrics_payload=None):
        self.mode = mode
        self.chunks = list(chunks) if chunks is not None else [content]
        self.reasoning_chunks = list(reasoning_chunks) if reasoning_chunks is not None else []
        self.usage_completion_tokens = usage_completion_tokens
        self.usage_reasoning_tokens = usage_reasoning_tokens
        self.health_status = int(health_status)
        self.metrics_status = int(metrics_status)
        self.metrics_payload = metrics_payload if metrics_payload is not None else {
            "engine": {
                "max_context": 65536,
                "expert_slots": 900,
                "experts": 1000,
                "model": "UD-Q2_K_XL",
            },
            "hardware": {
                "gpu_mem_used": 10 * 1024 * 1024 * 1024,
                "gpu_mem_total": 15 * 1024 * 1024 * 1024,
                "gpu_temp": 52,
                "gpu_power": 60,
            },
            "live": {"state": "idle"},
            "totals": {"requests": 3},
        }
        self.delay = float(delay)
        self.header_delay = float(header_delay)
        self.initial_delay = float(initial_delay)
        self.gate_after_first = gate_after_first
        self.include_done = bool(include_done)
        self.requests = []
        self.connection_count = 0
        self.client_closed = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.1)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True,
                                        name="fake-chat-server")
        self._thread.start()

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self):
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connection_count += 1
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _read_request(self, conn):
        conn.settimeout(1.0)
        data = b""
        while b"\r\n\r\n" not in data:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            data += chunk
            if len(data) > 128 * 1024:
                break
        head, _, rest = data.partition(b"\r\n\r\n")
        headers = {}
        lines = head.decode("utf-8", errors="replace").split("\r\n")
        request_line = lines[0] if lines else ""
        for line in lines[1:]:
            if ":" in line:
                key, val = line.split(":", 1)
                headers[key.strip().lower()] = val.strip()
        length = 0
        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            length = 0
        while len(rest) < length:
            try:
                chunk = conn.recv(min(4096, length - len(rest)))
            except (socket.timeout, OSError):
                break
            if not chunk:
                break
            rest += chunk
        body = rest[:length] if length else rest
        return request_line, headers, body

    def _send(self, conn, data: bytes):
        try:
            conn.sendall(data)
        except OSError:
            return False
        return True

    def _sse(self, text: str) -> bytes:
        payload = {"choices": [{"delta": {"content": text}}]}
        return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")

    def _sse_reasoning(self, text: str) -> bytes:
        payload = {"choices": [{"delta": {"reasoning_content": text}}]}
        return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")

    def _plain_response(self, conn, status: int, body: bytes,
                        content_type: str = "text/plain") -> None:
        reason = {200: "OK", 404: "Not Found", 500: "Internal Server Error",
                  503: "Service Unavailable"}.get(status, "Status")
        self._send(conn, f"HTTP/1.1 {status} {reason}\r\n".encode("ascii")
                   + f"Content-Type: {content_type}\r\n".encode("ascii")
                   + f"Content-Length: {len(body)}\r\n".encode("ascii")
                   + b"Connection: close\r\n\r\n" + body)

    def _handle(self, conn):
        try:
            request_line, headers, body = self._read_request(conn)
            with self._lock:
                self.requests.append({"line": request_line, "headers": headers,
                                      "body": body})
            if request_line.startswith("GET "):
                parts = request_line.split(" ", 2)
                path = parts[1] if len(parts) >= 2 else ""
                if path == "/health":
                    ok = self.health_status == 200
                    self._plain_response(
                        conn, self.health_status,
                        b"ok\n" if ok else b"unhealthy\n")
                    return
                if path == "/metrics":
                    body_bytes = json.dumps(self.metrics_payload).encode("utf-8")
                    self._plain_response(
                        conn, self.metrics_status, body_bytes,
                        "application/json")
                    return
                self._plain_response(conn, 404, b"not found\n")
                return
            if self.mode == "redirect":
                self._send(conn, b"HTTP/1.1 302 Found\r\n"
                                 b"Location: http://127.0.0.1:1/evil\r\n"
                                 b"Content-Length: 0\r\nConnection: close\r\n\r\n")
                return
            if self.mode == "engine500":
                body_bytes = b"engine failure"
                self._send(conn, b"HTTP/1.1 500 Internal Server Error\r\n"
                                 b"Content-Type: text/plain\r\n"
                                 + f"Content-Length: {len(body_bytes)}\r\n".encode()
                                 + b"Connection: close\r\n\r\n" + body_bytes)
                return
            if self.mode == "hang_headers":
                # Accept the request and keep the connection open until the
                # client closes it or the server stops.
                conn.settimeout(0.1)
                while not self._stop.is_set():
                    try:
                        chunk = conn.recv(1)
                    except socket.timeout:
                        continue
                    except OSError:
                        self.client_closed.set()
                        break
                    if chunk == b"":
                        self.client_closed.set()
                        break
                return
            if self.header_delay:
                time.sleep(self.header_delay)
            self._send(conn, b"HTTP/1.1 200 OK\r\n"
                             b"Content-Type: text/event-stream\r\n"
                             b"Cache-Control: no-cache\r\n"
                             b"Connection: close\r\n\r\n")
            if self.initial_delay:
                time.sleep(self.initial_delay)
            if self.mode == "hang":
                self._send(conn, self._sse(self.chunks[0] if self.chunks else "partial"))
                conn.settimeout(0.1)
                while not self._stop.is_set():
                    try:
                        chunk = conn.recv(1)
                    except socket.timeout:
                        continue
                    except OSError:
                        self.client_closed.set()
                        break
                    if chunk == b"":
                        self.client_closed.set()
                        break
            elif self.mode == "oversized":
                # A single giant SSE line then a valid token and DONE.
                self._send(conn, b"data: " + (b"x" * (70 * 1024)) + b"\n\n")
                self._send(conn, self._sse("after"))
                if self.include_done:
                    self._send(conn, b"data: [DONE]\n\n")
            elif self.mode == "malformed":
                self._send(conn, b"data: {not-json}\n\n")
                self._send(conn, b": comment\n\n")
                self._send(conn, self._sse("valid after malformed"))
                if self.include_done:
                    self._send(conn, b"data: [DONE]\n\n")
            elif self.mode == "disconnect":
                self._send(conn, self._sse(self.chunks[0] if self.chunks else "partial"))
                # Abrupt close without [DONE].
                return
            elif self.mode == "chunk_split":
                raw = self._sse("split stream")
                # Split the SSE line mid-JSON to exercise streaming decode.
                mid = len(raw) // 2
                self._send(conn, raw[:mid])
                time.sleep(self.delay)
                self._send(conn, raw[mid:])
                if self.include_done:
                    self._send(conn, b"data: [DONE]\n\n")
            else:
                for token in self.reasoning_chunks:
                    if self._stop.is_set():
                        break
                    if not self._send(conn, self._sse_reasoning(token)):
                        break
                    if self.delay:
                        time.sleep(self.delay)
                for idx, token in enumerate(self.chunks):
                    if self._stop.is_set():
                        break
                    if not self._send(conn, self._sse(token)):
                        break
                    if (idx == 0 and self.gate_after_first is not None and
                            not self.reasoning_chunks):
                        self.gate_after_first.wait(timeout=3.0)
                    if self.delay:
                        time.sleep(self.delay)
                if self.include_done:
                    total = (self.usage_completion_tokens
                             if self.usage_completion_tokens is not None
                             else len(self.chunks) + len(self.reasoning_chunks))
                    usage_obj = {"completion_tokens": total}
                    if self.reasoning_chunks:
                        reasoning_total = (self.usage_reasoning_tokens
                                           if self.usage_reasoning_tokens is not None
                                           else len(self.reasoning_chunks))
                        usage_obj["completion_tokens_details"] = {
                            "reasoning_tokens": reasoning_total}
                    usage = {"choices": [], "usage": usage_obj}
                    self._send(conn, b"data: " + json.dumps(usage).encode() + b"\n\n")
                    self._send(conn, b"data: [DONE]\n\n")
        except OSError:
            self.client_closed.set()
        finally:
            try:
                conn.close()
            except OSError:
                pass


def write_fake_colab_bin(bindir, log_path, usage_mode: str = "authenticated"):
    """Write guarded fake `colab` and `ssh` executables into bindir.

    Every invocation is appended to log_path; neither script touches the
    network. ``usage_mode`` is ``authenticated``, ``unauthenticated``,
    ``unknown`` or ``missing`` (the latter does not create a colab script).
    """
    bindir = Path(bindir)
    bindir.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_path)
    colab_script = bindir / "colab"
    if usage_mode != "missing":
        if usage_mode == "authenticated":
            usage_action = "echo 'Usage rate: 0.00/h'\nexit 0"
        elif usage_mode == "unauthenticated":
            usage_action = "echo 'To authorize colab-cli, visit this URL'\nexit 1"
        else:
            usage_action = "echo 'network timeout' >&2\nexit 1"
        content = f"""#!/bin/sh
printf '%s\\n' "colab $*" >> {json.dumps(str(log_path))}
if [ "$1" = "usage" ]; then
  {usage_action}
fi
if [ "$1" = "sessions" ]; then
  exit 0
fi
if [ "$1" = "stop" ]; then
  exit 0
fi
exit 0
"""
        colab_script.write_text(content, encoding="utf-8")
        os.chmod(colab_script, 0o755)
    ssh_script = bindir / "ssh"
    ssh_script.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"ssh $*\" >> {json.dumps(str(log_path))}\n"
        "exit 97\n", encoding="utf-8")
    os.chmod(ssh_script, 0o755)
    return {"bin": bindir, "log": log_path, "colab": colab_script,
            "ssh": ssh_script}


def guarded_env(bindir, **updates):
    env = dict(os.environ)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update({str(k): str(v) for k, v in updates.items()})
    return env
