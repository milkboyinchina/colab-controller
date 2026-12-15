#!/usr/bin/env python3
"""Offline Phase 4 tests: Linux .desktop and macOS .command launchers.

No real launcher is installed in the user's HOME and no live Colab/OAuth/GPU
call is made. All file writes go to temporary directories.
"""

from __future__ import annotations

import contextlib
import io
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
CTL_PATH = REPO / "colabctl"


def load_colabctl():
    loader = SourceFileLoader("colabctl_phase4", str(CTL_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def unescape_desktop_string(value: str) -> str:
    """Reverse Desktop Entry general string escaping for tests."""
    out = []
    i = 0
    escapes = {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value) and value[i + 1] in escapes:
            out.append(escapes[value[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_exec_value(value: str) -> list:
    """Parse an Exec= value per the Desktop Entry quoting rules (test model)."""
    raw = unescape_desktop_string(value)
    args = []
    cur = []
    in_quotes = False
    have = False
    i = 0
    while i < len(raw):
        ch = raw[i]
        if in_quotes:
            if ch == "\\" and i + 1 < len(raw):
                cur.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_quotes = False
                i += 1
                continue
            cur.append(ch)
            i += 1
        else:
            if ch == '"':
                in_quotes = True
                have = True
                i += 1
                continue
            if ch.isspace():
                if have or cur:
                    args.append("".join(cur))
                    cur = []
                    have = False
                i += 1
                continue
            if ch == "\\" and i + 1 < len(raw):
                cur.append(raw[i + 1])
                i += 2
                have = True
                continue
            cur.append(ch)
            have = True
            i += 1
    if in_quotes:
        raise ValueError("unterminated quote in Exec")
    if have or cur:
        args.append("".join(cur))
    return [arg.replace("%%", "%") for arg in args]


def desktop_key_values(text: str) -> dict:
    values = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


class LauncherPathAndQuotingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.home = self.root / "home"
        self.home.mkdir()
        self.env = {"HOME": str(self.home)}

    def tearDown(self):
        self._tmp.cleanup()

    def test_xdg_and_macos_paths(self):
        self.assertEqual(
            self.mod.linux_desktop_path({"HOME": str(self.home)}),
            self.home / ".local" / "share" / "applications" / "colabctl.desktop")
        xdg = self.root / "xdg-data"
        self.assertEqual(
            self.mod.linux_desktop_path({"HOME": str(self.home),
                                         "XDG_DATA_HOME": str(xdg)}),
            xdg / "applications" / "colabctl.desktop")
        # Relative XDG_DATA_HOME is ignored per the XDG base-dir spec.
        self.assertEqual(
            self.mod.linux_desktop_path({"HOME": str(self.home),
                                         "XDG_DATA_HOME": "relative/data"}),
            self.home / ".local" / "share" / "applications" / "colabctl.desktop")
        self.assertEqual(
            self.mod.macos_command_path({"HOME": str(self.home)}),
            self.home / "Applications" / "colab-controller.command")

    def test_desktop_entry_roundtrip_quotes_and_escapes_not_shell(self):
        repo = self.root / "My App $100 `x` %q 'quote' \\back"
        repo.mkdir(parents=True)
        cli = repo / "colabctl"
        cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(cli, 0o755)
        text = self.mod.render_desktop_entry(cli, repo)
        values = desktop_key_values(text)
        self.assertEqual(values["Type"], "Application")
        self.assertEqual(values["Terminal"], "true")
        self.assertEqual(values["Path"], str(repo).replace("\\", "\\\\"))
        self.assertEqual(unescape_desktop_string(values["Path"]), str(repo))
        self.assertEqual(parse_exec_value(values["Exec"]), [str(cli), "app"])
        self.assertNotIn("sh -c", text)
        self.assertNotIn("bash", text)
        # Quotes, $, backtick and % are Desktop Entry quoting/escaping.
        self.assertIn('"', values["Exec"])
        self.assertIn("%%", values["Exec"])
        self.assertIn("\\\\", values["Exec"])

    def test_desktop_entry_rejects_control_characters(self):
        with self.assertRaises(self.mod.LauncherError):
            self.mod.render_desktop_entry("/tmp/bad\npath/colabctl")
        with self.assertRaises(self.mod.LauncherError):
            self.mod.shell_single_quote("bad\npath")
        with self.assertRaises(self.mod.LauncherError):
            self.mod.desktop_entry_escape("bad\x00path")

    def test_macos_shell_quote_and_syntax(self):
        cli = Path("/opt/my'app dir/colabctl")
        text = self.mod.render_macos_command(cli, cli.parent)
        self.assertIn("exec \"$COLABCTL_BIN\" app", text)
        self.assertIn("COLABCTL_BIN='/opt/my'\"'\"'app dir/colabctl'", text)
        script = self.root / "launcher.command"
        script.write_text(text, encoding="utf-8")
        proc = subprocess.run(["/bin/sh", "-n", str(script)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_wsl_and_platform_detection(self):
        self.assertEqual(
            self.mod.detect_launcher_platform("Linux", env={},
                                              proc_version_text="Linux 6.8"),
            "linux")
        self.assertEqual(
            self.mod.detect_launcher_platform(
                "Linux", env={},
                proc_version_text="Linux version 5.15.153.1-microsoft-standard-WSL2"),
            "wsl2")
        self.assertEqual(
            self.mod.detect_launcher_platform(
                "Linux", env={"WSL_DISTRO_NAME": "Ubuntu"},
                proc_version_text="Linux 6.8"),
            "wsl2")
        self.assertEqual(
            self.mod.detect_launcher_platform("Darwin", env={},
                                              proc_version_text=""),
            "macos")
        self.assertEqual(
            self.mod.detect_launcher_platform("Windows", env={},
                                              proc_version_text=""),
            "unsupported")


class LauncherInstallTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mod = load_colabctl()
        self.home = self.root / "home"
        self.home.mkdir()
        self.xdg = self.root / "xdg"
        self.env = {"HOME": str(self.home), "XDG_DATA_HOME": str(self.xdg)}
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.cli = self.repo / "colabctl"
        self.cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(self.cli, 0o755)

    def tearDown(self):
        self._tmp.cleanup()

    def test_linux_install_atomic_idempotent_and_uninstall(self):
        result = self.mod.install_launcher(
            "linux", env=self.env, colabctl_path=self.cli, root_dir=self.repo)
        path = self.xdg / "applications" / "colabctl.desktop"
        self.assertEqual(result["path"], path)
        self.assertTrue(result["changed"])
        self.assertTrue(path.is_file())
        self.assertEqual(path.stat().st_mode & 0o777, 0o644)
        text = path.read_text(encoding="utf-8")
        values = desktop_key_values(text)
        self.assertEqual(values["Terminal"], "true")
        self.assertEqual(parse_exec_value(values["Exec"]),
                         [str(self.cli.resolve()), "app"])
        leftovers = [p.name for p in path.parent.iterdir()
                     if p.name != path.name]
        self.assertEqual(leftovers, [])

        again = self.mod.install_launcher(
            "linux", env=self.env, colabctl_path=self.cli, root_dir=self.repo)
        self.assertFalse(again["changed"])
        self.assertEqual(path.stat().st_mode & 0o777, 0o644)

        removed = self.mod.uninstall_launcher("linux", env=self.env)
        self.assertTrue(removed["removed"])
        self.assertFalse(path.exists())
        self.assertTrue(path.parent.is_dir())  # shared XDG directory is kept
        removed_again = self.mod.uninstall_launcher("linux", env=self.env)
        self.assertFalse(removed_again["removed"])

    def test_linux_install_refuses_target_symlink_and_preserves_target(self):
        victim = self.root / "victim.txt"
        victim.write_text("keep", encoding="utf-8")
        path = self.xdg / "applications" / "colabctl.desktop"
        path.parent.mkdir(parents=True)
        os.symlink(victim, path)
        with self.assertRaises(self.mod.LauncherError):
            self.mod.install_launcher(
                "linux", env=self.env, colabctl_path=self.cli, root_dir=self.repo)
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep")
        self.assertTrue(path.is_symlink())

        # Uninstall unlinks only the symlink entry, never the victim.
        removed = self.mod.uninstall_launcher("linux", env=self.env)
        self.assertTrue(removed["removed"])
        self.assertFalse(path.is_symlink())
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep")

    def test_linux_install_refuses_symlink_parent(self):
        real_apps = self.root / "real-apps"
        real_apps.mkdir()
        bad_xdg = self.root / "bad-xdg"
        bad_xdg.mkdir()
        os.symlink(real_apps, bad_xdg / "applications")
        env = {"HOME": str(self.home), "XDG_DATA_HOME": str(bad_xdg)}
        with self.assertRaises(self.mod.LauncherError):
            self.mod.install_launcher(
                "linux", env=env, colabctl_path=self.cli, root_dir=self.repo)
        self.assertEqual(list(real_apps.iterdir()), [])

    def test_macos_install_mode_executes_and_uninstalls(self):
        repo = self.root / "My App's Repo"
        repo.mkdir()
        cli = repo / "colabctl"
        cli.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' \"$*\" > \"$LAUNCHER_OUT\"\n"
            "pwd >> \"$LAUNCHER_OUT\"\n",
            encoding="utf-8")
        os.chmod(cli, 0o755)
        home_env = {"HOME": str(self.home)}
        result = self.mod.install_launcher(
            "macos", env=home_env, colabctl_path=cli, root_dir=repo)
        path = self.home / "Applications" / "colab-controller.command"
        self.assertEqual(result["path"], path)
        self.assertEqual(path.stat().st_mode & 0o777, 0o755)
        syntax = subprocess.run(["/bin/sh", "-n", str(path)],
                                capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        out = self.root / "launch.out"
        env = dict(os.environ)
        env["LAUNCHER_OUT"] = str(out)
        proc = subprocess.run([str(path)], cwd="/", env=env,
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "app")
        self.assertEqual(Path(lines[1]).resolve(), repo.resolve())

        again = self.mod.install_launcher(
            "macos", env=home_env, colabctl_path=cli, root_dir=repo)
        self.assertFalse(again["changed"])
        removed = self.mod.uninstall_launcher("macos", env=home_env)
        self.assertTrue(removed["removed"])
        self.assertFalse(path.exists())
        self.assertFalse(self.mod.uninstall_launcher(
            "macos", env=home_env)["removed"])

    def test_install_checks_executable_colabctl(self):
        os.chmod(self.cli, 0o644)
        with self.assertRaises(self.mod.LauncherError) as ctx:
            self.mod.install_launcher(
                "linux", env=self.env, colabctl_path=self.cli, root_dir=self.repo)
        self.assertIn("chmod +x", str(ctx.exception))

    def test_wsl_guidance_and_no_launcher_install(self):
        with self.assertRaises(self.mod.LauncherError) as ctx:
            self.mod.install_launcher("wsl2", env=self.env,
                                      colabctl_path=self.cli, root_dir=self.repo)
        self.assertIn("./colabctl app", str(ctx.exception))
        self.assertFalse((self.xdg / "applications" / "colabctl.desktop").exists())
        result = self.mod.uninstall_launcher("wsl2", env=self.env)
        self.assertIsNone(result["path"])
        self.assertFalse(result["removed"])
        with self.assertRaises(self.mod.LauncherError):
            self.mod.install_launcher("unsupported", env=self.env,
                                      colabctl_path=self.cli, root_dir=self.repo)

    def test_cli_install_and_uninstall_linux_temp_home(self):
        self.mod.ROOT = self.repo
        env = dict(os.environ)
        env.update(self.env)
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(self.mod, "detect_launcher_platform",
                                  return_value="linux"), \
                contextlib.redirect_stdout(out):
            rc = self.mod.main(["install-launcher"])
        self.assertEqual(rc, 0)
        path = self.xdg / "applications" / "colabctl.desktop"
        self.assertTrue(path.is_file())
        self.assertIn("Installed linux launcher", out.getvalue())

        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(self.mod, "detect_launcher_platform",
                                  return_value="linux"), \
                contextlib.redirect_stdout(out):
            rc = self.mod.main(["uninstall-launcher"])
        self.assertEqual(rc, 0)
        self.assertFalse(path.exists())
        self.assertIn("Removed launcher", out.getvalue())

    def test_cli_wsl_install_refuses_with_guidance(self):
        env = dict(os.environ)
        env.update(self.env)
        err = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(self.mod, "detect_launcher_platform",
                                  return_value="wsl2"), \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                self.mod.main(["install-launcher"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("./colabctl app", err.getvalue())
        self.assertFalse((self.xdg / "applications" / "colabctl.desktop").exists())


if __name__ == "__main__":
    unittest.main()
