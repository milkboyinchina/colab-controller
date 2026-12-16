# Installation and host setup

This document covers prerequisites, installing the Colab CLI, obtaining the repository/release archive, launchers, and WSL2 notes. For the short path, see [README.md](../README.md#quick-start-terminal-ui).

## Requirements

The full environment matrix — host, CLI, SSH key, account tier, per-model
footprints, network and known limits — is in **[REQUIREMENTS.md](../REQUIREMENTS.md)**.
The complete setup model list, including Free-shaped options, switching
commands and compatible uncensored/abliterated fine-tunes (via the custom
trunk overlay), is in **[MODELS.md](../MODELS.md)**. The measured model/GPU/cost
matrix is in **[TIERS.md](../TIERS.md)**.

| | |
|---|---|
| Host | Linux, macOS, or WSL2; `python3` **3.9+** for `colabctl`, plus `ssh`, `ssh-keygen` |
| Terminal | Interactive TTY/terminal emulator for `colabctl app` (ANSI terminal; `TERM=dumb` gets a plain line-menu fallback; minimum 40×10 cells). Linux desktop launcher needs an XDG applications dir and a desktop that honors `Terminal=true`; macOS `.command` opens Terminal.app; WSL2 uses a WSL terminal/Windows Terminal WSL profile (best-effort) |
| Colab CLI | `colab` **0.8.1**, needs **Python 3.12+**, authenticated — [install separately](../REQUIREMENTS.md#2-colab-cli) |
| Installer | `uv` recommended (it fetches Python 3.12+); `pipx`/`pip` need a 3.12+ interpreter |
| Account | Google account with Colab access; paid tier for the default profiles, free tier works |
| SSH key | generated automatically at `~/.ssh/colabctl_ed25519` |

### Colab CLI

`colabctl` does not install the Colab CLI. The CLI needs **Python 3.12+** even
though `colabctl` runs on 3.9+. `uv` is the simplest path because it fetches a
compatible interpreter:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv once
uv tool install google-colab-cli
colab version                        # 0.8.1 is the tested version
colab usage                          # first run authenticates in a browser; prints balance/tier
```

With `pipx` (or `pip`), the interpreter must already be 3.12+:

```sh
pipx install --python 3.12 google-colab-cli
```

If `colab usage` opens a browser, finish the OAuth flow in a real terminal —
`colabctl` and the TUI cannot authenticate for you and never launch a browser
or initiate OAuth. A browser is needed only for that separate sign-in flow.
`colab update` can move you past the tested version; re-run `doctor` and
`selftest` afterwards. Full host setup, including Debian/Ubuntu and macOS
commands, is in
[REQUIREMENTS.md §1.1](../REQUIREMENTS.md#11-install-the-host-tools).

## Install from the public repository

The project is distributed directly from the public GitHub repository
`https://github.com/milkboyinchina/colab-controller`. Release `v3.0.0` is
published at <https://github.com/milkboyinchina/colab-controller/releases/tag/v3.0.0>
with notes in [CHANGELOG.md](../CHANGELOG.md). There is no installer script piped
from the network and no `curl | sh` step in this path.

### Clone (one-command path)

```sh
git clone https://github.com/milkboyinchina/colab-controller.git && cd colab-controller && ./colabctl selftest
```

For a reproducible release, check out the release tag (or the exact commit
listed in the release notes) and re-run the offline checks before `up`:

```sh
git checkout v3.0.0          # current release tag; use the latest published tag
./colabctl selftest
```

### Release archive and checksum

Each release publishes both `colab-controller-<version>.tar.gz` and its
SHA-256 file `colab-controller-<version>.tar.gz.sha256` as release assets; the
`v3.0.0` assets are on the
[Releases page](https://github.com/milkboyinchina/colab-controller/releases).
Download both into one directory and verify the checksum **before** extracting
(`curl -fLO` downloads the files; it is not piped to a shell):

```sh
VERSION=3.0.0
BASE="https://github.com/milkboyinchina/colab-controller/releases/download/v${VERSION}"
curl -fLO "${BASE}/colab-controller-${VERSION}.tar.gz"
curl -fLO "${BASE}/colab-controller-${VERSION}.tar.gz.sha256"

# Linux
sha256sum -c "colab-controller-${VERSION}.tar.gz.sha256"
# macOS
shasum -a 256 -c "colab-controller-${VERSION}.tar.gz.sha256"

tar -xzf "colab-controller-${VERSION}.tar.gz"
cd "colab-controller-${VERSION}"
./colabctl selftest
```

If a checksum does not match, stop and do not extract or run the archive.
There is no third-party Python dependency or package install step for
`colabctl` itself; prerequisites are listed under
[Requirements](../REQUIREMENTS.md#1-host-machine) and
[Colab CLI](INSTALL.md#colab-cli).

### Working-directory behavior

Run commands from the extracted/cloned `colab-controller/` directory (the
examples in this README assume that). `colabctl` locates itself with
`Path(__file__).resolve().parent`, so its config, defaults, `state/`,
`telemetry/`, `remote/`, `clients/`, `clients-out/` and ledger paths resolve
relative to the script directory rather than an arbitrary caller working
directory. Explicit paths passed as arguments (for example the local output
path of `colabctl pull`) resolve relative to the caller's current working
directory. Using `./colabctl` from the checkout root keeps the documented
relative paths predictable.

## Launchers

`colabctl install-launcher` creates one user-level file; it never needs sudo
and never writes into the checkout. `colabctl uninstall-launcher` removes that
file (idempotent if already absent). Platform-specific behavior:

### Linux `.desktop`

- Path: `$XDG_DATA_HOME/applications/colabctl.desktop`, or
  `~/.local/share/applications/colabctl.desktop` when `XDG_DATA_HOME` is unset
  (relative `XDG_DATA_HOME` values are ignored per the XDG base-dir spec).
- File: a standard Desktop Entry with `Terminal=true`, `Type=Application`,
  `Path=<checkout root>` and `Exec="<abs path>/colabctl" app`. Arguments are
  quoted/escaped with **Desktop Entry rules** (double-quoted reserved
  characters, field-code `%%`, string escapes), never shell quoting; there is
  no `sh -c` wrapper. The desktop environment must honor `Terminal=true` and
  have a terminal emulator installed.
- Writes are atomic (same-directory temp + fsync + replace) and refuse symlink
  target or parent paths and non-regular targets. The file is mode 0644; the
  checkout's `colabctl` must stay executable. If you move the checkout, re-run
  `install-launcher`.
- Launch from the applications menu; the terminal window runs `colabctl app`.
  Closing that window exits the UI only — use **Stop** first if you want to end
  billing.

### macOS `.command`

- Path: `~/Applications/colab-controller.command`, mode 0755, a plain POSIX
  shell script that `cd`s to the checkout and `exec`s `<abs path>/colabctl app`.
  It is not a signed/notarized AppleScript `.app` bundle (per the locked
  launcher scope).
- Double-click it in Finder (or `open ~/Applications/colab-controller.command`);
  Terminal opens and runs the TUI. Closing the Terminal window exits the UI only
  and may leave the session billing, exactly like the persistent TUI warning.
  If you move the checkout, re-run `install-launcher`.
- **Unsigned-download / Gatekeeper handling:** a locally generated launcher has
  no quarantine attribute. If you downloaded the archive through a browser and
  macOS quarantines the extracted checkout, Gatekeeper may block it as
  unsigned. Verify the release checksum from the trusted repository first, then
  either right-click the `.command` → **Open** / allow it in **System Settings →
  Privacy & Security → Open Anyway**, or remove quarantine from the downloaded
  checkout (`xattr -dr com.apple.quarantine ./colab-controller`). Do not disable
  Gatekeeper system-wide. `install-launcher` also refuses symlink targets/parents
  and non-executable `colabctl`.
- Uninstall with `./colabctl uninstall-launcher` (removes only that file; the
  directory is kept).

### WSL2 (best-effort, not release-gated)

WSL2 is supported as a best-effort path on Windows: run everything inside the
WSL distribution from a WSL terminal or Windows Terminal's WSL profile.

- Do **not** install a Linux `.desktop` launcher or expect a Windows launcher:
  `install-launcher` detects WSL2 and tells you to run `./colabctl app`
  directly; `uninstall-launcher` reports there is nothing to remove.
- Keep `python3`, `colab`, `ssh`, `colabctl` and the tunnel inside WSL; do not
  mix Windows-Python `colabctl` with a WSL tunnel. `colabctl`/the TUI never
  launch a browser; complete `colab usage` OAuth in the WSL terminal/browser
  flow (WSL keyring/Secret Service or ADC notes in
  [REQUIREMENTS.md §2](../REQUIREMENTS.md#2-colab-cli)).
- The TUI's chat uses literal WSL loopback `127.0.0.1:18081`. Do not assume
  Windows `localhostForwarding` makes the endpoint reachable from a Windows
  app; use the in-TUI chat, or run a client inside WSL. WSL2 behavior is
  documented/tested only best-effort and is not part of the release gate.
