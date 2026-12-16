# colab-controller/

Drive an **ephemeral Google Colab GPU** as an OpenAI-compatible model endpoint:
provision it, install a quantized MoE through [PolyStrata][ps], start it, tunnel
to it from a laptop, supervise it, record what it cost, and stop paying when it
goes idle.

One entry point, `colabctl` — stdlib-only Python 3.9+, no `jq`, no shell
framework. The Colab CLI is a separate install with its own Python requirement
(see [Requirements](#requirements)).

**What you get:** the model runs on the Colab VM; your laptop only orchestrates
and holds the tunnel. Clients see `http://127.0.0.1:18081/v1` by default;
nothing is exposed publicly, and the VM is gone once you stop it.

> **No measurement guarantee / upstream changes:** nothing in this repository
> is a guarantee or commitment. Speeds, residency, context limits, download
> sizes, fit estimates, CU costs/rates, GPU power caps and clocks, VM specs
> (RAM, VRAM, vCPU, disk, GPU model/allocation), Free-shaped metering,
> cold-start times and model/engine behavior are point-in-time observations.
> **Google Colab**, **PolyStrata**, Hugging Face and model providers can change
> pricing/CU rates, quotas, GPU allocation or power limits, VM specifications,
> Free-tier rules, auth/CLI behavior, engine/model support, releases, files,
> checksums, names and licences at any time without notice. Verify current
> Colab pricing/terms and model licences before paying; results and costs may
> differ, and a model may fail to fit or run.

| Term | Meaning |
|---|---|
| **PolyStrata / `strata-poly`** | the inference engine, cloned onto the VM at runtime |
| **MoE** | mixture-of-experts: a large model that activates a fraction of itself per token |
| **family / tier** | a model architecture, and a quantized weight set within it |
| **residency** | share of the experts held in VRAM; the rest streams from RAM per token |
| **CU** | Colab compute units — the paid meter |

[ps]: https://github.com/simplexai-labs/PolyStrata

## Quick start (terminal UI)

The recommended path for a medium-low technical user is the terminal UI,
`colabctl app` (or its desktop launcher). Everything runs in a normal terminal;
`colabctl` itself never starts OAuth or opens a browser.

1. **Get the repository and run offline checks.** From the directory where you
   want the checkout:

   ```sh
   git clone https://github.com/milkboyinchina/colab-controller.git
   cd colab-controller
   ./colabctl selftest
   ```

   Release archives and checksum verification are described under
   [Install from the public repository](#install-from-the-public-repository).
   There is no `curl | sh` install step and no Python package install for
   `colabctl`.

2. **Prepare a fresh host (once).** Install the host tools and Colab CLI from
   [Requirements](#requirements) / [Colab CLI](#colab-cli). Then preview and run
   the guided setup:

   ```sh
   ./colabctl setup --dry-run   # read-only/offline preview; no writes/network
   ./colabctl setup             # shows prerequisites and an exact diff; default No
   ```

   `setup` detects missing prerequisites and prints exact commands; it never
   auto-runs `curl | sh`. On a TTY it uses arrow-key menus (plain numbered
   prompts on non-TTY, `TERM=dumb`, or `COLABCTL_PLAIN_MENU=1`): choose
   Free-shaped or Paid, pick a paid GPU with its CU/hr cost and budget-hour
   estimates (T4 or L4), then choose a model with footprint/speed notes
   (default `qwen4 / UD-Q2_K_XL` on T4, `qwen4 / UD-Q3_K_XL @ 128K` on L4,
   `inkling / UD-Q2_K_XL` on Free-shaped, plus unmeasured upstream-estimated
   free fits `inkling / IQ3_S` and `lfm25 / UD-Q3_K_XL`). See
   **[MODELS.md](MODELS.md)** for the complete model list, defaults and
   compatibility notes. It shows plain-language spend caps,
   every config key/file it will change before writing, and keeps
   `colab.env.bak` (mode 0600). If `setup` reports missing
   tools, run the commands it prints and re-run `setup`; optional
   `--install-cli` (after confirmation, never in `--dry-run`) runs only
   `uv tool install google-colab-cli`. On an already prepared host with a
   `colab.env` (or the shipped defaults), you can skip straight to the auth
   check and `./colabctl app`.

3. **Authenticate once (read-only check first).** `start` and Start in the TUI
   refuse to provision until the read-only non-interactive probe reports
   authenticated:

   ```sh
   ./colabctl auth             # read-only probe; never starts OAuth
   ```

   If unauthenticated or `AUTH_UNKNOWN`, run the exact command shown in a
   separate terminal and finish Google sign-in in the browser:

   ```sh
   colab usage                 # first run opens the browser OAuth flow
   ```

   Return to the TUI and choose **Retry** (or run `./colabctl auth`). If the
   probe still reports `AUTH_UNKNOWN`, use the explicit foreground fallback:

   ```sh
   ./colabctl auth --verify    # runs `colab usage` with inherited TTY
   ```

   Retry never provisions and Start remains disabled until auth is verified.
   A browser is needed only for this OAuth step, which the user runs outside
   `colabctl`/the TUI.

4. **Open the terminal UI.**

   ```sh
   ./colabctl app
   ```

   The TUI needs an interactive TTY; without one it exits 2 and prints the CLI
   equivalents instead of garbled output. Optionally install a user-level
   launcher that opens the TUI in a terminal window:

   ```sh
   ./colabctl install-launcher     # Linux .desktop or macOS .command
   ./colabctl uninstall-launcher   # removes it
   ```

   See [Launchers](#launchers) for paths, Gatekeeper notes and WSL2
   instructions (WSL2 runs `./colabctl app` directly).

5. **Start.** Select **Start**. It is disabled until auth verifies. Paid
   starts require an explicit confirmation (default **No**); only after that
   confirmation does the TUI pass `--yes` to the lifecycle thin client
   (Free-shaped starts omit it). Progress is shown in plain language, including
   the typical cold-start estimate and engine timeout; while starting or
   stopping, the progress header shows an animated ASCII spinner and elapsed
   time (so a long bootstrapping/teardown wait does not look frozen), and the
   bootstrapping step includes an ETA in minutes (~4–6 min Free-shaped,
   ~5–8 min paid). With the ready-made PolyStrata engine a fresh paid T4 cold
   start is typically ~5–8 minutes (observed ~6m45s), and a 2-vCPU Free-shaped
   start was measured at ~4m13s on a macOS-hosted Free T4. The setup
   wizard/example default is a generous `HEALTH_TIMEOUT=2700` / 45 minutes for
   slow downloads.

6. **Chat / check speed.** Select **Chat**, send a message, and read the
   streamed response, first-token time and decode speed. Or press **8 Speed
   check (light benchmark)** (or run `./colabctl bench`) to check the loopback
   `/health` + `/metrics` and measure one short bounded completion without
   leaving the TUI. The TUI connects only to the literal
   loopback endpoint `http://127.0.0.1:18081/v1` (proxies ignored, redirects
   rejected, no credentials sent). Cost so far and time-left are shown with
   local-threshold wording and honest `unknown` labels when deadlines are
   missing; a Free-shaped profile reports that CU metering depends on your
   Colab account (verify with `colab usage`).

7. **Stop.** Select **Stop** (global action `3` or `Ctrl-X`). The TUI says
   billing stopped only after verified teardown: 0 active assignments and no
   listed session. If teardown cannot be verified it shows
   `TEARDOWN_UNVERIFIED` / “billing may still be active” and tells you to run
   `./colabctl down --all` and check `colab usage` / `colab sessions`.

> [!CAUTION]
> **Closing the terminal or quitting the TUI does not stop the Colab session or
> its billing.** A persistent warning says so. Deliberate quit (`q`/Ctrl-C)
> asks for confirmation: **keep running and exit** is the default; **Stop**
> runs verified teardown before exiting. `SIGHUP`/`SIGTERM`/closed terminal
> exit the UI only; the detached lifecycle worker/watchdog/supervisor stay
> responsible and the next launch reconnects. If anything looks wrong, run
> `./colabctl down --all`, then confirm with `colab usage` (0 active
> assignments) and `colab sessions` (no sessions listed).

## Three limits to know before you start

- **Cold start is typically about 4–8 minutes with the ready-made engine:**
  ~5–8 minutes on a paid T4 and ~4–6 minutes Free-shaped (observed ~4m13s on a
  2-vCPU Free T4). `colabctl` defaults to `POLY_REF=latest-release`, which
  resolves the latest stable PolyStrata release tag so `setup.sh` downloads the
  matching prebuilt `strata-poly` engine instead of compiling locally (earlier
  ~13–30 minute starts were local-compile fallbacks when unpinned `main` was
  ahead of the release source hash). Pinning an explicit tag keeps this
  reproducible; choosing `main` may compile locally. `HEALTH_TIMEOUT=2700`
  (45 minutes) remains a generous bound for slow networks/model downloads. The
  VM is ephemeral, so every `up` re-downloads the weights — at the ~229 MB/s
  measured here that is about two minutes for 27.7 GB, plus engine download,
  setup and load. Caching on Drive is slower than re-downloading: Drive reads
  run far below CDN throughput.
- **Decode is tens of tokens/second, not hundreds.** A Colab T4 is power-capped
  at 70 W and runs near base clock, not boost. Budget accordingly.
- **First-token latency is prompt-bound**, not model-bound. A coding agent that
  ships thousands of tokens of tool schemas pays seconds of prefill before the
  first token. Warm turns, which reuse the prefix, are far faster.

## Requirements

The full environment matrix — host, CLI, SSH key, account tier, per-model
footprints, network and known limits — is in **[REQUIREMENTS.md](REQUIREMENTS.md)**.
The complete setup model list, including Free-shaped options, switching
commands and compatible uncensored/abliterated fine-tunes (via the custom
trunk overlay), is in **[MODELS.md](MODELS.md)**. The measured model/GPU/cost
matrix is in **[TIERS.md](TIERS.md)**.

| | |
|---|---|
| Host | Linux, macOS, or WSL2; `python3` **3.9+** for `colabctl`, plus `ssh`, `ssh-keygen` |
| Terminal | Interactive TTY/terminal emulator for `colabctl app` (ANSI terminal; `TERM=dumb` gets a plain line-menu fallback; minimum 40×10 cells). Linux desktop launcher needs an XDG applications dir and a desktop that honors `Terminal=true`; macOS `.command` opens Terminal.app; WSL2 uses a WSL terminal/Windows Terminal WSL profile (best-effort) |
| Colab CLI | `colab` **0.8.1**, needs **Python 3.12+**, authenticated — [install separately](REQUIREMENTS.md#2-colab-cli) |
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
[REQUIREMENTS.md §1.1](REQUIREMENTS.md#11-install-the-host-tools).

## Install from the public repository

The project is distributed directly from the public GitHub repository
`https://github.com/milkboyinchina/colab-controller`. Release `v3.0.0` is
published at <https://github.com/milkboyinchina/colab-controller/releases/tag/v3.0.0>
with notes in [CHANGELOG.md](CHANGELOG.md). There is no installer script piped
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
[Requirements](REQUIREMENTS.md#1-host-machine) and
[Colab CLI](#colab-cli).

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
  [REQUIREMENTS.md §2](REQUIREMENTS.md#2-colab-cli)).
- The TUI's chat uses literal WSL loopback `127.0.0.1:18081`. Do not assume
  Windows `localhostForwarding` makes the endpoint reachable from a Windows
  app; use the in-TUI chat, or run a client inside WSL. WSL2 behavior is
  documented/tested only best-effort and is not part of the release gate.

## CLI quick start (advanced)

Run these from this `colab-controller/` directory. The guided setup path is:

```sh
./colabctl setup --dry-run   # strictly read-only/offline preview; no auth or network
./colabctl setup             # review first; default answer is No
./colabctl auth              # read-only non-interactive sign-in check
./colabctl start             # alias for `up`; asks before paid provisioning
```

`setup` detects prerequisites without installing anything automatically. On a
TTY it presents arrow-key menus (Up/Down or `j`/`k`, 1-9 jump, Enter select;
an `INPUT` hint is shown) for the account/plan, paid GPU (T4 or L4 with
~CU/hr and 10/40 CU hour estimates), and model; non-TTY, `TERM=dumb`, or
`COLABCTL_PLAIN_MENU=1` falls back to numbered prompts with an explicit
`INPUT: type a number ... and press Enter` line. The TUI also has its own
native styled Settings screens (action `7 Settings (plan/GPU/model/limits)`)
for changing the account type, model/overlay/context, CU budget and idle/wall
caps (including custom text entry) when the session is stopped; see
[Terminal UI](#terminal-ui-colabctl-app).
Setup keeps the previous file as
`colab.env.bak` (mode 0600). `./colabctl setup --restore` restores that backup
and refuses symlinks. Noninteractive flags: `--plan free|paid-t4|paid-l4`,
`--gpu T4|L4`, `--family`, `--model FAMILY/MODEL` (or a unique tier token),
and `--context`; without model flags the existing config model is preserved.
`./colabctl config --json` prints safe effective values (secret values are
never included); `./colabctl config set KEY=VALUE` edits only an allowlist of
non-secret keys.

On a prepared host, the manual CLI path remains available:

```sh
test -f colab.env || cp colab.env.example colab.env
chmod 600 colab.env
$EDITOR colab.env            # optional: GPU (T4/L4), model, budget, a different tier
# or noninteractive: ./colabctl setup --plan paid-l4 --model qwen4/UD-Q3_K_XL

./colabctl doctor            # preflight, zero cost
./colabctl selftest          # offline tests, zero cost
./colabctl up                # ~5–8 min paid / ~4–6 min Free-shaped; prints the endpoint
./colabctl start --verbose   # same, streams every step with elapsed timestamps
./colabctl status
```

`start`/`up` shows the current lifecycle step (Preflight, Provisioning VM,
Runtime, Profile, Bootstrapping, Waiting for engine, Tunnel, Supervisor), the
cold-start estimate for your plan, and elapsed / timeout wait time (the
spinner's timeout is `HEALTH_TIMEOUT`; the thin client keeps an extra 15-minute
grace margin); on an interactive terminal the current step line has an ASCII
spinner. `Waiting for engine`
updates about once a minute during the long model download and setup.
`--verbose` prints every step with `+m:ss` timestamps and no spinner for
logs/pipes; `--json-events` remains the machine-readable JSONL contract.

**Stopping mid-start is graceful:** while `STARTING`, open another terminal and
run `./colabctl down` (or in the TUI press Stop / Ctrl-X). Stop has priority:
the active Start is cancelled at the next safe checkpoint — including long
local `colab`/SSH waits, which are terminated promptly — and verified teardown
runs whenever provisioning may have started. `colabctl down` waits for the
`STOP CONFIRMED` / `TEARDOWN_UNVERIFIED` result. Pressing Ctrl-C in the `start`
terminal requests the same cancellation, exits 130 immediately, and leaves the
detached worker to finish teardown; confirm with `./colabctl down` or
`./colabctl status --plain` (which shows the current operation step and
elapsed time while `STARTING`).

The defaults are valid for a paid T4 — you do **not** need to edit `POLY_MODEL`
just to start. On a free tier, `TIER=auto` selects the `FREE_*` profile
(Inkling) automatically. `./colabctl setup` lets you pick another model from the
curated list (with footprint/speed notes) instead of editing by hand. See
**[MODELS.md](MODELS.md)** for every offered family/tier, Free-shaped options
and `config set` examples, and [TIERS.md](TIERS.md) before changing the model.

Then prove the endpoint works before configuring a client:

```sh
set -a; . clients-out/openai-generic/env; set +a
curl -s --max-time 15 "$OPENAI_BASE_URL/models" | head
curl -s --max-time 120 "$OPENAI_BASE_URL/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$OPENAI_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say ok\"}],\"max_tokens\":8}"
```

`curl` is only for this check — `colabctl` itself does not need it. For a
one-command light check of VM/engine reachability plus real inference speed,
run `./colabctl bench` (TTFT, decode/overall tok/s, token counts; `--runs`,
`--max-tokens`, `--timeout`, `--json`). Point any
OpenAI-compatible client at the rendered URL. When you are done:

```sh
./colabctl down              # stops the session, verifies the meter, records cost
```

> [!CAUTION]
> **If anything goes wrong — a failed or interrupted `up`, a closed terminal, a
> client that hangs — the VM may still be billing.** Run
> `./colabctl down --all`, then confirm with `colab usage` (0 active
> assignments) and `colab sessions` (no sessions listed).

## Commands

| | |
|---|---|
| `app` | interactive terminal UI (`tui.py`, TTY only): status card, Start/Stop, Cost/time-left, auth command + Retry + foreground fallback, endpoint copy (opt-in OSC 52), minimal streaming chat, and action `8` light speed benchmark; non-TTY prints CLI fallback; never holds the lifecycle lock |
| `install-launcher` | install user-level Linux `.desktop` (`Terminal=true`) or macOS `.command` launcher for `colabctl app`; refuses symlinks; WSL2 prints direct-run guidance |
| `uninstall-launcher` | remove the user-level launcher (idempotent; WSL2 reports nothing installed) |
| `up` | provision → install → start → tunnel → supervise → render clients; thin client of the detached worker; paid start needs interactive confirmation or `--yes`; human mode prints the current step and cold-start estimate, with an elapsed/max spinner on a TTY; `--verbose` streams every step with elapsed timestamps (no spinner); `--json-events` emits JSONL journal events (not with `--verbose`) |
| `start` | alias for `up` (same options and safety checks) |
| `down` | stop `COLAB_SESSION`, verify, record; thin client of the detached worker; human mode streams the current teardown step with a TTY spinner/elapsed time; if the session list is empty but active assignments remain, requests `colab stop --all` before verifying; `--all` forces stop-all when assignment lag remains; `--json` emits the versioned teardown result |
| `stop` | alias for `down` (same options and safety checks) |
| `setup` | guided config/prerequisite/auth wizard: arrow-key account/GPU/model menus on a TTY (numbered fallback), paid GPU cost estimates (T4/L4), curated model choices per plan; `--dry-run`, `--json`, `--yes`, `--restore`, `--offline`, `--install-cli`, `--plan`, `--gpu`, `--family`, `--model`, `--context` |
| `config` | safe effective config (`--json`) or allowlisted `config set KEY=VALUE` |
| `auth` | read-only non-interactive auth probe (`--json`); `--verify` runs the explicit foreground `colab usage` check |
| `status` | default output unchanged: session, health, VRAM, residency, supervisor; `--plain` adds durable state/deadlines/time-left and the current operation step/elapsed while starting/stopping; `--json` is the versioned app contract (exit 0 even when STOPPED; additive `operation` progress field) |
| `diagnose` | offline-by-default, whitelist-based, redacted diagnostic bundle; `--json`, `--live` (read-only auth probe only), `--output FILE` (mode 0600) |
| `metrics` | `/metrics` summary plus a per-request prefill/decode table |
| `bench` | light local VM/engine check: loopback `/health` + `/metrics`, then short bounded streaming completion(s) reporting TTFT, decode/overall tok/s and token counts; `--runs` 1-5, `--max-tokens` 8-512, `--timeout` 5-600 s, `--json`; never starts/stops the VM (a small completion uses GPU time); exit 1 when unreachable/failed |
| `cost` | current accrual + history; `--month`, `--session`, `--json` (versioned; existing `records`/`current` keys preserved additively) |
| `clients` | re-render `clients/` into `clients-out/` |
| `shell [cmd]` | `colab ssh`; closes the tunnel first, reopens it after. With `cmd`, runs one command |
| `pull <remote> <local>` | copy a file out over the ssh channel, verify each line as JSON, reopen the tunnel. It targets `COLAB_SESSION`; it has **no `--session` flag** |
| `logs` | tail bootstrap, server and engine logs; detects OOM markers and prints stop/lower-context/smaller-model recovery steps |
| `watch` | the supervisor: telemetry sampling, idle stop, hard-budget stop; auto-stop submits a thin-client Stop to the lifecycle worker |
| `watch pause [min]` | keep the idle and budget stops armed but ignore engine restarts (default 180 min) |
| `watch stop` | stop the supervisor — **also disables the idle and budget stops** |
| `models [family]` | tiers known to work per family; full setup list in [MODELS.md](MODELS.md) |
| `doctor` | preflight checks, including an `.env` syntax and typo diff |
| `lint` | scan tracked files for secrets (see [Publishing](#publishing) for known false positives) |
| `selftest` | offline tests of the pure functions — run before you trust `up` |

### Setup, auth and spend safety

- **Free-shaped vs paid:** The `TIER=free` profile never says “paid GPU”; it
  requests the 12 GB T4 / inkling profile and states that **CU metering
  depends on your Colab account** (on a Pro/Pro+ account even a standard
  shape can consume compute units; verify with `colab usage`/the ledger).
  Paid T4/L4 report separate conservative startup estimates. A noninteractive
  paid `start`/`up` without `--yes` fails safely before provisioning; the
  harness never silently adds `--yes`.
- **Setup GPU/model/cost:** setup offers only the measured paid GPUs (T4:
  ~2.17 CU/hr, 10 CU ≈ 4.6 h, 40 CU ≈ 18.4 h; L4: ~2.72 CU/hr, 10 CU ≈ 3.7 h,
  40 CU ≈ 14.7 h); `G4/H100/A100` remain manual `colab.env` settings. Model
  choices cover the families in `KNOWN_MODELS` on paid plans (unmeasured
  entries are marked and add a review warning); Free-shaped lists the measured
  compatible `inkling / UD-Q2_K_XL @ 32K` plus two upstream-estimated fits for
  the 15 GiB T4 / 12 GB RAM profile — `inkling / IQ3_S` (12.0 GB, 3.5-bit
  GSQ-RCO) and `lfm25 / UD-Q3_K_XL` (10.9 GB, 24B-A2B; LFM Open License v1.0
  has a commercial revenue cap) — marked unmeasured with a review warning; it
  rejects qwen4 (needs 16-20+ GB RAM vs ~12 GB Free T4). Selected model keys
  are written as `POLY_*` for paid or `FREE_*` for Free-shaped; contexts are
  recommended per model/GPU and can be overridden with `--context` or
  `colabctl config set`.
- **Budgets:** Light = 5 soft / 10 hard CU; Standard = 20 soft / 40 hard CU;
  Custom accepted. Soft/hard are **per-session** thresholds over the current
  session's accrued CU only: soft warns only (the TUI home screen warns when
  approaching/over, plus settings explain both); hard auto-stops the running
  session; each new session starts at 0 CU and historical ledger spend is not
  a total limit. **Free-shaped profiles have no local CU soft/hard limits**;
  CU metering depends on your Colab account. **Google Colab may stop the
  Free-shaped VM without warning** — save work often and verify teardown with
  `colab usage` (shown as a TUI home/settings/start warning). Local thresholds
  are not guaranteed account caps; polling or settlement delay can overshoot.
  Conservative estimates: 10 CU ≈ 4.6 T4 h or 3.7 L4 h; 40 CU ≈ 18.4 T4 h or
  14.7 L4 h.
- **Dry run:** `./colabctl setup --dry-run [--json]` performs no network,
  Colab, OAuth, keyring unlock, keygen, install, worker start or writes — it
  leaves the checkout and `HOME` untouched, overrides `--yes`,
  `--install-cli` and autostart, and reports `AUTH_UNKNOWN` / `DRY_RUN_NO_AUTH`.
- **Auth ordering:** `start`/`up` refuses to provision until the read-only
  probe reports `authenticated`. If unauthenticated or `AUTH_UNKNOWN`, run
  `colab usage` in a separate terminal, then `./colabctl auth` (Retry). If
  Retry still reports `AUTH_UNKNOWN`, the explicit user-triggered foreground
  fallback is `./colabctl auth --verify` (runs `colab usage` with inherited
  TTY). No in-app OAuth or browser automation is claimed.
- **Offline/read-only:** `setup --offline` or `COLABCTL_OFFLINE=1` skips auth
  and install commands; setup detects a read-only checkout and refuses to
  write. Wizard-written configs enable `CLEANUP_ON_FAILURE=true` after the
  verified teardown/death-recovery tests; failures then use the same verified
  teardown as `down --json`. The manual `colab.env.example` default
  deliberately stays `false`.

## Configuration

`colab.env` overrides `colab.env.example`, which supplies **all defaults** — a
missing key is never an error. The example is also the schema: `doctor` reports
unknown keys and syntax errors, so a typo surfaces instead of silently defaulting.

`COLAB_SESSION` defaults to the neutral name **`colab-gpu`** (not tied to a
model or GPU, so running Inkling/LFM/etc. is not labeled `qwen4-t4`). Change it
with TUI Settings `7` → `1 Account type / GPU` → `4 Change session name`,
`./colabctl config set COLAB_SESSION=my-name`, or by editing `colab.env`; it
applies to the next Start. An existing local `colab.env` that already has
`COLAB_SESSION=qwen4-t4` keeps that value until changed. Stop an existing
session before renaming it (the setting does not rename a live runtime).

Six settings are traps; the example comments each one:

| Key | Trap |
|---|---|
| `POLY_PORT` | **Never 8080.** Colab's own `node` process owns it and answers `/health` with 404, which looks like a dead engine. `colabctl` refuses 8080. Default `auto` probes 8081–8099 inside the VM. |
| `POLY_REF` | Default `latest-release` pins the latest stable PolyStrata release so setup downloads its matching ready-made `strata-poly` engine; `main` can be ahead of the release asset and fall back to a slow local compile. |
| `POLY_KV` | The engine default is `int8`, not `q8_0`. Omitting it silently changes the cache format. |
| `POLY_MODEL` | Must be valid **for** `POLY_FAMILY`. The installer accepts a union of tokens, so a mismatch only fails after the download starts. |
| `OVERRIDE_SHA256` | An override with no resolvable checksum is **refused**, not silently accepted. With it empty, bootstrap resolves `SHA256SUMS.txt`, `SHA256SUMS`, or the file's Hugging Face LFS SHA-256. See [MODELS.md](MODELS.md#using-your-own-model-of-choice) for using uncurated Hugging Face models, your own model, compatible uncensored/abliterated fine-tunes and `OVERRIDE_VARIANT` syntax. |
| `TUNNEL_PORT` | Fixed on purpose: rendered client configs point at it. If it is busy, `up` fails rather than moving it. |

`setup`, `config set` and preflight validate bounds: `POLY_CONTEXT`/`FREE_CONTEXT`
1024–1048576; `IDLE_MIN` 0–10080 (`0` = no idle stop); `MAX_SESSION_MIN`
1–10080 and at least `IDLE_MIN` when idle stop is enabled; `WATCH_POLL` 5–600
seconds; `UNREACHABLE_STOP_MIN` 1–1440 minutes; `HEALTH_TIMEOUT` 120–7200
seconds; `PRO_MIN_RAM_GB` 4–1024; `TUNNEL_PORT` 1024–65535 (fixed, not
`auto`); `POLY_KV` one of the engine cache types; `POLY_REF` either
`latest-release` or a safe git tag/branch such as `v0.2.20-poly.15` or `main`;
`COLAB_PROJECT`/`POLY_DATA` safe absolute paths (not `/` or `/content`, no `..`
segments). Time-valued inputs also accept duration strings and normalize to
the stored unit: `IDLE_MIN`, `MAX_SESSION_MIN`, `UNREACHABLE_STOP_MIN` accept
bare minutes or `30m`, `1h`, `1.5h`, `2h`, `1h30m`, `7d`; `WATCH_POLL` /
`HEALTH_TIMEOUT` accept seconds or `45m`, `5m`, `1h`, `2700s`. The same forms
work in interactive setup prompts, `setup --idle-min`/`--max-session-min`,
`config set`, and `watch pause` (for example `./colabctl watch pause 3h`).
Interactive
setup re-asks immediately for invalid custom budget or cap values, and reviews
warn about paid cost for long caps (`>24 h`), a disabled idle stop, or a wall
cap that is not longer than the typical cold start for the selected plan.

Port availability is checked before provisioning: `setup` tests the local
`TUNNEL_PORT` and reports a next-free suggestion without changing it; `doctor`
does the same. `POLY_PORT=auto` probes `8081–8099` inside the VM at Start,
while a fixed `POLY_PORT` is checked for availability inside the VM before the
bootstrap download begins (busy fixed port fails `PORT_BUSY` early).

### SSH key

`colabctl` generates a **dedicated** key at `~/.ssh/colabctl_ed25519` on first
use (no passphrase, so it can run unattended) and never touches your personal
keys. Set `TUNNEL_IDENTITY` to reuse an existing one, or `AUTO_KEYGEN=false` to
refuse generation.

### Free tier

Qwen4-35B-A3B needs a ~20 GB RAM floor because of its 11.52 GiB PLE n-gram table;
a free-tier T4 has 12 GB (≈12.7 GiB), so the default profile cannot fit.

`TIER=auto` measures RAM after the VM is up and selects the `FREE_*` profile.
The shipped fallback is **Inkling 2 Mini `UD-Q2_K_XL`** (9.7 GB, no PLE table).
**Measured on a free-tier T4 (2026-12-14):** 100 % resident at 32 K,
**24.6 tok/s** decode on a 27,688-token prompt, **427.9 tok/s** prefill, and
**1.14 GiB `RssAnon`** — the free path works.

> **Billing note:** `TIER=free` is a **Free-shaped profile** (no High-RAM
> request), not a guarantee that the account is unmetered. A Pro/Pro+ account
> can still consume CU on a standard T4; check `colab usage` and the ledger.
> Use a genuinely non-metered Free account for zero-CU runs. The Free plan in
> `setup` sets `HEALTH_TIMEOUT=2700` as a generous bound for slower 2-vCPU
> setup and model downloads; the ready-made-engine cold start was ~4m13s on a
> Free T4.

Which model, quant and GPU to pick, with speed and cost for each, is in
**[TIERS.md](TIERS.md)**. The full list of setup choices — including the
Free-shaped `inkling / UD-Q2_K_XL` default and the unmeasured
`inkling / IQ3_S` / `lfm25 / UD-Q3_K_XL` fits — with download sizes and
compatibility notes is in **[MODELS.md](MODELS.md)**. Compatible uncensored and
abliterated community fine-tunes (Qwen4, Inkling, LFM2.5, Qwen3.6, Ornith,
Gemma 4) with overlay configuration are in the
[uncensored / abliterated section](MODELS.md#uncensored--abliterated-models).

## Using your own model of choice

`colabctl setup` only lists the curated `KNOWN_MODELS` choices. You can still
run **existing Hugging Face ready-made GGUF models we did not curate** as well
as your own fine-tune, quantization or abliterated model with the **custom
trunk overlay**:

1. Check the GGUF's architecture matches a supported base family (see
   [MODELS.md](MODELS.md#using-your-own-model-of-choice)) and choose that base
   family/tier with `setup` (for example
   `--plan paid-t4 --family qwen36 --model UD-Q2_K_XL` or
   `--plan free --model inkling/UD-Q2_K_XL`).
2. Point at the Hugging Face repository containing the ready-made GGUF
   (`owner/repo`); private/gated repositories need `HF_TOKEN` in `colab.env`.
3. Set the overlay either in TUI Settings (`7` → `2 Model / overlay` → `c`
   Custom HF GGUF overlay, entering `owner/repo [variant] [sha256]`, then
   `6 Review & apply`; `0` clears it) or by editing `colab.env` directly —
   `OVERRIDE_*` keys remain outside `config set`'s allowlist — setting
   `OVERRIDE_HF_REPO`, `OVERRIDE_VARIANT` (path prefix or filename/quant
   selector such as `Q4_K_M`), and optionally `OVERRIDE_SHA256` (empty means
   resolve from `SHA256SUMS.txt`, `SHA256SUMS`, or HF LFS metadata; unresolved
   checksums are refused; pin the hash for uncurated repos whose files may
   change).
4. Run `./colabctl doctor` then `./colabctl start`. Bootstrap resolves the
   file, verifies SHA-256 before replacing anything, keeps the official file
   as `*.gguf.official`, and logs the result; check `./colabctl logs` if needed.
5. To switch/revert, clear or change the `OVERRIDE_*` values and start again
   (each Start is a fresh VM).

For a family/model that upstream PolyStrata `setup.sh` supports but this
harness's `KNOWN_MODELS` does not list, edit `POLY_FAMILY`, `POLY_MODEL`,
`POLY_CONTEXT`, `POLY_KV` (and `POLY_MTP`/`POLY_DRAFTER` as needed) manually
in `colab.env`; `setup`/`config set` intentionally reject names outside the
built-in list. Local GGUF files on your computer are not uploaded by
bootstrap — host them on Hugging Face for the overlay, or copy them to the VM
and run PolyStrata manually via `colabctl shell`. Full step-by-step
instructions (including compatible uncurated Hugging Face models, multi-shard
Qwen4 rules, checksum commands, examples and caveats) are in
**[MODELS.md](MODELS.md#using-your-own-model-of-choice)**.

## What `up` does

Failures read better when the step is numbered.

```
 1  preflight: binaries, ports, key, ints, .env syntax     (zero cost)
 2  read balance, provision the VM
 3  measure RAM, choose profile, resolve POLY_PORT
 4  upload bootstrap.sh, patch_config.py, remote.env
 5  bootstrap: python3 shim, clone engine, setup.sh --no-start
 6  bootstrap: optional POLY_PREFETCH tiers
 7  bootstrap: optional override trunk, verified before it replaces anything
 8  bootstrap: patch context/kv/port and PROVE the port applied
 9  bootstrap: start the engine detached
10  poll /health from inside the VM
11  open the ssh tunnel and verify 200
12  start the supervisor, render client configs
```

Everything after step 2 runs inside the detached lifecycle worker. On failure
the worker reports whether billing may still be active and how to stop it;
`CLEANUP_ON_FAILURE=true` (enabled by wizard-written configs, false in the
manual example) instead performs the same verified teardown as `down --json`
and records `TEARDOWN_UNVERIFIED` with preserved state if verification fails.

## Status, diagnostics and lifecycle safety

- **Durable status model:** `STOPPED`, `STARTING`, `READY`, `DEGRADED`,
  `STOPPING`, `ERROR` with operation IDs/reasons in `state/status.json`.
  The supervisor persists `started_at`, `last_activity_at`, `idle_deadline`
  and `wall_deadline` in `state/supervisor.json`. Missing or stale values are
  reported as `null`/unknown with `estimate_source` and `unknown_fields`; an
  exact idle deadline is never inferred from `IDLE_MIN` alone. Supervisor
  activation requires a live supervisor pid **and** that initial state write
  with `started_at`/`wall_deadline`, not merely `watch.pid`.
- **Status interfaces:** default `colabctl status` output is preserved
  byte-for-byte. `status --plain` prints the plain-language state, deadlines
  and honest unknown/time-left labels (exit 0 if a session is live, else 1).
  `status --json` prints `schema_version`, `state`, operation/reason,
  session/tunnel/engine/supervisor/profile, plan/metering (Free-shaped
  profiles report account-dependent metering; verify with `colab usage`),
  balance/assignments, `started_at`, `last_activity_at`,
  `idle_deadline` (`null` when idle stop is disabled), `wall_deadline`,
  `idle_cap_disabled`, `estimate_source`, `time_left`, `unknown_fields`,
  `errors` and `poll`; it exits **0 whenever it emits a
  valid document, including `STOPPED`** (nonzero only for command failure).
  Overlapping live polls are coalesced through a file lock and cached snapshot
  so slow Colab calls cannot stack up. `--plain` and `--json` are mutually
  exclusive.
- **Stable errors:** failures map to stable codes (`MISSING_CLI`, `NO_AUTH`,
  `AUTH_UNKNOWN`, `NO_ENTITLEMENT`, `PORT_BUSY`, `MODEL_MISMATCH`,
  `HEALTH_TIMEOUT`, `WALL_CAP`, `STALE_SESSION`, `KEYRING`, `TEARDOWN_UNVERIFIED`,
  `BUDGET_REACHED`, `SUPERVISOR_ACTIVATION`, …) with
  `What happened / What it means / What to do` text. Structured event/down
  errors include the code and redacted detail.
- **Diagnostics:** `colabctl diagnose [--json] [--live] [--output FILE]` is
  whitelist-based and offline by default (`--live` only runs the read-only
  non-interactive auth probe). It never reads `state/remote.env`, balance
  files, identities, raw `colab.env` or prompts, and generically redacts
  Bearer/JWT/OAuth/HF tokens, token query strings, and Unix/macOS/WSL/Windows
  home paths. `--output` writes atomically with mode 0600.
- **Lifecycle ownership:** only the detached `_lifecycle-worker` holds
  `state/colabctl.lock` and executes Start/Stop. Synchronous `up`/`start`/
  `down`/`stop` (`--json-events`/`--json`) and `watch` auto-stop are thin
  clients: they ensure the worker is running, atomically enqueue a request
  under `state/lifecycle/requests/`, tail the 0600 bounded journal
  (`state/lifecycle/journal.jsonl`) by `operation_id`/sequence, and exit with
  the operation's exit code. The worker runs in its own session/process group
  with `stdin=DEVNULL`, stdout/stderr in a private `state/lifecycle/worker.log`,
  and ignores SIGHUP. Heartbeat is ~2s, lease TTL 15s, watchdog poll ≤2s;
  stale pending request/cancel files expire after 10 minutes with operation-ID
  validation.
- **Stop/SIGINT semantics:** Stop has priority, cancels Start at safe
  checkpoints, and deduplicates idempotent concurrent requests. SIGINT on
  `up`/`start` enqueues cancellation and reports exit 130 plus the operation
  ID without killing the worker; SIGINT on `down`/`stop` is ignored while
  verified teardown finishes. In-flight uncertain remote operations are
  recorded `uncertain` and reconciled through assignments/sessions, never
  assumed stopped. Unverified teardown preserves `started_at`,
  `balance_at_start`, `profile`, `ports`, `gpu` and billing context under
  `TEARDOWN_UNVERIFIED` and does not finalize the ledger.
- **Startup watchdog and honest limits:** an independent detached watchdog is
  launched before provisioning; if the worker dies before supervisor
  activation it performs verified teardown or records `TEARDOWN_UNVERIFIED`,
  and after activation it hands off/exits. No host-side component can
  guarantee immediate cleanup after host power loss or SIGKILL of all local
  components (worker + watchdog + supervisor); the journal records the active
  state and the next launch reconciles. Never assume billing stopped without a
  verified teardown result.
- **Versioned contracts:** `up`/`start --json-events` emits one JSONL event per
  journal record (`schema_version`, `seq`, `operation_id`, `phase`, `at`,
  `terminal`, `exit_code`, redacted `message`/`error`, whitelisted `data`);
  `down --json` preserves `stop_requested`, `assignment_count`,
  `remaining_sessions`, `verified`, `error` and adds `schema_version`,
  `command`, `operation_id`, `code`, `message`, `error_info`. `cost --json`
  keeps `records`/`current` and adds `schema_version`, budget, accrued/
  estimated CU, soft/hard totals, effective caps and next action. `budget`
  reports `spent`/`session_spent` for the current session, `scope: "session"`,
  and historical `ledger_cu` separately (history is not a limit). JSON/events
  never contain secrets, prompts or model output.

## Terminal UI (`colabctl app`)

On a prepared, authenticated machine with an interactive TTY:

```sh
./colabctl setup        # once: config, prerequisites, sign-in guidance
./colabctl app          # terminal UI (non-TTY prints CLI fallback commands)
./colabctl install-launcher   # optional desktop/macOS launcher for `app`
```

The launchers only start the same TTY-only `colabctl app` process; WSL2 runs
`./colabctl app` directly (see [Launchers](#launchers)).

The TUI is stdlib-only (`tui.py`, no HTTP server/listening socket, no browser
or external assets). It owns terminal rendering/input on one nonblocking UI
thread; status/config/auth/cost subprocesses, lifecycle thin clients and chat
streaming run in workers with bounded queues, so a hung stream cannot block
Stop, quit confirmation or resize. `TERM=dumb` uses the plain line-menu
fallback with `select`/timeout polling (never blocking `input()`).

Screens/actions:

- **Status card:** a sectioned home screen (`STATUS`, `CONNECTION`, `USAGE`,
  `ACTIVITY`, `ACTIONS`, `ACTION INPUT`, `NOTICE`) with aligned fields,
  wrapped values and a compact two-column action key map, so status,
  endpoint/auth, cost, activity logs and actions are visually separated. An
  `ACTION INPUT` section explains how to choose an action (type a number/key;
  runs immediately in ANSI terminals, or type then press Enter in the plain
  fallback) and shows an `Action: [ _ ]` input box that echoes the typed
  selection in plain mode. Start and quit confirmation screens use the same
  `ACTION INPUT` section/box with their own y/n or k/s/c instructions, Chat
  has a `CHAT INPUT` section above its message box, and `STOPPING SESSION`
  shows a locked `Action: [ locked — stopping, exiting automatically ]` box
  explaining that no input is needed. Uses colour/bold ANSI styling only
  when the terminal supports it (plain output for `TERM=dumb`), and on short
  terminals prunes hints, optional details and old progress lines first while
  keeping actions and notices visible. Shows durable state/reason,
  session/tunnel/engine, model/profile, plan, cost meter, time-left with
  honest `unknown` when deadlines are missing/stale, and the persisted
  deadline semantics. While a Start or Stop operation is active, the
  `ACTIVITY` progress header (and the `STOPPING SESSION` screen) shows an
  animated ASCII spinner and elapsed time, and long progress lines wrap
  instead of truncating; the bootstrapping step includes an ETA in minutes
  (~4–6 min Free-shaped, ~5–8 min paid). The UI redraws ~5×/second only while
  an operation is active so the animation keeps moving during long silent
  download/teardown waits.
- **Start:** disabled until auth verifies; requires an explicit TUI confirmation
  (default No). Only after confirmation does the paid path pass `--yes` to
  `colabctl start --json-events`; Free starts omit `--yes`. Start is disabled
  while starting and progress streams from operation events/journal. Stop is a
  global action (`3` on menus or `Ctrl-X` on every screen, including during
  Start, Chat, auth guidance and error notices) using `colabctl stop --json`.
- **Stop truth:** the UI says billing stopped only after a verified teardown
  (`verified: true`, `code: OK`). `TEARDOWN_UNVERIFIED` is shown as “billing may
  still be active” with `colabctl down --all` guidance.
- **Settings (action 7):** native TUI screens in the same sectioned
  style/`ACTION INPUT` box (no foreground setup wizard) for changing account
  type (Free-shaped vs Paid T4/L4), Colab CLI session name, model family/model,
  context, CU budget and idle/wall caps. Account type / GPU also offers
  `4 Change session name` (`COLAB_SESSION`; neutral default `colab-gpu`, not
  tied to the model/GPU; applies to the next Start and does not rename an
  already-running old session). The model picker lists every family/tier in
  [MODELS.md](MODELS.md) for both Free-shaped and paid plans, with its size
  and measured/upstream-estimated/unmeasured note (paginated with `n`/`p` on
  short terminals); the family screen also offers `u` for the curated
  uncensored/abliterated overlay catalog from `MODELS.md`, `c` for a custom
  Hugging Face GGUF overlay (`owner/repo [variant] [sha256]`, on the current
  base family/model), and `0` to clear an active overlay. Overlay selections
  are unmeasured, clear `OVERRIDE_SHA256`, set
  `OVERRIDE_ALLOW_UNVERIFIED=false`, and show checksum/Gemma-4 KV caveats in
  review. Model choices are allowed as long as estimated weights + KV cache +
  overhead fit combined GPU VRAM + VM RAM (Free-shaped ~12 GB RAM / T4 15 GiB
  VRAM ≈ 27 GB combined; paid High-RAM ~50 GB RAM / T4 15 GiB or L4 24 GiB
  VRAM ≈ 65/74 GB combined). A model **larger than the GPU card (VRAM)** is
  allowed when that combined estimate fits, marked `[>VRAM risk]`, and warned
  at selection, Settings and review that experts/KV stream from system RAM
  and generation may be slower and unstable or cause a VM OOM; a model whose
  minimum memory (~1K context) exceeds combined memory is rejected as
  `[does not fit]`. Context, CU budget and idle/wall caps
  screens have a `Custom` text-entry option (`5`/`3`/`5`); caps accept
  `idle=45m wall=3h` or `45m 3h` (minutes or `m`/`h`/`d` durations, idle
  `0-10080`, wall `1-10080`, idle <= wall when enabled); typed custom input
  shares the `ACTION INPUT` box (`Input: [ ... ]`), empty Enter backs out and
  `Esc` still discards all changes. Context choices estimate
  weights + KV cache + overhead against combined GPU VRAM + VM RAM
  (Free-shaped ~12 GB RAM / T4 15 GiB VRAM ≈ 27 GB combined; paid High-RAM
  ~50 GB RAM / T4 15 GiB or L4 24 GiB VRAM ≈ 65/74 GB combined):
  `[does not fit memory]` and rejection/apply-block happen **only** when the
  estimate overflows combined GPU+VM memory; contexts above the `MODELS.md`
  recommended default (e.g. inkling 64K/128K on Free-shaped, qwen4/Q2 128K+
  on T4) are allowed with a warning and marked `[fits memory; unvalidated]`
  when the estimate fits. If OOM happens despite the estimate, the warning and
  [Troubleshooting](#troubleshooting) give the recovery steps: stop/verify
  billing, lower Context or choose a smaller model after the session stops.
  CU budget
  screens explain that thresholds are **per-session only** (soft = warning
  only; hard = auto-stop for the running session; each new session starts at
  0; historical ledger is not a total limit); the TUI home shows the same
  rules and warns when the session approaches or crosses the soft limit (and
  when the hard limit is reached). Free-shaped profiles show no local CU
  soft/hard limits at all (account-dependent metering) and display an
  essential warning that Google Colab may stop the Free-shaped VM without
  warning. Home/Start configured-model display and `Model ID` use the
  Free-shaped `FREE_*` values (falling back to `POLY_*`) while stopped and
  the live status profile while running, so applied Settings are reflected
  immediately. `6 Review & apply` shows the pending
  `colab.env` diff and actions `1/y Apply`, `2/b Back` (keep pending changes),
  and `3/n Cancel` (discard all changes and return home); `Esc` cancels the
  whole settings flow and discards changes on any settings screen, and `b`
  goes back one level. Apply writes through fixed-argv
  `colabctl config apply --json` (validated allowlisted non-secret JSON on
  stdin, including safe `OVERRIDE_*`/`KEEP_ORIGINAL` overlay keys; backup kept
  as `colab.env.bak`), then returns home and reloads config/status/cost/auth.
  Manual upstream families outside `KNOWN_MODELS`, secrets and local GGUF
  uploads stay manual `colab.env`/`colabctl shell` paths. It is disabled while
  the session is live, starting, stopping or status has not loaded yet.
- **Auth:** shows the exact separate-terminal command (`colab usage`), a
  **Retry** action that only re-runs the read-only `colabctl auth --json` probe,
  and an explicit **Foreground verify auth** action (`colabctl auth --verify`)
  when the probe keeps returning `AUTH_UNKNOWN`. The TUI never starts OAuth or
  a browser flow, and Start stays blocked until verified.
- **Endpoint/copy:** a validated literal loopback endpoint
  (`http://127.0.0.1:<TUNNEL_PORT>/v1`) is shown as selectable text with
  manual-selection instructions and an explicit live/offline status line
  (`[LIVE: tunnel up, session ready]`, `[OFFLINE: ...]` with the reason) so
  the configured URL is not mistaken for a listening endpoint while stopped.
  The served `Model ID` (the value harnesses should use as the model name) is
  printed directly under the endpoint on the home screen and chat header.
  The explicit copy action emits OSC 52 only
  when `COLABCTL_OSC52=1`/true and `TERM` is known (not `dumb`/empty), and only
  ever copies that validated endpoint—never model/log/status text.
- **Speed check (action 8):** runs the same light benchmark as
  `colabctl bench` in a worker when the session is `READY`/live: probes the
  loopback `/health` and `/metrics`, sends one short bounded streaming
  completion to `/v1/chat/completions`, and reports reachability, engine
  state/context, TTFT, decode tok/s and token count in the `NOTICE` section.
  It never starts or stops the session and refuses to run while stopped,
  starting or stopping.
- **Chat:** direct loopback streaming (`127.0.0.1:<TUNNEL_PORT>/v1/chat/completions`)
  with proxies ignored, redirects rejected, no credentials, bounded request
  input/history, bounded sanitized scrollback, cancellation-aware timeouts,
  partial-chunk/disconnect handling, first-token time and decode speed.
  Streamed chunks stay on the same line (breaking only on actual newlines from
  the model) and long lines wrap to the terminal width with continuation
  indent. The chat viewport scrolls with Up/Down, PageUp/PageDown, Home/End
  and the mouse wheel, shows `latest`/`scrolled up` line-range indicators, and
  keeps the input visible; new streamed output does not move a scrolled-up
  view (End returns to latest, sending a message jumps to latest). Plain
  terminals can use `/up`, `/down`, `/pgup`, `/pagedown`, `/top`, `/bottom`.
  Reasoning content (`reasoning_content`) is shown separately as
  `assistant> [thinking] ...`; decode speed uses visible answer tokens only
  (`N visible (+M reasoning) tokens`), and a reasoning-only completion is
  labeled clearly instead of reporting a bogus tokens/second figure. Leaving
  chat or pressing Esc cancels the active response and closes the upstream
  connection.
- **Sanitization:** model output, status/errors and journal fields are stripped
  of 7/8-bit ANSI/OSC/DCS/APC/PM/SOS sequences (including unterminated ones),
  C0/C1 controls, CR rewrites, invalid UTF-8 and Unicode bidi/format controls
  before rendering. Only trusted UI code emits screen/OSC 52 controls.
- **Optional chime:** set `COLABCTL_BELL=1` (or `true`/`yes`/`on`) to emit a
  terminal bell when an operation/status change or benchmark/settings
  completion finishes; default off, suppressed for `TERM=dumb`/plain output,
  and rate-limited by a short cooldown so state/event bursts chime once.

Lifetime and recovery:

- The TUI uses fixed-argv thin CLI clients (`config/auth/status/cost --json`,
  `start --json-events [--yes]`, `stop --json`) and reads the lifecycle journal
  read-only for reconnect/replay; it never acquires `state/colabctl.lock` or
  writes the request queue. Its own lock is `state/app-instance.lock`.
- A persistent on-screen warning states that closing the terminal or quitting
  does not stop the Colab session/billing. Deliberate quit (`q` or Ctrl-C)
  asks for confirmation: **keep running and exit** is the default; **Stop**
  runs verified teardown before exit and stays on a dedicated
  `STOPPING SESSION` screen (with current state/operation/progress and a
  “TUI will exit automatically” message) until teardown verification
  completes instead of returning to the home screen. Navigation keys are
  ignored on that screen. `SIGHUP`/`SIGTERM`/EOF exit the UI only
  and print the billing warning; the detached worker/watchdog/supervisor remain
  responsible and the next launch reconnects the journal/reconciles.
- Honest limit: no host-side component can guarantee immediate cleanup after
  host power loss or SIGKILL of every local component (worker + watchdog +
  supervisor). The journal records active state and the next launch reconciles;
  never assume billing stopped without a verified teardown result.

## Client configs

`up` renders `clients/` into `clients-out/` with the live endpoint baked in:

```
clients-out/
├── opencode/config.jsonc      merge the block into "providers"
├── pi/models.json             merge the provider into ~/.pi/agent/models.json
├── dsh/cordis.patch.yml       merge into the profile's cordis.patch.yml
├── openai-generic/env         source it for any OpenAI-compatible client
├── litellm/config.yaml        litellm --config config.yaml
├── continue/config.json       merge into "models"
└── aider/env                  source before running aider
```

Adding a harness is dropping one file with `{{BASE_URL}}`, `{{MODEL}}`,
`{{FAMILY}}`, `{{CONTEXT}}` — no code change. See `clients/README.md`.

## Cost

`down` records the measured balance delta into `ledger.jsonl` and renders
`ledger.md` from it. **Each record carries the GPU**, so cost is attributable per
card and the tariff is remembered instead of re-discovered:

```sh
colabctl cost            # current accrual, balance, month-to-date, per model, per GPU
colabctl cost --rates    # median and observed range per GPU, plus tokens per CU
colabctl cost --month 2026-12
colabctl cost --json
```

**Tokens per CU is the metric that compares cards.** CU per hour is not: a card
that is 3× faster at 6× the price is worse per token. Every session records
`output_tokens`, `tokens_per_cu` and `cu_per_1m_output`, so the answer is
recalled rather than re-derived. See `TIERS.md` §8.1.

The balance delta is authoritative. The CLI's `Usage rate` matched the later
sessions (2.12–2.15 CU/hr effective against 2.17 advertised); the earlier
1.41 CU / 49 min reading (1.72 CU/hr) was a settlement artifact, not a real
discount. Always budget from the balance delta.

**Settlement lag:** Colab's balance can settle minutes after teardown. A paid
ledger row is written as `settlement: pending` with start/seen balances and
marked with `*` in `ledger.md`; the recorded `cu_used` is provisional. Later
`colabctl cost`, `down`, or `start`/budget checks reconcile it against the
current balance (updating `cu_used`/rate/tok-per-CU when the balance drops) and
mark it `settled` after a stable confirmation window or before the next start.
No reconciliation runs while a session is active or teardown is unverified.

`down` stops only `COLAB_SESSION`. If other sessions exist it warns and tells you
to run `colabctl down --all`; the last line of a clean teardown is
**`STOP CONFIRMED: 0 active assignments, no sessions listed`**. If the session
list is empty but `colab usage` still reports an active assignment (orphan VM
or meter lag after an earlier stop), `down` requests `colab stop --all` before
verifying instead of waiting passively.

> **Teardown truth:** `down` parses the actual bracketed `colab sessions`
> formats (including orphaned `[?]` assignments and malformed output),
> verifies both active assignments and listed sessions, and only prints
> `STOP CONFIRMED` after verification. When `colab sessions` is empty but
> `colab usage` still briefly reports the just-stopped assignment (Colab meter
> lag), `down` polls for up to 180s (36 × 5s) for the count to reach zero before
> reporting `TEARDOWN_UNVERIFIED`, emitting progress updates during the wait.
> Unverified teardown returns nonzero and
> preserves state under `TEARDOWN_UNVERIFIED`; verify independently with
> `colab usage` (0 active assignments) and `colab sessions` (no sessions
> listed) when in doubt. Retrying Stop clears the previous operation's stale
> progress lines in the TUI, and while the new Stop is actively running the
> TUI shows `STOPPING` rather than the old `TEARDOWN_UNVERIFIED` marker.

**The budget is per session, not a total ledger limit.** `CU_BUDGET_SOFT` /
`CU_BUDGET_HARD` in `colab.env` apply only to the current session's accrued CU;
each new session starts at 0 CU and historical `ledger.jsonl` spend is reported
separately (never counted as a total limit or start gate). Soft is a warning
threshold only (the TUI home warns when approaching/over and the settings
screens explain both limits); hard auto-stops the running session when crossed
by the supervisor. These are local thresholds, not guaranteed account caps, and
polling/settlement delay can overshoot. `doctor` and `cost` print the per-session
standing and historical ledger separately. **Free-shaped profiles have no
local CU soft/hard limits** (only account-dependent metering); Google Colab
may stop the Free-shaped VM without warning, so save work often and verify
teardown with `colab usage`.

**Sessions also have idle and wall caps.** `IDLE_MIN` (default 30) stops the
session after that many minutes with no requests; `IDLE_MIN=0` disables the
idle stop for always-available use. `MAX_SESSION_MIN` (default 180, required
≥ 1) is the absolute maximum session duration, even if requests keep arriving;
`0` is not allowed, so a session cannot run unbounded. The supervisor stops on
whichever enabled limit is reached first. With `IDLE_MIN=0`, a **paid** session
can keep consuming compute units while idle until the wall cap or hard budget
threshold stops it (and a Free-shaped profile on a metered Pro/Pro+ account has
no local CU budget gate, so the wall cap is the backstop); the setup wizard
prints this warning. Per-test timeouts belong in the sweeps themselves. Change
the caps later with `./colabctl config set IDLE_MIN=45m MAX_SESSION_MIN=2h`
(example values; duration forms like `1h`/`90m` are accepted and stored as
integer minutes; edits only those allowlisted keys in `colab.env` and keeps a
mode-0600 backup), or edit `colab.env` directly. Changes apply to the next
session/supervisor start.

**Cold start and the caps:** the wall timer starts when VM provisioning
finishes (just before bootstrap), so cold start **counts toward**
`MAX_SESSION_MIN`. If the wall cap is reached while the engine is still cold,
Start fails with `WALL_CAP`, forces verified teardown, and does not wait for
the rest of `HEALTH_TIMEOUT`. Keep `MAX_SESSION_MIN` longer than a typical cold
start (~5–8 min paid, ~4–6 min Free-shaped); setup warns otherwise. The idle
timer starts only when the supervisor activates after `/health` is ready, so
cold start **does not consume** `IDLE_MIN` and cannot trigger an idle stop
before the endpoint is available. `HEALTH_TIMEOUT` remains the separate bound
on how long startup may wait for `/health`.

## Troubleshooting

Every row is a failure that has actually happened.

| Symptom | Cause | Fix |
|---|---|---|
| `/health` returns **404** | Colab's `node` owns 8080 and 404s | `POLY_PORT=auto`, or any port but 8080 |
| installer asks for Python 3.10+ *after installing it* | Colab's `python3` is 3.13 with no `ensurepip`; the apt fallback installs venv for 3.12 and `$PY` never changes | the shim in `bootstrap.sh` finds a capable interpreter by capability, not name |
| `colab ssh` fails with **HTTP 429** / “another colab ssh is connected” | one ssh channel per runtime; the tunnel or concurrent `up` worker holds it | `logs` serializes short ssh calls with a lock and retries 429 with backoff; `shell`/`logs` close the tunnel first; retry `logs` after `up` if still busy |
| `install-launcher` says symlink refused | target or its `applications` parent is a symlink | remove the symlink or use the default XDG path, then re-run |
| macOS double-click is blocked by Gatekeeper | downloaded archive has quarantine and the `.command` is unsigned | verify checksum; right-click Open / Privacy & Security, or `xattr -dr com.apple.quarantine` the checkout |
| WSL2 endpoint not reachable from Windows | WSL localhost forwarding is not assumed | use TUI chat inside WSL or run the client in WSL |
| first token takes 20 s+ for a one-word question | the prompt is thousands of tokens of tool schemas | check `reused` in `colabctl metrics`; trim tools |
| VRAM close to the total | KV growth at long context | lower `POLY_CONTEXT`, or `POLY_KV=q4_0` |
| VM OOM / engine killed / `/health` times out / SSH freezes after a model fits estimate | actual weights + KV + system overhead exceeded VM RAM or GPU VRAM (models larger than the card stream more from RAM) | `colabctl down` (or `down --all` if teardown is unverified) to stop billing; after stopped, `colabctl app` → `7 Settings` → `3 Context` lower context and/or `2 Model / overlay` choose a smaller model/quant; restart fresh. `colabctl logs` detects OOM markers and prints the same steps |
| client cannot connect | tunnel down, or session gone | `colabctl status`, then `up` |
| balance still dropping after `down` | a session lingered, or `down` only stopped the named one | read `down`'s output: it distinguishes 0 / sessions-still-listed / could-not-verify. Then `colabctl down --all` |
| `pull` left an extra session running | `colabctl pull` uses `COLAB_SESSION`, and `colab ssh -s NAME` **auto-creates** the session if that name is absent | stop it with `colab stop -s <name>`; keep `COLAB_SESSION` equal to the live session, and check `colab sessions` after a pull |
| `patch_config` refuses to start | the run script's port format is not one it can rewrite | it prints the offending line; fix the template |

### If the Colab VM runs out of memory (OOM)

The TUI Settings estimate is approximate; real KV growth, backend buffers,
fragmentation, or a model larger than the GPU card streaming from system RAM
can still trigger an OOM kill. Typical signs: the engine disappears or
`/health` stops answering, the session/SSH stops responding, or `colabctl logs`
shows `Killed` / `Out of memory` / `CUDA out of memory` / `std::bad_alloc`.
`colabctl logs` prints a warning and these recovery steps automatically when
it sees such a marker.

1. **Stop billing first:** run `colabctl down`. If the VM is unresponsive or
   teardown is not verified, run `colabctl down --all` (and check the Colab
   dashboard if needed), then confirm `colab usage` shows zero active
   assignments. Do not leave the OOM loop running.
2. **Reduce memory:** once the session is stopped, run `colabctl app` → `7
   Settings` → `3 Context` and choose a lower context (e.g. 32K/16K), and/or
   `2 Model / overlay` and choose a smaller model/quantization. On paid T4/L4,
   the High-RAM shape already supplies ~50 GB RAM; use a smaller context/model
   rather than repeatedly retrying the same combination on Free-shaped
   (~12 GB RAM + 15 GiB VRAM).
3. **Start fresh:** each Start provisions a new VM. If it OOMs again, reduce
   context/model further; keep `colabctl logs` in the diagnosis loop.

## File map

```
colabctl               entry point (Python, stdlib only)
tui.py                 terminal UI (stdlib only)
setup_wizard.py        setup/auth/guided config logic
README.md              this guide
REQUIREMENTS.md        host, CLI, account tiers, contracts, distribution
MODELS.md              setup model list, Free-shaped options, switching
TIERS.md               model / GPU / speed / cost matrix
CHANGELOG.md           release notes and version history
docs/usability-test.md usability protocol and observation sheet (waived for 3.0.0)
tests/                 offline unit tests, import allowlist and publication scanners
clients/               client config templates
clients-out/           rendered configs                 generated
colab.env              your settings, chmod 600        not shared
colab.env.example      defaults + schema                safe to share
remote/bootstrap.sh    runs on the VM (shell)
remote/patch_config.py runs on the VM (JSON edits)
state/                 session id, ports, pids, lifecycle journal/queue, pause  generated
telemetry/             one .jsonl per session           generated
ledger.jsonl           machine-readable history         generated
ledger.md              rendered view                    generated
```

Everything marked *generated* is gitignored; delete it freely.

This repository contains the `colabctl` harness. Historical sweep helpers and
raw reports from development are not included; nothing outside this checkout
is required to run or develop `colabctl`.

## Access

The tunnel is a local port forward over `colab ssh --proxy-mode`:

```
127.0.0.1:18081  ──ssh -N──►  VM 127.0.0.1:<POLY_PORT>  ──►  strata-poly
```

The local port is deliberately fixed so client configs never need editing.
Nothing is exposed publicly. Only one `colab ssh` channel can be open at a time,
which is why `shell`, `logs` and `down` close the tunnel first.

## Publishing

The repository is public and release tags are immutable. `./colabctl lint`
scans **git-tracked** files (falling back to a walk outside a repo) for tokens,
UUID-shaped setup keys, RFC1918 and CGNAT addresses, `/home/` and `/Users/`
paths, and compute-unit balances. Site-specific exceptions go in `lint.allow`,
which is gitignored so personal strings never ship.

> **Known lint false positives:** on the `v3.0.0` tree `./colabctl lint` exits
> 1 with 21 `compute-unit balance` findings in `colabctl` and test fixtures
> that discuss the balance concept rather than a real balance. Add matching
> patterns to `lint.allow` if you want it to exit 0 locally; do not treat those
> findings as leaked data.

`tests/check_private_data.py` is the authoritative publication scanner. Before
publishing a release, run the full offline gate from the checkout or extracted
archive:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -p 'test_*.py' -q
PYTHONDONTWRITEBYTECODE=1 ./colabctl selftest
PYTHONDONTWRITEBYTECODE=1 python3 -B tests/check_imports.py
PYTHONDONTWRITEBYTECODE=1 python3 -B tests/check_private_data.py
```

`tests/check_imports.py` verifies the stdlib-only import allowlist and the
no-server surface; `tests/check_private_data.py` scans the tracked tree and
Git history and fails on any blocking finding.

## Changelog

Release notes and version history are in [CHANGELOG.md](CHANGELOG.md); the
current release is `3.0.0` (`./colabctl --version`).

## Licence

MIT — see `LICENSE`. PolyStrata is a separate work under its own licence and is
cloned at runtime, not vendored.
