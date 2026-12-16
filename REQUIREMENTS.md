# Requirements

> **No measurement guarantee / upstream changes:** all figures and behavior
> described here (speeds, fits, downloads, CU costs/rates, GPU power caps,
> VM specs, quotas, Free-shaped metering, cold-start timings, engine/model
> support and file/checksum names) are point-in-time observations, not
> guarantees. Google Colab, PolyStrata, Hugging Face and model providers can
> change any of them at any time without notice. Verify current Colab
> pricing/terms and model licences before paying. For using existing
> uncurated Hugging Face models or your own model/fine-tune, see
> [MODELS.md](MODELS.md#using-your-own-model-of-choice).

`colabctl` has **no Python dependencies**. It imports only the standard library,
so there is no `requirements.txt` to install and no virtualenv to create for the
tool itself. The Colab CLI is a separate program and does have dependencies,
including Python 3.12+; §2 covers it.

`colabctl doctor` verifies the parts it can see (`colab`, `ssh`, `ssh-keygen`,
ports, config and budget). It does **not** check your Python version or the
`uv`/`pipx` installer — verify those with the commands in §1.1:

---

## 1. Host machine

The machine you run `colabctl` on. It does the orchestration and holds the
tunnel; it does **not** run the model.

| Requirement | Minimum | Notes |
|---|---|---|
| OS | Linux, macOS, or WSL2 | WSL2 is the Windows route; native Windows is not supported by the Colab CLI |
| Python for `colabctl` | **3.9+** | stdlib only; the harness needs no pip, venv or `requirements.txt` |
| Python for the Colab CLI | **3.12+** | the package's own `Requires-Python`; `uv tool install` fetches it automatically |
| `uv` | tested **0.13.5** | recommended CLI installer; not used by `colabctl` |
| `pipx` / `pip` | optional | alternative CLI installers; they do **not** fetch Python, so the interpreter must already be 3.12+ |
| `ssh` | OpenSSH client | needs `ProxyCommand`, `-L` local forwarding, `ExitOnForwardFailure` |
| `ssh-keygen` | OpenSSH | used once, to create the dedicated key |
| `curl` | optional, recommended | needed for the smoke test and the `uv` install script; `colabctl` itself uses `urllib` |
| Disk | ~50 MB harness; a few hundred MB with CLI + Python | weights and engine live on the VM, not the host |

The two Python versions are independent. `colabctl` runs on the host's
`python3` (3.9+). The Colab CLI is a separate program, and its 0.8.1 package
requires Python 3.12+; `uv` can supply one without touching the host's
interpreter.

### 1.1 Install the host tools

Debian/Ubuntu/WSL2:

```sh
sudo apt update
sudo apt install -y python3 openssh-client curl
curl -LsSf https://astral.sh/uv/install.sh | sh
# restart the shell, or: . "$HOME/.local/bin/env"
```

macOS:

```sh
xcode-select --install          # python3, ssh and ssh-keygen if missing
brew install uv                 # if Homebrew is present; otherwise use the curl line above
```

Other Linux distributions: install `python3`, `openssh` and `curl` with the
distro's package manager, then run the `uv` installer above.

Verify:

```sh
python3 --version               # 3.9+ for colabctl
uv --version
ssh -V
```

If `uv` cannot download a Python (offline or a restricted network), install one
first:

```sh
uv python install 3.12
```

Then continue to §2.

> Host figures were exercised on Ubuntu 24.04 with Python 3.12.3, uv 0.13.5,
> pipx 1.4.3 and OpenSSH 9.6p1. Treat the versions as tested, not as a strict
> maximum.

### 1.2 Terminal UI, auth and launcher prerequisites

`colabctl app` is the recommended interface and requires:

- An interactive terminal/TTY on both stdin and stdout. Non-TTY invocation
  exits 2 with clear equivalent CLI commands and does not create state.
- A terminal emulator/terminal with `TERM` and ANSI support. `TERM=dumb` (or an
  unknown/limited terminal) uses a plain numbered line-menu fallback with
  `select`/timeout polling; a tiny terminal shows a readable minimum-size
  fallback (≥40×10 cells). OSC 52 endpoint copy is opt-in
  (`COLABCTL_OSC52=1/true/yes/on`), only for a validated loopback endpoint, and
  disabled for `dumb`/empty `TERM`; if copy is not sent, the NOTICE provides
  the raw validated endpoint text to copy manually. Optional terminal
  bell/chime notification is opt-in
  (`COLABCTL_BELL=1/true/yes/on`), disabled for `dumb`/plain/non-ANSI output,
  and uses a short cooldown.
- No HTTP server, listening socket, browser automation or external assets are
  used by the TUI. Its only outbound chat connection is direct loopback to the
  managed SSH tunnel (`127.0.0.1:<TUNNEL_PORT>/v1`); proxy environment variables
  are ignored, redirects rejected and no credentials are sent.
- Auth step: `./colabctl auth` is a read-only non-interactive probe over
  `colab usage` that never starts OAuth. If unauthenticated or `AUTH_UNKNOWN`,
  run `colab usage` in a separate terminal and complete Google sign-in in the
  browser (a browser is required **only** for this OAuth step). Return to the
  TUI and select **Retry** (`./colabctl auth`); if the probe still reports
  `AUTH_UNKNOWN`, use the explicit user-triggered foreground fallback
  `./colabctl auth --verify` (inherited TTY). Retry never provisions and Start
  remains disabled until auth verifies. Neither `colabctl` nor the TUI launches
  a browser or initiates OAuth.
- Supported platform scope:
  - **Linux desktop (release-gated):** terminal emulator available; optional
    user-level `.desktop` launcher via `./colabctl install-launcher` writes
    `$XDG_DATA_HOME/applications/colabctl.desktop` (default
    `~/.local/share/applications/colabctl.desktop`), mode 0644, with
    `Terminal=true`, `Type=Application`, `Exec` using Desktop Entry
    quoting/escaping (not shell quoting; no `sh -c`), `Path` set to the checkout
    root, atomic same-directory writes refusing symlink targets/parents, and
    matching `uninstall-launcher` cleanup. Requires a desktop environment that
    honors `Terminal=true` and an XDG applications directory. Headless Linux can
    run `./colabctl app` in an SSH/local TTY but has no desktop launcher.
  - **macOS (release-gated):** optional
    `~/Applications/colab-controller.command` (mode 0755), an unsigned POSIX
    shell launcher generated by `install-launcher` that opens/runs in
    Terminal.app, `cd`s to the checkout and `exec`s `colabctl app`. No
    AppleScript `.app`/notarized bundle is shipped (locked launcher scope).
    If a downloaded archive carries a macOS quarantine attribute and Gatekeeper
    blocks it, verify the checksum, then right-click Open / allow in System
    Settings → Privacy & Security or remove quarantine from the checkout
    (`xattr -dr com.apple.quarantine ...`); do not disable Gatekeeper
    system-wide. Closing the Terminal window exits the UI only and may leave
    the session billing (same warning as the TUI); `uninstall-launcher` removes
    the `.command`.
  - **WSL2 (best-effort, not release-gated):** Windows 10/11 WSL2 distribution
    run from a WSL terminal or Windows Terminal's WSL profile. Keep `python3`,
    `colab`, `ssh`, the tunnel and `colabctl` inside WSL. `install-launcher`
    detects WSL2 and does not install a Linux/Windows launcher; run
    `./colabctl app` directly. The TUI chat uses WSL loopback; Windows
    `localhostForwarding` is not assumed — use the in-TUI chat or run clients
    inside WSL. OAuth needs a usable browser flow and keyring/Secret Service
    from `colab usage` (ADC is not wired into `colabctl`; see §2). WSL2 has no
    release gate.
  - **Native Windows:** unsupported; use WSL2.
- Distribution/install: launchers are generated locally by the user-level
  `install-launcher` command after obtaining the public repository or verified
  release archive; no launcher files are downloaded or executed from the
  network, no `curl | sh`, no sudo/root, and no writes into the checkout.

Deliberately **not** required by `colabctl`: `jq`, `docker`, `node`, a
virtualenv, `git`, or root. (`git` is only consulted by `colabctl lint` when the
directory happens to be a repository.) `curl` is only used by the smoke test
and the `uv` installer; `colabctl` does not call it.

## 2. Colab CLI

| | |
|---|---|
| Binary | `colab` on `PATH` |
| Tested against | **0.8.1** |
| Python | **3.12+** — the package's own requirement |
| Install | `uv tool install google-colab-cli` (recommended); `pipx install --python 3.12 google-colab-cli`; upstream: <https://github.com/googlecolab/google-colab-cli> |
| Authentication | an interactive OAuth login; `colab usage` must return a balance or a tier error rather than prompting |

Install and authenticate once per machine:

```sh
# recommended: uv also selects or downloads a 3.12+ interpreter
uv tool install google-colab-cli

# alternative: pipx, with an existing 3.12+ interpreter
pipx install --python 3.12 google-colab-cli

# verify
colab version                        # expect: Version: 0.8.1
colab usage                          # first run opens a browser; returns balance or tier status
```

`uv tool install` puts `colab` in `~/.local/bin`; if the command is not found
afterwards, run `uv tool update-shell` and restart the shell. `pipx` users may
need `pipx ensurepath`.

A plain `pip install --user google-colab-cli` only works on a 3.12+
interpreter and in an environment that is not externally managed (PEP 668);
prefer `uv` or `pipx`.

If `colab usage` opens a browser prompt, authenticate once in a real terminal
before running `colabctl start`/`app`. The harness and TUI never launch a
browser or complete OAuth in-app; the browser is needed only for this separate
`colab usage` sign-in step. `colab update` can move you past the tested
version; re-run `colabctl doctor` and `colabctl selftest` after updating. The
app/setup pre-Start check is a read-only non-interactive probe (§9.2) and never
initiates OAuth; it reports `AUTH_UNKNOWN` until authentication is verified in
a separate foreground step (separate-terminal `colab usage` + **Retry**, then
explicit `colabctl auth --verify` fallback if needed).

Time caps accept hours and other duration forms as well as bare minutes:
`1h`, `2h`, `1.5h`, `90m`, `1h30m`, `7d` (and seconds/m/hour forms for
`WATCH_POLL`/`HEALTH_TIMEOUT`); values normalize to integer minutes/seconds in
`colab.env`. The same duration forms work in interactive setup prompts,
`setup --idle-min`/`--max-session-min`, `config set`, and `watch pause`.

`colabctl setup` performs read-only/offline prerequisite detection for `uv`,
Python 3.12+, the Colab CLI, PATH, SSH and keyring (auth/keyring are reported
as “not checked in dry-run”). It prints exact safe commands for anything
missing and never auto-runs `curl | sh`; optional `--install-cli` (after
confirmation, never in dry-run) runs only `uv tool install
google-colab-cli`. `--offline` or `COLABCTL_OFFLINE=1` skips auth/install, and
a read-only checkout is detected before any write. Interactive setup uses
arrow-key TTY menus (stdlib `termios` cbreak + ANSI, terminal restored on
exit; numbered prompts on non-TTY/`TERM=dumb`/`COLABCTL_PLAIN_MENU=1`) for:
account/plan (Free-shaped vs Paid), paid GPU with cost (T4 ~2.17 CU/hr,
10 CU ≈ 4.6 h, 40 CU ≈ 18.4 h; L4 ~2.72 CU/hr, 10 CU ≈ 3.7 h, 40 CU ≈ 14.7 h;
only T4/L4 offered, other GPUs remain manual config), and a curated model
list (all `KNOWN_MODELS` families/tiers on paid, marking unmeasured entries
and warning in review; Free-shaped lists measured compatible
`inkling/UD-Q2_K_XL @32K` plus upstream-estimated fits `inkling/IQ3_S @32K`
(12.0 GB, 3.5-bit GSQ-RCO) and `lfm25/UD-Q3_K_XL @32K` (10.9 GB, 24B-A2B;
unmeasured, warning in review), and rejects qwen4 because it needs
16–20+ GB RAM). Defaults are `qwen4/UD-Q2_K_XL @64K` on T4,
`qwen4/UD-Q3_K_XL @128K` on L4, and `inkling/UD-Q2_K_XL @32K` on Free-shaped;
selected model keys are written as `POLY_*` (paid) or `FREE_*` (Free-shaped).
Noninteractive flags:
`--plan free|paid-t4|paid-l4`, `--gpu T4|L4`, `--family`, `--model`
(`FAMILY/MODEL` or a unique tier token), and `--context`; without model flags
the existing config model is preserved. `colabctl auth` runs the
fixed-argv read-only probe (`colab usage`, `stdin=DEVNULL`, no TTY,
`BROWSER=/bin/false`, `DISPLAY=""`, bounded timeout) and reports
`authenticated`, `unauthenticated` or `AUTH_UNKNOWN` (versioned `--json`).
`colabctl auth --verify` is the explicit interactive foreground fallback with
inherited TTY. `start`/`up` block provisioning until auth verifies; Retry only
re-runs the probe and never provisions.

The default OAuth2 flow caches the token in the OS keyring (Secret Service on
Linux, Keychain on macOS). A headless Linux host with no unlocked keyring can
authenticate the CLI with Application Default Credentials,
`colab --auth=adc <command>`, but `colabctl` does not pass that flag. For a
fully headless host, either provide a working keyring or authenticate on a
desktop first; ADC is not wired into `colabctl`.

## 3. SSH key

`colabctl` creates a **dedicated** keypair on first use:

```sh
~/.ssh/colabctl_ed25519        # generated, no passphrase, 0600
```

It is never your personal key, and it is only registered on the ephemeral VM.
Override with `TUNNEL_IDENTITY=/path/to/key`, or disable generation with
`AUTO_KEYGEN=false`.

## 4. Colab account

A Google account with Colab access is required. The first `colab usage` starts
the OAuth flow and stores a token locally, so a browser is needed for that one
step; this is the only browser-dependent step in the flow (`colabctl` and the
TUI never launch a browser). Colab's own quotas and terms apply, and GPU
availability is not
guaranteed even on a paid tier.

The accelerator and the memory shape are chosen by the account tier, so the
tier determines which models are usable.

| | Free | Pro | Pro+ |
|---|---|---|---|
| `--high-mem` | ✗ rejected | ✓ | ✓ |
| T4 RAM | **12 GB** (measured; ≈12.7 GiB) | **~50 GiB** (measured) | ~50 GiB |
| T4 VRAM | 15 GiB | 15 GiB | 15 GiB |
| vCPU | **2** (measured) | **8** (measured) | 8 |
| Disk | **113 GB** (measured) | **236 GB** (measured) | 236 GB |
| Compute units | not applicable on a Free account | metered | metered |

`colabctl` handles the tier automatically: it requests `--high-mem`, and if that
is rejected it retries without it and then chooses a profile from the RAM the VM
actually reports. `TIER=free` is a **Free-shaped profile** (12 GB T4 / inkling,
no High-RAM request), not proof that the signed-in account is unmetered: on a
Pro/Pro+ account the standard T4 can still consume CU. Verify actual usage with
`colab usage` and the ledger; use a genuinely non-metered Free account for
zero-CU runs. **Terms of Service warning:** Google restricts SSH/remote-control
and non-notebook use on free-of-charge runtimes without a positive compute-unit
balance and may terminate them without warning; run a Free-shaped profile only
on a paid plan with a positive CU balance or after confirming your use fits
Google's current terms — see
[README.md](README.md#terms-of-service-note). The Free setup profile sets
`HEALTH_TIMEOUT=2700` as a generous bound for slower 2-vCPU setup and model
downloads (manual example default `2700`); the ready-made-engine cold start was
measured at ~4m13s on a Free T4.

> The Pro figures are from one Pro account (50 GiB RAM, 236 GB disk, 8 vCPU);
> the free figures were measured on a free-tier T4 (12 GB RAM, 113 GB disk,
> 2 vCPU). Treat them as typical, not contractual.

## 5. Model footprints

Two independent limits: **VRAM** decides how much of the model stays resident,
and **host RAM** decides whether it loads at all. A tier below its RAM floor does
not start, whatever the VRAM says.

The full selection matrix — every tier, its residency, expected speed, the GPU
ladder, the cost of CPU offloading and the compute-unit figures — is in
**[TIERS.md](TIERS.md)**. The complete setup model list, Free-shaped choices,
switching examples, compatible uncensored/abliterated fine-tunes and
[instructions for using existing uncurated Hugging Face models or your own
model of choice](MODELS.md#using-your-own-model-of-choice) are in
**[MODELS.md](MODELS.md)**. Summary:

| Family | Smallest useful tier | Download | RAM floor | Paid tier required? |
|---|---|---:|---:|:--:|
| `qwen4` | `UD-IQ2_XS` | 24.5 GB | 16 GB | **yes** — 11.52 GiB PLE table |
| `qwen4-gsq` | `IQ2_S` | 35.1 GB | 16 GB | yes |
| `inkling` | `UD-Q2_K_XL` | 9.7 GB | ~13 GB | no — **measured on a free T4** |
| `tiel` | `UD-IQ3_XXS` | 14 GB | ~18 GB | yes |
| `qwen36` | `UD-IQ2_XS` | 13 GB | ~17 GB | yes |
| `lfm25` | `UD-Q3_K_XL` | 10.9 GB | ~16 GB (8 GB card) | no — upstream-estimated free fit, unmeasured |

Measured on a Pro T4: `qwen4 / UD-Q2_K_XL` at 64 K held **88.8–90.0 %** of routed
experts inside **14.64 GiB of the 15.00 GiB** available, decoding 54–71 tok/s and
prefilling at 460–523 tok/s (454 at 55.8 K).

Measured on an L4 (52 GB RAM, 23,034 MiB VRAM): `UD-Q2_K_XL` and `UD-Q3_K_XL` are
**fully resident** (Q3 at 128 K too); `UD-Q4_K_XL` is **89.9 %** resident. The
23.02 GiB Q4 trunk is therefore ~0.5 GiB over the usable VRAM, not the ~96 %
earlier assumed. `inkling / UD-Q2_K_XL` was then measured on a **free-tier T4**
(12 GB RAM): 100 % resident, **1.14 GiB RssAnon**, 24.6 tok/s decode on a
27,688-token prompt — the 32 K free profile fits with room.

## 6. Network

| | |
|---|---|
| Outbound from the host | HTTPS to the Colab API and to PyPI/astral.sh once for installation, plus outbound SSH for the tunnel |
| Outbound from the VM | HTTPS to Hugging Face and GitHub |
| Inbound to the host | **none** — the tunnel is outbound-only |
| Public exposure | **none** — the endpoint is `127.0.0.1` on the host |
| Bandwidth | the CDN ran at ~229 MB/s here, so 27.7 GB is roughly two minutes |

No port forwarding, no public DNS, no VPN, and no firewall change is needed on
either side.

## 7. Optional

| | Why you'd want it | Effect if absent |
|---|---|---|
| Hugging Face token (`HF_TOKEN`) | gated or rate-limited repositories | public downloads still work |
| A paid tier | the qwen4 profiles | free profile is selected automatically |
| `POLY_PREFETCH` | extra tiers on disk | fewer things to switch between |
| A second Colab account | more parallel sessions | irrelevant for one endpoint |
| `gcloud` CLI | minting ADC for `colab --auth=adc` on a headless host | only the CLI can use ADC directly; `colabctl` does not pass `--auth` |

## 8. Known environment limits

These are properties of the target, not of the harness. They are listed so they
are not mistaken for bugs:

- **Cold start (ready-made engine):** bootstrap defaults to
  `POLY_REF=latest-release`, which resolves the latest stable PolyStrata
  release tag so `setup.sh` downloads the matching prebuilt `strata-poly`
  engine instead of compiling locally. Measured: paid T4 ~6m45s (typical
  ~5–8 minutes); 2-vCPU Free-shaped macOS-hosted run **4m13s** on 2026-12-16
  (typical ~4–6 minutes). Earlier ~13–30 minute starts were local-compile
  fallbacks when unpinned `main` was ahead of the release source hash; explicit
  `POLY_REF` tags/branches other than `latest-release` (for example `main`)
  can still compile. `HEALTH_TIMEOUT=2700` (45 minutes) remains a generous
  default/setup Free bound for slow downloads. The VM is ephemeral; weights
  re-download each session. Caching on Drive is slower than re-downloading.
- **The T4 is power-capped at 70 W** and runs near base clock. Measured
  ~1 005 MHz against a 1 590 MHz boost, with no thermal throttling.
- **Only one `colab ssh` channel per runtime.** The tunnel occupies it, so
  `colabctl shell`, `logs` and `down` close the tunnel first. `colab ssh -s NAME`
  creates the session if the name is missing, so a `pull`/`up` against a stale
  `COLAB_SESSION` can create an unintended session; check `colab sessions`.
- **Port 8080 is owned by Colab's own `node` process** and answers `/health`
  with 404. `colabctl` refuses to start there.
- **The runtime's `python3` may be 3.13 without `ensurepip`**; the remote
  bootstrap locates a usable interpreter by capability and shims `python3` for
  the installer.
- **First-token latency tracks prompt size**, not model speed — a large tool
  schema costs seconds of prefill before the first token.

## 9. Lifecycle, auth and security contracts

These contracts remain in force; the implementation notes in §9.6 and §9.7
describe the shipped status/error/diagnostics contracts, the single-owner
lifecycle worker, queue, journal and startup watchdog, and the stdlib terminal
UI `tui.py` / `colabctl app`.

### 9.1 H1 — Single-owner lifecycle worker and thin clients

- **Single owner:** only the detached lifecycle worker holds
  `state/colabctl.lock` and executes Start/Stop.
- **Thin clients:** synchronous CLI `up`/`down`/`start`/`stop` (including
  `--json-events` and `--json`), `cmd_watch` auto-stop, and the TUI ensure the
  worker is running, enqueue an atomic request under `state/lifecycle/`, tail
  the event journal by `operation_id` until the terminal event, and exit with
  the operation's exit code. No client kills the worker or calls `cmd_down`
  in-process for auto-stop.
- **CLI SIGINT semantics:** on `up`/`start`, SIGINT enqueues cancel/stop and
  reports exit code 130 plus the operation ID; on `down`/`stop`, SIGINT lets
  verified teardown finish. The worker cancels only at safe checkpoints and
  records uncertain in-flight remote Colab operations for reconciliation.
- **TUI protocol:** the TUI uses the same fixed-argv thin-client protocol and
  never acquires the lifecycle lock or writes the request queue directly; it
  reads the event journal read-only for reconnect/replay from the last
  sequence number. One UI thread owns terminal rendering/input; lifecycle and
  chat subprocess I/O use bounded queues so Stop is never blocked.

### 9.2 H2 — Read-only non-interactive auth probe

- The pre-Start probe is read-only and non-interactive, tested against
  `colab` 0.8.1 on Linux and macOS: fixed-argv `colab usage` or a documented
  safe local probe with `stdin=DEVNULL`, no TTY, browser blocked via
  `BROWSER=/bin/false` and `DISPLAY=""`, and a bounded timeout. It **must
  never initiate OAuth or a browser flow** and must be tested in both
  unauthenticated and authenticated states.
- Outcomes are `authenticated`, `unauthenticated` or `AUTH_UNKNOWN`. When
  `AUTH_UNKNOWN` persists after Retry, an explicit user-triggered foreground
  verification fallback (`colabctl auth --verify`, or documented temporary TUI
  suspend running `colab usage` with inherited TTY) must exist so Start cannot
  deadlock.
- Start stays disabled until auth is verified; Retry never provisions; no
  in-app OAuth claim. `setup --dry-run` reports auth unknown and makes no
  auth/network call.
- Implementation (P1.9): `setup_wizard.probe_auth()` uses fixed argv
  `colab usage` with `stdin=DEVNULL`, captured pipes, `BROWSER=/bin/false`,
  `DISPLAY=""` and a bounded timeout; classification never emits raw output
  (and therefore never prints balances or OAuth URLs). `colabctl auth --json`
  emits `schema_version`, `status`, `code`, `checked`, `message`,
  `auth_command`, `retry_command`, `foreground_verify_command`,
  `foreground_verify_available` and `probe` metadata. The explicit
  `colabctl auth --verify` requires an interactive TTY, inherits it for the
  foreground `colab usage`, then re-runs the non-interactive probe. Setup's
  Retry/foreground flow is tested with fake probes and never provisions.

### 9.3 M2 — Watchdog, heartbeat, lease and stale requests

- Worker heartbeat every **~2s**; lease TTL **15s** (3 missed beats);
  independent watchdog poll **≤2s**; stale pending request/cancel files expire
  after **10 minutes** with operation-ID validation.
- **Supervisor activation** means `pid_alive(watch_pid)` **AND** the initial
  supervisor heartbeat/state write containing `started_at` and `wall_deadline`,
  not merely the presence of `watch.pid`.
- The startup watchdog is launched before provisioning. If the worker dies
  before activation, the watchdog performs verified teardown (same truth as
  `down --json`) or records `TEARDOWN_UNVERIFIED`; after activation it hands
  off and exits.
- Tests distinguish TUI death, worker death and both dying before and after
  supervisor activation, plus activation failure and heartbeat/stale-request
  handling.

### 9.4 L1 — No-listening-socket scope

- TUI, lifecycle worker and watchdog IPC use atomic files/queues only: no HTTP
  server, listening socket, browser dependency, cookie/CSRF/CSP/XSS/SSE
  surface or external assets.
- The existing managed SSH loopback forward
  `127.0.0.1:TUNNEL_PORT` is unchanged and remains the only local listener;
  outbound loopback chat connects to it with proxies/redirects disabled and no
  credentials.

### 9.5 D13 — Detached worker, journal, watchdog and honest limits

- **Detached lifecycle worker:** new session/process group, `stdin=DEVNULL`,
  no controlling TTY, stdout/stderr redirected to a private state log/journal
  (never a TUI-owned pipe), ignores SIGHUP, fixed-argv subprocesses only.
- **Atomic request/cancel queue and event journal:** permission-restricted
  files under `state/lifecycle/`; append-only bounded/rotated journal (mode
  0600) recording operation ID, sequence number, phase, timestamps, redacted
  errors and verified-teardown fields; no secrets/prompts/model output; single
  writer; clients read from the last sequence; malformed/truncated tails are
  ignored safely; Stop remains reachable.
- **Signals:** TUI SIGHUP/SIGTERM/Ctrl-C exits the UI without stopping the
  worker/session unless Stop was confirmed and prints the billing warning;
  worker ignores SIGHUP; SIGTERM to worker during Start requests cooperative
  cancellation at safe checkpoints then verified teardown if provisioned;
  during Stop it lets verified teardown finish.
- **Uncertainty:** an in-flight remote Colab operation with an uncertain
  outcome is recorded `uncertain` and reconciled via `down --json`, `colab
  usage` and `colab sessions`; it is never assumed stopped.
- **Verified teardown state:** `down --json` reports `stop_requested`,
  `assignment_count`, `remaining_sessions`, `verified` and `error`; unverified
  teardown returns nonzero, preserves `started_at`, `balance_at_start`,
  `profile`, `ports`, `gpu` and billing/cost context under
  `TEARDOWN_UNVERIFIED`, and does not finalize the ledger or clear session
  state until verified. Status refreshes (`status --plain/--json`, TUI `r`,
  and its ~15s auto-refresh) re-check active assignments and the full session
  listing; when that fresh probe proves session not live, valid empty session
  listing and 0 active assignments, the marker is cleared, the session/ledger
  is finalized and state becomes `STOPPED`; otherwise the marker stays and the
  TUI home shows refresh/`colab usage`/`colab sessions`/`down --all` guidance.
  When `colab sessions` is empty but `colab usage` still
  reports an active assignment, default `down` requests `colab stop --all`
  (nonfatal if that command reports nothing to stop during meter lag) and
  then verifies; for post-stop assignment meter lag, verification polls up to
  36 extra times at 5s intervals (180s after the initial 5s check), emitting
  progress updates, before declaring `TEARDOWN_UNVERIFIED`; status-cache
  invalidation on durable state change prevents a stale error snapshot. While
  a new Stop retry is actively `STOPPING` after an older marker, status reports
  `STOPPING` (the marker reasserts on a failed retry).
- **Honest limits:** no host-side guarantee after host power loss or SIGKILL
  of all local components (worker + watchdog + supervisor); the journal records
  the active lease/state and the next launch reconciles; the UI never claims
  immediate billing stop.
- **Cleanup gating:** `CLEANUP_ON_FAILURE=true` was enabled for wizard-written
  configs by P2.9 only after the P2.8 verified teardown/death-recovery tests
  passed; the manual `colab.env.example` default stays `false`.

### 9.6 Phase 2 implementation notes (P2.1–P2.9)

- **Durable status/deadlines (P2.1):** `state/status.json` stores one of
  `STOPPED`, `STARTING`, `READY`, `DEGRADED`, `STOPPING`, `ERROR` with
  `operation_id`, `reason`, `updated_at` (0600 atomic). The supervisor writes
  `state/supervisor.json` (0600 atomic) with `pid`, `started_at`,
  `last_activity_at`, `idle_deadline`, `wall_deadline`, `heartbeat_at` and
  `estimate_source="supervisor"`. `IDLE_MIN=0` disables the idle stop and
  persists `idle_deadline=null` (reported as disabled, not unknown);
  `MAX_SESSION_MIN` is required to be `>= 1` so the wall cap cannot be
  disabled. Status readers treat missing/stale state (dead pid, stale
  heartbeat, missing fields) as unknown/null and never infer an exact idle
  deadline from `IDLE_MIN` alone. Supervisor activation requires live pid
  **and** that initial state write containing `started_at` and
  `wall_deadline`.
- **Status interfaces (P2.2/P2.7):** default `colabctl status` output remains
  byte-for-byte unchanged. `status --plain` prints the durable state,
  deadlines/time-left with unknown labels (exit 0 when a session is live,
  else 1). `status --json` emits `schema_version=1`, `state`, `reason`,
  `operation_id`, session/tunnel/engine/supervisor/profile, plan/metering
  (Free-shaped profiles report account-dependent metering; verify with
  `colab usage`), balance/assignments, `started_at`, `last_activity_at`,
  `idle_deadline` (`null` when idle stop is disabled), `wall_deadline`,
  `idle_cap_disabled`, `estimate_source`, `time_left`, `unknown_fields`,
  `errors` and `poll`; it exits 0 whenever a valid document is emitted, including
  `STOPPED`. Live status polls coalesce through `state/status_poll.lock` and
  `state/status_cache.json` (mode 0600) so slow Colab calls cannot overlap.
- **Per-session CU budgets:** `CU_BUDGET_SOFT` (warning only) and
  `CU_BUDGET_HARD` (supervisor auto-stop) apply only to the current session's
  accrued CU (`current_cu`), never to the historical ledger total; each new
  session starts at 0 CU and prior ledger spend neither blocks a start nor
  counts toward a threshold. `up`/worker budget gate checks the current-session
  standing, the supervisor stops on the per-session hard threshold, and
  `doctor`/`cost` report per-session standing separately from historical
  `ledger_cu`. **Free-shaped profiles have no local CU soft/hard limits**
  (`budget_total` returns `(spent, None, None)`; budget gate/supervisor do not
  stop them; `doctor`/`cost` report account-dependent metering) and warn that
  Google Colab may stop the Free-shaped VM without warning. `cost --json`
  paid fields `budget.spent`/`session_spent` are per-session,
  `budget.scope`/`budget_scope` are `"session"`, `budget.ledger_cu` is
  historical-only, and `remaining_soft`/`remaining_hard` are per-session;
  free-shaped uses `scope`/`budget_scope`/`state="account_dependent"`, null
  soft/hard/remaining/totals, and a Google Colab VM-stop `warning`.
- **Light benchmark (`colabctl bench` / TUI action 8):** a local, lightweight
  reachability + performance check. It probes only the configured loopback
  endpoint (`GET /health`, best-effort `GET /metrics`) and then sends a short
  bounded streaming chat completion (`BENCHMARK_DEFAULT_MAX_TOKENS=96`,
  prompt asking for a short paragraph) through the same direct-loopback
  `ChatClient` path used by TUI chat (proxies ignored, redirects rejected, no
  credentials). It reports TTFT (first content/reasoning delta), decode
  tokens/second, overall tokens/second, completion/visible/reasoning tokens
  (usage-based or estimated when absent), probe latencies and engine summary
  (state/context/VRAM/experts). `--runs` is 1-5 (default 1), `--max-tokens`
  8-512 (default 96), `--timeout` 5-600 s (default 120); `--json` emits
  `schema_version=1`, `command="bench"`, `ok`, endpoint/model, requested
  options, probes, engine, runs, summary and error (exit 1 when health fails
  or a run fails; health failure makes no completion request). `/metrics`
  failure is non-fatal and reported. It never starts/stops the VM and makes
  no `colab sessions`/`usage` cloud calls; a small paid completion consumes
  GPU time, so it is not free. TUI action `8 Speed check (light benchmark)`
  requires `READY`/live status, runs in a worker thread, and reports the
  result or failure in `NOTICE`; it is unavailable while stopped/starting/
  stopping.
- **Config validation bounds:** `setup`/`config set`/preflight validate
  `POLY_CONTEXT`/`FREE_CONTEXT` 1024–1048576, `IDLE_MIN` 0–10080,
  `MAX_SESSION_MIN` 1–10080 and `>= IDLE_MIN` when idle is enabled,
  `WATCH_POLL` 5–600 s, `UNREACHABLE_STOP_MIN` 1–1440 min, `HEALTH_TIMEOUT`
  120–7200 s, `PRO_MIN_RAM_GB` 4–1024, `TUNNEL_PORT` 1024–65535, `POLY_KV` in
  the engine allowlist, `POLY_REF` either `latest-release` or a safe git
  tag/branch (validated in preflight/doctor/setup/config set), and safe
  absolute `COLAB_PROJECT`/`POLY_DATA` paths
  (not `/` or `/content`, no `..`). Time-valued keys also accept duration
  strings (`1h`, `2h`, `1.5h`, `90m`, `1h30m`, `7d`; seconds forms for
  `WATCH_POLL`/`HEALTH_TIMEOUT`) and store normalized integers; `watch pause`
  accepts the same duration forms. Bootstrap resolves `latest-release` to the
  latest stable PolyStrata release tag and clones that tag so the matching
  ready-made engine is used; it logs the resolved ref, source commit and
  `engine-poly/BUILD.json` metadata (`source=release` when prebuilt). If
  resolving the latest release fails it warns and falls back to the default
  branch. `TUNNEL_PORT` must be a fixed local port
  (no `auto`); setup/doctor probe local availability and report the next free
  suggestion without changing config. `POLY_PORT=auto` probes 8081–8099 inside
  the VM at Start; a fixed `POLY_PORT` is probed inside the VM before
  bootstrap/install and fails `PORT_BUSY` early if occupied. Interactive setup
  re-prompts for invalid menu/budget/cap values and warns on paid cost for
  disabled idle or >24 h caps; unsupported Free-shaped models and
  `--plan`/`--gpu` conflicts are rejected before any write, and unmeasured
  model choices add a review warning. Selected GPU/model/cost details are
  additive in setup review JSON (`selection.family/model/context/model_status`,
  `review.gpu_cost`).
- **Uncensored / abliterated fine-tunes:** not setup menu entries and not
  measured here; compatible same-architecture fine-tunes use the existing
  `OVERRIDE_HF_REPO` / `OVERRIDE_VARIANT` / `OVERRIDE_SHA256` trunk overlay.
  `OVERRIDE_VARIANT` accepts a path prefix or filename/quant selector; checksum
  resolution tries `SHA256SUMS.txt`, `SHA256SUMS`, then the Hugging Face LFS
  SHA-256 metadata and refuses unverifiable overrides unless
  `OVERRIDE_ALLOW_UNVERIFIED=true`. Compatible repositories and caveats are in
  `MODELS.md`.
- **Ledger settlement reconciliation:** paid ledger rows are
  written as `settlement: pending` with `balance_start`/`balance_end_seen` and
  provisional `cu_used` (marked `*` in `ledger.md`); `cost`, `down`, and
  `start`/budget checks reconcile them later against the settled balance and
  mark them `settled`. Reconciliation is skipped while a session is active or
  `teardown_unverified` exists. `logs`/short `colab ssh` calls serialize via a
  private lock and retry HTTP 429/“another colab ssh is connected” with bounded
  backoff. `logs` also scans recent output for OOM markers (`Killed`,
  `Out of memory`, `CUDA out of memory`, `std::bad_alloc`, exit 137, etc.) and
  prints actionable recovery guidance without changing state.
- **Error taxonomy (P2.3):** stable codes include `MISSING_CLI`, `NO_AUTH`,
  `AUTH_UNKNOWN`, `KEYRING`, `NO_ENTITLEMENT`, `PORT_BUSY`, `MODEL_MISMATCH`,
  `HEALTH_TIMEOUT`, `STALE_SESSION`, `TEARDOWN_UNVERIFIED`, `BUDGET_REACHED`,
  `SUPERVISOR_ACTIVATION`, `WORKER_DIED`, `OPERATION_CANCELLED`,
  `OPERATION_TIMEOUT`, `UNCERTAIN_REMOTE` and `CONFIG_INVALID`, each with
  plain “What happened / What it means / What to do” text and redacted detail.
  A known-family model mismatch fails preflight before provisioning; an
  entitlement rejection for explicit `TIER=pro` fails `NO_ENTITLEMENT` rather
  than provisioning a free-shape runtime for the pro profile.
- **Diagnostics (P2.4):** `colabctl diagnose [--json] [--live] [--output FILE]`
  is offline by default and whitelist-based. It never reads
  `state/remote.env`, balance files, identities, raw `colab.env` or prompts;
  `--live` only runs the read-only non-interactive auth probe. Output is
  generically redacted for Bearer/JWT/OAuth/HF tokens, token query strings and
  Unix/macOS/WSL/Windows home paths; `--output` writes atomically at 0600.
- **PID verification (P2.5):** Linux uses `/proc/<pid>/{stat,cmdline}` with
  zombie rejection and exact argv-token executable/script matching; macOS and
  non-`/proc` hosts use full-argument `ps -ww -p <pid> -o command=` with
  timeouts and fail-closed errors. Malformed PIDs, PID reuse, zombies and
  substring lookalikes do not match.
- **JSON/event contracts (P2.7):** `up`/`start --json-events` emits one JSONL
  event per journal record with `schema_version`, `seq`, `operation_id`,
  `phase`, `at`, `terminal`, `exit_code`, redacted `message`/`error` and
  whitelisted `data`. `down --json` preserves `stop_requested`,
  `assignment_count`, `remaining_sessions`, `verified`, `error` and adds
  `schema_version`, `command`, `operation_id`, `code`, `message`, `error_info`.
  `cost --json` preserves `records` and `current` and adds `schema_version`,
  per-session budget (`scope: "session"`, `spent`, `session_spent`, separate
  historical `ledger_cu`; free-shaped `scope: "account_dependent"` with null
  limits and a Google Colab VM-stop warning), accrued/estimated CU, soft/hard
  totals, effective caps and next action. `config --json` and `auth --json`
  remain versioned/redacted.
  Subprocesses capture stdout/stderr separately with timeouts and redacted
  stable errors; JSON/events never carry secrets/prompts/model output.
- **Start/Stop progress/verbose UX:** human `up`/`start` prints the current
  step (Preflight, Provisioning VM, Runtime, Profile, Bootstrapping, Waiting
  for engine, Tunnel, Supervisor), the plan-specific cold-start estimate, and
  the engine timeout; the bootstrapping progress message includes an ETA in
  minutes (`ETA ~4-6 min; Free-shaped cold start` or
  `ETA ~5-8 min; paid cold start`), and the health-wait step carries the same
  ETA. Human `down`/`stop` streams its teardown steps (Stopping, Teardown
  requested/verifying/verified) with the same progress display. On an
  interactive non-dumb TTY the current step line updates with an ASCII spinner
  and `elapsed / timeout` time (the displayed timeout is `HEALTH_TIMEOUT` for
  start; the thin client keeps an extra 15-minute grace margin before its own
  hard timeout); non-TTY/plain output prints step lines without
  carriage-return animation. `--verbose` prints every journal step with
  `+m:ss` timestamps and no spinner; combining `--verbose` with
  `--json-events` is a usage error. Engine-health wait emits an initial event
  and periodic (~60s) elapsed updates; the client wait timeout is
  `max(45 min, HEALTH_TIMEOUT + 15 min)`. JSON/event contracts are unchanged.
- **Cold start vs idle/wall caps:** `started_at` is written after VM
  provisioning and before bootstrap, so cold start counts toward
  `MAX_SESSION_MIN`; the wall cap is enforced at bootstrap/health/tunnel
  checkpoints (including `wait_health`), failing `WALL_CAP` with forced
  verified teardown rather than waiting past the cap. Setup/review warn when
  `MAX_SESSION_MIN` is not longer than the typical cold start (paid <= 8 min,
  Free-shaped <= 6 min). The idle timer starts at supervisor activation
  (`last_change` in `cmd_watch`), so cold start does not consume `IDLE_MIN`
  and cannot trigger an idle stop before `/health` is ready. `HEALTH_TIMEOUT`
  remains the separate startup wait bound.
- **Graceful mid-start Stop:** while `STARTING`, `down`/`stop` (TUI Stop /
  Ctrl-X) uses Stop priority to cancel the active Start at the next safe
  checkpoint. Local `colab`/SSH waits accept the cancel token and terminate the
  child promptly (polling subprocesses + interruptible sleeps/retries), and
  cancellation during or after provisioning runs verified teardown instead of
  assuming no GPU was started. `down` prints a STARTING-specific note and waits
  for the verified stop result. Ctrl-C on the `start` thin client keeps its
  existing contract (enqueue cancel, exit 130, worker continues teardown) with
  confirmation guidance. `status --plain` and `status --json` add the latest
  operation step/message/elapsed (`operation`, additive) from the journal.
- **Single-owner lifecycle worker (P2.8):** only the detached
  `_lifecycle-worker` holds `state/colabctl.lock` and executes Start/Stop.
  Synchronous `up`/`start`/`down`/`stop` (including `--json-events`/`--json`)
  and `watch` auto-stop are thin clients: ensure the worker, atomically enqueue
  under `state/lifecycle/requests/` (0700 directory, 0600 files), tail
  `state/lifecycle/journal.jsonl` (0600, bounded/rotated, sequence-numbered,
  malformed/truncated-tail-safe) by `operation_id`, and exit with the
  operation exit code. The worker is detached (new session/process group,
  `stdin=DEVNULL`, private `state/lifecycle/worker.log`, ignores SIGHUP);
  `SIGTERM` during Start requests cooperative cancellation at safe checkpoints
  followed by verified teardown if provisioned; during Stop teardown finishes.
  Start SIGINT enqueues cancel, reports exit 130 and the operation ID without
  killing the worker; Stop SIGINT is ignored while teardown completes.
  Heartbeat is ~2s with a 15s lease TTL, watchdog poll ≤2s, and stale
  request/cancel files expire after 10 minutes with operation-ID validation.
  Stop has priority, cancels active/pending Starts at safe checkpoints, and
  duplicate concurrent Start/Stop requests attach idempotently without a
  second execution. Uncertain remote operations are recorded `uncertain` and
  reconciled through assignments/sessions/down verification. The independent
  detached startup watchdog is launched before provisioning; if the worker
  dies before supervisor activation it performs verified teardown or records
  `TEARDOWN_UNVERIFIED`, and exits/hands off after activation. Verified
  teardown truth is shared with `down --json` and preserves state/ledger on
  unverified teardown. Honest limits remain for host power loss or SIGKILL of
  all local components: the journal records active state and next launch
  reconciles; never claim immediate billing stop without verification.
- **Cleanup enablement (P2.9):** wizard-written configs set
  `CLEANUP_ON_FAILURE=true`; failures use the same verified teardown. The
  manual `colab.env.example` default remains `false`.
- **Verification:** offline suite covers status/default bytes/deadlines/unknown
  semantics, coalescing, errors, diagnostics redaction, PID validation, journal
  rotation/corruption/replay, request priority/validation/expiry, thin-client
  attach/wait/exit/SIGINT, Stop priority, duplicate arbitration, detached
  worker session/SIGHUP/SIGTERM, watchdog activation/death before/after
  activation, uncertain teardown, reconciliation and cleanup gating. No live
  Colab/GPU calls are made by the Phase 2 tests.

### 9.7 Phase 3 implementation notes (P3.1–P3.7)

- **Terminal UI module (P3.1):** `colab-controller/tui.py` is stdlib-only and
  `colabctl app` launches it. Non-TTY invocation exits 2 with clear equivalent
  CLI commands instead of garbled output. One UI thread owns rendering/input
  with `select`/timeout polling (never blocking `input()`), including a plain
  line-menu fallback for `TERM=dumb`/limited terminals. Worker threads only
  exchange bounded-queue events; no worker renders. The app-instance lock is
  `state/app-instance.lock`, separate from `state/colabctl.lock`.
- **Sanitizer/rendering:** untrusted model/log/status/journal text passes
  through a streaming sanitizer that removes 7-bit/8-bit ANSI/OSC/DCS/APC/PM/
  SOS sequences (including unterminated ones), C0/C1 controls, CR rewrites,
  invalid UTF-8 and Unicode bidi/format controls, with bounded line/total
  output and bounded scrollback/input. Only trusted UI code emits screen or
  OSC 52 controls. Terminal resize/SIGWINCH and EOF are handled; tiny terminals
  show a readable fallback.
- **Screens/actions (P3.2):** sectioned status home screen (`STATUS`,
  `CONNECTION`, `USAGE`, `ACTIVITY`, `ACTIONS`, `ACTION INPUT`, `NOTICE`) with
  an explicit how-to-select instruction and `Action: [ _ ]` input box (ANSI
  keys run immediately; plain line mode says press Enter and echoes the typed
  selection). Start/quit confirmations use the same `ACTION INPUT` section
  with y/n and k/s/c instructions; Chat has a `CHAT INPUT` section above its
  message box; `STOPPING SESSION` has a locked input box explaining that no
  input is needed and exit is automatic. Durable state/reason,
  session/tunnel/engine, model/profile/plan,
  cost meter and persisted time-left with honest unknown semantics; ANSI styling is applied
  only to trusted UI text when supported and dynamic values are sanitized
  first; short terminals prune hints/optional details/old progress before
  actions and notices. Start/Stop; auth status with exact `colab usage`
  command, Retry action (`colabctl auth --json` only) and explicit foreground
  fallback (`colabctl auth --verify`) while `AUTH_UNKNOWN` persists; endpoint
  shown as selectable text with manual-copy instructions and an explicit
  live/offline status line with reason so a configured URL is not mistaken
  for a listening endpoint, plus the served `Model ID` directly under the
  endpoint (and in the chat header) for harness configuration. Choosing Stop
  in the quit confirmation stays on a dedicated `STOPPING SESSION` screen
  showing state/operation/progress with an automatic-exit message until
  verified teardown completes; navigation keys are ignored there. OSC 52 copy is
  explicit-only, requires `COLABCTL_OSC52=1/true/yes/on`, a known non-dumb
  `TERM`, and a validated `http://127.0.0.1:<port>/v1` endpoint; it never
  copies model/log/status text. When copy is not sent (opt-in off/unknown
  terminal), the NOTICE shows `Raw endpoint text to copy: <validated URL>`.
  The Settings action (`7`) opens native
  sectioned TUI screens for account/plan/GPU, model family/model/overlay,
  context, CU budget and idle/wall caps, styled like the rest of the TUI.
  Account/GPU also displays the Colab CLI session name and offers `4 Change
  session name` (`COLAB_SESSION`, validated simple name, max 64 chars; default
  neutral `colab-gpu` independent of model/GPU; applies to next Start).
  Model menus cover every curated family/tier in `MODELS.md` for both
  Free-shaped and paid plans with concise size/status notes and n/p pagination
  on short terminals, plus the uncensored/abliterated overlay catalog (`u`), a
  custom Hugging Face GGUF overlay entry (`c`, `owner/repo [variant] [sha256]`
  on the current base), and `0` clear overlay; free-plan overlays use
  free-compatible base models. Models larger than the GPU card (VRAM) are
  selectable for Free-shaped and paid plans only when estimated weights + KV
  cache + overhead fit combined GPU VRAM + VM RAM, marked `[>VRAM risk]` and
  warned at selection, Settings and review that streaming from system RAM may
  be slower and unstable or cause a VM OOM; models whose estimated minimum
  memory (~1K context) exceeds combined memory are marked `[does not fit]`
  and rejected at selection. If a VM OOM still happens, the warning/README
  troubleshooting and `colabctl logs` OOM-marker detection give the recovery
  steps: stop/verify billing with `down`/`down --all`, then lower context or
  pick a smaller model after stopping.
  Context, CU budget and idle/wall caps include text-entry `Custom` screens
  (caps accept minutes or `m`/`h`/`d` durations as `idle=45m wall=3h` or
  `45m 3h`, bounds idle 0-10080, wall 1-10080, idle <= wall when enabled;
  budget accepts per-session soft/hard values such as `soft=15 hard=30` or
  `15 30`); the input box echoes typed text, empty Enter backs out and `Esc`
  discards the whole settings flow. The Context screen estimates
  weights + KV cache + overhead against combined GPU VRAM + VM RAM
  (Free-shaped ~12 GB RAM / T4 15 GiB VRAM; paid High-RAM ~50 GB RAM / T4
  15 GiB or L4 24 GiB VRAM): presets overflowing that combined memory are
  marked `[does not fit memory]` and rejected/apply-blocked, while contexts
  above the `MODELS.md` recommended default that fit the memory estimate are
  allowed with an unvalidated warning and marked `[fits memory; unvalidated]`
  (not blocked by an arbitrary max-context cap). The CU budget screens
  explain per-session scope
  (soft warns only, hard auto-stops, each new session starts at 0, historical
  ledger not a total limit), and the TUI home shows the same rules plus an
  essential warning when the session approaches (>=80%) or crosses the soft
  limit and when the hard limit is reached. Free-shaped profiles show no local
  CU soft/hard limits (account-dependent metering) and show an essential
  Google Colab may-stop-the-VM-without-warning alert on home, Settings budget
  and Start confirmation. Home/Start configured-model display and `Model ID`
  fallback use `FREE_FAMILY`/`FREE_MODEL`/`FREE_CONTEXT` for Free-shaped and
  `POLY_*` for paid (with fallback to the other prefix), while a live status
  profile remains authoritative; closing Settings with no pending changes
  reports no pending changes. Action `8 Speed check (light benchmark)` runs
  the light loopback probe + short completion and reports TTFT/decode speed in
  the notice when the session is READY/live. Settings are allowed only when status is loaded
  and the session is stopped/not live (or failed with no live session).
  Review shows pending `colab.env` changes and overlay checksum/Gemma-4 KV
  caveats; `1/y` applies via fixed-argv `colabctl config apply --json` with
  validated JSON on stdin (allowlisted non-secret keys including safe
  `OVERRIDE_*`/`KEEP_ORIGINAL`, backup kept; `config set` still excludes
  overlay keys and both exclude secrets), `2/b` goes back keeping pending
  changes, `3/n` cancels/discards all changes and returns home, and `Esc`
  cancels/discards the whole settings flow from any settings screen. After
  apply the TUI returns home and reloads config/status/cost/auth. There is no
  remote log tail or in-app diagnostics.
- **Lifecycle progress (P3.3):** Start uses fixed-argv
  `start --json-events [--yes]` (paid `--yes` only after explicit TUI
  confirmation; Free omits it), Stop uses `stop --json`, and status/config/
  auth/cost use their versioned `--json` contracts. Start is disabled while
  starting and its notice includes the plan's cold-start ETA (~4-6 min
  Free-shaped / ~5-8 min paid) and configured engine timeout; Stop is global
  via `3`/Ctrl-X and duplicate Stops are idempotent.
  While an operation is active (starting or stopping, including the dedicated
  `STOPPING SESSION` screen), the TUI progress header shows an animated ASCII
  spinner and elapsed time; the UI redraws ~5x/second only during active
  operations so long silent bootstrapping/teardown waits visibly move. Long
  progress lines wrap instead of truncating (keeping the ETA visible), and the
  bootstrapping journal step includes the plan-specific ETA in minutes.
  Optional terminal bell (`COLABCTL_BELL=1`/true/yes/on, ANSI/non-dumb only,
  1s cooldown) emits BEL on operation/benchmark/settings completion and
  status state changes; default off.
  The TUI reads `state/lifecycle/journal.jsonl*` read-only for replay/reconnect
  from the last sequence, tolerates malformed/oversized tails, and handles
  hung/disconnected streams without blocking Stop/quit/resize.
- **Streaming chat (P3.4):** direct `http.client` connection to the literal
  `127.0.0.1` endpoint port and `/v1/chat/completions` path; proxy environment
  variables are ignored, redirects rejected, no credentials sent, request
  input/history and SSE lines/output bounded, malformed/oversized chunks
  ignored with warnings, partial chunks/disconnects reported honestly and
  cancellation closes the upstream response. First-token time and decode speed
  are displayed; streamed model text is sanitized incrementally. Streamed
  chunks append to the current line and break only on actual newlines from the
  model; rendered chat lines wrap to the layout width with hanging continuation
  indent. The message viewport scrolls with keyboard (Up/Down, PgUp/PgDn,
  Home/End) and mouse wheel while keeping the input visible, shows
  `latest`/`scrolled up` line ranges, and keeps a scrolled-up view anchored
  while new output streams; sending/End returns to latest and plain mode
  accepts `/up` `/down` `/pgup` `/pagedown` `/top` `/bottom`. ANSI input
  consumes CSI/SS3 sequences so arrow/Page keys do not trigger standalone Esc
  actions; chat enables mouse reporting only while in chat and disables it on
  leave/exit. Reasoning
  content (`reasoning_content`) is displayed separately as `[thinking]`, decode
  speed counts visible answer tokens only, and reasoning-only completions are
  labeled honestly without a bogus tokens/second value.
- **Safety tests/test doubles (P3.5/P3.6):** in-repo `tests/fakes.py` provides
  scripted thin-client/fake chat/loopback and guarded fake `colab`/`ssh` test
  doubles; `tests/test_tui.py` covers non-TTY refusal, import/allowlist/no
  listener checks, sanitizer/OSC 52/endpoint rules, `TERM=dumb` polling,
  auth/Retry/foreground flow, paid/free Start confirmation, hung event/chat
  cancellation, Stop truth, `TEARDOWN_UNVERIFIED`, bounded input/scrollback,
  proxy/redirect/credentials/engine errors, missing CLI/port-busy/degraded
  state, one-instance lock, journal reconnect and read-only behavior. Phase 2
  tests continue to cover thin-client attach/watch auto-stop/SIGINT and
  worker/watchdog death matrices; all tests are zero live Colab cost.
- **Shutdown/recovery (P3.7):** a persistent warning and exit message state
  that closing the terminal or quitting does not stop billing. Deliberate quit
  (`q`/Ctrl-C) requires confirmation with keep-running default; Stop option
  runs verified teardown before exit. SIGHUP/SIGTERM/EOF exit the UI only and
  never claim billing stopped or that a supervisor exists before bring-up;
  next launch reconnects the journal. Process tests cover SIGHUP/SIGTERM/SIGINT
  confirmation/SIGKILL of the TUI; Phase 2 covers worker/both death before and
  after supervisor activation. Honest limit remains: host power loss or
  SIGKILL of all local components cannot be cleaned up immediately by
  host-side code; the journal records state and next launch reconciles.

## 10. Distribution and installation

`colabctl` is distributed from the public GitHub repository
<https://github.com/milkboyinchina/colab-controller>. It is not a Python package
and has no third-party dependencies. The current release is `v3.1.0`
(`./colabctl --version` → `colabctl 3.1.0`), published at
<https://github.com/milkboyinchina/colab-controller/releases/tag/v3.1.0> with
release notes and history in `CHANGELOG.md`.

### One-command clone path

```sh
git clone https://github.com/milkboyinchina/colab-controller.git && cd colab-controller && ./colabctl selftest
```

Pin a release by checking out the published tag or exact commit from the
release notes, then verify offline before using a paid GPU:

```sh
git checkout v3.1.0          # current release tag; use the latest published tag
./colabctl selftest
```

### Archive and checksum verification

Each release publishes `colab-controller-<version>.tar.gz` and
`colab-controller-<version>.tar.gz.sha256` as GitHub release assets; the
`v3.1.0` assets are on the
[Releases page](https://github.com/milkboyinchina/colab-controller/releases).
Download both into one directory and check the SHA-256 digest before
extracting:

```sh
VERSION=3.1.0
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

Never `curl | sh`, never auto-run remote install scripts, and never extract or
run an archive whose checksum fails. The existing Colab CLI prerequisite
(`uv tool install google-colab-cli` after installing `uv`) remains a separate
approved step documented in §2/§1.1.

### Launcher installation and cleanup

After obtaining the repository or verified archive, the optional desktop
launchers are generated on the user's machine and never downloaded:

- Linux: `./colabctl install-launcher` atomically writes
  `$XDG_DATA_HOME/applications/colabctl.desktop` (default under
  `~/.local/share/applications`), mode 0644, `Terminal=true`, Desktop Entry
  `Exec` quoting/escaping to the checkout's `colabctl app`, refusing symlink
  targets/parents; `./colabctl uninstall-launcher` removes only that file.
- macOS: `./colabctl install-launcher` atomically writes
  `~/Applications/colab-controller.command`, mode 0755, an unsigned POSIX shell
  script that `exec`s `colabctl app`; Gatekeeper/quarantine handling is
  documented in §1.2; `./colabctl uninstall-launcher` removes it.
- WSL2: no launcher is installed; run `./colabctl app` in a WSL/Windows
  Terminal session (best-effort, not release-gated).
- All launcher writes are user-level (no root/sudo), create no state/data
  directory under the checkout, and `uninstall-launcher` is idempotent.

### Working-directory behavior

Run the documented commands from the cloned/extracted `colab-controller/`
directory. `colabctl` resolves its own location with
`Path(__file__).resolve().parent`; `colab.env`, `colab.env.example`,
`state/`, `telemetry/`, `remote/`, `clients/`, `clients-out/` and the ledger
are resolved relative to that script directory, not the caller's current
working directory. Explicit path arguments (such as `colabctl pull <remote>
<local>`) resolve relative to the caller's current working directory.
`TUNNEL_IDENTITY` and other user-supplied home paths are expanded as
documented. All generated local files remain gitignored; the checkout itself
needs no `pip install` or virtualenv.
