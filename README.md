# colab-controller/

Drive an **ephemeral Google Colab GPU** as an OpenAI-compatible model endpoint:
provision it, install a quantized MoE through [PolyStrata][ps], start it, tunnel
to it from a laptop, supervise it, record what it cost, and stop paying when it
goes idle.

One entry point, `colabctl` — stdlib-only Python 3.9+, no `jq`, no shell
framework. The Colab CLI is a separate install with its own Python requirement
(see [docs/INSTALL.md](docs/INSTALL.md)).

**What you get:** the model runs on the Colab VM; your laptop only orchestrates
and holds the tunnel. Clients see `http://127.0.0.1:18081/v1` by default;
nothing is exposed publicly, and the VM is gone once you stop it.

> **No measurement guarantee / upstream changes:** nothing in this repository
> is a guarantee or commitment. Speeds, residency, fit estimates, CU
> costs/rates, VM specs, Free-shaped metering, cold-start times and
> model/engine behavior are point-in-time observations. **Google Colab**,
> **PolyStrata**, Hugging Face and model providers can change pricing, quotas,
> GPU allocation, VM specs, Free-tier rules, auth/CLI behavior, engine/model
> support, releases, files, checksums and licences at any time. Verify current
> Colab pricing/terms and model licences before paying.

| Term | Meaning |
|---|---|
| **PolyStrata / `strata-poly`** | the inference engine, cloned onto the VM at runtime |
| **MoE** | mixture-of-experts: a large model that activates a fraction of itself per token |
| **family / tier** | a model architecture, and a quantized weight set within it |
| **residency** | share of the experts held in VRAM; the rest streams from RAM per token |
| **CU** | Colab compute units — the paid meter |

[ps]: https://github.com/simplexai-labs/PolyStrata

## Documentation map

| Document | Read it for |
|---|---|
| **README.md** (this page) | Quick start, common commands and essential warnings |
| [docs/INSTALL.md](docs/INSTALL.md) | Host prerequisites, Colab CLI, release archive/checksum, launchers, WSL2 |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Detailed TUI controls, lifecycle/status contracts, config bounds, cost/budgets/caps, troubleshooting/OOM |
| [MODELS.md](MODELS.md) | Every curated family/tier, Free-shaped options, model switching, own-model/overlay guide |
| [TIERS.md](TIERS.md) | Measured model/GPU/speed/cost matrix and residency/offload details |
| [REQUIREMENTS.md](REQUIREMENTS.md) | Normative host, CLI, account, security and JSON-contract requirements |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Tests/gates, private-data scanner, lint notes, publishing/release process, file map |
| [CHANGELOG.md](CHANGELOG.md) | Release notes and history |

## Dependencies (install before running)

`colabctl` itself is stdlib-only Python and has **no third-party Python
packages**, but the host tools below are required before using it:

| Dependency | Needed for | Notes |
|---|---|---|
| Linux, macOS or WSL2 | supported host platforms | native Windows is not supported |
| `python3` **3.9+** | running `colabctl`, `tui.py`, `setup_wizard.py` | stdlib only; no pip packages for colabctl |
| `ssh` + `ssh-keygen` (OpenSSH client) | Colab SSH tunnel, remote bootstrap/logs/shell, generated key | generated key: `~/.ssh/colabctl_ed25519` |
| `git` | cloning the repository | release archive users only need `curl`/`tar`/`sha256sum` |
| Colab CLI `colab` **0.8.1** | provisioning/auth/usage/sessions | **requires Python 3.12+**, separate install with its own Python |
| `uv` (recommended) or `pipx` | installing the Colab CLI with Python 3.12+ | `pipx` needs an existing 3.12+ interpreter |
| Interactive TTY terminal | `colabctl app` TUI | `TERM=dumb` has a plain fallback; min 40×10 |
| `curl` (optional for host) | installing `uv`, archive verification, endpoint smoke checks | not required by `colabctl` itself |

Install host packages first (example commands):

```sh
# Debian/Ubuntu
sudo apt-get update && sudo apt-get install -y git python3 openssh-client curl ca-certificates

# macOS: install Apple command-line tools if git/python3/ssh are missing
xcode-select --install

# Install the Colab CLI with a Python 3.12+ interpreter (recommended: uv)
curl -LsSf https://astral.sh/uv/install.sh | sh   # manual install of uv, not run by colabctl
uv tool install google-colab-cli
colab version                                     # 0.8.1 is the tested version
```

More platform-specific setup (including `pipx`, Debian/macOS commands and
WSL2 notes) is in [docs/INSTALL.md](docs/INSTALL.md#requirements).

## Terms of Service note

`colabctl` uses Google's official Colab CLI (`colab ssh --proxy-mode`) and
forwards the endpoint to local loopback only (`127.0.0.1`): it does not expose
the VM publicly or resell/share access. You are responsible for complying with
Google's [Colab Additional Terms of Service][colab-tos] and [FAQ restricted
activities][colab-faq]. This note is informational, not legal advice.

- **For remote/automated use, use a paid plan with a positive compute-unit
  balance.** Google's FAQ restricts free-of-charge managed runtimes without a
  positive CU balance — including *remote control such as SSH shells* and
  *bypassing the notebook UI to interact primarily via a web UI* — and may
  terminate them without warning.
- On **all** tiers, Google disallows web service offerings not related to
  interactive compute, sharing/reselling access to Colab, and accessing Colab
  other than as authorized. Keep the endpoint local and single-user, and check
  the current terms before relying on a long-running session.
- **Reported enforcement:** on free-of-charge runtimes sessions are commonly
  terminated, and accounts may also be blocked from all Colab runtimes
  ("suspected abusive activity"; the message says other Google products are
  unaffected). Appeals go through in-app feedback/appeal and outcomes are
  mixed. No public report names `colabctl` specifically, and Google does not
  publish detection details — see [enforcement risk](docs/OPERATIONS.md#terms-of-service-note)
  for cited examples and caveats.
- Not affiliated with or endorsed by Google; terms, quotas and enforcement can
  change at any time.

## Quick start (terminal UI)

The recommended path is `colabctl app` (or its desktop launcher). `colabctl`
itself never starts OAuth or opens a browser.

1. **Clone and run offline checks:**

   ```sh
   git clone https://github.com/milkboyinchina/colab-controller.git
   cd colab-controller
   ./colabctl selftest
   ```

   There is no `curl | sh` installer and no Python package install for
   `colabctl`. Release archives/checksums are in
   [docs/INSTALL.md](docs/INSTALL.md#release-archive-and-checksum).

2. **Run guided setup** (after installing the dependencies above):

   ```sh
   ./colabctl setup --dry-run   # read-only/offline preview; no writes/network
   ./colabctl setup             # shows prerequisites and an exact diff; default No
   ```

   `setup` detects missing prerequisites and prints exact commands; it never
   auto-runs `curl | sh`. On a TTY it uses arrow-key menus (plain fallback on
   non-TTY/`TERM=dumb`/`COLABCTL_PLAIN_MENU=1`): choose Free-shaped or Paid,
   paid GPU T4/L4 with CU/hr cost, and model (see [MODELS.md](MODELS.md)).
   It keeps a mode-0600 `colab.env.bak`.

3. **Authenticate once (read-only check first):**

   ```sh
   ./colabctl auth             # never starts OAuth
   ```

   If unauthenticated/`AUTH_UNKNOWN`, run `colab usage` in a separate terminal
   and finish the browser OAuth flow. Return and choose **Retry** (or rerun
   `./colabctl auth`); if still unknown, use `./colabctl auth --verify`.
   Start remains disabled until auth is verified.

4. **Open the terminal UI:**

   ```sh
   ./colabctl app
   ```

   It needs an interactive TTY (exit 2 with CLI fallback otherwise). Optional
   launcher: `./colabctl install-launcher` / `./colabctl uninstall-launcher`
   (see [docs/INSTALL.md](docs/INSTALL.md#launchers)).

5. **Start.** Select **Start**. Paid starts require explicit confirmation
   (default **No**). Progress shows the current step, an animated spinner while
   active, and cold-start ETA (~5–8 min paid, ~4–6 min Free-shaped).

6. **Chat / check speed.** Select **Chat** for streaming replies, first-token
   time and decode speed. Press **8 Speed check** (or run `./colabctl bench`)
   for a light loopback `/health` + `/metrics` probe and one bounded completion.

7. **Stop.** Select **Stop** (global `3` or `Ctrl-X`). Billing is reported
   stopped only after verified teardown: 0 active assignments and no listed
   session. If unverified, run `./colabctl down --all` and check
   `colab usage` / `colab sessions`.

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

- **Cold start is ~4–8 minutes** with the pinned ready-made engine (~5–8 min
  paid T4, ~4–6 min Free-shaped; observed ~4m13s on a 2-vCPU Free T4). Every
  `up` is a fresh ephemeral VM and re-downloads weights. `HEALTH_TIMEOUT=2700`
  (45 min) is a generous slow-network bound.
- **Decode is tens of tokens/second, not hundreds.** A Colab T4 is power-capped
  at 70 W and runs near base clock.
- **First-token latency is prompt-bound.** Large tool schemas cost seconds of
  prefill before the first token; warm turns that reuse the prefix are faster.

Host matrix and detailed setup: [docs/INSTALL.md](docs/INSTALL.md) and
[REQUIREMENTS.md](REQUIREMENTS.md). Google account with Colab access is
required (paid tier for default profiles; free tier works). Models are in
[MODELS.md](MODELS.md); measured speed/cost in [TIERS.md](TIERS.md).

## CLI quick start (advanced)

Run from `colab-controller/`. Advanced options, mid-start cancellation details
and step-by-step internals are in
[docs/OPERATIONS.md](docs/OPERATIONS.md#advanced-cli-quick-start).

```sh
./colabctl setup --dry-run   # strictly read-only/offline preview
./colabctl setup             # review first; default answer is No
./colabctl auth              # read-only sign-in check
./colabctl up                # asks before paid provisioning
./colabctl start --verbose   # stream every step with timestamp (no spinner)
./colabctl status
./colabctl bench             # light loopback health + short completion speed check
./colabctl down              # stop, verify, record
```

`setup --restore` restores `colab.env.bak`; noninteractive flags are
`--plan free|paid-t4|paid-l4`, `--gpu T4|L4`, `--family`, `--model`, `--context`.
`config --json` prints safe effective values; `config set` edits only an
allowlist of non-secret keys. On a prepared host:

```sh
test -f colab.env || cp colab.env.example colab.env
chmod 600 colab.env
./colabctl doctor
./colabctl selftest
./colabctl up
set -a; . clients-out/openai-generic/env; set +a
curl -s --max-time 15 "$OPENAI_BASE_URL/models" | head
```

Stop has priority during `STARTING` and runs verified teardown at the next safe
checkpoint. Ctrl-C in `start` enqueues cancellation, exits 130, and lets the
detached worker finish; confirm with `./colabctl down` or `status --plain`.

> [!CAUTION]
> **If anything goes wrong — a failed or interrupted `up`, a closed terminal, a
> client that hangs — the VM may still be billing.** Run
> `./colabctl down --all`, then confirm with `colab usage` (0 active
> assignments) and `colab sessions` (no sessions listed).

## Commands

| Command | Purpose |
|---|---|
| `app` | interactive TTY terminal UI (status, Start/Stop, Settings, chat, benchmark, copy endpoint); non-TTY prints CLI fallback |
| `up` / `start` | provision → install → start → tunnel → supervise → render clients; paid start needs confirmation or `--yes`; `--json-events` JSONL |
| `down` / `stop` | stop `COLAB_SESSION`, verify teardown, record; `--json` versioned result; `--all` forces stop-all |
| `setup` | guided config/prerequisite/auth wizard; `--dry-run`, `--json`, `--yes`, `--restore`, `--offline`, `--install-cli`, `--plan`, `--gpu`, `--family`, `--model`, `--context` |
| `config` | safe effective config (`--json`) or allowlisted `config set KEY=VALUE` (also `config apply --json` for TUI Settings) |
| `auth` | read-only non-interactive auth probe (`--json`); `--verify` explicit foreground check |
| `status` | session/health/VRAM/residency/supervisor; `--plain` deadlines/operation step; `--json` versioned contract |
| `diagnose` | offline-by-default redacted diagnostic bundle; `--json`, `--live`, `--output FILE` |
| `metrics` | `/metrics` summary plus per-request prefill/decode table |
| `bench` | light loopback `/health` + `/metrics` and bounded completion(s): TTFT, tok/s, tokens; `--runs`, `--max-tokens`, `--timeout`, `--json` |
| `cost` | accrual + history; `--month`, `--session`, `--rates`, `--json` |
| `logs` | tail bootstrap/server/engine logs; detects OOM markers and prints recovery steps |
| `shell [cmd]` / `pull` | `colab ssh` wrapper / copy file out over SSH and verify JSON lines; targets `COLAB_SESSION` |
| `watch [pause MIN]` / `watch stop` | supervisor idle/budget stops; pause keeps stops armed; stop disables them |
| `clients` / `models [family]` | re-render `clients-out/` / list known model tiers |
| `install-launcher` / `uninstall-launcher` | install/remove Linux `.desktop` or macOS `.command` launcher |
| `doctor` / `lint` / `selftest` | preflight checks / tracked-file secret scan / offline pure-function tests |

## Configuration essentials

`colab.env` overrides `colab.env.example` (which supplies all defaults and acts
as the schema; unknown keys/typos are reported by `doctor`). Full bounds,
duration syntax, port checks and Free-tier details are in
[docs/OPERATIONS.md](docs/OPERATIONS.md#configuration-validation-and-runtime-settings).

`COLAB_SESSION` defaults to the neutral name **`colab-gpu`** (not tied to a
model/GPU). Change it in TUI Settings `7` → `1 Account type / GPU` →
`4 Change session name`, with `./colabctl config set COLAB_SESSION=my-name`,
or by editing `colab.env`; it applies to the next Start. Stop an existing
session before renaming it. Older local configs keep `qwen4-t4` until changed.

| Key | Trap |
|---|---|
| `POLY_PORT` | **Never 8080** (Colab's own node returns 404 there); default `auto` probes 8081–8099 in the VM |
| `POLY_REF` | Default `latest-release` pins the matching ready-made engine; `main` can fall back to slow local compile |
| `POLY_KV` | Engine default is `int8`, not `q8_0`; omitting silently changes KV format |
| `POLY_MODEL` | Must be valid for `POLY_FAMILY`; check `colabctl models <family>` |
| `OVERRIDE_SHA256` | Empty resolves `SHA256SUMS`/HF LFS hash; unresolved overrides are refused. See [MODELS.md](MODELS.md#using-your-own-model-of-choice) |
| `TUNNEL_PORT` | Fixed on purpose (rendered clients point at it); busy fails rather than silently moving |

`colabctl` generates a dedicated SSH key at `~/.ssh/colabctl_ed25519` (never
your personal keys); override with `TUNNEL_IDENTITY` or disable with
`AUTO_KEYGEN=false`.

**Free-shaped profile (`TIER=free`):** requests a 12 GB T4 / Inkling profile
(no High-RAM); CU metering still depends on your Colab account. Free-shaped
profiles have **no local CU soft/hard limits**, and Google Colab may stop the
VM without warning — save work often and verify teardown. **Terms of Service
warning:** Google restricts SSH/remote-control and non-notebook use on
free-of-charge runtimes without a positive compute-unit balance (and may
terminate them without warning); run a Free-shaped profile only on a paid
plan with a positive CU balance or after confirming your use fits Google's
current terms — see [Terms of Service note](#terms-of-service-note). See
[MODELS.md](MODELS.md) for Free choices; paid T4/L4 defaults are in
[TIERS.md](TIERS.md). Paid budgets are **per-session** (soft warns only; hard
auto-stops; each Start begins at 0 CU; history ledger is not a limit). Idle and
wall caps (`IDLE_MIN`, `MAX_SESSION_MIN`) are described in
[docs/OPERATIONS.md](docs/OPERATIONS.md#cost-budgets-and-caps).

## Using your own model of choice

`setup` lists curated `KNOWN_MODELS`; uncurated Hugging Face ready-made GGUF
models, fine-tunes, quantizations and abliterated models work via the custom
trunk overlay in TUI Settings (`7` → `2 Model / overlay` → `c` Custom HF GGUF
overlay) or `OVERRIDE_*` keys in `colab.env` (HF repo, variant, checksum
requirements, kept official file). Upstream PolyStrata families outside
`KNOWN_MODELS` require manual `POLY_FAMILY`/`POLY_MODEL`/`POLY_KV` in
`colab.env`. Full compatibility, checksum, licence and caveat instructions are
in [MODELS.md](MODELS.md#using-your-own-model-of-choice).

## Client configs

`up` renders `clients/` into `clients-out/` with the live endpoint baked in:
`opencode/config.jsonc`, `pi/models.json`, `dsh/cordis.patch.yml`,
`openai-generic/env`, `litellm/config.yaml`, `continue/config.json`,
`aider/env`. Adding a harness is dropping one template file with
`{{BASE_URL}}`, `{{MODEL}}`, `{{FAMILY}}`, `{{CONTEXT}}` — no code change. See
[clients/README.md](clients/README.md).

## Troubleshooting (top issues)

Full table (with HTTP 429, launcher/Gatekeeper, `pull`/session creation and
other fixes) and the [OOM recovery guide](docs/OPERATIONS.md#if-the-colab-vm-runs-out-of-memory-oom)
are in [docs/OPERATIONS.md](docs/OPERATIONS.md#troubleshooting).

| Symptom | Fix |
|---|---|
| `/health` returns **404** | `POLY_PORT=auto`, or any port except `8080` |
| `colab ssh` HTTP 429 / another session connected | wait/retry; `logs` serializes with lock + backoff; `shell`/`logs` close tunnel first |
| VRAM close to total | lower `POLY_CONTEXT`, or use `POLY_KV=q4_0` |
| VM OOM / engine killed / `/health` times out / SSH freezes | stop billing: `colabctl down` (or `down --all` if unverified); after stopped, `7 Settings` → lower `3 Context` and/or `2 Model / overlay` smaller model/quant; restart fresh. `colabctl logs` also detects OOM markers |
| client cannot connect | `colabctl status`, then `up` |
| balance still dropping after `down` | read `down` output; if sessions/unverified remain run `colabctl down --all` |
| State stuck at `ERROR (TEARDOWN_UNVERIFIED)` | press `r` (or wait ~15s auto-refresh); if still unverified after a few minutes check `colab usage` (0 active assignments) / `colab sessions` (none), or run `colabctl down --all` |

## Access and security

The tunnel is a local port forward over `colab ssh --proxy-mode`:
`127.0.0.1:18081 -> VM 127.0.0.1:<POLY_PORT> -> strata-poly`. Nothing is
exposed publicly; only one `colab ssh` channel can be open at a time, so
`shell`, `logs` and `down` close the tunnel first. More in
[docs/OPERATIONS.md](docs/OPERATIONS.md#access).

## Development and publishing

Offline gates, private-data scanner, lint false positives, release publication
rules and the repository file map live in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). The repository is public and
release tags are immutable.

## Changelog and licence

Release notes and version history are in [CHANGELOG.md](CHANGELOG.md). Current
release: `v3.1.0`. See [LICENSE](LICENSE) for licence terms.

[colab-tos]: https://research.google.com/colaboratory/tos_v6.html
[colab-faq]: https://research.google.com/colaboratory/faq.html#disallowed-activities
