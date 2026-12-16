# Operations and reference

Detailed runtime, configuration, TUI, cost and troubleshooting reference. Start with [README.md](../README.md) for the quick path; normative contracts are in [REQUIREMENTS.md](../REQUIREMENTS.md).

## Advanced CLI quick start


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
**[MODELS.md](../MODELS.md)** for every offered family/tier, Free-shaped options
and `config set` examples, and [TIERS.md](../TIERS.md) before changing the model.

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

## Setup, auth and spend safety


- **Free-shaped vs paid:** The `TIER=free` profile never says “paid GPU”; it
  requests the 12 GB T4 / inkling profile and states that **CU metering
  depends on your Colab account** (on a Pro/Pro+ account even a standard
  shape can consume compute units; verify with `colab usage`/the ledger).
  Paid T4/L4 report separate conservative startup estimates. A noninteractive
  paid `start`/`up` without `--yes` fails safely before provisioning; the
  harness never silently adds `--yes`. **Terms of Service warning:** see
  [Terms of Service note](#terms-of-service-note) below before running a
  Free-shaped profile; Google restricts SSH/remote-control and non-notebook
  use on free-of-charge runtimes without a positive compute-unit balance and
  may terminate them without warning.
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

### Terms of Service note

`colabctl` uses Google's official Colab CLI (`colab ssh --proxy-mode`) and
forwards the endpoint to local loopback only (`127.0.0.1`); it does not expose
the VM publicly, sell/rent/share access, or run a multi-user service. You are
responsible for complying with Google's [Colab Additional Terms of
Service](https://research.google.com/colaboratory/tos_v6.html) and [FAQ
restricted activities](https://research.google.com/colaboratory/faq.html#disallowed-activities).
This note is informational, not legal advice.

- **Use a paid plan with a positive compute-unit balance for remote/automated
  use.** Google's FAQ restricts free-of-charge managed runtimes without a
  positive CU balance — including *remote control such as SSH shells* and
  *bypassing the notebook UI to interact primarily via a web UI* — and may
  terminate them without warning.
- On **all** tiers, Google disallows file hosting, media serving or other web
  service offerings not related to interactive compute, sharing/reselling
  access to Colab, and accessing Colab other than as authorized. Keep the
  endpoint local and single-user, and check the current terms before relying
  on a long-running session.
- Not affiliated with or endorsed by Google; terms, quotas and enforcement can
  change at any time.

#### Enforcement risk (reported outcomes)

This is a summary of documented policy and public user reports as of
2026-12-16, not a measurement of `colabctl` and not legal advice. Google does
not publish how its abuse detection works.

- **Session/runtime termination (documented, common on free-of-charge use).**
  Google says restricted free-tier use may be terminated at any time without
  warning. A reported runtime-disconnect message states the runtime "has been
  disconnected due to executing code that is disallowed in our free of charge
  tier" and notes a zero compute-unit balance.
- **Account-level Colab runtime block (reported).** Users report: "This account
  has been blocked from accessing Colab runtimes due to suspected abusive
  activity. This does not impact access to other Google products." It blocks
  all Colab runtimes (CPU and GPU), not other Google products. Public reports
  describe blocks after `cloudflared`/`frp` tunnels, SSH setups, a localhost
  API server inside the runtime, port-listening tools, and automated CLI retry
  loops (including some paid accounts). Some blocks are acknowledged false
  positives, and Google staff generally redirect users to in-app feedback.
- **Appeals are mixed.** Use the in-app appeal/feedback flow (`Help → Send
  feedback` from the affected account). Some users report one-time courtesy
  unblocks within days; others report no response or remaining blocked for
  weeks or longer, and repeat blocks occur. Examples: [cloudflared tunnel
  block](https://github.com/googlecolab/colabtools/issues/6434), [SSH/`frp`
  first-time setup block](https://github.com/googlecolab/colabtools/issues/6243),
  [general block report](https://github.com/googlecolab/colabtools/issues/6450),
  [paid automation block still unresolved after a month](https://github.com/googlecolab/colabtools/issues/6453),
  [free-tier disallowed-runtime disconnect report](https://forum.rclone.org/t/google-colab-runtime-disconnected/48135).
- **Applicability to `colabctl`.** No public report specifically names
  `colabctl`; the risk is inferred from the documented restrictions and
  adjacent cases. Treat runtime termination as an expected possibility on
  free-of-charge use, and an account-level Colab runtime block as a credible
  risk when combining tunnels, non-notebook serving, or unattended automation.
  Mitigations: paid plan with a positive CU balance, local single-user access
  only, no retry loops or resale/sharing, and prompt verified teardown.

## Configuration validation and runtime settings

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
>
> **Terms of Service warning:** Google restricts SSH/remote-control and
> non-notebook use on free-of-charge runtimes without a positive compute-unit
> balance and may terminate them without warning. Run a Free-shaped profile
> only on a paid plan with a positive CU balance or after confirming your use
> fits Google's current terms — see
> [Terms of Service note](#terms-of-service-note).

Which model, quant and GPU to pick, with speed and cost for each, is in
**[TIERS.md](../TIERS.md)**. The full list of setup choices — including the
Free-shaped `inkling / UD-Q2_K_XL` default and the unmeasured
`inkling / IQ3_S` / `lfm25 / UD-Q3_K_XL` fits — with download sizes and
compatibility notes is in **[MODELS.md](../MODELS.md)**. Compatible uncensored and
abliterated community fine-tunes (Qwen4, Inkling, LFM2.5, Qwen3.6, Ornith,
Gemma 4) with overlay configuration are in the
[uncensored / abliterated section](../MODELS.md#uncensored--abliterated-models).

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
`./colabctl app` directly (see [Launchers](INSTALL.md#launchers)).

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
  [MODELS.md](../MODELS.md) for both Free-shaped and paid plans, with its size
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
  [Troubleshooting](OPERATIONS.md#troubleshooting) give the recovery steps: stop/verify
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
  ever copies that validated endpoint—never model/log/status text. If OSC 52
  is off/unsupported, the NOTICE includes the raw validated endpoint text to
  copy (`Raw endpoint text to copy: http://127.0.0.1:<port>/v1`).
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

## Cost, budgets and caps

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
> Refreshing status (`r` in the TUI, automatic TUI refresh every ~15s, or
> `colabctl status --plain/--json`) re-checks active assignments and the full
> session listing; once Colab reports 0 active assignments and no sessions,
> the marker is cleared, the session/ledger is finalized, and state becomes
> `STOPPED`. If it remains unverified, the TUI home shows a `Next:` instruction
> to press `r`, wait a few minutes and check `colab usage` (0 active
> assignments) / `colab sessions` (none), or run `colabctl down --all`.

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

## Access

The tunnel is a local port forward over `colab ssh --proxy-mode`:

```
127.0.0.1:18081  ──ssh -N──►  VM 127.0.0.1:<POLY_PORT>  ──►  strata-poly
```

The local port is deliberately fixed so client configs never need editing.
Nothing is exposed publicly. Only one `colab ssh` channel can be open at a time,
which is why `shell`, `logs` and `down` close the tunnel first.
