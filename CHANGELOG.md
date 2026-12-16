# Changelog

All notable changes to `colab-controller` are documented here. The version
covers the `colabctl` CLI and terminal UI surface; JSON contracts carry their
own additive `schema_version`.

## [Unreleased]

### Added

- Terms of Service note in `README.md` and `docs/OPERATIONS.md` (official
  Colab CLI + local-loopback-only tunnel, user responsibility for Google's
  Colab Additional Terms/FAQ, paid-plan-with-positive-CU-balance guidance for
  remote/automated use, single-user/no-resale warning, not affiliated with
  Google), plus a Free-shaped profile warning in `README.md`, `docs/OPERATIONS.md`,
  `MODELS.md`, `TIERS.md`, `REQUIREMENTS.md` and `colab.env.example` about
  free-of-charge runtimes without a positive compute-unit balance restricting
  SSH/remote-control and non-notebook use. Added an "Enforcement risk (reported
  outcomes)" subsection to the `docs/OPERATIONS.md` Terms of Service note
  (session termination, account-level Colab runtime blocks, mixed appeal
  outcomes, cited examples, caveats) with a short README summary bullet.

## [3.1.0] - 2026-12-16

### Added

- TUI endpoint copy fallback: when OSC 52 is off/unsupported, the copy action
  NOTICE now includes `Raw endpoint text to copy: <validated URL>` so the user
  can copy it directly instead of only being told to select text manually.
- Documentation restructure: trimmed `README.md` from ~1,200 lines to a
  ~300-line quick-start/overview document and moved details into
  `docs/INSTALL.md` (prerequisites, Colab CLI, release/checksum, launchers,
  WSL2), `docs/OPERATIONS.md` (advanced CLI, config bounds, lifecycle/status
  contracts, TUI controls, cost/budgets/caps, troubleshooting/OOM, access) and
  `docs/DEVELOPMENT.md` (gates, private-data scanner, lint notes, publishing,
  file map).
- Neutral default Colab session name: `colab.env.example` now defaults
  `COLAB_SESSION=colab-gpu` instead of model-specific `qwen4-t4` (existing
  configs keep their value until changed). TUI Settings `7` → `1 Account type
  / GPU` shows the current session name and adds `4 Change session name`
  (validated simple name, max 64 chars; custom text input, review diff and
  apply via `config apply --json`); the name can also be changed with
  `colabctl config set COLAB_SESSION=my-name` or `colab.env`, and applies to
  the next Start (stop an old-name session before renaming).
- TUI chat readability and scrollback:
  - Streamed response/reasoning chunks now append to the current line (breaking
    only on actual model newlines) instead of putting every few words on a new
    line, and long chat lines wrap to the terminal width with hanging
    continuation indent.
  - Chat has a scrollable message viewport with an always-visible input:
    Up/Down, PageUp/PageDown, Home/End and mouse wheel move through history,
    the separator shows `latest` or `scrolled up` line ranges, and a
    scrolled-up view stays anchored while new streamed output arrives (End or
    sending a message returns to latest). Plain terminals can use `/up`,
    `/down`, `/pgup`, `/pagedown`, `/top` and `/bottom`.
  - ANSI input now parses CSI/SS3 escape sequences so arrow/Page keys do not
    trigger standalone Esc cancel/back; chat enables mouse wheel reporting
    only while open and disables it on leave/exit.
- Settings model choices now allow Free-shaped and paid users to choose a
  model larger than the GPU card (VRAM) when estimated weights + KV cache +
  overhead fit combined GPU VRAM + VM RAM, with `[>VRAM risk]` markers and
  warnings that streaming from system RAM may be slower/unstable or cause a
  VM OOM; models that cannot fit combined memory even at ~1K context are
  rejected as `[does not fit]`. The model picker lists every curated family
  for Free-shaped too (no hidden families), and review/Settings explain OOM
  recovery (stop/verify billing with `colabctl down` or `down --all`, then
  lower Context or pick a smaller model once stopped).
- `colabctl logs` now detects common OOM markers (`Killed`, `Out of memory`,
  `CUDA out of memory`, `std::bad_alloc`, exit 137, etc.) in recent VM logs
  and prints step-by-step recovery guidance (stop/verify billing, reduce
  context/model, fresh Start); `HEALTH_TIMEOUT` error guidance mentions OOM.
- Start/stop progress now shows live activity and wait estimate:
  - TUI `ACTIVITY` progress header (and the dedicated `STOPPING SESSION`
    screen) shows an animated ASCII spinner plus elapsed time while starting
    or stopping, and the UI redraws ~5x/second only during active operations
    so long bootstrapping/teardown waits do not look frozen. Long progress
    lines wrap instead of truncating.
  - The bootstrapping progress message/health-wait hint includes an ETA in
    minutes (`ETA ~4-6 min; Free-shaped cold start` or `ETA ~5-8 min; paid
    cold start`); the TUI Start notice uses the same ETA wording.
  - CLI human `down`/`stop` now streams its teardown steps with the same TTY
    ASCII spinner + `elapsed / timeout` display used by `up`/`start`
    (non-TTY prints step lines).
  - Optional terminal chime: `COLABCTL_BELL=1`/true/yes/on emits a BEL on
    operation/benchmark/settings completion and status state changes (1s
    cooldown; disabled by default and for `dumb`/plain/non-ANSI terminals).
- Added a light benchmark tool for checking VM/engine reachability and real
  inference speed with minimal tokens:
  - CLI `colabctl bench` probes the loopback `/health` (required) and
    `/metrics` (best-effort), then runs a short bounded streaming completion
    via the direct-loopback chat client and reports health/metrics latency,
    engine state/context/VRAM/experts, TTFT, decode and overall tokens/second,
    completion/visible/reasoning token counts, and warnings. Options:
    `--runs 1-5` (default 1), `--max-tokens 8-512` (default 96), `--timeout
    5-600` seconds, and `--json` (`schema_version=1`, `command="bench"`).
    Unreachable/failed checks exit 1; health failure makes no completion
    request; `/metrics` failure is non-fatal. It never starts/stops the VM and
    makes no `colab sessions`/`usage` calls, but the small completion does use
    GPU time (on paid accounts that is metered).
  - TUI home now shows `8 Speed check (light benchmark)`; it runs the same
    light benchmark in a worker when the session is `READY`/live and shows
    reachability, engine state/context, TTFT, decode tok/s and token count in
    the `NOTICE` section. It refuses to run while stopped/starting/stopping
    and never starts or stops the session.
- Time inputs now accept hours and mixed duration forms (`1h`, `2h`, `1.5h`,
  `90m`, `1h30m`, `7d`; `45m`/`2700s` for second-valued settings) in
  interactive setup idle/wall prompts, `setup --idle-min`/`--max-session-min`,
  `config set IDLE_MIN`/`MAX_SESSION_MIN`/`UNREACHABLE_STOP_MIN`/
  `WATCH_POLL`/`HEALTH_TIMEOUT`, and `watch pause`; values normalize to the
  integer minutes/seconds stored in `colab.env`.
- Added a compatible **uncensored / abliterated models** section to `MODELS.md`
  covering Qwen4 (GSQ-RCO/Unsloth shard overlays), Inkling 2 Mini, LFM2.5,
  Qwen3.6, Ornith 1.5 and Gemma 4, with sizes, fit/free-shaped notes, licence/
  KV/MTP caveats, overlay examples and explicitly unsupported layouts.
- Added **Using your own model of choice** instructions (`MODELS.md`,
  summarized in `README.md`): existing uncurated Hugging Face ready-made GGUFs
  as well as own fine-tune/quantization via the `OVERRIDE_*` trunk overlay
  (compatibility checks, HF repo/private `HF_TOKEN`, variant/checksum rules),
  manual `POLY_FAMILY`/`POLY_MODEL` config for upstream PolyStrata families not
  in `KNOWN_MODELS`, and local GGUF options/caveats.
- Added an explicit **no measurement guarantee / upstream changes** disclaimer
  to `README.md`, `MODELS.md`, `TIERS.md` and `REQUIREMENTS.md`: measurements,
  speeds, fits, CU costs/rates, GPU power caps, VM specs, quotas and upstream
  files/support are point-in-time observations that Google Colab, PolyStrata,
  Hugging Face or model providers can change at any time without notice.
- Added `MODELS.md`: the complete setup model list (Free-shaped options,
  paid GPU/defaults, every family/tier in `KNOWN_MODELS`, download sizes,
  contexts, measured/upstream-estimated/unmeasured status, licence notes and
  switching commands), linked from `README.md`.
- `colabctl setup` now offers account, paid GPU, and model selection:
  - Interactive TTY menus use arrow keys/`j`/`k`, 1-9 jump, and Enter (with
    numbered-prompt fallback for non-TTY, `TERM=dumb`, or
    `COLABCTL_PLAIN_MENU=1`; terminal state is restored on exit).
  - Paid GPU choice is T4 (~2.17 CU/hr; 10 CU ≈ 4.6 h, 40 CU ≈ 18.4 h) or
    L4 (~2.72 CU/hr; 10 CU ≈ 3.7 h, 40 CU ≈ 14.7 h), with cost shown in the
    menu and review; G4/H100/A100 remain manual `colab.env` settings.
  - Model menu lists the curated paid catalog (all `KNOWN_MODELS` families/
    tiers, with footprint/speed notes and unmeasured entries marked plus a
    review warning; defaults `qwen4/UD-Q2_K_XL @64K` on T4 and
    `qwen4/UD-Q3_K_XL @128K` on L4). Free-shaped lists the measured
    `inkling/UD-Q2_K_XL @32K` default plus unmeasured upstream-estimated
    fits `inkling/IQ3_S @32K` (12.0 GB, 3.5-bit GSQ-RCO) and
    `lfm25/UD-Q3_K_XL @32K` (10.9 GB, 24B-A2B; LFM Open License v1.0
    commercial revenue cap), warning in review, and rejects qwen4
    (16-20+ GB RAM). Adds the `lfm25` family (5 tiers) to `KNOWN_MODELS` and
    the paid catalog.
  - Noninteractive flags: `--gpu T4|L4`, `--family`, `--model FAMILY/MODEL`
    (or a unique tier token), and `--context`; without model flags the
    existing config model is preserved. Selected keys are written to
    `POLY_*` (paid) or `FREE_*` (Free-shaped), and setup JSON adds selection
    `family`/`model`/`context`/`model_status` plus `review.gpu_cost`.

### Fixed

- Status refresh now reconciles stale `TEARDOWN_UNVERIFIED` state: when a fresh
  live probe shows the session not running, a valid empty `colab sessions`
  listing, and 0 active assignments in `colab usage`, `status`/TUI refresh
  clears the marker, finalizes session state/ledger, and reports `STOPPED`.
  The TUI keeps auto-refreshing status (~15s), pressing `r` refreshes
  immediately, and while still unverified the home screen shows a `Next:`
  instruction to wait/refresh and verify `colab usage`/`colab sessions` or run
  `colabctl down --all`.
- README now puts an explicit host dependencies section (Python 3.9+, OpenSSH
  `ssh`/`ssh-keygen`, `git`, Colab CLI 0.8.1 with Python 3.12+/`uv`, TTY, and
  optional `curl`) with install commands before the quick start.
- Stop/teardown no longer needs repeated presses on slow Colab assignment
  meters or hidden active assignments:
  - Default `down`/`stop` now requests `colab stop --all` when `colab
    sessions` lists no session but `colab usage` still reports active
    assignment(s), instead of passively waiting and failing verification.
  - Assignment-meter settle polling after teardown was extended to up to 180s
    (36 x 5s) with progress updates, covering longer Free-shaped meter lag in
    one Stop operation.
  - TUI clears stale progress lines from the previous operation when a Stop is
    retried / a new operation ID starts, and active `STOPPING` status now
    overrides an older `TEARDOWN_UNVERIFIED` marker until the retry finishes
    (the marker reasserts if it fails again).
- Verified teardown no longer records a false `TEARDOWN_UNVERIFIED` / `ERROR`
  when `colab sessions` is already empty but `colab usage` lags and still
  reports the just-stopped session's active assignment for a few seconds.
  `down`/`stop` now polls the assignment meter up to 36 extra times at 5s
  intervals (180s after the initial 5s check) while sessions stay empty and no
  stop error is present, then prints `STOP CONFIRMED` once it reads 0.
  Durable status-state writes also invalidate `state/status_cache.json` so a
  coalesced status read cannot keep showing a stale error snapshot.

### Changed

- TUI home screen action `7 Settings (plan/GPU/model/limits)` now opens
  native sectioned Settings screens styled like the rest of the TUI (no
  foreground setup wizard) for account type (Free-shaped/Paid T4/L4), model
  family/model/overlay, context, CU budget and idle/wall caps. Review shows
  the pending `colab.env` diff; `1/y` applies via fixed-argv
  `colabctl config apply --json` (validated allowlisted JSON updates on
  stdin, backup kept), `2/b` returns to settings keeping pending changes,
  `3/n` cancels/discards all changes and returns home, and `Esc` cancels the
  whole settings flow from any settings screen. Settings are disabled while
  live/starting/stopping or status is not loaded; apply returns home and
  reloads config/status/cost/auth.
- TUI Settings model picker now matches `MODELS.md`: every `KNOWN_MODELS`
  family/tier is listed with concise size/status notes and `n`/`p`
  pagination on short terminals, plus the curated uncensored/abliterated
  overlay catalog (`u`), a custom Hugging Face GGUF overlay text entry (`c`,
  `owner/repo [variant] [sha256]` on the current base), and `0` clear overlay.
  Free-plan overlay groups use free-compatible base models; review surfaces
  checksum and Gemma 4 KV caveats, and selecting an official model or changing
  plan clears the overlay. `OVERRIDE_*` values are applied only through the
  validated `config apply --json` allowlist (`config set` still excludes them).
- TUI Settings Context, CU budget and Idle/wall caps screens now have
  `Custom` text-entry options (`5`/`3`/`5`) sharing the `ACTION INPUT` box:
  caps accept `idle=45m wall=3h` or `45m 3h` with `m`/`h`/`d` durations and
  bounds idle 0-10080, wall 1-10080, idle <= wall; context accepts token
  counts (e.g. `98304`/`96K`, `1M`) estimated against combined GPU VRAM +
  VM RAM (Free-shaped ~12 GB RAM / T4 15 GiB VRAM; paid High-RAM ~50 GB RAM /
  T4 15 GiB or L4 24 GiB VRAM) using model weight + KV + overhead estimates.
  Only presets/custom values whose estimate overflows combined memory are
  marked `[does not fit memory]` and rejected/apply-blocked; contexts above
  `MODELS.md`'s recommended default that fit memory (e.g. inkling 64K/128K
  Free-shaped, qwen4/Q2 128K+ T4) are allowed with a warning and marked
  `[fits memory; unvalidated]`; budget accepts per-session
  `soft=15 hard=30` or `15 30` with soft <= hard. Empty Enter backs out;
  `Esc` still discards all changes.
- CU budgets (`CU_BUDGET_SOFT`/`CU_BUDGET_HARD`) are now **per-session**
  thresholds over the current session's accrued CU only (not cumulative
  ledger totals): soft warns only, hard auto-stops the running session, each
  new session starts at 0 CU, and historical `ledger.jsonl` spend is reported
  separately and never gates a new start. `cost --json` adds
  `budget.scope="session"`, `session_spent`/`budget_scope`, keeps historical
  `ledger_cu`, and bases remaining/state on the current session; setup/doctor/
  review wording updated to match. TUI home now explains the per-session
  rules (`soft = warning only; hard = auto-stop`) and shows an essential
  warning when the session approaches (>=80%) or crosses the soft limit and
  when the hard limit is reached; CU budget screens explain scope/rules and
  keep the custom input.
- Fixed TUI home/Start configured-model display and `Model ID` fallback for
  Free-shaped profiles: when no live status profile is present they now read
  `FREE_FAMILY`/`FREE_MODEL`/`FREE_CONTEXT` (with `POLY_*` fallback) instead
  of always reading `POLY_*`, so applying Free-shaped Settings (for example
  inkling + abliterated overlay) shows `inkling / UD-Q2_K_XL (configured)` and
  the matching Model ID rather than stale `qwen4` values; live status profile
  remains authoritative while running. Backing out of Settings with no pending
  changes now reports `Settings closed; no pending changes.` instead of
  claiming cancellation.
- Free-shaped profiles no longer show local CU soft/hard limits or hard-stop
  remainders in the TUI home/settings/cost output: free-shaped has no local CU
  budget gate, limits are `None`/`account_dependent` in `cost --json`, and the
  budget gate/supervisor/doctor do not enforce local CU thresholds for it.
  Added an essential warning on TUI home, Settings budget, Start confirmation
  and setup/cost output that Google Colab may stop the Free-shaped VM without
  warning (save work often and verify teardown with `colab usage`).
- Added `colabctl config apply --json`, which reads
  `{"updates": {KEY: VALUE, ...}}` from stdin (bounded), accepts only
  allowlisted non-secret config keys (including safe `OVERRIDE_HF_REPO`,
  `OVERRIDE_VARIANT`, `OVERRIDE_SHA256`, `OVERRIDE_ALLOW_UNVERIFIED` and
  `KEEP_ORIGINAL` overlay keys for TUI Settings; secrets remain excluded),
  validates values/cross-field constraints and atomically updates `colab.env`
  with a mode-0600 backup.
- Setup wizard TTY menus now include an `── INPUT ──` hint section
  (`Up/Down or j/k move · 1-9 jump · Enter select · Esc cancel`) and plain
  fallback output includes an explicit `INPUT: type a number ... and press
  Enter.` instruction.
- TUI home screen now includes an `ACTION INPUT` section with a clear
  instruction on how to choose an action (type a number/key; immediate in
  ANSI terminals, or press Enter in the plain fallback) and an
  `Action: [ _ ]` input box that echoes typed selections in plain mode.
  Start/quit confirmation screens use the same `ACTION INPUT` section/box
  (y/n and k/s/c instructions), Chat has a `CHAT INPUT` section above its
  message box, and `STOPPING SESSION` has a locked input box stating that
  no input is needed and exit is automatic.
- TUI quit confirmation now keeps the user on a dedicated `STOPPING SESSION`
  screen when choosing “Stop session, verify teardown, then exit” (showing
  waiting text, state/operation/progress and that the TUI will exit
  automatically when teardown is verified) instead of returning to the home
  screen; navigation keys are ignored while stop-before-quit is running.
- TUI now prints the served `Model ID` directly under `Endpoint` on the home
  screen and in the chat header, so users can configure a harness with just
  the displayed endpoint URL and model ID.
- Redesigned the TUI home/confirm/chat rendering into visually separated,
  labelled sections (`STATUS`, `CONNECTION`, `USAGE`, `ACTIVITY`, `ACTIONS`,
  `NOTICE`) with section rules, aligned/wrapped fields, a compact two-column
  action key map, and optional ANSI styling added only after sanitization
  (plain output when the terminal does not support ANSI). The endpoint now
  shows an explicit live/offline indicator with the reason (for example
  `[LIVE: tunnel up, session ready]` or
  `[OFFLINE: session not running, tunnel down]`) so a configured URL is not
  mistaken for a listening endpoint. Short terminals prune hints, optional
  details and older progress lines first while keeping actions and notices
  visible.
- The custom/abliterated trunk overlay resolver now accepts a path prefix or a
  filename/quant selector in `OVERRIDE_VARIANT` (for repos with several
  single-file quants), and `patch_config.py sha` resolves checksums from
  `SHA256SUMS.txt`, `SHA256SUMS`, or the Hugging Face LFS SHA-256 metadata
  before refusing an unverifiable override. `doctor` reports the resolved-or-
  refused checksum behavior accurately.
- PolyStrata checkouts now default to `POLY_REF=latest-release`, which resolves
  the latest stable GitHub release tag before cloning. PolyStrata's ready-made
  `strata-poly` engine assets are keyed by the engine source hash; an unpinned
  `main` checkout ahead of the release used to miss the asset and fall back to
  a slow local compile. Explicit release tags or branches are also supported
  and validated, and bootstrap logs the resolved ref, source commit and engine
  build metadata (`source=release` when the prebuilt engine was used).
  Updated cold-start estimates accordingly: paid T4 ~5–8 minutes (observed
  ~6m45s with the ready-made engine), Free-shaped ~4–6 minutes (observed
  4m13s on a macOS-hosted 2-vCPU Free T4); setup/doctor/wall-cap warnings,
  CLI/TUI messages, README, REQUIREMENTS, TIERS and `colab.env.example` now
  use these estimates, with `HEALTH_TIMEOUT=2700` kept as a generous bound
  for slow downloads.
- `colabctl setup` now explains **idle cap** (stop after this many minutes with
  no requests) and **wall cap** (maximum session duration, even while requests
  keep arriving) at the interactive prompts and in the review screen, and shows
  how to change them later with `colabctl config set IDLE_MIN=... MAX_SESSION_MIN=...`
  or by editing `colab.env`; README documents both limits together.
- `IDLE_MIN=0` is now allowed and disables the idle stop for always-available
  use; `MAX_SESSION_MIN` remains required (`>= 1`, `0` rejected). Interactive
  setup re-asks immediately for an invalid wall cap, and preflight/supervisor/
  doctor also reject a hand-edited `MAX_SESSION_MIN=0` or negative `IDLE_MIN`.
  The setup wizard prints a clear warning when idle stop is disabled: a paid
  session can keep consuming compute units while idle until the wall cap or hard
  budget stops it, and a Free-shaped profile on a metered account has no local
  CU budget gate. Status/JSON/TUI display idle stop disabled with wall-cap-only
  time left.
- Closed remaining config validation gaps in setup/config/preflight: bounds for
  contexts, RAM threshold, caps (≤ 10080 min; `IDLE_MIN <= MAX_SESSION_MIN`),
  poll/health/unreachable timers, `TUNNEL_PORT >= 1024`, safe
  `COLAB_PROJECT`/`POLY_DATA` paths, and `POLY_KV` engine allowlist;
  interactive re-prompts for invalid custom budget/soft-hard/cap values;
  long (>24 h) cap paid-cost and overlapping `POLY_PORT`/`TUNNEL_PORT` warnings.
- Port availability checks: `setup` now probes the local `TUNNEL_PORT`, shows
  free/in-use status in the review and warns with the next free port without
  auto-changing config; `doctor` reports a next-free suggestion when busy;
  `TUNNEL_PORT=auto` is rejected (fixed port required); fixed `POLY_PORT` is
  probed inside the VM before bootstrap and fails `PORT_BUSY` early (auto still
  probes 8081–8099 at Start).
- `colabctl start`/`up` now shows the current lifecycle step, a plan-specific
  cold-start estimate, and elapsed/max wait time, with an ASCII spinner on an
  interactive terminal; non-TTY output stays plain lines. `--verbose` streams
  every step with `+m:ss` timestamps (rejected together with `--json-events`).
  The engine-health wait emits an initial progress event plus ~60s elapsed
  updates, and the CLI/TUI client wait adapts to `HEALTH_TIMEOUT + 15 min`.
  The TUI Start notice also shows the typical cold-start time and engine
  timeout.
- Graceful mid-start Stop: `down`/`stop` during `STARTING` now cancels the
  active Start at the next safe checkpoint with cancellable local `colab`/SSH
  waits (child process terminated promptly, interruptible sleeps/retries), and
  runs verified teardown whenever provisioning was attempted (even if
  cancellation interrupted `colab new` before it returned). `down` notes when
  it is stopping an active Start; `status --plain` shows the current operation
  step and elapsed time, and `status --json` adds an additive `operation`
  progress object from the journal.
- Clarified cold-start vs cap interaction and enforced it: cold start counts
  toward `MAX_SESSION_MIN` and now aborts with `WALL_CAP` during bootstrap/
  health/tunnel checkpoints (forced verified teardown) instead of waiting past
  the wall cap; idle time still starts only when the supervisor activates after
  `/health`, so cold start does not consume `IDLE_MIN`. Setup/review warn when
  the wall cap is not longer than the typical cold start for the selected plan.
- Fixed the Start spinner timeout display to show the engine wait bound
  (`HEALTH_TIMEOUT`, e.g. `45:00`) instead of the thin client's hidden
  15-minute grace timeout (`1:00:00`); the actual client grace timeout is
  unchanged.
- Fixed the TUI screen rendering garbled/stair-stepped in real terminals:
  the terminal now uses cbreak input mode instead of raw mode, preserving
  `OPOST`/`ONLCR` output processing so newlines return to column 0 (input echo
  and canonical line buffering remain disabled).

### Documentation

- Refreshed public documentation after the `v3.0.0` release: removed stale
  pre-publication wording, aligned cold-start timings and lint notes, clarified
  the waived usability protocol and removed external workspace references.

## [3.0.0] - 2026-12-16

Initial public release. Version `3.0.0` is used because the terminal UI ships
in this release (a wizard-only release would have been `2.2.0`).

### Added

- **Guided setup (`colabctl setup`)** — detects host prerequisites and prints
  exact install commands without piping a remote script; offers Free, Paid T4
  and Paid L4 profiles with plain-language spend caps; shows a review screen
  (default **No**) with the exact config diff before writing; atomic config
  writer with mode-0600 backup, symlink refusal and restore; strict read-only
  offline `--dry-run`; explicit paid confirmation.
- **Terminal UI (`colabctl app`)** — stdlib-only interactive TUI with
  Start/Stop/Chat/Cost/status/auth/endpoint screens, non-blocking worker queues,
  a `TERM=dumb` line-menu fallback, untrusted terminal-output sanitization,
  bounded input/scrollback, opt-in loopback-only OSC 52 copy, and explicit
  non-TTY fallback guidance.
- **Built-in streaming chat** — direct loopback HTTP connection with proxies
  ignored and redirects rejected; incremental streaming with first-token time
  and visible-token decode speed; separate `[thinking]` display for reasoning
  content; honest reasoning-only output; cancellation on leave/Esc.
- **Desktop launchers** — `colabctl install-launcher` / `uninstall-launcher`
  for Linux `.desktop` entries and macOS `.command` launchers, plus documented
  best-effort WSL2 usage.
- **Auth pre-check and fallback** — read-only non-interactive probe
  (`colabctl auth`) that never starts OAuth; exact sign-in command, TUI
  **Retry**, and explicit foreground verification (`colabctl auth --verify`)
  for persistent `AUTH_UNKNOWN`.
- **Lifecycle safety** — single-owner detached lifecycle worker, atomic
  request/cancel queue and bounded rotating event journal, independent startup
  watchdog, supervisor heartbeat/lease/deadline state, thin CLI/watch/TUI
  clients, global Stop priority and idempotency, and verified teardown truth
  shared by `down --json` and the TUI.
- **Structured contracts** — versioned `status --json` (plus `status --plain`),
  `cost --json`, `config --json`, `auth --json`, `down --json`,
  `up --json-events`, stable error codes with plain “what happened / what it
  means / what to do” text, and whitelist-redacted offline `diagnose`.
- **Publication checks** — `tests/check_private_data.py` (tracked tree and Git
  history) and `tests/check_imports.py` (AST/import allowlist for stdlib-only
  code and no TUI/lifecycle listening-server surface).

### Changed

- Rewrote the README quick start around obtain/install → authenticate → open
  TUI/launcher → Start → Chat → Stop, with prepared/fresh-host behavior,
  launcher notes and troubleshooting.
- `status` default output remains byte-for-byte compatible; new fields and
  modes are additive.
- `down` / `stop` preserve session, ledger and billing context under
  `TEARDOWN_UNVERIFIED` until teardown is verified.
- `down --all` forces stop-all when assignment lag remains.
- Wizard-written configs enable `CLEANUP_ON_FAILURE=true`; the manual
  `colab.env.example` default stays `false`.
- Paid ledger rows are written as provisional (`settlement: pending`) and
  reconciled by later `cost`/`down`/`start` balance checks.
- `logs` and short `colab ssh` calls serialize through a private local lock and
  retry HTTP 429 / another-SSH-connected responses with bounded backoff.

### Fixed

- Remote bootstrap Python/ensurepip shim on Colab runtimes.
- Free-shaped cold start health timeout raised for the slower 2-vCPU path.
- Fresh-host SSH identity handling, bounded runtime SSH readiness retry and
  `RUNTIME_NOT_READY` reporting.
- Verified-teardown messaging and `billing_may_be_active` state consistency.
- Account-dependent compute-unit metering wording in status, cost, TUI and
  setup.
- Chat delayed response-header timeout, socket deadline handling, shutdown
  cancellation and incremental `read1` streaming.
- Post-stop ledger settlement under-recording through late-balance
  reconciliation.
- Reasoning-token display and decode-speed accounting.
- TUI sanitizer coverage for ANSI/OSC/C0/C1/CR, invalid UTF-8 and bidi
  controls.

### Verification

- Offline unittest suite, `./colabctl selftest`, `tests/check_imports.py`
  and `tests/check_private_data.py` (tree + history, 0 blocking findings).
- Live end-to-end TUI Start → Chat → verified Stop re-test on Linux and a
  macOS launcher check were performed by the maintainer; no secrets were
  logged and teardown was independently verified.

### Known limitations

- The planned multi-participant human usability study was waived by
  the project owner and was not run; no human-gate pass is claimed.
- WSL2 is documented best-effort and not release-gated.
- Native Windows is not supported; use WSL2.
