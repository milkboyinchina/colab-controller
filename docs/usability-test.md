# Usability test script and observation sheet

This document is the runnable protocol for the medium-low technical usability
gate. It contains the participant script, consent note, moderator
instructions, timing/assistance rules, raw billing-verification steps and
per-platform result tables. Store completed raw observations and billing
outputs **outside the published repository**; redact personal identifiers,
account details and raw balances before sharing summaries.

> **Execution status:** the multi-participant human usability test was
> **waived by the project owner on 2026-12-16** and was not run; this protocol
> and template are retained for a future study. No participant rows are
> recorded and no human-gate pass is claimed. Release `v3.0.0` followed the
> maintainer's live operator pilot (Linux TUI Start → Chat → verified Stop) and
> macOS launcher check; see `CHANGELOG.md` for the release summary.

## 1. Persona and preconditions

### Participant persona

A **medium-low technical participant** is comfortable opening a terminal,
copying/pasting documented commands, following numbered prompts and completing
a browser sign-in, but is **not** a developer or sysadmin. They are not given
pre-test walkthroughs or configuration hints.

### Fresh-machine / fresh-account preconditions

Record whether each precondition is true before starting the timer:

- [ ] Fresh Linux desktop or macOS user account (WSL2 is best-effort, not
      release-gated); terminal and web browser available.
- [ ] No existing `colab-controller` checkout/archive in the account.
- [ ] No existing `colab.env`, `state/`, `telemetry/`, `clients-out/`, ledger
      files, or `~/.ssh/colabctl_ed25519` key.
- [ ] No prior Colab CLI install or cached Colab auth/session state.
- [ ] Internet access to the public repository, Colab/PyPI/astral, and the
      Google sign-in page as needed.
- [ ] Google account with Colab access. Prefer the free path; paid T4/L4 trials
      use an owner-approved account and approved live-test allowance.
- [ ] Participant receives only the public README/install entry point and the
      product UI/prompts.

Do not record credentials, OAuth tokens, account identifiers, raw balances or
other personal data in published notes.

## 2. Consent note (read aloud or show to participant)

> Thank you for helping test this setup flow. The session should take about
> 15–25 minutes: a short consent/setup check, the timed task, and a few
> questions afterward.
>
> We will observe how you use the documented instructions and terminal UI and
> record elapsed time, where you get stuck, and whether you need help. We do
> not collect your Google password, OAuth tokens, or model prompts. If a live
> Colab session is started, it may use a small amount of Colab compute within
> the approved test allowance; we verify teardown afterward. You may stop or
> withdraw at any time. If you stop early while a session is running, tell the
> moderator so the session can be stopped and verified.
>
> May we observe your screen/terminal and record redacted notes for this test?

Record consent: [ ] Yes  [ ] No (if No, do not run the live task).

## 3. Moderator script and flow

### Before the timer

1. Confirm consent and fresh-machine/account preconditions above.
2. Confirm the approved live-test allowance/account arrangement; prefer Free
   where valid. Never authorize a live run without explicit owner approval.
3. Have the participant open the public repository instructions/entry point.
4. Have the external observation sheet ready. Start screen/terminal
   observation only after consent.
5. Run the pre-test raw billing check if a prior session could exist (record
   outputs in the external report; redact before sharing).

### Timed 15-minute task start

Start the timer when the participant begins the first documented action after
receiving the README/install entry point. Consent, orientation and pre-test
checks are not timed.

Expected flow:

1. **Install** from the public repository using the documented one-command
   clone/archive path and printed prerequisite commands (no `curl | sh`).
2. **Authenticate** through the pre-Start check. If already authenticated,
   continue; otherwise follow the exact sign-in command in a separate
   terminal/browser, return and select **Retry**. If the probe still reports
   `AUTH_UNKNOWN`, use the explicit user-triggered foreground verification
   fallback. Start must remain disabled until auth is verified.
3. **Open the terminal UI** with `colabctl app` or the installed launcher
   (`./colabctl install-launcher`; Linux `.desktop` / macOS `.command`; WSL2
   runs `colabctl app` directly, best-effort). On macOS record any Gatekeeper
   prompt handling from the README's unsigned-download instructions.
4. **Start** the session, review/confirm spend if paid (explicit confirmation;
   no silent `--yes`), and observe plain progress.
5. **Send one message** in the TUI chat and observe the response/speed.
6. **Read cost and time-left** (local-threshold wording; Free-shaped profiles
   report account-dependent CU metering — verify with `colab usage`; paid
   accounts can meter even a standard T4; unknown/unavailable time-left is
   labeled honestly).
7. **Stop** and observe verified teardown. “Stopped, no billing” may appear
   only after zero active assignments and no listed session. A failed or
   unverified stop must show `TEARDOWN_UNVERIFIED`, not a false confirmation.

Also observe (as separate comprehension checks, outside the timed gate if
needed):

- Quit/terminal-close warning: the session keeps running and may keep billing;
  deliberate quit requires confirmation with keep-running default and an
  explicit verified Stop option.
- Setup `--dry-run` review: participant can explain profile/GPU, budget,
  idle/wall caps, changed config keys and files created/changed before
  applying, and knows default is No.

### Timer stop and safety handoff

Stop the timer the moment verified teardown completes and the participant
indicates they are done. Do not stop the timer merely because the UI closed or
a stop command was typed.

If the participant cannot complete Stop, or a session is still active when the
task ends, the moderator must stop it safely and verify teardown so no VM is
left billing. Record this as a failure/assistance event and as a billing leak
when a live assignment/session remained after the participant attempted Stop.

### Post-test questions

- What did you expect **Stop** to mean? Did the message make it clear when
  billing stopped?
- What did you understand about closing the terminal/UI while a session is
  running?
- What did you understand from the costs/time-left display? Did anything look
  like a guaranteed cap or a free allowance?
- If auth failed or showed unknown, what would you do next?
- What was the biggest point of confusion or slowest step?

## 4. Timing and assistance rules

### Timing

- **Start:** first documented action after receiving the README/entry point.
- **Stop:** verified teardown complete with no billing and participant done.

### Assistance

- **Unaided** means only the README, exact printed commands, prompts/UI labels
  and browser sign-in are used; the moderator does not type commands, explain
  errors, point to files/flags/env keys, edit config, or interpret output.
- Any hint/intervention beyond consent or test logistics counts as one
  **assistance event** and disqualifies that trial from the unaided pass count.
  The trial continues as an assisted observation and the confusion point is
  recorded.
- **Pass gate:** 2 of 3 medium-low technical participants complete the flow
  **unaided in ≤15 minutes** with **0 billing leaks**. Independent Linux
  **and** macOS success is required; WSL2 is best-effort.

## 5. Observation sheet

Copy this sheet per participant. Use only a non-identifying participant ID
(for example `P1`) and redact account details.

### Session metadata

| Field | Value |
|---|---|
| Participant ID | `[P#]` |
| Date/time | `[YYYY-MM-DD HH:MM]` |
| Platform | Linux / macOS / WSL2 (version `[value]`) |
| Fresh-machine preconditions met? | Yes / No (`[missing items]`) |
| Consent recorded? | Yes / No |
| Live allowance / account mode | Free / Paid T4 / Paid L4 |
| Timer start | `[epoch or ISO time]` |
| Timer stop | `[epoch or ISO time]` |
| Elapsed time | `[mm:ss]` |

### Step-by-step results

| Step | Completed unaided? | Time/notes | Failure or confusion point |
|---|---|---|---|
| Install from public repo | `[Y/N]` | `[notes]` | `[notes]` |
| Pre-Start auth check + Retry/foreground fallback | `[Y/N]` | `[auth path]` | `[notes]` |
| Open terminal UI (`app`/launcher; launcher install/uninstall if used) | `[Y/N]` | `[notes]` | `[notes]` |
| Review/confirm spend and Start | `[Y/N]` | `[notes]` | `[notes]` |
| Send one chat message | `[Y/N]` | `[first token/speed if shown]` | `[notes]` |
| Read cost and time-left | `[Y/N]` | `[labels understood?]` | `[notes]` |
| Stop and verified teardown | `[Y/N]` | `[message shown]` | `[notes]` |
| Quit/terminal-close warning comprehension | `[Y/N]` | `[notes]` | `[notes]` |
| Deliberate shutdown confirmation comprehension | `[Y/N]` | `[notes]` | `[notes]` |
| Setup `--dry-run` review comprehension (separate check) | `[Y/N]` | `[notes]` | `[notes]` |

### Assistance log

| # | Minute | Step | What moderator did | Counts against unaided? |
|---:|---:|---|---|---|
| 1 | `[mm:ss]` | `[step]` | `[hint/command/config/interpretation]` | Yes |

Total assistance events: `[count]`
Unaided trial? Yes / No

### Raw billing verification (external report only)

Record raw command outputs below in the external report; do not paste secrets,
account identifiers or raw balances into the published repo.

| Check | Pre-test | Post-test |
|---|---|---|
| `colab usage` active assignments | `[PRE_ACTIVE_ASSIGNMENTS]` | `[POST_ACTIVE_ASSIGNMENTS]` |
| `colab sessions` result | `[PRE_SESSIONS]` | `[POST_SESSIONS]` |
| `colabctl down --json` verified | n/a | `[true/false]` |
| Balance before/after (external, redacted) | `[BALANCE_BEFORE]` | `[BALANCE_AFTER]` |
| Balance delta (external) | n/a | `[BALANCE_DELTA]` |

Billing leak definition: any live assignment or listed session remaining after
the participant's Stop attempt, or any false “stopped/billing stopped” claim.
Record leak: Yes / No (`[details]`)

### Outcome

| Field | Value |
|---|---|
| Unaided in ≤15 min? | Yes / No |
| Billing leak? | Yes / No |
| Pass/Fail | Pass / Fail |
| Top blocker(s) | `[notes]` |
| Repair candidate | `[notes]` |

## 6. Raw billing-verification procedure

Run these from the `colab-controller/` checkout after the participant's Stop
attempt, without changing the raw output before saving it to the external
report:

```sh
colab usage
colab sessions
./colabctl cost --json
```

Record in the observation sheet (external):

1. Whether `colab usage` reports zero active assignments.
2. Whether `colab sessions` reports no sessions listed (including orphaned
   `[?]` assignments).
3. Whether `./colabctl down --json` has `verified` true, and the
   `stop_requested`, `assignment_count`, `remaining_sessions` and `error`
   fields.
4. The balance delta from before/after raw outputs, stored only in the
   external report; do not commit raw balances or account values.
5. Any non-zero/unverified teardown and the preserved `TEARDOWN_UNVERIFIED`
   state marker.

If the participant did not complete Stop or teardown is unverified, the
moderator must perform a safe verified cleanup (`./colabctl down --all` if other
sessions exist, then re-run `./colabctl down --json` and the raw checks) and
record the failure and any billing leak.

## 7. Per-platform result table

Complete one row per participant. Keep raw logs in the external report.

| Participant | Platform | Consent | Fresh preconditions | Unaided? | Elapsed | Assistance events | Auth path | Billing leak? | `down --json` verified? | Result | Notes |
|---|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| `[P1]` | Linux `[version]` | Yes/No | Yes/No | Yes/No | `[mm:ss]` | `[count]` | `[path]` | Yes/No | Yes/No | Pass/Fail | `[notes]` |
| `[P2]` | macOS `[version]` | Yes/No | Yes/No | Yes/No | `[mm:ss]` | `[count]` | `[path]` | Yes/No | Yes/No | Pass/Fail | `[notes]` |
| `[P3]` | Linux/macOS/WSL2 | Yes/No | Yes/No | Yes/No | `[mm:ss]` | `[count]` | `[path]` | Yes/No | Yes/No | Pass/Fail | `[notes]` |

### Gate summary

| Gate | Requirement | Result |
|---|---|---|
| Unaided success rate | At least 2 of 3 participants unaided in ≤15 minutes | `[PASS/FAIL]` |
| Billing safety | 0 billing leaks, all teardowns verified | `[PASS/FAIL]` |
| Platform gate | Independent Linux success and independent macOS success; WSL2 best-effort recorded if available | `[PASS/FAIL]` |
| Live allowance | Total live spend within the approved live-test allowance and verified | `[PASS/FAIL]` |

## 8. Failure and retest log

| Date | Participant/Platform | Failure point | Fix made | Retest result |
|---|---|---|---|---|
| `[YYYY-MM-DD]` | `[P#]` / `[platform]` | `[notes]` | `[commit or change]` | `[Pass/Fail]` |
