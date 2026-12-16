# Development, testing and publishing

Repository layout, offline gates, private-data checks and release publication rules. Normative contracts are in [REQUIREMENTS.md](../REQUIREMENTS.md); history is in [CHANGELOG.md](../CHANGELOG.md).

## Publishing

The repository is public and release tags are immutable. `./colabctl lint`
scans **git-tracked** files (falling back to a walk outside a repo) for tokens,
UUID-shaped setup keys, RFC1918 and CGNAT addresses, `/home/` and `/Users/`
paths, and compute-unit balances. Site-specific exceptions go in `lint.allow`,
which is gitignored so personal strings never ship.

> **Known lint false positives:** on the current release tree `./colabctl lint` exits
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

## File map

```
colabctl               entry point (Python, stdlib only)
tui.py                 terminal UI (stdlib only)
setup_wizard.py        setup/auth/guided config logic
README.md              project overview and quick start
REQUIREMENTS.md        host, CLI, account tiers, contracts, distribution
MODELS.md              setup model list, Free-shaped options, switching
TIERS.md               model / GPU / speed / cost matrix
CHANGELOG.md           release notes and version history
docs/INSTALL.md        installation, Colab CLI, release archive, launchers, WSL2
docs/OPERATIONS.md     runtime/TUI/config/cost/troubleshooting reference
docs/DEVELOPMENT.md    tests, gates, publishing and this file map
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
