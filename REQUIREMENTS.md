# Requirements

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
before running `colabctl up`. The harness runs non-interactively and cannot
complete an OAuth flow. `colab update` can move you past the tested version;
re-run `colabctl doctor` and `colabctl selftest` after updating.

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
step. Colab's own quotas and terms apply, and GPU availability is not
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
| Compute units | not applicable | metered | metered |

`colabctl` handles the tier automatically: it requests `--high-mem`, and if that
is rejected it retries without it and then chooses a profile from the RAM the VM
actually reports.

> The Pro figures are from one Pro account (50 GiB RAM, 236 GB disk, 8 vCPU);
> the free figures were measured on a free-tier T4 (12 GB RAM, 113 GB disk,
> 2 vCPU). Treat them as typical, not contractual.

## 5. Model footprints

Two independent limits: **VRAM** decides how much of the model stays resident,
and **host RAM** decides whether it loads at all. A tier below its RAM floor does
not start, whatever the VRAM says.

The full selection matrix — every tier, its residency, expected speed, the GPU
ladder, the cost of CPU offloading and the compute-unit figures — is in
**[TIERS.md](TIERS.md)**. Summary:

| Family | Smallest useful tier | Download | RAM floor | Paid tier required? |
|---|---|---:|---:|:--:|
| `qwen4` | `UD-IQ2_XS` | 24.5 GB | 16 GB | **yes** — 11.52 GiB PLE table |
| `qwen4-gsq` | `IQ2_S` | 35.1 GB | 16 GB | yes |
| `inkling` | `UD-Q2_K_XL` | 9.7 GB | ~13 GB | no — **measured on a free T4** |
| `tiel` | `UD-IQ3_XXS` | 14 GB | ~18 GB | yes |
| `qwen36` | `UD-IQ2_XS` | 13 GB | ~17 GB | yes |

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

- **Cold start is roughly five minutes** on Pro, ~8 minutes on the free
  2-vCPU shape. The VM is ephemeral; weights re-download each session. Caching
  on Drive is slower than re-downloading.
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
