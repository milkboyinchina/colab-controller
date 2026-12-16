# Model list

This is the setup-focused list of models `colabctl setup` offers and that the
harness validates through `KNOWN_MODELS`. The TUI Settings model picker
(`7 Settings` → `2 Model / overlay`) mirrors every family/tier below with size
and status notes; it also offers the uncensored/abliterated overlay catalog
from this page (`u`), a custom Hugging Face GGUF overlay entry (`c`), and a
clear-overlay action (`0`). For measured throughput, residency, offloading and
the GPU ladder, see **[TIERS.md](TIERS.md)**; for setup and operations, see
**[README.md](README.md)**. For using your own fine-tune, quantization, an
uncurated Hugging Face model or another model, see
[Using your own model of choice](#using-your-own-model-of-choice).

> **No measurement guarantee / upstream changes:** nothing in this repository is
> a guarantee or commitment. Download sizes, fit estimates, speeds, residency,
> context limits, VRAM/RAM needs, CU costs and budget hours, GPU power caps and
> clocks, VM specs (RAM, VRAM, vCPU, disk, GPU model/allocation/availability),
> Free-shaped metering, cold-start times and model/engine behavior are
> point-in-time observations. Upstream providers — **Google Colab**,
> **PolyStrata**, Hugging Face, and model authors/quantizers — can change
> pricing/CU rates, quotas, GPU allocation or power limits, VM specifications,
> Free-tier rules, CLI/API behavior, engine/model support, releases, download
> URLs, file contents/checksums, model names, quantizations and licences at any
> time without notice. Verify current Colab pricing/terms and model licences
> before starting a paid session; results and costs may differ, and a model may
> fail to fit or change behavior.

Status markers:

- **measured** — run on a Colab T4 or L4 in Dec 2026.
- **upstream-estimated** — fits by PolyStrata's `terminal/setup.py` memory
  model on the 15 GiB T4 / 12 GB RAM Free-shaped profile, but not measured here.
- **unmeasured** — offered in the setup menu with a warning; verify fit/speed
  on the VM before relying on it.

## Free-shaped profile (12 GB T4)

Free-shaped requests the 12 GB T4 shape (~12.7 GiB RAM, 15 GiB VRAM, 2 vCPU)
and does not use a paid High-RAM shape. CU metering still depends on the
signed-in Colab account.

> **Terms of Service warning:** Google restricts SSH/remote-control and
> non-notebook use on free-of-charge runtimes without a positive compute-unit
> balance and may terminate them without warning. Run a Free-shaped profile
> only on a paid plan with a positive CU balance or after confirming your use
> fits Google's current terms — see
> [README.md](README.md#terms-of-service-note).

| Model (family / tier) | Default context | Download | Fit / notes | Status |
|---|---:|---:|---|---|
| **`inkling / UD-Q2_K_XL`** (default) | 32K | 9.7 GB | 100% resident on free T4; 24.6 tok/s measured; 1.14 GiB `RssAnon` | **measured** |
| `inkling / IQ3_S` | 32K | 12.0 GB | 3.5-bit GSQ-RCO; upstream says it fits 12/16 GB cards whole (~12.4 GiB VRAM incl. beside-expert budget) | upstream-estimated; unmeasured on free T4 |
| `lfm25 / UD-Q3_K_XL` | 32K | 10.9 GB | LFM2.5-24B-A2B; fits 15 GiB T4 whole by upstream estimate (~13.4 GiB VRAM incl. 3.9 GiB beside experts); LFM Open License v1.0 limits commercial use to companies under $10M/year revenue | upstream-estimated; unmeasured on free T4 |

Free-shaped setup always uses **T4** and rejects `qwen4` (it needs a 16–20+ GB
RAM floor because of its 11.52 GiB PLE table). New or unmeasured model choices
show a review warning; the default remains the measured `inkling/UD-Q2_K_XL`.

**TUI Settings model picker (Free-shaped and paid):** `7 Settings` → `2 Model
/ overlay` lists every curated family/tier for both plans and allows a model
larger than the GPU card (VRAM) as long as the estimated weights + KV cache +
overhead fit combined GPU VRAM + VM RAM (Free-shaped ~27 GB). Such choices are
marked `[>VRAM risk]` and warned that streaming from system RAM may be slower
and unstable or cause a VM OOM; choices whose minimum memory (~1K context)
exceeds combined memory are marked `[does not fit]` and rejected. If a VM
does OOM (engine killed, `/health` timeout, SSH unresponsive, or
`colabctl logs` OOM markers), stop/verify billing with `colabctl down` (or
`down --all` if teardown is unverified), then after stopping lower Context or
choose a smaller model/quantization and start a fresh VM. `colabctl logs`
prints these recovery steps automatically when it sees OOM markers. See also
README Troubleshooting.

No supported PolyStrata free-tier fit is smaller than `inkling/UD-Q2_K_XL`
(9.7 GB). Close candidates not offered:

- `qwen36 / UD-Q2_K_XL` (12.6 GB) leaves only ~0.74 GiB VRAM headroom on a
  15 GiB T4.
- `gemma4 / UD-Q2_K_XL` (11.0 GB) needs a different KV format upstream
  (`int8`/`int8k`); the harness currently sends `POLY_KV=q8_0`.
- `clover / APEX-I-NANOPLUS` and `groot / Q4_K_M` are not in upstream's
  `q8_0` KV list and have tight VRAM margins.
- `tiel / UD-IQ3_XXS` and `inkling / UD-Q3_K_XL` need ~15 GiB VRAM with
  almost no headroom.
- `mellum` (Q4_K_M ~8.1 GB) has no family in PolyStrata's registry; engine
  support is unverified.

## Paid GPU choices

| GPU | Approx. cost | Budget examples | Default model |
|---|---|---|---|
| **T4** | ~2.17 CU/hr | 10 CU ≈ 4.6 h; 40 CU ≈ 18.4 h | `qwen4 / UD-Q2_K_XL @ 64K` |
| **L4** | ~2.72 CU/hr | 10 CU ≈ 3.7 h; 40 CU ≈ 14.7 h | `qwen4 / UD-Q3_K_XL @ 128K` |

Only T4 and L4 are offered in the setup GPU menu; `G4`, `H100` and `A100`
remain manual `colab.env` settings until their rates and availability are
verified. Costs are conservative estimates; local CU budgets are stop
thresholds, not guaranteed Colab caps.

## Paid model catalog

The paid setup menu lists every family/tier below. `Setup` notes whether the
entry is also offered on the Free-shaped profile.

### `qwen4` — Qwen4-35B-A3B (paid; High-RAM)

| Tier | Default context (T4 / L4) | Download | Setup | Notes / status |
|---|---|---:|---|---|
| **`UD-Q2_K_XL`** (default T4) | 64K / 64K | 27.7 GB | Paid | RAM floor ~20 GB; 88.8–90% resident T4; 54–71 tok/s; **measured** |
| `UD-IQ2_XS` | 128K / 128K | 24.5 GB | Paid | RAM floor ~16 GB; 100% resident T4; 69–90 tok/s; **measured** |
| **`UD-Q3_K_XL`** (default L4) | 64K / 128K | 30.9 GB | Paid | RAM floor ~24 GB; 72.6% resident T4, 100% L4; 53–68 tok/s; **measured** |
| `UD-IQ4_XS` | 64K / 64K | 32.0 GB | Paid | RAM floor ~24 GB; 68.9% resident T4; 63–77 tok/s; **measured** |
| `UD-Q4_K_XL` | 64K / 64K | 36.2 GB | Paid | RAM floor ~32 GB; 55.2% resident T4; 43–58 tok/s; **measured** |
| `UD-Q6_K_XL` | 64K / 64K | 52.2 GB | Paid | Near-lossless Q6 experts + Q8 PLE; unmeasured here |
| `UD-Q8_K_XL` | 32K / 32K | 62.3 GB | Paid | Largest; may exceed Pro RAM/VRAM; unmeasured here |

### `qwen4-gsq` — Qwen4 GSQ-RCO builds (paid; High-RAM)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| `IQ2_S` | 64K | 35.1 GB incl. table | Paid | RAM floor ~16 GB; ISTA published scores; unmeasured here |
| `Q2_K_XL` | 64K | 36.2 GB incl. table | Paid | RAM floor ~20 GB; ISTA published scores; unmeasured here |
| `IQ3_XXS` | 64K | 37.3 GB incl. table | Paid | RAM floor ~24 GB; ISTA published score 100.2%; unmeasured here |
| `IQ3_S` | 64K | 38.4 GB incl. table | Paid | RAM floor ~32 GB; ISTA published scores; unmeasured here |

### `tiel` — Tiel Coder 35B-A3B (paid)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| `UD-IQ3_XXS` | 64K | 14 GB | Paid | RAM floor ~18 GB; 100% resident T4; 41–59 tok/s; **measured** |
| `UD-Q3_K_XL` | 64K | ~17.2 GB | Paid | Larger tiel tier; unmeasured here |
| `UD-Q4_K_XL` | 64K | ~22.7 GB | Paid | Largest tiel tier; unmeasured here |

### `qwen36` — Qwen3.6-35B-A3B (paid)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| `UD-IQ2_XS` | 64K | ~13 GB | Paid | RAM floor ~17 GB beside an 8 GB card; mature 35B-A3B fallback; unmeasured here |
| `UD-Q2_K_XL` | 64K | ~12.6 GB | Paid | Smaller qwen36 tier; tight on free T4; unmeasured here |
| `UD-Q3_K_XL` | 64K | ~17 GB | Paid | Mid qwen36 tier; unmeasured here |
| `UD-Q4_K_XL` | 64K | ~23 GB | Paid | Larger qwen36 tier; unmeasured here |

### `inkling` — Inkling 2 Mini (Free + Paid)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| **`UD-Q2_K_XL`** (default Free + T4 paid) | 32K | 9.7 GB | **Free + Paid** | 100% resident T4; 24.6 tok/s measured on free T4; **measured** |
| `IQ3_S` | 32K | 12.0 GB | **Free + Paid** | 3.5-bit GSQ-RCO; fits 12/16 GB cards whole per upstream; unmeasured on free T4 |
| `UD-Q3_K_XL` | 32K | 14.2 GB | Paid | Fits T4 but ~15 GiB VRAM with almost no headroom; unmeasured here |
| `UD-Q4_K_XL` | 32K | 18.2 GB | Paid | Fits T4 borderline VRAM; unmeasured here |

### `lfm25` — LFM2.5-24B-A2B (Free + Paid)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| `UD-Q4_K_XL` | 32K | 14.9 GB | Paid | RAM ~20 GB beside 8 GB card; unmeasured here |
| `UD-Q3_K_XL` | 32K | 10.9 GB | **Free + Paid** | Least RAM; fits 15 GiB T4 whole by upstream estimate; unmeasured on free T4 |
| `QAD-Q4_0` | 32K | 13.6 GB | Paid | Liquid AI 4-bit file; unmeasured here |
| `UD-Q6_K_XL` | 32K | 21.9 GB | Paid | 6-bit experts; unmeasured here |
| `Q8_0` | 32K | 25.5 GB | Paid | 8-bit throughout; unmeasured here |

LFM Open License v1.0 limits commercial use to companies under $10M/year
revenue. LFM2.5 has no draft block and no image encoder.

### `gemma4` — Gemma 4 26B-A4B (paid)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| `UD-Q4_K_XL` | 64K | ~16 GB | Paid | 4B active; unverified/unmeasured here. Upstream Gemma 4 KV support is `int8`/`int8k`, not the harness default `q8_0`; verify before use |

### `ornith` — Ornith 1.5 35B-A3B (paid)

| Tier | Default context | Download | Setup | Notes / status |
|---|---:|---:|---|---|
| `APEX-I-COMPACT` | 64K | 17.4 GB | Paid | 3-/4-bit experts; unmeasured here |
| `APEX-I-MINI` | 64K | 14.4 GB | Paid | Least RAM; tight on free T4; unmeasured here |
| `APEX-I-QUALITY` | 64K | 23.7 GB | Paid | 4–6-bit experts; unmeasured here |

> Tier availability in this repository is controlled by `KNOWN_MODELS` in
> `colabctl` and `setup_wizard.py` (mirrored in the TUI Settings model picker).
> Upstream PolyStrata adds or renames sizes
> faster than this list; run `./colabctl models` or
> `./colabctl models <family>` for the live harness list, and check the
> upstream `docs/models/*.md` pages for model-specific licences and limits.
> Check each model's licence before commercial use.

## Uncensored / abliterated models

`colabctl setup` only lists the upstream/measured families in `KNOWN_MODELS`.
Uncensored and abliterated community fine-tunes are **not** measured in this
repository, but compatible ones can be used through the existing **custom /
abliterated trunk overlay**. The TUI Settings screen exposes this curated list
below (`7 Settings` → `2 Model / overlay` → `u Uncensored / abliterated
catalog`, or `c` for any custom `owner/repo [variant] [sha256]`); the setup
wizard still only lists `KNOWN_MODELS`.

1. Configure the closest compatible base family/tier with setup (PolyStrata
   downloads the matching engine, tokenizer, shared table/PLE and run config),
   or choose the base/model in TUI Settings first; catalog entries select the
   matching base automatically (free-plan entries use their free-compatible
   base).
2. Set the overlay either with TUI Settings (`7` → `2` → `u` catalog or `c`
   Custom HF GGUF overlay; `0` clears it; review/apply writes via
   `colabctl config apply --json`) or by editing `colab.env` directly:
   `OVERRIDE_*` keys are deliberately not in `config set`'s allowlist (the TUI
   apply path accepts only validated non-secret overlay keys):

   ```ini
   OVERRIDE_HF_REPO=owner/repo
   OVERRIDE_VARIANT=quant-or-subdirectory
   OVERRIDE_SHA256=
   OVERRIDE_ALLOW_UNVERIFIED=false
   KEEP_ORIGINAL=true
   ```

3. Start as usual. `bootstrap.sh` downloads shard 1 (the first `-00001-of-*`
   shard, or the single `.gguf` for single-file families), verifies its
   SHA-256, keeps the official file as `*.gguf.official`, and swaps the override
   in before the engine starts.

How the overlay behaves:

- **Same architecture as the base family:** `qwen4exp` for `qwen4` /
  `qwen4-gsq`, `qwen35moe` for `qwen36` / `ornith`, `inkling2_loop` for
  `inkling`, `lfm2moe` for `lfm25`, `gemma4` for `gemma4`.
- **Shard 1 only for split models:** `qwen4` and `qwen4-gsq` keep the base
  model's shard 2 (the shared PLE / n-gram table); single-file families replace
  the whole model file. Single-file all-in-one Qwen4 repos do not work with the
  2-shard overlay.
- **`OVERRIDE_VARIANT`** is either a directory/path prefix
  (`unsloth/UD-Q2_K_XL`) or a filename/quant selector
  (`Q4_K_M`, `IQ2_S`, `APEX-I-Mini-v2D-lite`); use whichever narrows the
  repository to one shard. If several files still match, resolution fails
  safely.
- **Checksum:** with `OVERRIDE_SHA256=` empty, bootstrap checks
  `SHA256SUMS.txt`, then `SHA256SUMS`, then the file's Hugging Face LFS SHA-256
  metadata. If no checksum can be resolved the override is refused unless you
  set `OVERRIDE_SHA256=<sha256>` or explicitly accept the risk with
  `OVERRIDE_ALLOW_UNVERIFIED=true`.
- **Compatibility is not measured on Colab here.** Fine-tunes can change
  quality, output behavior, draft/MTP support, licence terms and sometimes
  context limits; check the model card, review the licence before use, and keep
  normal caps/budgets/teardown. Uncensored/abliterated models intentionally
  answer without the base model's refusals.

### Compatible uncensored / abliterated fine-tunes

Sizes are the override file (shard 1 for split models) and fit assumes the base
family's RAM floor and GPU class from the tables above.

#### `qwen4` / `qwen4-gsq` — Qwen4-35B-A3B (paid High-RAM T4/L4)

| Repository | Quant(s) / override file | Fit / notes |
|---|---|---|
| **`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF`** | `IQ2_S` / `IQ3_XXS` / `IQ3_S` shard 1 (13.4 / 15.5 / 16.6 GB); `OVERRIDE_VARIANT=IQ2_S` | Matches `qwen4-gsq` file names/layout; PolyStrata community censorbench/QA benchmark ran this abliterated IQ2_S. Base `qwen4-gsq / IQ2_S` (RAM floor ~16 GB, 35.1 GB with shared table); paid T4/L4. |
| **`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`** | Unsloth Dynamic `UD-Q2_K_XL`, `UD-Q4_K_XL`, etc. under `unsloth/`; `OVERRIDE_VARIANT=unsloth/UD-Q2_K_XL` | Base `qwen4 / UD-Q2_K_XL` (RAM floor ~20 GB). The base PLE table shard is kept; unmeasured on Colab. |
| `SC117/Qwen4-35B-A3B-abliterated-Strata` | `.strata` files | **Not** a GGUF overlay (different format); use the GSQ-RCO repo above for setup. |

#### `inkling` — Inkling 2 Mini (Free-shaped T4 or paid)

| Repository | Quant(s) / override file | Fit / notes |
|---|---|---|
| **`SC117/Inkling-2-Mini-abliterated-FIT-GGUF`** | `FIT-BALANCED-9G-IQ2_XXS` (9.8 GB), `FIT-QUALITY-11G-IQ3_XXS` (11.5 GB), `FIT-REFERENCE-13G-IQ3_S` (13.7 GB); `OVERRIDE_VARIANT=FIT-BALANCED-9G-IQ2_XXS` | Closest size to the measured Free-shaped `inkling / UD-Q2_K_XL` (9.7 GB); Free T4 candidate, unmeasured. Larger files on paid T4. |
| **`jimbothigpen/Inkling-2-Mini-Caveling-Abliterated-GSQ-RCO-GGUF`** | `IQ2_S` 9.3 GB, `Q2_K_XL` 10.1 GB, `IQ3_XXS` 10.9 GB, `IQ3_S` 11.6 GB (attention Q8_0); `OVERRIDE_VARIANT=Q2_K_XL` | GSQ-RCO abliterated variants; `Q2_K_XL`/`IQ2_S` are Free T4 candidates (unmeasured). |
| **`huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF`** | `unsloth/Inkling-2-Mini-UD-Q2_K_XL.gguf` (9.1 GB); `OVERRIDE_VARIANT=UD-Q2_K_XL` | Same quant family/name as the base free default; replacement file is slightly smaller. Also has GSQ-RCO IQ2_S/IQ3_XXS/IQ3_S. |
| `orcarouter/Inkling-2-Mini-abliterated-GGUF` | `Mix-12G` (11.6 GB), `Mix-16G` (15.7 GB); `OVERRIDE_VARIANT=Mix-12G` | PolyStrata community benchmark ran Mix-12G whole on a 16 GB card; Free T4 unmeasured. |

#### `lfm25` — LFM2.5-24B-A2B (Free-shaped T4 upstream-estimated or paid)

| Repository | Quant(s) / override file | Fit / notes |
|---|---|---|
| **`AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF`** | `Uncensored-AD-IQ3_M` (12.1 GB), `AD-IQ4_XS` (14.5 GB), `AD-Q4_K_M` (15.4 GB), etc.; `OVERRIDE_VARIANT=Q4_K_M` | The `AD-Q4_K_M` file is the one measured on PolyStrata (RX 7900 XT, 131K); base `lfm25 / UD-Q4_K_XL` for paid T4. Free T4 fit unmeasured. |
| `OS-Software/LFM2.5-24B-A2B-Uncensored-Heretic-GGUF` | `Heretic-QAD-Q2_K_L` (9.5 GB), `QAD-Q4_0` (13.6 GB), `Q4_K_M` (14.5 GB); `OVERRIDE_VARIANT=QAD-Q2_K_L` | `QAD-Q2_K_L` is smaller than the free-shaped base `UD-Q3_K_XL` (10.9 GB); unmeasured Free T4 candidate. Base `lfm25 / UD-Q3_K_XL` (Free) or `QAD-Q4_0` / `UD-Q4_K_XL` (paid). |
| `mradermacher/LFM2.5-24B-A2B-uncensored-GGUF` | `Q3_K_S` 10.4 GB, `Q3_K_M` 11.5 GB, `Q4_K_M` 14.5 GB; `OVERRIDE_VARIANT=Q3_K_M` | Additional uncensored quant family; unmeasured. |

LFM Open License v1.0 applies to the base weights and may impose commercial-use
limits; check the fine-tune's model card too. LFM2.5 has no MTP draft block and
no image encoder.

#### `qwen36` — Qwen3.6-35B-A3B (paid)

| Repository | Quant(s) / override file | Fit / notes |
|---|---|---|
| **`HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`** | `IQ2_M` (11.7 GB), `Q2_K_P` (15.0 GB), `Q3_K_P` (19.0 GB), `Q4_K_M` (21.2 GB); `OVERRIDE_VARIANT=IQ2_M` | Mentioned in PolyStrata's FAQ/fine-tune notes; base `qwen36 / UD-Q2_K_XL` (RAM floor ~17 GB beside an 8 GB card; paid T4). |
| **`llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF`** | `Native-MTP-Preserved-Q3_K_M` (17.3 GB), `Q4_K_M` (21.8 GB), etc.; `OVERRIDE_VARIANT=Q4_K_M` | Heretic uncensored conversion with native MTP preserved; unmeasured on Colab. |
| `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF` | `Q2_K` 13.2 GB, `Q3_K` 17.2 GB, `Q4_K` 21.7 GB; `OVERRIDE_VARIANT=Q2_K` | Abliterated with MTP; unmeasured on Colab. |
| `SC117/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-APEX-GGUF` | `APEX-I-MINI` 14.3 GB, `Compact` 17.0 GB, `Quality` 23.5 GB; `OVERRIDE_VARIANT=APEX-I-MINI` | APEX quant variants with native MTP; unmeasured on Colab. |

#### `ornith` — Ornith 1.5 35B-A3B (paid)

| Repository | Quant(s) / override file | Fit / notes |
|---|---|---|
| **`gbuzhf/Ornith-1.5-35B-A3B-Abliterated-MTP-UD-APEX-GGUF`** | `MTPv2-APEX-I-Mini` (14.4 GB), `MTPv2-APEX-I-Compact` (17.6 GB), `MTPv2-UD-IQ4_XS` (18.7 GB), etc.; `OVERRIDE_VARIANT=MTPv2-APEX-I-Mini` | MTP-preserving abliterated files matching the base `ornith / APEX-I-MINI` (14.4 GB) or `APEX-I-COMPACT` sizes; paid T4. |
| `PocketAiHub/Ornith-1.5-35B-A3B-Abliterated-GGUF` | `Q4_K_M` (21.2 GB), `Q8_0` (36.9 GB); `OVERRIDE_VARIANT=Q4_K_M` | Base `ornith / APEX-I-COMPACT` or a larger base; draft/MTP support unverified. |
| `mradermacher/Ornith-1.5-35B-A3B-abliterated-GGUF` | `Q2_K` 12.9 GB, `Q4_K_M` 21.2 GB, etc.; `OVERRIDE_VARIANT=Q4_K_M` | Additional abliterated quant family; unmeasured on Colab. |

#### `gemma4` — Gemma 4 26B-A4B (paid; KV caveat)

Gemma 4 needs `POLY_KV=int8` or `POLY_KV=int8k` in `colab.env`; the harness
default `q8_0` is not Gemma 4's KV format. Keep `POLY_MTP=off` unless you have
verified draft-model compatibility for the fine-tune.

| Repository | Quant(s) / override file | Fit / notes |
|---|---|---|
| **`HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP`** | `QAT-Uncensored-HauhauCS-Balanced-Q4_K_M` (16.8 GB); `OVERRIDE_VARIANT=QAT-Uncensored` | Commonly paired with Gemma 4 `int8`/`int8k` KV in PolyStrata notes (Q4_K_M uncensored test on RTX 4070 Laptop); base `gemma4 / UD-Q4_K_XL` (~16 GB), paid T4; unmeasured on Colab. |
| `HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced` | `IQ2_M` 10.4 GB, `Q3_K_M` 13.3 GB, `Q4_K_M` 16.8 GB; `OVERRIDE_VARIANT=Q4_K_M` | Broader quant choice; same KV caveat. |

### Example overlay setups

Paid T4, abliterated Qwen4 (verified shard layout + checksums):

```sh
./colabctl setup --plan paid-t4 --family qwen4-gsq --model IQ2_S --context 65536
# then add to colab.env:
OVERRIDE_HF_REPO=SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF
OVERRIDE_VARIANT=IQ2_S
```

Free-shaped T4, abliterated Inkling:

```sh
./colabctl setup --plan free --model inkling/UD-Q2_K_XL
# then add to colab.env:
OVERRIDE_HF_REPO=SC117/Inkling-2-Mini-abliterated-FIT-GGUF
OVERRIDE_VARIANT=FIT-BALANCED-9G-IQ2_XXS
```

Paid T4, uncensored Qwen3.6 (base profile stays `qwen36 / UD-Q2_K_XL`; override
replaces the single model file):

```sh
./colabctl setup --plan paid-t4 --family qwen36 --model UD-Q2_K_XL
# then add to colab.env:
OVERRIDE_HF_REPO=HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive
OVERRIDE_VARIANT=IQ2_M
```

Paid T4, uncensored LFM2.5:

```sh
./colabctl setup --plan paid-t4 --family lfm25 --model UD-Q4_K_XL
# then add to colab.env:
OVERRIDE_HF_REPO=AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF
OVERRIDE_VARIANT=Q4_K_M
```

### Not offered here

- **Qwen3.8-Flash-Next uncensored / abliterated** (`orcarouter/...`,
  `SC117/...`): 85 GB+ manual pack models, not in `KNOWN_MODELS`, far above
  Colab T4/L4 RAM.
- **Ornith 1.5 122B uncensored**: 122B-class model; does not fit Colab.
- **Flint / GLM / DeepSeek / Clover / Groot / Kolibri fine-tunes**: not in this
  harness's `KNOWN_MODELS` setup families; if upstream PolyStrata's `setup.sh`
  supports the family you want, see
  [Using your own model of choice](#using-your-own-model-of-choice) for manual
  `POLY_FAMILY`/`POLY_MODEL` configuration.
- **Qwen4 single-file all-in-one uncensored repos** (for example
  `OpenUncensored/...`, `HauhauCS/...`, `orcarouter/Qwen4-...-GGUF`,
  `AtomicChat/...`): their layout replaces both shards at once and is not
  compatible with the harness's shard-1 overlay; use the shard-based repos
  above.

## Using your own model of choice

`colabctl setup` only offers the curated `KNOWN_MODELS` list. You can still run
**existing Hugging Face ready-made GGUF models that we did not curate** —
community fine-tunes, abliterated/uncensored models, alternative quantizations,
or newer models of a supported architecture — as well as your own model. There
are three ways; choose the one that matches what you have.

### A. Existing Hugging Face or your own same-architecture GGUF — recommended

This uses the **custom / abliterated trunk overlay** described above and works
for public/private Hugging Face GGUFs we did not curate, your own uploaded GGUF,
and the uncensored/abliterated options listed above. It supports single-file
families (`inkling`, `lfm25`, `qwen36`, `ornith`, `gemma4`) and shard 1 of the
2-shard Qwen4 families (`qwen4`, `qwen4-gsq`).

**Before configuring, check compatibility:**

- Find the model's architecture (`general.architecture` in the GGUF metadata or
  the model card) and match it to a supported base family; do not assume a
  model is compatible from its name alone. `qwen4exp` → `qwen4`/`qwen4-gsq`,
  `qwen35moe` → `qwen36`/`ornith`, `inkling2_loop` → `inkling`, `lfm2moe` →
  `lfm25`, `gemma4` → `gemma4`.
- Check the repository has a GGUF file (not only safetensors), its quant size
  against RAM/VRAM/context limits above, its shard layout, licence and any
  tokenizer/chat-template/draft-model or KV-format differences. Repositories
  that only publish `.strata` files or single-file all-in-one Qwen4 repos do
  not work with this overlay.
- Check the upstream PolyStrata `docs/models/*.md` and model card for caveats;
  outside the curated list, compatibility/quality/speed are unverified here.

1. **Configure the closest same-architecture base family/tier with setup.**
   PolyStrata needs its matching engine, tokenizer, shared table/PLE, draft
   model and run config; the overlay only swaps the model weights.

   ```sh
   # Example: an existing or your own Qwen3.6 GGUF
   ./colabctl setup --plan paid-t4 --family qwen36 --model UD-Q2_K_XL --context 65536

   # Example: Free-shaped Inkling/fine-tune base
   ./colabctl setup --plan free --model inkling/UD-Q2_K_XL
   ```

   For `qwen4`/`qwen4-gsq`, your file must be a compatible shard 1; shard 2
   (the shared PLE / n-gram table) stays from the base model. For single-file
   families the whole model file is replaced.

2. **Point at the Hugging Face repository.** Use the repository id
   `owner/repo` (the suffix of the Hugging Face URL), not a full URL. Public
   repositories work as is; private or gated repositories need `HF_TOKEN` in
   `colab.env` (or the environment). The repository can have one `.gguf` or
   several quant files: `OVERRIDE_VARIANT` selects one by directory/path prefix
   (`unsloth/UD-Q2_K_XL`) or by filename/quant token (`Q4_K_M`, `IQ2_S`). If
   several files match, resolution fails safely instead of guessing; narrow it
   with a token from the listed filenames.

   You can check resolution and checksum lookup on the host with read-only
   metadata (no weights are downloaded):

   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 -B remote/patch_config.py resolve \
     --repo some-org/some-ready-model-GGUF --variant Q4_K_M
   PYTHONDONTWRITEBYTECODE=1 python3 -B remote/patch_config.py sha \
     --repo some-org/some-ready-model-GGUF \
     --path some-model-Q4_K_M.gguf
   ```

   The uncensored/abliterated section above is a curated subset of ready-made
   Hugging Face GGUFs with verified example overlay settings; the same procedure
   applies to any other uncurated Hugging Face GGUF of a matching architecture.

3. **Set the overlay in TUI Settings or edit `colab.env` directly.**
   In the TUI choose `7 Settings` → `2 Model / overlay`: pick the compatible
   base family/model first, then `c Custom HF GGUF overlay` and enter
   `owner/repo [variant] [sha256]`; review/apply writes the safe non-secret
   `OVERRIDE_*` keys via `colabctl config apply --json`, and `0 Clear overlay`
   removes them. These keys are still deliberately not in `config set`'s
   allowlist. To edit `colab.env` directly instead:

   ```ini
   OVERRIDE_HF_REPO=some-org/some-ready-model-GGUF
   OVERRIDE_VARIANT=Q4_K_M
   OVERRIDE_SHA256=
   OVERRIDE_ALLOW_UNVERIFIED=false
   KEEP_ORIGINAL=true
   ```

   - Leave `OVERRIDE_VARIANT` empty when the repository resolves to exactly one
     GGUF or the default sorted first shard is the one you want.
   - **Checksum:** with `OVERRIDE_SHA256=` empty, bootstrap tries
     `SHA256SUMS.txt`, then `SHA256SUMS`, then the Hugging Face LFS SHA-256
     metadata. If none exists (or you want to pin a specific hash), paste the
     `sha256sum` of your file into `OVERRIDE_SHA256`. With no checksum the
     override is refused unless you explicitly accept the risk with
     `OVERRIDE_ALLOW_UNVERIFIED=true` (not recommended). Pinning the checksum
     protects you if an uncurated repository's `main` branch changes later.
   - `KEEP_ORIGINAL=true` keeps the official first shard as
     `*.gguf.official` on the VM; `false` skips that backup to save disk.

4. **Verify config, then start.**

   ```sh
   ./colabctl doctor
   ./colabctl start
   ./colabctl logs
   ```

   Bootstrap resolves the override URL, downloads the selected shard/file,
   verifies its SHA-256 **before** replacing the target, logs `checksum ok` /
   `override installed`, and keeps the official file when `KEEP_ORIGINAL=true`.
   A bad checksum or unresolved variant aborts before the engine starts. The
   base model is still downloaded first by PolyStrata `setup.sh`; the override
   adds its own download/disk cost. `doctor` checks config shape, not whether an
   uncurated model actually fits or runs; confirm readiness from Start/`logs`
   and test the endpoint before relying on it.

5. **Switch or revert.** Each Start provisions a fresh ephemeral VM. To go back
   to the official model, clear `OVERRIDE_HF_REPO`, `OVERRIDE_VARIANT` and
   `OVERRIDE_SHA256` in `colab.env` (or point them at a different repository)
   and start again. While a session is live, `*.gguf.official` is the backup
   file inside the VM; model/engine changes require the session to be
   restarted/reprovisioned. Stop with `./colabctl stop` as usual so billing
   ends.

### B. Another family/model supported by upstream PolyStrata, not in `KNOWN_MODELS`

If upstream PolyStrata's `setup.sh` supports a family or tier that this
harness's `KNOWN_MODELS` table does not list (for example a newer model or a
family documented in PolyStrata's `docs/models/*.md`), edit `colab.env`
manually:

```ini
# Example shape only — replace with real upstream family/model tokens and
# verify against PolyStrata's docs and setup.sh --help on the VM.
POLY_FAMILY=<upstream-family>
POLY_MODEL=<upstream-model-token>
POLY_CONTEXT=32768
POLY_KV=q8_0                 # must match the family (Gemma 4: int8/int8k, etc.)
POLY_MTP=on                  # set off if the model has no compatible MTP/draft
```

- `setup` and `config set` intentionally reject names outside `KNOWN_MODELS`;
  manual edits bypass the menu validation. `colabctl doctor` reports a
  non-built-in family as "verify on the VM", and runtime preflight only checks
  model/tier pairing for families in `KNOWN_MODELS`.
- `remote/bootstrap.sh` passes `POLY_FAMILY`/`POLY_MODEL` to PolyStrata
  `setup.sh` and `remote/patch_config.py` expects the matching
  `terminal/strata-<family>-<model>.json` and `run-*.sh`; if upstream renames
  the family/model or changes its config layout, Start fails at config patching
  or engine startup (`./colabctl logs`).
- Check the model's fit (RAM/VRAM/context/KV format), licence and MTP/draft
  requirements in upstream docs before starting; these combinations are not
  measured or guaranteed by this repository. For Free-shaped profiles set
  `FREE_FAMILY`/`FREE_MODEL`/`FREE_CONTEXT` (and keep `PRO_MIN_RAM_GB` sensible
  for RAM-based `TIER=auto` selection).

### C. A local GGUF file on your computer

`colabctl`'s bootstrap does not upload host files and does not expose
PolyStrata's `--gguf-dir` / `--custom-gguf` flags. Options are:

- Upload the GGUF to a Hugging Face repository (private/gated is fine with
  `HF_TOKEN`) and use path A above (including for existing uncurated Hugging
  Face GGUFs); or
- Copy it to the VM yourself and run PolyStrata's own `setup.sh --gguf-dir` /
  `--custom-gguf` and engine commands manually via `colabctl shell`. That is
  outside `colabctl`'s managed Start/health/tunnel path, so you must manage
  startup/teardown yourself and still verify billing stopped (`colabctl stop`
  / `colab usage`) before leaving the VM.

In all cases, model files and licences are your responsibility; review the
model card and licence, and never assume an uncurated Hugging Face model or a
community fine-tune performed like the numbers in this repository.

## Choosing and changing models

Interactive `./colabctl setup` shows arrow-key menus on a TTY (Up/Down or
`j`/`k`, 1–9 jump, Enter select; numbered-prompt fallback on non-TTY,
`TERM=dumb`, or `COLABCTL_PLAIN_MENU=1`): account → paid GPU with cost → model
→ budget/caps. Selected keys are written as `POLY_*` for paid or `FREE_*` for
Free-shaped, and the review shows the profile plus GPU cost.

Noninteractive examples:

```sh
# Free-shaped alternative (unmeasured; review warns)
./colabctl setup --plan free --model inkling/IQ3_S
./colabctl setup --plan free --model lfm25/UD-Q3_K_XL

# Paid L4 with a larger-context measured qwen4 tier
./colabctl setup --plan paid-l4 --model qwen4/UD-Q3_K_XL --context 131072
```

Without model flags, noninteractive `setup` preserves the existing config
model. Later changes can use `config set` (allowlisted keys only):

```sh
# Paid switch (example)
./colabctl config set TIER=pro COLAB_GPU=T4 \
  POLY_FAMILY=qwen4 POLY_MODEL=UD-IQ2_XS POLY_CONTEXT=131072

# Free-shaped switch (example)
./colabctl config set TIER=free \
  FREE_FAMILY=lfm25 FREE_MODEL=UD-Q3_K_XL FREE_CONTEXT=32768
```

Contexts in the table are setup recommendations; `POLY_CONTEXT`/`FREE_CONTEXT`
must stay within 1024–1048576 and should respect the model/card fit in
[TIERS.md](TIERS.md). `./colabctl doctor` and preflight validate the model
pair; mismatches fail before provisioning.
