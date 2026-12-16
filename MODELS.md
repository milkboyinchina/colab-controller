# Model list

This is the setup-focused list of models `colabctl setup` offers and that the
harness validates through `KNOWN_MODELS`. For measured throughput, residency,
offloading and the GPU ladder, see **[TIERS.md](TIERS.md)**; for setup and
operations, see **[README.md](README.md)**.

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

| Model (family / tier) | Default context | Download | Fit / notes | Status |
|---|---:|---:|---|---|
| **`inkling / UD-Q2_K_XL`** (default) | 32K | 9.7 GB | 100% resident on free T4; 24.6 tok/s measured; 1.14 GiB `RssAnon` | **measured** |
| `inkling / IQ3_S` | 32K | 12.0 GB | 3.5-bit GSQ-RCO; upstream says it fits 12/16 GB cards whole (~12.4 GiB VRAM incl. beside-expert budget) | upstream-estimated; unmeasured on free T4 |
| `lfm25 / UD-Q3_K_XL` | 32K | 10.9 GB | LFM2.5-24B-A2B; fits 15 GiB T4 whole by upstream estimate (~13.4 GiB VRAM incl. 3.9 GiB beside experts); LFM Open License v1.0 limits commercial use to companies under $10M/year revenue | upstream-estimated; unmeasured on free T4 |

Free-shaped setup always uses **T4** and rejects `qwen4` (it needs a 16–20+ GB
RAM floor because of its 11.52 GiB PLE table). New or unmeasured model choices
show a review warning; the default remains the measured `inkling/UD-Q2_K_XL`.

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
> `colabctl` and `setup_wizard.py`. Upstream PolyStrata adds or renames sizes
> faster than this list; run `./colabctl models` or
> `./colabctl models <family>` for the live harness list, and check the
> upstream `docs/models/*.md` pages for model-specific licences and limits.
> Check each model's licence before commercial use.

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
