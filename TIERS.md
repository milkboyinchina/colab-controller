# Model and tier selection

Which model, which quantized tier, which GPU, and what it costs. Read this
before editing `POLY_MODEL`.

> **No measurement guarantee / upstream changes:** every number below and in
> this repository is a point-in-time observation, not a guarantee or
> commitment. **Google Colab**, **PolyStrata**, Hugging Face and model
> providers can change CU costs/rates, quotas, GPU allocation, GPU power caps
> or clocks, VM specifications (RAM, VRAM, vCPU, disk), Free-tier metering,
> engine/model support, releases, files, checksums, names and licences at any
> time without notice. Fit, speed, residency, cost and behavior can differ;
> verify current Colab pricing/terms and model licences before relying on
> them. For using existing uncurated Hugging Face models or your own
> model/fine-tune, see
> [MODELS.md](MODELS.md#using-your-own-model-of-choice).

Everything here traces to one of three sources, marked throughout:

| Marker | Meaning |
|---|---|
| **measured** | run on a Colab T4 or L4 in Dec 2026; development logs are not shipped in this repository |
| **derived** | arithmetic from measured figures plus published model sizes |
| **`[UNVERIFIED]`** | a reasoned estimate; not yet observed here |

The one thing to internalise first: **two budgets decide what runs, and they are
independent.**

- **Host RAM** decides whether the model loads at all. A tier below its RAM floor
  does not start, regardless of VRAM.
- **VRAM** decides how much of the model stays resident. What does not fit is
  streamed from RAM per token, which costs speed but not correctness.

That split is why `qwen4` cannot run on a free tier (RAM) while Inkling can
(RAM), even though both fit the same 15 GiB card (VRAM).

---

## 1. Quick pick

| Your account | Start here | Why |
|---|---|---|
| **Pro / Pro+** (`--high-mem`, ~50 GiB RAM) | `qwen4` / `UD-Q2_K_XL` @ 64 K | measured working default: 88.8–90.0 % resident, 54–71 tok/s |
| **Pro**, want speed or long context | `qwen4` / `UD-IQ2_XS` @ 128 K | fully resident on a T4 *and* leaves 128 K room |
| **Pro**, want maximum quality | `qwen4` / `UD-Q3_K_XL` @ 64 K | ~0–20 % slower, materially better weights |
| **Free tier** (~12.7 GiB RAM) | `inkling` / `UD-Q2_K_XL` @ 32 K | **measured on a 12 GB free T4**: 100 % resident, 24.6 tok/s at 27.7 K, **1.14 GiB RssAnon** |

> **Terms of Service warning:** Google restricts SSH/remote-control and
> non-notebook use on free-of-charge runtimes without a positive compute-unit
> balance and may terminate them without warning. Run a Free-shaped profile
> only on a paid plan with a positive CU balance or after confirming your use
> fits Google's current terms — see
> [README.md](README.md#terms-of-service-note).

`colabctl setup` offers these choices in its model menu (paid: every family/
tier below, with unmeasured entries marked; Free-shaped: the measured
`inkling / UD-Q2_K_XL @32K` default plus unmeasured upstream-estimated fits
`inkling / IQ3_S @32K` and `lfm25 / UD-Q3_K_XL @32K`) and its paid GPU menu
shows CU/hr and budget-hour estimates for T4 and L4. Compatible uncensored and
abliterated community fine-tunes are **not** menu entries, but can be used with
the same-family `OVERRIDE_HF_REPO` / `OVERRIDE_VARIANT` trunk overlay; the list
and exact setup examples are in **[MODELS.md](MODELS.md#uncensored--abliterated-models)**.
Time caps in `setup`/`config set` accept hours as well as minutes (`1h`, `2h`,
`90m`, `1h30m`), normalized to integer minutes in `colab.env`. You can also set
it directly in `colab.env`:

```ini
TIER=auto                     # picks FREE_* or POLY_* from measured RAM
POLY_FAMILY=qwen4
POLY_MODEL=UD-Q2_K_XL
POLY_CONTEXT=65536
```

---

## 2. Paid tier — `qwen4` family on a T4 (15 GiB, 50 GiB RAM)

Qwen4-35B-A3B plus a **11.52 GiB PLE n-gram table** that must sit in RAM. The
table is why this family needs `--high-mem`.

| Tier | Download | RAM floor | Trunk in VRAM | Resident | Decode | Prefill | High-RAM? |
|---|---:|---:|---:|---:|---:|---:|:--:|
| `UD-IQ2_XS` | 24.5 GB | 16 GB | 12.06 GiB | **100 %** measured | **69–90** measured | **545–585** measured (446–500 at 128 K) | **yes** |
| **`UD-Q2_K_XL`** | 27.7 GB | 20 GB | 15.05 GiB | **88.8–90.0 %** measured | **54–71** measured | **460–523** measured (454 at 55.8 K) | **yes** |
| `UD-Q3_K_XL` | 30.9 GB | 24 GB | 18.03 GiB | **72.6 %** measured | **53–68** measured | **238–448** measured | **yes** |
| `UD-IQ4_XS` | 32.0 GB | 24 GB | 19.11 GiB | **68.9 %** measured | **63–77** measured | **368–508** measured | **yes** |
| `UD-Q4_K_XL` | 36.2 GB | 32 GB | 23.02 GiB | **55.2 %** measured | **43–58** measured | **95–419** measured | **yes** |

Measured on a T4 at 64 K (IQ2 also at 128 K). Decode/prefill ranges span
prompts of 64–32 768 tokens; Q4's 95 tok/s prefill is the 64-token point
(fixed per-request overhead), not a long-prompt rate. Residency is the engine's
own `expert_slots/experts` at load, not an estimate.

`UD-Q2_K_XL`'s routed experts are **3.33 bits/weight** — the "Q2" is a tier
label, not a bit width. It sits in the same band as the GSQ `IQ3_XXS` build, so
the quality gap to `UD-IQ2_XS` is larger than the naming suggests.

### GSQ-RCO builds (`POLY_FAMILY=qwen4-gsq`)

Same weights, ISTA's mixed-precision builds, one file plus a Q8_0 table.

| Tier | Download incl. table | RAM floor | Notes |
|---|---:|---:|---|
| `IQ2_S` | 35.1 GB | 16 GB | smallest; 95.3 % of BF16 task average |
| `Q2_K_XL` | 36.2 GB | 20 GB | 96.0 % |
| **`IQ3_XXS`** | 37.3 GB | 24 GB | **100.2 %** — the only tier with a full published quality table |
| `IQ3_S` | 38.4 GB | 32 GB | 98.4 % |

The published scores are ISTA's, on ISTA's hardware. Treat them as relative
quality, not as a promise about this box.

---

## 3. Paid or free — `inkling` family (no PLE table)

Inkling 2 Mini runs its 24 layers as **48**, so it costs compute, not memory.
No n-gram table, which is what makes free tier plausible.

| Tier | Download | RAM beside an 8 GB card | Fits 15 GiB VRAM? | Fits free tier? |
|---|---:|---:|:--:|:--:|
| **`UD-Q2_K_XL`** | **9.7 GB** | ~13 GB (8 GB card) / **1.14 GiB anon** (T4) | **fully** measured | **yes** measured (free T4) |
| `IQ3_S` | 12.0 GB | ~15 GB | fully; upstream says fits 12/16 GB cards whole | **upstream-estimated**; unmeasured on free T4 (provided in setup with warning) |
| `UD-Q3_K_XL` | 14.2 GB | ~17 GB | fully, but ~15 GiB T4 has almost no headroom | unlikely; not offered |
| `UD-Q4_K_XL` | 18.2 GB | ~21 GB | borderline | no; not offered |

> **Additional free-shaped fit (unmeasured):** `lfm25 / UD-Q3_K_XL` (LFM2.5-24B-A2B,
> 10.9 GB) keeps all experts in a 15 GiB T4 by upstream `poly_ram_need` estimate
> (~13.4 GiB VRAM incl. 3.9 GiB beside experts) and is offered in setup with an
> unmeasured warning; LFM Open License v1.0 limits commercial use to companies
> under $10M yearly revenue. `qwen36 / UD-Q2_K_XL` (~14.26 GiB) and
> `gemma4 / UD-Q2_K_XL` (upstream KV uses int8/int8k, not the harness default
> q8_0) are close but not offered; `clover`/`groot` are not in upstream's q8_0
> KV list, and `mellum` has no PolyStrata family.

The RAM figures are quoted beside an **8 GB** card. A T4 gives 15 GiB, so more
experts stay in VRAM and the real host need should be lower — inference, not a
published number.

Measured on a T4: **fully resident** (10,496/10,496), **25–38 tok/s** decode and
**353–408 tok/s** prefill at 2 K–16 K. With `--conversation-cache-mib 0`, host
RAM was **1.14 GiB RssAnon** (+0.18 GiB RssFile; MemAvailable delta 0.36 GiB).

Measured on a **free-tier T4** (12 GB RAM, 2 vCPU): **fully resident**,
**24.6 tok/s** decode on a 27,688-token prompt, **427.9 tok/s** prefill,
**1.14 GiB RssAnon** — the 32 K profile fits the free RAM floor with room. The
earlier 8 GB-card measurements (65 % resident → 39.3 tok/s) are consistent with a
fully resident card being slower-clocked but not streaming experts.

---

## 4. Other families

| Family | Smallest useful tier | Download | RAM floor | Sketch |
|---|---|---:|---:|---|
| `tiel` | `UD-IQ3_XXS` | 14 GB | ~18 GB | 35B-A3B coding MoE, 3.33 bpw class, no PLE table |
| `qwen36` | `UD-IQ2_XS` | 13 GB | ~17 GB | mature 35B-A3B fallback |
| `ornith` | `APEX-I-COMPACT` | 14.4 GB | unknown | leanest VRAM footprint of the MoE set |
| `gemma4` | `UD-Q4_K_XL` | ~16 GB | unknown | 4B active, ~33 % more FLOPs/token than 3B-A3B |
| **`mellum`** | Mellum2.1-12B-A2.5B-Thinking `Q4_K_M` | 8.1 GB | low (VRAM-resident) | 12.15 B / 2.5 B-active coding MoE, 131 K ctx; **candidate, not a harness family** — no `mellum` entry in PolyStrata, engine support unverified |
| `lfm25`, `groot`, `flint`, `kolibri`, `clover` | see `docs/models/*.md` in PolyStrata | — | — | not evaluated on this hardware |

Measured on a T4: `tiel / UD-IQ3_XXS` is **100 % resident**, **41–59 tok/s**
decode, **485–498 tok/s** prefill — versus `qwen4 / UD-Q4_K_XL` at 55.2 %
resident and 95–419 tok/s prefill for similar decode. Tiel is the better T4
quality/speed trade. `groot`'s first attempt FAILed on the engine's unsupported
`--vision`; `setup.sh` does list a `groot` family, so it is a **retry
candidate**, not a harness gap.

**Candidate, not evaluated: JetBrains Mellum2.1-12B-A2.5B-Thinking.** It is a
12.15 B-parameter MoE with 2.5 B active, 131 K context and an Apache-2.0 licence;
GGUF sizes are Q4_K_M **8.1 GB**, Q6_K 10.9 GB, Q8_0 12.9 GB, so it would fit a
T4 or a free-tier VM with room. It is **not in PolyStrata's pinned registry**
(no `mellum` family), and `strata-poly`'s support for the `mellum` architecture is
unverified. The zero-cost probe is `setup.sh --help` / `strata-poly --help`, then
`--gguf-dir` with the Q4_K_M file; if the engine rejects the architecture, it is
recorded unsupported rather than added as a tier.

Run `colabctl models <family>` for the tier names the harness knows.

---

## 5. GPU ladder

The binding constraint changes with the card.

| GPU | VRAM | T4-class result | Best paid default |
|---|---:|---|---|
| T4 | 15 GiB | **88.8–90.0 %** resident at `UD-Q2_K_XL` @ 64 K | `UD-Q2_K_XL` @ 64 K |
| L4 | 24 GiB | Q2/Q3 **100 %** resident (Q3 at 128 K too); Q4 **89.9 %** | `UD-Q3_K_XL` @ 128 K |
| A100 | 40 GiB | **not measured** — allocation returned HTTP 503 (capacity) | unmeasured |
| any 8 GB card | 8 GiB | 25–50 % resident, heavy offload | keep context ≤ 8 K |

**Minimum for every family here: 8 GB VRAM.** Below that the engine refuses or
the expert cache never stabilises. `COLAB_GPU` selects the card; availability
depends on your tier.

T4-specific facts worth knowing:

- **Power-capped at 70 W.** Measured 1 005 MHz against a 1 590 MHz boost, with
  no thermal throttling. Roughly a third of theoretical prefill is unavailable
  and no flag recovers it.
- **One kernel degrades by design**: `STRATA_POLY_WIDE_MMA` needs SM80+, so a T4
  falls back to the stock int8 path with no measured loss against estimates.

---

## 6. Time to first token

TTFT is **prompt-bound**, not model-bound. Measured on the tunnel:

```
TTFT ≈ 0.6 s (tunnel round trip) + prompt_tokens / prefill_rate
```

| Prompt | @ 500 tok/s prefill | Measured |
|---:|---:|---:|
| 59 tok | 0.7 s | 1.32 s |
| 2 736 tok | 6.1 s | 6.04 s |
| 4 270 tok | 9.1 s | 9.01 s |
| 11 203 tok | 23.0 s | 28.99 s |
| 21 399 tok | 43.4 s | 24.26 s (cached prefix) |
| 55 808 tok | ~124 s | **123 s** measured (B6) |

Two practical consequences:

1. **A coding agent's first turn is expensive.** An 11 K-token system prompt plus
   tool schemas costs ~29 s of prefill before the first token. Trimming unused
   MCP servers is the single highest-leverage fix.
2. **A long paste costs about two minutes of prefill.** A 55.8 K-token prompt
   measured **123 s** on a T4 (B6); the full 64 K window is ~2.2 min. Long
   context is affordable in VRAM but not in wall time.

Warm turns reuse the prefix: measured **0.65–1.05 s** once the conversation
prefix is cached, of which ~0.6 s is the tunnel.

---

## 7. What CPU offloading costs

When a tier does not fit VRAM, the missing experts stream from RAM per token.

**Decode** is barely affected at high residency:

| Ambition | Measured effect |
|---|---|
| ≤10 % missing (T4, `UD-Q2_K_XL`) | **0.21 ms/token** — about 1 % of a 19 ms token |
| ~25 % missing (8 GB card, `UD-Q4_K_XL`) | 60–68 tok/s with small-card tuning, versus 96.3 % residency on a 24 GB card at 161–166 tok/s |

**Prefill is hurt far more than decode.** A prompt copies nearly every expert
the card lacks, once per layer — the copies set the pace, not the arithmetic.
On an 8 GB card a 2 048-token prompt copies ~13.6 GB. Two opt-in flags recover
most of it:

| Setting | Effect |
|---|---|
| `--stage-ring 1` | copies overlap the multiplies: 1 040 → 1 225 tok/s on an 8 GB laptop |
| `--stage-ring 1 --stage-next 1` | widens the buffer to two layers for prompt reads |

Measured on one T4, `UD-IQ2_XS`, same prompts, expert set frozen (B14; the
100 % arm uses the engine's natural 10,496 experts):

| Residency | Decode (2 K / 32 K) | Prefill (2 K / 32 K) |
|---|---|---|
| **100 %** (10,496 slots) | 72 / 74 tok/s | 507 / 511 |
| 90 % (9,446) | 79 / 66 | 464 / 496 |
| 75 % (7,872) | 60 / 79 | 336 / 448 |
| 60 % (6,298) | 68 / 47 | 482 / 501 |
| 40 % (4,198) | 39 / 39 | 474 / 502 |

This is a **measured correction** to the old rule of thumb: on this model
**decode** loses ground once roughly 40 % of experts are missing (about −48 % at
32 K), while **prefill at 32 K stays within run-to-run noise to 40 % missing**.
The earlier claim that prefill is hurt far more than decode is *not* reproduced
here. One sample per cell, so ±10–30 % variance applies: 75 % decode exceeding
100 % is noise, not a speedup.

Pass extra flags through `POLY_ARGS`, e.g. `POLY_ARGS="--stage-ring 1 --stage-next 1"`.

Measured on a T4 with `UD-Q4_K_XL` (B7, three interleaved runs per arm): 2 K
prefill **372** (control) / **355** (`--stage-ring`) / **390** (both) tok/s;
16 K prefill **346 / 378 / 376**. The effect is inside the run-to-run spread on
this card; neither flag is a reliable prefill win here.

Note the weaker asymmetry: choosing a smaller tier is usually better than buying
offload flags — `--stage-next` does not create VRAM.

---

## 8. Cost

Compute units are metered on paid tiers; free tiers have no unit balance at all.
**Every session records the card it ran on**, so cost is attributable per GPU
rather than only per model.

| Item | Value |
|---|---|
| T4 + `--high-mem`, advertised | **2.17 CU/hr** |
| T4 + `--high-mem`, **effective** | **~2.12–2.15 CU/hr** (2.92 CU/1.36 h; 1.89 CU/0.89 h) |
| Free tier | no CU; subject to usage limits |
| L4 + `--high-mem`, advertised | **2.73 CU/hr** |
| L4, **effective** | **~2.36 CU/hr** (1.04 CU over 26 min) |
| A100 | **not measured** — allocation returned HTTP 503 (capacity) |

The earlier 1.72 CU/hr T4 figure (1.41 CU over 49 min) is **not reproduced** in
two later sessions; treat it as a settlement artifact and use the balance delta
recorded at teardown.

Budget from the **balance delta**, not the `Usage rate` line: the CLI overstated
consumption by roughly 25 % in this measurement.

Rates become history, not folklore:

```sh
colabctl cost --rates     # median and observed range per GPU, from past sessions
```

`ledger.jsonl` carries `gpu` and `gpu_name` on every record, so a later session
on the same card does not have to rediscover its tariff.

### 8.1 Tokens per compute unit

CU per hour is the wrong comparator across cards. A card that is 3× faster but
6× the price is *worse* per token. The number that decides what to rent is:

```
output tokens per CU = decode_tok_s x 3600 / CU_per_hour
```

Worked from the measured figures, per tier and per card (steady-state decode ×
3600 / effective CU/hr):

| Card | Decode (across tiers) | CU/hr | Output tok/CU | CU per 1M output tokens |
|---|---:|---:|---:|---:|
| **T4** | 54–90 tok/s | 2.14 | **90k–122k** derived | **8.2–11.1** |
| **L4** | 82–114 tok/s | 2.36 | **125k–163k** derived | **6.1–8.0** |
| A100 | not measured | — | — | — |

Per tier on T4 (32 K decode): `UD-Q2_K_XL` 109k, `UD-IQ2_XS` 122k,
`UD-Q3_K_XL` 104k, `UD-IQ4_XS` 106k, `UD-Q4_K_XL` 90k tok/CU. On L4:
`UD-Q2_K_XL` 163k, `UD-Q3_K_XL` 125k (128 K: 141k), `UD-Q4_K_XL` 143k.

The measured answer inverts the usual assumption: L4 costs ~1.26× the T4 rate
but delivers ~1.3–1.7× the steady-state decode, so it is **cheaper per output
token** (≈6.1–8.0 CU per 1M versus 8.2–11.1). The A100 row is absent because it
was not entitled (HTTP 503), not because it lost.

`colabctl` records `output_tokens`, `tokens_per_cu` and `cu_per_1m_output` at
teardown when the supervisor saw the requests. In this sweep the engine was
restarted per tier, so `ledger.jsonl` left those fields empty; the tok/CU values
above are computed from the per-request `decode_tok_s` measurements and the
balance delta, not from the ledger's aggregate.

**Why it can invert the advice.** Decode is bandwidth-bound; prefill is
compute-bound. That means a large card's advantage is concentrated in prefill and
long context, not in steady-state generation. If an A100 turns in twice the
tok/s at six times the rate, it is roughly **three times worse per output token**
for chat while still being the right card for a 128 K prompt. Only the measured
ratio settles it, which is why it is a first-class figure rather than a footnote.

**Which token count.** Output tokens per CU is the user-facing number: it is what
you pay for and what you wait on. Total tokens per CU — prompt plus output,
recorded as `total_tokens_per_cu` — is the one to watch for long-context
workloads, where prefill dominates and an 11 K-token system prompt costs as much
as 200 tokens of answer.

Per-session cost on a T4 at the measured effective rate (2.14 CU/hr):

| Session | CU | Notes |
|---|---:|---|
| 4–8 min cold start | 0.14–0.29 | weights download + ready-made engine setup/startup |
| 30 min idle timeout | 1.07 | what `IDLE_MIN` exists to prevent |
| 1 h working | 2.14 | |
| 8 h overnight | 17.1 | ~2.8 % of a 600 CU balance |

`colabctl cost` reports actuals from `ledger.jsonl`; `--month`, `--session` and
`--json` are available.

---

## 9. Choosing between the three defaults

| | `UD-IQ2_XS` | `UD-Q2_K_XL` | `UD-Q3_K_XL` |
|---|---|---|---|
| Routed experts | ~2 bits | **3.33 bits** | ~3.4 bits |
| Resident on T4 | **100 %** measured | **88.8–90.0 %** measured | **72.6 %** measured |
| Decode | **69–90** measured | **54–71** measured | **53–68** measured |
| 128 K available | **yes** | no | no |
| Download | 24.5 GB | 27.7 GB | 30.9 GB |

- **Quality first** → `UD-Q3_K_XL`. It costs ~0–20 % decode, not ~50 %.
- **Balance** → `UD-Q2_K_XL`. The measured default.
- **Speed or 128 K** → `UD-IQ2_XS`, the only fully-resident tier.

Measured on a T4, **Tiel `UD-IQ3_XXS` is a better quality/speed trade than
`UD-Q4_K_XL`**: 100 % resident vs 55.2 %, 485–498 vs 95–419 tok/s prefill, with
similar decode (41–59 vs 43–58). On L4, `UD-Q2_K_XL` and `UD-Q3_K_XL` are both
fully resident; Q3 @ 128 K is the measured default.

Switch without re-downloading by pre-fetching both:

```ini
POLY_MODEL=UD-Q2_K_XL
POLY_PREFETCH=UD-IQ2_XS
```

Then `colabctl shell` on the VM (or restart with `POLY_MODEL` changed) — the
files are local, so the switch costs disk, not bandwidth.

---

## 10. What is still unmeasured

| Claim | Status |
|---|---|
| Inkling `UD-Q2_K_XL` on a free-tier T4 | **measured** — 12 GB RAM, 32 K profile, 24.6 tok/s at 27.7 K, 1.14 GiB anon |
| `UD-IQ2_XS` speed at 128 K | **measured** — 111,586-token prompt, 473 tok/s prefill |
| L4 profiles | **measured** — Q2/Q3 100 %, Q4 89.9 % |
| A100 profiles | **not measured** — allocation returned HTTP 503 |
| `--stage-ring`/`--stage-next` on a T4 | **measured** — inside run-to-run noise (B7) |
| Any T4 prefill above 50 K tokens | **measured** — 55,808 tokens at 454 tok/s (B6) |
| Groot on a T4 | **not measured** — first attempt FAILed on `--vision`; `setup.sh` does list `groot`, so a retry is possible |
| JetBrains Mellum2.1-12B-A2.5B | **candidate, not evaluated** — no `mellum` family in PolyStrata; engine support unverified. Q4_K_M 8.1 GB would fit a T4/free tier with room |
| Failed rows retained | p13 62 K and p14 128 K first attempts FAILed on prompt overshoot; Inkling/Tiel first attempts FAILed on `--vision`. Both re-ran; every FAIL stays in the raw JSONL. |
| Uncensored / abliterated fine-tunes | **not measured on Colab** — compatible same-architecture options and overlay caveats are listed in [MODELS.md](MODELS.md#uncensored--abliterated-models). |
