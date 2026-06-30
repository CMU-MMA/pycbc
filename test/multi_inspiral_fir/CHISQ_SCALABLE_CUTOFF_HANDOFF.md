# Handoff: a *scalable, cheap* χ² cutoff for `pycbc_multi_inspiral_fir`

**Branch:** `fir-coherent-ndet` (follows `CHISQ_IN_FIR_HANDOFF.md`, which added the
exact power-χ²).
**Constraint (fixed by the analysis):** the full bank stays — q up to ~250, deep
sub-solar secondary. Lowering q is **not** an option. So the V1 sub-solar
saturation is here to stay and must be **vetoed**, with a **tunable cutoff that's
cheap enough to actually run**.

---

## The problem the exact power-χ² hit (measured)

The exact power-χ² (`CHISQ_IN_FIR_HANDOFF.md`, approach A) regenerates the fine
template and runs `matched_filter_core` (a full FFT) **per trigger-bearing
template, per detector**. That is "lazy" only when few templates trigger. On the
saturating O3 Virgo data **~every template rings**, so the per-template FFT runs
for ~the whole bank:

- GW190814 ½-hr recovery (L1+V1): **5 h 40 m** and unfinished (was ~4 min without χ²).
- Loud triple segment: **2 h 54 m** and unfinished (was ~14 min).
- Full 362-segment search → **months**, even on 10 GPUs.

**Key point:** a tunable cutoff on the power-χ² does **not** fix this — you must
*compute* χ² to cut on it, and computing it is the cost. The fix has two parts:

1. a **cheap** per-template signal-consistency statistic (no search-time
   per-template FFT), so it's affordable when ~all templates ring;
2. a **single tunable cutoff** on the χ²-reweighted SNR that's easy to dial
   per run.

---

## Design

### Part 1 — cheap veto: auto-χ² from the *already-reconstructed* SNR series
The FIR engine already produces `snr_dict[ifo]` — the full complex SNR time series
per template per detector (the de-chirp output). An **auto-χ²** (Nitz 2017) tests
that the SNR time series *around the trigger* has the shape of the template's
autocorrelation: a real chirp has a sharp, characteristic peak; a template ringing
on a Virgo line has the wrong morphology → large auto-χ². Crucially it needs only:
- the SNR series **already in hand** (`snr_dict`, no re-filtering), and
- the template **autocorrelation**, which is template-specific but **fixed** — so
  **precompute it once per fine template at bank-build time** and store it in the
  ratio bank (like `sigmas`). At search time the auto-χ² is then a windowed
  dot-product against the stored autocorrelation — **no per-template FFT**, so it
  is affordable even when every template triggers.

(Sine-Gaussian χ² is an alternative cheap statistic from the SNR series; auto-χ²
is the most direct and reuses `pycbc`'s `autochisq` machinery.)

Keep the exact power-χ² (approach A) as the **reference / low-trigger-rate path**;
the auto-χ² is the **production veto on saturated data**.

### Part 2 — apply it at the single-detector stage, with a tunable cutoff
Insert the veto **before** the coherent combine (the standard PyCBC architecture),
so the saturated V1 single-detector triggers are removed before they form
coincidences and blow up the coherent/χ²/output stages:

1. per-detector SNR threshold (existing);
2. **per-template cluster** on raw SNR (cheap) → O(1) trigger per window;
3. **auto-χ²** on the clustered single-det triggers (cheap, Part 1) → single-det
   `newsnr = ranking.newsnr(snr, autochisq, q, n)`;
4. **`--newsnr-threshold T`** (NEW CLI arg — the easily-scalable cutoff): keep only
   single-det triggers with `newsnr > T`;
5. coincidence + coherent combine on the survivors (unchanged).

The saturated V1 triggers (huge auto-χ² → low newsnr) are cut at step 4; GW190814
(real chirp, small auto-χ², high newsnr) survives. `--newsnr-threshold` is the one
knob to dial: raise it to cut harder, lower it to keep more. (Expose
`--chisq-index`/`--chisq-nhigh` too — they shape the reweight — but the threshold
is the primary scale.)

### Why this satisfies the constraints
- **Keeps the full bank** (q→250): the saturation is vetoed, not avoided.
- **Cheap**: no search-time per-template FFT → compute back to ~minutes/segment.
- **Volume controlled**: the cut is *before* the coherent combine → the trigger
  explosion never reaches the output → MB-scale, not TB.
- **Easily scaled**: a single `--newsnr-threshold` (plus the reweight shape args).

---

## Implementation

| File | Change |
|---|---|
| `bank/make_fir_shard.py` (+ `pycbc_fir_bank`) | precompute & store per-fine-template **autocorrelation** in the ratio bank (one-time; like `sigmas`). |
| `pycbc/events/coherent_batch.py` | `auto_chisq_at_triggers(snr_series, autocorr, indices)` — windowed auto-χ² from the SNR series + stored autocorr (no FFT). Reuse `pycbc.vetoes.autochisq` math. |
| `bin/pycbc_multi_inspiral_fir` | move the χ²/newsnr veto to the **single-detector** stage (after threshold+cluster, before coincidence); add `--newsnr-threshold` (default 0 = off, backward compatible); cut single-det triggers on newsnr. Keep `--chisq-bins` (exact power-χ²) as the reference path. |
| `test/test_multi_inspiral_fir.py` | auto-χ²-vs-`pycbc.vetoes.autochisq` parity; newsnr-cut removes a synthetic saturated trigger, keeps a clean one. |

---

## Validation (the decisive run, once implemented)
Re-run the GW190814 ½-hr (L1+V1) AND the loud triple segment WITH
`--newsnr-threshold` (start ~6) and the auto-χ² veto. Expect:
- **GW190814 recovers** (newsnr ≈ coherent SNR ~19 — small auto-χ²);
- the **V1 saturation is cut** (large auto-χ² → newsnr below threshold → removed
  before coincidence);
- **compute back to ~minutes/segment** (no per-template FFT);
- **per-segment output MB-scale** (the explosion never forms);
- sweep `--newsnr-threshold` (5/6/8) to confirm it scales the cut cleanly.

## Fallback if auto-χ² is insufficient
If auto-χ² doesn't fully separate the V1 saturation from chirps, the exact
power-χ² (approach A) can be made affordable by computing it **only on the
single-det clustered survivors** (step 2) instead of every coincident trigger —
fewer FFTs — but that is still per-template and far costlier than auto-χ². Try
auto-χ² first.

See `CHISQ_IN_FIR_HANDOFF.md` (exact power-χ², now the reference path) and
`ssm-bilby-maps/docs/gw190814_dq_segments_HANDOFF.md` (search-side state). Memory:
`project-gw190814-sn2019npv`.
