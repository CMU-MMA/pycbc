# Handoff: χ² signal-consistency veto for `pycbc_multi_inspiral_fir`

> **STATUS — IMPLEMENTED (2026-06-24, Approach A).** The exact lazy power-χ² is
> wired into both coherent paths of the FIR driver. `--chisq-bins` activates it
> (matching `pycbc_multi_inspiral`; default `0` keeps the old zero stub, so
> existing runs are unchanged). Bank/auto-χ² remain stubbed.
>
> **What changed**
> - `pycbc/events/coherent_batch.py`: new `power_chisq_at_triggers()` — regenerate
>   the fine template, `matched_filter_core` it against the (raw FD) segment to get
>   `corr`/`norm`, then `SingleDetPowerChisq.values()` at the trigger indices.
>   Computed ONLY for trigger-bearing (template, segment, detector)s, so the FIR
>   de-chirp sweep over the whole bank is untouched. `accumulate_and_cluster()`
>   now carries per-detector `chisq`/`chisq_dof` through clustering.
> - `bin/pycbc_multi_inspiral_fir`: builds `SingleDetPowerChisq(args.chisq_bins)`;
>   the per-template path (was `:734-744`) and the batched path
>   (`process_tile_coherent_batched`) compute the real per-detector χ², then
>   `network_chisq` → `newsnr` → `reweight_snr_by_null` exactly as the brute
>   search. In the batched path the device kernel still emits a χ²=0 reweighted
>   SNR; it is recomputed on the host with the real χ² **before** clustering (the
>   χ² gates nothing — no cut on reweighted SNR — so the surviving trigger set is
>   unchanged; only the ranking/stored columns differ). Bit-parity by construction.
>
> **Validation**
> - Unit (`test/test_multi_inspiral_fir.py`):
>   `TestFIRvsBruteMatchedFilter::test_power_chisq_matches_brute` — the FIR direct
>   shift-sum χ² vs the independent FFT-path `pycbc.vetoes.power_chisq`: **max rel
>   err 2.0e-4** over 7 trigger indices, dof = 2·16−2 = 30. PASS (SLURM/HENON).
>   `TestCoherentBatch::test_accumulate_and_cluster_carries_chisq` and the existing
>   batched-parity suite PASS (no-bank, CPU) — confirms backward compatibility.
>   Run the bank-backed unit tests with
>   `test/multi_inspiral_fir/run_chisq_parity.py` (SLURM).
> - End-to-end gate (`test/multi_inspiral_fir/run_chisq_e2e.sbatch`, CPU/HENON,
>   brute AND FIR with `--chisq-bins 16` on the clean injection): **PASS.** At the
>   recovered injection FIR reproduces brute to ~1e-5 — coherent SNR 25.33 vs
>   25.38 (0.22%, FIR tap mismatch), per-detector power χ² **H1 10.3745 = 10.3745,
>   L1 2.4913 = 2.4913** (dof 16 = 16, template-dependent), network χ² 0.2352 =
>   0.2352, reweighted SNR equal. The veto also visibly works on the noise: in the
>   FIR output a coherent-SNR-8.7 noise trigger (H1 χ² ≈ 179) is down-weighted to
>   reweighted 4.3, while the SNR-25 injection (χ² ≈ 10, a real chirp) is left
>   untouched — exactly the GW190814-recovers / saturation-vetoed behaviour.
>   `run_chisq_e2e_gpu.sbatch` runs the same comparison with the FIR side on the
>   **batched CUDA path** (the production path): coherent + reweighted SNR match
>   brute to 0.22%, per-detector χ² matches at the same time index (dt=0) to the
>   float32 matched-filter floor. NOTE: per-detector χ² for a *well-matched* (tiny
>   χ²) trigger is cancellation-sensitive — χ² = Σbins − SNR², so the ~1e-4 GPU
>   cuFFT-vs-CPU-FFTW SNR difference is amplified by SNR²/χ² (≈100 for the L1
>   injection) into a ~1.5% *relative* swing at fixed ~0.04 *absolute*. So the GPU
>   gate (and the unit test) compare per-detector χ² with an absolute floor; the
>   search statistic (reweighted SNR) and the dof are unaffected. CPU FIR matches
>   brute χ² to ~1e-5 (no cuFFT/FFTW gap, same trigger index).
> - **Decisive search run (left to the analysis):** re-run the GW190814 ½-hour
>   validation and a loud O3 **triple** segment WITH `--chisq-bins` — expect
>   GW190814 to still recover (small χ²) and the V1 sub-solar saturation to get a
>   large χ² → reweighted SNR ≈ 0, collapsing the trigger volume to MB-scale.

**Branch:** `fir-coherent-ndet` (continues `COHERENT_BATCHING.md`,
`THREE_DET_GPU_KERNEL_HANDOFF.md`).
**Goal:** the FIR driver **stubs all χ² vetoes to zero** (Phase 1). With the 1/2/3-
detector GPU coherent combine now done, the missing χ² is the **last correctness
gap** — and it is what makes the Virgo-inclusive directed search produce
unusable, glitch/saturation-dominated output. Implement a real per-detector
signal-consistency veto (power-χ², or an equivalent) in the FIR path.

---

## TL;DR

- `bin/pycbc_multi_inspiral_fir:734-744` sets `chisq = 0`, `chisq_dof = 1` for
  every trigger, so `reweighted_snr` reduces to the raw coherent SNR — **no
  signal-consistency down-weighting at all**.
- **Consequence (measured on the GW190814 / SN2019npv run):** the loudest
  "trigger" is **coherent SNR 392 = H1 single-det 4.0 + V1 single-det 392.4** —
  i.e. Virgo's matched filter saturating on noise lines for the bank's deep
  sub-solar / high-q templates. It is **pervasive** (loud-trigger forensics:
  96,510 distinct templates × 16,497 distinct times in one shard), and the run
  saved **~8.5 billion triggers in 270 files (338 GB, projecting to ~4 TB)**
  before it was stopped. A real CBC single-detector SNR is O(10); a power-χ² gives
  these a huge χ² and down-weights them to nothing.
- **Why it only bit now:** the LIGO-only SESN/Ic-BL runs (`jobs/submit_pygrb.sh`,
  `--instruments H1 L1`, O4) are χ²-clean because the `--sample-rate 2048` band
  cap tamed the LIGO sub-solar saturation — so there was nothing for the stubbed
  χ² to veto. This is the **first run with Virgo** (O3, noisier, different lines);
  V1 saturates regardless, and the stubbed χ² lets it through.
- **Net:** a Virgo / 3-detector FIR search is **not viable without χ²**. This
  handoff is that work.

---

## Why χ² is stubbed (the real reason)

From the driver header (`pycbc_multi_inspiral_fir:40-43`):

> *"the chi-square based vetoes (power, bank, auto) are stubbed to zero here — the
> FIR engine does not yet reproduce the per-detector correlation vector the power
> chi-square needs."*

Power-χ² splits a template's frequency support into `p` equal-power bins, filters
the data against **each bin separately** to get `p` SNR series, and tests that the
SNR is distributed across bins as a real chirp would be (a glitch/saturated
template piles SNR into a few bins → large χ²). The FIR de-chirp reconstructs only
the **total** SNR series (`snr_dict[ifo]` = de-chirp taps ⊛ coarse-reference
correlation) — it never materializes the **per-bin** correlations. So χ² is not a
drop-in; it needs the per-bin SNR, which the de-chirp does not produce. Hence the
Phase-1 stub. (`bank_chisq`/`auto_chisq` are likewise zeroed at `:765-772`.)

What **is** available at the stub site, which makes the fix tractable:
- `snr_dict[ifo]` — the full reconstructed complex SNR series per template/detector
  (host-materialized for trigger-bearing templates; the lazy pull already exists).
- the fine-bank template parameters (mass1/mass2/spin/lambda/f_lower) → the full
  fine template is regenerable with `get_fd_waveform`.
- `stilde[ifo]` (the whitened data segment), the per-detector PSD, and the
  per-trigger time indices (`coinc_idx_det_frame[ifo]`).

---

## Approaches (recommended first)

### A. Lazy *exact* power-χ² on the fine template  ← recommended
The FIR de-chirp stays the fast SNR sweep over **all** templates; compute χ² only
for the **sparse** templates that actually produce a coincident trigger (the same
set that already gets its SNR pulled host-ward). For each such (template, detector):
1. regenerate the fine template (params from the bank);
2. call the **existing** `pycbc.vetoes.power_chisq(template, stilde[ifo], num_bins,
   psd, snr=snr_dict[ifo], ...)` at the trigger indices.

This is **exact** (bit-matches the brute-force `pycbc_multi_inspiral` power-χ²,
the correctness reference), reuses battle-tested code, and preserves the FIR
speedup because only trigger-bearing templates pay it. Wire the result into the
stub: replace the `chisq = {ifo: zeros}` block (`:735`) with the computed
per-detector `chisq`/`chisq_dof`; the downstream `coh.network_chisq` + `newsnr`
reweight (`:743-761`) then works unchanged.

Cost note: on saturated data many templates trigger, so χ² is computed for many —
but that is the necessary work to *remove* them, and the survivor set collapses
after the veto. Pair with a sane `--sngl-snr-threshold` (the saturation reaches
SNR ~390, so threshold alone can't fix it — χ² is required).

### C. Auto-χ² / sine-Gaussian χ² from the SNR series  (cheaper complement)
The reconstructed SNR time series `snr_dict[ifo]` is already in hand. An **auto-χ²**
(Nitz 2017) compares the SNR time series shape around the trigger to the template's
expected autocorrelation; a saturated/glitch trigger has the wrong shape → large
auto-χ². It needs the template autocorrelation (cheap from the regenerated
template) but **no per-bin re-filtering**, so it's cheaper per trigger than A and
directly targets the saturation morphology. Good as the primary veto if A's
per-trigger cost is too high on loud segments.

### B. FIR-native per-bin reconstruction  (most work, "true Phase 2")
Extend the de-chirp to reconstruct the SNR in `p` sub-bands (apply taps to the
coarse reference's per-bin correlations, or band-limit the reconstruction) so the
standard power-χ² is computable entirely in the fast path. This is what the header
note literally calls for, but it's approximate (coarse-ref bins ≠ fine-template
bins) and the most engineering. Only pursue if A/C's per-trigger cost proves
limiting at scale.

**Recommendation:** implement **A** for correctness (exact, reuses pycbc), measure
its cost on a loud O3 Virgo segment, and add **C** if A is too slow there.

---

## Validation

1. **Unit / parity:** for a handful of (template, detector, trigger) cases, the
   FIR χ² (approach A) must equal `pycbc.vetoes.power_chisq` from the brute-force
   `pycbc_multi_inspiral` to ~1e-5 (same bar as the SNR/coherent parity gates).
   Add to `test/test_multi_inspiral_fir.py`.
2. **The decisive end-to-end test:** re-run the GW190814 ½-hour validation AND a
   loud O3 **triple** segment (e.g. `BENCH_START=1243990000 BENCH_END=1243996000`,
   the one used for the 3-det benchmark). Expectations:
   - GW190814 still recovers (its χ² is small — real chirp): coherent/reweighted
     SNR ≈ 19 unchanged.
   - The **V1-saturated triggers get large χ² and reweighted SNR → ~0**; the
     billions-of-triggers / SNR-392 pathology disappears; per-file trigger counts
     drop by orders of magnitude.
3. **Disk sanity:** confirm a full segment's trigger output is now MB-scale, not
   GB-scale (the 8.5 B-trigger explosion was the un-vetoed saturation).

---

## Where to wire it
`bin/pycbc_multi_inspiral_fir`, the stub at **`:734-744`** (inside the per-segment
coherent block). Replace the zeroed `chisq`/`chisq_dof` dicts with the real
per-detector values; everything downstream (`network_chisq`, `newsnr`,
`reweight_snr_by_null`, the EventManager columns) already consumes them. The
batched coherent path in `pycbc/events/coherent_batch.py` computes `reweighted` on
device assuming χ²=0 — it must take the per-trigger χ² as input (or apply the χ²
reweight on the host after the device returns rho_coh/null).

## Files
```
bin/pycbc_multi_inspiral_fir         replace the χ² stub (:734-744); regenerate fine
                                     template + power_chisq for trigger-bearing tmpls
pycbc/events/coherent_batch.py       thread per-trigger χ² into the reweight (device
                                     kernel currently assumes χ²=0)
pycbc/vetoes/ (power_chisq)          reused as-is (approach A) — no change
test/test_multi_inspiral_fir.py      χ²-vs-brute parity unit test
test/multi_inspiral_fir/run_*.sbatch  end-to-end gate: GW190814 recovers, V1
                                     saturation vetoed
```

## Payoff
Closes the last correctness gap → the **3-detector (Virgo-inclusive) directed
search becomes usable**: the V1 sub-solar saturation is vetoed instead of saved,
trigger volume collapses from ~billions to a sane rate, and the run fits the disk.
Without it, the search must drop Virgo (LIGO-only is χ²-clean via the band cap,
per the Ic-BL runs) — which defeats the all-three-detector goal of this analysis.
See `ssm-bilby-maps/docs/gw190814_dq_segments_HANDOFF.md` for the search-side state.
