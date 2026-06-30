# Results / Handoff: scalable auto-χ² veto + tunable cutoff for `pycbc_multi_inspiral_fir`

**Status:** ✅ IMPLEMENTED & validated (2026-06-24, branch `fir-coherent-ndet`).
Follows `CHISQ_IN_FIR_RESULTS.md` (the exact power-χ², which is too slow on
saturated data — a per-template FFT for ~the whole bank). Not yet committed.

---

## The problem (from the handoff)

The exact power-χ² regenerates each fine template and runs `matched_filter_core`
(a full FFT) per trigger-bearing template, per detector. On saturating O3 Virgo
data ~every template rings, so it runs for ~the whole bank → GW190814 ½-hr took
5 h 40 m (was ~4 min without χ²); full search → months. A tunable cutoff alone
can't fix this — you must *compute* the statistic to cut on it, and computing the
power-χ² is the cost.

## The fix (two parts)

**Part 1 — a cheap statistic (auto-χ², Nitz 2017, NO search-time FFT).** The FIR
engine already produces the per-template SNR series. Auto-χ² tests that the SNR
series' *shape* around a trigger matches the template autocorrelation — a real
chirp has a sharp peak; a template ringing on a line has the wrong morphology →
large auto-χ². The autocorrelation is a fixed template property, so it is
**precomputed once at bank build** and stored; at search time the auto-χ² is just
a windowed dot-product (no FFT), affordable even when every template rings.

**Part 2 — apply it at the coincident stage with a tunable cutoff** (user chose
this over the handoff's single-detector placement: it reuses the already-validated
coincidence/coherent path and the FIR coincidence is already cheap). The cheap
auto-χ² drives the `newsnr`/null reweight; `--newsnr-threshold T` then drops
triggers whose reweighted network SNR ≤ T **before** the EventManager write — so
the V1 saturation (huge auto-χ² → tiny reweighted SNR) never reaches the output.

## What changed

| File | Change |
|---|---|
| `bin/pycbc_fir_bank` | `--autocorr-length L` (default 256): per fine template, store the lag-`[-L,L]` autocorrelation window (`matched_filter_core(h,h,psd)` normalised to 1 at lag 0) in `fir_data/<coarse>/autocorr` (complex64). One-time. `0` disables. |
| `pycbc/waveform/bank.py` | `RatioFilterBank.setup_autocorr()` / `get_autocorr(indices)` — bulk-load the stored windows, indexed by fine-template id. |
| `pycbc/events/coherent_batch.py` | `auto_chisq_offsets`, `auto_chisq_from_windows` (vectorised core), `auto_chisq_at_triggers` (host series → windows), `auto_chisq_tile` (batched survivors, with an on-device `_gather_pool` window gather so the GPU coherent kernel's no-full-pull property is kept). `coherent_tile_segment` takes `auto_chisq_cfg` and returns per-detector auto-χ²; `accumulate_and_cluster` carries it through clustering. |
| `bin/pycbc_multi_inspiral_fir` | `--newsnr-threshold T` (default 0 = off). Both coherent paths compute auto-χ² (when `--autochi-*` set and the bank has autocorrelations), use it for the reweight (the cheap production veto; `--chisq-bins` power-χ² stays the reference and is still stored), and cut `reweighted_snr > T` before the write. |

## How to use it

1. Build the bank with `pycbc_fir_bank ... --autocorr-length 256` (or ≥ your
   intended `--autochi-stride * --autochi-number-points`).
2. Search with the auto-χ² veto + cutoff, e.g.:
   `--autochi-number-points 50 --autochi-stride 2 --autochi-two-phase --newsnr-threshold 6`
   (do NOT also pass `--chisq-bins` in production — that turns the expensive power-χ²
   back on; it's only for the reference comparison).
3. Tune `--newsnr-threshold` (5/6/8) to dial the cut; raise to cut harder.

## Validation (all PASS)

| Gate | Result |
|---|---|
| Unit: `auto_chisq_at_triggers` vs `pycbc.vetoes.autochisq.autochisq_from_precomputed` | **< 1e-5** across oneside∈{None,left,right} × twophase∈{T,F} (`run_chisq_parity.py`, SLURM) |
| Unit: `accumulate_and_cluster` carries auto-χ²; existing batched-parity suite | PASS (no-bank) |
| **CPU e2e** (`run_autochisq_e2e.sbatch`) | injection recovers (coh 25.325, 0.22% vs brute); auto-χ² **separates** — injection reduced 0.574 (survives) vs noise up to 10.4; `--newsnr-threshold 6` cut **9 → 1**, injection kept |
| **GPU e2e** (`run_autochisq_e2e_gpu.sbatch`, batched CUDA path) | batched tile K=32; on-device window-gather auto-χ² matches brute autochisq (**H1 114.79 vs 115.50 = 0.6%, L1 77.77 vs 77.43 = 0.4%**); 9 → 1 cut, injection survives |

The clean-injection e2e proves the **mechanism** (cheap, no FFT; separates chirp
from noise; cut collapses volume; injection recovers) on both the CPU and the
production GPU paths.

## What's left — the decisive analysis run (real O3 data, not a code test)

Re-run the GW190814 ½-hr (L1+V1) and a loud O3 **triple** segment WITH
`--autochi-* --newsnr-threshold` (start ~6) on a bank built with
`--autocorr-length`. Expect: GW190814 recovers (small reduced auto-χ²); the V1
sub-solar saturation gets huge auto-χ² → reweighted SNR ≪ 6 → cut; compute back
to ~minutes/segment (no per-template FFT); per-segment output MB-scale; sweep the
threshold (5/6/8) to confirm it scales the cut cleanly. (Compute nodes can't reach
gwosc.org — pre-stage the frames on the login node.)

## Gotchas

- **`stride*num_points ≤ L`** (the stored autocorrelation half-length) — else the
  search raises with a clear message; rebuild with a larger `--autocorr-length`.
- The stored autocorrelation uses the **bank PSD** (like the stored sigmas) — a
  gross-shape-preserving approximation of the search-PSD autocorrelation, fine for
  a morphology veto (here bank PSD == search PSD model, so auto-χ² matched brute to
  <1%).
- Auto-χ² is the production veto; **power-χ² (`--chisq-bins`) stays the exact
  reference**. With both set, auto-χ² drives the reweight and both columns are
  stored. Don't set `--chisq-bins` in a production saturated run (re-enables the
  slow per-template FFT).
- `--newsnr-threshold` cuts on the **reweighted network SNR**, before the write —
  it's the volume-control knob.

## Verification harness (understand + see the pipeline working)

`run_verification.sbatch` runs the search on **Gaussian fake noise + injections**
and makes two figures (in `$MIFIR_DIR`):

- `verify_diag.png` (`plot_verification.py`, one loud injection, all triggers kept):
  **A** FIR-vs-brute coherent SNR (16 matched on y=x, max 3.2% — de-chirp recovery);
  **B** network reduced χ² vs coherent SNR (injection at reduced χ²≈1.4 / SNR 23.6,
  background at SNR 5–11 / reduced χ² 1–8 — the separation the veto uses);
  **C** reweighted vs coherent SNR coloured by χ² (background pushed to ≤6, signal
  ≈ untouched); **D** surviving count vs `--newsnr-threshold` (clean gap: loudest
  background 5.9 vs injection 21.4, so any threshold in ~[6,21] keeps only the
  signal).
- `verify_eff.png` (`plot_efficiency.py`, 12 injections, distances 120–1000 Mpc):
  recovered coherent SNR tracks the expected 1/distance law (found 7/12 down to
  SNR≈6; the missed ones are the faint >800 Mpc / SNR<threshold injections —
  the expected efficiency roll-off).

Both plotters also work standalone on any FIR trigger file (+ optional brute /
injection file) — see their `--help`.

## Fallback if auto-χ² doesn't fully separate the V1 saturation

The exact power-χ² (`--chisq-bins`, `CHISQ_IN_FIR_RESULTS.md`) is still wired and
can be made affordable by computing it only on the (few) coincident survivors —
but try auto-χ² first. See also `mifir-autochisq-veto` (memory) and
`ssm-bilby-maps/docs/gw190814_dq_segments_HANDOFF.md`.
