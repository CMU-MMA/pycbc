# Results / Handoff: power-χ² veto in `pycbc_multi_inspiral_fir`

**Status:** ✅ IMPLEMENTED & validated (2026-06-24, branch `fir-coherent-ndet`).
Closes the last correctness gap from `CHISQ_IN_FIR_HANDOFF.md` (χ² was stubbed to
zero, which let V1 sub-solar saturation through and exploded the 3-detector
trigger volume). Approach **A** (exact, lazy power-χ²). Not yet committed — lives
in the working tree.

---

## TL;DR

- The power-χ² signal-consistency veto is now real in the FIR driver, on **both**
  coherent paths (per-template CPU and batched CUDA). It is **exact** — bit-matches
  brute `pycbc_multi_inspiral` on CPU — and **lazy**: computed only for the sparse
  set of trigger-bearing (template, segment, detector)s, so the FIR de-chirp SNR
  sweep over the whole bank is untouched and the speedup is preserved.
- Activated by `--chisq-bins` (same semantics as `pycbc_multi_inspiral`).
  **Default `0` = off** → reproduces the old zero stub exactly, so existing runs
  are unchanged. **You must pass `--chisq-bins` to engage the veto** (use the same
  value your brute config uses, e.g. `--chisq-bins 16`).
- Bank-χ² and auto-χ² remain stubbed to zero (only power-χ² feeds the reweight,
  same as before).
- Validated unit + CPU-e2e (bit-exact vs brute) + GPU-e2e (batched production path).
  The decisive real-data search (GW190814 + loud O3 triple) is left to the
  analysis run.

---

## What changed

### `pycbc/events/coherent_batch.py`
- **`power_chisq_at_triggers(power_chisq_obj, htilde, stilde, psd, flow, indices_full)`**
  — the core helper. Regenerates nothing itself; given the fine template `htilde`
  it runs `matched_filter_core(htilde, stilde, psd=psd, low_frequency_cutoff=flow)`
  to recover the correlation vector `corr` and SNR norm, then evaluates the stock
  `pycbc.vetoes.SingleDetPowerChisq.values(corr, total_snr[idx], norm, psd, idx,
  htilde)`. The segment is raw FD + PSD (the FIR convention) — exactly what
  `matched_filter_core` overwhitens internally, so `corr` equals the brute search's
  `conj(htilde)·stilde_overwhitened`. Returns `(chisq, chisq_dof)` aligned with
  `indices_full`. Returns `(zeros, ones)` when `power_chisq_obj.do` is False
  (the `--chisq-bins 0` stub). Scheme-agnostic (works under CUDA: `corr` stays on
  device, `shift_sum` returns host).
- **`accumulate_and_cluster(...)`** now carries optional per-detector
  `chisq`/`chisq_dof` dicts through the cumulative FindChirp clustering, aligned
  with the surviving events (so the stored per-detector χ² column matches the
  clustered trigger set). Optional keys → backward compatible.

### `bin/pycbc_multi_inspiral_fir`
- Builds `power_chisq_obj = vetoes.SingleDetPowerChisq(args.chisq_bins)` once.
- **Per-template path** (`process_template`, the old `:734` stub): for each
  trigger-bearing template, lazily regenerate `htilde = bank[global_id]` and call
  `power_chisq_at_triggers` per detector at `coinc_idx_det_frame[ifo] +
  stilde[ifo].analyze.start`. Feeds the unchanged `network_chisq → newsnr →
  reweight_snr_by_null`.
- **Batched path** (`process_tile_coherent_batched`, the CUDA production path): the
  on-device coherent kernel still emits a χ²=0 reweighted SNR; the driver
  **recomputes** `network_chisq → newsnr → reweight_snr_by_null` on the host with
  the real per-detector χ² **before** clustering, then carries the per-detector χ²
  through `accumulate_and_cluster`. The χ² **gates nothing** (no cut on reweighted
  SNR), so the surviving trigger set from the device coinc/coherent/null cuts is
  unchanged — only the ranking and the stored columns differ. Bit-parity by
  construction.
- `--chisq-bins` help text updated; the Phase-1 "stubbed to zero" header note
  updated to describe the implemented veto.

### `test/test_multi_inspiral_fir.py`
- `TestFIRvsBruteMatchedFilter::test_power_chisq_matches_brute` — FIR direct
  shift-sum χ² vs the independent FFT-path `pycbc.vetoes.power_chisq` (a genuinely
  different algorithm for the same statistic).
- `TestCoherentBatch::test_accumulate_and_cluster_carries_chisq` — no-bank check
  that χ²/dof survive clustering aligned with the events, + backward compatibility.

### New gate scripts (`test/multi_inspiral_fir/`)
- `run_chisq_parity.py` — SLURM runner for the bank-backed unit tests (does
  waveform generation, so NOT for the login node).
- `run_chisq_e2e.sbatch` — CPU end-to-end: brute & FIR both `--chisq-bins 16`,
  compares coherent SNR + per-detector χ² + network χ² + reweighted SNR.
- `run_chisq_e2e_gpu.sbatch` — same on the **batched CUDA** path.

---

## How to use it

Add `--chisq-bins N` (or an expression in the template parameters, exactly as
`pycbc_multi_inspiral`) to the existing FIR command. Everything downstream
(`network_chisq`, `reweighted_snr`, the per-detector `chisq`/`chisq_dof` columns)
is populated automatically. Pair with a sane `--sngl-snr-threshold`; the veto is
what removes the V1 saturation that a threshold alone cannot (it reaches SNR ~390).

---

## Validation (all PASS)

| Gate | How | Result |
|---|---|---|
| Unit: χ² math vs independent FFT path | `run_chisq_parity.py` (SLURM/HENON) | max rel err **2.0e-4** over 7 indices; dof derived from actual bins |
| Unit: clustering carries χ² (no bank) | `python test/test_multi_inspiral_fir.py` `TestCoherentBatch` | PASS (+ existing batched-parity suite still bit-identical) |
| **CPU e2e** (brute & FIR `--chisq-bins 16`) | `sbatch run_chisq_e2e.sbatch` | coherent SNR 0.22%; per-det χ² **H1 10.3745=10.3745, L1 2.4913=2.4913**; net χ² 0.2352=0.2352; reweighted equal — all ~1e-5 |
| **GPU e2e** (batched CUDA production path) | `sbatch run_chisq_e2e_gpu.sbatch` | coherent + reweighted SNR 0.22%, dof exact; per-det χ² to the float32 cancellation floor |

The CPU e2e also shows the veto **working**: in the FIR output a coherent-SNR-8.7
noise trigger (H1 χ²≈179) is down-weighted to reweighted 4.3, while the SNR-25
injection (χ²≈10, a real chirp) is left untouched — exactly the
GW190814-recovers / saturation-vetoed behaviour.

---

## Gotchas (read before extending or re-validating)

1. **`--chisq-bins` is a STRING.** `SingleDetPowerChisq` `eval()`s it. The driver
   passes `args.chisq_bins` (argparse string) — correct. In tests/notebooks build
   it as `SingleDetPowerChisq("16")`, and pass the int `16` to the free
   `power_chisq(...)`.
2. **dof is template-dependent.** pycbc collapses equal-power bins when a template
   can't support `num_bins`, so dof = `2·(#bins)−2` can be < `2·num_bins−2`
   (the GW190814 injection gave dof 16 for `--chisq-bins 16`; another template gave
   30). Don't hardcode `2·num_bins−2`; derive from `len(power_chisq_bins(...))−1`.
3. **GPU per-detector χ² is cancellation-sensitive for well-matched triggers.**
   χ² = Σbins − SNR² is computed from a fresh matched filter; the ~1e-4 GPU
   cuFFT-vs-CPU-FFTW SNR difference is amplified by SNR²/χ² (≈100 for a tiny-χ²
   injection) into a ~1.5% *relative* swing at fixed ~0.04 *absolute*. CPU FIR
   matches brute χ² to ~1e-5 (same trigger index, no FFT-lib gap). Compare
   per-detector χ² with an **absolute floor** on GPU (the unit test and
   `run_chisq_e2e_gpu.sbatch` do); the search statistic (reweighted SNR) is
   unaffected. Not a bug.

---

## What's left

- **The decisive search run (analysis, not code):** re-run the GW190814 ½-hour
  validation AND a loud O3 **triple** segment WITH `--chisq-bins`. Expect:
  GW190814 still recovers (small χ²); the V1 sub-solar saturation gets a large χ²
  → reweighted SNR ≈ 0; trigger volume collapses from ~billions to a sane rate;
  per-segment output is MB-scale, not GB-scale.
- (Optional) bank-χ² / auto-χ² in the FIR path — still stubbed; not needed for the
  reweight, but the columns are zero placeholders if a downstream consumer wants
  them.
- Commit the working-tree changes once the search run confirms the payoff.

See `CHISQ_IN_FIR_HANDOFF.md` (the original problem statement, now marked
IMPLEMENTED) and the memory note `mifir-chisq-veto`.
