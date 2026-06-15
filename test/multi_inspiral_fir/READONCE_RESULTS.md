# Read-once + in-process shard loop for `pycbc_multi_inspiral_fir`

Branch: **`fir-readonce`** (off `fir-batch`). This is a throughput change with a
strict correctness gate: the per-shard trigger outputs come out **identical** to
the old one-process-per-shard path — it is a data-reuse + scheduling change, not
new physics.

## Problem

The production pipeline (`jobs/submit_pygrb.sh`) looped a segment's 38 ratio-bank
shards and invoked `pycbc_multi_inspiral_fir` **once per shard**, so frame
reading, strain conditioning/FFT, PSD estimation and CUDA init all ran **38× per
segment**, each with the GPU idle. With filtering now ~3 min/shard (the
`fir-batch` engine work), that shard-independent setup was ~60% of the
per-segment wall and pure redundancy — the conditioned data + PSD depend only on
the (segment, detector), not the bank.

## Part 1 — read once, loop shards in-process (DELIVERED)

`bin/pycbc_multi_inspiral_fir`:
- New `--bank-files` / `--outputs` (parallel lists, one output per shard, same
  order). `--bank-file` / `--output` still accepted for single-shard; exactly
  one of each pair is required (validated at parse time).
- All shard-independent setup is hoisted **above** a per-shard loop: strain read
  + conditioning (`segments`, the FD `stilde` per (segment, detector)), PSD
  association, `time_slides`/`time_delay_idx`, antenna patterns, sky grid, the
  CUDA scheme/context, the forked coarse-gen pool, and the (CUDA) tile sizing +
  reusable `out_pool`. The one-time setup time is logged once.
- Per shard: skip-if-output-exists (idempotent resume), a **fresh
  `EventManagerCoherent`**, bank load + thinning, the existing coarse→fine
  filtering loop against the already-conditioned `segments`, then an **atomic
  write** (temp file + `os.replace`) to that shard's own output file. A
  per-shard wall-clock PROFILE line is logged.
- `process_template` is defined once above the loop and late-binds the
  module-global `event_mgr`/`bank`/`_prof`, which are reassigned per shard — so
  the (unchanged) coherent-statistic body is not duplicated and stays
  byte-identical to `fir-batch`.
- Engines are built once and reused across shards (rebuilt only if a shard's tap
  sample rate actually differs). Every engine buffer is overwritten before it is
  read, so reuse is bit-identical to a fresh engine per shard, and it keeps a
  single device scratch (no per-shard `cudaMalloc`/`cudaFree` churn against the
  once-computed tile budget).

`pycbc/filter/matched_ratio.py`:
- The coarse-gen worker pool must be forked **before** CUDA init (so its workers
  never inherit a CUDA context), so it cannot be recreated per shard. One pool
  now serves every shard: `coarse_gen_one(coarse_idx, bank_file=None)` re-opens
  the worker's `RatioFilterBank` in place when `bank_file` changes;
  `coarse_gen_init` captures the shard-independent open args (filter length,
  delta_f, cutoffs, order, approximant) once. `bank_file=None` preserves the old
  single-shard / unit-test behavior exactly.

`jobs/submit_pygrb.sh` (in `../ssm-bilby-maps`) — **proposed as a diff, not
applied** (`test/multi_inspiral_fir/submit_pygrb_readonce.patch`, verified to
`git apply --check` cleanly): the per-shard `for RATIO_BANK …` loop becomes one
invocation per segment passing all (not-yet-done) shards via `--bank-files` and a
parallel `--outputs` list. Per-shard output filenames
(`triggers_<SN>_seg<SEG>_shard<SHARD>.hdf`) and skip-on-exists idempotency are
preserved (the skip now also lives in the driver); the `rm -f` on failure is
dropped because the driver writes each shard atomically.

## Part 2 — double-buffer the shard/tile pipeline (DEFERRED)

Not implemented. Rationale: Part 1 removes the dominant lever (the ~60%
shard-independent setup overhead). Part 2's additional ~1.2–1.5× requires
overlapping host post-processing (trigger decode + coherent combine) with the
next tile's GPU SNR compute via a CUDA stream + a host worker thread. Under
pycuda the CUDA context is thread-bound (a host worker must explicitly push/pop
the context), and the overlap must double-buffer the **correctness-critical**
batched SNR scratch/out_pool — all under a strict bit-identical trigger gate that
can only be validated through SLURM GPU jobs (no fast local iteration). The
risk/reward did not favor attempting it in this pass; the handoff explicitly
allows Part 1 alone as a valid deliverable. The hooks for it remain in
`pycbc/filter/matched_ratio.py` (`fine_snr_timeseries_batch`, the `_gpu_scratch`
pool) and the lever is documented in `THROUGHPUT_OPTIMIZATION.md` §8.

## Correctness gates

New harness scripts in `test/multi_inspiral_fir/`:
- `compare_triggers_identical.py` — walks every HDF5 dataset in two trigger
  files and requires **exact** equality (the read-once change must not move any
  trigger). Ignores the `*/search/*` timing/performance metadata
  (`filter_rate_per_core`, `setup_time_fraction`, `templates_per_core`), which
  legitimately differs between the two scheduling paths. `--require-nonempty`
  guards against a vacuous pass on empty trigger sets.
- `run_readonce_gate.sbatch` — Gate A unit parity (`test_threshold.py -s cuda`,
  `test_multi_inspiral_fir.py --scheme cpu` and `--scheme cuda`) **+** the
  rigorous identical gate: the same loud injection filtered three ways on
  CUDA — `(1)` single shard (`--bank-file`), `(2)`/`(3)` two shards in one
  read-once process (`--bank-files ratio_bank.hdf ratio_bank_b.hdf`, the second a
  byte copy so the coarse-gen workers must re-open a different bank). All three
  outputs must be bit-identical with real triggers present.
- `run_readonce_throughput.sbatch` — Gate C on the real nsbh search (SN2024gqd
  segment 1, ~2 hr H1+L1, 38 shards): an old per-shard-process baseline (a few
  shards) vs the read-once all-38 single process, with `nvidia-smi`
  power/mem-bandwidth sampling and an identical-trigger cross-check on the shards
  run both ways. Reports per-segment wall before vs after.

(The existing `run_gate_ab.sbatch` still covers FIR-vs-brute coherent SNR
agreement = 0.2057%, confirming the engine math is untouched.)

> NOTE: the production nsbh segment-1 shards produce **0 network triggers** (real
> data, directed coherent search, SNR threshold 4.0), so the real-data identical
> check is necessarily mostly empty (it still verifies no spurious triggers are
> introduced and that the gating info / segment boundaries are identical). The
> *trigger-bearing* identical proof is the loud-injection gate in
> `run_readonce_gate.sbatch`.

### Results

Run on an NVIDIA A100-SXM4-40GB (TWIG-GPU).

- **Gate A (unit parity) — PASS** (job 973977/973980). `test_threshold.py -s
  cuda` 8/8 OK; `test_multi_inspiral_fir.py --scheme cpu` 12 tests OK (2 skipped,
  expected — the CUDA-only suites); `--scheme cuda` 12/12 OK, including
  `test_batched_matches_single` (tiled-vs-single rel err ≤ 7.1e-8),
  `test_cpu_cuda_parity`, and `test_parallel_coarse_matches_serial` (covers the
  coarse-gen bank-reopen change). FIR-vs-brute peak ratio 0.99999.
- **Gate B (FIR vs brute) — PASS, 0.2057% (unchanged)** (job 973977). Loudest
  coherent SNR brute 25.4297 vs FIR 25.3774 → 0.2057% off; FIR-CUDA vs FIR-CPU
  1.79e-5%. The engine math is untouched.
- **Gate B (identical, read-once vs per-shard) — PASS** (job 973978/973980). The
  loud injection (8 network triggers) filtered single-shard vs the 2-shard
  read-once process: `single vs multi-shard0` **bit-identical** (49 datasets,
  perf metadata aside), and `multi-shard0 vs multi-shard1` (a byte-copied bank,
  exercising the in-process loop + per-shard `EventManagerCoherent` + engine
  reuse + coarse-pool bank re-open) **bit-identical**. The read-once scheduling
  provably does not move triggers.
  - (Job 973978 exited nonzero only because its `pycbc_create_injections`
    collided on the shared `scratch/mifir/injection.hdf` HDF5 file-lock with the
    concurrently-running gate_ab job; the gate itself ran on the existing
    injection and PASSED. Re-run as 973980 with a per-job work dir for a clean
    pass.)
- **Gate C (per-segment wall before/after, GPU saturation) — ~1.4× + GPU much
  better fed** (job 973979, real nsbh SN2024gqd seg1; read-once ran 26/38 shards
  before its 4 h internal time cap, then reported). The per-shard setup the old
  path repaid every shard is **~214 s** (read-once pays it **once**, measured
  201 s). Comparing the *same filtering work* on both sides:
  - **[A] apples-to-apples**, shards 0–2 run both ways: OLD 1559 s vs read-once
    1119 s → **1.39×**.
  - **[B] per-segment** over the 26 completed shards (BEFORE = 26×setup + Σfilter
    vs AFTER = setup + Σfilter): 5.37 h → 3.88 h → **1.38×**. The ratio is
    size-independent, so it holds for the full 38.
  - **GPU saturation** during the read-once run: mean memory-bandwidth util
    **37.4%** (median 45%, max 67%), power mean 137 W / max 282 W, mem 30 GB mean
    / 36 GB max of 40 GB — vs the single-shard baseline of ~13% mem-util and
    79–102 W idle during setup. The inter-shard GPU-idle gaps are gone; the GPU
    is fed roughly **3× better** across the segment.

  Why ~1.4× and not the handoff's ~2.3×: that estimate assumed ~3 min/shard
  filtering (which was *shard 0*, the smallest). The realistic **average** shard
  filters in ~9 min (range 225 s … 1714 s here), so the ~214 s setup is only
  ~29% of an average shard's old wall, not ~60%. The setup elimination is real
  and clean (~37×214 s ≈ **2.2 h of pure-redundant setup removed per segment**);
  the larger multiplier needs Part 2 (the deferred double-buffer) on top.

  > The job's own auto-report printed a misleading "0.94×" — it extrapolated
  > BEFORE as `38 × mean(3 sampled OLD shards)`, but those 3 are the *smallest*
  > shards, so it underestimated BEFORE while the AFTER captured the much larger
  > later shards. The Phase-4 report script was fixed to compare the same Σfilter
  > on both sides (the [A]/[B] numbers above); re-running it offline on the same
  > log yields 1.38–1.39×.

  > Footnote for Part 2: the single-buffer read-once run already peaks at 36 GB /
  > 40 GB on the big shards, so double-buffering at K=32 (≈ +14 GB) would not fit
  > the A100-40 — it would require the A100-80/RITA. Another concrete reason to
  > defer Part 2.
- **Identical at production scale (nsbh seg1) — PASS** (job 973979): the three
  shards run both ways (per-shard process vs read-once) are bit-identical —
  `real-shard0000`/`0001`/`0002` all PASS. (These real-data shards yield 0
  network triggers, so this confirms no spurious triggers + identical gating /
  segment metadata; the trigger-bearing identity proof is Gate B's injection.)
