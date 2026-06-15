# `pycbc_multi_inspiral_fir` CUDA runtime implementation brief

## Objective

Bring the nsbh shard-0 filtering loop to a further 20x speedup beyond the
current optimized branch. The branch has already achieved about 11.8x over the
original ~36 min filtering loop; the new target is another 20x on top of that.

This means the current roughly 183-198 s optimized filtering loop must become
roughly 9-10 s. Equivalently, the cumulative speedup over the original filtering
loop would be about 236x.

Do not measure success on total Slurm wall time unless the non-filtering setup
cost is also in scope. Recent runs spend roughly 4 minutes in frame I/O, data
conditioning, PSD estimation, bank setup, and CUDA initialization before/around
the optimized filtering loop. A further 20x end-to-end wall-clock improvement is
therefore impossible from CUDA filtering alone.

## Current State

Read first:

- `test/multi_inspiral_fir/THROUGHPUT_OPTIMIZATION.md`
- `bin/pycbc_multi_inspiral_fir`
- `pycbc/filter/matched_ratio.py`
- `pycbc/events/threshold_cuda.py`
- `pycbc/events/coherent.py`

The optimized branch already includes:

- batched fine-template FIR reconstruction, `fine_snr_timeseries_batch`
- reference SNR retained on device
- cached device block FFTs per `(segment, detector, coarse reference)`
- reusable device scratch buffers
- device-memory threshold output buffers
- ordered GPU scan compaction in `threshold_only`
- parallel CPU coarse-template generation via `--fir-coarse-workers`
- CUDA tile auto-sizing from measured free GPU memory

Recent clean profile with `MIFIR_PROFILE_SYNC=1`:

```text
coarse_gen=12.8s
ref_setup=21.5s
batch_snr=67.7s
threshold=84.5s
  threshold internals: kernel=56.2s, copy=5.7s, sort=0.0s
thr_decode=21.5s
coherent=8.3s
cluster=3.5s
```

Latest unsynchronized throughput run:

```text
filtering profile total ~= 183s
threshold=119.7s
batch_snr=29.4s
coherent=8.7s
cluster=3.5s
```

The apparent shift between `batch_snr` and `threshold` is expected because GPU
work is asynchronous unless `MIFIR_PROFILE_SYNC=1` is set. Use synchronized
profiles when attributing GPU time.

## Revised Target Implications

The previous "close the gap with threshold/coincidence cleanup" plan is not
enough for the revised target.

With `MIFIR_PROFILE_SYNC=1`, the current FIR reconstruction itself costs about
67.7 s. That already exceeds the new 9-10 s filtering target before thresholding,
decode, coherent checks, clustering, or event writing. Therefore:

- eliminating threshold entirely would still miss the target;
- fusing kernels and tuning tile size are useful but insufficient;
- the implementation must avoid reconstructing full fine-template SNR time
  series for every template over every time sample;
- or the wall-clock target must be achieved operationally by sharding across many
  GPUs/nodes.

## Important Conclusion

Do not start by porting the full Python coherent/event-manager path to CUDA.
For the current benchmark it is only about 8-9 s. That work is high risk and
cannot deliver the remaining factor by itself.

The remaining high-value work has two layers:

1. Stop producing and decoding large single-detector crossing lists. This is
   still necessary.
2. More importantly, stop doing full dense FIR reconstruction for every
   fine-template row unless it is needed. The current dense `K * time` GPU work
   is now too expensive for the revised target.

## Implementation Plan

### Phase 1: Operational Sharding Across GPUs

Goal: if the requirement is wall-clock throughput and multiple GPUs are
available, get the extra 20x by splitting independent work across devices.

This is the least invasive path. The search is naturally parallel over coarse
groups and/or bank shards. The production bank already contains 960 coarse
references and 58,296 fine templates, and each coarse group is independent until
events are written.

Implementation options:

- Add CLI options such as `--fir-coarse-start`, `--fir-coarse-stop`, or
  `--fir-coarse-stride` so one Slurm array can split the 960 coarse groups across
  many GPUs.
- Alternatively split the HDF bank into more shards and run one shard per GPU.
- Add or reuse a merge step that combines per-shard trigger HDF outputs and then
  applies any global clustering/selection that must happen across shard
  boundaries.

Requirements:

- Verify event output from N shards merged equals the single-process optimized
  output within existing tolerances.
- Ensure template-local clustering semantics are preserved. The current driver
  clusters per fine template, so coarse-group sharding should be safe, but test
  it directly.
- Add a Slurm array script for shard execution and merge validation.

Expected benefit: near-linear wall-clock reduction if enough GPUs are available.
This is the only "small implementation" path that plausibly reaches another 20x
without changing the filtering algorithm.

### Phase 2: Sparse/Hierarchical Fine-Template Evaluation

Goal: reduce the dense `fine_templates * time_samples` FIR work. This is the
main single-GPU path to the revised target.

Current CUDA flow reconstructs full SNR rows for every fine template in every
coarse group, then thresholds those rows. To reach 9-10 s, the code needs a
trigger-first or bound-first design that reconstructs fine-template SNR only in
time regions that can plausibly produce network candidates.

Candidate design:

1. Compute the coarse/reference SNR time series per segment/detector as today.
2. Build a conservative on-device envelope over the reference SNR that bounds
   possible fine-template SNR crossings over the FIR tap support.
3. Use that envelope to identify time windows where at least one fine template in
   the coarse group could cross the single-detector/network threshold.
4. Evaluate fine-template FIR only in those windows, ideally with a direct
   time-domain tap kernel for sparse windows rather than full overlap-save FFT
   rows.
5. Feed only those sparse fine-template samples into the GPU network-candidate
   kernel described below.

Safety concern:

This path can only be used if the bound is conservative. A fine-template trigger
must never be dropped because the coarse/reference gate was too aggressive. Use
tap norms or another provable upper bound; do not rely only on empirical coarse
match unless the science owner accepts that sensitivity tradeoff.

Fallback:

Keep the current dense batched path as the default or as
`--fir-dense-fallback`. The sparse path should be opt-in until validated.

Validation:

- Synthetic unit tests where a fine trigger occurs away from the reference peak.
- Full `run_gate_ab.sbatch` against the dense optimized path.
- Bounded real-data probes with `MIFIR_MAX_COARSE=40` and `250`.
- Report missed/extra triggers above the current strong threshold.

Expected benefit: potentially large enough for the revised target, but this is a
real algorithmic change and must be validated carefully.

### Phase 3: GPU Two-Detector Network Candidate Generation

Goal: stop producing and decoding huge single-detector trigger lists when the
current benchmark only needs two-detector coincidences.

This remains necessary, but by itself is not enough for the revised 20x-on-top
target because the dense FIR reconstruction time already exceeds the target.

Scope the first implementation narrowly:

- `nifo == 2`
- `args.nifo_sngl_snr_threshold == 2`
- one sky point
- zero lag / no short slides
- `projection == "standard"`
- no null cut changes
- keep chi-square stub semantics unchanged
- fall back to the existing host path for every other configuration

Current host flow in `bin/pycbc_multi_inspiral_fir`:

1. threshold H1 rows and L1 rows independently
2. copy/return `(locs, vals)` for each detector
3. decode flat row-major crossings to per-template arrays
4. call `coh.get_coinc_indexes`
5. copy full SNR rows to host if a coincidence exists
6. call `coh.coincident_snr`, `coh.coherent_snr`, `coh.null_snr`
7. add events through `EventManagerCoherent`

Proposed first CUDA fast path:

1. After dense or sparse FIR has produced H1/L1 SNR samples for a tile/window, launch a
   network-candidate kernel over `(template row, time index)`.
2. For each row/time:
   - read H1 SNR at `t + delay_H1`
   - read L1 SNR at `t + delay_L1`
   - require both single-detector magnitudes exceed `sngl_snr_threshold`
   - compute coincident SNR
   - compute standard coherent SNR for the fixed sky/projection matrix
   - apply `coinc_threshold`
   - optionally compute null SNR exactly as the host path does
   - compact only surviving network candidates
3. Copy back compacted network candidates and the per-IFO SNR values needed by
   the existing event-manager write path.
4. Feed the compacted results into a small host shim that calls
   `event_mgr.add_template_events_to_ifo` and
   `event_mgr.add_template_events_to_network`.

The first version does not need to preserve the existing single-detector
threshold lists. It only needs to preserve final event output for the scoped
configuration. Keep the old path as fallback.

Candidate output fields needed on host:

- local template row or global fine template id
- geocentric time index
- detector-frame time indices for H1/L1
- H1/L1 complex SNR values at the event
- coherent SNR
- coincident SNR if useful for null/reweighting
- null SNR
- slide id, fixed to zero in the first fast path
- sky index, fixed to zero in the first fast path

Implementation location options:

- New module: `pycbc/events/coherent_cuda.py`
- Or new CUDA helpers in `pycbc/events/threshold_cuda.py` if keeping all
  compaction kernels together is simpler.

Prefer a new module if the kernel computes network/coherent quantities; that
keeps `threshold_cuda.py` from becoming a mixed-purpose catch-all.

Numerical requirements:

- Match host path within existing single-precision tolerances.
- Preserve event time indexing and detector-frame wraparound exactly.
- Preserve `EventManagerCoherent` output schema.
- Keep CPU and generic CUDA fallback unchanged.

Validation:

- Add a focused unit test for the scoped two-detector fast path using synthetic
  rows where the expected coincident/coherent candidates are known.
- Run `test/test_multi_inspiral_fir.py --scheme cuda`.
- Run `test/multi_inspiral_fir/run_gate_ab.sbatch`.
- Run `run_throughput_nsbh.sbatch` with:
  - `MIFIR_MAX_COARSE=40`
  - then `MIFIR_MAX_COARSE=250`
  - then full shard
- Compare final HDF outputs against the old path, not only speed.

Expected benefit: removes most threshold, decode, and many lazy full-row host
copies for the benchmark configuration. This should be combined with sparse FIR
or operational sharding for the revised target.

### Phase 4: Faster Drop-In Threshold Compaction

Goal: improve `pycbc.events.threshold_cuda.threshold_only` without changing its
public return values.

Current implementation:

- mask kernel
- `pycuda.scan.ExclusiveScanKernel`
- scatter kernel
- copy compacted `loc` and `val` arrays back to host

Implement a faster backend using CUB-style device select/stream compaction if it
is available in the environment. If CUB cannot be called cleanly from the
current PyCUDA/scikit-cuda stack, keep this phase small and move on.

Requirements:

- Preserve sorted-by-location output.
- Preserve `(locations, values)` return order and dtypes.
- Keep the current scan implementation as default fallback or env-selectable
  fallback.
- Add an env knob such as `MIFIR_THR_BACKEND=scan|cub`.
- Gate with `test/test_threshold.py -s cuda`.
- Re-run `test/test_multi_inspiral_fir.py --scheme cuda`.

Expected benefit: modest but low-risk. This attacks the ~56 s threshold kernel
time but will not achieve the revised 20x-on-top target alone.

### Phase 5: Fuse Assemble and Threshold Mask

Goal: avoid rereading the full assembled SNR rows solely to create a threshold
mask.

Current flow:

1. `fine_snr_timeseries_batch` assembles `K * L` complex SNR samples into
   `out_pool`.
2. `threshold_only(out_pool[0:k_tile * L], threshold)` reads the full rows again
   to compute a mask/scan/scatter.

Change:

- Extend the tiled assemble kernel in `matched_ratio.py` so it can optionally
  write a `uint32` threshold mask while writing each SNR sample.
- The threshold value is the single-detector SNR threshold.
- Samples outside the valid region should write zero SNR and mask zero.
- Feed the mask directly into the scan/scatter compaction path.

Suggested API shape:

- Add a new CUDA-only helper such as
  `fine_snr_timeseries_batch_with_mask(...)`.
- Or add optional `threshold`, `mask_buffer` arguments to
  `fine_snr_timeseries_batch`.
- Keep the existing method working for parity tests and CPU reference paths.

Requirements:

- Bitwise/near-bitwise parity with the current batched path.
- No semantic changes to CPU path.
- No change in final trigger output.
- Tests:
  - existing `test_batched_matches_single`
  - full GPU gate in `run_gate_ab.sbatch`
  - bounded throughput probe with `MIFIR_MAX_COARSE`

Expected benefit: saves one full read of `K * L` complex rows and at least one
kernel launch per tile/segment/detector. This should reduce threshold time but
is not sufficient alone for the revised target.

### Phase 6: Tile Size and Launch Tuning

The production bank has:

```text
58,296 fine templates
960 coarse references
median coarse group size ~= 50.5
mean coarse group size ~= 60.7
max coarse group size = 207
groups >32 fine templates = 661
```

Current `K=32` implies about 2,271 tile calls per segment/detector. Larger K
reduces tile calls:

```text
K=48  -> 1,693 calls
K=64  -> 1,391 calls
K=96  -> 1,178 calls
K=128 -> 1,030 calls
```

Try `MIFIR_TILE=40`, `48`, and `64` on A100-40. The current memory budget uses
only half of measured free memory. If profiling shows memory headroom, add an
option such as `--fir-memory-fraction` or env knob `MIFIR_MEM_FRACTION` so the
auto-tuner can use 0.65-0.75 on A100-40 while retaining the conservative default.

Requirements:

- Avoid OOM and cuFFT plan failures.
- Keep V100/other GPUs protected by dynamic allocations.
- Report K, memory budget, and measured free memory as the code already does.

Expected benefit: launch/sync overhead reduction. Useful polish, not the main
20x-on-top lever.

## Guardrails

- Do not change final science results.
- Do not alter `bin/pycbc_multi_inspiral`.
- Keep all new CUDA acceleration behind a narrow capability check and fallback.
- Preserve current behavior for:
  - more than two detectors
  - one detector
  - sky grids
  - short slides
  - `left`, `right`, `left+right` projection
  - CPU processing scheme
- Keep chi-square stubs exactly as they are unless explicitly asked to implement
  FIR-compatible chi-square.
- Do not run heavy jobs on the login node. Use Slurm.

## Reproduction Commands

Environment:

```bash
export MAMBA_ROOT_PREFIX=/hildafs/projects/phy220048p/share/micromamba
eval "$(/hildafs/projects/phy220048p/share/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /hildafs/projects/phy220048p/share/envs/ssm_pipeline
export PYTHONPATH=/hildafs/home/xhall/GitHub/pycbc:${PYTHONPATH:-}
module load cuda/12.4.0
export PYCUDA_DEFAULT_NVCC_FLAGS="-ccbin /usr/bin/gcc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Correctness:

```bash
sbatch test/multi_inspiral_fir/run_gate_ab.sbatch
```

Throughput:

```bash
sbatch -c 32 --export=ALL,MIFIR_TILE=32,MIFIR_COARSE_WORKERS=24,MIFIR_PROFILE_SYNC=1 \
    test/multi_inspiral_fir/run_throughput_nsbh.sbatch
```

Bounded probes:

```bash
sbatch -c 32 --export=ALL,MIFIR_MAX_COARSE=40,MIFIR_TILE=32,MIFIR_COARSE_WORKERS=24,MIFIR_PROFILE_SYNC=1 \
    test/multi_inspiral_fir/run_throughput_nsbh.sbatch

sbatch -c 32 --export=ALL,MIFIR_MAX_COARSE=250,MIFIR_TILE=48,MIFIR_COARSE_WORKERS=24,MIFIR_PROFILE_SYNC=1 \
    test/multi_inspiral_fir/run_throughput_nsbh.sbatch
```

## Success Criteria

Minimum:

- `run_gate_ab.sbatch` passes.
- Full nsbh shard output agrees with the pre-change optimized path.
- Filtering loop improves meaningfully beyond the current ~183-198 s.

Target:

- Filtering loop <= 9-10 s on A100-40 for the same nsbh shard-0 2 hr benchmark,
  or equivalent wall-clock throughput from validated multi-GPU sharding.
- No correctness movement beyond existing tolerances.
- Fallback path remains available and tested.

## Suggested Order for the Agent

1. Reproduce the current optimized baseline with `MIFIR_PROFILE_SYNC=1`.
2. Add a bounded benchmark parser if needed so per-stage profiles are easy to
   compare across jobs.
3. Decide whether the additional 20x is allowed to come from multi-GPU sharding.
   If yes, implement Phase 1 first because it is the least risky route.
4. If the speedup must be single-GPU, prototype Phase 2 sparse/hierarchical FIR
   before investing heavily in threshold micro-optimizations.
5. Implement the narrow Phase 3 two-detector zero-lag single-sky CUDA candidate
   path and combine it with Phase 2.
6. Use Phases 4-6 as supporting optimizations after the algorithmic path is
   validated.

