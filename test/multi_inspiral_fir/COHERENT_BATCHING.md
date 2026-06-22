# Batched coherent combine for `pycbc_multi_inspiral_fir`

**Branches:** `fir-coherent` (off `fir-readonce`) -- the bit-identical host
batching; `fir-coherent-accum` -- the pre-cluster, GPU math and bincount
coincidence on top.
**Goal:** the fine-template SNR was already batched onto the GPU (`fir-batch`/
`fir-readonce`); that exposed the **coherent combine** -- still a Python call per
fine template -- as the new bottleneck (~90-98% of the per-shard wall on the
dense nsns bank, GPU idle ~90% of the time). Batch it.
**Result:** the coherent stage is no longer the bottleneck -- a heavy nsns shard
whose per-template path could not finish one coarse group in 2 h now completes in
minutes (MC=8: intractable → 129 s). Every host-side fix is **bit-for-bit
identical** to the per-template reference; the final on-device math step trades
that for **~1e-7 agreement** (float32 GPU), a deliberate, approved relaxation
within Gate A's ~1e-5 spec -- see §3-§4.

---

## 1. What was actually slow (Phase 0)

A per-shard sub-step profiler (`MIFIR_COH_PROFILE=1`, env-gated, no-op when off)
split the coherent block of `process_template` into its sub-terms and timed the
previously-untimed `finalize_template_events`. On the heaviest nsns shard
(`ratio_shard_0035`, 236,155 fine templates, 961 coarse groups) on the loud
SN2023tsz follow-up segment, the dominant term was **`get_coinc_indexes`**.

`pycbc.events.coherent.get_coinc_indexes` (via the Cython
`get_coinc_indexes_cython_twodet_twocoinc`) is an **O(n1·n2)** double loop over
the two detectors' above-threshold indices. On this loud segment a handful of
templates ring up to **tens of thousands of single-detector crossings** (→ up to
~5,700 coincidences each), so that quadratic scan exploded: coarse group 4 (234
templates) ran **> 1.9 h in the per-template path and never finished within the
2 h allocation**. The downstream coherent/null/reweight math and the EventManager
bookkeeping were secondary to this.

(The nsbh bank, ≤ a few k templates/shard, never surfaced this; the nsns bank --
mean 40k, max 236k templates/shard, and loud follow-up data -- does.)

---

## 2. The fix

New module [`pycbc/events/coherent_batch.py`](../../pycbc/events/coherent_batch.py):

1. **Vectorised 2-detector coincidence** (`coinc_indexes_2det`), `O((n1+n2) log
   n2)` via `searchsorted`, replacing the `O(n1·n2)` Cython loop. It reproduces
   the Cython output **element-for-element** (same order, same per-position
   multiplicity), validated over 300 randomized cases incl. duplicates,
   wraparound and non-zero time delays.
2. **Batched coherent statistic** (`coherent_tile_segment`): the per-template
   coincident triggers of a whole fine-template tile are concatenated onto one
   flat trigger axis with a template-id label, and `coincident_snr`,
   `coherent_snr`, `null_snr`, `newsnr` and `reweight_snr_by_null` run once over
   that axis instead of once per template. The cuts (coincident / coherent / null)
   are flat boolean masks; survivors scatter back per template.
3. **Bit-identical math.** `coherent_snr`'s bilinear form uses `np.inner`, which
   contracts with a fused multiply-add; reproducing it with explicit adds differs
   by ~1 ULP. Since the projection matrix is constant within a template's
   contiguous block, the batched path calls the *identical* `get_projection_
   matrix` + `np.inner` once per block -- so `rho_coh` (and therefore the
   threshold-cut decisions) are bit-for-bit identical, not just close.
4. **Driver wiring** ([`bin/pycbc_multi_inspiral_fir`](../../bin/pycbc_multi_inspiral_fir),
   `process_tile_coherent_batched`): one batched pass per segment, then the
   *unchanged* per-template EventManager bookkeeping (`new_template` →
   per-segment add → per-segment cluster → `finalize`) in template order. The
   per-template reference path (`process_template`) is retained verbatim as the
   parity anchor; the batched path is default-on under CUDA and switched off with
   `MIFIR_COH_BATCH=0`. The lazy device→host SNR pull is preserved: only
   templates with a coincidence fetch their series off the GPU.
5. **`finalize_template_events` -- skip the wasted `O(n_existing)` dedup scan.**
   Once the coincidence was vectorised, `finalize_template_events` became the
   dominant term (**81% / 872 s** of the bounded-shard wall). It does a full
   `numpy.where(self.events['ifo']==i)` + `isin` scan of the *entire* global
   event list on **every** template, to deduplicate triggers found at multiple
   sky points / time slides. In the directed single-position single-slide search
   every template is finalised once with a unique, monotonically-increasing
   `template_id`, so that dedup **can never match** -- the scan is pure waste.
   Two changes, both bit-identical:
   - the batched path skips `finalize` entirely for templates that added no event
     (a provable no-op -- nothing to move, no ids to assign);
   - a new `dedup=False` argument on `EventManagerCoherent.finalize_template_
     events` takes the "all new" shortcut without the scan (default `dedup=True`
     leaves the brute path and the per-template reference byte-for-byte
     unchanged). The batched path passes `dedup=False`.

   Effect: `finalize` **872 s -> 1.5 s**; bounded-shard wall **1501 s -> 633 s**;
   Gate B still bit-for-bit identical.
6. **Pre-cluster before EventManager accumulation** (`coherent_batch.
   accumulate_and_cluster`). With finalize fixed, the new dominant was
   `coh_accum` (**~60% / 380 s**): the EventManager built a structured record for
   every coincident trigger (**79 M over groups 1-5**) and then clustered ~97% of
   them away. Pre-clustering each template's events in numpy and adding only the
   survivors cut `coh_accum` **380 s -> 1.8 s**. Bit-identical, but subtle: the
   EventManager clusters **cumulatively** (after each segment's add), which is
   path-dependent because FindChirp is a forward greedy scan. Neither
   per-segment-independent clustering nor a single `cluster-once` over all
   segments reproduces it (both fail the heavy A/B). `accumulate_and_cluster`
   replays the exact cumulative sequence -- append a segment, re-cluster the
   running survivor set -- ranking on `reweighted_snr` cast to the stored float32
   over the network `time_index`. The driver then skips the EventManager cluster.
   Validated by a full-shard A/B (2,602,431 network triggers, pre-cluster ON vs
   OFF, bit-identical on every dataset).
7. **GPU coherent math** (`_get_coh_math_kernel` / `coherent_math_gpu`). After
   the host fixes, the coherent *statistic* dominated. A fused PyCUDA
   ElementwiseKernel gathers the coincident-trigger SNR from the contiguous tile
   pools (`tlab*L + det_frame`) and computes `rho_coinc` + the 2x2 coherent
   bilinear on the device; the host then does null/newsnr/reweight + the cuts
   (one AND mask) + scatter. float32 -> **~1e-7** vs the host float64 (the
   user-approved ~1e-5 relaxation; matches FIR-CUDA-vs-CPU 1.79e-5%). The host
   math is retained as the reference (`MIFIR_COH_GPU=0`). `cb_gpu_math 6 s` vs
   the 87 s it replaced. **Not bit-identical** (GPU float32) -- see §3 Gate C.
8. **Coincidence via bincount** (`coinc_indexes_2det`). Bit-identical: skip the
   redundant `np.sort` (cpos2 already sorted in the slide-0 window) and, for
   ringing templates, count matches with `np.bincount` (O(wrap)) instead of
   `searchsorted` (O(n1 log n2)). `cb_coinc 37 -> 15 s`.

Applicability guard (`_coh_batch_ok`): directed 2-detector zero-lag search,
single sky position, non-`left+right` projection, no injection rejector. Anything
else falls back to the per-template reference automatically.

---

## 3. Correctness gates (results did NOT move)

- **Gate A -- unit parity** (`test/test_multi_inspiral_fir.py`, run on CPU and
  CUDA via `run_gate_ab.sbatch`): **15/15 OK on both schemes** (+ threshold unit
  tests). New `TestCoherentBatch`:
  - `test_coinc_indexes_2det_matches_cython` -- vectorised coincidence ==
    Cython, 300 randomized cases.
  - `test_coherent_batch_matches_serial` -- standard projection, ± null cut, 5
    seeds: every template's batched result **bit-for-bit identical** to the
    serial cascade (coinc_idx, rho_coh, null, rho_coinc, reweighted_snr,
    det-frame indices, per-detector SNRs).
  - `test_coherent_batch_matches_serial_circular` -- left/right projections,
    bit-identical.
- **Gate B -- before/after identity on real data** (`run_coh_gate.sbatch`, shard
  0035, MAX_COARSE=3 so the per-template reference is tractable -- 1,462 real
  coincidences): `compare_triggers_identical.py --require-nonempty` →
  **`IDENTICAL GATE: PASS`**, every on-disk dataset bit-for-bit equal, A=1462
  B=1462 network triggers. Run with `MIFIR_COH_GPU=0` (host math) so the whole
  host path -- bincount coincidence + pre-cluster + dedup -- is checked
  bit-for-bit. (The catastrophic groups cannot be cross-checked against the
  reference because the reference cannot finish them; Gate A covers the
  high-coincidence-count math on synthetic data, the pre-cluster is checked at
  scale by the full-shard A/B in §4, and the bookkeeping is group-independent.)
- **Gate C -- GPU math agreement + throughput** (`run_coh_throughput.sbatch`):
  the on-device math is *not* bit-identical (float32). Full-shard A/B
  (shard 0035, MC=8, GPU-math vs host-math, **2,602,431 triggers**):
  2,602,428 match to max rel **1.19e-7**; 3 are clustering ties at identical SNR.
  Throughput + the optimisation arc: see §4.

---

## 4. Throughput (Gate C)

Heavy nsns shard 0035 on the loud SN2023tsz segment. The per-template reference
**cannot finish even the single pathological coarse group 4 (234 templates)
within a 2 h allocation**, so a full-shard before/after is not measurable against
the reference; the bounded before/after below uses the groups the reference *can*
reach plus the wall the pathological group never completes.

**Headline (bounded, groups 1-4, includes the pathological group 4):**
- per-template reference: group 4 **did not finish in 2 h**.
- batched (all fixes): all 4 groups in **137 s**, group 4 alone in **~12 s**.

**Optimisation progression (bounded shard 0035, groups 1-8, MAX_COARSE=8,
`MIFIR_PROFILE_SYNC=1`):** each stage targeted the *measured* dominant term and
was re-profiled (handoff's mandate). Every stage stayed bit-for-bit identical
(Gate B).

| stage | dominant term | groups 1-8 wall |
|---|---|---|
| per-template reference | `get_coinc_indexes` O(n1·n2) | **intractable** (group 4 alone > 2 h) |
| + vectorised O(n log n) coincidence | `finalize` O(n_existing) scan 81% (872 s) | 1501 s |
| + `finalize` dedup-skip (`dedup=False`) | `coh_accum` (event accumulation, 380 s) | 633 s |
| + cumulative pre-cluster (add survivors only) | `coherent` math (the GPU-shaped floor) | **240 s** |
| + GPU coherent math (fused gather+bilinear kernel) | `cb_coinc` (host coincidence, 37 s) | **154 s** |
| + coincidence bincount (ringing templates) | `cb_rw_scatter` (newsnr+reweight+scatter, 21 s) | **129 s** |

Three host-side terms were removed in turn, each the *measured* dominant of its
stage and each bit-for-bit identical (re-profiled after every change, per the
handoff mandate). The last -- `coh_accum` -- was not algorithmic waste but
genuine volume: the loud shard yields ~27k coincident triggers per
template-segment (**79 M accumulated over groups 1-5**), of which the
per-template clustering keeps ~3%. Building structured records for all of them
just to cluster 97% away was ~60% of the post-fix wall. Pre-clustering each
template's events first (in numpy, replicating the EventManager's exact
*cumulative* clustering) and adding only the survivors cut `coh_accum`
**380 s → 1.8 s**.

After the three host-side fixes the **coherent math** dominated (groups 1-8:
`coherent=169 s`), which unlike the bookkeeping is genuinely GPU-shaped (a
flat-axis 2x2 bilinear + |.|^2 over the coincident triggers). So the handoff's
**Phase 2 was done here, not before** -- before the host catastrophes were
removed it was ~5% and the GPU was starved by host work, not math. Two final
optimisations:

- **GPU coherent math** (`_get_coh_math_kernel`): one fused PyCUDA
  ElementwiseKernel gathers the two detectors' coincident-trigger SNR from the
  contiguous tile pools (global index `tlab*L + det_frame`) and computes
  `rho_coinc` + the coherent bilinear; the host then does the cheap
  null/newsnr/reweight + cuts (the cascade collapses to one AND mask) + scatter.
  float32 -> **~1e-7** vs the host float64 (the user-approved ~1e-5 relaxation).
  `cb_gpu_math=6 s` vs the 87 s of host gather+coincident+bilinear it replaced.
- **Coincidence bincount**: `coinc_indexes_2det` skips the redundant sort (cpos2
  already sorted in the slide-0 window) and, for ringing templates
  (n1·log n2 > wrap), counts matches with `np.bincount` (O(wrap)) instead of
  `searchsorted` (O(n1 log n2)). Bit-identical. `cb_coinc 37 -> 15 s`.

Final profile (groups 1-8, MAX_COARSE=8): `cb_rw_scatter=21 s` (now dominant:
newsnr+reweight + the per-template scatter), `cb_coinc=15 s`, `cluster=12 s`,
`cb_gpu_cut=12 s` (host null + AND mask), `cb_gpu_math=6 s`. coherent stage
**169 -> 62 s**, MC=8 wall **240 -> 129 s**.

**Validation of the GPU math** (shard 0035 MC=8, **2,602,431 network triggers**,
GPU-math vs host-math A/B): counts identical; **2,602,428 match with
`coherent_snr`/`reweighted_snr` to max rel 1.19e-7** (float32 precision); the 3
remaining are clustering ties at identical SNR (a neighbouring sample picked by
the ~1e-7 `reweighted_snr`). The bit-identical pieces are unchanged: the
host-math batched path == per-template reference (Gate B PASS, MC=3), and a
full-shard pre-cluster ON/OFF A/B matched on every dataset (a per-segment-
independent pre-cluster and a single `cluster-once` both FAILED -- FindChirp's
forward greedy scan is path-dependent, so only the exact cumulative replication
is correct).

---

## 5. `cb_rw_scatter` (the last dominant term)

Five terms were removed in turn -- the O(n1·n2) coincidence, the O(n_existing)
finalize dedup scan, the `coh_accum` accumulate-then-discard, the host coherent
math (GPU'd), and the coincidence `searchsorted` (bincount). That left
**`cb_rw_scatter` ≈ 21 s** (groups 1-8), split evenly between `ranking.newsnr` +
`reweight_snr_by_null` over the flat trigger axis and the per-template scatter of
survivors into the EventManager output dicts. Both halves are now addressed
(branch `fir-coherent-rw`, **21 → 5.2 s**):

- **Scatter (10.3 → 0.0 s):** `tlab` is sorted -- it starts as
  `repeat(arange(K), n_coinc)` and the coincident/coherent/null cuts are
  order-preserving boolean masks -- so each template's survivors are a contiguous
  block. Drop the `argsort` and return contiguous **slices (views)** instead of
  fancy-index copies; the driver's `add_template_events` already copies, so the
  scatter copy was redundant. Bit-identical.
- **Reweight (10.7 → 5.2 s):** the GPU math kernel now also computes `null` and
  the null-reweighted SNR (newsnr with chisq==0 is rho_coh, then
  reweight_snr_by_null), so the GPU path no longer recomputes them on the host
  (`cb_gpu_math` +2.2 s for the fold). float32 on the GPU path (~1e-5); the host
  reference path keeps float64 newsnr/reweight.

GPU-vs-host A/B on shard 0035 MC=8 (2,602,431 triggers): counts identical,
matched 2,602,428 at max rel **1.19e-7** (coherent_snr AND reweighted_snr), 3
clustering ties; host path bit-identical (`TestCoherentBatch`). New dominant terms
are `cb_coinc` / `cb_gpu_cut` / `cluster` (~12-15 s each), all linear in the loud
shard's real-trigger volume and none a catastrophe.

**On typical (non-loud) segments** this whole stage is small: every cost scales
with the coincident-trigger volume, which the loud SN2023tsz follow-up inflates
enormously (~27k coincidences per template-segment). The algorithmic fixes
(coincidence, finalize) make the *typical* heavy shard fast; pre-cluster + GPU
math + bincount coincidence + view-scatter make the *worst-case loud* shard fast
(intractable → ~120 s for MC=8).

---

## 6. 1-, 2- and 3-detector networks

The batched/GPU path was first written for the production 2-detector directed
search. It now covers **nifo in {1, 2, 3}** (branch `fir-coherent-ndet`); the
catastrophes it removes (O(E) finalize, accumulate-then-discard) are
detector-count-independent, so 1- and 3-detector loud runs were previously just
as intractable on the per-template path.

- **Coincidence dispatch mirrors `coherent.get_coinc_indexes` exactly.** That
  function uses the O(n1·n2) Cython `twodet` helper ONLY for `min_nifos==2 &&
  len==2`; every other case (nifo 1 or 3, or 2 with min_nifos≠2) takes its general
  `np.unique(return_counts)` path, which is **already O(n log n)** -- so the
  3-detector coincidence was never the catastrophe, and the batched path simply
  calls `get_coinc_indexes` for it (only the 2-det/min_nifos==2 case uses the
  vectorised `coinc_indexes_2det`).
- **nifo == 3** reuses the host coincident/coherent/null math unchanged -- it was
  already detector-general (operates on the `(nifo, N)` `snr_flat` and the general
  `get_projection_matrix`) -- and is additionally **GPU-accelerated** (below).
- **nifo == 1** is degenerate: the `standard` projection is singular for one
  detector, so `process_template` skips the coherent/null entirely, stores
  `coherent_snr = |s0|`, never sets `null_snr` (the EventManager keeps its
  zero-init `0`), and reweights with `newsnr(|s0|)` only (no
  `reweight_snr_by_null`). The batched path reproduces this exactly; it stays on
  the **host** (no projection to GPU), bit-EXACT vs the reference.
- **The GPU math kernel covers 2 AND 3 detectors** (`coh_gather_bilinear` /
  `coh_gather_bilinear_3det`: a fixed 2- or 3-pool gather + the 2x2 / 3x3
  `standard` bilinear, cached by `(scheme_state, nifo)`). `_coh_gpu` is enabled
  for `nifo in {2,3}`; the 3rd detector's SNR pool is already device-resident, so
  there is no extra transfer. float32 -> ~1e-5 vs the host math.

Gates: `TestCoherentBatch` gains `_3det` (H1L1V1, min_nifos=2, standard+circular,
null on/off) + `_1det` (all bit-identical to the serial cascade, CPU+CUDA, 18/18)
and `_3det_gpu_matches_host` (CUDA-only; the 3x3 device kernel vs the host math,
~1e-4 with the cuts disabled so the survivor sets match). `run_ndet_gpu_ab.sbatch`
on a GPU node: nifo 1 & 3 host-batched == per-template reference (bit-identical),
the nifo=3 device path confirmed engaged ("On-device math: ON"), and the nifo=3
GPU-vs-host triggers agree (coherent/reweighted 7e-8, null 6e-5).

### GPU 3-detector throughput (the payoff)

The 3-detector coherent **math** was the whole motivation: on a heavily-3-detector
directed search the host path is ~92% coherent math. Benchmark on the GW190814
directed search, shard 0 (86,227 templates, H1L1V1, A100, one segment):

| | host (per-template) | + GPU 3x3 kernel | + timsort coincidence |
|---|---|---|---|
| shard wall | 5329 s | 988 s (5.4x) | **822 s (6.5x)** |
| rate | 16 templ/s | 87 templ/s | **105 templ/s** |
| coherent stage | 92 % | 46 % (338 s) | **29 % (168 s)** |
| coherent **math** (`cb_gpu_math`) | ~4900 s (host) | 7.7 s | 8.0 s |
| coincidence (`cb_search`) | (in the math) | 294.7 s | **123.9 s** |

Two levers, in turn:

1. **GPU 3x3 kernel** -- the coherent math collapsed from ~4900 s to ~8 s. That
   exposed the **3-detector coincidence** as the new dominant coherent cost
   (`cb_search` 294.7 s = `get_coinc_indexes`' `np.unique` per template).
2. **`coinc_indexes_ndet`** (timsort merge of the pre-sorted per-detector runs)
   cut `cb_search` to **123.9 s (2.4x)**. NB: a first attempt that batched one
   `np.unique` over the whole tile *regressed* to 491 s -- one big sort (`M log M`)
   does more work than K small sorts (`sum m_k log m_k`); the win was a *cheaper
   per-template sort* (timsort exploits the sorted runs), not fewer sorts. A
   per-template `bincount` is non-viable here (W ~ 7e6 samples -> O(W) per call).

The coherent stage is now 29% of the wall; the dominant terms are the SNR/threshold
pipeline (`threshold` ~39%, `batch_snr` ~20%). The triple-coincident half of the
GW190814 search drops from ~21,000 GPU-hr to ~3,200 (6.5x); the remaining coherent
lever is the residual `cb_search` 124 s (e.g. an on-device or run-merge
intersection), but the threshold pipeline is now the larger target.

---

## 7. Files

```
pycbc/events/coherent_batch.py                 (new)  coincidence dispatch (coinc_indexes_2det / coinc_indexes_ndet timsort) + batched coherent math (1/2/3-det) + accumulate_and_cluster (cumulative pre-cluster) + GPU math kernels (2-det & 3-det, fold null/reweight)
pycbc/events/eventmgr.py                              finalize_template_events(dedup=False) shortcut (default unchanged)
bin/pycbc_multi_inspiral_fir                          process_tile_coherent_batched + wiring + sub-step profiler + pre-cluster; _coh_batch_ok nifo in (1,2,3), _coh_gpu nifo in (2,3)
test/test_multi_inspiral_fir.py                       TestCoherentBatch (Gate A parity, nifo 1/2/3 + 3-det GPU-vs-host)
test/multi_inspiral_fir/run_coh_profile.sbatch (new)  Phase 0 sub-step profile
test/multi_inspiral_fir/run_coh_gate.sbatch    (new)  Gate B 2-det identity (COH_GPU=0) + bounded speed
test/multi_inspiral_fir/run_coh_throughput.sbatch (new)  Gate C full-shard throughput
test/multi_inspiral_fir/run_ndet_gpu_ab.sbatch (new)  nifo 1 & 3 host-identity + nifo 3 GPU-vs-host parity (GPU)
```
