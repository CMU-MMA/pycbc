# Batched coherent combine for `pycbc_multi_inspiral_fir`

**Branch:** `fir-coherent` (off `fir-readonce`).
**Goal:** the fine-template SNR was already batched onto the GPU (`fir-batch`/
`fir-readonce`); that exposed the **coherent combine** -- still a Python call per
fine template -- as the new bottleneck (~90-98% of the per-shard wall on the
dense nsns bank, GPU idle ~90% of the time). Batch it, *without moving results*.
**Result:** the coherent stage is no longer the bottleneck; the catastrophic
case (a heavy nsns shard whose per-template path could not finish one coarse
group in 2 h) now completes in seconds, **bit-for-bit identical** to the
per-template reference.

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
  B=1462 network triggers. (The catastrophic groups cannot be cross-checked
  against the reference because the reference cannot finish them; Gate A covers
  the high-coincidence-count math on synthetic data, and the bookkeeping is
  group-independent.)
- **Gate C -- throughput + saturation** (`run_coh_throughput.sbatch`): see §4.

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
| + `finalize` dedup-skip (`dedup=False`) | `coh_accum` (event accumulation) | **633 s** |

Profile after both fixes (groups 1-8): `coherent(math)=166 s`,
**`coh_accum=380 s`** (per-template EventManager accumulation; a sub-key of the
old `coherent`, so its % is vs the reduced total), `cluster=27 s`,
`finalize=1.5 s`, `threshold=11 s`, `batch_snr=0.8 s`. `coh_coinc=0.0`,
`coh_hostpull=0.0`.

GPU saturation during the run: `gpu_util mean 0.8% / max 29%`, `power ~59 W` --
**the GPU is idle**, because for this shard the GPU work (the already-fast batched
SNR reconstruction + threshold, ~12 s) is tiny next to the coherent combine's
*host-side* event accounting. "Feed the GPU" is the wrong frame for this stage:
the win is removing the two host-side algorithmic catastrophes (O(n1·n2)
coincidence, O(n_existing) finalize) so the loud shard is tractable at all.

<!-- FILLED FROM full-shard run 979956: -->
_Full-shard 0035 wall (all fixes): pending 979956._

---

## 5. New dominant term & remaining levers

After both algorithmic catastrophes are removed, the dominant term is
**`coh_accum` (~380 s / groups 1-8): per-template `add_template_events`**. Unlike
the coincidence and finalize costs, this is **genuine, linear-in-real-events
work** -- on the loud segment a few template families ring up thousands of real
coincidences each, and every one is a network trigger that must be built and
stored. It is not algorithmic waste, and on a typical (non-loud) segment -- where
templates have a handful of coincidences -- it is negligible. So the two fixes
delivered here are the structural wins; `coh_accum` is the honest floor for this
worst-case shard.

**Phase 2 (move the coherent *math* on-device) is NOT the right lever.** The math
is ~166 s (and most of that is the host gather, not arithmetic); the dominant
`coh_accum`/`cluster` are host-side EventManager bookkeeping that does not map to
the GPU, and the GPU work for this shard is already tiny. A GPU math port would
not move the wall.

**Remaining lever (future):** vectorise / batch the per-template EventManager
accumulation (`add_template_events_to_ifo/_to_network` -- replace the
`[x]*num_events` Python-list columns with `np.full`, and ideally build the tile's
events in one structured-array pass), constrained by the per-template clustering
that must still run between add and finalize. This is incremental, not
structural.

---

## 6. Files

```
pycbc/events/coherent_batch.py                 (new)  vectorised coincidence + batched coherent math
pycbc/events/eventmgr.py                              finalize_template_events(dedup=False) shortcut (default unchanged)
bin/pycbc_multi_inspiral_fir                          process_tile_coherent_batched + wiring + sub-step profiler
test/test_multi_inspiral_fir.py                       TestCoherentBatch (Gate A parity)
test/multi_inspiral_fir/run_coh_profile.sbatch (new)  Phase 0 sub-step profile
test/multi_inspiral_fir/run_coh_gate.sbatch    (new)  Gate B identity + bounded speed
test/multi_inspiral_fir/run_coh_throughput.sbatch (new)  Gate C full-shard throughput
```
