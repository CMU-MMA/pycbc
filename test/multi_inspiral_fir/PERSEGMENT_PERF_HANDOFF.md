# Handoff: making the per-segment FIR search tractable (the *real* bottleneck)

**Branch:** `fir-coherent-ndet`.
**Context:** the full SN2019npv × GW190814 search (540 segments × 9 shards,
`--segment-length 2048`, 3-IFO H1L1V1, auto-χ² veto + `--newsnr-threshold 6`) is
running but projects to **~2 weeks even on healthy GPUs**. This documents where the
per-segment time actually goes and what to optimise. It supersedes the earlier
hunch that *coarse-template regeneration* was the cost — **that hunch was wrong**
(see below).

---

## What is NOT the bottleneck (correcting the record)

The per-shard wall-clock profile the driver already emits (one INFO line per shard,
`bin/pycbc_multi_inspiral_fir:1562`) on a **healthy** node (TWIG, shard 0004, 3-IFO):

```
coarse_gen=4.1(0%)  ref_setup=27.6(2%)  batch_snr=54.6(4%)
threshold=410.9(33%)  [thr_call=261.0(21%) thr_decode=149.8(12%)]
coherent=678.1(55%)  cluster=54.5(4%)  finalize=2.4(0%)
```

- **`coarse_gen` = 0–2% on every node.** The coarse TaylorF2 regeneration is fully
  hidden: it is offloaded to a forked `coarse_pool` and prefetched `2×nworkers` ahead
  of the main loop (`pycbc_multi_inspiral_fir:1368-1408`), overlapping with GPU work.
  So *caching coarse templates across segments would buy ~nothing.* (The `Coarse
  N/960` log cadence is NOT coarse-gen time — each line covers all the threshold +
  coherent work for that group's fine templates, so on trigger-heavy segments it
  advances slowly even though coarse-gen itself stays ~0%.)

## What IS the bottleneck

**`coherent` (55%) + `threshold` (33%) = ~88% of per-shard wall time, both
O(trigger volume).** On noisy O3 data with `--sngl-snr-threshold 4.0`, ~every fine
template rings, so:

1. **`threshold` (33%)** — `threshold_only(out_pool[...], sngl_snr_threshold)` over
   every fine template's reconstructed SNR series, per (segment, detector)
   (`pycbc_multi_inspiral_fir:1496`). `thr_call` (21%) is the on-device threshold;
   `thr_decode` (12%) is the host-side split of crossings per template. Cost grows
   with `n_fine × series_len × n_seg × n_ifo` plus the number of crossings.
2. **`coherent` (55%)** — `process_tile_coherent_batched(...)`
   (`pycbc_multi_inspiral_fir:1518` → `pycbc/events/coherent_batch.py`): coincidence,
   coherent SNR, null, auto-χ² reweight, `--newsnr-threshold` cut, accumulate. Runs
   on the coincident crossings from step 1.

Per-shard wall ≈ 20 min for a mid-size shard (0004); shard 0001 (496k fine
templates) is the long pole. A full 3-IFO segment is ~3–5 h on a healthy GPU →
540 segments × ~4 h / ~6–8 healthy GPUs ≈ **~2 weeks**. To get to *days*, the 88%
must come down.

---

## Hard constraint (read before touching thresholds)

**`--sngl-snr-threshold` cannot be raised above ~4.0.** At the GW190814 event time
(segment 540) **only L1+V1 are on** (H1 is in a DATA gap), and V1's single-detector
SNR is ~4.2. Raising the single-detector threshold past ~4.0 drops V1 → the event
falls below the 2-detector coincidence requirement → **we lose our own validation
event.** So the `threshold` stage's input volume is essentially locked by the need
to keep V1's marginal contribution. (Lowering q is also off the table per prior
decision.)

This is why the volume is intrinsically high and must be attacked *downstream*
(cheaper coherent math, earlier clustering, leaner output) rather than by a blunt
SNR-threshold raise.

---

## Step 1 (do this first): localise the 55%

The `coherent` sub-steps are only profiled under an env flag — they were all 0% in
the production logs because it was off. Re-run **one heavy shard** with it on:

```
MIFIR_COH_PROFILE=1  (and optionally MIFIR_COH_BATCH=1, the default)
# re-run e.g. seg 328 shard 0001 (the 32 h monster) or any 3-IFO shard 0001
```

It emits `coherent_tile_segment internals (s): coh_coinc=… coh_coincsnr=… coh_proj=…
coh_cohsnr=… coh_null=… coh_chisqrw=… coh_accum=…` (`pycbc_multi_inspiral_fir:1577`,
`coherent_batch.cohb.PROF`). **Without this breakdown we are optimising blind** —
it tells us whether the 55% is the coincidence search, the per-coincidence coherent
projection, the auto-χ² reweight, or the accumulate/host-pull. Also check the
already-logged `threshold_only internals` line for the thr_call split.

### Where to profile (concrete reproducer + baselines)

Everything below is on disk now — point the agent here:

- **Baseline `PROFILE wall` numbers (the "before"):** `ssm-bilby-maps/logs/gw190814_*.err`
  (88 files), `grep 'PROFILE wall'`. Heaviest 3-IFO shard-0001 cases to study:
  `gw190814_RITA-GPU_327.err` (`threshold=8996 s`), `gw190814_TWIG-GPU_26.err`
  (`8022 s`), `gw190814_MIKO_446.err`/`_449.err` (~5200 s).
- **Preserved frame caches + per-shard baseline triggers:**
  `…/scratch/gw190814/SN2019npv/nsbh_gw190814_seglen2048_preopt/`
  (166 `cache_seg*_{H1,L1,V1}.lcf`, 63 `triggers_*_shard0001.hdf`). Event-recovery
  baseline: `…/nsbh_gw190814_acrec/`.
- **Canonical heavy case:** **segment 328**, `1247555613–1247584405`, H1L1V1
  (the 32 h monster; baseline trigger file = 254 MB / 3.4 M triggers).

Self-contained reproducer (GPU node required; `MIFIR_MAX_COARSE=20` → ~1–2 min;
paths already point at the stash). This is the exact production command for seg 328
shard 0001 with the profiling knobs prepended and output redirected to scratch:

```bash
PRE=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_seglen2048_preopt
BANK=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsbh_gw190814/fir
MIFIR_MAX_COARSE=20 MIFIR_COH_PROFILE=1 \
pycbc_multi_inspiral_fir --instruments H1 L1 V1 --trigger-time 1249852257 \
  --ra '0.23360567520586567 rad' --dec '-0.4159635674658764 rad' \
  --bank-file $BANK/ratio_shard_0001.hdf \
  --gps-start-time 1247555613 --gps-end-time 1247584405 \
  --channel-name H1:GWOSC-4KHZ_R1_STRAIN L1:GWOSC-4KHZ_R1_STRAIN V1:GWOSC-4KHZ_R1_STRAIN \
  --frame-cache H1:$PRE/cache_seg328_H1.lcf L1:$PRE/cache_seg328_L1.lcf V1:$PRE/cache_seg328_V1.lcf \
  --sample-rate 2048 --strain-high-pass 10 --pad-data 8 --segment-length 2048 \
  --segment-start-pad 560 --segment-end-pad 17 --low-frequency-cutoff 20 \
  --autogating-threshold 100 --autogating-cluster 0.5 --autogating-width 0.25 \
  --autogating-taper 0.25 --autogating-pad 0 \
  --psd-estimation median --psd-segment-length 32 --psd-segment-stride 8 --psd-num-segments 29 \
  --sngl-snr-threshold 4.0 --nifo-sngl-snr-threshold 2 \
  --autochi-number-points 50 --autochi-stride 2 --autochi-two-phase \
  --newsnr-threshold 6 --chisq-bins 0 \
  --cluster-method window --cluster-window 0.1 --approximant TaylorF2 --order 7 \
  --fir-length 4096 --batch-size 64 --fir-coarse-workers $(($(nproc)-2)) \
  --template-normalization-method precalculated_sigma --processing-scheme cuda \
  --output /tmp/prof_seg328_shard0001.hdf --verbose
```

Get a GPU first (e.g. `salloc -p TWIG-GPU -N1 -c16 --gres=gpu:1 -t 0:30:00`) and run
the same env on the dev pycbc (`PYTHONPATH=/hildafs/home/xhall/GitHub/pycbc`, as the
submit script sets up). **Diff caveat for Test 1:** `MIFIR_MAX_COARSE=20` only writes
the first 20 coarse groups, so compare **OLD-code vs NEW-code both at
`MIFIR_MAX_COARSE=20`** (two fresh runs) — the full `…_preopt/` files (all 960 groups)
are the reference for the *final* full-shard re-time, not the quick diff.

---

## The fix, specified

Confirmed in the kernel: `process_tile_coherent_batched` runs the
"memory-bound O(n_coinc) core" — coincident SNR → coherent SNR → null → χ²-reweighted
newsnr — over **every** coincident trigger, and only **then** applies the
`--newsnr-threshold` cut + scatter (`coherent_batch.py`, the elementwise kernels at
:272+ / :340+; comment "the cheap null/newsnr/reweight + the threshold cuts + the
scatter" at :288). So the cut today is a *post-compute filter*: it shrinks output, not
the O(n_coinc) work. The fix is to make the (already cheap) auto-χ² prune **before**
the coherent kernel. Two coupled changes in `bin/pycbc_multi_inspiral_fir` +
`pycbc/events/coherent_batch.py`:

**(a) Cluster single-detector triggers before coincidence.** After `threshold_only`
(`:1496`) yields the raw SNR>`sngl-snr` crossings, collapse them per template to
one-per-ringdown (a `--cluster-window`-width time cluster on the *single-detector*
crossings) *before* they enter coincidence. Today the crossings reach the coherent
stage largely unclustered, so n_coinc is far larger than the physics needs.

**(b) Single-detector auto-χ²/newsnr pre-filter before coincidence.** Compute the
cheap auto-χ² per clustered single-detector trigger (the existing
`auto_chisq_at_triggers` math) and drop triggers below a **loose single-detector
floor** — NOT the network `--newsnr-threshold`.

> **CRITICAL semantics (this is where it can break sensitivity).** A coherent search
> combines *sub-threshold* single-detector triggers into a louder *network*
> statistic. So the single-detector pre-filter must be **loose enough that it never
> removes a trigger that could survive the final network cut.** It is a junk
> pre-filter (kills near-`sngl-snr`-floor crossings with huge auto-χ²), NOT a
> replacement for the network `--newsnr-threshold` cut — that stays exactly where it
> is, unchanged. Set the single-det floor well below the network threshold
> (e.g. single-det newsnr ≳ 4–4.5 after reweight) and **verify the final network
> survivors are unchanged** (Tests below). Do **not** instead raise
> `--sngl-snr-threshold`: at the event only L1+V1 are on and V1's SNR is ~4.2, so
> anything above ~4.0 loses GW190814 (constraint above).

Net effect: coincidence + the coherent kernel see O(1-per-ringdown survivors) instead
of every crossing → the 55% `coherent` and much of the 33% `threshold` collapse, with
**identical final candidates**. (Secondary: `thr_decode` host bookkeeping
`:1502-1511` can be vectorised/kept on-device if it still shows; the coherent math is
already batched on-device, so *volume reduction*, not kernel tuning, is the lever.)

---

## Quick verification tests (seconds–minutes, NOT hours)

The earlier validation ran whole shards (hours) and only exercised the two *lightest*
shards (0, 2) — which is exactly why it looked "feasible" and hid that shard 1 (496k
templates) on noisy 3-IFO data costs hours. Don't repeat that. Iterate with
**`MIFIR_MAX_COARSE=N`**, which processes only the first N of 960 coarse groups
(`pycbc_multi_inspiral_fir:1378`): N≈20 turns a multi-hour shard into ~1–2 min while
exercising the full threshold → coincidence → coherent → cut path. Run each test on a
GPU node (TWIG); baselines for diffing live in `nsbh_gw190814_seglen2048_preopt/`
(pre-opt partial run) and `nsbh_gw190814_acrec/` (event recovery).

**Test 1 — result preservation (MUST PASS; this is the whole point).** One noisy
3-IFO segment, **shard 0001**, `MIFIR_MAX_COARSE=20`. Run pre-filter **OFF** (current)
then **ON** (new), identical `--newsnr-threshold`. Assert the **final network
survivors are identical**: same `network/template_id` + `end_time`, and
`coherent_snr`/`reweighted_snr` equal to float tolerance (~1e-4). If any survivor is
lost → the single-det floor is too tight, lower it. This proves the optimisation only
dropped triggers that would have been cut anyway. (~2 min per side.)

**Test 2 — speedup is real.** Same case, diff the per-shard `PROFILE wall` line OFF vs
ON, and with `MIFIR_COH_PROFILE=1` the `coherent_tile_segment internals`. Expect the
coincident-trigger count and the `coherent` + `threshold` wall to drop sharply, while
`coarse_gen`/`batch_snr` are ~unchanged. Record before/after %s in the PR.

**Test 3 — event recovery (sensitivity guard).** The event segment
(L1+V1, `1249850907–1249854004`), **`VAL_SHARDS=0`** only (~6 min) → GW190814 must
still come back at **coherent ≈ 19, reweighted ≈ 13.46** (match `nsbh_gw190814_acrec/`
baseline). This is the case most at risk — the event leans on V1's marginal ~4.2
single-det SNR, so an over-tight pre-filter degrades it here first. shard 0 is light,
so this is cheap to run every iteration.

**Test 4 — unit test (committed regression).** Extend
`test/test_multi_inspiral_fir.py`: synthetic single-detector trigger with low
single-det newsnr that coincides into a network trigger above `--newsnr-threshold`;
assert the pre-filter **keeps** it (never prunes a contributor to a surviving network
candidate). Pairs with the existing `test_auto_chisq_matches_brute` /
`test_parallel_coarse_matches_serial`.

**Gate:** only relaunch the full search once **Test 1 + Test 3 pass** (identical
survivors AND event recovered) and **Test 2** shows the speedup. Then re-time one full
heavy shard 0001 (no `MIFIR_MAX_COARSE`) on a healthy node to get the true new
per-segment cost before committing the 540-segment run.

See `CHISQ_SCALABLE_CUTOFF_HANDOFF.md` (the auto-χ² veto + cutoff this builds on) and
memory `project-gw190814-sn2019npv`.
