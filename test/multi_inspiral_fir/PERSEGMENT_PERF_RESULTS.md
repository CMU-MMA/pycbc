# Results: per-segment FIR perf — Step 1 (rho_coh pre-cut)

**Branch:** `fir-coherent-ndet`. Supersedes the cost hypothesis in
`PERSEGMENT_PERF_HANDOFF.md` with measured numbers.

## What the profile actually showed (the handoff's hypothesis was wrong)

Baseline, seg 328 shard 0001, `MAX_COARSE=20`, 3-IFO H1L1V1, `MIFIR_COH_PROFILE=1`
(job 1044594):

```
PROFILE wall: coherent=188.2(59%) threshold=74.6(24%) batch_snr=34.4(11%) cluster=15.3(5%)
coherent internals: cb_autochisq=121.9  cb_coinc=52.5 (cb_search=45.3 + cb_filter=7.1)
                    cb_gpu_math=9.1  cb_scatter=1.8  cb_gpu_cut=0.7
```

The dominant cost is the **auto-chi-square (cb_autochisq = 121.9 s = 65% of
`coherent`)**, NOT the coincidence search (45 s) or the coherent GPU kernel (9 s).
The handoff guessed coincidence + coherent math; it's the auto-chi-square, run on
every coincidence-survivor before the `--newsnr-threshold` cut.

## The fix (implemented + validated): rho_coh pre-cut

`coherent_batch.coherent_tile_segment(..., newsnr_precut=T)` drops coincident
triggers with `rho_coh <= T` BEFORE the auto-chi-square, where `T =
--newsnr-threshold`. Bit-identical: the reweighted network SNR is
`reweight_snr_by_null(newsnr(rho_coh, ...), ...) <= rho_coh` (both steps
non-increasing), so any trigger that clears the driver's later
`reweighted_snr > T` cut already has `rho_coh > T`; the pre-cut just moves that cut
earlier (and both run before clustering). Driver wires `newsnr_precut =
args.newsnr_threshold`, env `MIFIR_RHOCOH_PRECUT=0` disables it (A/B only).
Files: `pycbc/events/coherent_batch.py`, `bin/pycbc_multi_inspiral_fir`.

- **Unit** (`test_newsnr_precut_bit_identical`, CPU): pre-cut dropped 266
  sub-threshold triggers, kept 1112 final survivors, all bit-identical; the
  existing coherent-batch parity tests still bit-identical.
- **Test 1 (e2e, job 1044598)**: OFF vs ON on the real heavy 3-IFO seg328,
  `compare_triggers_identical.py` → **PASS**, 76 datasets identical, A=B=33761
  network triggers. (Guarantees event recovery: the loud event sits far above
  T=6, so it's in the identical survivor set.)

## Speedup (Test 2): real but modest, ~17%

| metric              | OFF    | ON     |
|---------------------|--------|--------|
| per-shard wall      | 345 s  | 285 s  | (-17%)
| coherent            | 188.4  | 142.8  |
| cb_autochisq        | 121.7  | 76.9   | (-37%)
| cb_search (coinc)   | 45.4   | 45.2   |
| threshold           | 73.9   | 74.3   |

The auto-chi-square fell only 37%, not ~100%. **seg 328 is glitch-saturated**:
33761 network triggers survive even at `--newsnr-threshold 6`, so a large fraction
of coincident triggers genuinely have `rho_coh > 6`. The auto-chi-square is what
vetoes those glitches (huge auto-chi-square -> reweighted < 6 -> cut); the pre-cut
cannot drop them (their coherent SNR really is high) -- it only removes the
low-rho_coh tail. Net win is correct, safe, and free, but not sufficient alone.

## Remaining cost (ON profile), all now comparable — no single silver bullet

1. cb_autochisq = 76.9 s (27%)  — auto-chi-square still #1
2. threshold    = 74.3 s (26%)  — thr_call 47.9 (on-device) + thr_decode 26.4 (host)
3. cb_search    = 45.2 s (+cb_filter 7) = 52 s (18%) — per-template coincidence
4. batch_snr    = 34.3 s (12%)

Per-shard 345->285 s ~ weeks->~11.6 days; not yet "days".

## Next levers (a fork — cost vs bit-identicality)

- **(A) GPU auto-chi-square kernel** — fuse the window gather + chi-square math
  into an ElementwiseKernel (mirroring `coherent_math_gpu`). Bit-identical to
  ~1e-5 (float32). Attacks the #1 cost (77 s) without touching the trigger set.
  Medium implementation.
- **(B) Cluster coincident triggers before the auto-chi-square** (on rho_coh /
  coherent newsnr). Large cut to cb_autochisq AND cb_search, but only
  result-preserving to tolerance (the rho_coh cluster winner can differ from the
  reweighted winner), so needs the empirical Test 1 (~1e-4) + Test 3 event-recovery
  gates and carries sensitivity risk at the margins.
- **(C) threshold / coincidence** — thr_decode host split (26 s) can stay
  on-device/vectorised; cb_search is already a timsort merge.

Recommendation: (A) first — biggest single bit-identical win left. Then re-profile
and decide on (B)/(C).

## Update: (B) tried and REJECTED, (A) shipped

**(B) pre-cluster on rho_coh — REJECTED (sensitivity).** Implemented behind
`MIFIR_PRECLUSTER` (left dormant, default off). Cuts cb_autochisq 77->18 s
(per-shard 285->224), but FAILS the gates: the GW190814 event reweighted SNR
degraded 13.46->13.23 and 14/30 loud seg328 triggers shifted. Root cause is
fundamental, not a bug: the pre-cluster ranks on rho_coh but the final cluster
ranks on the auto-chi-square-reweighted SNR -- within the event window the
highest-coherent sample (19.14) is NOT the highest-reweighted one (19.01/13.46),
so top-1 keeps the wrong sample. No cheap ranking proxy avoids this. Validated by
`run_precluster_validate.sbatch` (job 1044634).

**(A) GPU auto-chi-square kernel — SHIPPED (bit-identical to ~1e-5).**
`auto_chisq_tile_kernel` / `auto_chisq_gpu` in coherent_batch.py: fuses the per-lag
window gather + the two-phase chi-square reduction into one device pass per
detector (mirrors coherent_math_gpu); only the (T,) result leaves the device.
Default on; `MIFIR_AUTOCHISQ_GPU=0` falls back to the legacy gather+host path.
- Unit (`test_auto_chisq_gpu_matches_host`, CUDA): 172 template-cases vs host to ~1e-4.
- e2e seg328 (job 1044683): OFF-vs-ON by (template_id,end_time) 33761/33761 matched,
  |dcoh|max=0, |drew|max=1.4e-6.
- e2e event: 58072/58072 matched, loudest coh 19.0111 / rew 13.4633 (== acrec
  baseline), |drew|max=4.5e-5.
- Speedup: cb_autochisq 76.9 -> 11.2 s (6.9x); coherent 143 -> 76 s; per-shard
  285 -> ~218 s.

### Cumulative (both bit-identical levers, heavy seg328 shard0001, MAX_COARSE=20)
| stage                     | per-shard | coherent | cb_autochisq |
|---------------------------|-----------|----------|--------------|
| original                  | 345 s     | 188      | 122          |
| + rho_coh pre-cut         | 285 s     | 143      | 77           |
| + GPU auto-chi-square      | ~218 s    | 76       | 11           |

~37% off per-shard, all bit-identical to ~1e-5. ~2 weeks -> ~9 days.

### Remaining bottlenecks (after A), the next fork
1. threshold = 74 s (thr_call 48 on-device + thr_decode 26 host split)
2. cb_coinc = 52 s (cb_search 45, the per-template coincidence) -- now the top
   coherent cost; only reducible by thinning single-det crossings BEFORE
   coincidence (the risky single-det path) or a smarter coincidence.
3. batch_snr = 34 s
No single silver bullet remains; further gains are a grind across threshold +
coincidence, with diminishing safe (bit-identical) headroom.

## Threshold stage (74 s) -- investigated, clean fusion ENV-BLOCKED

Real breakdown (MIFIR_THR_PROFILE=1, seg328 MAX_COARSE=20):
```
threshold = 74 s = thr_call 47.8 (kernel 36.7 mask+scan+scatter + copy 10.5 D->H)
                 + thr_decode 26.4 (host crossing split), 25920 calls
```
The clean bit-identical fix is to fuse predicate + prefix-sum + compacting scatter
into ONE pass (vs the current 3 passes: mask -> ExclusiveScanKernel -> scatter).
That needs `GenericScanKernel` (input_expr/output_statement) -- which is a
**PyOpenCL** API and does **NOT exist in ANY PyCUDA version** (confirmed against
pycuda master; pycuda.scan ships only Inclusive/ExclusiveScanKernel). pycbc's CUDA
scheme uses pycuda, so upgrading pycuda gains nothing -- do NOT modify the shared
ssm_pipeline env for this. A fused attempt was implemented, hit
`ImportError: GenericScanKernel`, and was reverted (threshold_cuda.py == HEAD).

Remaining threshold options: (i) hand-write a multi-block scan + compacting-scatter
CUDA kernel (the GenericScanKernel equivalent) -- bit-identical if correct but a
risky hand-rolled parallel primitive for ~thr_call kernel 37->~20 s (~8% per-shard);
(ii) safe micro-opts (squared-norm mask drops the per-sample sqrt; combine the two
D->H copies) -- a few %; (iii) stop. The copy (10.5 s) + host decode (26.4 s) are
largely intrinsic (crossings must reach the host for coincidence).

## Bottom line
Two bit-identical levers shipped (~37% per-shard, ~2 weeks -> ~9 days), fully
validated. The next stage (threshold) has no clean safe big win in this
environment. Recommendation: relaunch the 540-segment search with the current
wins; pursue the hand-written threshold kernel only if ~8% more justifies the risk.
