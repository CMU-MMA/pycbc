# Handoff: 3-detector GPU coherent-math kernel for `pycbc_multi_inspiral_fir`

**Branch:** `fir-coherent-ndet` (continues `COHERENT_BATCHING.md`).
**Goal:** the batched coherent combine runs its math **on GPU for 2 detectors
only**; 1- and 3-detector networks fall back to the **host** coherent math. For a
directed search that is heavily 3-detector, the host path is now the dominant
cost. Extend the on-device kernel to **3 detectors** so the triple-coincident
livetime is GPU-accelerated like the 2-detector case.

---

## TL;DR

- The fused gather + coincident/coherent/null/reweight kernel (`coh_gather_
  bilinear`, a fixed **two-pool** 2×2 bilinear) is dispatched only when
  `nifo == 2`. `nifo in {1,3}` take the detector-general **host** math
  (`coherent_batch.py:591`).
- **Benchmark (this branch, A100, shard 0 = 86,227 templates, real O3 segment):**

  | network | math | shard wall | rate | coherent-math % |
  |---|---|---|---|---|
  | 2-IFO (L1V1) | **GPU** | 192 s (seg 2048) | **449 templ/s** | 29 % |
  | 3-IFO (H1L1V1) | **host** | 5329 s (seg 4096) | **16 templ/s** | **92 %** |

  Normalised for segment length, the 3-detector host path is **~14–28× slower**,
  and the profile is **92 % coherent math** — the exact host bottleneck the GPU
  kernel removes for 2 detectors.
- **Why it matters:** the SN2019npv/GW190814 directed search has 48.97 d of
  DQ-clean ≥2-IFO livetime, of which **24.35 d is triple-coincident**. At 16
  templ/s that half costs **~21,000 GPU-hours** (vs ~760 for the 2-IFO half) —
  the search is infeasible as-is. A 3-detector GPU kernel collapses it to
  **~760 GPU-hr**, i.e. whole-search **~1,500 GPU-hr / ~1–2 weeks parallelised**
  instead of years.

This is a well-bounded port: the host `nifo == 3` math is the bit-identical
reference, the 3rd detector's SNR pool is already on-device, and the parity
harness already exists.

---

## What's already in place (no change needed)

- **Coincidence:** `coherent_tile_segment` already does the 3-detector
  coincidence via `coh.get_coinc_indexes` (general `np.unique`, O(n log n) — not
  the O(n²) catastrophe). Cheap; leave on host.
- **Projection:** `build_projection_matrices(...)` returns `(K, nifo, nifo)` for
  any nifo — for 3 detectors it is already a real symmetric `(K, 3, 3)`
  ('standard' projection). Just `.reshape(K, 9)`.
- **Device pools:** `device_pools` is a dict keyed by instrument
  (`coherent_batch.py:610-611` uses `device_pools[i0]`, `device_pools[i1]`). The
  **third** detector's pool `device_pools[i2]` is already resident on the GPU —
  no new host→device transfer.
- **Null / reweight params** (`null_min`, `null_grad`, `null_step`, the cut
  cascade at `:617-622`) are detector-count-independent — reuse verbatim.

So only the **math kernel** and its **dispatch** need to change.

---

## The fix

### 1. New kernel `coh_gather_bilinear_3det`
Mirror `_get_coh_math_kernel` (`coherent_batch.py:91-133`) with a **third pool**
and the **3×3** bilinear. Projection is row-major `(K,3,3)` → `b = tlab[i]*9`.

```c
// pools/indices: pool0..pool2, gidx0..gidx2 ; proj is K*9 ; b = tlab[i]*9
pycbc::complex<float> s0 = pool0[gidx0[i]], s1 = pool1[gidx1[i]], s2 = pool2[gidx2[i]];
float s0r=s0.real(),s0i=s0.imag(), s1r=s1.real(),s1i=s1.imag(), s2r=s2.real(),s2i=s2.imag();
float rcoinc = sqrtf(s0r*s0r+s0i*s0i + s1r*s1r+s1i*s1i + s2r*s2r+s2i*s2i);
rho_coinc[i] = rcoinc;
int b = tlab[i]*9;
float P00=proj[b],  P01=proj[b+1],P02=proj[b+2],
      P10=proj[b+3],P11=proj[b+4],P12=proj[b+5],
      P20=proj[b+6],P21=proj[b+7],P22=proj[b+8];
// sp_j = sum_k conj(s_k) * P[j][k]   (P real; conj negates the imag part)
float sp0r = s0r*P00 + s1r*P01 + s2r*P02, sp0i = -(s0i*P00 + s1i*P01 + s2i*P02);
float sp1r = s0r*P10 + s1r*P11 + s2r*P12, sp1i = -(s0i*P10 + s1i*P11 + s2i*P12);
float sp2r = s0r*P20 + s1r*P21 + s2r*P22, sp2i = -(s0i*P20 + s1i*P21 + s2i*P22);
// rho_coh2 = sum_j sp_j * s_j
float r2r = sp0r*s0r - sp0i*s0i + sp1r*s1r - sp1i*s1i + sp2r*s2r - sp2i*s2i;
float r2i = sp0r*s0i + sp0i*s0r + sp1r*s1i + sp1i*s1r + sp2r*s2i + sp2i*s2r;
float rcoh = sqrtf(sqrtf(r2r*r2r + r2i*r2i));
rho_coh[i] = rcoh;
// null + reweight + out_s* : identical to the 2-det kernel, with out_s2 added.
```
The null (`:118-121`) and reweight (`:122-129`) blocks are copied **verbatim**;
add `out_s2[i] = s2;`. Cache it in a second slot of `_coh_math_kernel_cache`
(or key the cache by nifo).

### 2. New driver `coherent_math_gpu_3det`
Clone `coherent_math_gpu` (`:136-180`) with `pool0..pool2`, `gidx0..gidx2`,
returning `(s0, s1, s2, rho_coinc, rho_coh, null, reweighted)`. **Keep the
`range=slice(0, n, 1)` launch bound** (`:170-178`) — without it ElementwiseKernel
sizes the launch from `pool0` (K·L) and reads the n-length index/output arrays
out of bounds.

### 3. Dispatch (`coherent_tile_segment`, `:591`)
Replace the 2-only guard with a 2-or-3 branch:

```python
if device_pools is not None and projection == 'standard' and nifo in (2, 3):
    insts = instruments[:nifo]
    gidx = [(tlab * pool_len + det_frame_flat[ifo]).astype(np.int32) for ifo in insts]
    proj_flat = build_projection_matrices(
        f_plus, f_cross, sigma_k, instruments, projection='standard'
    ).reshape(K, nifo * nifo)
    if nifo == 2:
        s_h0, s_h1, rho_coinc, rho_coh, null, reweighted = coherent_math_gpu(
            device_pools[insts[0]], device_pools[insts[1]], gidx[0], gidx[1],
            proj_flat, tlab, null_min, null_grad, null_step)
        snr_flat[0], snr_flat[1] = s_h0, s_h1
    else:  # nifo == 3
        s_h0, s_h1, s_h2, rho_coinc, rho_coh, null, reweighted = coherent_math_gpu_3det(
            device_pools[insts[0]], device_pools[insts[1]], device_pools[insts[2]],
            gidx[0], gidx[1], gidx[2], proj_flat, tlab, null_min, null_grad, null_step)
        snr_flat[0], snr_flat[1], snr_flat[2] = s_h0, s_h1, s_h2
    # ... the existing AND-mask cut cascade (:617-632) is nifo-agnostic, unchanged
```
The cut cascade (`:617-632`), scatter, and EventManager accumulation downstream
are detector-count-independent — no further change.

> `nifo == 1` stays on the host: it is the degenerate single-detector case
> (`:662`) with no coherent projection or null — not worth a kernel.

---

## Parity validation (the math must match the host to ~1e-5)

The GPU path is **not** bit-for-bit vs host — it is float32 with FMA, agreeing to
**~1e-5** (the 2-det Gate A spec, matching FIR-CUDA-vs-CPU). The 3-det kernel must
hit the same bar against the **host `nifo == 3` reference** (the `else` branch at
`:633`, which is already the detector-general truth).

1. **Unit (`test/test_multi_inspiral_fir.py`, `TestCoherentBatch`):** add
   `test_coherent_batch_3det_matches_serial` — random K templates, 3 detectors,
   ±null cut, compare GPU-3det vs host-3det for `rho_coinc/rho_coh/null/
   reweighted/coinc_idx/per-det SNRs` to rtol ~1e-5. Mirror the existing 2-det
   `test_coherent_batch_matches_serial`.
2. **A/B on real data:** extend the existing `ndet` GPU A/B gate (the run that
   produced "ndet-three PASS", job 984387) to assert the **device** path now
   engages for nifo=3 — the log line should flip from
   `"On-device math: off (host)"` to on-device — and that triggers match the host
   run (counts identical, max rel ≤ ~1e-5), as `run_coh_gate.sbatch` already does
   for 2 det. Use `REF_MAX_COARSE=2` so the per-template reference finishes on a
   loud shard.
3. **Throughput (Gate C):** re-run the 3-IFO benchmark used here — the directed
   `gw190814/submit_pygrb_gw190814.sh` with `BENCH_START=1243990000
   BENCH_END=1243996000 SEG_LEN=4096 OUT_TAG=_bench3` on a triple segment. Target:
   shard 0 (86,227 templ) drops from **5329 s → a few hundred s**; coherent-math %
   from 92 % to small. That confirms ~16 → ~hundreds templ/s.

---

## Gotchas

- **Launch bound** (`range=slice(0, n, 1)`) — see driver note above.
- **Projection symmetry / index order:** `sp_j = Σ_k conj(s_k)·P[j][k]` with P
  row-major `(K,3,3)`. P is symmetric so the orientation is forgiving, but keep
  the 2-det convention exactly so the unit test passes first try.
- **float32 throughout** the kernel (as the 2-det one) — do not promote to double
  or the ~1e-5 agreement target shifts.
- **`instruments` order:** must stay `sorted(sigma.keys())` (the host math relies
  on it, `:488`); `gidx`/`proj`/`snr_flat` rows all index in that order.
- **Kernel cache:** key `_coh_math_kernel_cache` by `(scheme_state, nifo)` so the
  2- and 3-pool kernels don't collide.
- `pycbc_multi_inspiral_fir` already builds `device_pools` for all instruments;
  confirm the 3rd pool is populated for nifo=3 segments (it is, since pools are
  per-detector) — no driver change expected, but assert it's not `None`.

---

## Files

```
pycbc/events/coherent_batch.py     kernel (coh_gather_bilinear_3det) + driver
                                   (coherent_math_gpu_3det) + dispatch (:591)
test/test_multi_inspiral_fir.py    TestCoherentBatch: 3-det GPU-vs-host parity
test/multi_inspiral_fir/run_coh_gate.sbatch   extend the ndet A/B to assert
                                   on-device engagement + identity for nifo=3
```

## Expected payoff

3-IFO coherent math GPU-accelerated → triple-coincident half of the directed
search **~21,000 → ~760 GPU-hr**; whole 70-day search **~1,500 GPU-hr**,
~1–2 weeks across ~8 GPUs. This is the last engine blocker for the SN2019npv ×
GW190814 run (see `ssm-bilby-maps/docs/gw190814_dq_segments_HANDOFF.md` for the
search-side state; everything else there is validated).
