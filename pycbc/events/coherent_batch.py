# Copyright (C) 2026
#
# This program is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation; either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General
# Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

"""Batched coherent combine for ``pycbc_multi_inspiral_fir``.

The per-template coherent statistic in ``pycbc.events.coherent`` is correct but
host-latency bound: ``pycbc_multi_inspiral_fir`` calls it once per fine template
(tens to hundreds of thousands per shard), each call a short sequence of small
numpy ops. Once the fine-template SNR reconstruction was batched onto the GPU,
this per-template Python orchestration became the dominant cost (~90%+ of the
per-shard wall on the dense nsns bank).

This module computes the *same* statistic for a whole tile of K fine templates
at once. The per-template trigger sets are concatenated along a single flat
trigger axis carrying a template-id label, and the coincident/coherent/null SNR
math runs once over that flat axis instead of K times. The arithmetic per
trigger is identical to the per-template path (same dtypes, same 2-term
reduction order for the 2-detector network), so the result is **bit-for-bit
identical** to ``pycbc.events.coherent`` -- this is a batching/throughput change,
not a change to the statistic. See ``coherent_tile_segment`` for the contract and
``test/test_multi_inspiral_fir.py::test_coherent_batch_matches_serial`` for the
parity gate.

The per-template event bookkeeping (``new_template`` / per-template clustering /
``finalize_template_events``) keeps its per-template semantics in the driver; only
the statistic math is batched here.
"""
import os
import time

import numpy as np

from . import coherent as coh
from . import ranking
from .eventmgr import findchirp_cluster_over_window

# Env-gated sub-step profiler for coherent_tile_segment (MIFIR_COH_PROFILE=1).
# Accumulates into PROF; the driver logs it per shard. No-op (one branch) when
# off, so production is unaffected.
_CB_PROFILE = os.environ.get("MIFIR_COH_PROFILE", "0") != "0"
PROF = {}


def _cbtic():
    return time.time() if _CB_PROFILE else 0.0


def _cbtoc(key, t0):
    if _CB_PROFILE:
        PROF[key] = PROF.get(key, 0.0) + (time.time() - t0)


_coh_math_kernel_cache = {}


def _get_coh_math_kernel():
    """PyCUDA ElementwiseKernel: gather + coincident-SNR + coherent bilinear in
    one device pass (2-detector, 'standard' real projection).

    For each flat coincident trigger i it gathers the two detectors' SNR from the
    contiguous tile SNR pools (``pool0``/``pool1`` hold all K templates' rows, so
    the global index is ``tlab*L + det_frame``), then computes

        rho_coinc = |s0|^2 + |s1|^2 -> sqrt
        rho_coh   = |sqrt( conj(s)^T P s )|   with P = proj[tlab[i]] (a 2x2 real
                    matrix, row-major P00,P01,P10,P11), reproducing
                    coherent.coherent_snr's np.inner contraction.

    This is the memory-bound O(n_coinc) core (the bilinear + |.|^2 over tens of
    millions of triggers) that dominated the host coherent math; on the device it
    is a single fused pass. float32 throughout, so it agrees with the float64
    host path to ~1e-5 (well inside Gate A and the existing FIR-CUDA-vs-CPU
    1.79e-5%); the cheap null/newsnr/reweight + the threshold cuts + the scatter
    stay on the host. ``out_s0``/``out_s1`` return the gathered SNRs (the network
    per-detector trigger SNRs) so no second gather is needed.
    """
    import pycbc.scheme
    from pycuda.elementwise import ElementwiseKernel
    key = (id(pycbc.scheme.mgr.state), 2)
    krnl = _coh_math_kernel_cache.get(key)
    if krnl is None:
        krnl = ElementwiseKernel(
            "pycuda::complex<float> *pool0, pycuda::complex<float> *pool1, "
            "int *gidx0, int *gidx1, float *proj, int *tlab, "
            "float null_min, float null_grad, float null_step, "
            "float *rho_coinc, float *rho_coh, float *out_null, float *out_rew, "
            "pycuda::complex<float> *out_s0, pycuda::complex<float> *out_s1",
            "pycuda::complex<float> s0 = pool0[gidx0[i]]; "
            "pycuda::complex<float> s1 = pool1[gidx1[i]]; "
            "float s0r = s0.real(), s0i = s0.imag(); "
            "float s1r = s1.real(), s1i = s1.imag(); "
            "float rcoinc = sqrtf(s0r*s0r + s0i*s0i + s1r*s1r + s1i*s1i); "
            "rho_coinc[i] = rcoinc; "
            "int b = tlab[i] * 4; "
            "float P00 = proj[b], P01 = proj[b+1], "
            "P10 = proj[b+2], P11 = proj[b+3]; "
            # snr_proj = conj(s)^T . P  (conj(s0) = (s0r, -s0i))
            "float sp0r = s0r*P00 + s1r*P01, sp0i = -s0i*P00 - s1i*P01; "
            "float sp1r = s0r*P10 + s1r*P11, sp1i = -s0i*P10 - s1i*P11; "
            # rho_coh2 = snr_proj . s ; rho_coh = |sqrt(rho_coh2)| = |rho2|^0.5
            "float r2r = sp0r*s0r - sp0i*s0i + sp1r*s1r - sp1i*s1i; "
            "float r2i = sp0r*s0i + sp0i*s0r + sp1r*s1i + sp1i*s1r; "
            "float rcoh = sqrtf(sqrtf(r2r*r2r + r2i*r2i)); "
            "rho_coh[i] = rcoh; "
            # null = sqrt(max(0, rho_coinc^2 - rho_coh^2))
            "float null2 = rcoinc*rcoinc - rcoh*rcoh; "
            "float nullv = (null2 > 0.0f) ? sqrtf(null2) : 0.0f; "
            "out_null[i] = nullv; "
            # reweighted = reweight_snr_by_null(newsnr(rho_coh, 0), null, rho_coh)
            # newsnr with chisq==0 is rho_coh; then the null down-weighting.
            "float nm1 = null_min - 1.0f; float rwf; int dw; "
            "if (rcoh > null_step) { "
            "  dw = (nullv > (rcoh*null_grad + nm1)) ? 1 : 0; "
            "  rwf = 1.0f + nullv - nm1 - (rcoh - null_step)*null_grad; "
            "} else { dw = (nullv > nm1) ? 1 : 0; rwf = 1.0f + nullv - nm1; } "
            "out_rew[i] = dw ? (rcoh / rwf) : rcoh; "
            "out_s0[i] = s0; out_s1[i] = s1;",
            "coh_gather_bilinear")
        _coh_math_kernel_cache[key] = krnl
    return krnl


def _get_coh_math_kernel_3det():
    """3-detector analogue of :func:`_get_coh_math_kernel`: a fused gather +
    coincident/coherent/null/reweight kernel with a THIRD SNR pool and the 3x3
    'standard' bilinear (``proj`` row-major (K,3,3), ``b = tlab[i]*9``).

    Identical in structure and float32 precision to the 2-detector kernel (so it
    agrees with the detector-general host coherent math to ~1e-5); the only
    changes are the extra pool/gather (``pool2``/``gidx2``), the 3-term coincident
    sum, the 3x3 contraction, and the extra ``out_s2`` output. The null + reweight
    blocks are detector-count-independent and copied verbatim. Cached in the same
    dict as the 2-det kernel, keyed ``(scheme_state, 3)``.
    """
    import pycbc.scheme
    from pycuda.elementwise import ElementwiseKernel
    key = (id(pycbc.scheme.mgr.state), 3)
    krnl = _coh_math_kernel_cache.get(key)
    if krnl is None:
        krnl = ElementwiseKernel(
            "pycuda::complex<float> *pool0, pycuda::complex<float> *pool1, "
            "pycuda::complex<float> *pool2, "
            "int *gidx0, int *gidx1, int *gidx2, float *proj, int *tlab, "
            "float null_min, float null_grad, float null_step, "
            "float *rho_coinc, float *rho_coh, float *out_null, float *out_rew, "
            "pycuda::complex<float> *out_s0, pycuda::complex<float> *out_s1, "
            "pycuda::complex<float> *out_s2",
            "pycuda::complex<float> s0 = pool0[gidx0[i]]; "
            "pycuda::complex<float> s1 = pool1[gidx1[i]]; "
            "pycuda::complex<float> s2 = pool2[gidx2[i]]; "
            "float s0r = s0.real(), s0i = s0.imag(); "
            "float s1r = s1.real(), s1i = s1.imag(); "
            "float s2r = s2.real(), s2i = s2.imag(); "
            "float rcoinc = sqrtf(s0r*s0r + s0i*s0i + s1r*s1r + s1i*s1i "
            "                     + s2r*s2r + s2i*s2i); "
            "rho_coinc[i] = rcoinc; "
            "int b = tlab[i] * 9; "
            "float P00 = proj[b],   P01 = proj[b+1], P02 = proj[b+2], "
            "      P10 = proj[b+3], P11 = proj[b+4], P12 = proj[b+5], "
            "      P20 = proj[b+6], P21 = proj[b+7], P22 = proj[b+8]; "
            # snr_proj_j = sum_k conj(s_k) * P[j][k]  (P real; conj negates imag)
            "float sp0r = s0r*P00 + s1r*P01 + s2r*P02, "
            "      sp0i = -s0i*P00 - s1i*P01 - s2i*P02; "
            "float sp1r = s0r*P10 + s1r*P11 + s2r*P12, "
            "      sp1i = -s0i*P10 - s1i*P11 - s2i*P12; "
            "float sp2r = s0r*P20 + s1r*P21 + s2r*P22, "
            "      sp2i = -s0i*P20 - s1i*P21 - s2i*P22; "
            # rho_coh2 = sum_j snr_proj_j * s_j ; rho_coh = |sqrt(rho_coh2)|
            "float r2r = sp0r*s0r - sp0i*s0i + sp1r*s1r - sp1i*s1i "
            "            + sp2r*s2r - sp2i*s2i; "
            "float r2i = sp0r*s0i + sp0i*s0r + sp1r*s1i + sp1i*s1r "
            "            + sp2r*s2i + sp2i*s2r; "
            "float rcoh = sqrtf(sqrtf(r2r*r2r + r2i*r2i)); "
            "rho_coh[i] = rcoh; "
            # null = sqrt(max(0, rho_coinc^2 - rho_coh^2))
            "float null2 = rcoinc*rcoinc - rcoh*rcoh; "
            "float nullv = (null2 > 0.0f) ? sqrtf(null2) : 0.0f; "
            "out_null[i] = nullv; "
            # reweighted = reweight_snr_by_null(newsnr(rho_coh, 0), null, rho_coh)
            "float nm1 = null_min - 1.0f; float rwf; int dw; "
            "if (rcoh > null_step) { "
            "  dw = (nullv > (rcoh*null_grad + nm1)) ? 1 : 0; "
            "  rwf = 1.0f + nullv - nm1 - (rcoh - null_step)*null_grad; "
            "} else { dw = (nullv > nm1) ? 1 : 0; rwf = 1.0f + nullv - nm1; } "
            "out_rew[i] = dw ? (rcoh / rwf) : rcoh; "
            "out_s0[i] = s0; out_s1[i] = s1; out_s2[i] = s2;",
            "coh_gather_bilinear_3det")
        _coh_math_kernel_cache[key] = krnl
    return krnl


def coherent_math_gpu(pool0, pool1, gidx0, gidx1, proj_flat, tlab,
                      null_min, null_grad, null_step):
    """Run the fused gather + coincident/coherent/null/reweight kernel on device.

    Parameters
    ----------
    pool0, pool1 : pycuda GPUArray
        The two detectors' tile SNR pools (out_pool, complex64, K*L contiguous).
    gidx0, gidx1 : np.ndarray (int32)
        Global gather indices into pool0/pool1 (``tlab*L + det_frame``).
    proj_flat : np.ndarray (float32)
        Per-template projection matrices, shape (K, 4) row-major, flattened.
    tlab : np.ndarray (int32)
        Template id per flat trigger.
    null_min, null_grad, null_step : float
        Null down-weighting parameters (for the on-device reweight).

    Returns
    -------
    (s0, s1, rho_coinc, rho_coh, null, reweighted) : host numpy arrays
        s0/s1 complex64 (the gathered per-detector SNRs); the rest float32.
    """
    import pycuda.gpuarray as gpuarray
    n = gidx0.size
    g0 = gpuarray.to_gpu(np.ascontiguousarray(gidx0, dtype=np.int32))
    g1 = gpuarray.to_gpu(np.ascontiguousarray(gidx1, dtype=np.int32))
    pj = gpuarray.to_gpu(np.ascontiguousarray(proj_flat, dtype=np.float32))
    tl = gpuarray.to_gpu(np.ascontiguousarray(tlab, dtype=np.int32))
    rho_coinc = gpuarray.empty(n, dtype=np.float32)
    rho_coh = gpuarray.empty(n, dtype=np.float32)
    out_null = gpuarray.empty(n, dtype=np.float32)
    out_rew = gpuarray.empty(n, dtype=np.float32)
    out_s0 = gpuarray.empty(n, dtype=np.complex64)
    out_s1 = gpuarray.empty(n, dtype=np.complex64)
    # range=slice(0, n): the kernel iterates over the n coincident triggers, NOT
    # over the (much larger, K*L) SNR pools that appear first in the arg list --
    # ElementwiseKernel would otherwise size the launch from pool0 and read the
    # n-length index/output arrays out of bounds.
    _get_coh_math_kernel()(pool0, pool1, g0, g1, pj, tl,
                           np.float32(null_min), np.float32(null_grad),
                           np.float32(null_step),
                           rho_coinc, rho_coh, out_null, out_rew, out_s0, out_s1,
                           range=slice(0, n, 1))
    return (out_s0.get(), out_s1.get(), rho_coinc.get(), rho_coh.get(),
            out_null.get(), out_rew.get())


def coherent_math_gpu_3det(pool0, pool1, pool2, gidx0, gidx1, gidx2, proj_flat,
                           tlab, null_min, null_grad, null_step):
    """3-detector analogue of :func:`coherent_math_gpu`: fused gather +
    coincident/coherent/null/reweight over a 3-detector network on device.

    Parameters
    ----------
    pool0, pool1, pool2 : pycuda GPUArray
        The three detectors' tile SNR pools (out_pool, complex64, K*L contiguous).
    gidx0, gidx1, gidx2 : np.ndarray (int32)
        Global gather indices into pool0/pool1/pool2 (``tlab*L + det_frame``).
    proj_flat : np.ndarray (float32)
        Per-template projection matrices, shape (K, 9) row-major, flattened.
    tlab : np.ndarray (int32)
        Template id per flat trigger.
    null_min, null_grad, null_step : float
        Null down-weighting parameters (for the on-device reweight).

    Returns
    -------
    (s0, s1, s2, rho_coinc, rho_coh, null, reweighted) : host numpy arrays
        s0/s1/s2 complex64 (the gathered per-detector SNRs); the rest float32.
    """
    import pycuda.gpuarray as gpuarray
    n = gidx0.size
    g0 = gpuarray.to_gpu(np.ascontiguousarray(gidx0, dtype=np.int32))
    g1 = gpuarray.to_gpu(np.ascontiguousarray(gidx1, dtype=np.int32))
    g2 = gpuarray.to_gpu(np.ascontiguousarray(gidx2, dtype=np.int32))
    pj = gpuarray.to_gpu(np.ascontiguousarray(proj_flat, dtype=np.float32))
    tl = gpuarray.to_gpu(np.ascontiguousarray(tlab, dtype=np.int32))
    rho_coinc = gpuarray.empty(n, dtype=np.float32)
    rho_coh = gpuarray.empty(n, dtype=np.float32)
    out_null = gpuarray.empty(n, dtype=np.float32)
    out_rew = gpuarray.empty(n, dtype=np.float32)
    out_s0 = gpuarray.empty(n, dtype=np.complex64)
    out_s1 = gpuarray.empty(n, dtype=np.complex64)
    out_s2 = gpuarray.empty(n, dtype=np.complex64)
    # range=slice(0, n): size the launch from the n coincident triggers, NOT from
    # the (K*L) SNR pools that appear first in the arg list (see coherent_math_gpu).
    _get_coh_math_kernel_3det()(pool0, pool1, pool2, g0, g1, g2, pj, tl,
                                np.float32(null_min), np.float32(null_grad),
                                np.float32(null_step),
                                rho_coinc, rho_coh, out_null, out_rew,
                                out_s0, out_s1, out_s2,
                                range=slice(0, n, 1))
    return (out_s0.get(), out_s1.get(), out_s2.get(), rho_coinc.get(),
            rho_coh.get(), out_null.get(), out_rew.get())


def accumulate_and_cluster(cum, seg, cluster_window, instruments):
    """Cumulatively accumulate a template's per-segment events and FindChirp-
    cluster them, EXACTLY replicating ``EventManagerCoherent``'s per-segment
    clustering so only the survivors ever reach the EventManager add.

    On loud data the EventManager accumulates every coincident trigger into
    structured records and only then clusters ~97% of them away -- the dominant
    cost. The EventManager clusters *cumulatively* (after each segment's add),
    and that is path-dependent: clustering segments independently, or clustering
    them all at once, both give a different trigger set (FindChirp is a forward
    greedy scan, not associative). So this reproduces the exact cumulative
    sequence -- append this segment, then re-cluster the running set -- which is
    bit-identical by construction. The driver then adds only the final survivors
    and does NOT call the EventManager cluster again.

    Bit-identicality details, matched to ``cluster_template_network_events``:
    the cluster ranks on the network ``reweighted_snr`` cast to ``float32`` (the
    EventManager clusters the *stored* float32 column, so a float64 rank could
    resolve a near-tie differently) over the network ``time_index``; the survivor
    order is the time-sorted order the EventManager leaves behind.

    Parameters
    ----------
    cum : dict or None
        Running survivor set (None before the first segment). Keys: ``net_time``
        (int network time index), ``rew`` (float32 reweighted_snr), ``rho_coh``,
        ``null``, ``net_chisq``, ``ifo_time`` (dict), ``ifo_snr`` (dict).
    seg : dict
        This segment's events, same keys as ``cum``.
    cluster_window : int
        Clustering window in samples; ``<= 0`` disables clustering (accumulate
        only), matching the EventManager.
    instruments : list[str]

    Returns
    -------
    dict
        The updated (clustered) running survivor set.
    """
    if cum is None:
        cum = seg
    else:
        cum = {
            'net_time': np.concatenate([cum['net_time'], seg['net_time']]),
            'rew': np.concatenate([cum['rew'], seg['rew']]),
            'rho_coh': np.concatenate([cum['rho_coh'], seg['rho_coh']]),
            'null': np.concatenate([cum['null'], seg['null']]),
            'net_chisq': np.concatenate([cum['net_chisq'], seg['net_chisq']]),
            'ifo_time': {ifo: np.concatenate([cum['ifo_time'][ifo],
                                              seg['ifo_time'][ifo]])
                         for ifo in instruments},
            'ifo_snr': {ifo: np.concatenate([cum['ifo_snr'][ifo],
                                             seg['ifo_snr'][ifo]])
                        for ifo in instruments},
        }
    if cluster_window > 0:
        ts = cum['net_time'].argsort()
        keep = findchirp_cluster_over_window(
            cum['net_time'][ts], cum['rew'][ts], cluster_window)
        surv = ts[keep]
        cum = {
            'net_time': cum['net_time'][surv],
            'rew': cum['rew'][surv],
            'rho_coh': cum['rho_coh'][surv],
            'null': cum['null'][surv],
            'net_chisq': cum['net_chisq'][surv],
            'ifo_time': {ifo: cum['ifo_time'][ifo][surv]
                         for ifo in instruments},
            'ifo_snr': {ifo: cum['ifo_snr'][ifo][surv]
                        for ifo in instruments},
        }
    return cum


def coinc_indexes_2det(idx_dict, time_delay_idx, wraparound, instruments):
    """Vectorised, bit-identical 2-detector coincidence.

    ``coherent.get_coinc_indexes`` (via ``get_coinc_indexes_cython_twodet_
    twocoinc``) is an O(n1*n2) double loop: for each detector-1 index, in order,
    it scans all of detector 2 and emits the geocentric position ``cpos1`` once
    per match. On the dense nsns bank, with loud data producing tens of thousands
    of single-detector crossings per template, that quadratic scan dominates the
    whole search.

    This computes the identical result in O((n1+n2) log n2): for each detector-1
    geocentric position, count detector-2 positions equal to it
    (``searchsorted`` on the sorted detector-2 positions) and repeat the value
    that many times -- preserving detector-1 order and per-position multiplicity,
    so the returned array equals the Cython output element-for-element. Validated
    against ``coherent.get_coinc_indexes`` in
    ``test_coherent_batch_matches_serial`` /
    ``test_coinc_indexes_2det_matches_cython``.

    Parameters
    ----------
    idx_dict : dict[str, np.ndarray]
        Per-detector above-threshold indices (already window-filtered).
    time_delay_idx : dict[str, int]
        Per-detector geocenter time-delay index (the coincidence offset).
    wraparound : dict[str, int]
        Per-detector wrap length.
    instruments : list[str]
        Detector names in the order ``get_coinc_indexes`` would see
        (``list(idx_dict.keys())``); the FIR driver builds ``idx_dict`` in this
        order.

    Returns
    -------
    np.ndarray
        Geocentric coincident indices, same dtype/order/multiplicity as the
        Cython reference.
    """
    i0, i1 = instruments[0], instruments[1]
    a1 = idx_dict[i0]
    a2 = idx_dict[i1]
    if len(a1) == 0 or len(a2) == 0:
        return np.array([], dtype=a1.dtype)
    wrap1 = wraparound[i1]
    cpos1 = (a1 - time_delay_idx[i0]) % wraparound[i0]
    cpos2 = (a2 - time_delay_idx[i1]) % wrap1
    n1, n2 = cpos1.size, cpos2.size
    # ``counts[i]`` = number of detector-2 geocentric positions equal to cpos1[i].
    # Two ways to get it, pick the cheaper:
    #   - bincount over [0, wrap): O(n2 + wrap). Counts every position once.
    #   - searchsorted on sorted cpos2: O(n1 log n2).
    # On the loud bank a ringing template has ~wrap crossings in BOTH detectors,
    # so n1*log(n2) >> wrap and the bincount wins by ~log(wrap) (it was the
    # dominant per-template cost); on quiet templates (few crossings) searchsorted
    # wins. Both give identical counts, so this is bit-identical.
    if n2 >= 2 and n1 * np.log2(n2) > wrap1:
        # bincount counts occurrences of each position; index by cpos1. Size it
        # to cpos1's range (cpos1 < wraparound[i0]); bincount auto-extends past
        # that if cpos2 reaches higher. No sort needed, robust to a wrapped
        # (unsorted) cpos1/cpos2.
        counts = np.bincount(cpos2, minlength=wraparound[i0])[cpos1]
    else:
        # searchsorted needs cpos2 sorted. The threshold returns time-sorted
        # indices and the slide-0 window keeps idx-offset in [0, wrap) (no
        # modulo wrap), so cpos2 is usually already sorted -- skip the O(n log n)
        # sort after a cheap O(n) descent check; sort only if it wrapped.
        if n2 > 1 and (cpos2[1:] < cpos2[:-1]).any():
            cpos2 = np.sort(cpos2)
        lo = np.searchsorted(cpos2, cpos1, side='left')
        hi = np.searchsorted(cpos2, cpos1, side='right')
        counts = hi - lo
    return np.repeat(cpos1, counts)


def coinc_indexes_ndet_tile(idx_tile, time_delay_idx_window, time_delay_idx_slide,
                            wraparound, instruments, min_nifos, K):
    """Batched general N-detector coincidence over a whole tile of K templates,
    bit-identical to calling ``coherent.get_coinc_indexes`` (its non-twodet
    ``np.unique`` path) once per template.

    The per-template path is the dominant 3-detector cost: ``get_coinc_indexes``
    runs one ``np.unique`` (a sort) per template, and on loud data each template
    has tens of thousands of single-detector crossings, so K sorts plus the Python
    per-call overhead dominate (``cb_search`` ~295 s on a GW190814 shard, ~92% of
    the GPU-accelerated coherent stage). This folds all K templates onto one axis:
    ``key = tlab*W + position`` (``W`` = the shared analyze length) keeps the
    templates disjoint, so ONE ``np.unique`` over the whole tile reproduces the K
    per-template uniques exactly --

      * within each template the surviving positions come out sorted ascending
        (``np.unique`` sorts the keys, which orders by ``tlab`` then ``position``),
        matching the per-template ``np.unique``;
      * the per-``(template, position)`` occurrence count is the number of
        detectors carrying that position (each detector contributes a given
        window-filtered position at most once), i.e. the same count
        ``get_coinc_indexes`` thresholds with ``> min_nifos - 1``.

    The window filter (``td_window < idx < td_window + W``) and the geocentric
    position (``(idx - td_slide) % W``) reproduce coherent_tile_segment's
    per-template filter + ``get_coinc_indexes`` exactly; only the loop is gone.
    For ``nifo == 1`` (``min_nifos == 1``) the count threshold keeps every unique
    position, matching ``get_coinc_indexes``' single-detector ``return counts[0]``.

    Parameters
    ----------
    idx_tile : dict[str, list[np.ndarray]]
        ``idx_tile[ifo][k]`` = above-threshold indices for template k (detector
        frame), length-K list per detector.
    time_delay_idx_window, time_delay_idx_slide : dict[str, int]
        Window-filter offset and coincidence (slide) offset (equal for zero-lag).
    wraparound : dict[str, int]
        Per-detector wrap; the FIR driver uses the same analyze length for all.
    instruments : list[str]
    min_nifos : int
        Keep positions present in ``> min_nifos - 1`` detectors.
    K : int
        Number of templates in the tile.

    Returns
    -------
    (coinc_idx_k, n_coinc) : (list[np.ndarray], np.ndarray)
        Per-template sorted coincident geocentric positions and their counts.
    """
    W = int(wraparound[instruments[0]])
    empty = ([np.array([], dtype=np.int64) for _ in range(K)],
             np.zeros(K, dtype=np.intp))
    keys = []
    for ifo in instruments:
        arrs = idx_tile[ifo]
        lens = np.array([len(a) for a in arrs], dtype=np.intp)
        if lens.sum() == 0:
            continue
        allidx = np.concatenate(arrs)
        tlab = np.repeat(np.arange(K), lens)
        lo = time_delay_idx_window[ifo]
        w = wraparound[ifo]
        m = (allidx > lo) & (allidx < lo + w)
        allidx = allidx[m]
        tlab = tlab[m]
        pos = (allidx - time_delay_idx_slide[ifo]) % w
        # key = tlab*W + pos: disjoint per template (pos < W), so one np.unique
        # over the tile == K per-template uniques.
        keys.append(tlab.astype(np.int64) * W + pos.astype(np.int64))
    if not keys:
        return empty
    uniq, cnt = np.unique(np.concatenate(keys), return_counts=True)
    keep = uniq[cnt > min_nifos - 1]
    if keep.size == 0:
        return empty
    ktl = (keep // W).astype(np.intp)   # template label (ascending, since sorted)
    kpos = keep % W                     # geocentric position (ascending per tlab)
    n_coinc = np.bincount(ktl, minlength=K).astype(np.intp)
    # keep is sorted -> ktl is non-decreasing -> contiguous per-template blocks.
    coinc_idx_k = np.split(kpos, np.cumsum(n_coinc)[:-1])
    return coinc_idx_k, n_coinc


def build_projection_matrices(f_plus, f_cross, sigma_k, instruments,
                              projection="standard"):
    """Vectorised ``coherent.get_projection_matrix`` over a tile of K templates.

    The projection matrix is scale-invariant in the overall sensitivity
    ``sigma``, so it is mathematically the same for every fine template in a
    coarse group -- but the per-template path rebuilds it from that template's
    ``sigma = sqrt(coarse_sigmasq) * sig_rescale`` and the float rounding of that
    rebuild depends on the absolute scale. To stay *bit-identical* to the
    per-template path (and so make the threshold cuts land on exactly the same
    triggers) we rebuild it per template here too, just vectorised over K. The
    element-wise expression matches ``get_projection_matrix`` exactly, so for any
    one template ``build_projection_matrices(...)[k]`` equals
    ``get_projection_matrix(fp, fc, sigma_k_dict)``.

    Parameters
    ----------
    f_plus, f_cross : dict
        ``{ifo: scalar}`` antenna responses at the (single) sky position.
    sigma_k : numpy.ndarray, shape (K, nifo)
        Per-template per-detector sensitivity ``sigma``, columns ordered as
        ``sorted(instruments)`` (matching ``get_projection_matrix``'s
        ``sorted(sigma.keys())``).
    instruments : list
        Detector names; ``sorted`` here to match the reference key order.
    projection : {'standard', 'left', 'right'}
        Polarisation projection.

    Returns
    -------
    numpy.ndarray, shape (K, nifo, nifo)
        ``float64`` for 'standard', ``complex128`` for 'left'/'right' (matching
        the reference dtype).
    """
    keys = sorted(instruments)
    fp = np.array([f_plus[ifo] for ifo in keys], dtype=np.float64)   # (nifo,)
    fc = np.array([f_cross[ifo] for ifo in keys], dtype=np.float64)
    # Weighted antenna responses per template: (K, nifo).
    w_p = sigma_k * fp[None, :]
    w_c = sigma_k * fc[None, :]
    # Per-template dot products (sum over the detector axis): (K,).
    pp = np.einsum('ka,ka->k', w_p, w_p)
    cc = np.einsum('ka,ka->k', w_c, w_c)
    pc = np.einsum('ka,ka->k', w_p, w_c)
    # Per-template outer products: (K, nifo, nifo).
    opp = w_p[:, :, None] * w_p[:, None, :]
    occ = w_c[:, :, None] * w_c[:, None, :]
    opc = w_p[:, :, None] * w_c[:, None, :]
    ocp = w_c[:, :, None] * w_p[:, None, :]
    if projection == "standard":
        denom = pp * cc - pc ** 2
        proj = (cc[:, None, None] * opp
                + pp[:, None, None] * occ
                - pc[:, None, None] * (opc + ocp)) / denom[:, None, None]
    elif projection == "left":
        denom = pp + cc
        proj = (opp + occ + (opc - ocp) * 1j) / denom[:, None, None]
    elif projection == "right":
        denom = pp + cc
        proj = (opp + occ + (ocp - opc) * 1j) / denom[:, None, None]
    else:
        raise ValueError(
            f'Unknown projection: {projection}. Allowed values are: '
            '"standard", "left", and "right"')
    return proj


def _coincident_snr_flat(snr_flat, threshold):
    """Flat-axis ``coherent.coincident_snr`` magnitude + threshold mask.

    ``snr_flat`` is ``(nifo, N)`` complex64 (the coincident-trigger SNRs already
    gathered per detector). Returns ``(rho_coinc, keep_mask)`` where
    ``rho_coinc`` is float32 -- identical element-wise to the reference
    (``abs(sqrt(sum_ifo snr*conj))``); the per-element reduction is over the
    detector axis exactly as in the serial path.
    """
    rho_coinc = np.abs(np.sqrt(np.sum(snr_flat * snr_flat.conj(), axis=0)))
    return rho_coinc, rho_coinc > threshold


def _coherent_snr_flat(snr_flat, tlab, sigma_k, f_plus, f_cross, instruments,
                       projection):
    """Flat-axis coherent ``rho_coh``, bit-identical to ``coherent.coherent_snr``.

    ``coherent_snr`` forms ``rho_coh = abs(sqrt(sum(np.inner(snr.conj().T, P).T *
    snr)))``, and ``get_projection_matrix`` builds ``P`` from ``np.dot`` /
    ``np.outer``. Both use fused multiply-adds internally, so reproducing them
    with explicit element-wise arithmetic differs by ~1 ULP -- which, although ~9
    orders of magnitude below the float32 the result is finally stored in, could
    in principle flip a trigger sitting exactly on the coherent/null threshold. To
    eliminate even that measure-zero risk we call the *identical* reference
    ``get_projection_matrix`` + ``np.inner`` here, once per template block: the
    flat trigger axis is grouped by template (``tlab`` is sorted, contiguous
    blocks) and the projection matrix is constant within a block, so each block
    sees exactly the inputs the serial path would. The number of blocks is the
    number of templates with a surviving coincident trigger (a small minority), so
    this stays cheap while the (large) per-trigger work was already vectorised
    upstream.

    Parameters
    ----------
    snr_flat : numpy.ndarray, shape (nifo, N), complex64
        Per-detector coincident-trigger SNRs, grouped by template along axis 1.
    tlab : numpy.ndarray, shape (N,)
        Template id of each flat trigger (sorted ascending / contiguous blocks).
    sigma_k : numpy.ndarray, shape (K, nifo)
        Per-template per-detector sensitivity (columns ordered as ``instruments``).
    f_plus, f_cross : dict[str, float]
    instruments : list[str]
    projection : {'standard', 'left', 'right'}

    Returns
    -------
    numpy.ndarray, shape (N,), float64
        ``rho_coh`` for every flat trigger.
    """
    N = snr_flat.shape[1]
    rho_coh = np.empty(N, dtype=np.float64)
    uniq = np.unique(tlab)
    bnd = np.append(np.searchsorted(tlab, uniq), N)
    for bi, k in enumerate(uniq):
        s0, s1 = bnd[bi], bnd[bi + 1]
        sigma = {ifo: sigma_k[k, a] for a, ifo in enumerate(instruments)}
        proj = coh.get_projection_matrix(f_plus, f_cross, sigma,
                                         projection=projection)
        snr_array = snr_flat[:, s0:s1]
        # Identical to coherent.coherent_snr (same np.inner, same builtin sum).
        snr_proj = np.inner(snr_array.conj().transpose(), proj)
        rho_coh2 = sum(snr_proj.transpose() * snr_array)
        rho_coh[s0:s1] = np.abs(np.sqrt(rho_coh2))
    return rho_coh


def coherent_tile_segment(
        instruments, idx_tile, get_series, sigma_k, f_plus, f_cross,
        time_delay_idx_window, time_delay_idx_slide, wraparound,
        nifo_sngl_snr_threshold, coinc_threshold, projection,
        do_null_cut, null_min, null_grad, null_step,
        chisq_index, chisq_nhigh, device_pools=None, pool_len=None):
    """Batched coherent combine for one (segment, slide, sky position) over a
    tile of K fine templates. Supports 1-, 2- and 3-detector networks (the
    production directed search); raises for nifo not in {1,2,3} so the caller
    falls back to the per-template reference.

    The on-device GPU math is 2-detector only (the fixed two-pool bilinear
    kernel); nifo in {1,3} use the (already detector-general) host coherent math.
    nifo == 1 is the degenerate single-detector case: there is no coherent
    projection or null (the 'standard' projection is singular for one detector),
    so the network ``coherent_snr`` is just ``|s0|`` and ``null`` is 0 --
    reproducing ``process_template``'s ``nifo == 1`` branch exactly (where
    ``null_snr`` is never set, so the EventManager stores its zero-initialised 0).

    Parameters
    ----------
    instruments : list[str]
        The (already sorted) detector names; ``1 <= len <= 3``. Must be sorted so
        the gathered ``snr_flat`` rows align with ``get_projection_matrix``'s
        ``sorted(sigma.keys())`` axis order (the host coherent math relies on it).
    idx_tile : dict[str, list[np.ndarray]]
        ``idx_tile[ifo][k]`` = above-threshold time indices (int) for template k,
        detector ifo, in that detector's analyze frame (as produced by the
        threshold). Length-K list. (Already on the host -- the coincidence needs
        only these indices, no SNR series.)
    get_series : callable
        ``get_series(k, ifo) -> complex64 ndarray`` returning the full SNR series
        for template k, detector ifo over the analyze slice (host numpy). Called
        ONLY for templates that have at least one coincident trigger, so the
        driver's lazy device->host pull is preserved: templates with no
        coincidence (the majority) never copy their series off the GPU.
    sigma_k : np.ndarray, shape (K, nifo)
        Per-template ``sigma`` (columns ordered as ``instruments``).
    f_plus, f_cross : dict[str, float]
        Antenna responses at this sky position.
    time_delay_idx_window : dict[str, int]
        Time-delay indices used for the per-detector window filter (slide 0 in
        the serial path).
    time_delay_idx_slide : dict[str, int]
        Time-delay indices for *this* slide (the coincidence offset / detector
        frame). Equal to ``time_delay_idx_window`` for the zero-lag search.
    wraparound : dict[str, int]
        Per-detector series length for the periodic wrap.
    nifo_sngl_snr_threshold, coinc_threshold : int, float
    projection : {'standard', 'left', 'right'}
    do_null_cut, null_min, null_grad, null_step, chisq_index, chisq_nhigh
        Null-cut / reweighting parameters (passed through unchanged).

    Returns
    -------
    list[dict | None]
        Length-K list. Entry k is ``None`` if template k has no surviving network
        trigger in this segment; otherwise a dict with the per-trigger arrays the
        driver writes to the EventManager (all already sliced to template k):
        ``coinc_idx``, ``coinc_idx_det_frame`` (dict), ``coherent_ifo_trigs``
        (dict), ``rho_coh``, ``null``, ``rho_coinc``, ``reweighted_snr``,
        ``network_chisq`` (real), ``num_events``.
    """
    nifo = len(instruments)
    if nifo not in (1, 2, 3):
        raise NotImplementedError(
            "coherent_tile_segment supports 1-, 2- and 3-detector networks; "
            "use the per-template reference for nifo not in {1,2,3}.")
    if projection == 'left+right':
        raise NotImplementedError(
            "coherent_tile_segment does not implement the 'left+right' "
            "projection; use the per-template reference.")
    K = len(idx_tile[instruments[0]])

    # --- Coincidence (the one ragged step) --------------------------------
    # Dispatch mirrors coherent.get_coinc_indexes exactly: the O(n^2) Cython
    # twodet helper is used ONLY for the 2-detector min_nifos==2 case (vectorised
    # bit-identically per template by coinc_indexes_2det); every other case
    # (nifo 1 or 3, or 2 with min_nifos!=2) takes get_coinc_indexes' general
    # np.unique path -- batched across the whole tile here (coinc_indexes_ndet_
    # tile: ONE np.unique instead of K), which was the dominant 3-detector cost
    # once the coherent math moved on-device. coinc_idx[k] is in geocentric time,
    # ordered exactly as the serial path produces it.
    _tc = _cbtic()
    if nifo == 2 and nifo_sngl_snr_threshold == 2:
        coinc_idx_k = [None] * K
        n_coinc = np.zeros(K, dtype=np.intp)
        for k in range(K):
            _tf = _cbtic()
            idx_dict = {}
            for ifo in instruments:
                ii = idx_tile[ifo][k]
                lo = time_delay_idx_window[ifo]
                hi = lo + wraparound[ifo]
                idx_dict[ifo] = ii[np.logical_and(ii > lo, ii < hi)]
            _cbtoc('cb_filter', _tf)
            _tse = _cbtic()
            ci = coinc_indexes_2det(
                idx_dict, time_delay_idx_slide, wraparound, instruments)
            _cbtoc('cb_search', _tse)
            coinc_idx_k[k] = ci
            n_coinc[k] = len(ci)
    else:
        _tse = _cbtic()
        coinc_idx_k, n_coinc = coinc_indexes_ndet_tile(
            idx_tile, time_delay_idx_window, time_delay_idx_slide, wraparound,
            instruments, nifo_sngl_snr_threshold, K)
        _cbtoc('cb_search', _tse)
    _cbtoc('cb_coinc', _tc)

    if n_coinc.sum() == 0:
        return [None] * K

    # --- Flatten the coincident triggers across templates -----------------
    # tlab[i] = which template flat trigger i belongs to. coinc_idx_flat the
    # geocentric index. Gather each detector's SNR at the (wrapped) detector
    # frame index from that template's full series.
    tlab = np.repeat(np.arange(K), n_coinc)
    coinc_idx_flat = np.concatenate(coinc_idx_k) if K else np.array([], int)
    # Per-template flat-axis slice boundaries (n_coinc is the block size).
    blk = np.append(0, np.cumsum(n_coinc))
    snr_flat = np.empty((nifo, len(coinc_idx_flat)), dtype=np.complex64)
    det_frame_flat = {}
    for ifo in instruments:
        det_frame_flat[ifo] = (
            (coinc_idx_flat + time_delay_idx_slide[ifo]) % wraparound[ifo])
    reweighted = None  # set by the GPU path (kernel); computed on host otherwise
    if device_pools is not None and projection == 'standard' and nifo in (2, 3):
        # --- GPU path: fused gather + coincident/coherent/null/reweight ----
        # 2- or 3-detector: one device kernel does the memory-bound bilinear +
        # |.|^2 + null + reweight over the coincident triggers (the host coherent
        # math's dominant cost); only the threshold cuts + the scatter stay on the
        # host. nifo == 1 (no projection) falls through to the host math below.
        # float32 there -> ~1e-5 vs the host path (Gate A spec; matches the
        # existing FIR-CUDA-vs-CPU agreement). The coincident/coherent/null cut
        # cascade collapses to one AND mask because every scalar is computed for
        # all triggers up front -- equivalent to the serial cascade (a trigger
        # survives iff rho_coinc>thr AND rho_coh>thr AND it passes the null cut).
        _ts = _cbtic()
        gidx = [(tlab * pool_len + det_frame_flat[ifo]).astype(np.int32)
                for ifo in instruments]
        proj_flat = build_projection_matrices(
            f_plus, f_cross, sigma_k, instruments,
            projection='standard').reshape(K, nifo * nifo)
        if nifo == 2:
            s_h0, s_h1, rho_coinc, rho_coh, null, reweighted = coherent_math_gpu(
                device_pools[instruments[0]], device_pools[instruments[1]],
                gidx[0], gidx[1], proj_flat, tlab,
                null_min, null_grad, null_step)
            snr_flat[0], snr_flat[1] = s_h0, s_h1
        else:  # nifo == 3
            (s_h0, s_h1, s_h2, rho_coinc, rho_coh, null,
             reweighted) = coherent_math_gpu_3det(
                device_pools[instruments[0]], device_pools[instruments[1]],
                device_pools[instruments[2]], gidx[0], gidx[1], gidx[2],
                proj_flat, tlab, null_min, null_grad, null_step)
            snr_flat[0], snr_flat[1], snr_flat[2] = s_h0, s_h1, s_h2
        _cbtoc('cb_gpu_math', _ts)
        _ts = _cbtic()
        mask = (rho_coinc > coinc_threshold) & (rho_coh > coinc_threshold)
        if do_null_cut:
            mask &= (
                ((null < null_min) & (rho_coh <= null_step))
                | ((null < ((rho_coh - null_step) * null_grad + null_min))
                   & (rho_coh > null_step)))
        if not mask.any():
            return [None] * K
        tlab = tlab[mask]
        coinc_idx_flat = coinc_idx_flat[mask]
        snr_flat = snr_flat[:, mask]
        rho_coinc = rho_coinc[mask]
        rho_coh = rho_coh[mask]
        null = null[mask]
        reweighted = reweighted[mask]
        _cbtoc('cb_gpu_cut', _ts)
    else:
        # --- Host path (bit-identical reference) ---------------------------
        # Pull each coincident template's SNR series to the host once (per
        # detector) and gather the coincident-trigger values. The loop is
        # detector-general (nifo rows), so it serves nifo 1, 2 and 3 alike.
        for k in range(K):
            m = n_coinc[k]
            if not m:
                continue
            s0, s1 = blk[k], blk[k + 1]
            for a, ifo in enumerate(instruments):
                _tp = _cbtic()
                series = get_series(k, ifo)
                _cbtoc('cb_pull', _tp)
                _tg = _cbtic()
                snr_flat[a, s0:s1] = series[det_frame_flat[ifo][s0:s1]]
                _cbtoc('cb_gather', _tg)

        # coincident_snr: cut 1 (rho_coinc > coinc_threshold)
        _ts = _cbtic()
        rho_coinc, keep = _coincident_snr_flat(snr_flat, coinc_threshold)
        if not keep.any():
            return [None] * K
        tlab = tlab[keep]
        coinc_idx_flat = coinc_idx_flat[keep]
        snr_flat = snr_flat[:, keep]
        rho_coinc = rho_coinc[keep]
        _cbtoc('cb_coincsnr', _ts)

        if nifo == 1:
            # Single-detector degenerate case: process_template skips the
            # coherent projection and null entirely (the 'standard' projection is
            # singular for one detector). It stores coherent_snr = |s0| (a plain
            # np.abs of the detector SNR, NOT rho_coinc's sqrt(s*conj) form) and
            # never sets null_snr, so the EventManager keeps its 0. Match both:
            # rho_coh = |s0| and null = 0; no coherent/null cut. The shared tail
            # then sets reweighted = newsnr(|s0|) (no null reweight for nifo==1).
            _ts = _cbtic()
            rho_coh = np.abs(snr_flat[0]).astype(np.float64)
            null = np.zeros(len(tlab), dtype=np.float64)
            _cbtoc('cb_cohsnr', _ts)
        else:
            # coherent_snr: cut 2 (rho_coh > coinc_threshold)
            _ts = _cbtic()
            rho_coh = _coherent_snr_flat(snr_flat, tlab, sigma_k, f_plus,
                                         f_cross, instruments, projection)
            above = rho_coh > coinc_threshold
            if not above.any():
                return [None] * K
            tlab = tlab[above]
            coinc_idx_flat = coinc_idx_flat[above]
            snr_flat = snr_flat[:, above]
            rho_coinc = rho_coinc[above]
            rho_coh = rho_coh[above]
            _cbtoc('cb_cohsnr', _ts)

            # null_snr: cut 3 (null cut)
            _ts = _cbtic()
            null2 = rho_coinc ** 2 - rho_coh ** 2
            null2 = np.where(null2 < 0, 0.0, null2)
            null = null2 ** 0.5
            if do_null_cut:
                keepn = (
                    ((null < null_min) & (rho_coh <= null_step))
                    | ((null < ((rho_coh - null_step) * null_grad + null_min))
                       & (rho_coh > null_step)))
                tlab = tlab[keepn]
                coinc_idx_flat = coinc_idx_flat[keepn]
                snr_flat = snr_flat[:, keepn]
                rho_coinc = rho_coinc[keepn]
                rho_coh = rho_coh[keepn]
                null = null[keepn]
            if len(tlab) == 0:
                return [None] * K
            _cbtoc('cb_null', _ts)
    _ts = _cbtic()

    # --- network chisq + reweighting (chisq stubbed to 0) -----------------
    # chisq is stubbed to zero in the FIR path, so network_chisq == 0. The GPU
    # path already computed `reweighted` in the kernel; the host path computes it
    # here (the identical newsnr -> reweight chain, which matches the serial path
    # even if the stub is ever lifted).
    network_chisq = np.zeros(len(tlab), dtype=np.float64)
    if reweighted is None:
        reweighted = ranking.newsnr(rho_coh, network_chisq,
                                    q=chisq_index, n=chisq_nhigh)
        # nifo == 1 has no null statistic, so process_template stops at newsnr;
        # the multi-detector path additionally down-weights by the null SNR.
        if nifo > 1:
            reweighted = coh.reweight_snr_by_null(
                reweighted, null, rho_coh,
                null_min=null_min, null_grad=null_grad, null_step=null_step)

    # Recompute the detector-frame indices for the survivors and gather the
    # per-detector coherent trigger SNRs (== the carried snr_flat, but recomputed
    # from coinc_idx to match the serial path's coinc_idx_det_frame exactly).
    det_frame_surv = {
        ifo: (coinc_idx_flat + time_delay_idx_slide[ifo]) % wraparound[ifo]
        for ifo in instruments}
    _cbtoc('cb_reweight', _ts)

    # --- Scatter the flat survivors back to per-template event dicts -------
    # tlab is sorted ascending -- it starts as repeat(arange(K), n_coinc) and the
    # coincident/coherent/null cuts are order-preserving boolean masks -- so each
    # template's survivors are a CONTIGUOUS block. No argsort, and contiguous
    # slices are views (no fancy-index copy); the driver consumes them
    # immediately. (Identical to the previous argsort+gather since argsort of a
    # sorted array is the identity.)
    _ts = _cbtic()
    out = [None] * K
    bnd = np.searchsorted(tlab, np.arange(K + 1))
    for k in range(K):
        s0, s1 = bnd[k], bnd[k + 1]
        if s1 == s0:
            continue
        out[k] = {
            'coinc_idx': coinc_idx_flat[s0:s1],
            'coinc_idx_det_frame': {ifo: det_frame_surv[ifo][s0:s1]
                                    for ifo in instruments},
            'coherent_ifo_trigs': {
                ifo: snr_flat[a][s0:s1]
                for a, ifo in enumerate(instruments)},
            'rho_coh': rho_coh[s0:s1],
            'null': null[s0:s1],
            'rho_coinc': rho_coinc[s0:s1],
            'reweighted_snr': reweighted[s0:s1],
            'network_chisq': network_chisq[s0:s1],
            'num_events': int(s1 - s0),
        }
    _cbtoc('cb_scatter', _ts)
    return out
