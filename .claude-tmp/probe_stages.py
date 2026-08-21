import gc
import numpy as np
from pycbc.scheme import CUDAScheme
from pycbc.types import FrequencySeries, Array, zeros, complex64

N = 2**21                      # engine-rate samples per segment
L = 915456                     # analyze length
V0 = 1146880                   # analyze start
K = 8                          # fine templates per tile
NTAPS = 501

with CUDAScheme():
    import pycuda.driver as drv
    from pycbc.filter.matched_ratio import RatioMatchedFilterControl
    from pycbc.events.threshold_cuda import threshold_only
    from pycbc.events.coherent_batch import coherent_math_gpu

    def free_gb():
        return drv.mem_get_info()[0] / 2**30

    rng = np.random.default_rng(7)
    df = 1.0 / 1024.0
    nf = N // 2 + 1
    ht = (rng.standard_normal(nf) + 1j * rng.standard_normal(nf)).astype(np.complex64)
    st = (rng.standard_normal(nf) + 1j * rng.standard_normal(nf)).astype(np.complex64)
    htilde = FrequencySeries(ht, delta_f=df)
    stilde = FrequencySeries(st, delta_f=df)
    psd = FrequencySeries((np.abs(st) ** 2 + 1.0).astype(np.float32), delta_f=df)
    htilde.f_lower = 20.0

    eng = RatioMatchedFilterControl(4.0, df, high_frequency_cutoff=1000.0,
                                    fir_fft_length=4096, batch_size=64,
                                    tap_sample_rate=2048,
                                    engine_sample_rate=2048)
    taps = rng.standard_normal((K, NTAPS)).astype(np.float32) * 1e-3
    counts = np.full(K, NTAPS, dtype=np.int64)
    filters_f, n_taps_max = eng.prepare_filters(taps, counts)
    filt_dev = Array(np.ascontiguousarray(filters_f.reshape(-1),
                                          dtype=np.complex64))
    rescales_dev = Array(np.ones(K, dtype=np.float32))
    out_pool = zeros(K * L, dtype=complex64)
    valid = slice(V0, V0 + L)

    # synthetic coherent-math inputs (n triggers over the K*L pool)
    n = 5000
    gidx = rng.integers(0, K * L, size=n).astype(np.int32)
    tlab = np.sort(rng.integers(0, K, size=n).astype(np.int32))
    proj = rng.standard_normal((K, 4)).astype(np.float32).reshape(K, 4)

    def stage_A():
        eng.compute_reference_snr(stilde, psd, htilde)

    def stage_C():
        eng._build_block_f_all(eng.ref_snr, NTAPS, valid, {})

    def stage_D():
        bc = {}
        eng.fine_snr_timeseries_batch(filt_dev, K, NTAPS, valid, eng.ref_snr,
                                      bc, rescales_dev, out_pool)

    def stage_E():
        threshold_only(out_pool[0:K * L], 1e6)   # huge threshold -> num=0
        threshold_only(out_pool[0:K * L], 1e-9)  # tiny -> num large, full path

    def stage_F():
        coherent_math_gpu(out_pool.data, out_pool.data, gidx, gidx,
                          proj.reshape(K, 4), tlab, 5.25, 0.2, 20.0)

    stage_A()  # prime ref_snr for C/D

    configs = [
        ("A ref-snr only", [stage_A]),
        ("A+C block-ffts", [stage_A, stage_C]),
        ("A+C+D batch-snr", [stage_A, stage_C, stage_D]),
        ("A+C+D+E threshold", [stage_A, stage_C, stage_D, stage_E]),
        ("A+C+D+E+F coherent", [stage_A, stage_C, stage_D, stage_E, stage_F]),
        ("E threshold only", [stage_E]),
        ("F coherent only", [stage_F]),
    ]

    ITERS = 60
    for name, stages in configs:
        # warmup (compile kernels, create plans)
        for s in stages:
            s()
        gc.collect()
        drv.Context.synchronize()
        f0 = free_gb()
        for i in range(ITERS):
            for s in stages:
                s()
        gc.collect()
        drv.Context.synchronize()
        f1 = free_gb()
        print("%-22s : %+8.2f MB/iter  (free %.2f -> %.2f GB)"
              % (name, (f0 - f1) * 1024.0 / ITERS, f0, f1))
