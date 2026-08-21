import gc
import numpy as np
from pycbc.scheme import CUDAScheme
from pycbc.types import FrequencySeries, zeros, complex64

N = 2**21


def free_gb(drv):
    return drv.mem_get_info()[0] / 2**30


with CUDAScheme():
    import pycuda.driver as drv
    from pycbc.filter import matched_filter_core

    rng = np.random.default_rng(7)
    df = 1.0 / 1024.0
    ht = (rng.standard_normal(N // 2 + 1) + 1j * rng.standard_normal(N // 2 + 1)).astype(np.complex64)
    st = (rng.standard_normal(N // 2 + 1) + 1j * rng.standard_normal(N // 2 + 1)).astype(np.complex64)
    htilde = FrequencySeries(ht, delta_f=df)
    stilde = FrequencySeries(st, delta_f=df)
    psd = FrequencySeries((np.abs(st) ** 2 + 1.0).astype(np.float32), delta_f=df)

    # warm up plans/kernels
    snr, corr, norm = matched_filter_core(htilde, stilde, psd=psd,
                                          low_frequency_cutoff=20.0, h_norm=1.0)
    ref = snr * 0.5
    del snr, corr, ref
    gc.collect()
    gc.disable()

    f0 = free_gb(drv)
    keep = None
    for i in range(30):
        snr, corr, norm = matched_filter_core(htilde, stilde, psd=psd,
                                              low_frequency_cutoff=20.0,
                                              h_norm=1.0)
        ref = snr * 0.5   # mimics compute_reference_snr's rescale
    f1 = free_gb(drv)
    del snr, corr, ref
    f2 = free_gb(drv)
    print("free: start %.2f  after 30 iters %.2f  after del %.2f" % (f0, f1, f2))
    print("held by loop (GB): %.2f ; recovered by del: %.2f" % (f0 - f1, f2 - f1))

    # who holds GPU memory? scan gc-tracked objects for device arrays
    try:
        from pycuda.gpuarray import GPUArray
        gpuobjs = [o for o in gc.get_objects() if isinstance(o, GPUArray)]
        print("gc-tracked GPUArray objects: %d" % len(gpuobjs))
        import collections
        sizes = collections.Counter(o.nbytes for o in gpuobjs)
        print("sizes:", dict(sizes))
        # show referrer chains for a few of the big ones
        big = [o for o in gpuobjs if o.nbytes >= 2**23][:3]
        for o in big:
            refs = [type(r).__name__ for r in gc.get_referrers(o)
                    if not isinstance(r, list) or len(r) < 100]
            print("referrers of %d-byte GPUArray:" % o.nbytes, refs[:8])
            for r in gc.get_referrers(o):
                tn = type(r).__name__
                if tn in ('dict',):
                    keys = list(r)[:6]
                    print("   dict keys:", keys)
                elif tn not in ('list', 'frame'):
                    print("   ", tn, repr(r)[:120])
    except Exception as e:
        print("introspection failed:", e)

    ncoll = gc.collect()
    f3 = free_gb(drv)
    print("gc.collect() freed %d objects; free now %.2f (recovered %.2f GB)"
          % (ncoll, f3, f3 - f2))
