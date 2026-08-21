import numpy as np
import pycuda.autoinit
import pycuda.driver as drv
import pycuda.gpuarray as ga
from pycuda.tools import DeviceMemoryPool


def free_gb():
    return drv.mem_get_info()[0] / 2**30


rng = np.random.default_rng(11)
ITERS = 1500

# --- Pattern 1: fixed sizes (control; expect flat) ------------------------
persist = None
f0 = free_gb()
for i in range(ITERS):
    tmp = [ga.empty(4_000_000, np.float32) for _ in range(4)]
    del tmp
    persist = ga.empty(1_000_000, np.complex64)
print("fixed sizes      : %+7.3f MB/iter (free %.2f -> %.2f)"
      % ((f0 - free_gb()) * 1024 / ITERS, f0, free_gb()))
del persist

# --- Pattern 2: varying transient sizes + varying survivor ---------------
# (mimics production: per-tile coherent buffers vary with trigger count;
#  filters_dev per coarse group varies with n_fine and survives the group)
persist = None
f0 = free_gb()
for i in range(ITERS):
    tmp = [ga.empty(int(rng.integers(50_000, 9_000_000)), np.float32)
           for _ in range(6)]
    del tmp
    persist = ga.empty(int(rng.integers(50_000, 2_000_000)), np.complex64)
print("varying sizes    : %+7.3f MB/iter (free %.2f -> %.2f)"
      % ((f0 - free_gb()) * 1024 / ITERS, f0, free_gb()))
del persist

# --- Pattern 3: same varying pattern through a DeviceMemoryPool ----------
pool = DeviceMemoryPool()
rng = np.random.default_rng(11)
persist = None
f0 = free_gb()
for i in range(ITERS):
    tmp = [ga.empty(int(rng.integers(50_000, 9_000_000)), np.float32,
                    allocator=pool.allocate) for _ in range(6)]
    del tmp
    persist = ga.empty(int(rng.integers(50_000, 2_000_000)), np.complex64,
                       allocator=pool.allocate)
print("varying + pool   : %+7.3f MB/iter (free %.2f -> %.2f)"
      % ((f0 - free_gb()) * 1024 / ITERS, f0, free_gb()))
print("pool held bytes  : %.2f GB"
      % (pool.active_bytes / 2**30 if hasattr(pool, 'active_bytes') else -1))
