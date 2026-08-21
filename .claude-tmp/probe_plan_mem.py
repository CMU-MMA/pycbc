import numpy as np
import pycuda.autoinit
import pycuda.driver as drv
from skcuda import fft as cu_fft

def free_gb():
    f, t = drv.mem_get_info()
    return f / 2**30

print("start free %.2f GB" % free_gb())

# The production inverse-plan key set: k_tile in 1..32, n_blocks=256, N_FFT=4096
plans = []
f0 = free_gb()
for k in range(1, 33):
    batch = k * 256
    plans.append(cu_fft.Plan((4096,), np.complex64, np.complex64, batch=batch))
f1 = free_gb()
print("32 inverse plans (batch=256..8192): %.2f GB consumed" % (f0 - f1))

# second segment length -> second n_blocks value, another 32 keys
for k in range(1, 33):
    batch = k * 261
    plans.append(cu_fft.Plan((4096,), np.complex64, np.complex64, batch=batch))
f2 = free_gb()
print("64 plans total: %.2f GB consumed" % (f0 - f2))

# the 2M-point C2C plan matched_filter_core needs (batch=1)
p2m = cu_fft.Plan((2**21,), np.complex64, np.complex64, batch=1)
f3 = free_gb()
print("one 2M C2C plan: %.2f GB" % (f2 - f3))

# free everything, confirm memory returns
del plans, p2m
import gc; gc.collect()
print("after free: %.2f GB free (started %.2f)" % (free_gb(), f0))
