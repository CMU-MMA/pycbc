from pycbc.scheme import CUDAScheme
import pycbc.fft.cufft as cf
from pycbc.types import zeros, complex64

with CUDAScheme():
    a = zeros(2**21, dtype=complex64)
    b = zeros(2**21, dtype=complex64)
    import pycbc.fft as fft
    for _ in range(100):
        fft.ifft(a, b)
    assert len(cf._reverse_plans) == 1, list(cf._reverse_plans.keys())
print("plan cache OK")
