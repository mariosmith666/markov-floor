"""Quant Markov Trading Floor: HMM regime trading for Solana tokens."""
import os as _os

# One BLAS thread per process: the study runs many small HMM fits in parallel processes, and
# multi-threaded BLAS in each worker oversubscribes the CPU badly (load 27 on 8 cores).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "0.3.0"
