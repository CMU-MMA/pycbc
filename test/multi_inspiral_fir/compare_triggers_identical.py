#!/usr/bin/env python
"""Assert two EventManagerCoherent HDF5 trigger files are IDENTICAL.

This is the correctness gate for the *read-once* change in
``pycbc_multi_inspiral_fir`` (read/condition the segment data once, then loop
the ratio-bank shards in one process instead of one process per shard). That is
a data-reuse + scheduling change, NOT new math: the conditioned data, the PSD,
the coarse references and the per-shard filtering kernels are all unchanged, so
a given shard's on-disk trigger set must come out **bit-for-bit identical** to
running that shard in its own process.

Unlike ``compare_triggers.py`` (which fuzzy-matches FIR vs brute by
template_hash+time within a tolerance), this comparator walks every HDF5 dataset
in both files and requires exact equality -- integers exactly, and floats
exactly too (the GPU reductions use ordered stream-compaction and the per-shard
processing order does not change, so the float results are reproducible).

Exit 0 if every dataset matches; exit 2 on any difference (and print where).
"""
import argparse
import sys

import numpy as np
import h5py

# Performance metadata written by EventManagerCoherent.save_performance: these
# are timing/throughput annotations (NOT triggers), so they legitimately differ
# between the old per-shard-process path and the read-once in-process loop. They
# are matched by dataset basename and excluded from the identity check by
# default (pass --include-perf to compare them too). Everything else -- every
# trigger column, the gating info, the segment boundaries -- must match exactly.
PERF_NAMES = {'filter_rate_per_core', 'setup_time_fraction',
              'templates_per_core'}


def collect(path):
    """Return {dataset_path: ndarray} for every dataset in the file."""
    items = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            items[name] = obj[()]

    with h5py.File(path, 'r') as f:
        f.visititems(visit)
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--a', required=True, help="Reference file (old path).")
    ap.add_argument('--b', required=True, help="Test file (read-once path).")
    ap.add_argument('--label', default='', help="Tag for the verdict line.")
    ap.add_argument('--include-perf', action='store_true',
                    help="Also compare the timing/performance metadata "
                         "(filter_rate_per_core, setup_time_fraction, "
                         "templates_per_core); off by default since these "
                         "legitimately differ between the two scheduling paths.")
    ap.add_argument('--require-nonempty', action='store_true',
                    help="Also fail unless both files carry at least one "
                         "network trigger -- so an identity check on a "
                         "trigger-bearing run cannot pass vacuously on two "
                         "empty trigger sets.")
    args = ap.parse_args()

    def is_perf(path):
        return (not args.include_perf
                and path.rsplit('/', 1)[-1] in PERF_NAMES)

    try:
        A = collect(args.a)
        B = collect(args.b)
    except OSError as e:
        print(f"IDENTICAL GATE [{args.label}]: FAIL (cannot read: {e})")
        sys.exit(2)

    ok = True
    ka = {k for k in A if not is_perf(k)}
    kb = {k for k in B if not is_perf(k)}
    n_ignored = (len(A) - len(ka)) + (len(B) - len(kb))
    only_a = sorted(ka - kb)
    only_b = sorted(kb - ka)
    if only_a:
        print(f"  datasets only in A ({args.a}): {only_a}")
        ok = False
    if only_b:
        print(f"  datasets only in B ({args.b}): {only_b}")
        ok = False

    n_checked = 0
    for k in sorted(ka & kb):
        va = np.asarray(A[k])
        vb = np.asarray(B[k])
        n_checked += 1
        if va.shape != vb.shape:
            print(f"  SHAPE mismatch {k}: {va.shape} vs {vb.shape}")
            ok = False
            continue
        if np.array_equal(va, vb):
            continue
        ok = False
        # Quantify a numeric mismatch so a real divergence is diagnosable.
        if va.dtype.kind in 'fc' and vb.dtype.kind in 'fc':
            d = np.abs(va.astype(np.complex128) - vb.astype(np.complex128))
            nbad = int((d > 0).sum())
            print(f"  VALUE mismatch {k}: n={va.size} nbad={nbad} "
                  f"max|Δ|={float(d.max()):.3e}")
        else:
            nbad = int((va != vb).sum())
            print(f"  VALUE mismatch {k}: n={va.size} nbad={nbad} (non-float)")

    print(f"  compared {n_checked} dataset(s); ignored {n_ignored} perf "
          f"metadata dataset(s)")

    if args.require_nonempty:
        na = A.get('network/coherent_snr')
        nb = B.get('network/coherent_snr')
        la = 0 if na is None else int(np.asarray(na).size)
        lb = 0 if nb is None else int(np.asarray(nb).size)
        print(f"  network triggers: A={la} B={lb}")
        if la == 0 or lb == 0:
            print("  FAIL: --require-nonempty set but a file has no network "
                  "triggers (vacuous identity)")
            ok = False

    print(f"IDENTICAL GATE [{args.label}]:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 2)


if __name__ == '__main__':
    main()
