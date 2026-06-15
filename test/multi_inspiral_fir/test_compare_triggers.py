#!/usr/bin/env python
# Copyright (C) 2026
#
# This program is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation; either version 3 of the License, or (at your
# option) any later version.

"""Hermetic unit test for compare_triggers.py's strict vs default gates.

No ratio bank, no GPU, no Slurm -- writes two tiny EventManagerCoherent-shaped
HDF5 files (a shared loud injection trigger plus a deviating weak-trigger
population) and runs the comparator as a subprocess. Confirms the default
detection gate PASSES while each opt-in strict gate FAILS on the same data
(handoff acceptance #6).

Run:  python3 test/multi_inspiral_fir/test_compare_triggers.py
"""

import os
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARATOR = os.path.join(HERE, 'compare_triggers.py')

# Distinct, stable template hashes (int64, as the comparator reads them).
HASH_A = 111  # the loud injection template (present in both engines)
HASH_B = 222  # a weak template the FIR engine misses
HASH_C = 333  # a weak template that appears only in the FIR engine


def _write(path, snr, t, hashes, ra=None, dec=None, slide=None):
    """Write a minimal EventManagerCoherent-shaped file. One H1 event per
    network trigger; network/H1_event_id links to H1/template_hash (the same
    indirection compare_triggers.load() resolves)."""
    n = len(snr)
    ra = [1.0] * n if ra is None else ra
    dec = [0.5] * n if dec is None else dec
    slide = [0] * n if slide is None else slide
    eids = np.arange(n, dtype=np.int64)
    with h5py.File(path, 'w') as f:
        g = f.create_group('network')
        g['coherent_snr'] = np.asarray(snr, dtype=np.float32)
        g['end_time_gc'] = np.asarray(t, dtype=np.float64)
        g['slide_id'] = np.asarray(slide, dtype=np.int64)
        g['ra'] = np.asarray(ra, dtype=np.float64)
        g['dec'] = np.asarray(dec, dtype=np.float64)
        g['H1_event_id'] = eids
        h = f.create_group('H1')
        h['event_id'] = eids
        h['template_hash'] = np.asarray(hashes, dtype=np.int64)


class TestCompareTriggersStrictMode(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mifir_cmp_')
        self.brute = os.path.join(self.dir, 'brute.hdf')
        self.fir = os.path.join(self.dir, 'fir.hdf')
        # Brute: loud (SNR 25, hash A) + a weak trigger (SNR 7, hash B).
        _write(self.brute, snr=[25.0, 7.0], t=[100.0, 200.0],
               hashes=[HASH_A, HASH_B])
        # FIR: the SAME loud trigger (0.4% high) + a DIFFERENT weak trigger
        # (hash C at a different time) -> brute's weak B is missed and a weak C
        # is extra, while the loud injection still matches within tolerance.
        _write(self.fir, snr=[25.1, 8.0], t=[100.0, 300.0],
               hashes=[HASH_A, HASH_C])

    def tearDown(self):
        for p in (self.brute, self.fir):
            if os.path.exists(p):
                os.remove(p)
        os.rmdir(self.dir)

    def _run(self, *extra):
        r = subprocess.run(
            [sys.executable, COMPARATOR, '--brute', self.brute,
             '--fir', self.fir, *extra],
            capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def test_default_gate_passes(self):
        # The loud injection matches within tolerance and there are no strong
        # missed/extra triggers, so the default detection gate passes (exit 0)
        # despite the weak-population difference.
        rc, out = self._run()
        self.assertEqual(rc, 0, f"default gate should PASS:\n{out}")
        self.assertIn("GATE: PASS", out)

    def test_strict_weak_extra_fails(self):
        rc, out = self._run('--max-weak-extra', '0')
        self.assertEqual(rc, 2, f"weak-extra strict gate should FAIL:\n{out}")
        self.assertIn("weak trigger(s) only in FIR", out)

    def test_strict_weak_missed_fails(self):
        rc, out = self._run('--max-weak-missed', '0')
        self.assertEqual(rc, 2, f"weak-missed strict gate should FAIL:\n{out}")
        self.assertIn("weak trigger(s) missed by FIR", out)

    def test_strict_match_fraction_fails(self):
        # Only 1 of 2 brute triggers matched -> fraction 0.5 < 0.9.
        rc, out = self._run('--require-match-fraction', '0.9')
        self.assertEqual(rc, 2, f"match-fraction strict gate should FAIL:\n{out}")
        self.assertIn("match fraction", out)

    def test_strict_all_ratio_deviation_fails(self):
        # The loud match is 0.4% high; a 0.1% all-matched ceiling must fail it
        # even though it is well inside the default 2% detection tolerance.
        rc, out = self._run('--max-all-ratio-deviation', '0.001')
        self.assertEqual(rc, 2, f"all-ratio strict gate should FAIL:\n{out}")
        self.assertIn("matched trigger off by", out)

    def test_strict_passes_when_within_limits(self):
        # Loose strict limits that the data satisfies -> still PASS, proving the
        # strict path is not failing unconditionally.
        rc, out = self._run('--max-weak-missed', '5', '--max-weak-extra', '5',
                            '--max-all-ratio-deviation', '0.05',
                            '--require-match-fraction', '0.4')
        self.assertEqual(rc, 0, f"loose strict gate should PASS:\n{out}")
        self.assertIn("GATE: PASS", out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
