#!/usr/bin/env python
"""SLURM-launched runner for the bank-backed FIR unit tests that do waveform
generation (so they must NOT run on the login node): the FIR-vs-brute matched
filter parity and the power chi-square-vs-brute parity. Run via run_chisq_parity.sh.
"""
import sys

sys.argv = ['r', '--scheme', 'cpu']
sys.path.insert(0, 'test')

import unittest
import importlib

t = importlib.import_module('test_multi_inspiral_fir')

suite = unittest.TestSuite()
suite.addTest(t.TestFIRvsBruteMatchedFilter(
    'test_fir_reconstructs_brute_matched_filter'))
suite.addTest(t.TestFIRvsBruteMatchedFilter('test_power_chisq_matches_brute'))
suite.addTest(t.TestFIRvsBruteMatchedFilter('test_auto_chisq_matches_brute'))
res = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if res.wasSuccessful() else 1)
