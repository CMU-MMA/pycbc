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

"""Unit tests for the FIR-de-chirped coherent search (pycbc_multi_inspiral_fir)
and its engine extensions in pycbc.filter.matched_ratio.

Run as:
    python3 test/test_multi_inspiral_fir.py            # CPU
    python3 test/test_multi_inspiral_fir.py --scheme cuda   # GPU (Slurm)

Suites:
  A. Engine SNR(t) self-consistency: the full per-template SNR time series
     reconstructed by RatioMatchedFilterControl.fine_snr_timeseries reproduces,
     at every above-threshold time index, the values found by the validated
     peak-finding kernel (_execute_blocked_kernel). When run under the CUDA
     scheme this becomes a CPU-vs-CUDA parity check of the engine (Phase 2).
  C. Tap fidelity: if a ratio bank is available (env MIFIR_DIR), every fine
     template's stored filter_match is >= 0.99.
  E. --high-frequency-cutoff consistency: the reference SNR normalization
     integrates the same band as the filter integral (regression test).
  F. Even-tap centering: a delta tap at the pycbc_fir_bank design center
     (K-1)//2 is the identity filter, single-rate AND under decimation
     (regression test for the K//2 roll that shifted even-count filters by
     one tap-rate sample -- a half engine sample at decimation 2).

Suites B (FIR-vs-brute correctness) and D (throughput) are driven end-to-end
on a compute node by test/multi_inspiral_fir/run_validation.sbatch, which runs
both executables on a shared injection and compares coherent SNR.
"""

import os
import unittest
import numpy as np

from pycbc.filter.matched_ratio import RatioMatchedFilterControl
from utils import parse_args_all_schemes, simple_exit

_scheme, _context = parse_args_all_schemes("MultiInspiralFIR")


def _bank_or_skip(test, path):
    """Resolve a ratio-bank-dependent test's input. By default a missing bank
    skips the test (these checks need a built bank that only exists on a
    configured cluster). With MIFIR_REQUIRE_BANK=1 a missing bank is instead a
    hard FAILURE -- use that in the integration suite so a clean checkout cannot
    silently no-op the bank-backed coverage. Returns the path when present."""
    if os.path.exists(path):
        return path
    if os.environ.get("MIFIR_REQUIRE_BANK") == "1":
        test.fail(f"required ratio bank missing (MIFIR_REQUIRE_BANK=1): {path}")
    test.skipTest(f"no ratio bank at {path}")


class TestRatioEngineSNRSeries(unittest.TestCase):
    """Suite A: the reconstructed SNR(t) matches the peak-finder kernel."""

    def setUp(self):
        self.context = _context
        self.scheme = _scheme
        np.random.seed(2026)
        self.eng = RatioMatchedFilterControl(
            snr_threshold=3.0, delta_f=1.0 / 256, fir_fft_length=4096,
            batch_size=8, tap_sample_rate=2048, engine_sample_rate=2048)
        self.n_samples = 120000
        ref = (np.random.randn(self.n_samples)
               + 1j * np.random.randn(self.n_samples)).astype(np.complex64)
        for t in (30000, 60000, 90000):
            ref[t] += 50.0  # strong spikes -> clear-threshold peaks
        self.ref = ref
        ntap = 151
        taps = (np.random.randn(3, ntap) * 0.1).astype(np.float32)
        taps[:, ntap // 2] += 1.0  # near-delta -> tracks reference
        self.counts = np.array([ntap, ntap, ntap], dtype=np.int32)
        self.filters_f, _ = self.eng.prepare_filters(taps, self.counts)
        self.valid = slice(2000, self.n_samples - 2000)

    def test_series_matches_kernel(self):
        eng = self.eng
        eng.ref_snr = self.ref.copy()
        eng._block_fft_cache = {}
        f_idx, t_idx, snr_vals, _ = eng._execute_blocked_kernel(
            self.ref, self.filters_f, self.counts, self.valid)
        series = [
            eng.fine_snr_timeseries(self.filters_f[j], self.counts[j],
                                    self.valid, ref_snr=self.ref,
                                    block_cache={})
            for j in range(3)
        ]
        self.assertGreater(len(f_idx), 0, "kernel found no peaks")
        maxerr = 0.0
        for fi, ti, sv in zip(f_idx, t_idx, snr_vals):
            maxerr = max(maxerr, abs(series[fi][ti] - sv))
        self.assertLess(maxerr, 1e-2,
                        f"series vs kernel max error {maxerr:.3e}")

    def test_cpu_cuda_parity(self):
        """Suite A (Phase 2): the GPU-reconstructed SNR(t) matches the CPU
        reference to single precision.

        Only meaningful under ``--scheme cuda``: on CPU both branches run the
        identical deterministic CPU code path, so the comparison is a tautology
        (exactly 0.0) and is skipped. On CUDA the reference runs the scipy+cython
        CPU path while the active branch runs the cufft+PyCUDA path; we require
        the difference to be (a) > 0 -- a 0.0 would mean the GPU path silently
        fell back to CPU -- and (b) < 1e-4 relative (single-precision FFT
        round-off between two different FFT libraries)."""
        if self.scheme != 'cuda':
            self.skipTest("CPU-vs-CUDA parity is only meaningful under "
                          "--scheme cuda (on CPU it compares identical code).")
        from pycbc.scheme import CPUScheme
        with CPUScheme():
            ref_cpu = [
                self.eng.fine_snr_timeseries(self.filters_f[j], self.counts[j],
                                             self.valid, ref_snr=self.ref,
                                             block_cache={})
                for j in range(3)]
        with self.context:
            ref_sch = [
                self.eng.fine_snr_timeseries(self.filters_f[j], self.counts[j],
                                             self.valid, ref_snr=self.ref,
                                             block_cache={})
                for j in range(3)]
        for j in range(3):
            denom = np.abs(ref_cpu[j]).max()
            relerr = np.abs(ref_sch[j] - ref_cpu[j]).max() / denom
            print(f"  filter {j}: CUDA-vs-CPU rel err = {relerr:.3e}")
            # > 0: guards against a silent CPU fallback (identical paths -> 0.0)
            self.assertGreater(relerr, 0.0,
                               f"filter {j}: CUDA result is bit-identical to "
                               "CPU -- the GPU path did not actually run.")
            self.assertLess(relerr, 1e-4,
                            f"filter {j} CUDA-vs-CPU rel err {relerr:.2e}")

    def test_block_cache_reuse_is_consistent(self):
        """Reusing one block-FFT cache across filters gives identical output."""
        eng = self.eng
        shared = {}
        a = eng.fine_snr_timeseries(self.filters_f[0], self.counts[0],
                                    self.valid, ref_snr=self.ref,
                                    block_cache=shared)
        # Filter 1 then re-run filter 0 against the now-populated shared cache.
        eng.fine_snr_timeseries(self.filters_f[1], self.counts[1],
                                self.valid, ref_snr=self.ref,
                                block_cache=shared)
        a2 = eng.fine_snr_timeseries(self.filters_f[0], self.counts[0],
                                     self.valid, ref_snr=self.ref,
                                     block_cache=shared)
        self.assertTrue(np.array_equal(a, a2),
                        "block-FFT cache reuse changed the result")

    def test_batched_matches_single(self):
        """Suite A (Phase 3): the tiled GPU path (fine_snr_timeseries_batch)
        reproduces the validated single-template GPU path to single precision.

        This is the guard that batching K fine templates into one
        multiply+ifft+assemble did not change the per-template math: the only
        differences from the single-filter kernels are the batch dimension (a
        larger cufft batch -> single-precision round-off) and the fine-rescale
        division folded into the assemble. CUDA-only (the batched method is the
        GPU throughput core; on CPU the driver uses the per-template path)."""
        if self.scheme != 'cuda':
            self.skipTest("fine_snr_timeseries_batch is the CUDA throughput "
                          "path; nothing to compare on CPU.")
        from pycbc.types import zeros, complex64, Array
        eng = self.eng
        K = 3
        n_taps = int(self.counts.max())
        valid = self.valid
        L = valid.stop - valid.start
        # Non-trivial per-template rescales: batched divides them out, so we
        # multiply them back before comparing to the (un-rescaled) single path.
        rescales = np.array([1.0, 1.7, 0.6], dtype=np.float32)
        with self.context:
            singles = [
                eng.fine_snr_timeseries(self.filters_f[j], n_taps, valid,
                                        ref_snr=self.ref, block_cache={},
                                        return_device=False)
                for j in range(K)]
            filt_dev = Array(np.ascontiguousarray(
                self.filters_f[:K].reshape(-1), dtype=np.complex64))
            ref_dev = Array(np.ascontiguousarray(self.ref, dtype=np.complex64))
            rescales_dev = Array(rescales)
            out_buf = zeros(K * L, dtype=complex64)
            rows = eng.fine_snr_timeseries_batch(
                filt_dev, K, n_taps, valid, ref_dev, {}, rescales_dev, out_buf)
            rows_host = [r.numpy() for r in rows]
        for j in range(K):
            got = rows_host[j] * rescales[j]          # undo folded /rescale
            want = singles[j][valid]
            denom = np.abs(want).max()
            # The batched path must actually produce the (non-trivial) series,
            # not zeros -- ``want`` has clear SNR peaks from the seeded spikes.
            self.assertGreater(np.abs(got).max(), 0.0,
                               f"filter {j}: batched output is all zeros")
            relerr = np.abs(got - want).max() / denom
            print(f"  batched filter {j}: vs single-template rel err "
                  f"= {relerr:.3e}")
            # Bit-identical (relerr == 0) is acceptable here: both run on the
            # GPU, so unlike the CPU/CUDA parity test there is no silent-fallback
            # to catch -- the only guard is that batching did not change the math.
            self.assertLess(
                relerr, 1e-4, f"filter {j}: batched-vs-single rel err "
                f"{relerr:.2e} (batching changed the per-template math)")


class TestEvenTapCentering(unittest.TestCase):
    """Suite F: even tap counts must use the pycbc_fir_bank centering.

    pycbc_fir_bank designs tap j at time j - (K-1)//2 for BOTH parities
    (even K spans -K/2+1 .. K/2). So a tap vector that is 1.0 at index
    (K-1)//2 and zero elsewhere is exactly the identity filter: the
    reconstructed series must equal the reference series. Regression test
    for the engine rolling by K//2, which shifted every even-count filter
    by one tap-rate sample (an envelope-sampling half engine sample under
    decimation 2 -- the 1.5% loss seen in the multi-rate even-tap
    validation).

    The reference is built block-analytic (upper half spectrum zero) so the
    engine's analytic multiply is transparent to the comparison.
    """

    N_FFT = 4096

    def setUp(self):
        np.random.seed(2027)
        spec = np.zeros(self.N_FFT, dtype=np.complex64)
        nhalf = self.N_FFT // 2
        spec[:nhalf] = (np.random.randn(nhalf)
                        + 1j * np.random.randn(nhalf))
        self.ref = np.fft.ifft(spec).astype(np.complex64)
        self.valid = slice(400, 3600)

    def _delta_series(self, n_taps, tap_sr, engine_sr):
        eng = RatioMatchedFilterControl(
            snr_threshold=3.0, delta_f=1.0 / 256,
            fir_fft_length=self.N_FFT, batch_size=8,
            tap_sample_rate=tap_sr, engine_sample_rate=engine_sr)
        taps = np.zeros((1, n_taps), dtype=np.float32)
        taps[0, (n_taps - 1) // 2] = 1.0   # the design-center tap (t = 0)
        counts = np.array([n_taps], dtype=np.int32)
        filters_f, _ = eng.prepare_filters(taps, counts)
        return eng.fine_snr_timeseries(filters_f[0], n_taps, self.valid,
                                       ref_snr=self.ref, block_cache={})

    def _check_identity(self, out, label):
        scale = np.abs(self.ref).max()
        err = np.abs(out[self.valid] - self.ref[self.valid]).max() / scale
        self.assertLess(err, 1e-4,
                        f"{label}: delta tap at (K-1)//2 is not the identity "
                        f"filter (max rel err {err:.3e}) -- even-tap "
                        "centering is off")

    def test_even_taps_single_rate(self):
        self._check_identity(self._delta_series(150, 2048, 2048),
                             "K=150, decimate=1")

    def test_even_taps_multirate(self):
        self._check_identity(self._delta_series(300, 4096, 2048),
                             "K=300, decimate=2")

    def test_odd_taps_unchanged(self):
        self._check_identity(self._delta_series(151, 2048, 2048),
                             "K=151, decimate=1")
        self._check_identity(self._delta_series(301, 4096, 2048),
                             "K=301, decimate=2")


class TestFIRvsBruteMatchedFilter(unittest.TestCase):
    """The new FIR reconstruction of a fine template's complex SNR(t) must
    reproduce pycbc's existing brute-force matched filter of that same fine
    template -- the unit-level, code-independent check (the FIR engine and
    matched_filter_core share no code path).

    Setup: build a single data segment that is a (time-shifted) copy of one
    fine template, then compute that template's SNR two ways:
      (existing) matched_filter_core(fine_template, data)
      (new)      compute reference SNR on the *coarse* template, then
                 fine_snr_timeseries() with the fine template's FIR taps,
                 divided by the bank's snr_rescale.
    They should agree to roughly the FIR tap mismatch (sub-percent).
    """

    def _build(self):
        import os
        import h5py
        from pycbc.filter.matchedfilter import matched_filter_core, sigmasq
        from pycbc.types import FrequencySeries
        from pycbc.waveform.bank import RatioFilterBank
        import pycbc.psd
        d = os.environ.get('MIFIR_DIR',
                           '/hildafs/projects/phy220048p/xhall/scratch/mifir')
        path = os.path.join(d, 'ratio_bank.hdf')
        _bank_or_skip(self, path)  # skip (or fail under MIFIR_REQUIRE_BANK)
        flow = 45.0
        sample_rate = 2048
        tlen = 32768            # 16 s at 2048 Hz (> the ~10-13 s templates)
        delta_f = sample_rate / float(tlen)
        flen = tlen // 2 + 1
        bank = RatioFilterBank(path, flen, delta_f, np.complex64,
                               low_frequency_cutoff=flow, phase_order='-1',
                               approximant='TaylorF2')
        # A flat (unit) PSD, used identically by BOTH the brute and FIR matched
        # filters here. Rationale: (1) conditioning -- the bank templates are
        # O(1) with no DYN_RANGE scaling, so a realistic ~1e-47 PSD overflows
        # float32 sigmasq; (2) validity -- for whatever PSD both sides use, the
        # FIR reconstruction equals matched_filter(fine) because the coarse
        # template cancels analytically (fft(MF(coarse))*conj(taps) ~
        # conj(h_fine)*data/psd) and the taps approximate h_fine/h_coarse. This
        # does NOT claim the SNR is PSD-independent; it claims a flat PSD is a
        # legitimate common choice for the FIR-vs-brute comparison. The residual
        # is the tap mismatch (~1 - filter_match), which is why we pick the
        # best-matched fine template below to keep the bound tight.
        psd = FrequencySeries(np.ones(flen, dtype=np.float32), delta_f=delta_f)
        coarse_idx = int(bank.coarse_indices[0])
        coarse = bank.get_coarse_template(coarse_idx)
        taps, counts, fine_indices = bank.get_firs(coarse_idx)
        # Pick the fine template best represented by this coarse reference.
        with h5py.File(path, 'r') as f:
            fm = f['fir_data'][str(coarse_idx)]['filter_match'][:]
        j = int(np.argmax(fm))
        fine_gid = int(fine_indices[j])
        fine = bank[fine_gid]
        # Data = fine template shifted to mid-segment (peak in the interior).
        k = np.arange(flen)
        shift = (-1.0) ** k                       # time shift by tlen/2 samples
        stilde = FrequencySeries(
            (fine.numpy() * shift).astype(np.complex64), delta_f=delta_f,
            dtype=np.complex64)
        return dict(bank=bank, psd=psd, coarse=coarse, fine=fine,
                    fine_gid=fine_gid, taps=taps, counts=counts, j=j,
                    stilde=stilde, flow=flow, sample_rate=sample_rate,
                    tlen=tlen)

    def test_fir_reconstructs_brute_matched_filter(self):
        from pycbc.filter.matchedfilter import matched_filter_core, sigmasq
        b = self._build()
        if b is None:
            self.skipTest("no ratio bank for the FIR-vs-brute unit test")
        psd, stilde, flow = b['psd'], b['stilde'], b['flow']

        # (existing) brute matched filter of the FINE template
        hf = sigmasq(b['fine'], psd=psd, low_frequency_cutoff=flow)
        snr_f, _, norm_f = matched_filter_core(
            b['fine'], stilde, psd=psd, low_frequency_cutoff=flow, h_norm=hf)
        brute = (snr_f.numpy() * norm_f)

        # (new) reference SNR on the COARSE template, then FIR-filter
        eng = RatioMatchedFilterControl(
            snr_threshold=4.0, delta_f=stilde.delta_f, fir_fft_length=4096,
            batch_size=8, tap_sample_rate=b['sample_rate'],
            engine_sample_rate=b['sample_rate'])
        hc = sigmasq(b['coarse'], psd=psd, low_frequency_cutoff=flow)
        snr_c, _, norm_c = matched_filter_core(
            b['coarse'], stilde, psd=psd, low_frequency_cutoff=flow, h_norm=hc)
        delta_t = 1.0 / b['sample_rate']
        ref_snr = (snr_c.numpy() * (norm_c * delta_t)).astype(np.complex64)
        filters_f, _ = eng.prepare_filters(b['taps'], b['counts'])
        valid = slice(b['tlen'] // 4, 3 * b['tlen'] // 4)
        series = eng.fine_snr_timeseries(filters_f[b['j']],
                                         int(b['counts'][b['j']]), valid,
                                         ref_snr=ref_snr, block_cache={})
        rescale = float(b['bank'].snr_rescale(b['fine_gid'],
                                              method='precalculated_sigma'))
        fir = series / rescale

        # Compare peak (recovered SNR) of new vs existing.
        bpk = np.abs(brute).max()
        fpk = np.abs(fir[valid]).max()
        ratio = fpk / bpk
        print(f"  brute fine SNR peak = {bpk:.4f}, FIR peak = {fpk:.4f}, "
              f"ratio = {ratio:.5f}")
        self.assertLess(abs(ratio - 1.0), 0.02,
                        f"FIR vs brute matched-filter peak off by "
                        f"{abs(ratio-1)*100:.2f}%")
        # Complex (magnitude AND phase) agreement at the peak: the coherent
        # combination uses the complex SNR, so phase must match too. Compare
        # the complex residual, and the phase explicitly.
        bt = int(np.argmax(np.abs(brute)))
        complex_relerr = abs(fir[bt] - brute[bt]) / abs(brute[bt])
        phase_diff = abs(np.angle(fir[bt] / brute[bt]))
        print(f"  at brute peak t={bt}: complex rel err = {complex_relerr:.5f}, "
              f"phase diff = {phase_diff:.2e} rad")
        self.assertLess(complex_relerr, 0.02,
                        "FIR complex SNR at the brute peak disagrees (mag/phase)")
        self.assertLess(phase_diff, 0.05,
                        f"FIR SNR phase at the brute peak off by {phase_diff:.3f} rad")

    def test_power_chisq_matches_brute(self):
        """The FIR path's lazy power chi-square
        (pycbc.events.coherent_batch.power_chisq_at_triggers -- a direct
        time-shift-and-sum at the trigger indices) must reproduce the
        independent, FFT-based pycbc.vetoes.power_chisq of the same regenerated
        fine template against the same data. This is the chi-square analogue of
        the FIR-vs-brute SNR parity gate: a genuinely different code path
        (power_chisq_at_points_from_precomputed vs power_chisq_from_precomputed)
        computing the same statistic, so agreement validates the veto wiring."""
        from pycbc.filter.matchedfilter import matched_filter_core
        from pycbc.vetoes import power_chisq, SingleDetPowerChisq
        from pycbc.types import FrequencySeries
        from pycbc.events import coherent_batch as cohb
        b = self._build()
        if b is None:
            self.skipTest("no ratio bank for the FIR-vs-brute chi-square test")
        fine = b['fine']
        delta_f = b['stilde'].delta_f
        flen = len(b['stilde'])
        # Match the brute chi-square's low cutoff to the template's own f_lower so
        # both bin computations key off the same kmin (the chi-square is invariant
        # to the upper edge -- the template, hence corr, is zero above end_idx).
        flow = float(fine.f_lower)
        num_bins = 16
        # SingleDetPowerChisq eval()s its bins argument, so it takes a string,
        # exactly as the driver hands it args.chisq_bins (argparse string);
        # the free power_chisq() takes the int directly.
        num_bins_arg = str(num_bins)
        # A fresh flat PSD (used identically by both paths).
        psd = FrequencySeries(np.ones(flen, dtype=np.float32), delta_f=delta_f)
        # Data = the template buried in seeded Gaussian noise, so the chi-square
        # is meaningfully non-zero across a spread of times (a noiseless template
        # gives chi-square ~0 near the peak, a degenerate comparison).
        rng = np.random.RandomState(20240601)
        noise = (rng.standard_normal(flen)
                 + 1j * rng.standard_normal(flen)).astype(np.complex64)
        data = FrequencySeries(
            (b['stilde'].numpy() * 6.0 + noise * 1.5).astype(np.complex64),
            delta_f=delta_f, dtype=np.complex64)

        # Reference: the FFT-path chi-square time series at every sample.
        ref_ts = power_chisq(fine, data, num_bins, psd,
                             low_frequency_cutoff=flow).numpy()
        # Trigger indices: the matched-filter peak plus a spread of offsets.
        total_snr, _, _ = matched_filter_core(
            fine, data, psd=psd, low_frequency_cutoff=flow)
        peak = int(np.argmax(np.abs(total_snr.numpy())))
        offsets = np.array([0, 3, 11, 37, 101, 257, 700], dtype=np.int64)
        idx = (peak + offsets) % len(total_snr)

        pc = SingleDetPowerChisq(num_bins_arg)
        fir_chisq, fir_dof = cohb.power_chisq_at_triggers(
            pc, fine, data, psd, flow, idx)
        ref_chisq = ref_ts[idx]

        # Degrees of freedom == 2 * (#bins) - 2, where #bins is what pycbc's own
        # bin computation yields for this template/PSD -- which can be < num_bins
        # when the template cannot support that many equal-power bins, so derive
        # the expectation from the actual bins rather than assuming num_bins.
        from pycbc.vetoes.chisq import power_chisq_bins
        nb = len(power_chisq_bins(fine, num_bins, psd, flow)) - 1
        self.assertTrue(np.all(fir_dof == 2 * nb - 2),
                        f"chisq dof {fir_dof} != {2 * nb - 2}")
        # The statistic is genuinely exercised (not all ~0).
        self.assertGreater(np.abs(ref_chisq).max(), 5.0,
                           "reference chi-square never rises above noise -- "
                           "test data is degenerate")
        # Tight relative agreement where the chi-square is well above the
        # float32 cancellation floor; absolute agreement everywhere.
        big = np.abs(ref_chisq) > 5.0
        rel = np.abs(fir_chisq[big] - ref_chisq[big]) / np.abs(ref_chisq[big])
        print(f"  power chisq: FIR vs brute max rel err = {rel.max():.2e} "
              f"over {big.sum()} points (dof={fir_dof[0]})")
        self.assertLess(rel.max(), 3e-3,
                        f"FIR power chi-square disagrees with brute: "
                        f"FIR={fir_chisq}, brute={ref_chisq}")
        self.assertTrue(np.allclose(fir_chisq, ref_chisq, rtol=3e-3, atol=0.1),
                        f"FIR={fir_chisq}, brute={ref_chisq}")

        # --chisq-bins 0 keeps the Phase-1 zero stub (no veto).
        z, zdof = cohb.power_chisq_at_triggers(
            SingleDetPowerChisq(0), fine, data, psd, flow, idx)
        self.assertTrue(np.all(z == 0) and np.all(zdof == 1),
                        "disabled power chi-square must return zeros/ones")

    def test_auto_chisq_matches_brute(self):
        """The cheap FIR auto-chi-square (coherent_batch.auto_chisq_at_triggers,
        from the reconstructed SNR series + the bank-stored autocorrelation
        window, NO search-time FFT) must reproduce pycbc.vetoes.autochisq's
        autochisq_from_precomputed (the reference, which uses the full-length
        autocorrelation). Same arithmetic, just vectorised + windowed."""
        from pycbc.filter.matchedfilter import matched_filter_core
        from pycbc.vetoes.autochisq import autochisq_from_precomputed
        from pycbc.types import FrequencySeries
        from pycbc.events import coherent_batch as cohb
        b = self._build()
        if b is None:
            self.skipTest("no ratio bank for the FIR-vs-brute auto-chi-square test")
        fine = b['fine']
        delta_f = b['stilde'].delta_f
        flen = len(b['stilde'])
        flow = float(fine.f_lower)
        psd = FrequencySeries(np.ones(flen, dtype=np.float32), delta_f=delta_f)
        # Data = template + seeded noise, so the SNR series has a real chirp peak
        # plus structure to exercise the auto-chi-square away from the peak.
        rng = np.random.RandomState(13579)
        noise = (rng.standard_normal(flen)
                 + 1j * rng.standard_normal(flen)).astype(np.complex64)
        data = FrequencySeries(
            (b['stilde'].numpy() * 6.0 + noise * 1.5).astype(np.complex64),
            delta_f=delta_f, dtype=np.complex64)

        # Normalised complex SNR series (the de-chirp output the FIR path holds).
        snr_ts, _, norm = matched_filter_core(
            fine, data, psd=psd, low_frequency_cutoff=flow)
        sn = (snr_ts.numpy() * norm).astype(np.complex64)

        # Full-length autocorrelation (reference) + the compact stored window.
        Pt, _, _ = matched_filter_core(
            fine, fine, psd=psd, low_frequency_cutoff=flow)
        Pt = Pt.numpy()
        Pt = (Pt / Pt[0]).astype(np.complex64)
        L = 128
        acorr_win = np.concatenate([Pt[-L:], Pt[:L + 1]]).astype(np.complex64)

        peak = int(np.argmax(np.abs(sn)))
        idx = (peak + np.array([0, 4, 23, 77, 150], dtype=np.int64)) % len(sn)
        stride, num_points = 2, 50  # stride*num_points = 100 <= L = 128

        for oneside in (None, 'left', 'right'):
            for twophase in (True, False):
                ref_dof, ref = autochisq_from_precomputed(
                    sn, sn, Pt, idx, stride=stride, num_points=num_points,
                    oneside=oneside, twophase=twophase)
                fir, fir_dof = cohb.auto_chisq_at_triggers(
                    sn, acorr_win, idx, stride, num_points,
                    oneside=oneside, twophase=twophase)
                self.assertTrue(
                    np.all(fir_dof == ref_dof),
                    f"auto-chisq dof {fir_dof} != {ref_dof} "
                    f"(oneside={oneside}, twophase={twophase})")
                rel = np.abs(fir - ref) / np.maximum(np.abs(ref), 1.0)
                self.assertLess(
                    rel.max(), 1e-5,
                    f"FIR auto-chisq disagrees with brute (oneside={oneside}, "
                    f"twophase={twophase}): FIR={fir}, brute={ref}")
        # Disabled (empty autocorr window) returns zeros.
        z, zdof = cohb.auto_chisq_at_triggers(
            sn, np.zeros(0, dtype=np.complex64), idx, stride, num_points)
        self.assertTrue(np.all(z == 0), "empty autocorr must give zero auto-chisq")


class TestParallelCoarseGen(unittest.TestCase):
    """Phase 2: the parallel coarse-template generation (worker + reconstruct)
    must reproduce the serial bank.get_coarse_template BIT-FOR-BIT, so results
    do not move. CPU LAL generation is deterministic, so the worker's CPU
    samples equal the serial path's; the test checks both the samples and the
    cached sigmasq (the only coarse-template outputs the engine consumes)."""

    def test_parallel_coarse_matches_serial(self):
        import os
        import numpy as np
        from pycbc.types import FrequencySeries
        from pycbc.waveform.bank import RatioFilterBank
        from pycbc.filter.matched_ratio import (
            coarse_gen_init, coarse_gen_one, coarse_reconstruct)
        d = os.environ.get('MIFIR_DIR',
                           '/hildafs/projects/phy220048p/xhall/scratch/mifir')
        path = os.path.join(d, 'ratio_bank.hdf')
        _bank_or_skip(self, path)
        flow = 45.0
        sample_rate = 2048
        tlen = 32768
        delta_f = sample_rate / float(tlen)
        flen = tlen // 2 + 1
        bank = RatioFilterBank(path, flen, delta_f, np.complex64,
                               low_frequency_cutoff=flow, phase_order='-1',
                               approximant='TaylorF2')
        psd = FrequencySeries(np.ones(flen, dtype=np.float32), delta_f=delta_f)
        # Open a "worker" bank in-process (same call the ProcessPool uses).
        coarse_gen_init(path, flen, delta_f, 'complex64', flow, '-1',
                        'TaylorF2')
        for cidx in [int(c) for c in bank.coarse_indices[:3]]:
            serial = bank.get_coarse_template(cidx)
            fd, attrs = coarse_gen_one(cidx)
            recon = coarse_reconstruct(fd, attrs,
                                       bank.coarse_bank.table[cidx], delta_f)
            self.assertTrue(
                np.array_equal(serial.numpy(), recon.numpy()),
                f"coarse {cidx}: reconstructed samples differ from serial")
            s_serial = float(serial.sigmasq(psd))
            s_recon = float(recon.sigmasq(psd))
            self.assertEqual(
                s_serial, s_recon,
                f"coarse {cidx}: reconstructed sigmasq {s_recon} != serial "
                f"{s_serial}")
            self.assertEqual(recon.f_lower, serial.f_lower)
            self.assertEqual(recon.end_idx, serial.end_idx)


class TestReferenceCutoffNormalization(unittest.TestCase):
    """Suite E: --high-frequency-cutoff consistency of the reference SNR.

    Regression test: compute_reference_snr used the cached *full-band*
    template sigmasq as h_norm while handing matched_filter_core
    high_frequency_cutoff=f_high, so every SNR came out low by
    sqrt(sigmasq_full / sigmasq_band) (~5.5% on the validation bank at
    f_high=256 Hz). The normalization must integrate exactly the band the
    filter integrates.

    Self-contained (no ratio bank): a synthetic f^{-7/6} template on a unit
    PSD, with the data segment equal to the template, has matched-filter
    peak |SNR| == sigma over the filtered band, for ANY cutoff.
    """

    def setUp(self):
        from pycbc.types import FrequencySeries
        self.sample_rate = 2048
        tlen = 8192
        self.delta_t = 1.0 / self.sample_rate
        self.delta_f = self.sample_rate / float(tlen)
        flen = tlen // 2 + 1
        self.flow = 30.0
        f = np.arange(flen) * self.delta_f
        amp = np.zeros(flen)
        band = (f >= self.flow) & (f <= 900.0)
        amp[band] = (f[band] / 100.0) ** (-7.0 / 6.0)
        htilde = FrequencySeries(amp.astype(np.complex64),
                                 delta_f=self.delta_f)
        htilde.f_lower = self.flow  # engine reads this for the low cutoff
        self.htilde = htilde
        # data = the template itself -> peak SNR = sigma of the filtered band
        self.stilde = FrequencySeries(amp.astype(np.complex64),
                                      delta_f=self.delta_f)
        self.psd = FrequencySeries(np.ones(flen, dtype=np.float32),
                                   delta_f=self.delta_f)

    def _engine(self, f_high):
        return RatioMatchedFilterControl(
            snr_threshold=4.0, delta_f=self.delta_f, fir_fft_length=4096,
            batch_size=8, tap_sample_rate=self.sample_rate,
            engine_sample_rate=self.sample_rate,
            high_frequency_cutoff=f_high)

    def test_h_norm_honors_cutoff(self):
        from pycbc.filter.matchedfilter import sigmasq
        f_cut = 128.0
        expected = float(sigmasq(self.htilde, psd=self.psd,
                                 low_frequency_cutoff=self.flow,
                                 high_frequency_cutoff=f_cut))
        full = float(sigmasq(self.htilde, psd=self.psd,
                             low_frequency_cutoff=self.flow))
        # The test is vacuous unless the cutoff removes real in-band power.
        self.assertLess(expected, 0.95 * full)
        eng = self._engine(f_cut)
        h_norm = eng.compute_reference_snr(self.stilde, self.psd, self.htilde)
        self.assertAlmostEqual(
            h_norm / expected, 1.0, places=5,
            msg="h_norm does not integrate [f_lower, f_high]")

    def test_reference_snr_peak_is_band_sigma(self):
        """The engine's ref_snr carries an extra delta_t (and 1/decimate,
        = 1 here) factor; after removing it the peak must equal the band
        sigma. With the old bug the peak is low by sqrt(band/full): 7.0%
        at f_high=128 Hz and 2.4% at 256 Hz for this template -- both far
        above the 0.1% gate."""
        from pycbc.filter.matchedfilter import sigmasq
        for f_cut in (128.0, 256.0):
            eng = self._engine(f_cut)
            eng.compute_reference_snr(self.stilde, self.psd, self.htilde)
            sigma_band = np.sqrt(float(sigmasq(
                self.htilde, psd=self.psd, low_frequency_cutoff=self.flow,
                high_frequency_cutoff=f_cut)))
            peak = np.abs(eng.ref_snr).max() / self.delta_t
            self.assertLess(
                abs(peak / sigma_band - 1.0), 1e-3,
                f"f_high={f_cut}: peak SNR {peak:.3f} != band sigma "
                f"{sigma_band:.3f} (filter/normalization band mismatch)")


class TestTapFidelity(unittest.TestCase):
    """Suite C: stored FIR tap match >= 0.99 across the bank (if present)."""

    def test_tap_match(self):
        import h5py
        d = os.environ.get('MIFIR_DIR',
                           '/hildafs/projects/phy220048p/xhall/scratch/mifir')
        path = os.path.join(d, 'ratio_bank.hdf')
        _bank_or_skip(self, path)
        with h5py.File(path, 'r') as f:
            fg = f['fir_data']
            ck = [k for k in fg.keys() if k.isdigit()]
            matches = np.concatenate([fg[k]['filter_match'][:] for k in ck])
        self.assertGreaterEqual(
            matches.min(), 0.99,
            f"min tap match {matches.min():.4f} < 0.99")


class TestCoherentBatch(unittest.TestCase):
    """Suite G: the batched coherent combine (pycbc.events.coherent_batch) is
    bit-for-bit identical to the per-template path it replaces.

    The driver folds the per-template coherent statistic of a whole tile of K
    fine templates into one vectorised pass over a flat trigger axis. This is a
    throughput change, not a change to the statistic, so for every template the
    batched per-template result must equal the serial cascade
    (get_coinc_indexes -> coincident_snr -> get_projection_matrix ->
    coherent_snr -> null_snr -> network_chisq -> newsnr -> reweight_snr_by_null)
    exactly. Pure host numpy (no scheme dependence); the math is identical on CPU
    and CUDA because the driver pulls the SNR series to the host before this
    step."""

    @staticmethod
    def _serial_one_template(idx, snr_dict, sigma, fp, fc, tdi_win, tdi_slide,
                             wrap, instruments, nifo_sngl_thr, coinc_thr,
                             projection, do_null_cut, null_min, null_grad,
                             null_step, q, n):
        """Reproduce bin/pycbc_multi_inspiral_fir's coherent block for ONE
        template (nifo=2, single slide+position). Returns None or the output
        dict, matching coherent_batch.coherent_tile_segment's per-template
        entry."""
        from pycbc.events import coherent as coh
        from pycbc.events import ranking
        nifo = len(instruments)
        idx_dict = {
            ifo: idx[ifo][np.logical_and(idx[ifo] > tdi_win[ifo],
                                         idx[ifo] < tdi_win[ifo] + wrap[ifo])]
            for ifo in instruments}
        coinc_idx = coh.get_coinc_indexes(idx_dict, tdi_slide, nifo_sngl_thr,
                                          wrap)
        if len(coinc_idx) == 0:
            return None
        rho_coinc, coinc_idx, coinc_triggers = coh.coincident_snr(
            snr_dict, coinc_idx, coinc_thr, tdi_slide)
        null = None
        rho_coh = None
        if len(coinc_idx) != 0 and nifo > 1:
            fpd = {ifo: fp[ifo] for ifo in instruments}
            fcd = {ifo: fc[ifo] for ifo in instruments}
            project = coh.get_projection_matrix(fpd, fcd, sigma,
                                                projection=projection)
            (rho_coh, coinc_idx, coinc_triggers, rho_coinc) = coh.coherent_snr(
                coinc_triggers, coinc_idx, coinc_thr, project, rho_coinc)
            if len(coinc_idx) != 0:
                (null, rho_coh, rho_coinc, coinc_idx,
                 coinc_triggers) = coh.null_snr(
                    rho_coh, rho_coinc, apply_cut=do_null_cut,
                    null_min=null_min, null_grad=null_grad, null_step=null_step,
                    snrv=coinc_triggers, index=coinc_idx)
        if len(coinc_idx) == 0:
            return None
        coinc_idx_det_frame = {
            ifo: (coinc_idx + tdi_slide[ifo]) % wrap[ifo]
            for ifo in instruments}
        coherent_ifo_trigs = {
            ifo: snr_dict[ifo][coinc_idx_det_frame[ifo]] for ifo in instruments}
        if nifo == 1:
            # Mirror process_template's single-detector branch: no coherent
            # projection or null, coherent_snr = |s0|, null_snr left at 0, and
            # reweighted = newsnr(|s0|) (no reweight_snr_by_null).
            num_events = len(coinc_idx)
            rho_sngl = abs(snr_dict[instruments[0]][
                coinc_idx_det_frame[instruments[0]]])
            rho_coh = rho_sngl
            null = np.zeros(num_events, dtype=np.float64)
        else:
            num_events = len(rho_coh)
        chisq = {ifo: np.zeros(num_events, np.float32) for ifo in instruments}
        chisq_dof = {ifo: np.ones(num_events, np.int32) for ifo in instruments}
        network_chisq_dict = coh.network_chisq(chisq, chisq_dof,
                                               coherent_ifo_trigs)
        reweighted_snr = ranking.newsnr(rho_coh, network_chisq_dict, q=q, n=n)
        if nifo > 1:
            reweighted_snr = coh.reweight_snr_by_null(
                reweighted_snr, null, rho_coh, null_min=null_min,
                null_grad=null_grad, null_step=null_step)
        return {
            'coinc_idx': coinc_idx,
            'coinc_idx_det_frame': coinc_idx_det_frame,
            'coherent_ifo_trigs': coherent_ifo_trigs,
            'rho_coh': rho_coh, 'null': null, 'rho_coinc': rho_coinc,
            'reweighted_snr': reweighted_snr,
            'network_chisq': np.real(network_chisq_dict),
            'num_events': num_events}

    # Per-detector test parameters for up to a 3-detector network. The values
    # are arbitrary but fixed so the projection matrices are reproducible.
    _TDI = {'H1': 0, 'L1': 7, 'V1': 13}
    _FP = {'H1': 0.8, 'L1': -0.5, 'V1': 0.4}
    _FC = {'H1': 0.3, 'L1': 0.9, 'V1': -0.6}
    _SIGMASQ = {'H1': 1.7e43, 'L1': 2.1e43, 'V1': 1.3e43}

    def _gen_tile(self, instruments, nifo_sngl_thr, seed):
        """Build a random K-template tile for ``instruments`` and return every
        coherent_tile_segment input, shared by the host-vs-serial and the
        GPU-vs-host parity cases. Seeds network spikes at a shared geocentric
        index in a random detector SUBSET (size 1..nifo) -- so the coincidence
        count threshold (a subset below nifo_sngl_thr is rejected) and the
        coherent/null cuts (a spread of per-detector amplitudes) are all
        exercised -- plus single-detector loud points that never coincide."""
        rng = np.random.RandomState(seed)
        nifo = len(instruments)
        K = 40
        L = 4096
        wrap = {ifo: L for ifo in instruments}
        # Small per-detector time delays (geocentric -> detector frame).
        tdi = {ifo: self._TDI[ifo] for ifo in instruments}
        coinc_thr = 4.0
        sngl_thr = 4.0
        null_min, null_grad, null_step = 5.25, 0.2, 20.0
        q, n = 6.0, 2.0
        # Antenna patterns + per-template sigma (built the same way the driver
        # does so the projection matrices match bit-for-bit).
        fp = {ifo: self._FP[ifo] for ifo in instruments}
        fc = {ifo: self._FC[ifo] for ifo in instruments}
        coarse_sigmasq = {ifo: self._SIGMASQ[ifo] for ifo in instruments}
        sig_rescale = rng.uniform(0.5, 1.5, size=K).astype(np.float64)
        sigma_k = np.empty((K, len(instruments)), dtype=np.float64)
        for a, ifo in enumerate(instruments):
            sigma_k[:, a] = np.sqrt(coarse_sigmasq[ifo] * sig_rescale ** 2)

        idx_tile = {ifo: [] for ifo in instruments}
        snr_full_tile = {ifo: [] for ifo in instruments}
        for k in range(K):
            snr = {ifo: (rng.randn(L) + 1j * rng.randn(L)).astype(np.complex64)
                   * 0.3 for ifo in instruments}
            n_coinc = rng.randint(0, 8)
            gs = rng.choice(np.arange(50, L - 50), size=n_coinc, replace=False)
            for g in gs:
                base = rng.uniform(2.5, 12.0)
                m = rng.randint(1, nifo + 1)
                chosen = rng.choice(instruments, size=m, replace=False)
                for ifo in chosen:
                    df = (int(g) + tdi[ifo]) % L
                    ph = rng.uniform(0, 2 * np.pi)
                    amp = base * rng.uniform(0.7, 1.3)
                    snr[ifo][df] = amp * np.exp(1j * ph)
            for ifo in instruments:
                for _ in range(rng.randint(0, 5)):
                    p = rng.randint(0, L)
                    snr[ifo][p] = rng.uniform(4.5, 9.0) * np.exp(
                        1j * rng.uniform(0, 2 * np.pi))
            for ifo in instruments:
                snr_full_tile[ifo].append(snr[ifo])
                ii = np.flatnonzero(np.abs(snr[ifo]) > sngl_thr).astype(np.int32)
                idx_tile[ifo].append(ii)
        return dict(
            instruments=instruments, nifo=nifo, K=K, L=L, wrap=wrap, tdi=tdi,
            coinc_thr=coinc_thr, nifo_sngl_thr=nifo_sngl_thr, null_min=null_min,
            null_grad=null_grad, null_step=null_step, q=q, n=n, fp=fp, fc=fc,
            sigma_k=sigma_k, idx_tile=idx_tile, snr_full_tile=snr_full_tile)

    def _run_case(self, instruments, nifo_sngl_thr, projection, do_null_cut,
                  seed):
        from pycbc.events import coherent_batch as cb
        d = self._gen_tile(instruments, nifo_sngl_thr, seed)
        K, sigma_k, fp, fc = d['K'], d['sigma_k'], d['fp'], d['fc']
        tdi, wrap, idx_tile = d['tdi'], d['wrap'], d['idx_tile']
        snr_full_tile, coinc_thr = d['snr_full_tile'], d['coinc_thr']
        null_min, null_grad, null_step = (d['null_min'], d['null_grad'],
                                          d['null_step'])
        q, n = d['q'], d['n']

        def get_series(k, ifo):
            return snr_full_tile[ifo][k]

        batched = cb.coherent_tile_segment(
            instruments, idx_tile, get_series, sigma_k, fp, fc,
            tdi, tdi, wrap, nifo_sngl_thr, coinc_thr, projection,
            do_null_cut, null_min, null_grad, null_step, q, n)

        n_with_events = 0
        for k in range(K):
            ref = self._serial_one_template(
                {ifo: idx_tile[ifo][k] for ifo in instruments},
                {ifo: snr_full_tile[ifo][k] for ifo in instruments},
                {ifo: sigma_k[k, a] for a, ifo in enumerate(instruments)},
                fp, fc, tdi, tdi, wrap, instruments, nifo_sngl_thr, coinc_thr,
                projection, do_null_cut, null_min, null_grad, null_step, q, n)
            got = batched[k]
            if ref is None:
                self.assertIsNone(
                    got, f"template {k}: batched has events but serial has none")
                continue
            self.assertIsNotNone(
                got, f"template {k}: serial has events but batched has none")
            n_with_events += 1
            self.assertEqual(ref['num_events'], got['num_events'],
                             f"template {k}: num_events differ")
            # Bit-for-bit equality on every per-trigger array.
            np.testing.assert_array_equal(
                ref['coinc_idx'], got['coinc_idx'], f"template {k}: coinc_idx")
            for key in ('rho_coh', 'null', 'rho_coinc', 'reweighted_snr',
                        'network_chisq'):
                np.testing.assert_array_equal(
                    ref[key], got[key], f"template {k}: {key}")
            for ifo in instruments:
                np.testing.assert_array_equal(
                    ref['coinc_idx_det_frame'][ifo],
                    got['coinc_idx_det_frame'][ifo],
                    f"template {k}: det_frame {ifo}")
                np.testing.assert_array_equal(
                    ref['coherent_ifo_trigs'][ifo],
                    got['coherent_ifo_trigs'][ifo],
                    f"template {k}: ifo_trigs {ifo}")
        # The case must actually exercise surviving triggers, not pass vacuously.
        self.assertGreater(n_with_events, 0,
                           "no template produced a surviving network trigger")
        print(f"  coherent batch parity [{projection}, null_cut={do_null_cut}]: "
              f"{n_with_events}/{K} templates with events, all bit-identical")

    def test_coinc_indexes_2det_matches_cython(self):
        """The vectorised 2-detector coincidence (coherent_batch.
        coinc_indexes_2det) is element-for-element identical to the O(n1*n2)
        Cython reference (coherent.get_coinc_indexes), including order, value and
        per-position multiplicity, across empties, duplicate crossings,
        wraparound and non-zero time delays."""
        from pycbc.events import coherent as coh
        from pycbc.events import coherent_batch as cb
        instruments = ['H1', 'L1']
        rng = np.random.RandomState(0)
        for trial in range(300):
            wrap = {'H1': int(rng.randint(50, 4096)),
                    'L1': int(rng.randint(50, 4096))}
            tdi = {'H1': int(rng.randint(0, 40)),
                   'L1': int(rng.randint(0, 40))}
            n1 = rng.randint(0, 60)
            n2 = rng.randint(0, 60)
            wmax = max(wrap.values())
            # Indices above each detector's time delay (the window guarantees
            # this in the driver); allow duplicates after the modulo by sampling
            # from a small range relative to the wrap.
            a1 = np.sort(rng.randint(max(tdi.values()) + 1, max(tdi.values())
                                     + 1 + wmax, size=n1)).astype(np.int32)
            a2 = np.sort(rng.randint(max(tdi.values()) + 1, max(tdi.values())
                                     + 1 + wmax, size=n2)).astype(np.int32)
            idx_dict = {'H1': a1, 'L1': a2}
            ref = coh.get_coinc_indexes(idx_dict, tdi, 2, wrap)
            got = cb.coinc_indexes_2det(idx_dict, tdi, wrap, instruments)
            np.testing.assert_array_equal(
                np.asarray(ref), np.asarray(got),
                f"trial {trial}: coinc mismatch (n1={n1}, n2={n2}, "
                f"wrap={wrap}, tdi={tdi})")

    def test_coinc_indexes_ndet_matches_serial(self):
        """The faster general N-detector coincidence (coherent_batch.
        coinc_indexes_ndet, a timsort merge of the pre-sorted per-detector runs)
        reproduces coherent.get_coinc_indexes' np.unique path element-for-element,
        for 1-, 2- and 3-detector networks across random templates (empties,
        duplicate crossings, wraparound, non-zero time delays, and a count
        threshold that rejects partial coincidences)."""
        from pycbc.events import coherent as coh
        from pycbc.events import coherent_batch as cb
        rng = np.random.RandomState(0)
        # (instruments, min_nifos): all the cases that take get_coinc_indexes'
        # general path (the 2-det min_nifos==2 case uses coinc_indexes_2det).
        configs = [(['H1'], 1), (['H1', 'L1'], 1),
                   (['H1', 'L1', 'V1'], 2), (['H1', 'L1', 'V1'], 3)]
        for instruments, min_nifos in configs:
            for trial in range(60):
                W = int(rng.randint(50, 4096))
                wrap = {ifo: W for ifo in instruments}
                tdw = {ifo: int(rng.randint(0, 30)) for ifo in instruments}
                # Per-detector sorted, window-filtered indices (as the driver
                # hands them in): inside (tdw, tdw+W), sorted, duplicates allowed.
                idx_dict = {}
                for ifo in instruments:
                    nn = int(rng.randint(0, 60))
                    ii = rng.randint(tdw[ifo] + 1, tdw[ifo] + W,
                                     size=nn).astype(np.int32)
                    idx_dict[ifo] = np.sort(ii)
                ref = coh.get_coinc_indexes(idx_dict, tdw, min_nifos, wrap)
                got = cb.coinc_indexes_ndet(idx_dict, tdw, wrap, min_nifos,
                                            instruments)
                np.testing.assert_array_equal(
                    np.asarray(ref), np.asarray(got),
                    f"{instruments} min{min_nifos} trial{trial}")

    def test_precluster_on_rho_coh_keeps_loudest_per_window(self):
        """precluster_on_rho_coh keeps exactly the loudest-rho_coh trigger per
        cluster window per template (FindChirp), mapping correctly through the
        defensive sort. Concrete two-window case + a per-template-independent
        case."""
        from pycbc.events import coherent_batch as cb
        # One template, two windows: times {0,1,2} (rho 5,9,6) and {100,101}
        # (rho 8,7), window=10 -> keep the loudest of each window: idx 1 and 3.
        tlab = np.array([0, 0, 0, 0, 0], dtype=np.int64)
        times = np.array([0, 1, 2, 100, 101], dtype=np.int64)
        rho = np.array([5., 9., 6., 8., 7.], dtype=np.float64)
        win = np.array([10], dtype=np.int64)
        keep = cb.precluster_on_rho_coh(tlab, times, rho, win, 1)
        np.testing.assert_array_equal(
            keep, np.array([False, True, False, True, False]))
        # Unsorted input (times not ascending) must give the same result via the
        # internal stable sort.
        # perm -> times [100,0,101,2,1], rho [8,5,7,6,9]: window {0,1,2} keeps the
        # rho=9 sample (now index 4), window {100,101} keeps the rho=8 (index 0).
        perm = np.array([3, 0, 4, 2, 1])
        keep_p = cb.precluster_on_rho_coh(tlab, times[perm], rho[perm], win, 1)
        np.testing.assert_array_equal(keep_p, np.array(
            [True, False, False, False, True]))
        # Two templates clustered independently; window 0 keeps everything.
        tlab2 = np.array([0, 0, 1, 1], dtype=np.int64)
        t2 = np.array([0, 1, 0, 1], dtype=np.int64)
        r2 = np.array([5., 9., 8., 7.], dtype=np.float64)
        np.testing.assert_array_equal(
            cb.precluster_on_rho_coh(tlab2, t2, r2, np.array([10, 10]), 2),
            np.array([False, True, True, False]))
        np.testing.assert_array_equal(
            cb.precluster_on_rho_coh(tlab2, t2, r2, np.array([0, 0]), 2),
            np.array([True, True, True, True]))

    def test_precluster_keeps_loudest_and_is_subset(self):
        """End-to-end through coherent_tile_segment: the pre-cluster (ON) survivor
        set is a SUBSET of the no-pre-cluster (OFF) set, and within every template
        the loudest-rho_coh coincident trigger is always kept -- so a clean loud
        signal (a single dominant coherent peak) is never dropped. With a window
        spanning the series the pre-cluster keeps exactly one (the global max
        rho_coh) per template. Covers 2- and 3-detector networks."""
        from pycbc.events import coherent_batch as cb
        reduced_any = False
        for instruments, nifo_sngl in ((['H1', 'L1'], 2),
                                       (['H1', 'L1', 'V1'], 2)):
            for seed in (1, 2, 3, 7, 11):
                d = self._gen_tile(instruments, nifo_sngl, seed)
                K, sigma_k, fp, fc = d['K'], d['sigma_k'], d['fp'], d['fc']
                tdi, wrap, idx_tile = d['tdi'], d['wrap'], d['idx_tile']
                snr_full_tile, coinc_thr = d['snr_full_tile'], d['coinc_thr']
                nm, ng, ns = d['null_min'], d['null_grad'], d['null_step']
                q, n = d['q'], d['n']

                def get_series(k, ifo, _s=snr_full_tile):
                    return _s[ifo][k]

                common = (instruments, idx_tile, get_series, sigma_k, fp, fc,
                          tdi, tdi, wrap, nifo_sngl, coinc_thr, 'standard',
                          True, nm, ng, ns, q, n)
                off = cb.coherent_tile_segment(*common)
                # Window spans the whole series -> one survivor (global max
                # rho_coh) per template.
                big = np.full(K, d['L'], dtype=np.int64)
                on = cb.coherent_tile_segment(*common, precluster_window_k=big)

                for k in range(K):
                    o, nn = off[k], on[k]
                    if o is None:
                        self.assertIsNone(nn)
                        continue
                    self.assertIsNotNone(nn)
                    # Subset: every ON coinc_idx is an OFF coinc_idx.
                    self.assertTrue(set(nn['coinc_idx'].tolist())
                                    .issubset(set(o['coinc_idx'].tolist())))
                    # Loudest-rho_coh OFF trigger is kept by the pre-cluster.
                    imax = int(np.argmax(o['rho_coh']))
                    self.assertIn(int(o['coinc_idx'][imax]),
                                  nn['coinc_idx'].tolist(),
                                  f"{instruments} seed{seed} tmpl{k}: pre-cluster "
                                  f"dropped the loudest-rho_coh trigger")
                    # Window spans the series -> exactly one survivor, the max.
                    self.assertEqual(nn['num_events'], 1)
                    self.assertAlmostEqual(float(nn['rho_coh'][0]),
                                           float(o['rho_coh'][imax]), places=5)
                    if o['num_events'] > 1:
                        reduced_any = True
        self.assertTrue(reduced_any, "pre-cluster never reduced -- vacuous")
        print("  pre-cluster: subset + loudest-rho_coh preserved, "
              "single-window collapses to the global max")

    def test_coherent_batch_matches_serial(self):
        """2-detector standard projection, with and without the null cut, over
        several random seeds -- every template's batched result is bit-identical
        to the serial per-template cascade."""
        for seed in (1, 2, 3, 7, 11):
            self._run_case(['H1', 'L1'], 2, 'standard', True, seed)
            self._run_case(['H1', 'L1'], 2, 'standard', False, seed)

    def test_coherent_batch_matches_serial_circular(self):
        """2-detector left/right circular projections are also bit-identical."""
        for seed in (1, 5, 9):
            self._run_case(['H1', 'L1'], 2, 'left', True, seed)
            self._run_case(['H1', 'L1'], 2, 'right', True, seed)

    def test_coherent_batch_matches_serial_3det(self):
        """3-detector network (H1 L1 V1, min_nifos=2): the coincidence takes
        get_coinc_indexes' general np.unique path and the host coherent math is
        run over a 3-wide projection -- still bit-identical to the per-template
        cascade, with and without the null cut, for standard and circular."""
        for seed in (1, 2, 3, 7, 11):
            self._run_case(['H1', 'L1', 'V1'], 2, 'standard', True, seed)
            self._run_case(['H1', 'L1', 'V1'], 2, 'standard', False, seed)
        for seed in (1, 5, 9):
            self._run_case(['H1', 'L1', 'V1'], 2, 'left', True, seed)
            self._run_case(['H1', 'L1', 'V1'], 2, 'right', True, seed)

    def test_coherent_batch_matches_serial_1det(self):
        """Single-detector degenerate case (min_nifos=1): no coherent projection
        or null; coherent_snr = |s0|, null = 0, reweighted = newsnr(|s0|). The
        batched path must reproduce process_template's nifo==1 branch exactly."""
        for seed in (1, 2, 3, 7, 11):
            self._run_case(['H1'], 1, 'standard', True, seed)
            self._run_case(['H1'], 1, 'standard', False, seed)

    def test_newsnr_precut_bit_identical(self):
        """The rho_coh pre-cut (coherent_tile_segment(newsnr_precut=T)) drops only
        coincident triggers the network --newsnr-threshold cut would discard
        anyway. The reweighted network SNR is
        reweight_snr_by_null(newsnr(rho_coh, ...), ...) <= rho_coh (both steps are
        non-increasing), so every trigger with reweighted_snr > T already has
        rho_coh > T. Hence applying the same reweighted_snr > T cut the driver
        applies, the pre-cut and no-pre-cut survivor sets are bit-for-bit
        identical -- the pre-cut only moves that cut earlier (so the expensive
        auto-chi-square never runs on triggers that can't survive). The cut keys
        on the NETWORK rho_coh, never a single detector's SNR, so a coherent
        trigger built from individually weak single-detector SNRs is kept; this is
        the sensitivity guard. Covers 1-, 2- and 3-detector networks."""
        from pycbc.events import coherent_batch as cb
        T = 6.0
        per_keys = ('coinc_idx', 'rho_coh', 'null', 'rho_coinc',
                    'reweighted_snr', 'network_chisq')

        def final_cut(ev):
            # The driver's pre-write cut: keep reweighted_snr > T (None if empty).
            if ev is None:
                return None
            keep = ev['reweighted_snr'] > T
            if not keep.any():
                return None
            return keep

        removed_total = 0
        kept_total = 0
        for instruments, nifo_sngl in ((['H1', 'L1'], 2),
                                       (['H1', 'L1', 'V1'], 2),
                                       (['H1'], 1)):
            for seed in (1, 2, 3, 7, 11):
                d = self._gen_tile(instruments, nifo_sngl, seed)
                K, sigma_k, fp, fc = d['K'], d['sigma_k'], d['fp'], d['fc']
                tdi, wrap, idx_tile = d['tdi'], d['wrap'], d['idx_tile']
                snr_full_tile, coinc_thr = d['snr_full_tile'], d['coinc_thr']
                null_min, null_grad, null_step = (d['null_min'], d['null_grad'],
                                                  d['null_step'])
                q, n = d['q'], d['n']

                def get_series(k, ifo, _s=snr_full_tile):
                    return _s[ifo][k]

                common = (instruments, idx_tile, get_series, sigma_k, fp, fc,
                          tdi, tdi, wrap, nifo_sngl, coinc_thr, 'standard',
                          True, null_min, null_grad, null_step, q, n)
                off = cb.coherent_tile_segment(*common, newsnr_precut=0.0)
                on = cb.coherent_tile_segment(*common, newsnr_precut=T)

                for k in range(K):
                    o, nn = off[k], on[k]
                    # The pre-cut never adds triggers and only drops rho_coh <= T.
                    if nn is not None:
                        self.assertTrue(
                            (nn['rho_coh'] > T).all(),
                            f"{instruments} seed{seed} tmpl{k}: pre-cut kept "
                            f"a rho_coh <= T trigger")
                        self.assertIsNotNone(
                            o, f"{instruments} seed{seed} tmpl{k}: pre-cut "
                            f"produced events the no-pre-cut path did not")
                    # Apply the driver's reweighted_snr > T cut to both, then the
                    # survivor sets must be bit-for-bit identical.
                    ko = final_cut(o)
                    kn = final_cut(nn)
                    if ko is None:
                        self.assertIsNone(
                            kn, f"{instruments} seed{seed} tmpl{k}: pre-cut has "
                            f"final survivors but no-pre-cut has none")
                        continue
                    self.assertIsNotNone(
                        kn, f"{instruments} seed{seed} tmpl{k}: no-pre-cut has "
                        f"final survivors but pre-cut has none")
                    for key in per_keys:
                        np.testing.assert_array_equal(
                            o[key][ko], nn[key][kn],
                            f"{instruments} seed{seed} tmpl{k}: {key}")
                    kept_total += int(ko.sum())
                    # Count triggers the pre-cut removed before the final cut.
                    n_off = 0 if o is None else len(o['rho_coh'])
                    n_on = 0 if nn is None else len(nn['rho_coh'])
                    removed_total += n_off - n_on

        # Not vacuous: the pre-cut must actually have removed sub-threshold
        # triggers AND real survivors must remain.
        self.assertGreater(kept_total, 0, "no final survivors in any case")
        self.assertGreater(removed_total, 0,
                           "pre-cut removed nothing -- test is vacuous")
        print(f"  newsnr pre-cut: kept {kept_total} final survivors, pre-cut "
              f"dropped {removed_total} sub-threshold triggers, all identical")

    def test_accumulate_and_cluster_carries_chisq(self):
        """accumulate_and_cluster must carry the optional per-detector chisq /
        chisq_dof through clustering, aligned with the surviving events, so the
        FIR driver's stored per-detector chi-square column matches the clustered
        trigger set. No ratio bank needed (pure clustering logic)."""
        from pycbc.events import coherent_batch as cb
        instruments = ['H1', 'L1']

        def mkseg(net_time, rew, chisq_h, chisq_l):
            n = len(net_time)
            return {
                'net_time': np.array(net_time, dtype=np.int64),
                'rew': np.array(rew, dtype=np.float32),
                'rho_coh': np.array(rew, dtype=np.float64),
                'null': np.zeros(n),
                'net_chisq': np.zeros(n),
                'ifo_time': {ifo: np.array(net_time, dtype=np.int64)
                             for ifo in instruments},
                'ifo_snr': {ifo: np.arange(n, dtype=np.complex64)
                            for ifo in instruments},
                'chisq': {'H1': np.array(chisq_h, dtype=np.float32),
                          'L1': np.array(chisq_l, dtype=np.float32)},
                'chisq_dof': {ifo: np.full(n, 30, dtype=np.int32)
                              for ifo in instruments},
            }

        # Two events 5 samples apart, window 50: the louder (rew=9) survives and
        # must carry ITS chi-square (2.0 / 4.0), not the quieter event's.
        seg = mkseg([100, 105], [5.0, 9.0], [1.0, 2.0], [3.0, 4.0])
        cum = cb.accumulate_and_cluster(None, seg, 50, instruments)
        self.assertEqual(len(cum['net_time']), 1)
        self.assertEqual(int(cum['net_time'][0]), 105)
        self.assertAlmostEqual(float(cum['chisq']['H1'][0]), 2.0)
        self.assertAlmostEqual(float(cum['chisq']['L1'][0]), 4.0)
        self.assertEqual(int(cum['chisq_dof']['H1'][0]), 30)

        # No clustering (window 0): chi-square is concatenated in event order
        # across the two accumulated segments.
        seg2 = mkseg([200, 260], [4.0, 4.0], [7.0, 8.0], [9.0, 10.0])
        cum0 = cb.accumulate_and_cluster(None, seg, 0, instruments)
        cum0 = cb.accumulate_and_cluster(cum0, seg2, 0, instruments)
        self.assertEqual(len(cum0['net_time']), 4)
        np.testing.assert_array_equal(cum0['chisq']['H1'],
                                      np.array([1.0, 2.0, 7.0, 8.0],
                                               dtype=np.float32))

        # Backward compatible: segments without chisq still cluster (the key is
        # simply absent from the result).
        plain = {k: v for k, v in seg.items()
                 if k not in ('chisq', 'chisq_dof')}
        cum_plain = cb.accumulate_and_cluster(None, plain, 50, instruments)
        self.assertNotIn('chisq', cum_plain)
        self.assertEqual(len(cum_plain['net_time']), 1)

    def _run_gpu_vs_host_case(self, instruments, nifo_sngl_thr, seed):
        """Run the SAME random tile through the GPU coherent-math kernel
        (device_pools set) and the detector-general host math (device_pools=None)
        and require agreement to ~1e-4 (float32 GPU vs float64 host).

        coinc_threshold=0 with the null cut OFF means there are NO cuts, so the
        host and GPU survivor sets are IDENTICAL (every coincident trigger) -- the
        comparison then isolates the kernel arithmetic from float32-vs-float64
        cut-boundary ties (which are exercised separately by the real-data A/B and
        the nifo-agnostic 2-det mask). The device pools use the driver's K*L
        contiguous layout (gather index tlab*L + det_frame)."""
        from pycbc.events import coherent_batch as cb
        from pycbc.types import Array
        d = self._gen_tile(instruments, nifo_sngl_thr, seed)
        K, L, sigma_k, fp, fc = d['K'], d['L'], d['sigma_k'], d['fp'], d['fc']
        tdi, wrap, idx_tile = d['tdi'], d['wrap'], d['idx_tile']
        snr_full_tile = d['snr_full_tile']
        nm, ngr, ns = d['null_min'], d['null_grad'], d['null_step']
        q, n = d['q'], d['n']
        cth, do_cut = 0.0, False

        def get_series(k, ifo):
            return snr_full_tile[ifo][k]

        host = cb.coherent_tile_segment(
            instruments, idx_tile, get_series, sigma_k, fp, fc, tdi, tdi, wrap,
            nifo_sngl_thr, cth, 'standard', do_cut, nm, ngr, ns, q, n)
        with _context:
            # Device SNR pools: each detector's K series concatenated into one
            # K*L contiguous buffer (the driver's out_pool layout).
            pools = {ifo: Array(np.concatenate(
                        [snr_full_tile[ifo][k] for k in range(K)]
                     ).astype(np.complex64)).data for ifo in instruments}
            gpu = cb.coherent_tile_segment(
                instruments, idx_tile, get_series, sigma_k, fp, fc, tdi, tdi,
                wrap, nifo_sngl_thr, cth, 'standard', do_cut, nm, ngr, ns, q, n,
                device_pools=pools, pool_len=L)

        n_with = 0
        for k in range(K):
            h, g = host[k], gpu[k]
            if h is None:
                self.assertIsNone(g, f"template {k}: GPU events but host none")
                continue
            self.assertIsNotNone(g, f"template {k}: host events but GPU none")
            self.assertEqual(h['num_events'], g['num_events'],
                             f"template {k}: count (no cuts -> must match)")
            np.testing.assert_array_equal(h['coinc_idx'], g['coinc_idx'],
                                          f"template {k}: coinc_idx")
            for key in ('rho_coinc', 'rho_coh', 'null', 'reweighted_snr'):
                np.testing.assert_allclose(
                    g[key], h[key], rtol=2e-4, atol=2e-4,
                    err_msg=f"template {k}: {key} GPU-vs-host")
            for ifo in instruments:
                # The gathered per-detector SNRs are the same float32 values at
                # the same indices on both paths -- agree to round-off.
                np.testing.assert_allclose(
                    g['coherent_ifo_trigs'][ifo], h['coherent_ifo_trigs'][ifo],
                    rtol=1e-5, atol=1e-5,
                    err_msg=f"template {k}: ifo_trigs {ifo}")
            n_with += 1
        self.assertGreater(n_with, 0, "no template produced a network trigger")
        print(f"  3-det GPU-vs-host kernel parity [seed={seed}]: {n_with} "
              "templates agree to ~1e-4")

    def test_coherent_batch_3det_gpu_matches_host(self):
        """The 3-detector GPU coherent-math kernel (coh_gather_bilinear_3det)
        agrees with the detector-general host coherent math to ~1e-4 (float32 vs
        float64). CUDA-only -- on CPU there is no device path to compare."""
        if _scheme != 'cuda':
            self.skipTest("GPU coherent-math kernel only runs under --scheme cuda")
        for seed in (1, 2, 3, 7, 11):
            self._run_gpu_vs_host_case(['H1', 'L1', 'V1'], 2, seed)

    def _make_autocorr(self, K, Lhalf, seed):
        """A valid per-template autocorrelation window (K, 2*Lhalf+1) complex64:
        lag 0 == 1, off-centre |h| < 1 (so chisq_norm = 1 - |h|^2 > 0)."""
        rng = np.random.RandomState(seed + 99)
        w = 2 * Lhalf + 1
        mag = rng.uniform(0.0, 0.55, size=(K, w)).astype(np.float32)
        ph = rng.uniform(0, 2 * np.pi, size=(K, w)).astype(np.float32)
        ac = (mag * np.exp(1j * ph)).astype(np.complex64)
        ac[:, Lhalf] = 1.0 + 0j
        return ac

    def test_auto_chisq_gpu_matches_host(self):
        """The fused on-device auto-chi-square kernel (auto_chisq_gpu /
        auto_chisq_tile_kernel) agrees with the legacy gather-to-host + numpy path
        (auto_chisq_from_windows) to ~1e-4. Both run on the SAME GPU coherent path
        (identical float32 trigger set + identical device SNR pool), so this
        isolates the kernel's per-lag chi-square arithmetic from everything else;
        toggled by MIFIR_AUTOCHISQ_GPU. CUDA-only. Covers 2- and 3-detector."""
        if _scheme != 'cuda':
            self.skipTest("GPU auto-chi-square kernel only runs under --scheme cuda")
        import os
        from pycbc.events import coherent_batch as cb
        from pycbc.types import Array
        Lhalf = 32
        auto_base = dict(stride=2, num_points=10, oneside=None,
                         twophase=True, maxvalued=False)
        prev = os.environ.get("MIFIR_AUTOCHISQ_GPU")
        n_checked = 0
        try:
            for instruments, nsngl in ((['H1', 'L1'], 2),
                                       (['H1', 'L1', 'V1'], 2)):
                for seed in (1, 2, 3):
                    d = self._gen_tile(instruments, nsngl, seed)
                    K, L, sigma_k = d['K'], d['L'], d['sigma_k']
                    fp, fc, tdi, wrap = d['fp'], d['fc'], d['tdi'], d['wrap']
                    idx_tile, snr_full_tile = d['idx_tile'], d['snr_full_tile']
                    nm, ngr, ns = d['null_min'], d['null_grad'], d['null_step']
                    q, n = d['q'], d['n']
                    auto_cfg = dict(autocorr=self._make_autocorr(K, Lhalf, seed),
                                    **auto_base)

                    def get_series(k, ifo, _s=snr_full_tile):
                        return _s[ifo][k]

                    args = (instruments, idx_tile, get_series, sigma_k, fp, fc,
                            tdi, tdi, wrap, nsngl, 0.0, 'standard', False,
                            nm, ngr, ns, q, n)
                    with _context:
                        pools = {ifo: Array(np.concatenate(
                                    [snr_full_tile[ifo][k] for k in range(K)]
                                 ).astype(np.complex64)).data
                                 for ifo in instruments}
                        os.environ["MIFIR_AUTOCHISQ_GPU"] = "1"
                        gpu = cb.coherent_tile_segment(
                            *args, device_pools=pools, pool_len=L,
                            auto_chisq_cfg=auto_cfg)
                        os.environ["MIFIR_AUTOCHISQ_GPU"] = "0"
                        leg = cb.coherent_tile_segment(
                            *args, device_pools=pools, pool_len=L,
                            auto_chisq_cfg=auto_cfg)
                    for k in range(K):
                        g, h = gpu[k], leg[k]
                        if h is None:
                            self.assertIsNone(g)
                            continue
                        self.assertIsNotNone(g)
                        self.assertIn('auto_chisq', g)
                        for ifo in instruments:
                            np.testing.assert_allclose(
                                g['auto_chisq'][ifo], h['auto_chisq'][ifo],
                                rtol=1e-4, atol=1e-4,
                                err_msg=f"{instruments} seed{seed} tmpl{k} "
                                        f"auto_chisq {ifo} GPU vs host")
                            self.assertTrue(
                                np.all(g['auto_chisq_dof'][ifo]
                                       == h['auto_chisq_dof'][ifo]),
                                f"{instruments} tmpl{k} dof {ifo}")
                        n_checked += 1
        finally:
            if prev is None:
                os.environ.pop("MIFIR_AUTOCHISQ_GPU", None)
            else:
                os.environ["MIFIR_AUTOCHISQ_GPU"] = prev
        self.assertGreater(n_checked, 0, "no template exercised the auto-chi-square")
        print(f"  GPU auto-chi-square kernel parity: {n_checked} template-cases "
              "agree with the host path to ~1e-4")


if __name__ == '__main__':
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    suite.addTest(loader.loadTestsFromTestCase(TestRatioEngineSNRSeries))
    suite.addTest(loader.loadTestsFromTestCase(TestEvenTapCentering))
    suite.addTest(loader.loadTestsFromTestCase(TestFIRvsBruteMatchedFilter))
    suite.addTest(loader.loadTestsFromTestCase(TestParallelCoarseGen))
    suite.addTest(loader.loadTestsFromTestCase(TestReferenceCutoffNormalization))
    suite.addTest(loader.loadTestsFromTestCase(TestTapFidelity))
    suite.addTest(loader.loadTestsFromTestCase(TestCoherentBatch))
    results = unittest.TextTestRunner(verbosity=2).run(suite)
    simple_exit(results)
