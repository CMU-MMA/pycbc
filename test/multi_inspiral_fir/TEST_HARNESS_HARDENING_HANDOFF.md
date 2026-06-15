## 1. HARD CONSTRAINTS (read first — violating these is the #1 mistake)

1. **NEVER run more than a few SECONDS of CPU compute on the login node.** It's a
   shared HPC head node. Submit Slurm jobs to **RM** or **HENON** (CPU) /
   **TWIG-GPU** / **HENON-GPU** / **RITA-GPU** (GPU), account `phy220048p`.
   Quick things OK inline: imports, `h5py` header reads, `<~few-second` unit
   checks. Bank builds, brute/FIR runs, anything multiprocess+BLAS → Slurm.
2. **NEVER modify the shared env** `/hildafs/projects/phy220048p/share/envs/ssm_pipeline`.
3. **NEVER use `pip`.** If a package seems missing, stop and ask the human.
4. **Out of scope to modify**: the original `bin/pycbc_multi_inspiral`,
   `SPAtmplt`. (You MAY read them as the ground-truth reference.)
5. In multiprocess jobs always `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
   (BLAS oversubscription otherwise — it bit us hard).

## 2. Environment (copy exactly)

```bash
export MAMBA_ROOT_PREFIX=/hildafs/projects/phy220048p/share/micromamba
eval "$(/hildafs/projects/phy220048p/share/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /hildafs/projects/phy220048p/share/envs/ssm_pipeline
export PYTHONPATH=/hildafs/home/xhall/GitHub/pycbc:${PYTHONPATH:-}
module load cuda/12.4.0                                    # GPU jobs only
export PYCUDA_DEFAULT_NVCC_FLAGS="-ccbin /usr/bin/gcc"     # GPU jobs only
```
Verify overlay: `python3 -c "import pycbc.filter.matched_ratio as m; print(m.__file__)"`
must resolve under the checkout. **Env facts that surprised us**: this env has
**no `mkl_fft` and no `cupy`**; GPU = **PyCUDA + scikit-cuda** (the `cuda`
scheme), NOT cupy. (A separate `/opt/packages/anaconda3` python has mkl_fft but
is broken/no-GPU — do not use it.)

We are working on the `fir-batch` branch. Working dir / checkout:
`/hildafs/home/xhall/GitHub/pycbc` (this is a symlink to
`/hildafs/projects/phy220048p/xhall/GitHub/pycbc`; same files). Changes are
**uncommitted** in the working tree — do not commit/push without the human's OK.


# Test Harness Hardening Handoff

Purpose: close the false-green paths found in the FIR multi-inspiral test audit.
This is harness and test-contract work only. It should not change the FIR search
math or the coherent statistic.

## Priority Summary

1. Make every Slurm/unit harness return nonzero when any required step fails.
2. Prevent stale HDF5 artifacts from being compared after setup/run failures.
3. Make debug environment knobs impossible to leak into correctness gates.
4. Make ratio-bank-dependent unit tests explicit instead of silently skipped.
5. Add strict comparator modes for weak/background fidelity and throughput.
6. Add direct unit assertions for contracts the driver relies on.

## P0: Fix Always-Success And Stale-Artifact Harnesses

### `run_gpu_tests.sbatch`

Current risk: this script has `set -uo pipefail`, runs two Python test commands,
then ends with a successful `echo`. A failed CPU or CUDA unit test can therefore
leave Slurm with `COMPLETED 0:0`.

Fix:

```bash
set -euo pipefail
...
python3 test/test_multi_inspiral_fir.py --scheme cpu
python3 test/test_multi_inspiral_fir.py --scheme cuda
```

or use the shared `rc` pattern below if the script should continue after the
first failure.

### Common `rc` Pattern For Multi-Gate Scripts

Some scripts intentionally avoid `set -e` so that later gates still print. That
is fine, but every required setup and run step must be guarded, and `rc` must be
initialized before the first required step.

Recommended shell pattern:

```bash
set -uo pipefail
rc=0

mark_fail() {
  echo "ERROR: $*"
  rc=1
}

require_file() {
  [ -s "$1" ] || { mark_fail "missing or empty required file: $1"; return 1; }
}

run_required() {
  "$@" || { mark_fail "command failed: $*"; return 1; }
}
```

Apply this to setup commands too:

```bash
run_required python3 ${REPO}/bin/pycbc_create_injections \
    --config-files ${HERE}/injection.ini --ninjections 1 --seed 1234 \
    --output-file ${D}/injection.hdf --force
require_file "${D}/injection.hdf"
```

Target scripts:

- `run_validation.sbatch`: ratio-bank build and injection creation happen before
  `rc=0`; both need guarding.
- `run_validation_gpu.sbatch`: injection creation is unguarded before `rc=0`.
- `run_psd_variation.sbatch`, `run_projections.sbatch`,
  `run_single_ifo.sbatch`, `run_three_ifo.sbatch`,
  `run_slides_skygrid*.sbatch`: injection and/or sky-grid creation is unguarded.
- `run_throughput.sbatch`: bank creation and injection creation are unguarded.

### Artifact Hygiene

Current risk: most scripts write fixed names such as `brute_triggers.hdf` and
`fir_triggers.hdf` in persistent scratch directories. If a run fails before
writing, the comparator can read old files.

Fix one of these ways:

- Prefer per-job output directories:

```bash
RUN_ID=${SLURM_JOB_ID:-manual_$(date +%s)}
D=${MIFIR_RUN_DIR:-${BASE}/runs/${RUN_ID}}
mkdir -p "$D"
```

- Or delete expected outputs before each run and assert new outputs exist:

```bash
STAMP=${D}/.started_${SLURM_JOB_ID:-manual}
touch "$STAMP"
rm -f "${D}/brute_triggers.hdf" "${D}/fir_triggers.hdf"

require_new_output() {
  [ -s "$1" ] && [ "$1" -nt "$STAMP" ] \
    || { mark_fail "output was not produced by this run: $1"; return 1; }
}
```

Use `require_new_output` before every comparator call.

## P1: Scrub Debug Environment From Correctness Gates

Current risk: the driver honors debug/performance knobs:

- `MIFIR_FORCE_HOST=1` makes a CUDA invocation use the legacy host path.
- `MIFIR_MAX_COARSE=N` processes only the first `N` coarse groups.
- `MIFIR_THR_SCAN=0` changes the threshold implementation.

These are useful for A/B work, but correctness gates should either unset them or
fail loudly if they are present.

Recommended in correctness scripts:

```bash
for v in MIFIR_FORCE_HOST MIFIR_MAX_COARSE; do
  if [ -n "${!v:-}" ]; then
    echo "ERROR: $v is set in a correctness gate"
    exit 2
  fi
done
export MIFIR_THR_SCAN=${MIFIR_THR_SCAN:-1}
```

Also assert that CUDA gates actually used the intended path:

- Log must contain `FIR batch tile K=`.
- Log must not contain `MIFIR_FORCE_HOST set`.
- For full-bank correctness runs, log must not contain `MIFIR_MAX_COARSE=`.

## P1: Make Ratio-Bank Unit Coverage Explicit

Current risk: `test/test_multi_inspiral_fir.py` uses a fixed scratch default for
`ratio_bank.hdf` and silently skips several important checks if it is absent.
On this cluster that default path usually exists; in a clean checkout it may not.
Both situations are non-hermetic.

Fix options:

1. Build a tiny deterministic ratio-bank fixture in a temporary directory for
   the relevant unit tests.
2. Split the suite into hermetic unit tests and integration tests. The
   integration suite should fail if `MIFIR_DIR/ratio_bank.hdf` is missing.
3. Add an explicit mode:

```python
require_bank = os.environ.get("MIFIR_REQUIRE_BANK") == "1"
if not os.path.exists(path):
    if require_bank:
        self.fail(f"required ratio bank missing: {path}")
    self.skipTest(f"no ratio bank at {path}")
```

Recommended: use option 2 or 3 immediately, then add a generated fixture later.

## P1: Strengthen Comparator Semantics

Current behavior is good for "did the loud injection survive?" It is not a full
trigger-population fidelity gate. For example, weak/background triggers can have
large ratio deviations while the gate still passes because only loud/strong
triggers are enforced.

Keep the current detection gate, but add an opt-in strict mode:

```text
--max-all-ratio-deviation FLOAT
--max-weak-missed INT
--max-weak-extra INT
--require-match-fraction FLOAT
```

Suggested strict checks:

- If `--max-all-ratio-deviation` is set, fail when any matched trigger exceeds
  it, not only strong triggers.
- If `--require-match-fraction` is set, fail when too few triggers match by
  `template_hash + time`.
- Keep `--report-snr`/strong-trigger gates as the default for science-signal
  recovery.

For slide/sky tests, use metadata-aware matching on the non-degenerate wide grid
as a real gate. The near-degenerate grid can remain report-only, but the log
should say `REPORT ONLY` instead of printing a bare `FAIL` that Slurm ignores.

## P1: Make Throughput A Real Gate

Current risk: `run_throughput_nsbh.sbatch` exits with the PyCBC process status
and prints wall/profile/GPU metrics, but no performance regression can fail the
job.

Add hardware-aware thresholds via env defaults:

```bash
MAX_TOTAL_WALL=${MIFIR_MAX_TOTAL_WALL:-600}
MAX_FILTER_WALL=${MIFIR_MAX_FILTER_WALL:-260}
MIN_MEM_UTIL=${MIFIR_MIN_MEM_UTIL:-20}
MIN_POWER_MAX=${MIFIR_MIN_POWER_MAX:-150}
```

After the run, parse the profile and `nvidia-smi` summary. Fail if:

- total wall exceeds `MAX_TOTAL_WALL`;
- filtering/profile sum exceeds `MAX_FILTER_WALL`;
- mean memory bandwidth utilization is below `MIN_MEM_UTIL`;
- max power is below `MIN_POWER_MAX` on A100-class GPUs.

Keep thresholds loose and document the GPU model in the log. For portable
clusters, make performance gates opt-in with `MIFIR_ENFORCE_THROUGHPUT=1`.

## P2: Add Direct Unit Assertions For Driver Contracts

### `threshold_only` Sorted Locations

The batched driver buckets flat threshold crossings with `np.searchsorted`, which
requires locations sorted by flat index. The current threshold unit tests sort
both outputs before comparing, so they do not directly enforce this contract.

Add:

```python
self.assertTrue(numpy.all(numpy.asarray(locs[:-1]) <= numpy.asarray(locs[1:])))
```

Also add a small multi-row synthetic case mirroring the driver:

```python
L = 8
K = 3
flat = numpy.zeros(K * L, dtype=numpy.complex64)
flat[[1, 7, 8, 13, 20]] = 5
# threshold, then assert row = loc // L and col = loc % L bucket correctly.
```

### CUDA/Batched Path Smoke Assertion

For the end-to-end CUDA gate, add a lightweight post-run log assertion:

```bash
grep -q "FIR batch tile K=" "$LOG" || mark_fail "CUDA batched path not used"
```

If the job log cannot be grepped from inside the script, print a sentinel from
the driver when the batched path is entered and validate it in a wrapper.

## P2: Documentation Cleanup

`RESULTS.md` has historical caveats that now conflict with later round-3
validation notes. Update it so readers can tell which statements are current and
which are historical. In particular:

- The older "single sky / no slides / no multi-rate / no even taps" caveat should
  be moved under "Historical baseline" or replaced with the current coverage.
- The near-degenerate slide/sky metadata failure should be explicitly labeled as
  report-only, with the wide-grid job as the gated metadata result.

## Acceptance Checklist

Before considering this hardening complete:

1. Intentionally break one assertion in `test/test_multi_inspiral_fir.py`; confirm
   `run_gpu_tests.sbatch` exits nonzero.
2. Temporarily point `injection.ini` to a missing file; confirm every affected
   gate exits nonzero and does not compare stale HDF5 files.
3. Run a correctness gate with `MIFIR_FORCE_HOST=1`; confirm the script refuses
   to start or exits nonzero.
4. Run a correctness gate with `MIFIR_MAX_COARSE=1`; confirm it refuses to start
   or exits nonzero.
5. Move the scratch ratio bank aside and run the integration unit mode with
   `MIFIR_REQUIRE_BANK=1`; confirm it fails instead of skipping.
6. Add a synthetic comparator fixture with weak trigger mismatch; confirm strict
   mode fails while the default detection mode can still pass.
7. Run throughput with `MIFIR_FORCE_HOST=1` or a deliberately tiny tile; confirm
   throughput enforcement catches the regression when enabled.

## Suggested Work Order

1. Patch shell harness failure handling and artifact hygiene first. This closes
   the highest-risk false-green path.
2. Add env scrubbing and ratio-bank explicitness. This makes future runs
   interpretable.
3. Add comparator strict mode, threshold sorted assertions, and throughput
   enforcement. These sharpen coverage without changing default science gates.

