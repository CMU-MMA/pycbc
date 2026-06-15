# Shared fail-loud / artifact-hygiene helpers for the multi_inspiral_fir Slurm
# harnesses. Source this AFTER the micromamba env is activated and after REPO/HERE
# are defined:
#
#     source "${HERE}/_harness_lib.sh"
#
# The sourcing script is expected to have `set -uo pipefail` (NOT `set -e`): a
# required step that fails records the failure and continues, so every gate still
# prints, but the script ends with `exit $rc` so Slurm reports FAILED rather than
# the old false-green `COMPLETED 0:0`.
#
# Provides:
#   rc                     verdict accumulator (0 = all good), set to 0 here so it
#                          precedes any setup step.
#   mark_fail MSG          print an error and set rc=1.
#   run_required CMD...    run a required simple command; mark_fail on nonzero and
#                          return its status (so callers can skip dependents).
#   require_file PATH      mark_fail unless PATH exists and is non-empty.
#   new_run_stamp DIR F... stamp this run and rm the named expected outputs (kills
#                          stale-artifact reads).
#   require_new_output P   mark_fail unless P was (re)written by THIS run.
#   assert_correctness_env refuse (exit 2) if a result-changing debug knob is set;
#                          default MIFIR_THR_SCAN=1.
#   assert_log_contains  L NEEDLE [MSG]   mark_fail unless captured log L has NEEDLE.
#   assert_log_absent    L NEEDLE [MSG]   mark_fail if captured log L has NEEDLE.

# Verdict accumulator. Initialized before any setup runs so early-step failures
# are captured.
rc=0

mark_fail() {
    echo "ERROR: $*"
    rc=1
}

# Run a required simple command. With `set -uo pipefail` (no `set -e`) a nonzero
# command does not abort the script, so we record the failure and propagate the
# status for callers that want to skip now-pointless dependent steps.
run_required() {
    "$@"
    local st=$?
    if [ "${st}" -ne 0 ]; then
        mark_fail "command failed (exit ${st}): $*"
    fi
    return "${st}"
}

# Fail unless $1 exists and is non-empty.
require_file() {
    if [ -s "$1" ]; then
        return 0
    fi
    mark_fail "missing or empty required file: $1"
    return 1
}

# Record the start of this run and delete the expected output files, so a crash
# before (re)writing them cannot leave a previous run's artifact for the
# comparator to read. Usage: new_run_stamp "$D" out1.hdf out2.hdf ...
STAMP=""
new_run_stamp() {
    local dir="$1"; shift
    STAMP="${dir}/.started_${SLURM_JOB_ID:-manual}"
    touch "${STAMP}"
    local f
    for f in "$@"; do
        rm -f "${f}"
    done
}

# Fail unless $1 was produced by THIS run: it must exist, be non-empty, and be
# strictly newer than the run stamp. Guards every comparator call against stale
# HDF5 from a previous (possibly failed) run.
require_new_output() {
    if [ -z "${STAMP}" ]; then
        mark_fail "require_new_output called before new_run_stamp: $1"
        return 1
    fi
    if [ -s "$1" ] && [ "$1" -nt "${STAMP}" ]; then
        return 0
    fi
    mark_fail "output was not produced by this run: $1"
    return 1
}

# A correctness gate must not silently honor performance/debug knobs. Refuse to
# run (hard exit 2) if any knob that changes the computed result or the coverage
# is present in the environment.
assert_correctness_env() {
    local v
    for v in MIFIR_FORCE_HOST MIFIR_MAX_COARSE; do
        if [ -n "${!v:-}" ]; then
            echo "ERROR: ${v} is set in a correctness gate (refusing to run)"
            exit 2
        fi
    done
    # Pin the threshold implementation to the production (scan) path unless the
    # caller deliberately overrode it.
    export MIFIR_THR_SCAN="${MIFIR_THR_SCAN:-1}"
}

# Assert a captured pycbc run log contains a sentinel string (e.g. the batched
# GPU path's "FIR batch tile" line). Usage:
#   assert_log_contains "$log" "needle" "human-readable failure message"
assert_log_contains() {
    local log="$1" needle="$2" msg="${3:-}"
    if [ ! -s "${log}" ]; then
        mark_fail "log missing/empty for assertion '${needle}': ${log}"
        return 1
    fi
    if grep -q -- "${needle}" "${log}"; then
        return 0
    fi
    mark_fail "${msg:-log does not contain '${needle}'} (${log})"
    return 1
}

# Assert a captured pycbc run log does NOT contain a sentinel (e.g. the
# "MIFIR_FORCE_HOST set" warning, which must never appear in a correctness gate).
assert_log_absent() {
    local log="$1" needle="$2" msg="${3:-}"
    if [ -s "${log}" ] && grep -q -- "${needle}" "${log}"; then
        mark_fail "${msg:-log unexpectedly contains '${needle}'} (${log})"
        return 1
    fi
    return 0
}
