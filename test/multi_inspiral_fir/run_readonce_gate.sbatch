#!/bin/bash
# Correctness gates for the READ-ONCE change in pycbc_multi_inspiral_fir
# (read/condition the segment data once, then loop the ratio-bank shards in ONE
# process instead of one process per shard). This is a data-reuse + scheduling
# change, so the per-shard trigger sets must not move.
#
#   Gate A  unit parity : test/test_threshold.py (cuda) and
#                         test/test_multi_inspiral_fir.py (cpu + cuda) -- also
#                         covers the coarse_gen_one bank-reopen change.
#   Gate B  identical   : the SAME loud injection filtered three ways on CUDA:
#                           (1) single shard  : --bank-file  ratio_bank.hdf
#                           (2) multi shard 0 : --bank-files ratio_bank.hdf ...
#                           (3) multi shard 1 : ... ratio_bank_b.hdf  (a copy)
#                         The multi run reads/conditions the data once and loops
#                         the two shards in-process, with a fresh
#                         EventManagerCoherent per shard and the coarse-gen pool
#                         re-opening the bank per shard. Every stored trigger
#                         must be BIT-IDENTICAL across the three outputs
#                         (compare_triggers_identical.py, perf metadata aside),
#                         and there must be real triggers (--require-nonempty),
#                         so the loop + buffer reuse + per-shard manager + bank
#                         reopen provably do not perturb the result.
#
# Submit: sbatch test/multi_inspiral_fir/run_readonce_gate.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J mifir_readonce_gate
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/readonce_gate_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/readonce_gate_%j.log

set -uo pipefail
module load cuda/12.4.0

export MAMBA_ROOT_PREFIX=/hildafs/projects/phy220048p/share/micromamba
set +u
eval "$(/hildafs/projects/phy220048p/share/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /hildafs/projects/phy220048p/share/envs/ssm_pipeline
set -u
export PYTHONPATH=/hildafs/home/xhall/GitHub/pycbc:${PYTHONPATH:-}
export PYCUDA_DEFAULT_NVCC_FLAGS="-ccbin /usr/bin/gcc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO=/hildafs/home/xhall/GitHub/pycbc
HERE=${REPO}/test/multi_inspiral_fir
D=${MIFIR_DIR:-/hildafs/projects/phy220048p/xhall/scratch/mifir}
mkdir -p "$D"
# Per-job work dir for this gate's own artifacts (injection, the bank copy and
# the three trigger files), so it never collides on the shared scratch/mifir/
# injection.hdf with a concurrently-running gate (e.g. run_gate_ab.sbatch). The
# read-only ratio_bank.hdf is still read from the shared $D.
WD=${D}/readonce_gate_${SLURM_JOB_ID:-manual}
mkdir -p "$WD"
cd ${REPO}
source "${HERE}/_harness_lib.sh"
assert_correctness_env

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true

echo ">> [$(date +%T)] Gate A: threshold_cuda unit test"
python3 test/test_threshold.py -s cuda || mark_fail "threshold cuda unit test"
echo ">> [$(date +%T)] Gate A: mifir unit tests (cpu)"
python3 test/test_multi_inspiral_fir.py --scheme cpu || mark_fail "Gate A (cpu)"
echo ">> [$(date +%T)] Gate A: mifir unit tests (cuda, incl. batched-vs-single)"
python3 test/test_multi_inspiral_fir.py --scheme cuda || mark_fail "Gate A (cuda)"

# ---- Gate B: identical triggers (read-once vs per-shard) ----
[ -f "${D}/ratio_bank.hdf" ] || { echo "ERROR: build ratio_bank.hdf first (run_validation.sbatch)"; exit 1; }
# Second shard = a byte copy of the bank, so the multi-shard run sees a DIFFERENT
# bank file for shard 1 and must re-open it in the coarse-gen workers (the new
# multi-shard code path), while the triggers stay identical to shard 0.
cp -f "${D}/ratio_bank.hdf" "${WD}/ratio_bank_b.hdf"

EVENT=1187008882
SR=2048; FLOW=45
RA="3.44527994344"; DEC="-0.408407044967"
PSD_MODEL=aLIGOZeroDetHighPower
GPS_START=$((EVENT - 512)); GPS_END=$((EVENT + 512))
TRIG_START=$((GPS_START + 256)); TRIG_END=$((GPS_END - 256))

echo ">> [$(date +%T)] Creating injection (seeded, reproducible)"
run_required python3 ${REPO}/bin/pycbc_create_injections \
    --config-files ${HERE}/injection.ini --ninjections 1 --seed 1234 \
    --output-file ${WD}/injection.hdf --force
require_file "${WD}/injection.hdf"

COMMON_ARGS="--instruments H1 L1 --projection standard \
  --trigger-time ${EVENT} --ra ${RA} --dec ${DEC} \
  --gps-start-time ${GPS_START} --gps-end-time ${GPS_END} \
  --trig-start-time ${TRIG_START} --trig-end-time ${TRIG_END} \
  --fake-strain H1:zeroNoise L1:zeroNoise --channel-name H1:FAKE L1:FAKE \
  --injection-file ${WD}/injection.hdf \
  --approximant TaylorF2 --order -1 --low-frequency-cutoff ${FLOW} --sample-rate ${SR} \
  --segment-length 256 --segment-start-pad 111 --segment-end-pad 17 \
  --psd-model ${PSD_MODEL} --strain-high-pass 25 --pad-data 8 \
  --sngl-snr-threshold 3.0 --nifo-sngl-snr-threshold 2 --coinc-threshold 0.0 \
  --cluster-method window --cluster-window 0.1 \
  --processing-scheme cuda \
  --fir-length 4096 --batch-size 64 --fir-coarse-workers 4 \
  --template-normalization-method precalculated_sigma"

new_run_stamp "$WD" "${WD}/ident_single.hdf" "${WD}/ident_m0.hdf" "${WD}/ident_m1.hdf"

echo ">> [$(date +%T)] read-once: SINGLE shard (reference, per-shard path)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON_ARGS \
    --bank-file ${D}/ratio_bank.hdf --output ${WD}/ident_single.hdf --verbose \
    2>&1 | tee "${WD}/ident_single.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || mark_fail "read-once single-shard run failed"

echo ">> [$(date +%T)] read-once: MULTI shard (2 shards, ONE process)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON_ARGS \
    --bank-files ${D}/ratio_bank.hdf ${WD}/ratio_bank_b.hdf \
    --outputs ${WD}/ident_m0.hdf ${WD}/ident_m1.hdf --verbose \
    2>&1 | tee "${WD}/ident_multi.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || mark_fail "read-once multi-shard run failed"
# Sentinel: the multi run did the one-time setup once and looped 2 shards.
assert_log_contains "${WD}/ident_multi.log" "filtering 2 shard(s) in this process" \
    "multi run did not report the read-once shard loop"

require_new_output "${WD}/ident_single.hdf"
require_new_output "${WD}/ident_m0.hdf"
require_new_output "${WD}/ident_m1.hdf"

echo ">> [$(date +%T)] ===== GATE B: identical triggers ====="
echo ">> single (per-shard) vs multi shard 0 (same bank)"
python3 ${HERE}/compare_triggers_identical.py \
    --a ${WD}/ident_single.hdf --b ${WD}/ident_m0.hdf \
    --label "single-vs-multi-shard0" --require-nonempty \
    || mark_fail "read-once GATE B failed (single vs multi shard0)"
echo ">> multi shard 0 vs multi shard 1 (copied bank, in-process loop + reopen)"
python3 ${HERE}/compare_triggers_identical.py \
    --a ${WD}/ident_m0.hdf --b ${WD}/ident_m1.hdf \
    --label "multi-shard0-vs-shard1" --require-nonempty \
    || mark_fail "read-once GATE B failed (multi shard0 vs shard1)"

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
