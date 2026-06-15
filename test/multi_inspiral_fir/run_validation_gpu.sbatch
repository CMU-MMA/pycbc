#!/bin/bash
# Phase 2 end-to-end gate on a GPU node. With ONE shared injection + data:
#   brute pycbc_multi_inspiral            (--processing-scheme cpu)
#   FIR   pycbc_multi_inspiral_fir        (--processing-scheme cpu)
#   FIR   pycbc_multi_inspiral_fir        (--processing-scheme cuda)
# then:
#   compare FIR-CUDA vs brute   -> Phase 2 gate (GPU search reproduces brute)
#   compare FIR-CUDA vs FIR-CPU -> full-search CPU/CUDA parity (tight)
#
# Submit: sbatch test/multi_inspiral_fir/run_validation_gpu.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J mifir_gpu_e2e
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/gpue2e_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/gpue2e_%j.log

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
source "${HERE}/_harness_lib.sh"
assert_correctness_env

EVENT=1187008882
SR=2048; FLOW=45
RA="3.44527994344"; DEC="-0.408407044967"
PSD_MODEL=aLIGOZeroDetHighPower
GPS_START=$((EVENT - 512)); GPS_END=$((EVENT + 512))
TRIG_START=$((GPS_START + 256)); TRIG_END=$((GPS_END - 256))

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true

[ -f "${D}/ratio_bank.hdf" ] || { echo "ERROR: build ratio_bank.hdf first (run_validation.sbatch)"; exit 1; }

echo ">> [$(date +%T)] Creating injection (seeded, reproducible)"
run_required python3 ${REPO}/bin/pycbc_create_injections \
    --config-files ${HERE}/injection.ini --ninjections 1 --seed 1234 \
    --output-file ${D}/injection.hdf --force
require_file "${D}/injection.hdf"

COMMON_ARGS="--instruments H1 L1 --projection standard \
  --trigger-time ${EVENT} --ra ${RA} --dec ${DEC} \
  --gps-start-time ${GPS_START} --gps-end-time ${GPS_END} \
  --trig-start-time ${TRIG_START} --trig-end-time ${TRIG_END} \
  --fake-strain H1:zeroNoise L1:zeroNoise --channel-name H1:FAKE L1:FAKE \
  --injection-file ${D}/injection.hdf \
  --approximant TaylorF2 --order -1 --low-frequency-cutoff ${FLOW} --sample-rate ${SR} \
  --segment-length 256 --segment-start-pad 111 --segment-end-pad 17 \
  --psd-model ${PSD_MODEL} --strain-high-pass 25 --pad-data 8 \
  --sngl-snr-threshold 3.0 --nifo-sngl-snr-threshold 2 --coinc-threshold 0.0 \
  --cluster-method window --cluster-window 0.1"

FIR_ARGS="--bank-file ${D}/ratio_bank.hdf --fir-length 4096 --batch-size 64 \
  --template-normalization-method precalculated_sigma"

# rc (the verdict) is initialized in _harness_lib.sh before any setup; the job
# exits nonzero (Slurm FAILED) if any step fails. Clear stale triggers and skip
# the searches if setup failed.
new_run_stamp "$D" "${D}/brute_triggers.hdf" "${D}/fir_cpu_triggers.hdf" \
    "${D}/fir_cuda_triggers.hdf"
if [ "$rc" -ne 0 ]; then
  echo ">> setup failed (rc=$rc) -- skipping searches and comparison"
  echo "================ done: $(date)  (exit ${rc}) ================"
  exit ${rc}
fi

echo ">> [$(date +%T)] Brute (cpu)"
python3 ${REPO}/bin/pycbc_multi_inspiral $COMMON_ARGS --processing-scheme cpu \
    --bank-file ${D}/fine_bank.hdf --chisq-bins 16 --output ${D}/brute_triggers.hdf \
    || { echo "ERROR: brute run failed"; rc=1; }

echo ">> [$(date +%T)] FIR (cpu)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON_ARGS --processing-scheme cpu \
    $FIR_ARGS --output ${D}/fir_cpu_triggers.hdf \
    || { echo "ERROR: FIR-cpu run failed"; rc=1; }

echo ">> [$(date +%T)] FIR (cuda)"
# --verbose so the INFO "FIR batch tile K=" sentinel is emitted; tee to a log and
# keep the real pycbc exit via PIPESTATUS (the pipe would otherwise mask it).
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON_ARGS --processing-scheme cuda \
    $FIR_ARGS --output ${D}/fir_cuda_triggers.hdf --verbose 2>&1 \
    | tee "${D}/fir_cuda.log"
ec=${PIPESTATUS[0]}
[ "$ec" -eq 0 ] || mark_fail "FIR-cuda run failed (exit $ec)"
# The CUDA gate must actually use the batched GPU path, with no debug knob leak.
assert_log_contains "${D}/fir_cuda.log" "FIR batch tile" \
    "FIR-cuda did not use the batched GPU path"
assert_log_absent "${D}/fir_cuda.log" "MIFIR_FORCE_HOST set" \
    "FIR-cuda silently fell back to the host path"
assert_log_absent "${D}/fir_cuda.log" "MIFIR_MAX_COARSE=" \
    "FIR-cuda processed only a subset of coarse groups"

echo ">> [$(date +%T)] ===== GATE: FIR-CUDA vs brute ====="
require_new_output "${D}/brute_triggers.hdf"
require_new_output "${D}/fir_cpu_triggers.hdf"
require_new_output "${D}/fir_cuda_triggers.hdf"
python3 ${HERE}/compare_triggers.py --brute ${D}/brute_triggers.hdf \
    --fir ${D}/fir_cuda_triggers.hdf --tolerance 0.02 --report-snr 15 \
    || { echo "GATE FAILED (FIR-CUDA vs brute)"; rc=1; }

echo ">> [$(date +%T)] ===== PARITY: FIR-CUDA vs FIR-CPU (tight) ====="
python3 ${HERE}/compare_triggers.py --brute ${D}/fir_cpu_triggers.hdf \
    --fir ${D}/fir_cuda_triggers.hdf --tolerance 0.001 --report-snr 15 \
    || { echo "PARITY FAILED (FIR-CUDA vs FIR-CPU)"; rc=1; }

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
