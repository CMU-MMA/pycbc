#!/bin/bash
# Gate B + C for the batched coherent combine: on a HEAVY nsns shard, the
# batched coherent path must produce triggers bit-for-bit identical to the
# per-template reference (Gate B), and far faster (Gate C).
#
#   Phase 1  BATCHED  : run the shard (bounded to MAX_COARSE groups) with the
#                       batched coherent combine (default). Fast smoke + the
#                       new PROFILE wall split. nvidia-smi samples saturation.
#   Phase 2  REFERENCE: same shard/bound with MIFIR_COH_BATCH=0 (the untouched
#                       per-template path) -- the slow baseline + its sub-step
#                       PROFILE split (MIFIR_COH_PROFILE=1).
#   Phase 3  IDENTICAL: compare_triggers_identical.py --require-nonempty: every
#                       on-disk dataset must match exactly.
#   Phase 4  REPORT   : per-shard wall before vs after + both PROFILE lines.
#
# Submit: sbatch test/multi_inspiral_fir/run_coh_gate.sbatch
#   Env: SHARD (default 0035, the heaviest), MAX_COARSE (default 4 -- includes
#        the pathological group), REF_MAX_COARSE (default = MAX_COARSE; lower it
#        if the reference baseline would overrun the allocation).
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH -J mifir_coh_gate
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_gate_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_gate_%j.log

set -uo pipefail
module load cuda/12.4.0

export MAMBA_ROOT_PREFIX=/hildafs/projects/phy220048p/share/micromamba
set +u
eval "$(/hildafs/projects/phy220048p/share/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /hildafs/projects/phy220048p/share/envs/ssm_pipeline
set -u
export PYTHONPATH=/hildafs/home/xhall/GitHub/pycbc:${PYTHONPATH:-}
export PYCUDA_DEFAULT_NVCC_FLAGS="-ccbin /usr/bin/gcc"
export LAL_DATA_PATH=/hildafs/projects/phy220048p/xhall/GitHub/ssm-bilby-maps/lalsuite-waveform-data/waveform_data:${LAL_DATA_PATH:-}

REPO=/hildafs/home/xhall/GitHub/pycbc
HERE=${REPO}/test/multi_inspiral_fir
FIR_DIR=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsns/fir
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir/coherent_work
GW=${WORK}/gate_${SLURM_JOB_ID}; mkdir -p "$GW"
SHARD=${SHARD:-0035}
MAX_COARSE=${MAX_COARSE:-4}
REF_MAX_COARSE=${REF_MAX_COARSE:-${MAX_COARSE}}
RB="${FIR_DIR}/ratio_shard_${SHARD}.hdf"
OUT_B="${GW}/batch_shard${SHARD}.hdf"
OUT_R="${GW}/ref_shard${SHARD}.hdf"
SMP="${GW}/smi.csv"

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
echo "shard ${SHARD}  MAX_COARSE(batch)=${MAX_COARSE}  REF_MAX_COARSE=${REF_MAX_COARSE}"
[ -f "${RB}" ] || { echo "ERROR: shard not found: ${RB}"; exit 1; }

# NOTE: --dec is negative; use the --opt=value form so word-split $COMMON does
# not let argparse mistake the leading '-' for an option flag.
COMMON="--instruments H1 L1 \
  --trigger-time 1380039877 \
  --ra=2.257984813182624rad --dec=-0.0007550468877052669rad \
  --bank-file ${RB} \
  --gps-start-time 1380038985 --gps-end-time 1380040769 \
  --channel-name H1:GWOSC-16KHZ_R1_STRAIN L1:GWOSC-16KHZ_R1_STRAIN \
  --frame-cache H1:${WORK}/cache_H1.lcf L1:${WORK}/cache_L1.lcf \
  --sample-rate 2048 --strain-high-pass 10 --pad-data 8 \
  --segment-length 1024 --segment-start-pad 560 --segment-end-pad 17 \
  --low-frequency-cutoff 20 \
  --autogating-threshold 100 --autogating-cluster 0.5 \
  --autogating-width 0.25 --autogating-taper 0.25 --autogating-pad 0 \
  --psd-estimation median --psd-segment-length 32 --psd-segment-stride 8 \
  --psd-num-segments 29 \
  --sngl-snr-threshold 4.0 --nifo-sngl-snr-threshold 2 \
  --cluster-method window --cluster-window 0.1 \
  --approximant TaylorF2 --order 7 \
  --fir-length 4096 --batch-size 64 --fir-coarse-workers 24 \
  --template-normalization-method precalculated_sigma \
  --processing-scheme cuda --verbose"

# ---- Phase 1: BATCHED (fast smoke + saturation sample) ----
echo ">> [$(date +%T)] Phase 1: BATCHED coherent (MAX_COARSE=${MAX_COARSE})"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,memory.used \
    --format=csv,noheader,nounits -l 2 > "${SMP}" & SMI_PID=$!
t0=$(date +%s)
# COH_GPU=0 (default) keeps the batched path in host-float64 mode so Phase 3 is
# a BIT-IDENTICAL gate vs the per-template reference. Set COH_GPU=1 to A/B the
# GPU math path instead (then Phase 3 is ~1e-5, not exact -- use compare_triggers).
MIFIR_COH_BATCH=1 MIFIR_COH_GPU=${COH_GPU:-0} MIFIR_COH_PROFILE=1 MIFIR_PROFILE_SYNC=1 MIFIR_MAX_COARSE=${MAX_COARSE} \
  python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON --output "${OUT_B}" \
  > "${GW}/batch.log" 2>&1
ECB=$?; t1=$(date +%s); WALL_B=$((t1-t0))
kill ${SMI_PID} 2>/dev/null || true
echo "   batched exit=${ECB} wall=${WALL_B}s"
grep "PROFILE wall" "${GW}/batch.log" || echo "   (no PROFILE line in batched run)"

# ---- Phase 2: REFERENCE per-template (slow baseline) ----
echo ">> [$(date +%T)] Phase 2: REFERENCE coherent (MIFIR_COH_BATCH=0, MAX_COARSE=${REF_MAX_COARSE})"
t0=$(date +%s)
MIFIR_COH_BATCH=0 MIFIR_COH_PROFILE=1 MIFIR_PROFILE_SYNC=1 MIFIR_MAX_COARSE=${REF_MAX_COARSE} \
  python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON --output "${OUT_R}" \
  > "${GW}/ref.log" 2>&1
ECR=$?; t1=$(date +%s); WALL_R=$((t1-t0))
echo "   reference exit=${ECR} wall=${WALL_R}s"
grep "PROFILE wall" "${GW}/ref.log" || echo "   (no PROFILE line in reference run)"

# ---- Phase 3: IDENTICAL triggers (only if same bound) ----
echo ">> [$(date +%T)] Phase 3: identical-trigger gate"
if [ "${MAX_COARSE}" = "${REF_MAX_COARSE}" ] && [ -s "${OUT_B}" ] && [ -s "${OUT_R}" ]; then
    python3 ${HERE}/compare_triggers_identical.py \
        --a "${OUT_R}" --b "${OUT_B}" --label "coh-batch-shard${SHARD}" \
        --require-nonempty
    GATE=$?
else
    echo "   SKIP (bounds differ or an output missing): batch=${MAX_COARSE} ref=${REF_MAX_COARSE}"
    GATE=99
fi

# ---- Phase 4: report ----
echo ">> [$(date +%T)] Phase 4: report"
python3 - "${WALL_R}" "${WALL_B}" <<'PY'
import sys
wr, wb = int(sys.argv[1]), int(sys.argv[2])
print(f"  reference wall = {wr}s ; batched wall = {wb}s ; "
      f"speedup = {wr/max(wb,1):.1f}x" if wb else "  (batched wall 0)")
PY
echo "================ done: $(date) (batch=${ECB} ref=${ECR} gate=${GATE:-NA}) ================"
echo "work: ${GW}"
