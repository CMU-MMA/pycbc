#!/bin/bash
# Validation gate for the rho_coh PRE-CLUSTER (MIFIR_PRECLUSTER), the tolerance
# lever from PERSEGMENT_PERF_RESULTS.md. The pre-cluster is NOT bit-identical, so
# it is gated on EVENT RECOVERY + LOUD-trigger preservation, not exact identity.
#
#   PART A (Test 3, CRITICAL): the GW190814 event segment (L1+V1, shard 0000,
#     FULL -- the event template may be in any coarse group), pre-cluster OFF then
#     ON. The loudest network trigger must stay coh~19.01 / rew~13.46 (the
#     nsbh_gw190814_acrec baseline). If the pre-cluster degrades the event, it
#     shows here first (the event leans on V1's marginal SNR).
#   PART B (Test 2 speedup + loud preservation): the heavy 3-IFO seg328 shard0001
#     (MAX_COARSE=20), pre-cluster OFF vs ON. Profiles show cb_autochisq +
#     cb_search collapse; the loud candidates must be preserved.
#
# Submit: sbatch test/multi_inspiral_fir/run_precluster_validate.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 01:15:00
#SBATCH -J mifir_precl_val
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/precluster_validate_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/precluster_validate_%j.log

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
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir
BANK=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsbh_gw190814/fir
PRE=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_seglen2048_preopt
ACREC=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_acrec
LOG=${WORK}/precluster_validate_${SLURM_JOB_ID}.log
J=${SLURM_JOB_ID}

COMMON="--sample-rate 2048 --strain-high-pass 10 --pad-data 8 --segment-length 2048 \
  --segment-start-pad 560 --segment-end-pad 17 --low-frequency-cutoff 20 \
  --autogating-threshold 100 --autogating-cluster 0.5 --autogating-width 0.25 \
  --autogating-taper 0.25 --autogating-pad 0 \
  --psd-estimation median --psd-segment-length 32 --psd-segment-stride 8 --psd-num-segments 29 \
  --sngl-snr-threshold 4.0 --nifo-sngl-snr-threshold 2 \
  --autochi-number-points 50 --autochi-stride 2 --autochi-two-phase \
  --newsnr-threshold 6 --chisq-bins 0 \
  --cluster-method window --cluster-window 0.1 --approximant TaylorF2 --order 7 \
  --fir-length 4096 --batch-size 64 --fir-coarse-workers $(($(nproc)-2)) \
  --template-normalization-method precalculated_sigma --processing-scheme cuda --verbose"

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
export MIFIR_COH_PROFILE=1 MIFIR_PROFILE_SYNC=1
rc=0

echo ">> [$(date +%T)] ============ PART A: event recovery (L1+V1 shard0000, FULL) ============"
EV="--instruments L1 V1 --trigger-time 1249852257 \
  --ra '0.23360567520586567 rad' --dec '-0.4159635674658764 rad' \
  --bank-file ${BANK}/ratio_shard_0000.hdf \
  --gps-start-time 1249850907 --gps-end-time 1249854004 \
  --channel-name L1:GWOSC-4KHZ_R1_STRAIN V1:GWOSC-4KHZ_R1_STRAIN \
  --frame-cache L1:${ACREC}/cache_seg1_L1.lcf V1:${ACREC}/cache_seg1_V1.lcf"

echo ">> [$(date +%T)] event OFF (MIFIR_PRECLUSTER=0)"
eval MIFIR_PRECLUSTER=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $EV $COMMON \
  --output ${WORK}/ev_OFF_${J}.hdf || { echo "ERROR: event OFF"; rc=1; }
echo ">> [$(date +%T)] event ON (MIFIR_PRECLUSTER=1)"
eval MIFIR_PRECLUSTER=1 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $EV $COMMON \
  --output ${WORK}/ev_ON_${J}.hdf || { echo "ERROR: event ON"; rc=1; }

echo ">> [$(date +%T)] ===== Test 3 GATE: event recovery vs acrec baseline ====="
python3 ${WORK}/compare_loud.py --off ${WORK}/ev_OFF_${J}.hdf \
  --on ${WORK}/ev_ON_${J}.hdf \
  --baseline ${ACREC}/triggers_SN2019npv_seg1_shard0000.hdf \
  --rtol 0.01 --window-s 0.1 --topk 20 --label "GW190814 event recovery" \
  || { echo "GATE FAILED: event recovery"; rc=1; }

echo ">> [$(date +%T)] ============ PART B: speedup + loud preservation (seg328 shard0001) ============"
S328="--instruments H1 L1 V1 --trigger-time 1249852257 \
  --ra '0.23360567520586567 rad' --dec '-0.4159635674658764 rad' \
  --bank-file ${BANK}/ratio_shard_0001.hdf \
  --gps-start-time 1247555613 --gps-end-time 1247584405 \
  --channel-name H1:GWOSC-4KHZ_R1_STRAIN L1:GWOSC-4KHZ_R1_STRAIN V1:GWOSC-4KHZ_R1_STRAIN \
  --frame-cache H1:${PRE}/cache_seg328_H1.lcf L1:${PRE}/cache_seg328_L1.lcf V1:${PRE}/cache_seg328_V1.lcf"
export MIFIR_MAX_COARSE=20

echo ">> [$(date +%T)] seg328 OFF (MIFIR_PRECLUSTER=0)"
eval MIFIR_PRECLUSTER=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $S328 $COMMON \
  --output ${WORK}/s328_OFF_${J}.hdf || { echo "ERROR: s328 OFF"; rc=1; }
echo ">> [$(date +%T)] seg328 ON (MIFIR_PRECLUSTER=1)"
eval MIFIR_PRECLUSTER=1 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $S328 $COMMON \
  --output ${WORK}/s328_ON_${J}.hdf || { echo "ERROR: s328 ON"; rc=1; }

echo ">> [$(date +%T)] ===== loud preservation (seg328) ====="
python3 ${WORK}/compare_loud.py --off ${WORK}/s328_OFF_${J}.hdf \
  --on ${WORK}/s328_ON_${J}.hdf --rtol 0.02 --window-s 0.1 --topk 30 \
  --label "seg328 loud preservation" || { echo "GATE FAILED: seg328 loud"; rc=1; }

echo ">> [$(date +%T)] ===== Test 2: profiles (order: ev OFF, ev ON, s328 OFF, s328 ON) ====="
grep -n "PROFILE wall\|coherent_tile_segment internals" "${LOG}" || true

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
