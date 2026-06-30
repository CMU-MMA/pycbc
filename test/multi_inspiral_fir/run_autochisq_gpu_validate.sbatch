#!/bin/bash
# Validation for the GPU auto-chi-square kernel (auto_chisq_tile_kernel), the
# bit-identical lever that replaces the gather-to-host + numpy auto-chi-square.
#
#   PART A (speedup + parity): heavy 3-IFO seg328 shard0001 (MAX_COARSE=20),
#     MIFIR_AUTOCHISQ_GPU OFF (legacy gather+host) vs ON (kernel). The trigger
#     sets must agree (float32-vs-float32, ~exact bar a handful of triggers on the
#     --newsnr-threshold boundary); cb_autochisq must collapse in the profile.
#   PART B (event recovery): GW190814 event segment (L1+V1, shard 0000, FULL),
#     kernel ON, loudest must stay coh~19.01 / rew~13.46 (acrec baseline).
#
# Submit: sbatch test/multi_inspiral_fir/run_autochisq_gpu_validate.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 00:50:00
#SBATCH -J mifir_acgpu_val
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/acgpu_validate_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/acgpu_validate_%j.log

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
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir
BANK=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsbh_gw190814/fir
PRE=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_seglen2048_preopt
ACREC=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_acrec
LOG=${WORK}/acgpu_validate_${SLURM_JOB_ID}.log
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

echo ">> [$(date +%T)] ===== PART A: seg328 shard0001 (MAX_COARSE=20) kernel OFF vs ON ====="
S328="--instruments H1 L1 V1 --trigger-time 1249852257 \
  --ra '0.23360567520586567 rad' --dec '-0.4159635674658764 rad' \
  --bank-file ${BANK}/ratio_shard_0001.hdf \
  --gps-start-time 1247555613 --gps-end-time 1247584405 \
  --channel-name H1:GWOSC-4KHZ_R1_STRAIN L1:GWOSC-4KHZ_R1_STRAIN V1:GWOSC-4KHZ_R1_STRAIN \
  --frame-cache H1:${PRE}/cache_seg328_H1.lcf L1:${PRE}/cache_seg328_L1.lcf V1:${PRE}/cache_seg328_V1.lcf"
export MIFIR_MAX_COARSE=20

echo ">> [$(date +%T)] seg328 kernel OFF (MIFIR_AUTOCHISQ_GPU=0, legacy gather+host)"
eval MIFIR_AUTOCHISQ_GPU=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $S328 $COMMON \
  --output ${WORK}/ac_OFF_${J}.hdf || { echo "ERROR: seg328 OFF"; rc=1; }
echo ">> [$(date +%T)] seg328 kernel ON (default)"
eval MIFIR_AUTOCHISQ_GPU=1 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $S328 $COMMON \
  --output ${WORK}/ac_ON_${J}.hdf || { echo "ERROR: seg328 ON"; rc=1; }

echo ">> [$(date +%T)] ----- parity: exact (may show a few --newsnr-threshold-boundary diffs) -----"
python3 ${HERE}/compare_triggers_identical.py --a ${WORK}/ac_OFF_${J}.hdf \
  --b ${WORK}/ac_ON_${J}.hdf --label "auto-chisq kernel OFF vs ON" || \
  echo "  (not byte-identical -- expected if float32 sum order flips a boundary trigger; see loud check)"
echo ">> [$(date +%T)] ----- parity: loud/tolerant -----"
python3 ${WORK}/compare_loud.py --off ${WORK}/ac_OFF_${J}.hdf \
  --on ${WORK}/ac_ON_${J}.hdf --rtol 1e-3 --window-s 0.05 --topk 50 \
  --label "auto-chisq kernel seg328 loud" || { echo "GATE FAILED: seg328 loud"; rc=1; }

echo ">> [$(date +%T)] ===== PART B: event recovery (L1+V1 shard0000, FULL), kernel ON ====="
EV="--instruments L1 V1 --trigger-time 1249852257 \
  --ra '0.23360567520586567 rad' --dec '-0.4159635674658764 rad' \
  --bank-file ${BANK}/ratio_shard_0000.hdf \
  --gps-start-time 1249850907 --gps-end-time 1249854004 \
  --channel-name L1:GWOSC-4KHZ_R1_STRAIN V1:GWOSC-4KHZ_R1_STRAIN \
  --frame-cache L1:${ACREC}/cache_seg1_L1.lcf V1:${ACREC}/cache_seg1_V1.lcf"
unset MIFIR_MAX_COARSE
eval python3 ${REPO}/bin/pycbc_multi_inspiral_fir $EV $COMMON \
  --output ${WORK}/ev_acgpu_${J}.hdf || { echo "ERROR: event ON"; rc=1; }

echo ">> [$(date +%T)] ----- Test 3 GATE: event recovery vs acrec baseline -----"
python3 ${WORK}/compare_loud.py --off ${ACREC}/triggers_SN2019npv_seg1_shard0000.hdf \
  --on ${WORK}/ev_acgpu_${J}.hdf --rtol 5e-3 --window-s 0.05 --topk 20 \
  --label "GW190814 event recovery (kernel)" || { echo "GATE FAILED: event recovery"; rc=1; }

echo ">> [$(date +%T)] ===== profiles (seg328 OFF, seg328 ON, event ON) ====="
grep -n "PROFILE wall\|coherent_tile_segment internals" "${LOG}" || true

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
