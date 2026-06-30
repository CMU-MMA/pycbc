#!/bin/bash
# Validation gate for the rho_coh pre-cut (coherent_batch.newsnr_precut), the
# PERSEGMENT_PERF_HANDOFF Step-1 fix. Runs the heaviest 3-IFO case (seg 328
# shard 0001, MAX_COARSE=20) TWICE on one GPU:
#   OFF: MIFIR_RHOCOH_PRECUT=0  (pre-cut disabled -- reproduces the old path)
#   ON : default                (pre-cut on: drop rho_coh <= --newsnr-threshold
#                                before the auto-chi-square)
# Then:
#   Test 1 (correctness): compare_triggers_identical.py -- the on-disk trigger
#     sets must be BIT-FOR-BIT identical (the pre-cut only drops triggers the
#     --newsnr-threshold cut would drop anyway, before clustering).
#   Test 2 (speedup): both PROFILE wall + coherent_tile_segment internals lines
#     are printed; expect `coherent` (esp. cb_autochisq) to collapse ON vs OFF.
#
# Submit: sbatch test/multi_inspiral_fir/run_persegment_validate.sbatch
#   Env:  MAX_COARSE (default 20)
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 00:45:00
#SBATCH -J mifir_perseg_val
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/perseg_validate_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/perseg_validate_%j.log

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
PRE=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_seglen2048_preopt
BANK=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsbh_gw190814/fir
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir
MAX_COARSE=${MAX_COARSE:-20}
LOG=${WORK}/perseg_validate_${SLURM_JOB_ID}.log
OFF=${WORK}/val_seg328_shard0001_OFF_${SLURM_JOB_ID}.hdf
ON=${WORK}/val_seg328_shard0001_ON_${SLURM_JOB_ID}.hdf

run_one() {  # $1=output  (env MIFIR_RHOCOH_PRECUT already exported)
  python3 ${REPO}/bin/pycbc_multi_inspiral_fir \
    --instruments H1 L1 V1 --trigger-time 1249852257 \
    --ra '0.23360567520586567 rad' --dec '-0.4159635674658764 rad' \
    --bank-file ${BANK}/ratio_shard_0001.hdf \
    --gps-start-time 1247555613 --gps-end-time 1247584405 \
    --channel-name H1:GWOSC-4KHZ_R1_STRAIN L1:GWOSC-4KHZ_R1_STRAIN V1:GWOSC-4KHZ_R1_STRAIN \
    --frame-cache H1:${PRE}/cache_seg328_H1.lcf L1:${PRE}/cache_seg328_L1.lcf V1:${PRE}/cache_seg328_V1.lcf \
    --sample-rate 2048 --strain-high-pass 10 --pad-data 8 --segment-length 2048 \
    --segment-start-pad 560 --segment-end-pad 17 --low-frequency-cutoff 20 \
    --autogating-threshold 100 --autogating-cluster 0.5 --autogating-width 0.25 \
    --autogating-taper 0.25 --autogating-pad 0 \
    --psd-estimation median --psd-segment-length 32 --psd-segment-stride 8 --psd-num-segments 29 \
    --sngl-snr-threshold 4.0 --nifo-sngl-snr-threshold 2 \
    --autochi-number-points 50 --autochi-stride 2 --autochi-two-phase \
    --newsnr-threshold 6 --chisq-bins 0 \
    --cluster-method window --cluster-window 0.1 --approximant TaylorF2 --order 7 \
    --fir-length 4096 --batch-size 64 --fir-coarse-workers $(($(nproc)-2)) \
    --template-normalization-method precalculated_sigma --processing-scheme cuda \
    --output $1 --verbose
}

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
export MIFIR_MAX_COARSE=${MAX_COARSE}
export MIFIR_COH_PROFILE=1
export MIFIR_PROFILE_SYNC=1
rc=0

echo ">> [$(date +%T)] OFF run (MIFIR_RHOCOH_PRECUT=0)"
MIFIR_RHOCOH_PRECUT=0 run_one ${OFF} || { echo "ERROR: OFF run"; rc=1; }

echo ">> [$(date +%T)] ON run (pre-cut default on)"
MIFIR_RHOCOH_PRECUT=1 run_one ${ON} || { echo "ERROR: ON run"; rc=1; }

echo ">> [$(date +%T)] ===== Test 1: bit-identical OFF vs ON ====="
python3 ${HERE}/compare_triggers_identical.py --a ${OFF} --b ${ON} \
  --label "rho_coh pre-cut OFF vs ON" --require-nonempty \
  || { echo "GATE FAILED: OFF and ON differ"; rc=1; }

echo ">> [$(date +%T)] ===== Test 2: profiles (OFF then ON) ====="
echo "--- PROFILE wall (OFF=first, ON=second) ---";              grep "PROFILE wall" "${LOG}" || true
echo "--- coherent_tile_segment internals (OFF then ON) ---";   grep "coherent_tile_segment internals" "${LOG}" || true
echo "--- threshold_only internals (OFF then ON) ---";          grep "threshold_only internals" "${LOG}" || true

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
