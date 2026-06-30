#!/bin/bash
# PERSEGMENT_PERF_HANDOFF Step 1: localise the 55% `coherent` + 33% `threshold`
# on the heaviest 3-IFO GW190814 case (seg 328 shard 0001, the 32 h monster).
#
# Bounded to MIFIR_MAX_COARSE=20 coarse groups (~1-2 min) with MIFIR_COH_PROFILE=1
# so the per-shard PROFILE wall line AND the coherent_tile_segment internals
# (coh_coinc / coh_search / coh_gpu_math / coh_autochisq / coh_scatter ...) and
# threshold_only internals are emitted. This is the BASELINE (pre-filter OFF);
# the same command at the same MAX_COARSE is the OLD side of the Test 1 diff.
#
# Submit: sbatch test/multi_inspiral_fir/run_persegment_profile.sbatch
#   Env:  MAX_COARSE (default 20)
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 00:30:00
#SBATCH -J mifir_perseg_prof
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/perseg_profile_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/perseg_profile_%j.log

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
PRE=/hildafs/projects/phy220048p/xhall/scratch/gw190814/SN2019npv/nsbh_gw190814_seglen2048_preopt
BANK=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsbh_gw190814/fir
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir
MAX_COARSE=${MAX_COARSE:-20}
OUT="${WORK}/prof_seg328_shard0001_${SLURM_JOB_ID}.hdf"

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
[ -f "${BANK}/ratio_shard_0001.hdf" ] || { echo "ERROR: bank missing"; exit 1; }
[ -f "${PRE}/cache_seg328_H1.lcf" ] || { echo "ERROR: cache missing"; exit 1; }

export MIFIR_MAX_COARSE=${MAX_COARSE}
export MIFIR_COH_PROFILE=1
export MIFIR_PROFILE_SYNC=1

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
  --output ${OUT} --verbose
EC=$?

echo "================ done: $(date)  (exit ${EC}) ================"
LOG=/hildafs/projects/phy220048p/xhall/scratch/mifir/perseg_profile_${SLURM_JOB_ID}.log
echo ">>> PROFILE wall:";                   grep "PROFILE wall" "${LOG}" || true
echo ">>> coherent_tile_segment internals:"; grep "coherent_tile_segment internals" "${LOG}" || true
echo ">>> threshold_only internals:";        grep "threshold_only internals" "${LOG}" || true
exit ${EC}
