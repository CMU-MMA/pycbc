#!/bin/bash
# Phase 0 of the coherent-batching work: fine-grained sub-step profile of the
# CPU coherent combine on a HEAVY nsns shard, where coherent is ~96-98% of the
# per-shard wall (see ssm-bilby-maps/logs/coinc_pygrb_nsns_*.err).
#
# Runs the heaviest nsns shard (0035, ~236k fine templates) on one A100, BOUNDED
# to MIFIR_MAX_COARSE coarse groups so it finishes in minutes, with
# MIFIR_COH_PROFILE=1 so the PROFILE wall line breaks 'coherent' into its
# sub-steps (window filter, 2-det coincidence, host SNR pull, coincident/
# coherent/null SNR, chisq+newsnr+reweight, EventManager accumulation), plus the
# now-timed finalize_template_events. The split tells us which sub-term to batch
# first.
#
# Submit: sbatch test/multi_inspiral_fir/run_coh_profile.sbatch
#   Env:  SHARD (default 0035), MAX_COARSE (default 80)
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 01:00:00
#SBATCH -J mifir_coh_profile
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_profile_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_profile_%j.log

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
FIR_DIR=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsns/fir
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir/coherent_work
SHARD=${SHARD:-0035}
MAX_COARSE=${MAX_COARSE:-80}
RB="${FIR_DIR}/ratio_shard_${SHARD}.hdf"
OUT="${WORK}/profile_shard${SHARD}_${SLURM_JOB_ID}.hdf"

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
echo "shard ${SHARD}: ${RB}"
[ -f "${RB}" ] || { echo "ERROR: shard not found: ${RB}"; exit 1; }
[ -f "${WORK}/cache_H1.lcf" ] || { echo "ERROR: cache missing"; exit 1; }

# Production nsns filter args (from the active coinc run: segment-length 1024).
export MIFIR_COH_PROFILE=1
export MIFIR_PROFILE_SYNC=1
export MIFIR_MAX_COARSE=${MAX_COARSE}

python3 ${REPO}/bin/pycbc_multi_inspiral_fir \
  --instruments H1 L1 \
  --trigger-time 1380039877 \
  --ra '2.257984813182624 rad' --dec '-0.0007550468877052669 rad' \
  --bank-file "${RB}" --output "${OUT}" \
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
  --processing-scheme cuda --verbose
EC=$?

echo "================ done: $(date)  (exit ${EC}) ================"
echo ">>> PROFILE wall line(s):"
grep "PROFILE wall" /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_profile_${SLURM_JOB_ID}.log || true
exit ${EC}
