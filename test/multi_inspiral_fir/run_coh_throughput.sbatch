#!/bin/bash
# Gate C (throughput + GPU saturation) for the batched coherent combine: the
# FULL heavy nsns shard 0035 (~236k fine templates), where the per-template
# coherent combine was ~95%+ of the per-shard wall (and the per-template
# reference cannot even finish group 4 in 2 h, see run_coh_gate). Runs the
# batched path end to end with the PROFILE wall split and nvidia-smi sampling, so
# the new dominant term and the GPU duty cycle are visible.
#
# Submit: sbatch test/multi_inspiral_fir/run_coh_throughput.sbatch
#   Env: SHARD (default 0035), MAX_COARSE (default 0 = full shard).
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH -t 03:00:00
#SBATCH -J mifir_coh_thru
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_thru_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/coh_thru_%j.log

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
TW=${WORK}/thru_${SLURM_JOB_ID}; mkdir -p "$TW"
SHARD=${SHARD:-0035}
MAX_COARSE=${MAX_COARSE:-0}
RB="${FIR_DIR}/ratio_shard_${SHARD}.hdf"
SMP="${TW}/smi.csv"

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
echo "FULL-shard batched throughput: shard ${SHARD}  MAX_COARSE=${MAX_COARSE}"
[ -f "${RB}" ] || { echo "ERROR: shard not found: ${RB}"; exit 1; }

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,memory.used \
    --format=csv,noheader,nounits -l 3 > "${SMP}" & SMI_PID=$!

t0=$(date +%s)
MIFIR_COH_BATCH=1 MIFIR_COH_PROFILE=1 MIFIR_PROFILE_SYNC=1 MIFIR_MAX_COARSE=${MAX_COARSE} \
python3 ${REPO}/bin/pycbc_multi_inspiral_fir \
  --instruments H1 L1 \
  --trigger-time 1380039877 \
  --ra=2.257984813182624rad --dec=-0.0007550468877052669rad \
  --bank-file "${RB}" --output "${TW}/batch_full_shard${SHARD}.hdf" \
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
  --processing-scheme cuda --verbose 2>&1 | tee "${TW}/run.log"
EC=${PIPESTATUS[0]}
t1=$(date +%s)
kill ${SMI_PID} 2>/dev/null || true

echo "================ done: $(date)  (exit ${EC}, wall $((t1-t0))s) ================"
echo ">>> PROFILE wall:"; grep "PROFILE wall" "${TW}/run.log" || true
echo ">>> shard finished line:"; grep "finished in" "${TW}/run.log" || true
python3 - "${SMP}" <<'PY'
import sys, numpy as np
rows=[l.strip() for l in open(sys.argv[1]) if l.strip()]
v=[]
for r in rows:
    p=[x.strip() for x in r.split(',')]
    try: v.append((float(p[1]),float(p[2]),float(p[3]),float(p[4])))
    except Exception: pass
if v:
    a=np.array(v); skip=min(40,max(0,len(a)//5)); f=a[skip:]
    print(f"nvidia-smi: {len(a)} samples ({skip} setup dropped)")
    for i,n in enumerate(['gpu_util(%)','mem_util(%)','power(W)','mem(MiB)']):
        print(f"  {n:14s} mean={f[:,i].mean():7.1f} median={np.median(f[:,i]):7.1f} max={f[:,i].max():7.1f}")
PY
echo "work: ${TW}"
exit ${EC}
