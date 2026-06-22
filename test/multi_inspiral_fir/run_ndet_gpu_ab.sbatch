#!/bin/bash
# Gate: the batched coherent path is bit-identical to the per-template reference
# for the 1- and 3-detector networks (the 2-detector case has its own loud-data
# gate, run_coh_gate.sbatch). The batched path only engages under CUDA, so this
# runs on a GPU node; the GPU math kernel is 2-detector only, so nifo in {1,3}
# use the batched HOST coherent math -- which must match the per-template path
# EXACTLY (both float64). For each network:
#   batch : --processing-scheme cuda, MIFIR_COH_BATCH=1 (the new batched path)
#   ref   : --processing-scheme cuda, MIFIR_COH_BATCH=0 (per-template reference)
#   gate  : compare_triggers_identical.py --require-nonempty  (exact)
# zeroNoise + one injection, so the only triggers are the (loud) injection -- a
# handful, enough for a bit-identical A/B without a multi-hour reference.
#
# Submit: sbatch test/multi_inspiral_fir/run_ndet_gpu_ab.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH -t 01:00:00
#SBATCH -J mifir_ndet_ab
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/ndet_ab_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/ndet_ab_%j.log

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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO=/hildafs/home/xhall/GitHub/pycbc
HERE=${REPO}/test/multi_inspiral_fir
BASE=/hildafs/projects/phy220048p/xhall/scratch/mifir
D=${BASE}/ndet_ab_${SLURM_JOB_ID}; mkdir -p "$D"

EVENT=1187008882
SR=2048
FLOW=45
RA="3.44527994344"
DEC="-0.408407044967"
PSD_MODEL=aLIGOZeroDetHighPower
GPS_START=$((EVENT - 512))
GPS_END=$((EVENT + 512))
TRIG_START=$((GPS_START + 256))
TRIG_END=$((GPS_END - 256))

echo "================ node: $(hostname)  date: $(date) ================"
nvidia-smi -L || true
[ -f "${BASE}/ratio_bank.hdf" ] || { echo "ERROR: build ${BASE}/ratio_bank.hdf first"; exit 1; }
[ -f "${BASE}/fine_bank.hdf" ]  || { echo "ERROR: build ${BASE}/fine_bank.hdf first"; exit 1; }

echo ">> [$(date +%T)] Creating injection"
python3 ${REPO}/bin/pycbc_create_injections \
    --config-files ${HERE}/injection.ini --ninjections 1 --seed 1234 \
    --output-file ${D}/injection.hdf --force || { echo "ERROR: injection"; exit 1; }

FIR_ARGS="--bank-file ${BASE}/ratio_bank.hdf --fir-length 4096 --batch-size 64 \
  --template-normalization-method precalculated_sigma"

GATE=0

# run_ab LABEL  "INSTRUMENT FLAGS..."  NIFO_THR
run_ab() {
    local label=$1 net=$2 nifo_thr=$3
    local cmn="${net} --projection standard \
      --trigger-time ${EVENT} --ra ${RA} --dec ${DEC} \
      --gps-start-time ${GPS_START} --gps-end-time ${GPS_END} \
      --trig-start-time ${TRIG_START} --trig-end-time ${TRIG_END} \
      --injection-file ${D}/injection.hdf \
      --approximant TaylorF2 --order -1 --low-frequency-cutoff ${FLOW} \
      --sample-rate ${SR} \
      --segment-length 256 --segment-start-pad 111 --segment-end-pad 17 \
      --psd-model ${PSD_MODEL} --strain-high-pass 25 --pad-data 8 \
      --sngl-snr-threshold 3.0 --nifo-sngl-snr-threshold ${nifo_thr} \
      --coinc-threshold 0.0 \
      --cluster-method window --cluster-window 0.1 --processing-scheme cuda"
    local outb="${D}/${label}_batch.hdf" outr="${D}/${label}_ref.hdf"

    echo ">> [$(date +%T)] ${label}: BATCHED (MIFIR_COH_BATCH=1, cuda)"
    MIFIR_COH_BATCH=1 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $cmn $FIR_ARGS \
        --output "${outb}" > "${D}/${label}_batch.log" 2>&1
    echo "   exit=$?"; grep -E "Coherent combine|batching not" "${D}/${label}_batch.log" | head -1

    echo ">> [$(date +%T)] ${label}: REFERENCE (MIFIR_COH_BATCH=0, cuda)"
    MIFIR_COH_BATCH=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $cmn $FIR_ARGS \
        --output "${outr}" > "${D}/${label}_ref.log" 2>&1
    echo "   exit=$?"

    echo ">> [$(date +%T)] ${label}: identical-trigger gate"
    if [ -s "${outb}" ] && [ -s "${outr}" ]; then
        python3 ${HERE}/compare_triggers_identical.py \
            --a "${outr}" --b "${outb}" --label "ndet-${label}" --require-nonempty
        [ $? -ne 0 ] && GATE=1
    else
        echo "   FAIL: missing output (batch=$(stat -c%s "${outb}" 2>/dev/null||echo 0) ref=$(stat -c%s "${outr}" 2>/dev/null||echo 0))"
        echo "   --- batch tail ---"; tail -15 "${D}/${label}_batch.log"
        GATE=1
    fi
}

run_ab single "--instruments H1 --fake-strain H1:zeroNoise --channel-name H1:FAKE" 1
run_ab three  "--instruments H1 L1 V1 --fake-strain H1:zeroNoise L1:zeroNoise V1:zeroNoise --channel-name H1:FAKE L1:FAKE V1:FAKE" 2

echo "================ done: $(date)  (gate=${GATE}) ================"
echo "work: ${D}"
exit ${GATE}
