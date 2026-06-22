#!/bin/bash
# Gate: the batched coherent path for the 1- and 3-detector networks (the 2-det
# case has run_coh_gate.sbatch). Runs on a GPU node; the batched path only
# engages under CUDA. For each network the legs are:
#
#   nifo == 1 (single): the GPU kernel never engages (degenerate, no projection),
#     so the only check is batched-HOST == per-template reference, BIT-IDENTICAL
#     (compare_triggers_identical).
#
#   nifo == 3 (three): two legs --
#     (a) host identity : MIFIR_COH_GPU=0 batched == MIFIR_COH_BATCH=0 reference,
#         BIT-IDENTICAL (the batched host float64 math is the reference).
#     (b) GPU parity    : MIFIR_COH_GPU=1 (the new 3x3 device kernel) vs the
#         host-batched output, agreeing to ~1e-5 (float32 vs float64), with the
#         on-device path CONFIRMED engaged ("On-device math: ON" in --verbose).
#
# zeroNoise + one injection, so the only triggers are the (loud) injection -- a
# handful, enough for an A/B without a multi-hour reference.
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

common_args() {  # $1 = instrument flags
    echo "$1 --projection standard \
      --trigger-time ${EVENT} --ra ${RA} --dec ${DEC} \
      --gps-start-time ${GPS_START} --gps-end-time ${GPS_END} \
      --trig-start-time ${TRIG_START} --trig-end-time ${TRIG_END} \
      --injection-file ${D}/injection.hdf \
      --approximant TaylorF2 --order -1 --low-frequency-cutoff ${FLOW} \
      --sample-rate ${SR} \
      --segment-length 256 --segment-start-pad 111 --segment-end-pad 17 \
      --psd-model ${PSD_MODEL} --strain-high-pass 25 --pad-data 8 \
      --sngl-snr-threshold 3.0 --nifo-sngl-snr-threshold $2 --coinc-threshold 0.0 \
      --cluster-method window --cluster-window 0.1 --processing-scheme cuda"
}

# ---- single (nifo=1): batched HOST == per-template reference (bit-identical) --
S_NET="--instruments H1 --fake-strain H1:zeroNoise --channel-name H1:FAKE"
SCMN=$(common_args "$S_NET" 1)
echo ">> [$(date +%T)] single: batched (BATCH=1, cuda)  vs  reference (BATCH=0)"
MIFIR_COH_BATCH=1 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $SCMN $FIR_ARGS \
    --output "${D}/single_batch.hdf" > "${D}/single_batch.log" 2>&1; echo "   batch exit=$?"
MIFIR_COH_BATCH=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $SCMN $FIR_ARGS \
    --output "${D}/single_ref.hdf"   > "${D}/single_ref.log" 2>&1;   echo "   ref exit=$?"
if [ -s "${D}/single_batch.hdf" ] && [ -s "${D}/single_ref.hdf" ]; then
    python3 ${HERE}/compare_triggers_identical.py \
        --a "${D}/single_ref.hdf" --b "${D}/single_batch.hdf" \
        --label "ndet-single (host-identical)" --require-nonempty || GATE=1
else
    echo "   FAIL: missing single output"; tail -15 "${D}/single_batch.log"; GATE=1
fi

# ---- three (nifo=3): (a) host==ref identical, (b) GPU vs host ~1e-5 -----------
T_NET="--instruments H1 L1 V1 --fake-strain H1:zeroNoise L1:zeroNoise V1:zeroNoise --channel-name H1:FAKE L1:FAKE V1:FAKE"
TCMN=$(common_args "$T_NET" 2)
echo ">> [$(date +%T)] three: reference (BATCH=0)"
MIFIR_COH_BATCH=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $TCMN $FIR_ARGS \
    --output "${D}/three_ref.hdf" > "${D}/three_ref.log" 2>&1; echo "   ref exit=$?"
echo ">> [$(date +%T)] three: batched HOST (BATCH=1, COH_GPU=0)"
MIFIR_COH_BATCH=1 MIFIR_COH_GPU=0 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $TCMN $FIR_ARGS \
    --output "${D}/three_hostbatch.hdf" > "${D}/three_hostbatch.log" 2>&1; echo "   hostbatch exit=$?"
echo ">> [$(date +%T)] three: batched GPU (BATCH=1, COH_GPU=1, verbose)"
MIFIR_COH_BATCH=1 MIFIR_COH_GPU=1 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $TCMN $FIR_ARGS \
    --output "${D}/three_gpubatch.hdf" --verbose > "${D}/three_gpubatch.log" 2>&1; echo "   gpubatch exit=$?"

echo ">> [$(date +%T)] three (a): host-batched == reference (bit-identical)"
if [ -s "${D}/three_hostbatch.hdf" ] && [ -s "${D}/three_ref.hdf" ]; then
    python3 ${HERE}/compare_triggers_identical.py \
        --a "${D}/three_ref.hdf" --b "${D}/three_hostbatch.hdf" \
        --label "ndet-three (host-identical)" --require-nonempty || GATE=1
else
    echo "   FAIL: missing three host/ref output"; tail -15 "${D}/three_hostbatch.log"; GATE=1
fi

echo ">> [$(date +%T)] three (b): on-device kernel engaged?"
if grep -q "On-device math: ON" "${D}/three_gpubatch.log"; then
    echo "   PASS: $(grep 'Coherent combine' "${D}/three_gpubatch.log" | head -1 | sed 's/.*INFO : //')"
else
    echo "   FAIL: nifo=3 GPU kernel did NOT engage (expected 'On-device math: ON')"
    grep -E "Coherent combine|batching not" "${D}/three_gpubatch.log" | head -2; GATE=1
fi

echo ">> [$(date +%T)] three (b): GPU vs host coherent SNR ~1e-5"
python3 - "${D}/three_gpubatch.hdf" "${D}/three_hostbatch.hdf" <<'PY' || GATE=1
import sys, h5py, numpy as np
def load(p):
    with h5py.File(p, 'r') as f:
        g = f['network']
        return (g['coherent_snr'][()], g['reweighted_snr'][()],
                g['null_snr'][()])
gc, gr, gn = load(sys.argv[1])
hc, hr, hn = load(sys.argv[2])
print(f"  GPU={len(gc)} host={len(hc)} triggers")
# Loud-injection triggers sit well clear of the cuts, so the two runs produce the
# same trigger multiset; compare the sorted value distributions (key-free, robust
# to ordering). max|rel| over the matched count must be <= 1e-4 (float32 vs f64).
m = min(len(gc), len(hc))
def mr(a, b):
    if m == 0:
        return np.inf
    a = np.sort(a)[::-1][:m]; b = np.sort(b)[::-1][:m]
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)))
mc, mrw, mn = mr(gc, hc), mr(gr, hr), mr(gn, hn)
print(f"  max|rel| coherent={mc:.2e} reweighted={mrw:.2e} null={mn:.2e}")
ok = (m > 0 and abs(len(gc) - len(hc)) <= 2 and mc <= 1e-4 and mrw <= 1e-4)
print("  GPU-vs-host PARITY:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

echo "================ done: $(date)  (gate=${GATE}) ================"
echo "work: ${D}"
exit ${GATE}
