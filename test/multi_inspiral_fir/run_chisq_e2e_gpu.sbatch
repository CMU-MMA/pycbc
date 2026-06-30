#!/bin/bash
# GPU end-to-end gate for the power chi-square veto: runs the FIR search on the
# BATCHED CUDA path (the production path for the Virgo/3-detector search) with
# --chisq-bins 16 and checks it reproduces the brute (CPU) baseline's coherent
# SNR, per-detector power chi-square, network chi-square AND reweighted SNR at
# the recovered injection. Confirms the on-device coherent path threads the
# host-computed chi-square correctly (the device kernel emits a chi-square==0
# reweighted SNR; the driver recomputes it with the real chi-square before
# clustering). CPU parity is covered by run_chisq_e2e.sbatch + the unit tests.
#
# Submit:  sbatch test/multi_inspiral_fir/run_chisq_e2e_gpu.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH -t 01:00:00
#SBATCH -J mifir_chisq_gpu
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH --mem 32G
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/chisq_gpu_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/chisq_gpu_%j.log

set -uo pipefail

export MAMBA_ROOT_PREFIX=/hildafs/projects/phy220048p/share/micromamba
set +u
eval "$(/hildafs/projects/phy220048p/share/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /hildafs/projects/phy220048p/share/envs/ssm_pipeline
set -u
export PYTHONPATH=/hildafs/projects/phy220048p/xhall/GitHub/pycbc:${PYTHONPATH:-}
export PYCUDA_DEFAULT_NVCC_FLAGS="-ccbin /usr/bin/gcc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO=/hildafs/projects/phy220048p/xhall/GitHub/pycbc
HERE=${REPO}/test/multi_inspiral_fir
D=${MIFIR_DIR:-/hildafs/projects/phy220048p/xhall/scratch/mifir}
mkdir -p "$D"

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
CHISQ_BINS=16

echo "================ node: $(hostname)  date: $(date) ================"
rc=0

if [ ! -f "${D}/ratio_bank.hdf" ]; then echo "ERROR: ${D}/ratio_bank.hdf missing (run run_chisq_e2e.sbatch first)"; exit 1; fi

echo ">> [$(date +%T)] Creating injection"
python3 ${REPO}/bin/pycbc_create_injections \
    --config-files ${HERE}/injection.ini --ninjections 1 \
    --output-file ${D}/injection.hdf --force \
    || { echo "ERROR: injection failed"; exit 1; }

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

rm -f "${D}/brute_chisq.hdf" "${D}/fir_chisq_gpu.hdf"

echo ">> [$(date +%T)] Brute pycbc_multi_inspiral (cpu, --chisq-bins ${CHISQ_BINS})"
python3 ${REPO}/bin/pycbc_multi_inspiral $COMMON_ARGS --processing-scheme cpu \
    --bank-file ${D}/fine_bank.hdf --chisq-bins ${CHISQ_BINS} \
    --output ${D}/brute_chisq.hdf || { echo "ERROR: brute run failed"; rc=1; }

echo ">> [$(date +%T)] FIR pycbc_multi_inspiral_fir (CUDA batched, --chisq-bins ${CHISQ_BINS})"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON_ARGS --processing-scheme cuda \
    --bank-file ${D}/ratio_bank.hdf --fir-length 4096 --batch-size 64 \
    --chisq-bins ${CHISQ_BINS} --verbose 2>&1 \
    --output ${D}/fir_chisq_gpu.hdf | tee "${D}/fir_chisq_gpu.run.log"
ec=${PIPESTATUS[0]}
[ "$ec" -eq 0 ] || { echo "ERROR: FIR-cuda run failed (exit $ec)"; rc=1; }
grep -q "FIR batch tile" "${D}/fir_chisq_gpu.run.log" || { echo "ERROR: FIR-cuda did not use the batched GPU path"; rc=1; }

echo ">> [$(date +%T)] ===== GATE: coherent SNR (FIR-CUDA vs brute) ====="
python3 ${HERE}/compare_triggers.py \
    --brute ${D}/brute_chisq.hdf --fir ${D}/fir_chisq_gpu.hdf \
    --tolerance 0.02 || { echo "GATE FAILED (coherent SNR)"; rc=1; }

echo ">> [$(date +%T)] ===== GATE: chi-square + reweighted SNR (FIR-CUDA vs brute) ====="
python3 - "${D}/brute_chisq.hdf" "${D}/fir_chisq_gpu.hdf" <<'PY' || { echo "GATE FAILED (chisq/reweighted)"; rc=1; }
import sys, h5py, numpy as np
def loud(path):
    with h5py.File(path, 'r') as f:
        g = f['network']; coh = g['coherent_snr'][:]
        if len(coh) == 0:
            raise SystemExit(f"{path}: no network triggers")
        i = int(np.argmax(coh))
        out = dict(coh=float(coh[i]), rew=float(g['reweighted_snr'][i]),
                   netchi=float(g['my_network_chisq'][i]))
        for ifo in ('H1', 'L1'):
            eid = g[f'{ifo}_event_id'][i]
            j = int(np.flatnonzero(f[ifo]['event_id'][:] == eid)[0])
            out[f'{ifo}_chisq'] = float(f[ifo]['chisq'][j])
            out[f'{ifo}_chisq_dof'] = int(f[ifo]['chisq_dof'][j])
        return out
b = loud(sys.argv[1]); r = loud(sys.argv[2])
for who, d in (('brute', b), ('FIR-CUDA', r)):
    print(f"  {who:9s}: coh={d['coh']:.4f} rew={d['rew']:.4f} netchi={d['netchi']:.4f} "
          f"H1chi={d['H1_chisq']:.4f}/dof{d['H1_chisq_dof']} "
          f"L1chi={d['L1_chisq']:.4f}/dof{d['L1_chisq_dof']}")
ok = True
# Search statistic (reweighted SNR) + coherent SNR: gated to the FIR tap
# tolerance (~1%), the same bar as the coherent-SNR gate.
for k in ('coh', 'rew'):
    if abs(r[k] - b[k]) / max(abs(b[k]), 1e-6) > 0.02:
        print(f"  FAIL: {k} rel err {abs(r[k]-b[k])/abs(b[k]):.3e} > 0.02"); ok = False
# Per-detector power chi-square: ABSOLUTE-or-relative tolerance. The chi-square
# is computed from a fresh matched filter (GPU cuFFT vs CPU FFTW, ~1e-4 float32),
# but chi-square = (sum_bins - snr^2) is a cancellation, so for a well-matched
# (small chi-square) trigger that ~1e-4 is amplified by snr^2/chisq (>100 here)
# into a ~1% RELATIVE swing at fixed ~0.05 ABSOLUTE -- exactly the regime the
# unit test guards with an absolute floor. So pass on abs(diff) < 0.2 OR rel <
# 1.5% (the dof must still match exactly).
for ifo in ('H1', 'L1'):
    d = abs(r[f'{ifo}_chisq'] - b[f'{ifo}_chisq'])
    if d > 0.2 and d / max(abs(b[f'{ifo}_chisq']), 1e-6) > 0.015:
        print(f"  FAIL: {ifo} chisq {r[f'{ifo}_chisq']:.5f} vs {b[f'{ifo}_chisq']:.5f}"); ok = False
    if r[f'{ifo}_chisq_dof'] != b[f'{ifo}_chisq_dof']:
        print(f"  FAIL: {ifo} dof {r[f'{ifo}_chisq_dof']} vs {b[f'{ifo}_chisq_dof']}"); ok = False
if abs(r['netchi'] - b['netchi']) > 0.05 and \
        abs(r['netchi'] - b['netchi']) / max(abs(b['netchi']), 1e-6) > 0.015:
    print(f"  FAIL: net chisq {r['netchi']:.5f} vs {b['netchi']:.5f}"); ok = False
print("  chisq/reweighted gate:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
