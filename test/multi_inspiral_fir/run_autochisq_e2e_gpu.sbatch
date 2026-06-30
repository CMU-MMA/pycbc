#!/bin/bash
# GPU end-to-end gate for the cheap auto-chi-square veto on the BATCHED CUDA path
# (the production path): exercises coherent_batch.auto_chisq_tile's on-device SNR
# window gather + the --newsnr-threshold cut. Runs the FIR search under CUDA with
# the auto-chi-square veto and checks the injection recovers, the auto-chi-square
# column is populated and matches the brute autochisq, and the cut keeps the
# injection while removing weak triggers. (The decisive V1-saturation veto is the
# analysis O3 run.) Needs the autocorr bank from run_autochisq_e2e.sbatch.
#
# Submit:  sbatch test/multi_inspiral_fir/run_autochisq_e2e_gpu.sbatch
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH -t 01:30:00
#SBATCH -J mifir_autochisq_gpu
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH --mem 32G
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/autochisq_gpu_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/autochisq_gpu_%j.log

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
EVENT=1187008882; SR=2048; FLOW=45
RA="3.44527994344"; DEC="-0.408407044967"; PSD_MODEL=aLIGOZeroDetHighPower
GPS_START=$((EVENT-512)); GPS_END=$((EVENT+512))
TRIG_START=$((GPS_START+256)); TRIG_END=$((GPS_END-256))
AC_BANK=${D}/ratio_bank_ac.hdf
AUTOCHI="--autochi-number-points 50 --autochi-stride 2 --autochi-two-phase"

echo "================ node: $(hostname)  date: $(date) ================"
rc=0
[ -f "${AC_BANK}" ] || { echo "ERROR: ${AC_BANK} missing (run run_autochisq_e2e.sbatch first)"; exit 1; }

echo ">> [$(date +%T)] Creating injection"
python3 ${REPO}/bin/pycbc_create_injections --config-files ${HERE}/injection.ini \
    --ninjections 1 --output-file ${D}/injection.hdf --force || { echo "ERROR: injection"; exit 1; }

COMMON="--instruments H1 L1 --projection standard \
  --trigger-time ${EVENT} --ra ${RA} --dec ${DEC} \
  --gps-start-time ${GPS_START} --gps-end-time ${GPS_END} \
  --trig-start-time ${TRIG_START} --trig-end-time ${TRIG_END} \
  --fake-strain H1:zeroNoise L1:zeroNoise --channel-name H1:FAKE L1:FAKE \
  --injection-file ${D}/injection.hdf \
  --approximant TaylorF2 --order -1 --low-frequency-cutoff ${FLOW} --sample-rate ${SR} \
  --segment-length 256 --segment-start-pad 111 --segment-end-pad 17 \
  --psd-model ${PSD_MODEL} --strain-high-pass 25 --pad-data 8 \
  --sngl-snr-threshold 3.0 --nifo-sngl-snr-threshold 2 --coinc-threshold 0.0 \
  --cluster-method window --cluster-window 0.1 ${AUTOCHI} --chisq-bins 16"

rm -f "${D}/brute_ac.hdf" "${D}/fir_ac_gpu_nocut.hdf" "${D}/fir_ac_gpu_cut.hdf"

echo ">> [$(date +%T)] Brute (cpu, autochisq)"
python3 ${REPO}/bin/pycbc_multi_inspiral $COMMON --processing-scheme cpu \
    --bank-file ${D}/fine_bank.hdf --output ${D}/brute_ac.hdf || { echo "ERROR: brute"; rc=1; }

echo ">> [$(date +%T)] FIR (CUDA batched, auto-chisq, NO cut)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON --processing-scheme cuda \
    --bank-file ${AC_BANK} --fir-length 4096 --batch-size 64 \
    --newsnr-threshold 0 --output ${D}/fir_ac_gpu_nocut.hdf --verbose 2>&1 \
    | tee "${D}/fir_ac_gpu.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "ERROR: FIR-cuda nocut"; rc=1; }
grep -q "FIR batch tile" "${D}/fir_ac_gpu.log" || { echo "ERROR: FIR-cuda did not use the batched GPU path"; rc=1; }

echo ">> [$(date +%T)] FIR (CUDA batched, auto-chisq, --newsnr-threshold 6)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON --processing-scheme cuda \
    --bank-file ${AC_BANK} --fir-length 4096 --batch-size 64 \
    --newsnr-threshold 6 --output ${D}/fir_ac_gpu_cut.hdf || { echo "ERROR: FIR-cuda cut"; rc=1; }

echo ">> [$(date +%T)] ===== GATE: auto-chisq veto on the batched CUDA path ====="
python3 - "$D" <<'PY' || { echo "GATE FAILED"; rc=1; }
import sys, h5py, numpy as np
D = sys.argv[1]
def loud(path):
    with h5py.File(path, 'r') as f:
        g = f['network']; coh = g['coherent_snr'][:]
        if len(coh) == 0: raise SystemExit(f"{path}: no triggers")
        i = int(np.argmax(coh))
        o = dict(n=len(coh), coh=float(coh[i]), rew=float(g['reweighted_snr'][i]))
        for ifo in ('H1', 'L1'):
            eid = g[f'{ifo}_event_id'][i]
            j = int(np.flatnonzero(f[ifo]['event_id'][:] == eid)[0])
            o[f'{ifo}_auto'] = float(f[ifo]['auto_chisq'][j])
        return o
b = loud(f"{D}/brute_ac.hdf"); nc = loud(f"{D}/fir_ac_gpu_nocut.hdf"); ct = loud(f"{D}/fir_ac_gpu_cut.hdf")
for who, d in (('brute   ', b), ('CUDA nocut', nc), ('CUDA cut6 ', ct)):
    print(f"  {who}: n={d['n']} coh={d['coh']:.3f} rew={d['rew']:.3f} "
          f"H1auto={d['H1_auto']:.3f} L1auto={d['L1_auto']:.3f}")
ok = True
for who, d in (('nocut', nc), ('cut', ct)):
    if abs(d['coh'] - b['coh']) / b['coh'] > 0.02:
        print(f"  FAIL: {who} coherent SNR off"); ok = False
for ifo in ('H1', 'L1'):
    if nc[f'{ifo}_auto'] == 0.0:
        print(f"  FAIL: CUDA {ifo} auto-chisq is 0 (stub)"); ok = False
    dd = abs(nc[f'{ifo}_auto'] - b[f'{ifo}_auto'])
    if dd > 1.5 and dd / max(b[f'{ifo}_auto'], 1e-6) > 0.15:
        print(f"  FAIL: CUDA {ifo} auto-chisq {nc[f'{ifo}_auto']:.3f} vs brute {b[f'{ifo}_auto']:.3f}"); ok = False
if ct['n'] > nc['n']:
    print(f"  FAIL: cut produced more triggers"); ok = False
if abs(ct['coh'] - nc['coh']) > 1e-3:
    print(f"  FAIL: cut dropped the injection"); ok = False
print(f"  newsnr cut removed {nc['n'] - ct['n']} of {nc['n']}; injection survives")
print("  batched auto-chisq gate:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
