#!/bin/bash
# End-to-end gate for the power chi-square veto in pycbc_multi_inspiral_fir.
# Runs the brute baseline AND the FIR search with --chisq-bins 16 (so both
# compute the power chi-square + reweight), then checks that the FIR path
# reproduces the brute search's coherent SNR, network chi-square AND reweighted
# SNR at the recovered injection. On the clean (zeroNoise + injection) data the
# chi-square is small (a real chirp), so reweighted ~= coherent -- the point of
# this gate is to confirm the chi-square path runs end-to-end and matches brute,
# not to exercise a saturation veto (that is the GW190814/O3-triple search run).
#
# Submit:  sbatch test/multi_inspiral_fir/run_chisq_e2e.sbatch
#
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 01:00:00
#SBATCH -J mifir_chisq_e2e
#SBATCH -A phy220048p
#SBATCH -p RM
#SBATCH --mem 32G
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/chisq_e2e_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/chisq_e2e_%j.log

set -uo pipefail

export MAMBA_ROOT_PREFIX=/hildafs/projects/phy220048p/share/micromamba
set +u
eval "$(/hildafs/projects/phy220048p/share/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /hildafs/projects/phy220048p/share/envs/ssm_pipeline
set -u
export PYTHONPATH=/hildafs/projects/phy220048p/xhall/GitHub/pycbc:${PYTHONPATH:-}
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

if [ ! -f "${D}/ratio_bank.hdf" ]; then
  echo ">> [$(date +%T)] Building ratio bank"
  python3 ${REPO}/bin/pycbc_fir_bank \
      --coarse-bank ${D}/coarse_bank.hdf --fine-bank ${D}/fine_bank.hdf \
      --output-file ${D}/ratio_bank.hdf \
      --f-low ${FLOW} --sample-rate ${SR} --delta-f 0.01 \
      --n-taps 251 --max-taps 511 --tap-step 100 --min-match 0.99 \
      --search-depth 2 --decimation-factor 64 \
      --psd-model ${PSD_MODEL} --n-processes 16 \
      || { echo "ERROR: bank build failed"; exit 1; }
else
  echo ">> ratio bank already present, skipping build"
fi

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
  --cluster-method window --cluster-window 0.1 --processing-scheme cpu"

rm -f "${D}/brute_chisq.hdf" "${D}/fir_chisq.hdf"

echo ">> [$(date +%T)] Brute pycbc_multi_inspiral (--chisq-bins ${CHISQ_BINS})"
python3 ${REPO}/bin/pycbc_multi_inspiral $COMMON_ARGS \
    --bank-file ${D}/fine_bank.hdf --chisq-bins ${CHISQ_BINS} \
    --output ${D}/brute_chisq.hdf || { echo "ERROR: brute run failed"; rc=1; }

echo ">> [$(date +%T)] FIR pycbc_multi_inspiral_fir (--chisq-bins ${CHISQ_BINS})"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON_ARGS \
    --bank-file ${D}/ratio_bank.hdf --fir-length 4096 --batch-size 64 \
    --chisq-bins ${CHISQ_BINS} \
    --output ${D}/fir_chisq.hdf || { echo "ERROR: FIR run failed"; rc=1; }

echo ">> [$(date +%T)] ===== GATE: coherent SNR (FIR vs brute) ====="
python3 ${HERE}/compare_triggers.py \
    --brute ${D}/brute_chisq.hdf --fir ${D}/fir_chisq.hdf \
    --tolerance 0.02 || { echo "GATE FAILED (coherent SNR)"; rc=1; }

echo ">> [$(date +%T)] ===== GATE: chi-square + reweighted SNR (FIR vs brute) ====="
python3 - "$D" <<'PY' || { echo "GATE FAILED (chisq/reweighted)"; rc=1; }
import sys, h5py, numpy as np
D = sys.argv[1]
def loud(path):
    with h5py.File(path, 'r') as f:
        g = f['network']
        coh = g['coherent_snr'][:]
        if len(coh) == 0:
            raise SystemExit(f"{path}: no network triggers")
        i = int(np.argmax(coh))  # the recovered injection = loudest trigger
        out = dict(coh=float(coh[i]),
                   rew=float(g['reweighted_snr'][i]),
                   netchi=float(g['my_network_chisq'][i]))
        # The network<->per-detector link is the per-ifo event_id, not a time.
        for ifo in ('H1', 'L1'):
            if ifo in f and 'chisq' in f[ifo]:
                eid = g[f'{ifo}_event_id'][i]
                j = int(np.flatnonzero(f[ifo]['event_id'][:] == eid)[0])
                out[f'{ifo}_chisq'] = float(f[ifo]['chisq'][j])
                out[f'{ifo}_chisq_dof'] = int(f[ifo]['chisq_dof'][j])
        return out
b = loud(f"{D}/brute_chisq.hdf")
r = loud(f"{D}/fir_chisq.hdf")
print(f"  brute: coh={b['coh']:.4f} rew={b['rew']:.4f} "
      f"netchi={b['netchi']:.4f} H1chi={b.get('H1_chisq'):.4f} "
      f"L1chi={b.get('L1_chisq'):.4f} dof={b.get('H1_chisq_dof')}")
print(f"  FIR  : coh={r['coh']:.4f} rew={r['rew']:.4f} "
      f"netchi={r['netchi']:.4f} H1chi={r.get('H1_chisq'):.4f} "
      f"L1chi={r.get('L1_chisq'):.4f} dof={r.get('H1_chisq_dof')}")
ok = True
# Coherent SNR and reweighted SNR must agree to the FIR tap tolerance (~1%).
for k in ('coh', 'rew'):
    rel = abs(r[k] - b[k]) / max(abs(b[k]), 1e-6)
    if rel > 0.02:
        print(f"  FAIL: {k} rel err {rel:.3e} > 0.02"); ok = False
# The per-detector power chi-square (and its dof) must match the brute search
# essentially bit-for-bit -- the FIR helper IS the brute computation on the
# regenerated fine template. (The dof is template-dependent, set by pycbc's bin
# computation, so we check FIR==brute, not a fixed value.)
for ifo in ('H1', 'L1'):
    if abs(r[f'{ifo}_chisq'] - b[f'{ifo}_chisq']) > 1e-2:
        print(f"  FAIL: {ifo} chisq {r[f'{ifo}_chisq']:.5f} vs "
              f"{b[f'{ifo}_chisq']:.5f}"); ok = False
    if r[f'{ifo}_chisq_dof'] != b[f'{ifo}_chisq_dof']:
        print(f"  FAIL: {ifo} chisq dof {r[f'{ifo}_chisq_dof']} vs "
              f"{b[f'{ifo}_chisq_dof']}"); ok = False
# Network chi-square: must agree (small for the clean injection -- a real chirp).
if abs(r['netchi'] - b['netchi']) > 1e-2:
    print(f"  FAIL: net chisq {r['netchi']:.5f} vs {b['netchi']:.5f}"); ok = False
print("  chisq/reweighted gate:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
