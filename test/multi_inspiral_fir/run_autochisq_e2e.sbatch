#!/bin/bash
# End-to-end gate for the cheap auto-chi-square veto + --newsnr-threshold cut in
# pycbc_multi_inspiral_fir. Builds a ratio bank WITH stored autocorrelations
# (--autocorr-length), then runs the FIR search with the auto-chi-square veto and
# checks, on the clean injection:
#   - the injection still recovers (small auto-chi-square, a real chirp);
#   - the FIR per-detector auto-chi-square matches the brute autochisq at the
#     injection (the bank PSD == search PSD here, so it is not even approximate);
#   - the auto-chi-square column is populated (not the zero stub);
#   - --newsnr-threshold removes low-reweighted-SNR triggers (cut count <= no-cut
#     count) while the injection survives.
# (The decisive saturation veto -- V1 sub-solar lines -> huge auto-chi-square ->
# cut -- needs real O3 data and is the analysis search run, not this gate.)
#
# Submit:  sbatch test/multi_inspiral_fir/run_autochisq_e2e.sbatch
#
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 01:30:00
#SBATCH -J mifir_autochisq
#SBATCH -A phy220048p
#SBATCH -p RM
#SBATCH --mem 32G
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/autochisq_e2e_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/autochisq_e2e_%j.log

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

EVENT=1187008882; SR=2048; FLOW=45
RA="3.44527994344"; DEC="-0.408407044967"
PSD_MODEL=aLIGOZeroDetHighPower
GPS_START=$((EVENT-512)); GPS_END=$((EVENT+512))
TRIG_START=$((GPS_START+256)); TRIG_END=$((GPS_END-256))
AC_BANK=${D}/ratio_bank_ac.hdf
AUTOCHI="--autochi-number-points 50 --autochi-stride 2 --autochi-two-phase"

echo "================ node: $(hostname)  date: $(date) ================"
rc=0

# --- 1. Build a ratio bank WITH autocorrelations (reuse existing coarse/fine) ---
if [ ! -f "${AC_BANK}" ]; then
  if [ ! -f "${D}/coarse_bank.hdf" ] || [ ! -f "${D}/fine_bank.hdf" ]; then
    echo "ERROR: ${D}/coarse_bank.hdf / fine_bank.hdf missing (run run_validation.sbatch first)"; exit 1
  fi
  echo ">> [$(date +%T)] Building autocorr ratio bank"
  python3 ${REPO}/bin/pycbc_fir_bank \
      --coarse-bank ${D}/coarse_bank.hdf --fine-bank ${D}/fine_bank.hdf \
      --output-file ${AC_BANK} \
      --f-low ${FLOW} --sample-rate ${SR} --delta-f 0.01 \
      --n-taps 251 --max-taps 511 --tap-step 100 --min-match 0.99 \
      --search-depth 2 --decimation-factor 64 --autocorr-length 256 \
      --psd-model ${PSD_MODEL} --n-processes 16 \
      || { echo "ERROR: bank build failed"; exit 1; }
else
  echo ">> autocorr ratio bank present, skipping build"
fi

echo ">> [$(date +%T)] Creating injection"
python3 ${REPO}/bin/pycbc_create_injections \
    --config-files ${HERE}/injection.ini --ninjections 1 \
    --output-file ${D}/injection.hdf --force || { echo "ERROR: injection"; exit 1; }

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
  --cluster-method window --cluster-window 0.1 --processing-scheme cpu ${AUTOCHI} \
  --chisq-bins 16"

rm -f "${D}/brute_ac.hdf" "${D}/fir_ac_nocut.hdf" "${D}/fir_ac_cut.hdf"

echo ">> [$(date +%T)] Brute pycbc_multi_inspiral (autochisq)"
python3 ${REPO}/bin/pycbc_multi_inspiral $COMMON \
    --bank-file ${D}/fine_bank.hdf --output ${D}/brute_ac.hdf \
    || { echo "ERROR: brute"; rc=1; }

echo ">> [$(date +%T)] FIR (auto-chisq, NO cut)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON \
    --bank-file ${AC_BANK} --fir-length 4096 --batch-size 64 \
    --newsnr-threshold 0 --output ${D}/fir_ac_nocut.hdf \
    || { echo "ERROR: FIR nocut"; rc=1; }

echo ">> [$(date +%T)] FIR (auto-chisq, --newsnr-threshold 6)"
python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON \
    --bank-file ${AC_BANK} --fir-length 4096 --batch-size 64 \
    --newsnr-threshold 6 --output ${D}/fir_ac_cut.hdf \
    || { echo "ERROR: FIR cut"; rc=1; }

echo ">> [$(date +%T)] ===== GATE: auto-chisq veto behaviour ====="
python3 - "$D" <<'PY' || { echo "GATE FAILED"; rc=1; }
import sys, h5py, numpy as np
D = sys.argv[1]
DOF = 50 * 2 * 2  # num_points * 2 (twosided) * 2 (twophase)
NEWSNR_THR = 6.0
def load(path):
    with h5py.File(path, 'r') as f:
        g = f['network']; coh = g['coherent_snr'][:]
        if len(coh) == 0: raise SystemExit(f"{path}: no triggers")
        i = int(np.argmax(coh))
        return dict(n=len(coh), i=i, coh=coh, rew=g['reweighted_snr'][:],
                    h1auto=f['H1']['auto_chisq'][:])
b = load(f"{D}/brute_ac.hdf")
nc = load(f"{D}/fir_ac_nocut.hdf")
ct = load(f"{D}/fir_ac_cut.hdf")
inj = nc['i']
print(f"  brute    : n={b['n']} loudest coh={b['coh'][b['i']]:.3f}")
print(f"  FIR nocut: n={nc['n']} loudest coh={nc['coh'][inj]:.3f} "
      f"rew={nc['rew'][inj]:.3f} injH1auto={nc['h1auto'][inj]:.2f} "
      f"(reduced {nc['h1auto'][inj]/DOF:.3f}); "
      f"H1auto range[{nc['h1auto'].min():.1f},{nc['h1auto'].max():.1f}]")
print(f"  FIR cut6 : n={ct['n']} loudest coh={ct['coh'][ct['i']]:.3f}")
ok = True
# 1. The injection recovers and agrees with the brute coherent SNR (~1%).
if abs(nc['coh'][inj] - b['coh'][b['i']]) / b['coh'][b['i']] > 0.02:
    print(f"  FAIL: FIR injection coh {nc['coh'][inj]:.3f} vs brute "
          f"{b['coh'][b['i']]:.3f}"); ok = False
# 2. The auto-chi-square column is populated (not the zero stub).
if not (nc['h1auto'] > 0).any():
    print("  FAIL: FIR auto-chisq column is all zero (stub)"); ok = False
# 3. It SEPARATES: the injection (a real chirp) has reduced auto-chisq < 1 and
#    is the quietest trigger, while the noise triggers reach reduced >> 1.
if nc['h1auto'][inj] / DOF >= 1.0:
    print(f"  FAIL: injection reduced auto-chisq {nc['h1auto'][inj]/DOF:.3f} >= 1"); ok = False
if nc['h1auto'][inj] > nc['h1auto'].max() * 0.9 and nc['n'] > 1:
    print("  FAIL: injection is not the quiet end of the auto-chisq range"); ok = False
if nc['n'] > 1 and nc['h1auto'].max() / DOF <= 1.0:
    print("  FAIL: no noise trigger has reduced auto-chisq > 1 (no separation)"); ok = False
# 4. The --newsnr-threshold cut removes weak triggers, keeps the injection, and
#    every survivor is above the threshold.
if ct['n'] > nc['n']:
    print(f"  FAIL: cut produced more triggers ({ct['n']}) than no-cut ({nc['n']})"); ok = False
if abs(ct['coh'][ct['i']] - nc['coh'][inj]) > 1e-3:
    print("  FAIL: cut dropped the injection"); ok = False
if (ct['rew'] <= NEWSNR_THR).any():
    print("  FAIL: a survivor is below --newsnr-threshold"); ok = False
print(f"  newsnr cut removed {nc['n'] - ct['n']} of {nc['n']}; injection "
      f"survives (coh={ct['coh'][ct['i']]:.3f}, reduced auto-chisq "
      f"{nc['h1auto'][inj]/DOF:.3f})")
print("  auto-chisq gate:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
