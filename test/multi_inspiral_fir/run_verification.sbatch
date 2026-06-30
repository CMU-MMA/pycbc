#!/bin/bash
# Pipeline-verification harness for pycbc_multi_inspiral_fir: runs the search on
# Gaussian fake noise + injections and makes diagnostic + efficiency plots, so
# the de-chirp recovery and the signal-consistency vetoes can be SEEN to work.
#
#   PART 1 (diagnostics): Gaussian noise + ONE loud injection, FIR + brute, all
#     triggers kept (--newsnr-threshold 0) -> plot_verification.py:
#       A recovery (FIR vs brute coherent SNR), B veto separation (reduced chi^2
#       vs coherent SNR), C reweight, D --newsnr-threshold sweep.
#   PART 2 (efficiency): Gaussian noise + 12 injections at a range of distances,
#     FIR -> plot_efficiency.py: recovered coherent SNR vs expected (1/distance).
#
# Submit:  sbatch test/multi_inspiral_fir/run_verification.sbatch
# Plots land in $MIFIR_DIR (default scratch/mifir): verify_diag.png, verify_eff.png
#
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J mifir_verify
#SBATCH -A phy220048p
#SBATCH -p RM
#SBATCH --mem 32G
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/verify_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/verify_%j.log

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
PY=python3
EVENT=1187008882; SR=2048; FLOW=45
RA="3.44527994344"; DEC="-0.408407044967"; PSD_MODEL=aLIGOZeroDetHighPower
GPS_START=$((EVENT-512)); GPS_END=$((EVENT+512))
TRIG_START=$((GPS_START+256)); TRIG_END=$((GPS_END-256))
AC_BANK=${D}/ratio_bank_ac.hdf
AUTOCHI="--autochi-number-points 50 --autochi-stride 2 --autochi-two-phase"
# Gaussian colored noise, independent per detector (distinct seeds).
NOISE="--fake-strain H1:${PSD_MODEL} L1:${PSD_MODEL} \
  --fake-strain-seed H1:1234 L1:5678 --channel-name H1:FAKE L1:FAKE"

echo "================ node: $(hostname)  date: $(date) ================"
rc=0
[ -f "${AC_BANK}" ] || { echo "ERROR: ${AC_BANK} missing (run run_autochisq_e2e.sbatch first)"; exit 1; }

BASE="--instruments H1 L1 --projection standard \
  --trigger-time ${EVENT} --ra ${RA} --dec ${DEC} \
  --gps-start-time ${GPS_START} --gps-end-time ${GPS_END} \
  --trig-start-time ${TRIG_START} --trig-end-time ${TRIG_END} ${NOISE} \
  --approximant TaylorF2 --order -1 --low-frequency-cutoff ${FLOW} --sample-rate ${SR} \
  --segment-length 256 --segment-start-pad 111 --segment-end-pad 17 \
  --psd-model ${PSD_MODEL} --strain-high-pass 25 --pad-data 8 \
  --sngl-snr-threshold 4.0 --nifo-sngl-snr-threshold 2 --coinc-threshold 0.0 \
  --cluster-method window --cluster-window 0.1 --processing-scheme cpu ${AUTOCHI}"

# ---------------- PART 1: diagnostics (single loud injection) ----------------
echo ">> [$(date +%T)] PART 1: diagnostics injection"
$PY ${REPO}/bin/pycbc_create_injections --config-files ${HERE}/injection.ini \
    --ninjections 1 --output-file ${D}/inj_diag.hdf --force || { echo "ERROR: inj"; exit 1; }

echo ">> [$(date +%T)] FIR (Gaussian noise + injection, no cut)"
$PY ${REPO}/bin/pycbc_multi_inspiral_fir $BASE --injection-file ${D}/inj_diag.hdf \
    --bank-file ${AC_BANK} --fir-length 4096 --batch-size 64 \
    --chisq-bins 16 --newsnr-threshold 0 --output ${D}/fir_verify.hdf \
    || { echo "ERROR: FIR diag"; rc=1; }

echo ">> [$(date +%T)] Brute (same)"
$PY ${REPO}/bin/pycbc_multi_inspiral $BASE --injection-file ${D}/inj_diag.hdf \
    --bank-file ${D}/fine_bank.hdf --chisq-bins 16 --output ${D}/brute_verify.hdf \
    || { echo "ERROR: brute diag"; rc=1; }

echo ">> [$(date +%T)] plotting diagnostics"
$PY ${HERE}/plot_verification.py --fir ${D}/fir_verify.hdf \
    --brute ${D}/brute_verify.hdf --out ${D}/verify_diag.png || rc=1

# ---------------- PART 2: efficiency (12 injections, varied distance) --------
echo ">> [$(date +%T)] PART 2: efficiency injections"
$PY ${REPO}/bin/pycbc_create_injections --config-files ${HERE}/injections_efficiency.ini \
    --ninjections 12 --output-file ${D}/inj_eff.hdf --force || { echo "ERROR: inj eff"; rc=1; }

echo ">> [$(date +%T)] FIR (Gaussian noise + 12 injections)"
$PY ${REPO}/bin/pycbc_multi_inspiral_fir $BASE --injection-file ${D}/inj_eff.hdf \
    --bank-file ${AC_BANK} --fir-length 4096 --batch-size 64 \
    --newsnr-threshold 0 --output ${D}/fir_eff.hdf || { echo "ERROR: FIR eff"; rc=1; }

echo ">> [$(date +%T)] plotting efficiency"
$PY ${HERE}/plot_efficiency.py --fir ${D}/fir_eff.hdf \
    --injection ${D}/inj_eff.hdf --out ${D}/verify_eff.png || rc=1

echo "================ done: $(date)  (exit ${rc}) ================"
echo "Plots: ${D}/verify_diag.png  ${D}/verify_eff.png"
exit ${rc}
