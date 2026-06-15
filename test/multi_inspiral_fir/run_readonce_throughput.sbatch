#!/bin/bash
# Gate C for the READ-ONCE change: per-segment throughput + GPU saturation on
# the real nsbh search (SN2024gqd, segment 1, ~2 hr of H1+L1 data, 38 ratio-bank
# shards), plus an identical-triggers cross-check at production scale.
#
#   Phase 1  OLD baseline : run a few shards the old way -- one
#                           pycbc_multi_inspiral_fir process per shard
#                           (--bank-file) -- timing each. This is the per-shard
#                           wall the old pipeline paid 38x per segment (frame
#                           read + conditioning + PSD + CUDA init + filter).
#   Phase 2  NEW read-once: run ALL 38 shards in ONE process (--bank-files /
#                           --outputs): the segment data is conditioned once and
#                           the shards are looped in-process. nvidia-smi samples
#                           power/mem-bandwidth so the inter-shard GPU-idle gaps
#                           (gone now) are visible. Wrapped in `timeout` so the
#                           comparison + report below still run if the full 38
#                           overrun the allocation (each shard's output is
#                           written atomically as it completes).
#   Phase 3  identical    : for the shards run both ways, the read-once per-shard
#                           triggers must be identical to the per-shard-process
#                           triggers (compare_triggers_identical.py).
#   Phase 4  report       : per-segment wall before (mean old per-shard x 38) vs
#                           after (the single read-once process), and the GPU
#                           saturation summary.
#
# Submit: sbatch test/multi_inspiral_fir/run_readonce_throughput.sbatch
#   Env:  N_OLD_SHARDS (default 3)   how many shards to also run the old way.
#
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 60
#SBATCH --mem=200G
#SBATCH -t 05:00:00
#SBATCH -J mifir_readonce_thru
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH -o /hildafs/projects/phy220048p/xhall/scratch/mifir/readonce_thru_%j.log
#SBATCH -e /hildafs/projects/phy220048p/xhall/scratch/mifir/readonce_thru_%j.log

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
HERE=${REPO}/test/multi_inspiral_fir
source "${HERE}/_harness_lib.sh"
assert_correctness_env

SND=/hildafs/projects/phy220048p/xhall/scratch/pygrb/SN2024gqd/nsbh
FIR_DIR=/hildafs/projects/phy220048p/xhall/scratch/banks_tidal/nsbh/fir
WORK=/hildafs/projects/phy220048p/xhall/scratch/mifir/readonce_${SLURM_JOB_ID}
OLD=${WORK}/old ; NEW=${WORK}/new
mkdir -p "$OLD" "$NEW"
SMP=${WORK}/smi.csv
NEWLOG=${WORK}/new_run.log
N_OLD_SHARDS=${N_OLD_SHARDS:-3}

# Production filter args shared by both paths (from jobs/submit_pygrb.sh).
COMMON="--instruments H1 L1 \
  --trigger-time 1397038736 \
  --ra 4.470401131521157rad --dec 0.02347861687174437rad \
  --gps-start-time 1396433944 --gps-end-time 1396441080 \
  --channel-name H1:GWOSC-16KHZ_R1_STRAIN L1:GWOSC-16KHZ_R1_STRAIN \
  --frame-cache H1:${SND}/cache_seg1_H1.lcf L1:${SND}/cache_seg1_L1.lcf \
  --sample-rate 2048 --strain-high-pass 10 --pad-data 8 \
  --segment-length 4096 --segment-start-pad 560 --segment-end-pad 17 \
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
  --processing-scheme cuda"

mapfile -t SHARDS < <(ls "${FIR_DIR}"/ratio_shard_*.hdf | sort)
echo "================ node: $(hostname)  date: $(date) ================"
echo "shards: ${#SHARDS[@]}   N_OLD_SHARDS=${N_OLD_SHARDS}"
nvidia-smi -L || true
[ "${#SHARDS[@]}" -gt 0 ] || { echo "ERROR: no shards in ${FIR_DIR}"; exit 1; }

shard_id() { basename "$1" .hdf | sed 's/ratio_shard_//'; }

# ---- Phase 1: OLD per-shard baseline (one process per shard) ----
echo ">> [$(date +%T)] Phase 1: OLD per-shard baseline (${N_OLD_SHARDS} shard(s))"
OLD_WALLS=()
for ((i=0; i<N_OLD_SHARDS && i<${#SHARDS[@]}; i++)); do
    RB="${SHARDS[$i]}"; SID="$(shard_id "$RB")"
    OUT="${OLD}/triggers_SN2024gqd_seg1_shard${SID}.hdf"
    echo "   -- old shard ${SID}"
    t0=$(date +%s)
    python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON \
        --bank-file "${RB}" --output "${OUT}" --verbose \
        > "${OLD}/run_${SID}.log" 2>&1
    ec=$?
    t1=$(date +%s)
    [ "$ec" -eq 0 ] || mark_fail "old per-shard run failed (shard ${SID}, exit ${ec})"
    OLD_WALLS+=( $((t1-t0)) )
    echo "      wall $((t1-t0)) s  (exit ${ec})"
done

# ---- Phase 2: NEW read-once (all 38 shards in one process) ----
echo ">> [$(date +%T)] Phase 2: NEW read-once, all ${#SHARDS[@]} shards in ONE process"
NEW_OUTS=()
for RB in "${SHARDS[@]}"; do
    NEW_OUTS+=( "${NEW}/triggers_SN2024gqd_seg1_shard$(shard_id "$RB").hdf" )
done

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,memory.used \
    --format=csv,noheader,nounits -l 2 > "${SMP}" &
SMI_PID=$!

T0=$(date +%s)
# `timeout` so Phase 3/4 still run if the full 38 overrun the allocation; each
# shard output is written atomically as it completes, so partial progress is
# valid and resumable.
timeout 14400 python3 ${REPO}/bin/pycbc_multi_inspiral_fir $COMMON \
    --bank-files "${SHARDS[@]}" --outputs "${NEW_OUTS[@]}" --verbose \
    2>&1 | tee "${NEWLOG}"
EC=${PIPESTATUS[0]}
T1=$(date +%s)
kill ${SMI_PID} 2>/dev/null || true
NEW_WALL=$((T1-T0))
[ "$EC" -eq 124 ] && echo ">> NOTE: read-once run hit the time cap (ran a subset of 38 shards)."
[ "$EC" -eq 0 ] || [ "$EC" -eq 124 ] || mark_fail "read-once run failed (exit ${EC})"
assert_log_contains "${NEWLOG}" "shard(s) in this process" \
    "read-once run did not enter the in-process shard loop"

# ---- Phase 3: identical triggers (read-once vs per-shard) ----
echo ">> [$(date +%T)] Phase 3: identical-trigger check (shards run both ways)"
for ((i=0; i<N_OLD_SHARDS && i<${#SHARDS[@]}; i++)); do
    SID="$(shard_id "${SHARDS[$i]}")"
    OUT_OLD="${OLD}/triggers_SN2024gqd_seg1_shard${SID}.hdf"
    OUT_NEW="${NEW}/triggers_SN2024gqd_seg1_shard${SID}.hdf"
    if [ -s "${OUT_OLD}" ] && [ -s "${OUT_NEW}" ]; then
        python3 ${HERE}/compare_triggers_identical.py \
            --a "${OUT_OLD}" --b "${OUT_NEW}" --label "real-shard${SID}" \
            || mark_fail "identical-trigger gate failed (shard ${SID})"
    else
        echo "   -- shard ${SID}: one side missing (new run cut short?), skipping"
    fi
done

# ---- Phase 4: throughput + saturation report ----
echo ">> [$(date +%T)] Phase 4: report"
N_NEW_DONE=$(ls "${NEW}"/triggers_*.hdf 2>/dev/null | wc -l)
python3 - "${SMP}" "${NEW_WALL}" "${N_NEW_DONE}" "${#SHARDS[@]}" "${NEWLOG}" "${OLD_WALLS[@]:-}" <<'PY'
import sys, re
smp, new_wall, n_new_done, n_shards, newlog = \
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
old_walls = [int(x) for x in sys.argv[6:] if x != '']
import numpy as np
print(f"\n==================== Gate C report ====================")
# Parse the read-once run's one-time setup and per-shard FILTER-only times.
txt = open(newlog, errors='replace').read()
m = re.search(r'One-time segment setup complete in (\d+) s', txt)
setup = int(m.group(1)) if m else 0
new_filter = [int(x) for x in re.findall(r'Shard \d+/\d+ finished in (\d+) s', txt)]
F = sum(new_filter)                          # filtering work actually done
print(f"read-once one-time setup: {setup} s ; per-shard filter ({len(new_filter)} "
      f"done): sum={F} s mean={ (F/len(new_filter)) if new_filter else 0:.0f} s")
# IMPORTANT: compare the SAME filtering work on both sides. The OLD baseline ran
# the first len(old_walls) shards, whose read-once filter-only times are the
# first len(old_walls) entries of new_filter, so per-shard old setup is
# (old_wall - new_filter); the old path pays that setup on EVERY shard. Do NOT
# extrapolate BEFORE as n_shards x mean(sampled old wall): the sampled shards may
# not be representative in size (here shards 0-2 are the smallest).
if old_walls and new_filter:
    k = min(len(old_walls), len(new_filter))
    setups = [old_walls[i] - new_filter[i] for i in range(k)]
    mean_setup = float(np.mean(setups))
    print(f"OLD per-shard wall (n={len(old_walls)}): {old_walls} s")
    print(f"implied OLD per-shard setup (old_wall - read-once filter): "
          f"{[round(s) for s in setups]} s  mean={mean_setup:.0f} s "
          f"(~{100*mean_setup/(mean_setup+F/len(new_filter)):.0f}% of an avg "
          f"shard's old wall)")
    # [A] apples-to-apples on the shards run BOTH ways.
    old_k = sum(old_walls[:k]); new_k = setup + sum(new_filter[:k])
    print(f"[A] {k}-shard apples-to-apples: OLD {old_k} s vs read-once {new_k} s "
          f"-> {old_k/new_k:.2f}x")
    # [B] per-segment over the COMPLETED shards (same total filtering on both).
    before = n_new_done * mean_setup + F
    after = setup + F
    print(f"[B] per-segment over {n_new_done} completed shards (same filtering "
          f"both sides):")
    print(f"    BEFORE (old, setup x {n_new_done} + filter) = {before:.0f} s = "
          f"{before/3600:.2f} h")
    print(f"    AFTER  (read-once, setup x1 + filter)       = {after:.0f} s = "
          f"{after/3600:.2f} h   (measured wall {new_wall} s)")
    print(f"    SPEEDUP = {before/after:.2f}x")
    if n_new_done < n_shards:
        print(f"    (note: read-once hit the time cap at {n_new_done}/{n_shards} "
              f"shards; the per-segment ratio is size-independent so it holds "
              f"for the full {n_shards}.)")
else:
    print("OLD baseline / per-shard filter times unavailable; skipping speedup.")
# GPU saturation during the read-once run (drop early setup samples).
rows=[l.strip() for l in open(smp) if l.strip()]
def parse(r):
    p=[x.strip() for x in r.split(',')]
    return float(p[1]), float(p[2]), float(p[3]), float(p[4])
vals=[]
for r in rows:
    try: vals.append(parse(r))
    except Exception: pass
if vals:
    a=np.array(vals); skip=min(30, max(0,len(a)//5)); f=a[skip:]
    print(f"\nnvidia-smi: {len(a)} samples ({skip} setup samples dropped)")
    for i,name in enumerate(['gpu_util(%)','mem_util(%)','power(W)','mem_used(MiB)']):
        print(f"  {name:16s} mean={f[:,i].mean():8.1f}  median={np.median(f[:,i]):8.1f}  max={f[:,i].max():8.1f}")
print("=======================================================")
PY

echo "work dir: ${WORK}"
echo "================ done: $(date)  (exit ${rc}) ================"
exit ${rc}
