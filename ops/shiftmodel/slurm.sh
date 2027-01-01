#!/usr/bin/env bash
# Runs the training of the shift network on a SLURM cluster. On the login node:
#   export WORK=/work/$USER/shift-model     holds entries.parquet, test.parquet and reports/ (from `prepare`)
#   slurm.sh setup                          Python with the few packages this needs
#   slurm.sh check                          five minutes on one card: can the environments use it?
#   slurm.sh shapes                         3D structures, processors only
#   slurm.sh doubts                         training lists with peaks that CSP5 misses; then `faults`, with Java and the lookup table
#   slurm.sh speed                          half an hour on one card, to measure how fast it is
#   slurm.sh train NAME NUCLEUS START SEED EPOCHS RATE HOURS [ORIGIN...]
#                                           on PARTITION (gpu if not set); the same command again goes on where it stopped
#   slurm.sh test [--names NAME...] [--nuclei NUCLEUS]   afterwards, on processors
#   slurm.sh hours                          card hours used and reserved
# SHAPES=FOLDER CONFORMERS=10 makes and uses several conformers of each compound; OUT names the result of `test`.
# CLEANED=1 trains without these faults, WEAK=4 counts kinds of atoms with many large errors four times.
# EXCLUDE=NODES leaves out nodes; AFTER=JOB starts only once that job has ended well.
# No job is submitted that could take the total above CAP card hours: what finished jobs used and the full time limit of the others.
set -euo pipefail
: "${WORK:?}" "${CAP:=40}" "${ENV:=env-cu121}" "${SHAPES:=shapes}" "${CONFORMERS:=1}"
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON=$WORK/$ENV/bin/python
JOB=shiftmodel
mkdir -p "$WORK/logs"

reserved() { # card hours of all jobs of this name: time used by ended jobs, time limit of waiting and running ones
  { sacct -X -n -P -S 2026-12-01 --name="$JOB-gpu" --format=State,ElapsedRaw | awk -F'|' '$1 !~ /PENDING|RUNNING|REQUEUED|SUSPENDED/ { print $2 / 3600 }' || exit 1  # else a failing sacct would count as nothing used
    # sacct does not list jobs that wait for another job. Limits are written [days-][hours:]minutes:seconds.
    squeue -h -u "$USER" --name="$JOB-gpu" -o '%l' |
      awk '{ days = 0; if (split($1, d, "-") == 2) { days = d[1]; $1 = d[2] } n = split($1, t, ":"); print days * 24 + (n == 3 ? t[1] + t[2] / 60 + t[3] / 3600 : t[1] / 60 + t[2] / 3600) }'
  } | awk '{ sum += $1 } END { printf "%.2f\n", sum }'
}

card() { # PARTITION MINUTES ARGUMENTS...
  local partition=$1 minutes=$2; shift 2
  local used; used=$(reserved)
  awk -v a="$used" -v b="$minutes" -v cap="$CAP" 'BEGIN { exit !(a + b / 60 <= cap) }' || { echo "Refused: $used card hours used or reserved, $minutes more minutes would pass $CAP hours." >&2; exit 1; }
  sbatch --job-name="$JOB-gpu" --partition="$partition" --gres=gpu:1 --cpus-per-task=8 --mem=60G --time="$minutes" --no-requeue ${EXCLUDE:+--exclude="$EXCLUDE"} ${AFTER:+--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes} \
    --chdir="$CODE" --output="$WORK/logs/%j.log" --wrap="$(commands "$@")"
}

commands() { # what a job on a card does
  if [ "$1" = check ]; then
    cat <<END
hostname; nvidia-smi; ls -l /dev/nvidia*; env | grep -E 'CUDA|GPU|GRES'; failed=0
python3 -c 'import ctypes; c = ctypes.CDLL("libcuda.so.1"); print("driver alone (0 = works):", c.cuInit(0), c.cuCtxCreate_v2(ctypes.byref(ctypes.c_void_p()), 0, 0))'
for python in $WORK/env*/bin/python; do
  echo; echo \$python
  \$python -c 'import torch; print(torch.__version__, torch.version.cuda); x = torch.ones(999, 999, device="cuda"); print((x @ x).sum())' || failed=1
done
exit \$failed
END
    return
  fi
  local command=train
  if [ "$1" = doubts ]; then command=doubts; shift; fi
  cat <<END
hostname; nvidia-smi
$PYTHON -c 'import torch; print(torch.ones(9, device="cuda").sum())' || exit 1
OMP_NUM_THREADS=4 $PYTHON -u -m app.modules.hose.shiftmodel $command --root $WORK --shapes $SHAPES $*
code=\$?; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
[ \$code -eq 3 ] && echo 'Stored, not complete: submit it again to go on.' && exit 0
exit \$code
END
}

case ${1:-} in
setup)
  python3 -m venv "$WORK/$ENV"
  "$PYTHON" -m pip install -q --upgrade pip
  # As old as the cards' driver (530, CUDA 12.1): PyTorch 2.14 for CUDA 12.6 gets "device busy or unavailable" from it.
  "$PYTHON" -m pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  "$PYTHON" -m pip install -q csp5==0.3.3 rdkit scipy pandas pyarrow pytest
  "$PYTHON" -c 'import torch, csp5; print(torch.__version__, torch.version.cuda)' ;;
shapes)
  sbatch --job-name="$JOB-shapes" --partition=short --array=0-3 --cpus-per-task=48 --mem=100G --time=120 --chdir="$CODE" --output="$WORK/logs/%A-%a.log" \
    --wrap="OMP_NUM_THREADS=1 $PYTHON -u -m app.modules.hose.shiftmodel shapes --root $WORK --shapes $SHAPES --conformers $CONFORMERS --jobs 48 --part \$SLURM_ARRAY_TASK_ID --parts 4" ;;
check) card "${PARTITION:-gpu-test}" 5 check ;; # which environments can use a card
doubts) card "${PARTITION:-gpu-test}" 40 doubts ;;
speed) card gpu-test 30 --name speed --nucleus 13C --start csp5 --epochs 100 --rate 1e-5 --hours 0.4 ;;
train)
  shift; name=$1 nucleus=$2 start=$3 seed=$4 epochs=$5 rate=$6 hours=$7; shift 7
  minutes=$(awk -v h="$hours" 'BEGIN { print int(h * 60 + 10) }')
  card "${PARTITION:-gpu}" "$minutes" --name "$name" --nucleus "$nucleus" --start "$start" --seed "$seed" --epochs "$epochs" --rate "$rate" --hours "$hours" ${CLEANED:+--cleaned} ${WEAK:+--weak "$WEAK"} ${1:+--origins "$@"} ;;
test)
  shift
  sbatch --job-name="$JOB-test" --partition=short --cpus-per-task=32 --mem=60G --time=120 --chdir="$CODE" --output="$WORK/logs/%j.log" \
    --wrap="$PYTHON -u -m app.modules.hose.shiftmodel test --root $WORK --shapes $SHAPES --out ${OUT:-test.json} --jobs 32 $*" ;;
hours) reserved ;;
*) sed -n '2,/^set /{/^#/p}' "$0"; exit 1 ;;
esac
