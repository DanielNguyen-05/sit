#!/bin/bash
#SBATCH --job-name=queue
#SBATCH --partition=batch
#SBATCH --output=logs/queue/%x_%j.out
#SBATCH --error=logs/queue/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@300
#
# A whole list of experiments (training runs, FID evaluations, analyses) as ONE Slurm job on ONE GPU,
# run one after the other. The cluster allows one GPU and at most 8 CPUs per job and cancels many
# simultaneous jobs as spam, so each list is one job. From the repository root:
#
#   sbatch --exclude=gpu04 --job-name=qA scripts/queue.sh configs/queue_A.txt
#
# List file: one shell command per line, run from the repository root ("#" lines = comments).
# Every finished line is recorded in logs/queue/<list name>.done and skipped later, so after a
# cancel, a crash or the time limit the same command continues where it stopped (training lines
# also resume from latest.pt). Five minutes before the time limit the job resubmits itself.
# A failing line is reported as FAILED and the queue goes on with the next line.
# Per-line output: logs/queue/<list name>/<line number>.log; summary: logs/queue/<job name>_<job id>.out
set -o pipefail
LIST=${1:-}
[ -n "$LIST" ] || { echo "usage: sbatch scripts/queue.sh <list file>"; exit 2; }

_r=${SIT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}; [ -f "$_r/scripts/env.sh" ] || _r="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_r/scripts/env.sh"
cd "$SIT_ROOT"
[ -f "$LIST" ] || { echo "ERROR: list file not found: $LIST"; exit 1; }
activate_env
setup_libcuda
export HF_HUB_OFFLINE=1
export REF_STATS VAE_DIR

NAME=$(basename "$LIST" .txt)
mkdir -p "logs/queue/$NAME"
DONE="logs/queue/$NAME.done"
touch "$DONE"
echo "Job ${SLURM_JOB_ID:-LOCAL} on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sed -n 1p) | list $LIST | $(date)"

# GPU check: if this GPU cannot run CUDA/cuDNN (taken by another process, broken), stop at once
# instead of failing every line of the list
if ! python - <<'PYEOF'
import torch
assert torch.cuda.is_available(), "no CUDA device visible"
free, total = torch.cuda.mem_get_info()
x = torch.randn(2, 4, 32, 32, device="cuda")
y = torch.nn.functional.conv2d(x, torch.randn(8, 4, 3, 3, device="cuda"))
torch.cuda.synchronize()
print(f"GPU check ok: {torch.cuda.get_device_name()} | free {free / 2**30:.1f} of {total / 2**30:.1f} GiB | "
      f"torch {torch.__version__} cuDNN {torch.backends.cudnn.version()}", flush=True)
PYEOF
then
    echo "GPU check FAILED on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}. Nothing was run."
    nvidia-smi
    exit 1
fi

PID=""
SBATCH_BIN=$(command -v sbatch)
resubmit() {
    echo "Time limit close at $(date)."
    if [ -n "$PID" ]; then kill -TERM -- "-$PID" 2>/dev/null; wait "$PID" 2>/dev/null; fi
    if [ -n "${SLURM_JOB_ID:-}" ] && [ "${RESUB:-0}" -lt 8 ]; then
        EXC=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'ExcNodeList=[^ ]*' | cut -d= -f2)
        [ "$EXC" = "(null)" ] && EXC=""
        # clean environment: the new job must not inherit this job's variables (node-local
        # paths such as TRITON_LIBCUDA_PATH, SLURM_* of this job, the activated conda env)
        env -i HOME="$HOME" USER="${USER:-}" LOGNAME="${LOGNAME:-${USER:-}}" \
            PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
            RESUB=$(( ${RESUB:-0} + 1 )) "$SBATCH_BIN" --job-name="${SLURM_JOB_NAME:-queue}" ${EXC:+--exclude="$EXC"} \
            scripts/queue.sh "$LIST"
        echo "Resubmitted (resubmission $(( ${RESUB:-0} + 1 )) of at most 8)."
    else
        echo "Not resubmitting. Submit the same command again to continue."
    fi
    exit 0
}
trap resubmit USR1

n=0
while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    cmd="${line%%#*}"
    [ -z "${cmd//[[:space:]]/}" ] && continue
    key=$(printf '%s' "$cmd" | md5sum | cut -c1-12)
    if grep -q "^$key " "$DONE"; then echo "[line $n] done before: $cmd"; continue; fi
    log="logs/queue/$NAME/$(printf '%03d' $n).log"
    echo "[line $n] start $(date '+%m-%d %H:%M'): $cmd"
    echo "######## $(date) job ${SLURM_JOB_ID:-LOCAL}: $cmd" >> "$log"
    # own process group, so the time-limit handler can stop torchrun and its workers too
    setsid bash -c "$cmd" >> "$log" 2>&1 < /dev/null &
    PID=$!
    wait "$PID"
    rc=$?
    PID=""
    if [ $rc -eq 0 ]; then
        echo "$key $cmd" >> "$DONE"
        echo "[line $n] ok    $(date '+%m-%d %H:%M')  $(grep -E '^FID|^skip|^saved|^all checks' "$log" | tail -1)"
    else
        echo "[line $n] FAILED (exit $rc, see $log)"
    fi
done < "$LIST"
echo "End $(date)"
