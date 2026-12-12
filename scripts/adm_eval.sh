#!/bin/bash
#SBATCH --job-name=adm_eval
#SBATCH --partition=batch
#SBATCH --output=logs/adm/%x_%j.out
#SBATCH --error=logs/adm/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#
# Table IX: sFID, IS, precision and recall with the official ADM evaluator (guided-diffusion),
# on the 50K-sample files saved by eval_fid.py --save-npz. TensorFlow runs on the CPU here
# (tensorflow-cpu), so the CUDA/driver version of the node does not matter.
#
# One-time setup on the login node (needs internet), see docs/PAPER_JOBS.md section 4:
#   conda create -n adm python=3.10 -y && conda activate adm
#   pip install "tensorflow-cpu==2.15.*" "numpy==1.26.4" scipy requests tqdm
#   git clone https://github.com/openai/guided-diffusion /media/ltnghia33/guided-diffusion
#   cd /media02/ltnghia33/sit_npz
#   wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
#   wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb
#
# The evaluator still uses np.bool, removed in numpy >= 1.24; patch it once:
#   sed -i 's/dtype=np\.bool\b/dtype=bool/g' /media/ltnghia33/guided-diffusion/evaluations/evaluator.py
#
# Then, from the repository root (about 3 h per sample file on 8 CPUs):
#   mkdir -p logs/adm && sbatch scripts/adm_eval.sh
#   ONLY="baseline method" sbatch scripts/adm_eval.sh        # only these runs (two jobs in parallel)
# Results: logs/adm/<run>.txt (one per sample file) and a summary at the end of the .out file.
set -o pipefail
NPZ_DIR=${SIT_NPZ_DIR:-/media02/ltnghia33/sit_npz}
ADM_REPO=${ADM_REPO:-/media/ltnghia33/guided-diffusion}
CONDA_SH=${CONDA_SH:-/media/ltnghia33/miniconda3/etc/profile.d/conda.sh}
REF="$NPZ_DIR/VIRTUAL_imagenet256_labeled.npz"
REPO=${SLURM_SUBMIT_DIR:-$PWD}
mkdir -p "$REPO/logs/adm"

source "$CONDA_SH" && conda activate adm || { echo "conda env 'adm' missing (see setup above)"; exit 1; }
for f in "$REF" "$NPZ_DIR/classify_image_graph_def.pb" "$ADM_REPO/evaluations/evaluator.py"; do
    [ -f "$f" ] || { echo "ERROR: missing $f (see setup above)"; exit 1; }
done
export CUDA_VISIBLE_DEVICES=""            # CPU only
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8} TF_NUM_INTEROP_THREADS=2
cd "$NPZ_DIR"                             # evaluator.py looks for classify_image_graph_def.pb here
echo "Job ${SLURM_JOB_ID:-LOCAL} on $(hostname) | $(date)"

for s in "$NPZ_DIR"/*_samples.npz; do
    run=$(basename "$s" | sed 's/__.*//')
    if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $run "* ]]; then continue; fi
    out="$REPO/logs/adm/${run}.txt"
    if grep -q "^Recall" "$out" 2>/dev/null; then echo "[$run] done before"; continue; fi
    echo "[$run] start $(date '+%m-%d %H:%M'): $s"
    python -u "$ADM_REPO/evaluations/evaluator.py" "$REF" "$s" > "$out" 2>&1 \
        && echo "[$run] ok    $(date '+%m-%d %H:%M')" || echo "[$run] FAILED (see $out)"
done

echo; echo "== summary (FID here is the TF evaluator's; the tables keep the pytorch-fid FID)"
for o in "$REPO"/logs/adm/*.txt; do
    printf "%-14s %s\n" "$(basename "$o" .txt)" "$(grep -E '^(Inception Score|FID|sFID|Precision|Recall):' "$o" | tr '\n' ' ')"
done
echo "End $(date)"
