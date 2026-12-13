#!/bin/bash
#SBATCH --job-name=hpml-l11-lab
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=lab-%j.out
# Example Slurm job. Set the account and partition for your cluster.
# Executes HPML_2026_L11_Lab_H100.ipynb on one H100 and copies the executed notebook and results back.
# Smoke run first (about 15 min):   sbatch --time=00:30:00 --export=ALL,HPML_SMOKE=1 job_l11_lab.sbatch
# Full run (about 30 min):         sbatch job_l11_lab.sbatch
set -u
source "$(conda info --base)/etc/profile.d/conda.sh"   # adjust if conda lives elsewhere on your cluster
# One-time environment with vLLM (it brings its own PyTorch build).
if ! conda env list | grep -q '^hpml_l11 '; then
  conda create -y -q -n hpml_l11 python=3.12
  conda activate hpml_l11
  pip install -q vllm pandas matplotlib nbconvert ipykernel aiohttp
else
  conda activate hpml_l11
fi
python -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__)"
SMOKE=${HPML_SMOKE:-0}; export HPML_SMOKE=$SMOKE
L=~/hpml_l11
W=/tmp/$USER/l11_$SLURM_JOB_ID; mkdir -p $W/run
# Model weights persist between jobs in home (17 GB). The compile cache stays on node-local /tmp (home quota is tight).
export HF_HOME=$L/hf VLLM_CACHE_ROOT=/tmp/$USER/vllm_cache PIP_CACHE_DIR=$W/pip TOKENIZERS_PARALLELISM=false
export HPML_RESULTS=$W/run/results
OUT=$L/results_$SLURM_JOB_ID$([ "$SMOKE" = 1 ] && echo _smoke); mkdir -p $OUT $L/logs
NAME=HPML_2026_L11_Lab_H100_executed$([ "$SMOKE" = 1 ] && echo _smoke).ipynb
copy_back() { cp -p $W/run/$NAME $OUT/ 2>/dev/null; cp -rp $W/run/results $OUT/ 2>/dev/null; cd /; rm -rf $W; }
trap 'copy_back; exit 1' USR1
cp $L/HPML_2026_L11_Lab_H100.ipynb $W/run/ && cd $W/run   # the notebook writes hpml_serve_lab.py itself
nvidia-smi -L | head -1
jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 \
  --output $NAME HPML_2026_L11_Lab_H100.ipynb &
wait $!
echo "nbconvert exit $?"
python - "$W/run/$NAME" <<'PY'
import json, sys
nb = json.load(open(sys.argv[1]))
errs = [(i, o.get('ename'), o.get('evalue', '')[:200]) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code'
        for o in c.get('outputs', []) if o.get('output_type') == 'error']
print('cells with errors:', len(errs))
for e in errs: print(e)
PY
copy_back
echo "=== done: $OUT/$NAME"
