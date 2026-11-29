#!/usr/bin/env bash
# New-pod setup. Run after cloning the repository to /root/inertnet:
#
#   cd /root/inertnet && bash scripts/pod_setup.sh
#
# Safe to re-run: every step is skipped when already done.
#   DATA_MODE=copy (default) copies the dataset from the network volume to local disk (~43 GB,
#   needed for training speed); DATA_MODE=link only symlinks it (enough for evaluation).
set -euo pipefail

REPO=/root/inertnet
VOL_DATA=/workspace/dataset/womd
VOL_BACKUP=/workspace/backup/inertnet
DATA=/root/dataset/womd
DATA_MODE=${DATA_MODE:-copy}
MAMBA_WHL=https://github.com/state-spaces/mamba/releases/download/v2.2.5/mamba_ssm-2.2.5+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
CONV_WHL=https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

cd "$REPO"
step() { echo; echo "==> $*"; }

step "1. Python packages (torch is never changed)"
TORCH=$(python -c "import torch; print(torch.__version__)")
echo "torch $TORCH"
case "$TORCH" in
  2.8.*) ;;
  *) echo "WARNING: the mamba-ssm wheel below is built for torch 2.8; this pod has $TORCH" ;;
esac
CONS=$(mktemp)
python -c "import numpy, torch, triton; print(f'torch=={torch.__version__}\ntriton=={triton.__version__}\nnumpy=={numpy.__version__}')" > "$CONS"
python -c "import google.protobuf, scipy, matplotlib, pytest" 2>/dev/null \
  || pip install -q -c "$CONS" "protobuf>=5" scipy matplotlib pytest
if ! python -c "import mamba_ssm" 2>/dev/null; then
  pip install -q --no-deps "$MAMBA_WHL" "$CONV_WHL"        # --no-deps: newer mamba-ssm would replace torch
  pip install -q -c "$CONS" "transformers==4.46.3"
fi
python -c "import inertnet" 2>/dev/null || pip install -q --no-deps -e .

step "2. Dataset ($DATA_MODE)"
mkdir -p "$(dirname "$DATA")"
if [ ! -d "$DATA/training" ]; then
  if [ "$DATA_MODE" = link ]; then
    mkdir -p "$DATA" && ln -s "$VOL_DATA/training" "$DATA/training" && ln -s "$VOL_DATA/validation" "$DATA/validation"
  else
    mkdir -p "$DATA" && cp -r "$VOL_DATA/training" "$VOL_DATA/validation" "$DATA/"
  fi
fi
mkdir -p "$DATA/splits/train" "$DATA/splits/dev" "$DATA/splits/test"
for i in $(seq -f "%05g" 0 89);  do ln -sfn "../../training/training.tfrecord-$i-of-01000" "$DATA/splits/train/"; done
for i in $(seq -f "%05g" 90 94); do ln -sfn "../../training/training.tfrecord-$i-of-01000" "$DATA/splits/dev/"; done
for i in $(seq -f "%05g" 10 19); do ln -sfn "../../validation/validation.tfrecord-$i-of-00150" "$DATA/splits/test/"; done
echo "splits: $(ls $DATA/splits/train | wc -l) / $(ls $DATA/splits/dev | wc -l) / $(ls $DATA/splits/test | wc -l) shards"

step "3. Experiment outputs and caches from the backup"
for d in runs cache; do
  [ -d "$REPO/$d" ] || cp -r "$VOL_BACKUP/$d" "$REPO/"
done
[ -f /root/1-inertnet.md ] || cp "$VOL_BACKUP/report/1-inertnet.md" /root/
[ -d /root/assets ] || cp -r "$VOL_BACKUP/report/assets" /root/

step "4. Claude Code memory"
MEM=/root/.claude/projects/-root/memory
mkdir -p "$MEM"
for f in "$VOL_BACKUP"/claude-memory/*; do
  [ -e "$MEM/$(basename "$f")" ] || cp "$f" "$MEM/"
done
ls "$MEM"

step "5. Tests"
python -m pytest -q 2>&1 | tail -2
