#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# Train the three CWAD-YOLO models on the DAWN six-class dataset with identical settings.
# CPU-only reference machine (i5-8365U, 4 cores): measured 1.85 s/img at 512 px, i.e. ~25 min/epoch on the 821-image
# train split, so the schedule is a reduced epoch count at 512 px rather than the 640 px / 100-epoch GPU protocol.
# Every setting is shared between the models so the comparison is controlled; only the architecture differs.
#
# Training starts from the grafted COCO checkpoints written by transfer_weights.py (~78% real weights) rather than
# from random init, because the CWAD modules only have to learn the fusion/downsample behaviour, not the whole trunk.
# Build them first:
#   python scripts/cwad/transfer_weights.py --model ultralytics/cfg/models/11/cwad-yolo11.yaml \
#       --source weights/yolo11s.pt --name cwad-yolo11s-xfer
#   python scripts/cwad/transfer_weights.py --model ultralytics/cfg/models/26/yolo26-cwad.yaml \
#       --source weights/yolo26s.pt --name cwad-yolo26s-xfer
#   python scripts/cwad/transfer_weights.py --model ultralytics/cfg/models/26/yolo26-cwad-plus.yaml \
#       --source weights/yolo26s.pt --name cwad-yolo26s-plus-xfer
set -euo pipefail

cd "$(dirname "$0")/../.."  # run from the repository root

# Schedule overrides; the defaults are the CPU-only reference box, the GPU notebook sets the paper protocol.
EPOCHS=${EPOCHS:-36}
DATA=${DATA:-ultralytics/cfg/datasets/dawn6.yaml}
IMGSZ=${IMGSZ:-512}
BATCH=${BATCH:-8}
DEVICE=${DEVICE:-cpu}
WORKERS=${WORKERS:-0}
if [ -z "${YOLO:-}" ] && [ -x .venv/Scripts/yolo.exe ]; then
  YOLO=.venv/Scripts/yolo.exe  # Windows venv needs the explicit executable
fi
YOLO=${YOLO:-yolo}
# An absolute project path keeps outputs inside the repo; a relative one is resolved against Ultralytics' runs dir.
COMMON=(
  data="$DATA"
  imgsz="$IMGSZ" epochs="$EPOCHS" batch="$BATCH" device="$DEVICE" workers="$WORKERS" cache=True
  seed=0 patience=0 plots=False exist_ok=True
  "project=$PWD/runs/cwad"
)

# name:model (the model is the grafted checkpoint when it exists, else the architecture YAML)
RUNS=(
  "cwad-yolo11s:ultralytics/cfg/models/11/cwad-yolo11.yaml:cwad-yolo11s-xfer"
  "cwad-yolo26s:ultralytics/cfg/models/26/yolo26-cwad.yaml:cwad-yolo26s-xfer"
  "cwad-yolo26s-plus:ultralytics/cfg/models/26/yolo26-cwad-plus.yaml:cwad-yolo26s-plus-xfer"
)

for entry in "${RUNS[@]}"; do
  IFS=: read -r name yaml xfer <<<"$entry"
  model="$yaml"
  if [ -f "runs/cwad/$xfer/weights/best.pt" ]; then
    model="runs/cwad/$xfer/weights/best.pt"
    echo "=== $name: initialising from runs/cwad/$xfer/weights/best.pt"
  else
    echo "=== $name: no grafted checkpoint, training from random init"
  fi
  "$YOLO" detect train model="$model" name="$name" "${COMMON[@]}"
done
