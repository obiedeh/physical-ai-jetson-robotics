#!/bin/bash
# Runs only the parity step against engines already built in ~/parity-2026-11-28/trt/engines.
set -u
D=$HOME/parity-2026-11-28
CK=gr00t_synria/gr00t_synria_thor_v6_merged40k/gr00t_synria_thor_v6_merged40k/checkpoint-40000
echo "running parity" > $D/STATUS
docker run --rm --name gr00t-parity --runtime nvidia --gpus all --ipc host \
  -e HF_HUB_OFFLINE=1 -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro \
  -v $HOME/models:/models:ro -v $HOME/github/physical-ai-jetson-robotics/reports/training:/data:ro -v $D:/out \
  gr00t-thor:9c7e746 bash -lc "
    set -e; cd /workspace/scripts/deployment && cp /out/parity_run.py .
    python parity_run.py --model-path /models/$CK --dataset-path /data/synria_e46_lerobot_v21 \
      --engine-dir /out/trt/engines --out /out/${OUT:-parity_result.json} ${EXTRA:-}
  " > $D/parity.log 2>&1
echo "exit $?" > $D/STATUS
