#!/bin/bash
# Waits for the gr00t-thor:9c7e746 image build, then exports ONNX, builds the engines and runs parity
# in one detached container. Logs and outputs in ~/parity-2026-11-28/.
set -u
D=$HOME/parity-2026-11-28
CK=gr00t_synria/gr00t_synria_thor_v6_merged40k/gr00t_synria_thor_v6_merged40k/checkpoint-40000
while pgrep -f "docker build -f scripts/deployment/thor" >/dev/null; do sleep 60; done
if ! docker image inspect gr00t-thor:9c7e746 >/dev/null 2>&1; then echo "IMAGE BUILD FAILED" > $D/STATUS; exit 1; fi
docker image inspect gr00t-thor:9c7e746 --format '{{.Id}}' > $D/image_id.txt
echo "running" > $D/STATUS
docker run --rm --name gr00t-parity --runtime nvidia --gpus all --ipc host \
  -e HF_HUB_OFFLINE=1 -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro \
  -v $HOME/models:/models:ro -v $HOME/github/physical-ai-jetson-robotics/reports/training:/data:ro -v $D:/out \
  gr00t-thor:9c7e746 bash -lc "
    set -e; cd /workspace
    python -c 'import torch,tensorrt;print(\"torch\",torch.__version__,\"cuda\",torch.version.cuda,\"trt\",tensorrt.__version__)' | tee /out/versions.txt
    python scripts/deployment/build_trt_pipeline.py --model-path /models/$CK --dataset-path /data/synria_e46_lerobot_v21 --embodiment-tag new_embodiment \
      --output-dir /out/trt --steps export,build --log-file /out/trt_pipeline.log
    cp /out/parity_run.py scripts/deployment/ && cd scripts/deployment
    python parity_run.py --model-path /models/$CK --dataset-path /data/synria_e46_lerobot_v21 \
      --engine-dir /out/trt/engines --out /out/parity_result.json
  " > $D/run.log 2>&1
echo "exit $?" > $D/STATUS
