#!/bin/bash
# Stops the vLLM container for the timing only, times eager and TensorRT, then always restarts it.
set -u
D=$HOME/parity-2026-11-28
CK=gr00t_synria/gr00t_synria_thor_v6_merged40k/gr00t_synria_thor_v6_merged40k/checkpoint-40000
restart() { docker start physical-ai-vllm >/dev/null 2>&1; echo "vllm restarted $(date -u +%FT%TZ)" >> $D/latency_status; }
trap restart EXIT
echo "latency running" > $D/latency_status
docker stop physical-ai-vllm >/dev/null && echo "vllm stopped $(date -u +%FT%TZ)" >> $D/latency_status
nvpmodel -q > $D/nvpmodel_latency.txt 2>&1
docker ps --format '{{.Names}}' > $D/containers_during_latency.txt
docker run --rm --name gr00t-latency --runtime nvidia --gpus all --ipc host \
  -e HF_HUB_OFFLINE=1 -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro \
  -v $HOME/models:/models:ro -v $HOME/github/physical-ai-jetson-robotics/reports/training:/data:ro -v $D:/out \
  gr00t-thor:9c7e746 bash -lc "
    set -e; cd /workspace/scripts/deployment && cp /out/latency_run.py .
    python latency_run.py --model-path /models/$CK --dataset-path /data/synria_e46_lerobot_v21 \
      --engine-dir /out/trt/engines --out /out/latency_result.json
  " > $D/latency.log 2>&1
echo "exit $?" >> $D/latency_status
