# TensorRT against eager PyTorch parity on Jetson AGX Thor: protocol

Written and committed 2026-11-28, before any engine was built or any action compared. The thresholds below are fixed here and are not changed after results are seen.

## Question

Does the GR00T N1.7 policy give the same actions when its seven TensorRT engines (bf16) replace the PyTorch modules, on `jetson-agx-thor` after the JetPack 7.2.2 upgrade? The 2026-08-20 benchmark recorded latency but no parity number (see `reports/thor_trt_benchmark/thor_trt_benchmark.json`, `accuracy_verification`).

## What is compared

- **Weights:** `gr00t_synria_thor_v6_merged40k`, checkpoint-40000. The 2026-08 engines were built from checkpoint-35000, whose weight shards no longer exist, so this run replaces that record and does not confirm it. The run root's shards and `model.safetensors.index.json` match checkpoint-40000's (same index hash, same shard sizes).
- **Code:** Isaac-GR00T at `9c7e746` (unchanged since July). ONNX is exported again from checkpoint-40000, and the engines are built again. The 2026-08 ONNX and engines are left in place as history.
- **Environment:** the repository's Thor Docker image (`scripts/deployment/thor/Dockerfile`, base `nvidia/cuda:13.0.0-devel-ubuntu24.04`), built on the board. Export, engine build and both inference paths run inside the same container. The record names the container's torch, TensorRT and CUDA versions and the image ID, not the host's.
- **Mode:** the full pipeline (all seven engines), not the action head alone.
- **Inputs:** 20 observations from `synria_e46_lerobot_v21` (one of the checkpoint's two training sets), frame 0 of episodes 0 to 19. Embodiment tag `new_embodiment`. Batch size 1, 4 denoising steps, as in 2026-08.
- **Noise:** the action head is a flow-matching model that starts from random noise. For each observation, the same initial noise tensor goes into both paths. The run captures the noise tensor each path used and records whether they are bitwise equal. If they are not, the comparison for that observation is not counted, and the record says so.

## Metrics and thresholds (fixed)

Computed on the action arrays `get_action` returns (unnormalized, the units the arm receives), all action keys concatenated per observation:

1. **Cosine similarity**, TensorRT against eager. **Pass: the lowest value over the 20 observations is above 0.999.** This is the PASS gate in NVIDIA's `verify_n1d7_trt.py`. Between 0.99 and 0.999 is reported as drift, below 0.99 as a failure.
2. **Largest absolute difference per action key** (each joint and the gripper), reported over the 20 observations. No pass threshold. It is recorded so the error can be read in the arm's units.
3. **Floor:** eager run twice on the same observation and noise. Its difference is reported. If it is not zero, the TensorRT differences are read against it.
4. **Intermediate outputs**, as the NVIDIA script reports them: ViT output and backbone output, cosine and largest difference. Diagnostic only.

## Latency (separate, after parity)

Eager and TensorRT end-to-end latency are measured again on the current stack (10 warm-up, 100 timed, median and 95th percentile), with the vLLM server on the board stopped, with the owner's OK. The 2026-08 figures (126.6 ms eager, 101.6 ms TensorRT) are history from a different JetPack, TensorRT and checkpoint, and are not shown as a before and after.

## What this does not show

Matching actions on 20 recorded simulation frames is not task success, and it is not a result on the physical arm.
