# TensorRT against eager PyTorch parity on Jetson AGX Thor: results

Run 2026-11-28 on `jetson-agx-thor`, under the protocol committed before any run ([PROTOCOL.md](PROTOCOL.md), commit `711e957`).

## Result: pass

With all seven TensorRT engines (bf16) in place of the PyTorch modules, the GR00T N1.7 policy gave the same actions as eager PyTorch on all 20 observations, within the frozen gate.

| Measure, over 20 observations | Value |
|---|---|
| Cosine similarity, lowest (gate: above 0.999) | **0.99996** |
| Cosine similarity, median | 0.99999 |
| Largest arm difference, per observation: lowest, median, highest | 0.011, 0.022, **0.037 rad** (about 2.1 degrees at the highest) |
| Largest gripper difference | 0.00038 m (0.38 mm) |
| Floor: eager run twice with the same noise | 0, every observation |
| TensorRT run given the eager run's initial noise | 20 of 20 (`init_actions`) |

Units: the policy's actions for this embodiment are absolute (`rep: ABSOLUTE` in the checkpoint's processor config); arm values are joint position targets in radians, gripper values are finger offsets in metres (`synria_defaults.json` of the dataset). Each observation's action is a 40-step chunk; the differences are the largest over all steps and joints.

The protocol set no threshold on the per-joint difference, and none is applied after the fact. Whether a difference of up to 2.1 degrees on one joint target matters is a question for the physical arm, where this policy has not run.

Precision: the eager path ran its action head in bfloat16 (the dtype of the recorded noise), so this compares two bf16 implementations, not TensorRT against float32.

## Latency on the current stack

Measured 2026-11-28 after the parity run, with the owner's OK to stop the board's vLLM server for the timing (stopped 22:46:02 UTC, restarted 22:46:53 UTC; no other container running). Power mode 120W ([nvpmodel_latency.txt](nvpmodel_latency.txt)). One fixed observation (episode 0, frame 0), batch 1, 10 warm-up then 100 timed `get_action` calls per path, CUDA synchronized around each call ([latency_run.py](latency_run.py), [run_latency.sh](run_latency.sh)).

| End-to-end `get_action` | Median | 95th percentile | Mean | Range |
|---|---|---|---|---|
| Eager PyTorch (bf16) | 125.1 ms | 127.2 ms | 125.4 ms | 123.1 to 132.2 ms |
| TensorRT, seven engines | **97.9 ms** | 100.3 ms | 98.1 ms | 96.0 to 100.7 ms |

TensorRT is 1.28 times faster at the median, about 10.2 action chunks a second against 8.0. Records: [latency_result.json](latency_result.json) (every timed call), [latency.log](latency.log).

The 2026-08 figures (126.6 ms eager, 101.6 ms TensorRT) came from a different JetPack, TensorRT and checkpoint. They are history, not a before and after.

## Reference: how far two eager samples differ (added after the result; gate unchanged)

Cosine similarity on absolute joint targets is a weak test on its own: the values sit near 1 rad, so the joint offsets dominate it. To show what the TensorRT differences mean, a second pass (same engines, same harness) ran eager once more per observation with different initial noise (seed 42 + i + 1) and compared it with the first eager run, using the same metrics.

| Over 20 observations | TensorRT against eager (same noise) | Eager against eager (different noise) |
|---|---|---|
| Cosine similarity, lowest | 0.99996 | 0.083 |
| Cosine similarity, median | 0.99999 | 0.917 |
| Largest arm difference: lowest, median, highest | 0.011, 0.022, 0.037 rad | 0.55, 1.67, 4.07 rad |
| Largest gripper difference | 0.38 mm | 9.5 mm |

TensorRT moved the arm targets by at most 0.037 rad; two eager samples of the same observation differ by a median of 1.67 rad. The 0.999 gate does separate TensorRT drift from sampling spread here. The TensorRT results of this second pass were identical to the first pass on every observation. Records: [parity_result_reference.json](parity_result_reference.json), raw action arrays [parity_result_reference_actions.npz](parity_result_reference_actions.npz), [parity_reference.log](parity_reference.log).

## Deviations from the protocol

- **Intermediate outputs (metric 4) were not computed.** The harness compares final actions only; the ViT and backbone comparisons in NVIDIA's script were not ported. Diagnostic only; the verdict does not depend on them.
- **Noise was injected, not compared.** The protocol says each path's noise is captured and compared bitwise. Instead, the eager noise was handed to the TensorRT path as `init_actions`, which guarantees the same tensor, and the source was recorded for all 20 runs.
- **The 20 observations most likely share one noise draw.** The harness sets `torch.manual_seed(42)` before every eager run, so each observation probably started from the same initial noise (the noise tensors were not saved, so this is not checked). The comparison is still like for like per observation.

## What ran

- **Weights:** `gr00t_synria_thor_v6_merged40k`, checkpoint-40000. The 2026-08 engines came from checkpoint-35000, whose weight shards no longer exist; this record replaces that run and does not confirm it.
- **Inputs:** frame 0 of episodes 0 to 19 of `synria_e46_lerobot_v21`, embodiment `new_embodiment`, batch 1, 4 denoising steps.
- **Mode:** full pipeline: ViT, LLM, vision-language self-attention, state encoder, action encoder, DiT and action decoder engines.
- **Noise:** each eager run's initial flow-matching noise was recorded and handed to the TensorRT run as `action_head.init_actions` ([parity_run.py](parity_run.py)).
- **Environment:** the Isaac-GR00T Thor Docker image built on the board from commit `9c7e746` (image `sha256:375410d0…`, [image_id.txt](image_id.txt)). Inside the container: Python 3.12.3, torch 2.10.0 with CUDA 13.0, **TensorRT 10.15.1.29** ([versions.txt](versions.txt)). The host runs JetPack 7.2.2 (L4T R39.2.2) with TensorRT 11.4.1.31, but the engines were built and run with the container's 10.15.1.29. The Thor's vLLM server (Cosmos-Reason2-2B) stayed up during the run; it does not affect parity.
- **Records:** [parity_result.json](parity_result.json) (every observation), [parity.log](parity.log), [trt_pipeline.log](trt_pipeline.log) (ONNX export and engine build), [export_metadata.json](export_metadata.json).

## What it took (attempts)

The Thor had no working GR00T environment after its JetPack 7.2.2 reflash, so the repository's Thor Docker image was built on the board (no host changes).

1. Image build stopped: the bundled torchcodec wheel in the Thor's checkout was a Git LFS pointer (no `git-lfs` on the board). The real wheel was downloaded from GitHub for commit `9c7e746`; its sha256 (`1421de7e…`) matches the pointer's oid.
2. Export stopped: the checkpoint's processor config lists several embodiments, so `--embodiment-tag new_embodiment` is required.
3. Export stopped: the gated `nvidia/Cosmos-Reason2-2B` backbone could not download in the container. It was mounted read-only from the board's Hugging Face cache with `HF_HUB_OFFLINE=1`.
4. ONNX export and all seven engine builds completed; the parity step stopped on a bug in this harness (its noise hook assumed one shape argument). Fixed, then the parity step ran against those engines.

## Not shown here

- **Task success.** Matching actions on 20 recorded simulation frames is not task success, and it is not a result on the physical arm.
