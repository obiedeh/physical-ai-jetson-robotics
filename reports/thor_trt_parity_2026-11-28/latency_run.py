"""End-to-end get_action latency, eager PyTorch then TensorRT, GR00T N1.7 on Jetson AGX Thor.

Implements the latency section of PROTOCOL.md: 10 warm-up and 100 timed calls per path on one
fixed observation (episode 0, frame 0 of synria_e46_lerobot_v21), batch 1, CUDA synchronized
around each call. Runs inside the Isaac-GR00T Thor container from scripts/deployment.
"""
import json, os, sys, time
from dataclasses import dataclass

import numpy as np
import torch
import tyro

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_onnx_n1d7 import prepare_observation  # noqa: E402
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader  # noqa: E402
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: E402


@dataclass
class Cfg:
    model_path: str
    dataset_path: str
    engine_dir: str
    out: str
    warmup: int = 10
    iters: int = 100
    embodiment_tag: str = "new_embodiment"


def time_path(policy, obs, warmup, iters):
    with torch.inference_mode():
        for _ in range(warmup):
            policy.get_action(obs)
        torch.cuda.synchronize()
        ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            policy.get_action(obs)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
    a = np.array(ms)
    return {"n": iters, "warmup": warmup, "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "mean_ms": float(a.mean()), "min_ms": float(a.min()), "max_ms": float(a.max()), "all_ms": [round(x, 3) for x in ms]}


def main(cfg: Cfg):
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag(cfg.embodiment_tag), model_path=cfg.model_path, device="cuda")
    dataset = LeRobotEpisodeLoader(dataset_path=cfg.dataset_path, modality_configs=policy.get_modality_config())
    obs = prepare_observation(policy, dataset, traj_idx=0)
    eager = time_path(policy, obs, cfg.warmup, cfg.iters)
    print("eager", eager["median_ms"], eager["p95_ms"], flush=True)
    from trt_model_forward import setup_tensorrt_engines
    setup_tensorrt_engines(policy, cfg.engine_dir, mode="n17_full_pipeline")
    trt = time_path(policy, obs, cfg.warmup, cfg.iters)
    print("tensorrt", trt["median_ms"], trt["p95_ms"], flush=True)
    import tensorrt
    rec = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "board": "jetson-agx-thor",
           "protocol": "reports/thor_trt_parity_2026-11-28/PROTOCOL.md (latency section)",
           "model": "gr00t_synria_thor_v6_merged40k checkpoint-40000", "observation": "synria_e46_lerobot_v21 episode 0 frame 0",
           "batch_size": 1, "mode": "n17_full_pipeline", "timing": "wall clock around get_action, CUDA synchronized",
           "versions": {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "tensorrt": tensorrt.__version__},
           "eager": eager, "tensorrt": trt, "speedup_median": eager["median_ms"] / trt["median_ms"]}
    json.dump(rec, open(cfg.out, "w"), indent=1)


if __name__ == "__main__":
    main(tyro.cli(Cfg))
