"""TensorRT against eager PyTorch parity for GR00T N1.7 on Jetson AGX Thor.

Implements reports/thor_trt_parity_2026-11-28/PROTOCOL.md. Runs inside the Isaac-GR00T Thor
container, from scripts/deployment (sibling imports). For each observation:
  1. eager run, recording the flow-matching initial noise drawn by torch.randn;
  2. eager run again with that exact noise replayed (the floor);
then, after the seven engines are swapped in,
  3. TensorRT run with the same noise passed as action_head.init_actions.
Writes one JSON record with per-observation metrics and the environment.
"""
import json, os, platform, subprocess, sys, time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch.nn.functional import cosine_similarity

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
    n_obs: int = 20
    reference: bool = False
    """Also run eager once more per observation with different noise (seed 42 + i), and save raw actions."""
    embodiment_tag: str = "new_embodiment"
    """EmbodimentTag value, for example new_embodiment."""


_real_randn = torch.randn
_noise = {"mode": "off", "saved": None, "drawn": None}


def _randn(*args, **kwargs):
    """Record or replay the action-head noise draw; any other randn call passes through."""
    out = _real_randn(*args, **kwargs)
    if "size" in kwargs:
        size = tuple(kwargs["size"])
    elif args and isinstance(args[0], (tuple, list, torch.Size)):
        size = tuple(args[0])
    else:
        size = tuple(a for a in args if isinstance(a, int))
    is_action_noise = len(size) == 3
    if not is_action_noise or _noise["mode"] == "off":
        return out
    if _noise["mode"] == "record":
        _noise["saved"] = out.detach().clone()
        return out
    _noise["drawn"] = out.detach().clone()  # replay: return the saved tensor instead
    return _noise["saved"].to(dtype=out.dtype, device=out.device).clone()


torch.randn = _randn


def actions_by_key(result):
    d = result[0] if isinstance(result, tuple) else result
    return {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in sorted(d.items())}


def compare(a, b):
    fa = torch.tensor(np.concatenate(list(a.values())))
    fb = torch.tensor(np.concatenate(list(b.values())))
    return {
        "cosine": float(cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0)).item()),
        "l1_mean": float((fa - fb).abs().mean()),
        "linf": float((fa - fb).abs().max()),
        "linf_per_key": {k: float(np.abs(a[k] - b[k]).max()) for k in a},
    }


def run(policy, obs, mode, seed=42):
    _noise["mode"] = mode
    torch.manual_seed(seed)
    with torch.inference_mode():
        r = policy.get_action(obs)
    _noise["mode"] = "off"
    return actions_by_key(r)


def main(cfg: Cfg):
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag(cfg.embodiment_tag), model_path=cfg.model_path, device="cuda")
    dataset = LeRobotEpisodeLoader(dataset_path=cfg.dataset_path, modality_configs=policy.get_modality_config())
    n = min(cfg.n_obs, len(dataset))
    obs_list = [prepare_observation(policy, dataset, traj_idx=i) for i in range(n)]

    eager, floor, noises, alt = [], [], [], []
    for i, obs in enumerate(obs_list):
        eager.append(run(policy, obs, "record"))
        noises.append(_noise["saved"])
        floor.append(run(policy, obs, "replay"))
        if cfg.reference:
            alt.append(run(policy, obs, "off", seed=42 + i + 1))

    from trt_model_forward import setup_tensorrt_engines
    setup_tensorrt_engines(policy, cfg.engine_dir, mode="n17_full_pipeline")
    head = policy.model.action_head

    rows, trt_all = [], []
    for i, obs in enumerate(obs_list):
        head.init_actions = noises[i].clone()
        _noise["saved"] = noises[i]
        _noise["drawn"] = None
        trt = run(policy, obs, "replay")  # replay also catches a randn draw if init_actions is ignored
        trt_all.append(trt)
        noise_source = "randn replayed" if _noise["drawn"] is not None else "init_actions"
        rows.append({
            "traj_idx": i,
            "noise_shape": list(noises[i].shape),
            "noise_dtype": str(noises[i].dtype),
            "trt_noise_source": noise_source,
            "trt_vs_eager": compare(eager[i], trt),
            "eager_floor": compare(eager[i], floor[i]),
            **({"eager_other_noise": compare(eager[i], alt[i])} if cfg.reference else {}),
        })
        print(json.dumps({"traj_idx": i, "cosine": rows[-1]["trt_vs_eager"]["cosine"],
                          "linf": rows[-1]["trt_vs_eager"]["linf"],
                          "floor_linf": rows[-1]["eager_floor"]["linf"]}), flush=True)

    cos = [r["trt_vs_eager"]["cosine"] for r in rows]
    keys = rows[0]["trt_vs_eager"]["linf_per_key"].keys()
    import tensorrt
    record = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "board": "jetson-agx-thor",
        "protocol": "reports/thor_trt_parity_2026-11-28/PROTOCOL.md",
        "model": "gr00t_synria_thor_v6_merged40k checkpoint-40000",
        "dataset": os.path.basename(cfg.dataset_path.rstrip("/")),
        "n_obs": n,
        "mode": "n17_full_pipeline",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torch_cuda": torch.version.cuda, "tensorrt": tensorrt.__version__,
                     "gpu": torch.cuda.get_device_name(0)},
        "summary": {
            "min_cosine": min(cos), "median_cosine": float(np.median(cos)),
            "max_linf": max(r["trt_vs_eager"]["linf"] for r in rows),
            "max_linf_per_key": {k: max(r["trt_vs_eager"]["linf_per_key"][k] for r in rows) for k in keys},
            "max_floor_linf": max(r["eager_floor"]["linf"] for r in rows),
            "gate": "pass if min_cosine > 0.999; drift if > 0.99; else fail (fixed in PROTOCOL.md)",
            "verdict": "pass" if min(cos) > 0.999 else ("drift" if min(cos) > 0.99 else "fail"),
        },
        "rows": rows,
    }
    if cfg.reference:
        record["summary"]["eager_other_noise_max_linf_per_key"] = {k: max(r["eager_other_noise"]["linf_per_key"][k] for r in rows) for k in keys}
        record["summary"]["eager_other_noise_min_cosine"] = min(r["eager_other_noise"]["cosine"] for r in rows)
        arrays = {}
        for i in range(n):
            for k in eager[i]:
                arrays[f"eager_{i}_{k}"] = eager[i][k]
                arrays[f"trt_{i}_{k}"] = trt_all[i][k]
                arrays[f"eager_other_noise_{i}_{k}"] = alt[i][k]
        np.savez_compressed(cfg.out.replace(".json", "_actions.npz"), **arrays)
    json.dump(record, open(cfg.out, "w"), indent=1)
    print("VERDICT", record["summary"]["verdict"], "min_cosine", min(cos))


if __name__ == "__main__":
    main(tyro.cli(Cfg))
