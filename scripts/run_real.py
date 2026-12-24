#!/usr/bin/env python
"""Evaluate on real drives and flights, repeat the scale analysis, check the C++ path.

    monogeo train-depth    --config configs/kitti.yaml
    monogeo train-pointmap --config configs/kitti.yaml
    python scripts/run_real.py eval      # results/real/metrics.json
    python scripts/run_real.py cpp       # results/real/cpp_parity.json, needs cpp/build/depth_infer

``eval`` scores two sets of weights on the same held-out sequences: the ones trained on the
synthetic renderer (configs/default.yaml) and the ones trained on KITTI (configs/kitti.yaml).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from monogeo.cli import cfg_get, load_config, save_json, set_threads
from monogeo.compare import _aggregate, load_depth_model, load_pointmap_model, load_pose_model
from monogeo.data import Sequence, load_sequence, slice_sequence, splits
from monogeo.evaluate import _headline, _trajectory_metrics, evaluate_methods
from monogeo.metrics import depth_metrics
from monogeo.pointmap_ops import depth_from_pointmap

OUT = Path("results/real")
CACHE = Path("artifacts/real/sequences")
WEIGHTS = {"synthetic": "configs/default.yaml", "kitti": "configs/kitti.yaml"}
LEARNED = ("self_supervised_monodepth", "pointmap")


def to_device(value: Any, device: str) -> Any:
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(to_device(v, device) for v in value)
    return value.to(device) if isinstance(value, torch.Tensor) else value


class OnDevice(torch.nn.Module):
    """Run a network on ``device`` for callers that keep their tensors on the CPU."""

    def __init__(self, net: torch.nn.Module, device: str) -> None:
        super().__init__()
        self.net, self.device = net, device

    def forward(self, *inputs: torch.Tensor) -> Any:
        return to_device(self.net(*to_device(inputs, self.device)), "cpu")


def load_models(cfg: dict[str, Any], device: str) -> dict[str, Any]:
    nets = {
        "depth_net": load_depth_model(cfg, device),
        "pose_net": load_pose_model(cfg, device),
        "pointmap_net": load_pointmap_model(cfg, device)[0],
    }
    return {name: OnDevice(net, device) for name, net in nets.items()}


def load_cached(name: str, size: tuple[int, int], num_frames: int) -> Sequence:
    """A real sequence, prepared once and shared by the methods scored on it."""
    path = CACHE / f"{name.replace(':', '_')}_{size[0]}x{size[1]}_{num_frames}.npz"
    if not path.exists():
        seq = load_sequence(name, size=size, num_frames=num_frames, verbose=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part.npz")
        arrays = {k: getattr(seq, k) for k in ("frames", "depths", "poses", "K", "dist")}
        np.savez(part, source=seq.source, **arrays)
        part.replace(path)
    data = np.load(path)
    arrays = {k: data[k] for k in ("frames", "depths", "poses", "K", "dist")}
    return Sequence(name=name, source=str(data["source"]), **arrays)


@torch.no_grad()
def predict_depths(models: dict[str, Any], method: str, seq: Any) -> np.ndarray:
    frames = torch.from_numpy(seq.frames.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    out = []
    for i in range(len(seq) - 1):
        if method == "pointmap":
            pts = models["pointmap_net"](frames[i : i + 1], frames[i + 1 : i + 2])["pts1"][0]
            out.append(depth_from_pointmap(pts.numpy()))
        else:
            out.append(models["depth_net"](frames[i : i + 1])[1][0, 0].numpy())
    return np.stack(out)


def scale_analysis(pred: np.ndarray, gt: np.ndarray, lo: float, hi: float) -> dict[str, float]:
    """Error with no scale, one scale for the whole sequence, and one per frame."""
    ratios, frames = [], []
    for p, g in zip(pred, gt, strict=False):
        mask = (g > lo) & (g < hi) & np.isfinite(p) & (p > 1e-6)
        if mask.sum() >= 100:
            ratios.append(float(np.median(g[mask] / p[mask])))
            frames.append((p, g))
    if not frames:
        return {}
    ratios_np = np.array(ratios)
    scale = float(np.median(ratios_np))
    errors = {
        "none": [1.0] * len(frames),
        "sequence": [scale] * len(frames),
        "frame": ratios,
    }
    out = {
        "frames": len(frames),
        "scale_factor": scale,
        "drift_std_over_mean": float(ratios_np.std() / ratios_np.mean()),
        "scale_p95_over_p5": float(np.percentile(ratios_np, 95) / np.percentile(ratios_np, 5)),
    }
    for name, scales in errors.items():
        m = [
            depth_metrics(p * s, g, min_depth=lo, max_depth=hi)
            for (p, g), s in zip(frames, scales, strict=True)
        ]
        out[f"abs_rel_{name}_scale"] = float(np.mean([v["abs_rel"] for v in m]))
        out[f"delta1_{name}_scale"] = float(np.mean([v["delta1"] for v in m]))
    return out


def mean_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    ok = [r for r in records if r.get("ok") and np.isfinite(r["depth_median_scaled"]["abs_rel"])]
    keys = ("abs_rel", "sq_rel", "rmse", "rmse_log", "delta1", "delta2", "delta3")
    return (
        {k: float(np.mean([r["depth_median_scaled"][k] for r in ok])) for k in keys} if ok else {}
    )


def evaluate_task(
    task: tuple[str, str, str, int, str],
) -> tuple[dict[str, Any], dict[str, Any], list]:
    """One method on one sequence, in a worker process of its own."""
    group, name, key, max_frames, device = task
    set_threads(1)
    real = load_config("configs/kitti.yaml")
    size = (cfg_get(real, "data.height"), cfg_get(real, "data.width"))
    lo, hi = cfg_get(real, "eval.min_depth"), cfg_get(real, "eval.max_depth")
    if group == "synthetic":
        full = load_sequence(name, size=size, num_frames=120, verbose=False)
        held = splits(full)[1]
        seq = slice_sequence(full, held[0], held[-1] + 1)
    else:
        seq = load_cached(name, size, max_frames)
    method, _, weights = key.removesuffix("]").partition("[")
    nets = load_models(load_config(WEIGHTS[weights]), device) if weights else {}
    res = evaluate_methods(real, seq, nets, lo, hi, (method,))[method]
    row = _headline(res["aggregate"])
    row["mean_over_frames"] = mean_metrics(res["per_pair"])
    row["pairs_ok"], row["pairs"] = res["num_ok"], len(res["per_pair"])
    row.update(_trajectory_metrics(res["trajectory"], seq.poses))
    if weights:
        pred = predict_depths(nets, method, seq)
        row["scale_analysis"] = scale_analysis(pred, seq.depths, lo, hi)
    centres = np.linalg.inv(seq.poses.astype(np.float64))[:, :3, 3]
    about = {
        "frames": len(seq),
        "path_length_m": float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()),
    }
    return about, row, res["per_pair"]


def run_eval(max_frames: int, workers: int, device: str) -> None:
    real = load_config("configs/kitti.yaml")
    groups = {
        "synthetic": [cfg_get(load_config(WEIGHTS["synthetic"]), "data.sequence")],
        "kitti_raw": cfg_get(real, "data.test_sequences"),
        "euroc": cfg_get(real, "data.euroc_sequences"),
    }
    keys = ["classical_two_view", *(f"{m}[{w}]" for w in WEIGHTS for m in LEARNED)]
    # The flights are by far the longest, so they start first.
    tasks = [
        (group, name, key, max_frames, device)
        for group in ("euroc", "kitti_raw", "synthetic")
        for name in groups[group]
        for key in keys
    ]
    report: dict[str, Any] = {
        "resolution_hw": (cfg_get(real, "data.height"), cfg_get(real, "data.width")),
        "depth_range_m": [cfg_get(real, "eval.min_depth"), cfg_get(real, "eval.max_depth")],
        "alignment": "one median scale per frame unless stated",
        "weights": WEIGHTS,
        "groups": {},
    }
    size = tuple(report["resolution_hw"])
    for name in (*groups["euroc"], *groups["kitti_raw"]):
        print(f"[real] {name}: {len(load_cached(name, size, max_frames))} frames", flush=True)
    results = {}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(evaluate_task, task): task[:3] for task in tasks}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            print(f"[real] {len(results)}/{len(tasks)} {futures[future][1:]}", flush=True)
    for group, names in groups.items():
        per_seq = {}
        for name in names:
            about = results[group, name, keys[0]][0]
            per_seq[name] = about | {"methods": {k: results[group, name, k][1] for k in keys}}
        pooled = {k: [r for name in names for r in results[group, name, k][2]] for k in keys}
        report["groups"][group] = {
            "sequences": per_seq,
            "pooled": {
                k: _headline(_aggregate([r for r in v if r.get("ok")]))
                | {
                    "mean_over_frames": mean_metrics(v),
                    "pairs_ok": sum(bool(r.get("ok")) for r in v),
                    "pairs": len(v),
                }
                for k, v in pooled.items()
            },
        }
    save_json(OUT / "metrics.json", report)
    for group, data in report["groups"].items():
        for key, row in data["pooled"].items():
            m = row["mean_over_frames"]
            print(
                f"{group:10s} {key:40s} AbsRel {m.get('abs_rel', float('nan')):.3f} "
                f"d1 {m.get('delta1', float('nan')):.3f} RMSE {m.get('rmse', float('nan')):.2f} "
                f"rot {row['rotation_deg']:.3f} trans {row['translation_deg']:.1f}"
            )


def run_cpp(binary: str, frames_per_drive: int, runs: int) -> None:
    """Same real frames through PyTorch and the C++ binary: difference and time per frame."""
    import time

    from monogeo.export import DepthHeadExport, export_onnx

    cfg = load_config("configs/kitti.yaml")
    threads = 4
    set_threads(threads)
    size = (cfg_get(cfg, "data.height"), cfg_get(cfg, "data.width"))
    net = DepthHeadExport(load_depth_model(cfg)).eval()
    work = Path("artifacts/real")
    work.mkdir(parents=True, exist_ok=True)
    onnx_path = work / "depth_net.onnx"
    export_onnx(net, torch.zeros(1, 3, *size), onnx_path)
    rows = []
    for name in cfg_get(cfg, "data.test_sequences"):
        seq = load_sequence(name, size=size, num_frames=5000, verbose=False)
        for i in np.linspace(0, len(seq) - 1, frames_per_drive).astype(int):
            x = torch.from_numpy(seq.frames[i].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            x = x.contiguous()
            x.numpy().tofile(work / "input.bin")
            with torch.no_grad():
                for _ in range(5):
                    y = net(x)
                t0 = time.perf_counter()
                for _ in range(runs):
                    net(x)
                python_ms = (time.perf_counter() - t0) / runs * 1000.0
            y.numpy().astype(np.float32).tofile(work / "python.bin")
            timing = work / "timing.json"
            cmd = [binary, "--onnx", onnx_path, "--input", work / "input.bin", "--compare"]
            cmd += [work / "python.bin", "--timing-json", timing, "--runs", runs, "--warmup", 5]
            cmd += ["--threads", threads, "--quiet"]
            subprocess.run([str(c) for c in cmd], check=True)
            t = json.loads(timing.read_text())
            rows.append(
                {
                    "sequence": name,
                    "frame": int(i),
                    # Self-supervised depth has no unit, so also compare with its own size.
                    "max_abs_diff": t["parity_max_abs_diff"],
                    "mean_abs_diff": t["parity_mean_abs_diff"],
                    "max_depth": float(y.max()),
                    "max_diff_over_max_depth": t["parity_max_abs_diff"] / float(y.max()),
                    "cpp_mean_ms": t["mean_ms"],
                    "python_mean_ms": python_ms,
                }
            )
    cpp, py = (np.mean([r[k] for r in rows]) for k in ("cpp_mean_ms", "python_mean_ms"))
    summary = {
        "frames": len(rows),
        "threads": threads,
        "runs_per_frame": runs,
        "max_abs_diff": max(r["max_abs_diff"] for r in rows),
        "max_diff_over_max_depth": max(r["max_diff_over_max_depth"] for r in rows),
        "cpp_mean_ms": float(cpp),
        "python_mean_ms": float(py),
        "speedup": float(py / cpp),
        "per_frame": rows,
    }
    save_json(OUT / "cpp_parity.json", summary)
    print({k: v for k, v in summary.items() if k != "per_frame"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--max-frames", type=int, default=5000)
    ev.add_argument("--workers", type=int, default=4)
    ev.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cpp = sub.add_parser("cpp")
    cpp.add_argument("--binary", default="cpp/build/depth_infer")
    cpp.add_argument("--frames-per-drive", type=int, default=4)
    cpp.add_argument("--runs", type=int, default=30)
    args = ap.parse_args()
    if args.command == "eval":
        run_eval(args.max_frames, args.workers, args.device)
    else:
        run_cpp(args.binary, args.frames_per_drive, args.runs)


if __name__ == "__main__":
    main()
