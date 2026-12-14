#!/usr/bin/env python3
"""Score the fixed July fill forecasters on the already recorded December Pacing actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from export_july_order_fills import replay_episode
from fit_order_fill_signal import feature_matrix, scores
from run_d3_batch import use_order_manager_lookup
import run_d3_pilot as d3


def extract(repo, root, config, manifest, window, seed, trace_path):
    scope = d3.load_pilot_window(repo, root, config, manifest)
    use_order_manager_lookup()
    trace = pd.read_parquet(trace_path, columns=["step", "cost", "reward", *[f"action_{i}" for i in range(4)]])
    n = len(trace)
    if not np.array_equal(trace.step, np.arange(1, n + 1)):
        raise ValueError(f"Invalid order of decisions in {trace_path}")
    pilot = manifest["pilot"]
    start = pilot["start_idx"] - pilot["segment_start_idx"]
    env = scope["make_env"](scope["data"], scope["signals"], seed + 1, scope["EVAL_EPISODE_MINUTES"])
    env.reset(split_name=pilot["split"], start_idx=start, require_full_duration=True)
    indices = [start]
    for _ in range(n):
        env.idx = env._find_next_decision_idx()
        indices.append(env.idx)
    if scope["data"].timestamp_ms[indices[-1]] < pilot["target_end_ms"]:
        raise ValueError(f"Recorded actions end before the evaluation horizon in {trace_path}")
    branch = {
        "state_idx": np.asarray(indices[:-1]),
        "next_state_idx": np.asarray(indices[1:]),
        "done": np.arange(n) == n - 1,
        "action": trace[[f"action_{i}" for i in range(4)]].to_numpy(np.float32),
        "cost": trace.cost.to_numpy(np.float32),
        "reward": trace.reward.to_numpy(np.float32),
    }
    orders, verify = replay_episode(
        scope, branch, seed, 0, config["d3_config"]["controller_block_steps"], split_name=pilot["split"],
    )
    orders["window"] = window
    verify["window"] = window
    return orders.loc[orders.full_horizon], verify


def score(orders, model_dir, calibration):
    fixed_models = joblib.load(model_dir / "models.joblib")
    orders = orders.reset_index(drop=True)
    for name, spec in fixed_models.items():
        orders[f"prediction_{name}"] = np.clip(
            spec["model"].predict(feature_matrix(orders, spec["features"])), 0, 1,
        )
    orders["prediction_constant"] = calibration["metrics"]["constant"]["mean_prediction"]
    segments = {}
    for window, part in [("all", orders), *orders.groupby("window")]:
        target = part.filled_fraction.to_numpy()
        weights = part.remaining_qty_N.to_numpy()
        values = {name: scores(target, part[f"prediction_{name}"].to_numpy(), weights)
                  for name in ("constant", "without_queue", "with_queue")}
        segments[window] = {
            "orders": len(part),
            "metrics": values,
            "mse_improvement_fraction_from_queue": 1.0 - values["with_queue"]["mse"] / values["without_queue"]["mse"],
        }
    return orders, segments


def run(repo, prepared, reference, model_dir, output, workers):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((reference / "manifest.json").read_bytes())
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    config = json.loads((repo / d3.CONFIG).read_bytes())
    calibration = json.loads((model_dir / "metrics.json").read_bytes())
    if (manifest.get("trade_clock") != "receipt" or manifest["capture"] != plan["capture"]
            or manifest["signal_model_sha256"] != plan["signal_model_sha256"]
            or config["method_digest"] != plan["method_digest"]
            or calibration["horizon_decisions"] != config["d3_config"]["controller_block_steps"]):
        raise ValueError("Prepared inputs are incompatible with the frozen evaluation")
    controls = pd.read_csv(reference / "results.csv").query("strategy == 'Pacing'")
    if len(controls) != len(plan["windows"]) * len(plan["seeds"]):
        raise ValueError("A Pacing trace is required for every window and seed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".december-fill-check-", dir=output.parent) as temp:
        root = Path(temp)
        staged = root / "report"
        staged.mkdir()
        windows = {}
        for w in plan["windows"]:
            run_root = root / w["window"]
            w_manifest = {**manifest, "pilot": w["pilot"]}
            d3.slice_inputs(repo, prepared, run_root, w_manifest)
            windows[w["window"]] = (run_root, w_manifest)
        tables = []
        integrity = []
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=d3.configure_worker,
        ) as pool:
            tasks = []
            for row in controls.itertuples(index=False):
                run_root, window_manifest = windows[row.window]
                tasks.append(pool.submit(extract, repo, run_root, config, window_manifest,
                                         row.window, row.seed, reference / row.trace))
            for task in as_completed(tasks):
                orders, replay = task.result()
                tables.append(orders)
                integrity.append(replay)
                print(replay["window"], replay["seed"], len(orders), flush=True)
        frame = pd.concat(tables, ignore_index=True).sort_values(["window", "seed", "decision", "order_id"])
        scored, segments = score(frame, model_dir, calibration)
        scored.to_parquet(staged / "predictions.parquet", compression="zstd", index=False)
        report = {
            "scope": "Frozen July models, scored on paused-before-decision December receipt-clock Pacing observations",
            "fill_model_sha256": hashlib.sha256((model_dir / "models.joblib").read_bytes()).hexdigest(),
            "horizon_decisions": calibration["horizon_decisions"],
            "replay_integrity": sorted(integrity, key=lambda x: (x["window"], x["seed"])),
            "segments": segments,
        }
        (staged / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    print(json.dumps(segments, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "prepared", "reference", "models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.repo_root.resolve(), args.prepared.resolve(), args.reference.resolve(),
        args.models.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
