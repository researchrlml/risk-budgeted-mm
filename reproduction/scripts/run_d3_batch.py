#!/usr/bin/env python3
"""Replay the three frozen D3 strategies across December windows and all protocol seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import run_d3_pilot as d3


LOCAL_TZ = "Europe/Moscow"
SELECTION = "First complete eligible 30-minute window in each equal time interval of the capture"
METRICS = ("normalized_discounted_cost", "pnl_sum", "filled_notional")


def local_iso(timestamp_ms):
    return pd.to_datetime(timestamp_ms, unit="ms", utc=True).tz_convert(LOCAL_TZ).isoformat()


def select_windows(prepared, manifest, count):
    symbol = manifest["symbol"]
    split = pd.read_parquet(prepared / f"artifacts/splits/{symbol.lower()}_state_splits.parquet")
    signals = pd.read_parquet(
        prepared / f"artifacts/imm_predictive_signals/{symbol}/signals.parquet",
        columns=["local_timestamp", "signal_ready"],
    )
    ts = split.local_timestamp.to_numpy(np.int64)
    if not np.all(np.diff(ts) > 0) or not np.array_equal(ts, signals.local_timestamp):
        raise ValueError("Prepared states and signals use different decision timelines")
    duration = manifest["pilot"]["duration_ms"]
    history_ms = manifest["signal_warmup_ms"]
    ready = signals.signal_ready.to_numpy(bool) & split.lookback_64_ready.to_numpy(bool)
    eligible = split.split.eq(manifest["pilot"]["split"]).to_numpy()
    transitions = split.transition_valid.to_numpy(bool)
    episode = split.experiment_episode_id.to_numpy(np.int64)
    episode_edges = np.r_[0, np.flatnonzero(np.diff(episode)) + 1, len(ts)]
    interval_edges = ts[0] + np.arange(count + 1) * (ts[-1] + 1 - ts[0]) // count
    windows = []
    for number, (lower, upper) in enumerate(zip(interval_edges[:-1], interval_edges[1:]), 1):
        for left, right in zip(episode_edges[:-1], episode_edges[1:]):
            first = max(lower, ts[left] + history_ms)
            start = max(int(ts.searchsorted(first)), left + manifest["lookback_snapshots"] - 1)
            if start >= right:
                continue
            end = int(ts.searchsorted(ts[start] + duration)) + 1
            if (end >= right or ts[end] >= upper or not eligible[start:end + 1].all()
                    or not ready[start:end + 1].all() or not transitions[start:end].all()):
                continue
            windows.append({
                "window": f"w{number:02d}",
                "start_msk": local_iso(ts[start]),
                "target_end_msk": local_iso(ts[start] + duration),
                "pilot": {
                    "split": manifest["pilot"]["split"],
                    "duration_ms": duration,
                    "segment_start_idx": int(left),
                    "start_idx": int(start),
                    "buffered_end_idx": end,
                    "segment_start_ms": int(ts[left]),
                    "start_ms": int(ts[start]),
                    "target_end_ms": int(ts[start] + duration),
                    "buffered_end_ms": int(ts[end]),
                },
            })
            break
        else:
            raise ValueError(f"No complete eligible window in capture interval {number}")
    return windows


def use_order_manager_lookup():
    from mmrl.imm import environment

    def discover_live_orders(simulator):
        # ReplaySimulator stores all live orders in OrderManager. Match the
        # notebook environment's reflection filter, source path and sort order.
        found = [
            environment.LiveChildOrder(
                side=order.side,
                price_tick=order.price_tick,
                remaining_qty=float(order.remaining_qty),
                queue_ahead=max(0.0, float(order.queue_ahead_qty)),
                source_path=f"simulator.order_manager._orders[{order.order_id}]",
            )
            for order in simulator.order_manager.active_orders
            if order.remaining_qty > 1e-12
        ]
        return sorted(found, key=lambda order: (order.side, order.price_tick, order.source_path))

    environment.discover_live_child_orders = discover_live_orders


def replay_seed(repo, runtime, config, manifest, seed, destination):
    scope = d3.load_pilot_window(repo, runtime, config, manifest)
    if scope["BRANCH_EPISODES"] != config["branch_episodes"]:
        raise ValueError("Checkpoint episode differs between the notebook and protocol")
    use_order_manager_lookup()
    with TemporaryDirectory(prefix=".seed-", dir=destination.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        metrics = [
            d3.replay_loaded_arm(scope, manifest, seed, label, staged)
            for label in d3.ARMS
        ]
        (staged / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        staged.rename(destination)
    return metrics


def verify_anchor(report_path, windows, plan, outcome, output):
    """Compare metrics and any available traces with the original pilot."""
    report = json.loads(report_path.read_bytes())
    window = next(w for w in windows if w["pilot"]["start_ms"] == report["pilot"]["start_ms"])
    seed = report["seed"]
    for field in ("symbol", "method_digest", "trade_clock", "signal_model_sha256", "torch_version"):
        if plan[field] != report[field]:
            raise ValueError(f"Pilot verification failed for {field}")
    if plan["checkpoint_sha256"][str(seed)] != report["checkpoint_sha256"]:
        raise ValueError("Pilot verification failed for checkpoint SHA-256")
    for current, original in zip(outcome[(window["window"], seed)], report["results"], strict=True):
        if any(current[key] != original[key] for key in original if key != "runtime_seconds"):
            raise ValueError(f"Optimized rollout diverged from the original {current['arm']} pilot")
        if "trace" in original:
            this_trace = output / "runs" / window["window"] / str(seed) / current["trace"]
            old_trace = report_path.parent / original["trace"]
            pd.testing.assert_frame_equal(pd.read_parquet(this_trace), pd.read_parquet(old_trace), check_exact=True)


def make_table(windows, seeds, outcome, output):
    table = []
    for window in windows:
        key = window["window"]
        timings = set()
        for seed in seeds:
            rows = outcome[(key, seed)]
            if [r["label"] for r in rows] != list(d3.ARMS) or any(row["seed"] != seed for row in rows):
                raise ValueError(f"Wrong seed or strategies in {key}, seed {seed}")
            for row in rows:
                timings.add((row["steps"], row["actual_end_ms"]))
                table.append({
                    "window": key,
                    "start_msk": window["start_msk"],
                    "end_msk": local_iso(row["actual_end_ms"]),
                    "seed": seed,
                    "strategy": row["arm"],
                    **{metric: row[metric] for metric in METRICS},
                    "budget_feasible": row["budget_feasible"],
                    "steps": row["steps"],
                    "trace": f"runs/{key}/{seed}/{row['trace']}",
                })
        if len(timings) != 1 or max(end for _, end in timings) > window["pilot"]["buffered_end_ms"]:
            raise ValueError(f"Different evaluation timelines in {key}")
    frame = pd.DataFrame(table)
    temporary = output / ".results.csv"
    frame.to_csv(temporary, index=False)
    temporary.replace(output / "results.csv")
    return frame


def run(repo, prepared, archive, output, count, workers, pilot_report):
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    if manifest.get("trade_clock") != "receipt" or manifest["replay_trade_offset_ms"] != 0:
        raise ValueError("Prepare receipt-clock input before running the batch")
    config = json.loads((repo / d3.CONFIG).read_bytes())
    seeds = config["seeds"]
    windows = select_windows(prepared, manifest, count)
    output.mkdir(parents=True, exist_ok=True)
    outcome = {}
    with TemporaryDirectory(prefix=".d3-batch-", dir=output) as temp:
        runtime = Path(temp)
        hashes = {
            str(seed): d3.restore_checkpoints(archive, runtime, seed, config["branch_episodes"])
            for seed in seeds
        }
        plan = {
            "capture": manifest["capture"],
            "symbol": manifest["symbol"],
            "selection": SELECTION,
            "trade_clock": "receipt",
            "feature_trade_offset_ms": manifest["feature_trade_offset_ms"],
            "replay_trade_offset_ms": 0,
            "signal_model_sha256": manifest["signal_model_sha256"],
            "method_digest": config["method_digest"],
            "budget": config["target_budget"],
            "torch_version": str(d3.torch.__version__),
            "device": "CPU",
            "seeds": seeds,
            "checkpoint_sha256": hashes,
            "windows": windows,
        }
        plan_file = output / "manifest.json"
        if plan_file.exists() and json.loads(plan_file.read_bytes()) != plan:
            raise ValueError("Existing batch output uses a different evaluation plan")
        if not plan_file.exists():
            path = runtime / "manifest.json"
            path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
            path.rename(plan_file)
        for window in windows:
            print(window["window"], window["start_msk"], window["target_end_msk"], flush=True)

        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=d3.configure_worker,
        ) as pool:
            jobs = {}
            for window in windows:
                key = window["window"]
                data = {**manifest, "pilot": window["pilot"]}
                window_root = runtime / key
                d3.slice_inputs(repo, prepared, window_root, data)
                (window_root / "checkpoints").symlink_to(runtime / "checkpoints", target_is_directory=True)
                for seed in seeds:
                    destination = output / "runs" / key / str(seed)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    saved = destination / "metrics.json"
                    if saved.is_file():
                        outcome[(key, seed)] = json.loads(saved.read_bytes())
                    else:
                        future = pool.submit(replay_seed, repo, window_root, config, data, seed, destination)
                        jobs[future] = (key, seed)
            for job in as_completed(jobs):
                key, seed = jobs[job]
                outcome[(key, seed)] = job.result()
                print(f"{key} seed {seed} finished ({len(outcome)}/{len(windows) * len(seeds)})", flush=True)
        if pilot_report is not None:
            verify_anchor(pilot_report, windows, plan, outcome, output)
            print("Original pilot verified for all three strategies", flush=True)
        frame = make_table(windows, seeds, outcome, output)
    print(f"{len(frame)} completed replays: {output / 'results.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pilot-report", type=Path, help="verify the original pilot when it is included")
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.windows < 2 or args.workers < 1:
        parser.error("Provide at least two windows and a positive worker count")
    run(args.repo_root.resolve(), args.prepared.resolve(), args.checkpoints.resolve(),
        args.output.resolve(), args.windows, args.workers, args.pilot_report)


if __name__ == "__main__":
    main()
