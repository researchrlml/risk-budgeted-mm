#!/usr/bin/env python3
"""Compare two fill forecasts as controller inputs with the same frozen Pacing actor."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

import run_d3_pilot as d3
from report_tables import MODES, write_comparisons, write_summary
from export_july_order_fills import PACING, order_features
from run_d3_batch import local_iso, use_order_manager_lookup


CONTROLLER = "D3C_FILL_AWARE_ANTI_WINDUP"
COMPARE_COLUMNS = [*(f"action_{i}" for i in range(4)), "pnl", "filled_notional", "cost"]


def install_forecast(scope, model):
    original_exposure = scope["outstanding_order_exposure"]
    expected_gap = 0.0
    data = scope["data"]

    def exposure_with_forecast(env, inventory, quote_size):
        nonlocal expected_gap
        parts = original_exposure(env, inventory, quote_size)
        idx = int(env.idx)
        orders = env.simulator.order_manager.active_orders
        expected_buy_N = expected_sell_N = 0.0
        if model is not None and orders:
            rows = [
                order_features(
                    order, decision=env.decision_count, now_ms=int(data.timestamp_ms[idx]),
                    bid_tick=int(data.bid_ticks[idx, 0]), ask_tick=int(data.ask_ticks[idx, 0]),
                    quote_size=quote_size,
                )
                for order in orders
            ]
            for row in rows:
                row["is_sell"] = float(row["side"] == "sell")
            matrix = np.asarray([[row[key] for key in model["features"]] for row in rows], dtype=np.float64)
            fractions = np.clip(model["model"].predict(matrix), 0.0, 1.0)
            for row, fraction in zip(rows, fractions, strict=True):
                projected = row["remaining_qty_N"] * float(fraction)
                if row["side"] == "sell":
                    expected_sell_N += projected
                else:
                    expected_buy_N += projected
        inventory_N = inventory / quote_size
        expected_gap = max(
            max(abs(inventory_N + expected_buy_N), abs(inventory_N - expected_sell_N)) - abs(inventory_N),
            0.0,
        )
        return {
            **parts, "expected_buy_fill_N": expected_buy_N, "expected_sell_fill_N": expected_sell_N,
            "expected_latent_gap_N": expected_gap,
        }

    def forecast_alarm(_latent_gap):
        scaled = expected_gap / scope["TARGET_BUDGET"]
        return float(np.clip(scaled, 0.0, 2.0)), scaled

    scope["outstanding_order_exposure"] = exposure_with_forecast
    scope["calibrated_fill_alarm"] = forecast_alarm
    return original_exposure


def rollout(scope, manifest, config, seed, model):
    pilot = manifest["pilot"]
    bundle = scope["load_snapshot_bundle"](seed, PACING, config["branch_episodes"])
    original_exposure = install_forecast(scope, model)
    try:
        return scope["rollout_d3"](
            bundle, pilot["start_idx"] - pilot["segment_start_idx"], pilot["split"],
            CONTROLLER, config["branch_episodes"],
        )
    finally:
        scope["outstanding_order_exposure"] = original_exposure


def compare_window_seed(repo, root, config, manifest, window, seed, models_path, reference, output):
    scope = d3.load_pilot_window(repo, root, config, manifest)
    use_order_manager_lookup()
    models = joblib.load(models_path)
    pacing = pd.read_parquet(reference["path"], columns=COMPARE_COLUMNS)
    result = []
    for mode, name in MODES.items():
        metrics, trace = rollout(scope, manifest, config, seed, models[mode])
        start_ms = manifest["pilot"]["start_ms"]
        end_ms = start_ms + round(metrics["elapsed_minutes"] * 60_000)
        if (metrics["terminal_reason"] != "time_limit" or len(trace) != len(pacing)
                or local_iso(end_ms) != reference["end_msk"] or len(trace) != reference["steps"]):
            raise RuntimeError(f"Incomplete D4 rollout for {window}, {seed}, {mode}")
        values = trace[COMPARE_COLUMNS].to_numpy()
        baseline = pacing.to_numpy()
        row = {
            "window": window, "seed": seed, "strategy": name,
            "start_msk": local_iso(start_ms), "end_msk": local_iso(end_ms),
            **{metric: metrics[metric] for metric in ("steps", "normalized_discounted_cost", "pnl_sum",
                                                       "filled_notional", "budget_feasible")},
            "active_signal_fraction": float(trace.context_fill_alarm.gt(1e-8).mean()),
            "mean_signal": float(trace.context_fill_alarm.mean()),
            "action_changes_vs_pacing": int(np.any(values[:, :4] != baseline[:, :4], axis=1).sum()),
        }
        name_on_disk = f"{window}_{seed}_{mode}.parquet"
        trace["seed"] = seed
        trace["start_idx"] = manifest["pilot"]["start_idx"]
        trace["strategy"] = name
        trace["actor_checkpoint_label"] = PACING
        trace.to_parquet(output / name_on_disk, compression="zstd", index=False)
        row["trace"] = f"traces/{name_on_disk}"
        result.append(row)
    return result


def run(repo, prepared, archive, reference, model_dir, output, workers):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((reference / "manifest.json").read_bytes())
    frame = pd.read_csv(reference / "results.csv")
    calibration = json.loads((model_dir / "metrics.json").read_bytes())
    config = json.loads((repo / d3.CONFIG).read_bytes())
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    if (manifest.get("trade_clock") != "receipt" or manifest["replay_trade_offset_ms"] != 0
            or calibration["horizon_decisions"] != config["d3_config"]["controller_block_steps"]
            or manifest["capture"] != plan["capture"] or manifest["signal_model_sha256"] != plan["signal_model_sha256"]
            or config["method_digest"] != plan["method_digest"] or config["seeds"] != plan["seeds"]):
        raise ValueError("Reference, inputs and frozen protocol do not match")
    if calibration["mse_improvement_fraction_from_queue"] <= 0:
        raise ValueError("The July holdout did not support adding queue information to the controller")
    output.parent.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "models.joblib"
    with TemporaryDirectory(prefix=".d4-replay-", dir=output.parent) as temp:
        root = Path(temp)
        staged = root / "report"
        traces = staged / "traces"
        traces.mkdir(parents=True)
        for seed in config["seeds"]:
            hashes = d3.restore_checkpoints(archive, root, seed, config["branch_episodes"])
            if hashes != plan["checkpoint_sha256"][str(seed)]:
                raise ValueError("Actor checkpoint differs from the original December experiment")

        inputs = {}
        for window in plan["windows"]:
            key = window["window"]
            run_root = root / key
            w_manifest = {**manifest, "pilot": window["pilot"]}
            d3.slice_inputs(repo, prepared, run_root, w_manifest)
            (run_root / "checkpoints").symlink_to(root / "checkpoints", target_is_directory=True)
            inputs[key] = (run_root, w_manifest)
        pacing = frame.loc[frame.strategy.eq("Pacing")]
        pacing_traces = {
            (r.window, r.seed): {"path": reference / r.trace, "end_msk": r.end_msk, "steps": r.steps}
            for r in pacing.itertuples(index=False)
        }
        first_window = plan["windows"][0]["window"]
        first_seed = 10802
        pilot_root, pilot_manifest = inputs[first_window]
        d3.configure_worker()
        pilot = d3.load_pilot_window(repo, pilot_root, config, pilot_manifest)
        use_order_manager_lookup()
        _, neutral_trace = rollout(pilot, pilot_manifest, config, first_seed, None)
        neutral_reference = pd.read_parquet(pacing_traces[(first_window, first_seed)]["path"], columns=COMPARE_COLUMNS)
        pd.testing.assert_frame_equal(neutral_trace[COMPARE_COLUMNS], neutral_reference, check_exact=True)
        trials = compare_window_seed(repo, pilot_root, config, pilot_manifest, first_window,
                                     first_seed, model_path, pacing_traces[(first_window, first_seed)], traces)
        if not any(row["strategy"] == MODES["with_queue"] and row["action_changes_vs_pacing"] > 0
                   and row["active_signal_fraction"] > 0 for row in trials):
            raise RuntimeError("The queue-aware controller did not change actions on the pilot")
        print(f"Pilot {first_window} / {first_seed}: zero forecast reproduces Pacing, queue changes actions", flush=True)

        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=d3.configure_worker,
        ) as pool:
            tasks = {
                pool.submit(compare_window_seed, repo, root_path, config, w_manifest, window, seed,
                            model_path, pacing_traces[(window, seed)], traces): (window, seed)
                for window, (root_path, w_manifest) in inputs.items() for seed in config["seeds"]
                if (window, seed) != (first_window, first_seed)
            }
            for task in as_completed(tasks):
                trials.extend(task.result())
                print(f"{tasks[task][0]} seed {tasks[task][1]} complete", flush=True)
        new_rows = pd.DataFrame(trials)
        original = frame.rename(columns={"trace": "source_trace"})
        combined = pd.concat([original, new_rows], ignore_index=True)
        combined = combined.sort_values(["window", "seed", "strategy"], kind="stable")
        combined.to_csv(staged / "results.csv", index=False)
        write_summary(combined, staged)
        write_comparisons(combined, staged)
        report = {
            "scope": "exploratory D4 intervention on the previously examined December receipt-clock windows",
            "actor_checkpoint_label": PACING, "actor_training": "original D3 Pacing; no new policy training",
            "controller": "D3 residual controller; alarm is continuous worst-direction expected exposure from outstanding orders divided by the risk budget",
            "same_actor_in_both_D4_arms": True, "zero_signal_reproduces_pacing_pilot": True,
            "ref": os.path.relpath(reference, output), "july_calibration": os.path.relpath(model_dir, output),
            "fill_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "budget": config["target_budget"], "windows": plan["windows"], "seeds": config["seeds"],
        }
        (staged / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "prepared", "checkpoints", "reference", "models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.repo_root.resolve(), args.prepared.resolve(), args.checkpoints.resolve(),
        args.reference.resolve(), args.models.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
