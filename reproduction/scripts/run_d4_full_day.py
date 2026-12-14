#!/usr/bin/env python3
"""Extend the frozen D4 comparison to unused windows of the December capture."""

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

import run_d3_pilot as d3
from run_d3_batch import local_iso, use_order_manager_lookup
from report_tables import MODES, RESULT_METRICS, write_comparisons, write_quarters, write_summary
from run_d4_controller import COMPARE_COLUMNS, CONTROLLER, PACING, install_forecast


STRATEGIES = {"pacing": "Pacing", **MODES}


def select_remaining_windows(prepared, manifest, used):
    """Take the first available full window and continue past its end buffer."""
    symbol = manifest["symbol"]
    split = pd.read_parquet(prepared / f"artifacts/splits/{symbol.lower()}_state_splits.parquet")
    signals = pd.read_parquet(
        prepared / f"artifacts/imm_predictive_signals/{symbol}/signals.parquet",
        columns=["local_timestamp", "signal_ready"],
    )
    time = split.local_timestamp.to_numpy(np.int64)
    if not np.all(np.diff(time) > 0) or not np.array_equal(time, signals.local_timestamp):
        raise ValueError("Mismatched or non-increasing decision timestamps")
    eligible = (
        split.split.eq(manifest["pilot"]["split"]) & split.lookback_64_ready & signals.signal_ready
    ).to_numpy()
    valid = split.transition_valid.to_numpy()
    episode_edges = np.r_[0, np.flatnonzero(np.diff(split.experiment_episode_id)) + 1, len(time)]
    used_intervals = sorted((w["pilot"]["start_ms"], w["pilot"]["buffered_end_ms"]) for w in used)
    duration = manifest["pilot"]["duration_ms"]
    windows = []
    for left, right in zip(episode_edges[:-1], episode_edges[1:]):
        available = np.flatnonzero(eligible[left:right])
        if not len(available):
            continue
        start = left + available[0]
        while start < right:
            target_end = int(time[start]) + duration
            end = int(time.searchsorted(target_end)) + 1
            if end >= right:
                break
            overlap = next((b for a, b in used_intervals if a <= time[end] and b >= time[start]), None)
            if overlap is not None:
                start = int(time.searchsorted(overlap, side="right"))
                continue
            if not (eligible[start:end + 1].all() and valid[start:end].all()):
                raise ValueError("Unusable states inside a selected window")
            windows.append({
                "window": f"extra{len(windows) + 1:02d}",
                "start_msk": local_iso(time[start]),
                "target_end_msk": local_iso(target_end),
                "capture_quarter": 1 + (int(time[start]) - int(time[0])) // 21_600_000,
                "pilot": {
                    "split": manifest["pilot"]["split"], "duration_ms": duration,
                    "segment_start_idx": int(left), "start_idx": int(start), "buffered_end_idx": end,
                    "segment_start_ms": int(time[left]), "start_ms": int(time[start]),
                    "target_end_ms": target_end, "buffered_end_ms": int(time[end]),
                },
            })
            start = end + 1
    return windows


class ForestPredictor:
    """Use the frozen numerical decision trees in their original summation order."""

    def __init__(self, model, library):
        if model.get_params()["loss"] != "squared_error" or model.n_trees_per_iteration_ != 1:
            raise ValueError("Expected a single-output squared-error model")
        trees = [group[0].nodes for group in model._predictors]
        self.baseline = float(model._baseline_prediction.item())
        self.columns = model.n_features_in_
        self.roots = np.r_[0, np.cumsum([len(tree) for tree in trees[:-1]])].astype(np.int32)
        nodes = np.concatenate(trees)
        if nodes["is_categorical"].any():
            raise ValueError("Expected numerical splits")
        base = np.repeat(self.roots, [len(tree) for tree in trees])
        self.arguments = (
            self.pointer(np.where(nodes["is_leaf"], -1, nodes["left"] + base), np.int32),
            self.pointer(nodes["right"] + base, np.int32),
            self.pointer(nodes["feature_idx"], np.int32),
            self.pointer(nodes["num_threshold"], np.float64),
            self.pointer(nodes["value"], np.float64),
            self.pointer(nodes["missing_go_to_left"], np.uint8),
        )
        self.root_pointer = self.roots.ctypes.data_as(ctypes.c_void_p)
        self.library = ctypes.CDLL(str(library))
        self.call = self.library.predict_d4_forest
        self.call.restype = None
        pointer = ctypes.c_void_p
        self.call.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                             pointer, ctypes.c_int, *([pointer] * 6)]

    @staticmethod
    def pointer(array, dtype):
        return np.ascontiguousarray(array, dtype=dtype).ctypes.data_as(ctypes.c_void_p)

    def predict(self, features):
        features = np.ascontiguousarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.columns:
            raise ValueError("Wrong number of fill-model input features")
        output = np.empty(len(features), dtype=np.float64)
        self.call(output.ctypes.data_as(ctypes.c_void_p), features.ctypes.data_as(ctypes.c_void_p),
                  len(features), self.columns, self.baseline, self.root_pointer, len(self.roots),
                  *self.arguments)
        return output


def optimize_simulator(scope):
    """Cache immutable market objects and retire orders after they become inactive."""
    from mmrl.simulator import TradeEvent

    data = scope["data"]
    data.book = lru_cache(maxsize=24_000)(data.book)
    slicer = data.trade_slicer
    times = slicer.ts.tolist()
    ticks = slicer.tick_size
    events = tuple(
        TradeEvent(int(timestamp), int(round(float(price) / ticks)), float(qty), bool(maker))
        for timestamp, price, qty, maker in slicer.trades[
            ["effective_timestamp_us", "price", "qty", "is_buyer_maker"]
        ].itertuples(index=False, name=None)
    )

    def cached_events(start, end):
        return events[bisect_left(times, start):bisect_left(times, end)]

    slicer.events = cached_events

    class CompactEnvironment(scope["ContinuityIMMMarketMakingEnv"]):
        def step(self, action):
            result = super().step(action)
            manager = self.simulator.order_manager
            manager._orders = {key: order for key, order in manager._orders.items() if order.active}
            return result

    scope["ContinuityIMMMarketMakingEnv"] = CompactEnvironment


@lru_cache(maxsize=1)
def load_segment(repo, root, config_text, manifest_text):
    scope = d3.load_pilot_window(repo, root, json.loads(config_text), json.loads(manifest_text))
    use_order_manager_lookup()
    optimize_simulator(scope)
    return scope


@lru_cache(maxsize=1)
def get_models(path, library):
    models = joblib.load(path)
    if library is not None:
        for definition in models.values():
            model = definition["model"]
            optimized = ForestPredictor(model, library)
            # Include typical values, the training split thresholds and NaNs.
            rand = np.random.default_rng(10802)
            samples = rand.normal(0.0, 3.0, (500, model.n_features_in_))
            samples[::13, 0] = np.nan
            for tree_group in model._predictors:
                for node in tree_group[0].nodes:
                    if not node["is_leaf"]:
                        sample = np.zeros(model.n_features_in_)
                        sample[node["feature_idx"]] = node["num_threshold"]
                        samples = np.vstack([samples, sample])
            np.testing.assert_array_equal(optimized.predict(samples), model.predict(samples))
            definition["model"] = optimized
    return models


def evaluate(scope, window, seed, episode, models):
    bundle = scope["load_snapshot_bundle"](seed, PACING, episode)
    pilot = window["pilot"]
    local_start = int(scope["data"].timestamp_ms.searchsorted(pilot["start_ms"]))
    if scope["data"].timestamp_ms[local_start] != pilot["start_ms"]:
        raise ValueError("Selected start is missing from the replay data")
    frozen_exposure = scope["outstanding_order_exposure"]
    frozen_alarm = scope["calibrated_fill_alarm"]
    rows = []
    traces = {}
    end_and_steps = set()
    for mode, strategy in STRATEGIES.items():
        label = PACING
        scope["outstanding_order_exposure"] = frozen_exposure
        scope["calibrated_fill_alarm"] = frozen_alarm
        if mode != "pacing":
            install_forecast(scope, models[mode])
            label = CONTROLLER
        metrics, trace = scope["rollout_d3"](bundle, local_start, pilot["split"], label, episode)
        if metrics["terminal_reason"] != "time_limit" or not metrics["horizon_completed"]:
            raise RuntimeError(f"Incomplete replay for {window['window']}, {seed}, {mode}")
        end_ms = pilot["start_ms"] + round(metrics["elapsed_minutes"] * 60_000)
        if not pilot["target_end_ms"] <= end_ms < pilot["buffered_end_ms"]:
            raise RuntimeError(f"Replay ended outside the planned window {window['window']}")
        end_and_steps.add((end_ms, metrics["steps"]))
        trace["seed"] = seed
        trace["start_idx"] = pilot["start_idx"]
        trace["strategy"] = strategy
        trace["actor_checkpoint_label"] = PACING
        traces[mode] = trace
        rows.append({
            "window": window["window"], "capture_quarter": window.get("capture_quarter"),
            "start_msk": window["start_msk"], "end_msk": local_iso(end_ms),
            "seed": seed, "strategy": strategy, "actor_checkpoint_label": PACING,
            **{metric: metrics[metric] for metric in (*RESULT_METRICS, "budget_feasible", "steps")},
            "active_signal_fraction": float(trace.context_fill_alarm.gt(1e-8).mean()),
            "mean_signal": float(trace.context_fill_alarm.mean()),
        })
    scope["outstanding_order_exposure"] = frozen_exposure
    scope["calibrated_fill_alarm"] = frozen_alarm
    if len(end_and_steps) != 1:
        raise RuntimeError("The paired rollouts use different decision timelines")
    return rows, traces


def replay_job(repo, root, config_text, manifest_text, window, seed, episode, model_path, library, destination):
    scope = load_segment(repo, root, config_text, manifest_text)
    models = get_models(model_path, library)
    rows, traces = evaluate(scope, window, seed, episode, models)
    with TemporaryDirectory(prefix=".pair-", dir=destination.parent) as temp:
        staged = Path(temp) / "pair"
        staged.mkdir()
        for row, (mode, trace) in zip(rows, traces.items(), strict=True):
            name = f"{mode}.parquet"
            row["trace"] = f"runs/{window['window']}/{seed}/{name}"
            trace.to_parquet(staged / name, compression="zstd", index=False)
        (staged / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        staged.rename(destination)
    return rows


def verify_pilot(scope, models, window, config, reference, d3_reference):
    seed = 10802
    _, traces = evaluate(scope, window, seed, config["branch_episodes"], models)
    frame = pd.read_csv(d3_reference / "results.csv")
    row = frame.loc[frame.seed.eq(seed) & frame.window.eq(window["window"]) & frame.strategy.eq("Pacing")].iloc[0]
    pd.testing.assert_frame_equal(
        pd.read_parquet(d3_reference / row.trace, columns=COMPARE_COLUMNS),
        traces["pacing"][COMPARE_COLUMNS], check_exact=True,
    )
    for mode in MODES:
        old_trace = pd.read_parquet(reference / "traces" / f"{window['window']}_{seed}_{mode}.parquet")
        pd.testing.assert_frame_equal(old_trace, traces[mode][old_trace.columns], check_exact=True)


def write_results(rows, output):
    frame = pd.DataFrame(rows).sort_values(["start_msk", "seed", "strategy"], kind="stable")
    frame.to_csv(output / "results.csv", index=False)
    write_summary(frame, output, sort=True)
    paired = write_comparisons(frame, output)
    write_quarters(frame, paired, output)


def run(repo, prepared, archive, reference, model_dir, output, workers):
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    old = json.loads((reference / "manifest.json").read_bytes())
    d3_reference = (reference / old["ref"]).resolve()
    d3_manifest = json.loads((d3_reference / "manifest.json").read_bytes())
    config_text = (repo / d3.CONFIG).read_text()
    config = json.loads(config_text)
    model_path = model_dir / "models.joblib"
    if (manifest.get("trade_clock") != "receipt" or manifest["replay_trade_offset_ms"] != 0
            or manifest["capture"] != d3_manifest["capture"] or config["seeds"] != old["seeds"]
            or manifest["signal_model_sha256"] != d3_manifest["signal_model_sha256"]
            or config["method_digest"] != d3_manifest["method_digest"]
            or hashlib.sha256(model_path.read_bytes()).hexdigest() != old["fill_model_sha256"]):
        raise ValueError("Inputs differ from the frozen December experiment")
    windows = select_remaining_windows(prepared, manifest, old["windows"])
    if not windows:
        raise ValueError("No unused eligible windows")
    plan = {
        "scope": "unused windows within the same December recording",
        "capture": manifest["capture"], "trade_clock": "receipt",
        "selection": "first eligible unused 30-minute window; continue after the buffered end",
        "windows": windows, "seeds": config["seeds"], "budget": config["target_budget"],
        "actor_checkpoint_sha256": {s: h[PACING] for s, h in d3_manifest["checkpoint_sha256"].items()},
        "signal_model_sha256": manifest["signal_model_sha256"], "fill_model_sha256": old["fill_model_sha256"],
        "reference": os.path.relpath(reference, output),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if (output / saved["reference"]).resolve() == reference:
            saved["reference"] = plan["reference"]
        if saved != plan:
            raise ValueError("The existing output was created with a different plan")
    else:
        path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    rows_by_pair = {}
    d3.configure_worker()
    with TemporaryDirectory(prefix=".d4-full-day-", dir=output) as temp:
        root = Path(temp)
        mac = sys.platform == "darwin"
        compiler = shutil.which("clang", path="/usr/bin") if mac else shutil.which("clang")
        library = root / ("predict.dylib" if mac else "predict.so") if compiler else None
        if library is not None:
            shared = ["-dynamiclib", "-Wl,-adhoc_codesign"] if mac else ["-shared"]
            subprocess.run(
                [compiler, "-O3", "-fno-fast-math", "-ffp-contract=off", *shared, "-fPIC",
                 str(Path(__file__).with_name("d4_forest_predict.c")), "-o", str(library)], check=True,
            )
        for seed in config["seeds"]:
            hashes = d3.restore_checkpoints(archive, root, seed, config["branch_episodes"])
            if hashes[PACING] != plan["actor_checkpoint_sha256"][str(seed)]:
                raise ValueError(f"Wrong Pacing checkpoint for {seed}")

        def build_segment(key, window):
            runtime = root / key
            info = {**manifest, "pilot": window["pilot"]}
            d3.slice_inputs(repo, prepared, runtime, info)
            (runtime / "checkpoints").symlink_to(root / "checkpoints", target_is_directory=True)
            return runtime, json.dumps(info)

        anchor = old["windows"][0]
        anchor_root, anchor_meta = build_segment("anchor", anchor)
        verify_pilot(load_segment(repo, anchor_root, config_text, anchor_meta),
                     get_models(model_path, library), anchor, config, reference, d3_reference)
        load_segment.cache_clear()
        print(f"Pilot traces matched exactly. {len(windows)} windows × {len(config['seeds'])} seeds.", flush=True)

        groups = {}
        for window in windows:
            groups.setdefault(window["pilot"]["segment_start_idx"], []).append(window)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=d3.configure_worker,
        ) as pool:
            jobs = {}
            for key, group in groups.items():
                # The reference-price tracker starts at the same market episode
                # boundary, so all windows in this segment can reuse its state.
                runtime, segment_meta = build_segment(f"segment_{key}", group[-1])
                for window in group:
                    name = window["window"]
                    for seed in config["seeds"]:
                        destination = output / "runs" / name / str(seed)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        saved = destination / "metrics.json"
                        if saved.is_file():
                            rows_by_pair[(name, seed)] = json.loads(saved.read_bytes())
                        else:
                            job = pool.submit(replay_job, repo, runtime, config_text, segment_meta, window, seed,
                                              config["branch_episodes"], model_path, library, destination)
                            jobs[job] = (name, seed)
            total = len(windows) * len(config["seeds"])
            for job in as_completed(jobs):
                key = jobs[job]
                rows_by_pair[key] = job.result()
                n = len(rows_by_pair)
                if n % 5 == 0 or n == total:
                    print(f"{n}/{total} window-seed pairs complete", flush=True)
    write_results([row for rows in rows_by_pair.values() for row in rows], output)
    print(output / "results.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "prepared", "checkpoints", "reference", "models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    run(args.repo_root.resolve(), args.prepared.resolve(), args.checkpoints.resolve(),
        args.reference.resolve(), args.models.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
