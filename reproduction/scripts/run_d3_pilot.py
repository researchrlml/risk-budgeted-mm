#!/usr/bin/env python3
"""Replay Fixed, Pacing and Order-aware on the same prepared D3 pilot window."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import io
import json
import math
import multiprocessing
import os
import random
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from numpy.core.multiarray import _reconstruct
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml


NOTEBOOK = "notebooks/03_fill_aware_residual_dual_d3.ipynb"
CONFIG = "configs/d3_frozen_config.json"
ARMS = {
    "D3A_K4_CONTINUATION": "Fixed",
    "D3B_RESIDUAL_PACING": "Pacing",
    "D3C_FILL_AWARE_ANTI_WINDUP": "Order-aware",
}
# Evaluation definitions from the original D3 notebook. Training and
# validation orchestration cells are not executed.
EVAL_CELLS = {
    4: None, 6: None, 7: None, 8: None, 9: None, 11: {"encode_augmented"}, 19: None,
    20: {"ResidualControllerState", "discounted_mass_fraction", "calibrated_fill_alarm",
         "controller_context", "controller_update"},
    23: {"get_action"},
    25: {"optimizer_to_device", "bundle_from_payload", "branch_dir", "snapshot_checkpoint_path"},
    67: {"load_snapshot_bundle", "rollout_d3"},
}


def load_evaluation(repo, root, config):
    sys.path.insert(0, str(repo / "src"))
    scope = {
        "PROJECT_ROOT": root,
        "DEVICE": torch.device("cpu"),
        "D3_DIR": root / "checkpoints",
        "METHOD_DIGEST": config["method_digest"],
        "TARGET_BUDGET": config["target_budget"],
        "KAPPA_BASE": config["kappa_base"],
        "LAMBDA_BASE": config["lambda_base"],
        "RESIDUAL_MAX": config["residual_max"],
        "ETA_I": config["eta_i"],
        "ETA_P": config["eta_p"],
        "FILL_CONVERSION": config["fill_calibration"]["conversion_factor"],
        "ALARM_THRESHOLD": config["fill_calibration"]["alarm_threshold"],
        "copy": copy, "json": json, "math": math, "random": random, "torch": torch,
        "yaml": yaml, "dataclass": dataclass, "np": np, "pd": pd, "pq": pq, "Path": Path,
        "__name__": __name__,
    }
    notebook = json.loads((repo / NOTEBOOK).read_bytes())
    for cell_index, names in EVAL_CELLS.items():
        filename = f"{NOTEBOOK}, cell {cell_index}"
        tree = ast.parse("".join(notebook["cells"][cell_index]["source"]), filename=filename)
        if names is not None:
            tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
            if {node.name for node in tree.body} != names:
                raise ValueError(f"{filename} does not contain the expected definitions")
        if cell_index == 7:
            loader = next(node for node in tree.body if getattr(node, "name", None) == "load_asset")
            # Remove the read of expert demonstrations, which only enter training.
            loader.body = [
                node for node in loader.body
                if not isinstance(node, ast.Assign)
                or not any(isinstance(target, ast.Name) and target.id in {"demos", "demo_path"}
                           for target in node.targets)
            ]
            ret = loader.body[-1]
            if not isinstance(ret, ast.Return) or ast.unparse(ret.value) != "(data, signals, ready, demos)":
                raise ValueError(f"Unexpected data loader in {filename}")
            ret.value.elts.pop()
        exec(compile(tree, filename, "exec"), scope)

    def safe_cpu_load(path):
        names = ("float32", "float64", "int8", "int32", "int64", "uint8", "uint32", "uint64", "bool")
        dtype_classes = [type(np.dtype(name)) for name in names]
        allowed = [
            np.ndarray, np.dtype,
            (_reconstruct, "numpy._core.multiarray._reconstruct"),
            *dtype_classes,
        ]
        with torch.serialization.safe_globals(allowed):
            payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["completed_episodes"] != config["branch_episodes"]:
            raise ValueError(f"Unexpected training episode in {path}")
        return payload

    scope["torch_load_compat"] = safe_cpu_load
    return scope


def slice_inputs(repo, prepared, root, manifest):
    pilot = manifest["pilot"]
    symbol = manifest["symbol"]
    config_dir = root / "configs"
    config_dir.mkdir(parents=True)
    (config_dir / "simulator.yaml").symlink_to(repo / "configs" / "simulator.yaml")
    data_config = yaml.safe_load((repo / "configs" / "data.example.yaml").read_text())
    trade_clock = manifest.get("trade_clock", "exchange")
    offset_ms = manifest["replay_trade_offset_ms"]
    if trade_clock == "receipt":
        if offset_ms != 0:
            raise ValueError("Receipt timestamps must enter replay with zero offset")
        data_config["trade_alignment_offset_ms"][symbol] = 0
    elif trade_clock != "exchange" or offset_ms != data_config["trade_alignment_offset_ms"][symbol]:
        raise ValueError("Replay offset in the prepared manifest differs from the original D3 config")
    (config_dir / "data.yaml").write_text(yaml.safe_dump(data_config))

    time_filter = [
        ("local_timestamp", ">=", pilot["segment_start_ms"]),
        ("local_timestamp", "<=", pilot["buffered_end_ms"]),
    ]
    states_path = f"data/processed/{symbol}/states.parquet"
    states = pq.read_table(prepared / states_path, filters=time_filter)
    if not len(states):
        raise ValueError("The prepared data contain no snapshots in the pilot window")
    (root / states_path).parent.mkdir(parents=True)
    pq.write_table(states, root / states_path)
    for path in (
        f"artifacts/splits/{symbol.lower()}_state_splits.parquet",
        f"artifacts/imm_predictive_signals/{symbol}/signals.parquet",
    ):
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pq.read_table(prepared / path, filters=time_filter), dest)

    if trade_clock == "receipt":
        # Preserve the snapshot's true arrival boundary even inside its
        # decision millisecond. The D3 environment still schedules decisions
        # using the original millisecond snapshot timeline.
        clock_column = "local_timestamp_us"
        start_us = states[clock_column][0].as_py()
        end_us = states[clock_column][-1].as_py()
    else:
        clock_column = "timestamp_us"
        start_us = (pilot["segment_start_ms"] - offset_ms) * 1000
        end_us = (pilot["buffered_end_ms"] - offset_ms) * 1000
    trades_path = f"data/raw/{symbol}/trades.parquet"
    trades = pq.read_table(prepared / trades_path, filters=[
        (clock_column, ">=", start_us), (clock_column, "<=", end_us),
    ])
    if trade_clock == "receipt":
        # Adapt the runtime input to the frozen notebook's trade schema.
        index = trades.schema.get_field_index("timestamp_us")
        trades = trades.set_column(index, "timestamp_us", trades[clock_column])
    (root / trades_path).parent.mkdir(parents=True)
    pq.write_table(trades, root / trades_path)


def use_receipt_snapshot_times(scope, root, symbol):
    states_path = root / f"data/processed/{symbol}/states.parquet"
    receipt_us = pq.read_table(states_path, columns=["local_timestamp_us"])[0].to_numpy()

    class ReceiptMarketData(scope["IMMMarketData"]):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            if not np.array_equal(receipt_us // 1000, self.timestamp_ms):
                raise ValueError("Receipt clock and decision timeline use different snapshots")

        def book(self, idx):
            return replace(super().book(idx), timestamp_us=int(receipt_us[idx]))

    scope["IMMMarketData"] = ReceiptMarketData


def restore_checkpoints(archive, root, seed, episode):
    hashes = {}
    with ZipFile(archive) as backup:
        manifest = pd.read_csv(io.BytesIO(backup.read("checkpoint_manifest.csv"))).set_index("path")
        for label in ARMS:
            member = f"seeds/seed_{seed}/{label.lower()}/checkpoints/branch_episode_{episode:02d}.pt"
            payload = backup.read(member)
            digest = hashlib.sha256(payload).hexdigest()
            if digest != manifest.loc[member, "sha256"]:
                raise ValueError(f"SHA-256 mismatch for {member}")
            dest = root / "checkpoints" / member
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
            hashes[label] = digest
    return hashes


def configure_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def load_pilot_window(repo, root, config, manifest):
    scope = load_evaluation(repo, root, config)
    pilot = manifest["pilot"]
    if manifest.get("trade_clock") == "receipt":
        use_receipt_snapshot_times(scope, root, manifest["symbol"])
    data, signals, ready = scope["load_asset"](manifest["symbol"])
    start = pilot["start_idx"] - pilot["segment_start_idx"]
    if (len(data.timestamp_ms) != pilot["buffered_end_idx"] - pilot["segment_start_idx"] + 1
            or data.timestamp_ms[start] != pilot["start_ms"]
            or data.timestamp_ms[-1] != pilot["buffered_end_ms"]
            or not ready[start:].all()
            or not data.transition_valid[start:-1].all()
            or not np.isin(signals[start:], [-1.0, 0.0, 1.0]).all()
            or not np.isclose(data.tick_size, manifest["tick_size"], rtol=0, atol=1e-10)
            or int(scope["EVAL_EPISODE_MINUTES"] * 60_000) != pilot["duration_ms"]):
        raise ValueError("Prepared pilot indices, transitions or signals are inconsistent")
    scope.update(data=data, signals=signals, ready=ready)
    return scope


def replay_loaded_arm(scope, manifest, seed, label, traces):
    pilot = manifest["pilot"]
    start = pilot["start_idx"] - pilot["segment_start_idx"]
    episode = scope["BRANCH_EPISODES"]
    bundle = scope["load_snapshot_bundle"](seed, label, episode)
    begin = time.monotonic()
    print(f"{ARMS[label]}: replaying {pd.to_datetime(pilot['start_ms'], unit='ms', utc=True)}", flush=True)
    metrics, trace = scope["rollout_d3"](bundle, start, pilot["split"], label, episode)
    metrics.update(seed=seed, start_idx=pilot["start_idx"], arm=ARMS[label],
                   runtime_seconds=round(time.monotonic() - begin, 3))
    if metrics["terminal_reason"] != "time_limit" or not metrics["horizon_completed"]:
        raise RuntimeError(f"Incomplete pilot replay: {label}: {metrics}")
    metrics["actual_end_ms"] = pilot["start_ms"] + round(metrics["elapsed_minutes"] * 60_000)
    trace["seed"] = seed
    trace["start_idx"] = pilot["start_idx"]
    metrics["trace"] = f"{label.lower()}_trace.parquet"
    trace.to_parquet(traces / metrics["trace"], engine="pyarrow", compression="zstd", index=False)
    return metrics


def replay_arm(repo, root, config, manifest, seed, label, traces):
    scope = load_pilot_window(repo, root, config, manifest)
    if scope["BRANCH_EPISODES"] != config["branch_episodes"]:
        raise ValueError("The evaluation notebook and frozen config use different checkpoint episodes")
    return replay_loaded_arm(scope, manifest, seed, label, traces)


def compare_to_exchange(report, reference):
    same_fields = ("symbol", "seed", "pilot", "signal_model_sha256", "method_digest",
                   "checkpoint_sha256", "budget", "maker_fee_rate",
                   "placement_and_cancel_latency_ms", "torch_version", "device")
    for field in same_fields:
        if report[field] != reference[field]:
            raise ValueError(f"{field} differs from the reference replay")
    originals = {row["label"]: row for row in reference["results"]}
    if set(originals) != set(ARMS):
        raise ValueError("Reference replay does not contain all three control strategies")
    rows = []
    for current in report["results"]:
        old = originals[current["label"]]
        for field in ("steps", "actual_end_ms", "start_idx", "branch_episode"):
            if current[field] != old[field]:
                raise ValueError(f"{field} differs for {current['arm']}")
        row = {"arm": current["arm"]}
        for metric in ("normalized_discounted_cost", "pnl_sum", "filled_notional"):
            row[f"{metric}_exchange"] = old[metric]
            row[f"{metric}_receipt"] = current[metric]
            row[f"{metric}_delta"] = current[metric] - old[metric]
        row["budget_feasible_exchange"] = old["budget_feasible"]
        row["budget_feasible_receipt"] = current["budget_feasible"]
        rows.append(row)
    return rows


def run(repo, prepared, archive, output, seed, workers, reference_results=None):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((repo / CONFIG).read_bytes())
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    reference = None
    if reference_results is not None:
        reference = json.loads(reference_results.read_bytes())
        if (reference.get("trade_clock", "exchange") != "exchange"
                or manifest.get("trade_clock") != "receipt"):
            raise ValueError("Provide the original exchange-clock report as the receipt-clock reference")
        for field in ("symbol", "pilot", "signal_model_sha256"):
            if reference[field] != manifest[field]:
                raise ValueError(f"{field} differs from the reference replay")
        if reference["seed"] != seed or reference["method_digest"] != config["method_digest"]:
            raise ValueError("Seed or method differs from the reference replay")
    if seed not in config["seeds"]:
        raise ValueError(f"Seed {seed} is outside the frozen D3 protocol")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replay-d3-", dir=output.parent) as temp:
        root = Path(temp) / "runtime"
        result_dir = Path(temp) / "results"
        result_dir.mkdir()
        slice_inputs(repo, prepared, root, manifest)
        hashes = restore_checkpoints(archive, root, seed, config["branch_episodes"])
        if reference is not None and reference["checkpoint_sha256"] != hashes:
            raise ValueError("Checkpoints differ from the reference replay")
        results = {}
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=configure_worker,
        ) as pool:
            jobs = [
                pool.submit(replay_arm, repo, root, config, manifest, seed, label, result_dir)
                for label in ARMS
            ]
            for job in as_completed(jobs):
                result = job.result()
                results[result["label"]] = result
                print(f"{result['arm']}: {result['steps']} decisions, risk "
                      f"{result['normalized_discounted_cost']:.6f}, PnL {result['pnl_sum']:.6f}",
                      flush=True)
        ordered = [results[label] for label in ARMS]
        if len({(row["steps"], row["actual_end_ms"]) for row in ordered}) != 1:
            raise RuntimeError("The three arms did not evaluate identical decision times")
        report = {
            "scope": "one-window external December pilot",
            "symbol": manifest["symbol"],
            "seed": seed,
            "prepared_inputs": os.path.relpath(prepared, output),
            "pilot": manifest["pilot"],
            "trade_clock": manifest.get("trade_clock", "exchange"),
            "feature_trade_offset_ms": manifest["feature_trade_offset_ms"],
            "replay_trade_offset_ms": manifest["replay_trade_offset_ms"],
            "signal_model_sha256": manifest["signal_model_sha256"],
            "method_digest": config["method_digest"],
            "checkpoint_sha256": hashes,
            "budget": config["target_budget"],
            "maker_fee_rate": 0.0,
            "placement_and_cancel_latency_ms": 0,
            "torch_version": torch.__version__,
            "device": "CPU",
            "results": ordered,
        }
        if reference is not None:
            rows = compare_to_exchange(report, reference)
            report["reference_results"] = os.path.relpath(reference_results, output)
            report["vs_exchange_clock"] = rows
            pd.DataFrame(rows).to_csv(result_dir / "vs_exchange_clock.csv", index=False)
        (result_dir / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pd.DataFrame(ordered).to_csv(result_dir / "comparison.csv", index=False)
        result_dir.rename(output)
    print(f"Pilot results: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path, help="original risk-budgeted-imm checkout")
    parser.add_argument("--prepared", required=True, type=Path, help="output of prepare_d3_december.py")
    parser.add_argument("--checkpoints", required=True, type=Path, help="D3 checkpoint backup ZIP")
    parser.add_argument("--seed", type=int, default=10802)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--reference-results", type=Path,
                        help="comparison.json from the exchange-clock run of the same pilot window")
    parser.add_argument("--output", required=True, type=Path, help="new directory for pilot results")
    args = parser.parse_args()
    reference = args.reference_results.resolve() if args.reference_results else None
    run(args.repo_root.resolve(), args.prepared.resolve(), args.checkpoints.resolve(),
        args.output.resolve(), args.seed, args.workers, reference)


if __name__ == "__main__":
    main()
