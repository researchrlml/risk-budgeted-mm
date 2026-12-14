#!/usr/bin/env python3
"""Fit and check a fill-fraction signal with a chronological, purged July holdout."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor


BASE_FEATURES = ("is_sell", "remaining_qty_N", "age_ms", "distance_ticks", "spread_ticks")
QUEUE_FEATURES = (*BASE_FEATURES, "queue_ahead_N")
HOLDOUT = 0.30


def feature_matrix(frame, features):
    columns = frame.assign(is_sell=frame.side.eq("sell").astype(float))
    return columns[list(features)].to_numpy(np.float64)


def scores(target, prediction, weights):
    error = prediction - target
    return {
        "mse": float(np.average(error ** 2, weights=weights)),
        "mae": float(np.average(np.abs(error), weights=weights)),
        "mean_prediction": float(np.average(prediction, weights=weights)),
        "mean_target": float(np.average(target, weights=weights)),
    }


def fit(orders, output):
    if output.exists():
        raise FileExistsError(output)
    source = json.loads((orders / "manifest.json").read_bytes())
    if source["split"] != "train":
        raise ValueError("This forecaster may only learn from July training data")
    frame = pd.read_parquet(orders / "orders.parquet")
    frame = frame.loc[frame.full_horizon].reset_index(drop=True)
    unique_times = np.sort(frame.timestamp_ms.unique())
    cutoff = int(unique_times[int(len(unique_times) * (1 - HOLDOUT))])
    train = frame.loc[(frame.timestamp_ms < cutoff) & (frame.label_end_ms < cutoff)]
    heldout = frame.loc[frame.timestamp_ms >= cutoff].copy()
    if train.empty or heldout.empty:
        raise ValueError("Chronological split did not produce both sets")
    fit_y, test_y = train.filled_fraction.to_numpy(), heldout.filled_fraction.to_numpy()
    fit_w, test_w = train.remaining_qty_N.to_numpy(), heldout.remaining_qty_N.to_numpy()
    if (not frame.side.isin(("buy", "sell")).all() or not (frame.remaining_qty_N > 0).all()
            or not frame.filled_fraction.between(0, 1).all()):
        raise ValueError("Invalid order observations")
    models = {}
    predictions = {"constant": np.full(len(test_y), np.average(fit_y, weights=fit_w))}
    for name, features in (("without_queue", BASE_FEATURES), ("with_queue", QUEUE_FEATURES)):
        model = HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=100,
            learning_rate=0.1, early_stopping=False, random_state=0,
        )
        model.fit(feature_matrix(train, features), fit_y, sample_weight=fit_w)
        models[name] = {"features": features, "model": model}
        predictions[name] = np.clip(model.predict(feature_matrix(heldout, features)), 0, 1)

    metrics = {name: scores(test_y, values, test_w) for name, values in predictions.items()}
    blocks = []
    heldout["block_30m"] = pd.to_datetime(heldout.timestamp_ms, unit="ms", utc=True).dt.floor("30min")
    for key, positions in heldout.groupby("block_30m").indices.items():
        if len(positions) == 0:
            continue
        row = {"block_utc": key.isoformat(), "orders": len(positions)}
        for name, values in predictions.items():
            row[f"{name}_mse"] = scores(test_y[positions], values[positions], test_w[positions])["mse"]
        row["queue_mse_improvement"] = row["without_queue_mse"] - row["with_queue_mse"]
        blocks.append(row)
    result = {
        "scope": "July training split only; chronological held-out segment within training",
        "source_manifest_sha256": hashlib.sha256((orders / "manifest.json").read_bytes()).hexdigest(),
        "cutoff_ms": cutoff,
        "cutoff_utc": pd.to_datetime(cutoff, unit="ms", utc=True).isoformat(),
        "max_fit_label_end_ms": int(train.label_end_ms.max()),
        "total_complete_horizon_rows": len(frame),
        "fit_rows": len(train), "holdout_rows": len(heldout),
        "purged_rows": len(frame) - len(train) - len(heldout),
        "horizon_decisions": source["label_horizon_decisions"],
        "weight_column": "remaining_qty_N",
        "mse_improvement_fraction_from_queue": 1.0 - metrics["with_queue"]["mse"] / metrics["without_queue"]["mse"],
        "better_queue_blocks": sum(block["queue_mse_improvement"] > 0 for block in blocks),
        "total_blocks": len(blocks),
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fit-order-fills-", dir=output.parent) as temp:
        staged = Path(temp) / "model"
        staged.mkdir()
        joblib.dump(models, staged / "models.joblib", compress=3)
        prediction_table = heldout[[
            "seed", "episode", "decision", "timestamp_ms", "order_id",
            "side", "remaining_qty_N", "filled_fraction",
        ]].copy()
        for name, values in predictions.items():
            prediction_table[f"prediction_{name}"] = values
        prediction_table.to_parquet(staged / "holdout_predictions.parquet", compression="zstd", index=False)
        pd.DataFrame(blocks).to_csv(staged / "holdout_blocks.csv", index=False)
        (staged / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(args.orders, args.output)


if __name__ == "__main__":
    main()
