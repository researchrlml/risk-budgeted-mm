#!/usr/bin/env python3
"""Convert one ETHUSDT capture into D3 evaluation inputs and select a pilot window."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

from signal_features import SOURCE_NOTEBOOK_SHA256, build_predictor_features


SYMBOL = "ETHUSDT"
BOOK_COLUMNS = [
    f"{side}_{field}_{level}"
    for side in ("bid", "ask")
    for level in range(1, 6)
    for field in ("price", "qty")
]
TRADE_COLUMNS = ["timestamp_us", "price", "qty", "is_buyer_maker", "trade_id"]
TRADE_WINDOWS_MS = (100, 500, 1000, 5000)
HORIZONS = (10, 60, 120, 300)
LOOKBACK = 64
MAX_GAP_MS = 5_000
HISTORY_MS = 600_000
DURATION_MS = 1_800_000
D3_OFFSET_MS = 191
CLASSES = np.array([-1, 0, 1], dtype=np.float32)


def build_feature_function(notebook_bytes):
    """Use only the original feature definitions, without running notebook cells."""
    names = {"infer_tick_size", "cumulative_window_mean", "build_predictor_features"}
    for cell in json.loads(notebook_bytes)["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if "def build_predictor_features(" not in source:
            continue
        tree = ast.parse(source)
        tree.body = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        if {node.name for node in tree.body} != names:
            raise ValueError("Missing original feature functions")
        scope = {"np": np, "pd": pd, "QUOTE_SIZE": {SYMBOL: 1.2455625}}
        exec(compile(tree, "09_imm_predictive_signals.ipynb", "exec"), scope)
        return scope["build_predictor_features"]
    raise ValueError("Could not locate build_predictor_features in the notebook")


def read_capture(session):
    depth_files = sorted(session.glob("ethusdt_depth5_*.csv"))
    trade_files = sorted(session.glob("ethusdt_trades_*.csv"))
    if not depth_files or not trade_files:
        raise ValueError(f"{session} must contain depth5 and trade CSVs for ETHUSDT")
    receipt_cols = ["local_timestamp_us", "receive_monotonic_ns", "connection_id"]
    depth_cols = ["local_timestamp", *BOOK_COLUMNS, *receipt_cols]
    trades_cols = [*TRADE_COLUMNS, *receipt_cols]
    depth = pd.concat(
        [pd.read_csv(path, usecols=depth_cols, float_precision="round_trip")
         for path in depth_files], ignore_index=True,
    )
    trades = pd.concat(
        [pd.read_csv(path, usecols=trades_cols, float_precision="round_trip",
                     dtype={"is_buyer_maker": "bool"})
         for path in trade_files], ignore_index=True,
    )
    for name, frame in (("depth", depth), ("trades", trades)):
        if (frame.empty or frame.isna().any().any()
                or not frame["receive_monotonic_ns"].is_monotonic_increasing
                or not frame["local_timestamp_us"].is_monotonic_increasing):
            raise ValueError(f"{name} must be complete and ordered by receipt within one recording")
    if not np.array_equal(depth["local_timestamp"], depth["local_timestamp_us"] // 1000):
        raise ValueError("Depth timestamps do not agree between microseconds and milliseconds")
    if not (trades["trade_id"].diff().iloc[1:] >= 1).all():
        raise ValueError("Trade IDs must increase within the capture")
    prices_and_sizes = trades[["price", "qty"]].to_numpy()
    if not (np.isfinite(prices_and_sizes).all() and (prices_and_sizes > 0).all()):
        raise ValueError("Trade prices and sizes must be positive and finite")

    raw_depth_rows = len(depth)
    depth = depth.drop_duplicates("local_timestamp", keep="last").reset_index(drop=True)
    bid = depth[[f"bid_price_{i}" for i in range(1, 6)]].to_numpy()
    ask = depth[[f"ask_price_{i}" for i in range(1, 6)]].to_numpy()
    if (not np.isfinite(depth[BOOK_COLUMNS].to_numpy()).all()
            or (bid <= 0).any() or (bid[:, 0] >= ask[:, 0]).any()
            or (np.diff(bid, axis=1) >= 0).any() or (np.diff(ask, axis=1) <= 0).any()
            or (depth[[col for col in BOOK_COLUMNS if "_qty_" in col]] <= 0).any().any()):
        raise ValueError("Invalid top-five order book after millisecond deduplication")
    audit = {
        "csv_partitions": [path.name for path in [*depth_files, *trade_files]],
        "depth_csv_rows": raw_depth_rows,
        "same_millisecond_snapshots_collapsed": raw_depth_rows - len(depth),
        "cleaned_depth_rows": len(depth),
        "trade_rows": len(trades),
    }
    return depth, trades, audit


def build_splits(depth, trades, *, receipt_clock=False):
    ts = depth["local_timestamp"].to_numpy(np.int64)
    ts_us = ts * 1000
    depth_gaps = np.diff(ts) > MAX_GAP_MS
    reconnects = np.diff(depth["connection_id"].to_numpy(np.int64)) != 0
    ids_diff = np.diff(trades["trade_id"].to_numpy(np.int64))
    gaps = np.flatnonzero(ids_diff > 1)
    exchange_us = trades["timestamp_us"].to_numpy(np.int64)
    receipt_us = trades["local_timestamp_us"].to_numpy(np.int64)
    if receipt_clock:
        # The replay enforces the gap limit against the unrounded receipt times.
        depth_gaps |= np.diff(depth["local_timestamp_us"].to_numpy(np.int64)) > MAX_GAP_MS * 1000

    # Exclude each uncertain trade interval on both clocks.
    valid = (ts_us >= receipt_us[0]) & (ts_us <= receipt_us[-1])
    for gap in gaps:
        left = min(exchange_us[gap], receipt_us[gap])
        right = max(exchange_us[gap + 1] + D3_OFFSET_MS * 1000, receipt_us[gap + 1])
        lo = np.searchsorted(ts_us, left, side="left")
        hi = np.searchsorted(ts_us, right, side="right")
        valid[lo:hi] = False

    breaks = np.r_[True, depth_gaps | reconnects | (valid[:-1] != valid[1:])]
    row_idx = np.arange(len(ts), dtype=np.int64)
    segment_start = np.maximum.accumulate(np.where(breaks, row_idx, 0))
    lookback_ready = valid & (row_idx - segment_start >= LOOKBACK - 1)
    ready = lookback_ready & (ts - ts[segment_start] >= HISTORY_MS)
    segment_edges = np.r_[np.flatnonzero(breaks), len(ts)]
    window = None
    for left, right in zip(segment_edges[:-1], segment_edges[1:]):
        if not valid[left]:
            continue
        start = int(np.searchsorted(ts, ts[left] + HISTORY_MS, side="left"))
        start = max(start, left + LOOKBACK - 1)
        if start >= right:
            continue
        # Leave one state after the first snapshot at/after the time limit.
        end = int(np.searchsorted(ts, ts[start] + DURATION_MS, side="left"))
        if end + 1 < right:
            window = (int(left), start, end + 1)
            break
    if window is None:
        raise ValueError("No complete 30-minute window with 600 seconds of continuous history")
    splits = pd.DataFrame({
        "state_idx": row_idx,
        "local_timestamp": ts,
        "experiment_episode_id": np.cumsum(breaks, dtype=np.int64) - 1,
        "split": np.where(valid, "december_pilot", "excluded"),
        "transition_valid": np.r_[valid[:-1] & valid[1:] & ~breaks[1:], False],
        "lookback_64_ready": lookback_ready,
    })
    audit = {
        "depth_gaps_over_5000ms": int(depth_gaps.sum()),
        "depth_connection_changes": int(reconnects.sum()),
        "trade_id_gaps": len(gaps),
        "missing_trade_ids": int((ids_diff[gaps] - 1).sum()),
        "unusable_states_near_trade_gaps_or_capture_edges": int((~valid).sum()),
    }
    return splits, ready, window, audit


def add_trade_features(states, trades, *, receipt_clock=False):
    # Intervals are [state time - window, state time) on the selected clock.
    # On the receipt clock even a trade arriving within the same microsecond
    # as a snapshot is excluded from that snapshot's history.
    if receipt_clock:
        ts_us = states["local_timestamp_us"].to_numpy(np.int64)
        trade_us = trades["local_timestamp_us"].to_numpy(np.int64)
    else:
        ts_us = states["local_timestamp"].to_numpy(np.int64) * 1000
        trade_us = trades["timestamp_us"].to_numpy(np.int64)
    qty = trades["qty"].to_numpy(np.float64)
    sell = trades["is_buyer_maker"].to_numpy(bool)
    buy_qty = qty * ~sell
    sell_qty = qty * sell
    arrays = {
        "buy_count": (~sell).astype(np.int64),
        "sell_count": sell.astype(np.int64),
        "trade_qty": qty,
        "buy_qty": buy_qty,
        "sell_qty": sell_qty,
        "signed_qty": np.where(sell, -qty, qty),
    }
    sums = {name: np.r_[0, np.cumsum(values)] for name, values in arrays.items()}
    right = np.searchsorted(trade_us, ts_us, side="left")
    for window in TRADE_WINDOWS_MS:
        left = np.searchsorted(trade_us, ts_us - window * 1000, side="left")
        prefix = f"past_{window}ms_"
        states[prefix + "trade_count"] = (right - left).astype(np.int32)
        for name, cumulative in sums.items():
            values = cumulative[right] - cumulative[left]
            states[prefix + name] = values.astype(np.int32) if name.endswith("_count") else values
        total = states[prefix + "trade_qty"].to_numpy()
        signed = states[prefix + "signed_qty"].to_numpy()
        states[prefix + "trade_imbalance"] = np.divide(
            signed, total, out=np.zeros_like(total), where=total > 0,
        )


def model_texts(archive, suffix):
    with ZipFile(archive) as models:
        return {horizon: models.read(f"{horizon}s_{suffix}.txt") for horizon in HORIZONS}


def predict_probabilities(features, model_text, threads):
    booster = lgb.Booster(model_str=model_text.decode("utf-8"))
    if list(features.columns) != booster.feature_name():
        raise ValueError("Feature order does not match the saved LightGBM model")
    proba = booster.predict(features, num_threads=threads, validate_features=True).astype(np.float32)
    if (proba.shape != (len(features), 3) or not np.isfinite(proba).all()
            or not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)):
        raise ValueError("Invalid probabilities from the saved model")
    return proba


def prepare(session, feature_notebook, archive, output, threads, *,
            trade_clock="exchange", reference_manifest=None):
    if output.exists():
        raise FileExistsError(output)
    if feature_notebook is None:
        build_features = build_predictor_features
        source_sha256 = SOURCE_NOTEBOOK_SHA256
    else:
        feature_source = feature_notebook.read_bytes()
        build_features = build_feature_function(feature_source)
        source_sha256 = hashlib.sha256(feature_source).hexdigest()
    models = model_texts(archive, "trainval_frozen")
    depth, receipt_trades, audit = read_capture(session)
    receipt_clock = trade_clock == "receipt"
    splits, ready, (left, start, right), split_audit = build_splits(
        depth, receipt_trades, receipt_clock=receipt_clock,
    )
    audit.update(split_audit)
    ts = splits["local_timestamp"].to_numpy(np.int64)
    states = depth[["local_timestamp", *BOOK_COLUMNS]].copy()
    if receipt_clock:
        states["local_timestamp_us"] = depth["local_timestamp_us"]
    states["mid_price"] = (states["bid_price_1"] + states["ask_price_1"]) / 2
    states["log_mid_return_prev"] = np.log(states["mid_price"] / states["mid_price"].shift(1))
    if receipt_clock:
        trades = receipt_trades
    else:
        trades = receipt_trades.sort_values("timestamp_us", kind="stable").reset_index(drop=True)
    add_trade_features(states, trades, receipt_clock=receipt_clock)
    features, signals, tick = build_features(SYMBOL, states, splits)
    selected = features.loc[ready]
    if not np.isclose(tick, 0.01, rtol=0, atol=1e-10):
        raise ValueError(f"Unexpected ETHUSDT price tick {tick}")
    print(f"{len(states):,} depth rows, {len(trades):,} trades. Predicting on {len(selected):,} ready states.", flush=True)
    for horizon, model in models.items():
        proba = predict_probabilities(selected, model, threads)
        signals.loc[ready, f"signal_{horizon}s"] = CLASSES[proba.argmax(axis=1)]
        signals.loc[ready, f"signal_score_{horizon}s"] = proba[:, 2] - proba[:, 0]
        for index, direction in enumerate(("down", "flat", "up")):
            signals.loc[ready, f"prob_{direction}_{horizon}s"] = proba[:, index]
        print(f"Finished {horizon}s model.", flush=True)
    signals["signal_ready"] = ready

    trade_in_window = (receipt_trades["local_timestamp_us"] >= ts[start] * 1000) & (
        receipt_trades["local_timestamp_us"] < (ts[start] + DURATION_MS) * 1000)
    arrivals = receipt_trades.loc[trade_in_window]
    delays = (arrivals["local_timestamp_us"] - arrivals["timestamp_us"]) / 1000
    manifest = {
        "symbol": SYMBOL,
        "capture": session.name,
        "data_quality": audit,
        "lookback_snapshots": LOOKBACK,
        "signal_warmup_ms": HISTORY_MS,
        "trade_clock": trade_clock,
        "feature_trade_offset_ms": 0,
        "replay_trade_offset_ms": 0 if receipt_clock else D3_OFFSET_MS,
        "signal_code_sha256": source_sha256,
        "signal_model_sha256": {f"{h}s": hashlib.sha256(model).hexdigest() for h, model in models.items()},
        "lightgbm_version": lgb.__version__,
        "tick_size": tick,
        "signal_ready_states": int(ready.sum()),
        "pilot": {
            "selection": "first continuous window after 600 seconds of continuous signal history",
            "split": str(splits.iloc[start]["split"]),
            "segment_start_idx": left,
            "start_idx": start,
            "buffered_end_idx": right,
            "segment_start_ms": int(ts[left]),
            "start_ms": int(ts[start]),
            "target_end_ms": int(ts[start] + DURATION_MS),
            "buffered_end_ms": int(ts[right]),
            "duration_ms": DURATION_MS,
            "max_snapshot_gap_ms": int(np.diff(ts[left:right + 1]).max()),
            "trade_receipt_count": len(arrivals),
            "trade_receipt_minus_exchange_ms_median": float(delays.median()) if len(delays) else None,
            "trade_receipt_minus_exchange_ms_p95": float(delays.quantile(0.95)) if len(delays) else None,
        },
    }
    if reference_manifest is not None:
        reference = json.loads(reference_manifest.read_bytes())
        same_fields = ("capture", "symbol", "lookback_snapshots", "signal_warmup_ms",
                       "signal_code_sha256", "signal_model_sha256", "pilot")
        for field in same_fields:
            if reference[field] != manifest[field]:
                raise ValueError(f"{field} differs from the reference preparation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-d3-", dir=output.parent) as temp:
        root = Path(temp) / "prepared"
        frames = {
            f"data/processed/{SYMBOL}/states.parquet": states,
            f"data/raw/{SYMBOL}/trades.parquet": trades[[*TRADE_COLUMNS, "local_timestamp_us", "connection_id"]],
            f"artifacts/splits/{SYMBOL.lower()}_state_splits.parquet": splits,
            f"artifacts/imm_predictive_signals/{SYMBOL}/signals.parquet": signals,
        }
        for path, frame in frames.items():
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(dest, engine="pyarrow", index=False, row_group_size=65_536, compression="zstd")
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        root.rename(output)
    print(f"Prepared D3 inputs: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path, help="directory with collector CSV files")
    parser.add_argument("--feature-notebook", type=Path, help="use a trusted original feature notebook instead of the bundled definitions")
    parser.add_argument("--models", required=True, type=Path, help="ZIP with four ETHUSDT *_trainval_frozen.txt files")
    parser.add_argument("--output", required=True, type=Path, help="new directory for the four D3 Parquet inputs")
    parser.add_argument("--threads", type=int, default=4, help="LightGBM prediction threads")
    parser.add_argument("--trade-clock", choices=("exchange", "receipt"), default="exchange",
                        help="clock for trade features and replay")
    parser.add_argument("--reference-manifest", type=Path,
                        help="require the same capture, frozen models and pilot window as a previous run")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    prepare(args.session, args.feature_notebook, args.models, args.output, args.threads,
            trade_clock=args.trade_clock, reference_manifest=args.reference_manifest)


if __name__ == "__main__":
    main()
