#!/usr/bin/env python3
"""Replay recorded D3 training decisions and label the fills of already-live orders."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import run_d3_pilot as d3
from run_d3_batch import use_order_manager_lookup


PACING = "D3B_RESIDUAL_PACING"


def training_branch(scope, seed, episode):
    path = scope["snapshot_checkpoint_path"](seed, PACING, episode)
    checkpoint = scope["torch_load_compat"](path)
    if checkpoint["seed"] != seed or checkpoint["label"] != PACING or checkpoint["method_digest"] != scope["METHOD_DIGEST"]:
        raise ValueError(f"Unexpected checkpoint identity in {path}")
    replay = checkpoint["replay"]
    steps = checkpoint["branch_env_step"]
    if not (replay["pos"] == replay["size"] < replay["capacity"] and 0 < steps <= replay["size"]):
        raise ValueError("The training suffix is unavailable in the replay buffer")
    keys = ("state_idx", "next_state_idx", "action", "cost", "reward", "done")
    branch = {key: replay[key][-steps:] for key in keys}
    starts = np.r_[0, np.flatnonzero(branch["done"]) + 1]
    if len(starts) != episode + 1 or starts[-1] != steps:
        raise ValueError("The checkpoint does not contain all training episodes")
    return [{key: array[a:b] for key, array in branch.items()} for a, b in zip(starts[:-1], starts[1:])]


def order_features(order, *, decision, now_ms, bid_tick, ask_tick, quote_size):
    return {
        "decision": decision,
        "timestamp_ms": now_ms,
        "order_id": order.order_id,
        "side": order.side,
        "price_tick": order.price_tick,
        "remaining_qty_N": order.remaining_qty / quote_size,
        "queue_ahead_N": order.queue_ahead_qty / quote_size,
        "age_ms": now_ms - order.placed_ts_us / 1000,
        "distance_ticks": bid_tick - order.price_tick if order.side == "buy" else order.price_tick - ask_tick,
        "spread_ticks": ask_tick - bid_tick,
    }


def label_orders(snapshots, fills, cancellations, times, horizon):
    final_decision = len(times) - 1
    for order_id, rows in snapshots.items():
        event_steps, quantities = zip(*fills[order_id]) if fills[order_id] else ((), ())
        observed_at = np.asarray([row["decision"] for row in rows], dtype=np.int64)
        end_at = np.minimum(observed_at + horizon, final_decision)
        before = np.searchsorted(event_steps, observed_at, side="left")
        after = np.searchsorted(event_steps, end_at, side="left")
        cumulative = np.r_[0.0, np.cumsum(quantities)]
        if order_id in cancellations and len(event_steps) and event_steps[-1] > cancellations[order_id]:
            raise RuntimeError(f"Filled order {order_id} after cancellation")
        for i, row in enumerate(rows):
            quantity = float(cumulative[after[i]] - cumulative[before[i]])
            remaining = row["remaining_qty_N"]
            if not -1e-10 <= quantity <= remaining + 1e-10:
                raise RuntimeError(f"Inconsistent executed quantity for order {order_id}")
            cancel_step = cancellations.get(order_id, final_decision)
            row.update(
                filled_fraction=float(np.clip(quantity / remaining, 0, 1)),
                filled_qty_N=quantity,
                label_end_ms=int(times[end_at[i]]),
                full_horizon=bool(observed_at[i] + horizon <= final_decision),
                cancelled_within_horizon=bool(observed_at[i] <= cancel_step < end_at[i]),
            )
            yield row


def replay_episode(scope, branch, seed, episode, horizon, *, split_name="train"):
    data, signals, ready = scope["data"], scope["signals"], scope["ready"]
    indices = branch["state_idx"]
    if not np.all(data.split_name[indices] == split_name):
        raise ValueError(f"Order labels must come from {split_name}")
    env = scope["make_env"](data, signals, seed + 1, scope["TRAIN_EPISODE_MINUTES"])
    env.reset(split_name=split_name, start_idx=int(indices[0]), require_full_duration=True)
    snapshots = defaultdict(list)
    fills = defaultdict(list)
    cancellations = {}
    simulator = env.simulator
    original_step = simulator.step
    manager = simulator.order_manager
    original_cancel = manager.cancel_order
    decision = 0

    def capture_fills(**kwargs):
        result = original_step(**kwargs)
        for fill in result.fills:
            fills[fill.order_id].append((decision, fill.qty / data.quote_size))
        return result

    def capture_cancellation(order_id):
        cancelled = original_cancel(order_id)
        if cancelled > 0:
            cancellations[order_id] = decision
        return cancelled

    simulator.step = capture_fills
    manager.cancel_order = capture_cancellation
    n = len(indices)
    reward_observed = np.empty(n, dtype=np.float32)
    cost_observed = np.empty(n, dtype=np.float32)
    times = np.r_[data.timestamp_ms[indices], 0].astype(np.int64)
    for decision, action in enumerate(branch["action"]):
        idx = int(env.idx)
        if idx != indices[decision]:
            raise ValueError(f"Recorded and simulated decision differ at seed {seed}, episode {episode}, step {decision}")
        for order in manager.active_orders:
            snapshots[order.order_id].append(order_features(
                order, decision=decision, now_ms=int(times[decision]),
                bid_tick=int(data.bid_ticks[idx, 0]), ask_tick=int(data.ask_ticks[idx, 0]),
                quote_size=data.quote_size,
            ))
        _, _, terminated, truncated, info = env.step(action)
        end_idx = int(info["state_idx_end"])
        done = terminated or truncated or not ready[end_idx]
        if (bool(done) != bool(branch["done"][decision])
                or (not done and end_idx != branch["next_state_idx"][decision])):
            raise ValueError(f"Replay ended at an unexpected step for seed {seed}, episode {episode}")
        cost_observed[decision], _ = scope["RISK_COST_FN"].compute(
            inventory=info["inventory"], quote_size=data.quote_size,
        )
        reward_observed[decision], _ = scope["ECONOMIC_REWARD_FN"].compute(
            pnl=info["pnl"], filled_notional=info["filled_notional"], inventory=info["inventory"],
            quote_size=data.quote_size, mid_price=data.mid_price[end_idx],
        )
    times[-1] = data.timestamp_ms[env.idx]
    np.testing.assert_allclose(cost_observed, branch["cost"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(reward_observed, branch["reward"], rtol=0, atol=1e-7)
    table = pd.DataFrame(label_orders(snapshots, fills, cancellations, times, horizon))
    table.insert(0, "seed", seed)
    table.insert(1, "episode", episode)
    return table, {
        "seed": seed, "episode": episode, "start_idx": int(indices[0]), "decision_count": n,
        "logged_order_rows": len(table), "filled_order_observations": int(table.filled_fraction.gt(0).sum()),
        "max_abs_reward_error": float(np.max(np.abs(reward_observed - branch["reward"]))),
        "max_abs_cost_error": float(np.max(np.abs(cost_observed - branch["cost"]))),
    }


def export(repo, july, archive, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((repo / d3.CONFIG).read_bytes())
    horizon = config["d3_config"]["controller_block_steps"]
    episode_count = config["branch_episodes"]
    output.parent.mkdir(parents=True, exist_ok=True)
    d3.configure_worker()
    with TemporaryDirectory(prefix=".july-fill-labels-", dir=output.parent) as temp:
        root = Path(temp)
        staged = root / "export"
        staged.mkdir()
        for name in ("configs", "data", "artifacts"):
            (root / name).symlink_to(july / name, target_is_directory=True)
        scope = d3.load_evaluation(repo, root, config)
        data, signals, ready = scope["load_asset"]("ETHUSDT")
        scope.update(data=data, signals=signals, ready=ready)
        use_order_manager_lookup()
        hashes = {}
        reports = []
        tables = []
        for seed in config["seeds"]:
            hashes[str(seed)] = d3.restore_checkpoints(archive, root, seed, episode_count)[PACING]
            for episode, branch in enumerate(training_branch(scope, seed, episode_count), 1):
                result, report = replay_episode(scope, branch, seed, episode, horizon)
                tables.append(result)
                reports.append(report)
                print(f"Seed {seed}, episode {episode}: {len(result):,} order observations", flush=True)
        combined = pd.concat(tables, ignore_index=True)
        combined.to_parquet(staged / "orders.parquet", compression="zstd", index=False)
        manifest = {
            "symbol": data.symbol, "method_digest": config["method_digest"], "branch": PACING,
            "split": "train", "trade_alignment_offset_ms": scope["OFFSETS_MS"][data.symbol],
            "label_horizon_decisions": horizon, "total_rows": len(combined),
            "complete_horizon_rows": int(combined.full_horizon.sum()), "checkpoint_sha256": hashes,
            "label": "Fraction of the order quantity live before the decision that fills over the next 120 decisions under the recorded policy. Cancelling an order ends its fill opportunity.",
            "episodes": reports,
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "july-root", "checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    export(args.repo_root.resolve(), args.july_root.resolve(), args.checkpoints.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
