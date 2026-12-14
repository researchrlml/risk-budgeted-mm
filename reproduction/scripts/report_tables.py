#!/usr/bin/env python3
"""Rebuild the forecast comparison tables from the per-window CSV."""

import argparse
from pathlib import Path

import pandas as pd


MODES = {"without_queue": "Queue-agnostic fill forecast", "with_queue": "Queue-aware fill forecast"}
RESULT_METRICS = ("normalized_discounted_cost", "pnl_sum", "filled_notional")


def write_summary(frame, output, *, sort=False):
    summary = frame.groupby("strategy", sort=sort).agg(
        runs=("seed", "size"), risk_mean=("normalized_discounted_cost", "mean"),
        pnl_mean=("pnl_sum", "mean"), turnover_mean=("filled_notional", "mean"),
        within_budget=("budget_feasible", "sum"),
    )
    summary.to_csv(output / "summary.csv")


def write_comparisons(combined, output):
    queue = combined.loc[combined.strategy.eq(MODES["with_queue"])].set_index(["window", "seed"])
    frames = []
    for label in ("Pacing", MODES["without_queue"]):
        baseline = combined.loc[combined.strategy.eq(label)].set_index(["window", "seed"])
        if not queue.index.equals(baseline.index):
            raise ValueError(f"Unmatched windows or seeds for {label}")
        changes = queue[list(RESULT_METRICS)] - baseline[list(RESULT_METRICS)]
        changes.insert(0, "relative_to", label)
        frames.append(changes.reset_index())
    paired = pd.concat(frames, ignore_index=True)
    paired.to_csv(output / "paired_differences.csv", index=False)
    sensitivity = []
    for label, rows in paired.groupby("relative_to", sort=False):
        for field in ("window", "seed"):
            for value in rows[field].unique():
                retained = rows.loc[rows[field].ne(value), list(RESULT_METRICS)]
                sensitivity.append({
                    "relative_to": label, "excluded_field": field,
                    "excluded_value": value, "pairs": len(retained), **retained.mean().to_dict(),
                })
    pd.DataFrame(sensitivity).to_csv(output / "leave_one_out.csv", index=False)

    return paired


def write_quarters(frame, paired, output):
    paired = paired.merge(
        frame[["window", "capture_quarter"]].drop_duplicates(), on="window", validate="many_to_one",
    )
    by_quarter = paired.groupby(["relative_to", "capture_quarter"]).agg(
        windows=("window", "nunique"), pairs=("seed", "size"),
        risk_delta=("normalized_discounted_cost", "mean"), pnl_delta=("pnl_sum", "mean"),
        turnover_delta=("filled_notional", "mean"),
    )
    by_quarter.to_csv(output / "by_capture_quarter.csv")


def rebuild(trials, output):
    frame = pd.read_csv(trials, float_precision="round_trip")
    key = ["window", "seed"]
    if frame.duplicated([*key, "strategy"]).any():
        raise ValueError("Repeated window, seed and strategy")
    matches = frame.loc[frame.strategy.isin(("Pacing", *MODES.values()))]
    timing = matches.groupby(key)[["start_msk", "end_msk", "steps"]].nunique()
    if not timing.eq(1).all().all():
        raise ValueError("Strategies in a matched comparison have different decision periods")
    full_day = "capture_quarter" in frame
    frame = frame.sort_values(
        ["start_msk" if full_day else "window", "seed", "strategy"], kind="stable",
    )
    output.mkdir(parents=True, exist_ok=True)
    write_summary(frame, output, sort=full_day)
    paired = write_comparisons(frame, output)
    if full_day:
        write_quarters(frame, paired, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rebuild(args.trials, args.output)


if __name__ == "__main__":
    main()
