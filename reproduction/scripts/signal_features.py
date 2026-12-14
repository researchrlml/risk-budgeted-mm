"""Feature definitions used by the frozen ETHUSDT direction classifiers."""

import numpy as np
import pandas as pd


QUOTE_SIZE = {"ETHUSDT": 1.2455625}
SOURCE_NOTEBOOK_SHA256 = "6672779eaf3736b0121eadc4165799d81fbad11a5f245a975d339137153bbdae"


def infer_tick_size(states: pd.DataFrame) -> float:
    gaps = []

    for i in range(1, 5):
        gaps.append(
            states[f"ask_price_{i+1}"].to_numpy(float)
            - states[f"ask_price_{i}"].to_numpy(float)
        )
        gaps.append(
            states[f"bid_price_{i}"].to_numpy(float)
            - states[f"bid_price_{i+1}"].to_numpy(float)
        )

    x = np.concatenate(gaps)
    x = x[np.isfinite(x) & (x > 0)]

    values, counts = np.unique(
        np.round(x, 10),
        return_counts=True,
    )

    return float(
        values[np.argmax(counts)]
    )


def cumulative_window_mean(
    values: np.ndarray,
    left_idx: np.ndarray,
) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    n = len(values)

    cs = np.concatenate(
        [
            np.asarray([0.0]),
            np.cumsum(
                np.nan_to_num(
                    values,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            ),
        ]
    )

    valid = np.isfinite(values).astype(np.int64)

    cc = np.concatenate(
        [
            np.asarray([0], dtype=np.int64),
            np.cumsum(valid),
        ]
    )

    right = np.arange(
        1,
        n + 1,
        dtype=np.int64,
    )

    sums = cs[right] - cs[left_idx]
    counts = cc[right] - cc[left_idx]

    return np.divide(
        sums,
        np.maximum(counts, 1),
        dtype=np.float64,
    )


def build_predictor_features(
    symbol: str,
    states: pd.DataFrame,
    split: pd.DataFrame,
):
    tick = infer_tick_size(states)
    N = float(QUOTE_SIZE[symbol])

    ts_ms = pd.to_numeric(
        states["local_timestamp"]
    ).to_numpy(np.int64)

    mid = states["mid_price"].to_numpy(np.float64)
    log_mid = np.log(
        np.maximum(mid, 1e-12)
    )

    feature = {}

    # --------------------------------------------------
    # Current LOB geometry
    # --------------------------------------------------
    for i in range(1, 6):
        bp = states[f"bid_price_{i}"].to_numpy(np.float64)
        ap = states[f"ask_price_{i}"].to_numpy(np.float64)

        bq = states[f"bid_qty_{i}"].to_numpy(np.float64)
        aq = states[f"ask_qty_{i}"].to_numpy(np.float64)

        feature[f"bid_offset_{i}_ticks"] = (
            (bp - mid) / tick
        )
        feature[f"ask_offset_{i}_ticks"] = (
            (ap - mid) / tick
        )

        feature[f"bid_qty_{i}_logN"] = np.log1p(
            np.maximum(bq, 0.0) / N
        )
        feature[f"ask_qty_{i}_logN"] = np.log1p(
            np.maximum(aq, 0.0) / N
        )

    best_bid = states["bid_price_1"].to_numpy(np.float64)
    best_ask = states["ask_price_1"].to_numpy(np.float64)

    feature["spread_ticks"] = (
        (best_ask - best_bid) / tick
    )

    b1 = states["bid_qty_1"].to_numpy(np.float64)
    a1 = states["ask_qty_1"].to_numpy(np.float64)

    micro = (
        best_ask * b1
        + best_bid * a1
    ) / np.maximum(
        b1 + a1,
        1e-12,
    )

    feature["microprice_minus_mid_ticks"] = (
        (micro - mid) / tick
    )

    bid_q = np.stack(
        [
            states[f"bid_qty_{i}"].to_numpy(np.float64)
            for i in range(1, 6)
        ],
        axis=1,
    )
    ask_q = np.stack(
        [
            states[f"ask_qty_{i}"].to_numpy(np.float64)
            for i in range(1, 6)
        ],
        axis=1,
    )

    for k in [1, 3, 5]:
        bv = bid_q[:, :k].sum(axis=1)
        av = ask_q[:, :k].sum(axis=1)

        feature[f"imbalance_l{k}"] = (
            (bv - av)
            / np.maximum(bv + av, 1e-12)
        )

    if "log_mid_return_prev" in states.columns:
        update_return = (
            states["log_mid_return_prev"]
            .to_numpy(np.float64)
        )
    else:
        update_return = np.zeros(
            len(states),
            dtype=np.float64,
        )
        update_return[1:] = np.diff(log_mid)

    feature["log_mid_return_prev"] = update_return

    # --------------------------------------------------
    # Existing causal historical trade features.
    # We deliberately whitelist semantic prefixes.
    # --------------------------------------------------
    allowed_trade_tokens = (
        "trade_imbalance",
        "signed_qty",
        "trade_qty",
        "trade_count",
        "buy_qty",
        "sell_qty",
        "buy_count",
        "sell_count",
    )

    allowed_window_tokens = (
        "100ms",
        "500ms",
        "1000ms",
        "5000ms",
    )

    for col in states.columns:
        name = str(col).lower()

        if not any(
            token in name
            for token in allowed_trade_tokens
        ):
            continue

        if not any(
            token in name
            for token in allowed_window_tokens
        ):
            continue

        x = pd.to_numeric(
            states[col],
            errors="coerce",
        ).to_numpy(np.float64)

        if "imbalance" in name:
            transformed = np.clip(
                np.nan_to_num(x, nan=0.0),
                -1.0,
                1.0,
            )
        elif "signed_qty" in name:
            transformed = (
                np.sign(
                    np.nan_to_num(x, nan=0.0)
                )
                * np.log1p(
                    np.abs(
                        np.nan_to_num(x, nan=0.0)
                    ) / N
                )
            )
        elif "qty" in name:
            transformed = np.log1p(
                np.maximum(
                    np.nan_to_num(x, nan=0.0),
                    0.0,
                ) / N
            )
        elif "count" in name:
            transformed = np.log1p(
                np.maximum(
                    np.nan_to_num(x, nan=0.0),
                    0.0,
                )
            )
        else:
            transformed = np.nan_to_num(
                x,
                nan=0.0,
            )

        feature[f"state__{col}"] = transformed

    # --------------------------------------------------
    # Physical-time multi-granularity trailing features
    # --------------------------------------------------
    imbalance_l1 = feature["imbalance_l1"]
    imbalance_l5 = feature["imbalance_l5"]

    update_return_sq = np.square(
        np.nan_to_num(
            update_return,
            nan=0.0,
        )
    )

    for window_s in [10, 60, 300, 600]:
        left = np.searchsorted(
            ts_ms,
            ts_ms - int(window_s * 1000),
            side="left",
        ).astype(np.int64)

        lag_idx = np.minimum(
            left,
            np.arange(len(ts_ms))
        )

        feature[f"past_mid_return_{window_s}s"] = (
            log_mid - log_mid[lag_idx]
        )

        mean_sq = cumulative_window_mean(
            update_return_sq,
            left,
        )

        feature[f"rms_update_return_{window_s}s"] = np.sqrt(
            np.maximum(mean_sq, 0.0)
        )

        feature[f"mean_imbalance_l1_{window_s}s"] = (
            cumulative_window_mean(
                imbalance_l1,
                left,
            )
        )

        feature[f"mean_imbalance_l5_{window_s}s"] = (
            cumulative_window_mean(
                imbalance_l5,
                left,
            )
        )

    X = pd.DataFrame(
        feature,
        dtype=np.float32,
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0.0)

    meta = pd.DataFrame(
        {
            "state_idx": split["state_idx"].to_numpy(np.int64),
            "local_timestamp": ts_ms,
            "split": split["split"].astype(str).to_numpy(),
            "experiment_episode_id": (
                split["experiment_episode_id"]
                .to_numpy(np.int64)
            ),
        }
    )

    return X, meta, tick
