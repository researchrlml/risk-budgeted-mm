# Reproducing the ETHUSDT replay

This directory contains the code and tables for the ETHUSDT replay on 10–11 December 2026.
The replay uses the July-trained policies. The December trades and order-book snapshots
are aligned by local receipt time for the main comparisons.

## Rebuild the tables

Run the commands from the repository root. The per-window CSV is enough to rebuild the
tables with Python 3.11 and pandas.

```sh
python3.11 -m venv reproduction/.venv
. reproduction/.venv/bin/activate
python -m pip install pandas==2.0.3 numpy==1.26.4

python reproduction/scripts/report_tables.py \
  --trials reproduction/results/december_extension/results.csv \
  --output reproduction/work/tables
```

| File | Contents |
| --- | --- |
| [December controller comparison](results/december_residual/results.csv) | Fixed-penalty continuation, realized-exposure budget pacing and order-aware residual risk control on three windows and five seeds. |
| [December forecast pilot](results/december_forecast_pilot/results.csv) | The same three windows with two additional runs per window and seed. Both runs use the frozen pacing policy with a continuous fill forecast. |
| [December extension](results/december_extension/results.csv) | Budget pacing and the two fill forecasts on 38 additional, non-overlapping 30-minute windows. There are 190 window–seed pairs per strategy. |
| [Extension summary](results/december_extension/summary.csv) and [paired differences](results/december_extension/paired_differences.csv) | Mean risk, PnL, filled notional and number of budget-feasible runs. Paired differences subtract the indicated comparator from the queue-aware forecast. |
| [July fill forecast](results/july_fill_signal/metrics.json) and [December forecast assessment](results/december_fill_signal/metrics.json) | Weighted errors for forecasts of the fraction of a live order that fills over the next 120 decisions. |

Risk is normalized discounted inventory exposure. PnL and filled notional are in USDT.
The replay budget is 1.2142215138. Maker fees and placement and cancellation latency
are set to zero. The extension covers unused windows from the same December recording.
In the CSVs, `Pacing` denotes realized-exposure budget pacing. Each forecast label
denotes the residual controller driven by that forecast.

The [checkpoint and trajectory audit](results/december_residual/pacing_order_aware_audit.json)
records distinct checkpoint hashes and identical December actions for four of the five
paired seeds. The older [July claims note](../results/d3/article_claims.md) reports a
strictly positive alarm on 16.91% of July validation decisions. The audited maximum of
approximately $1.78\times 10^{-15}$ puts that count at floating-point roundoff.
The [clock comparison](results/receipt_clock_pilot/vs_exchange_clock.csv) records the
exchange-clock and receipt-clock results for seed 10802 in the first December window.

## Replay from the original inputs

Install the replay dependencies in the same environment. The frozen forecasts were
serialized with scikit-learn 1.3.0. The runners use CPU. Clang is optional for the
extension and speeds up tree prediction.

```sh
python -m pip install -r reproduction/requirements.txt
```

Place the following inputs under `reproduction/inputs/`. The original inputs can be
requested from the authors. [SHA-256 checksums](manifests/inputs.sha256) identify the
four capture CSVs and the two archives.

| Input | Expected contents |
| --- | --- |
| `20261210T192853Z_2c763af1/` | The four original Binance Spot depth and trades CSVs, including local receipt timestamps. |
| `ethusdt_signal_models.zip` | Four frozen LightGBM direction models bearing the suffix `_trainval_frozen.txt`. The signal feature code is in [signal_features.py](scripts/signal_features.py). |
| `rimm-d3-ethusdt-2026-10-05-final-checkpoints.zip` | The original checkpoint backup for all five seeds and three controller arms, including `checkpoint_manifest.csv`. |

Use `(cd reproduction/inputs && shasum -a 256 -c ../manifests/inputs.sha256)` to check the
files. The per-model and per-checkpoint hashes are also recorded in the prepared-data and
controller manifests. Allow several gigabytes of free space for the Parquet files under `reproduction/work/`. Reduce `--workers` if memory is limited.

```sh
inputs=reproduction/inputs
work=reproduction/work
scripts=reproduction/scripts
published=reproduction/results
checkpoints="$inputs/rimm-d3-ethusdt-2026-10-05-final-checkpoints.zip"
forecasts="$published/july_fill_signal"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1

python "$scripts/prepare_d3_december.py" \
  --session "$inputs/20261210T192853Z_2c763af1" \
  --models "$inputs/ethusdt_signal_models.zip" --trade-clock receipt \
  --reference-manifest reproduction/manifests/december_prepared.json \
  --output "$work/prepared"

python "$scripts/run_d3_batch.py" --repo-root . --prepared "$work/prepared" \
  --checkpoints "$checkpoints" \
  --pilot-report "$published/receipt_clock_pilot/comparison.json" \
  --output "$work/residual"

python "$scripts/run_d4_controller.py" --repo-root . --prepared "$work/prepared" \
  --checkpoints "$checkpoints" --reference "$work/residual" --models "$forecasts" \
  --output "$work/forecast-pilot"

python "$scripts/run_d4_full_day.py" --repo-root . --prepared "$work/prepared" \
  --checkpoints "$checkpoints" --reference "$work/forecast-pilot" --models "$forecasts" \
  --output "$work/extension"
```

The replay writes its own traces. Each `--reference` above points to a generated
directory with those traces. Manifest paths are relative to the directory containing the
manifest. Use fresh output directories for data preparation and the pilot runs. The
extension resumes completed window–seed pairs when called with the same inputs and output.

To verify the checkpoint hashes and compare the saved December trajectories step by step,
run the audit against the first batch output. The archived audit also includes the
inspection of saved July trajectories and the December alarm-disabled diagnostic.

```sh
python "$scripts/audit_residual_checkpoints.py" --repo-root . --prepared "$work/prepared" \
  --checkpoints "$checkpoints" --reference "$work/residual" --output "$work/checkpoint-audit.json"
```

## Check the fill forecasts

The replay loads the two frozen July forecasts in `results/july_fill_signal/models.joblib`.
Use the copy distributed here with the [recorded hash](results/december_extension/manifest.json).

To fit the forecasts again, place the original July inputs under `reproduction/inputs/july`.
The July tree contains `configs/{data,simulator}.yaml`, `data/processed/ETHUSDT/states.parquet`,
`data/raw/ETHUSDT/trades.parquet`, `artifacts/splits/ethusdt_state_splits.parquet` and
`artifacts/imm_predictive_signals/ETHUSDT/signals.parquet`.

```sh
python "$scripts/export_july_order_fills.py" --repo-root . --july-root "$inputs/july" \
  --checkpoints "$checkpoints" --output "$work/july-orders"
python "$scripts/fit_order_fill_signal.py" --orders "$work/july-orders" \
  --output "$work/july-fit"
python "$scripts/test_december_fill_signal.py" --repo-root . --prepared "$work/prepared" \
  --reference "$work/residual" --models "$forecasts" --output "$work/december-fill-signal"
```
