# Risk-Budgeted Inventory-Aware Market Making

Research code and frozen validation artifacts for constrained
reinforcement learning in multi-level market making.

## Experiments

1. Source policy with a fixed inventory penalty.
2. Order-aware adaptive-dual controller.
3. Fixed-penalty continuation, realized-exposure budget pacing and order-aware residual risk control.

## Repository structure

- notebooks: complete experimental notebooks;
- src/mmrl: environment, simulator, reward, risk and TD3 code;
- configs: sanitized configuration and frozen protocols;
- results: aggregate tables, inference and figures.

Raw data, checkpoints, replay buffers and transition-level
Parquet files are intentionally excluded.

The original controller comparisons use July development-validation windows. The [December reproduction package](reproduction/README.md) contains the receipt-time replay code, results and commands for rebuilding the tables.
