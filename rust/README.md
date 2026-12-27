# spx-0dte-bot (Rust CLI)

High-performance Rust port of [`spx-0dte-quant-bot`](../README.md) with full mathematical, execution, and CLI parity, plus `rayon`-parallelized parameter tuning and multi-seed backtest sweeps.

## Features

- **Pricing & Greeks (`pricing`)**: High-precision pure-Rust `erf`, `lgamma`, regularized incomplete beta, unit-variance Student-t CDF (`T_nu`), Black-Scholes `d2` & Greeks (Delta/Gamma/Vega/Theta), asymmetric fat-tail `P_fat`, and Simpson 3-point `V_true`.
- **Volatility & Macro (`volatility`)**: Overnight-gap-free 7-day EWMA, 90m Garman-Klass, VIX1D/ATM-IV floor with outage fallback, term-structure inversion detection, 180-day U-shaped intraday variance clock (`tau_eff`), and macro/ex-dividend blackouts.
- **Signals & Kelly Sizing (`signals`, `sizing`)**: 3-stage cascade (`US-TR` -> `US-BO` -> `US-CV`), liquidity gate, expected log-growth (`G`) strike selection, conservative discrete Kelly (`N=0` never rounded up), and Table 2 capital calculator.
- **Execution, Exits & Backend (`execution`, `engine`, `data_io`, `api`)**: Cboe COB atomic combo order state machine, TP/Breach-SL/EOD Pin Guard/Mandatory Pre-Close exits, idempotent `TradingEngine` with kill switches & JSONL audit log, validated CSV loaders, and lightweight JSON REST API.
- **Parallel Backtesting & Tuning (`backtest`, `tuner`)**: `rayon`-powered parallel Table 1 grid search (Calmar/Sharpe) and multi-seed synthetic sweeps.

## Build & Test

```bash
cargo test
cargo build --release
```

## CLI Usage

```bash
# Table 2 minimum capital requirements
./target/release/spx-0dte-bot table2 --preset spx
./target/release/spx-0dte-bot table2 --preset xsp --json

# 60-day synthetic 0DTE demo backtest
./target/release/spx-0dte-bot demo --preset spx --days 60 --equity 15000 --seed 42

# Parallel Table 1 parameter tuning (Rayon)
./target/release/spx-0dte-bot tune --preset spx --objective calmar --days 30 --top 5

# Parallel multi-seed backtest sweep (Rayon)
./target/release/spx-0dte-bot sweep --preset spx --days 60 --seeds 16 --base-seed 42

# Single spread valuation + Black-Scholes Greeks
./target/release/spx-0dte-bot price --preset spx --direction YES --spot 6000 --k-short 5950 --width 10 --credit 1.50 --sigma 16 --time-et 11:30

# Start lightweight JSON REST API server
./target/release/spx-0dte-bot serve --host 127.0.0.1 --port 8080
```
