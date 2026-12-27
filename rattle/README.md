# Rattle Formal Verification Pilot (`spx-0dte-quant-bot`)

> **Disclaimer:** These `.rt` / `.antt` files are **uncompiled experimental stubs** following `anthropics/rattle` research-preview syntax (x86-64 Linux only, unmaintained research preview). For high-speed numerical pricing and sizing, use the zero-dependency Rust engine in `../rust/`.

## Verified Invariant Targets

1. **Conservative Discrete Kelly Sizing (`discrete_kelly_contracts`)**: Guarantees `N <= min(n_equity, n_bp, n_depth)` and strictly prohibits rounding `N == 0` up to 1 contract.
2. **Bounded Kelly Allocation (`clamp_kelly_bps`)**: Proves `0 <= f_alloc_bps <= f_max_bps` and halving under term-structure inversion.
3. **Allowed Spread Widths (`spread_width_allowed`)**: Enforces Cboe SPX 0DTE candidate widths `{10, 15, 20, 25}`.
4. **Daily Loss Kill Switch (`kill_switch_triggered`)**: Monotonic risk halt once daily drawdown reaches limit.
