"""Command-line interface for running demos and inspecting spec tables."""

from __future__ import annotations

import argparse
import sys

from spx_0dte_bot.backtest import run_synthetic_demo_backtest
from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.sizing import minimum_capital_table


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = StrategyConfig()
    res = run_synthetic_demo_backtest(
        n_days=args.days,
        initial_equity=args.equity,
        seed=args.seed,
        slippage_concession=args.slippage,
        cfg=cfg,
    )
    print("=== SPX 0DTE Quant Bot — Synthetic Demo Backtest ===")
    print(f"Trading Days     : {args.days}")
    print(f"Initial Equity   : ${res.initial_equity:,.2f}")
    print(f"Final Equity     : ${res.final_equity:,.2f}")
    print(f"Total Return     : {res.total_return_pct:+.2f}%")
    print(f"Max Drawdown     : {res.max_drawdown_pct:.2f}%")
    print(f"Calmar Ratio     : {res.calmar_ratio:.2f}")
    print(f"Total Trades     : {len(res.trades)}")
    print(f"Win Rate         : {res.win_rate * 100.0:.2f}%")
    if res.brier is not None:
        print(f"Brier Score      : {res.brier:.4f}")
    print(f"Stage Breakdown  : {res.stage_counts}")
    print(f"Exit Breakdown   : {res.exit_counts}")
    if res.regime_summary:
        print("VIX Regimes:")
        for reg, stats in sorted(res.regime_summary.items()):
            print(
                f"  {reg:10s} -> trades={int(stats['trades'])}, "
                f"win_rate={stats['win_rate']*100:.1f}%, pnl=${stats['total_pnl']:+,.2f}"
            )
    return 0


def _cmd_table2(_args: argparse.Namespace) -> int:
    cfg = StrategyConfig()
    rows = minimum_capital_table(cfg, p_mkt=0.85)
    print("=== Table 2: SPX Spread Width Risk & Minimum Capital (p_mkt = 0.85) ===")
    print(f"{'Width':>8s} | {'Max Risk / Ct':>14s} | {'f_max=10% Min':>14s} | {'f_max=15% Min':>14s}")
    print("-" * 60)
    for r in rows:
        print(
            f"{r['width']:6.0f}pt | "
            f"${r['max_risk_per_contract']:13,.2f} | "
            f"${r['min_capital_f10']:13,.2f} | "
            f"${r['min_capital_f15']:13,.2f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spx-0dte-bot",
        description="Open-source SPX 0DTE Vertical Credit Spread Quant Bot",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a synthetic SPX 0DTE demo backtest")
    p_demo.add_argument("--days", type=int, default=60, help="Number of trading days")
    p_demo.add_argument("--equity", type=float, default=15_000.0, help="Initial equity ($)")
    p_demo.add_argument("--seed", type=int, default=42, help="RNG seed")
    p_demo.add_argument(
        "--slippage",
        type=float,
        default=0.35,
        help="Concession from mid toward natural (0.25-0.50 per spec Section 6)",
    )
    p_demo.set_defaults(func=_cmd_demo)

    p_t2 = sub.add_parser("table2", help="Print Table 2 minimum capital requirements")
    p_t2.set_defaults(func=_cmd_table2)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
