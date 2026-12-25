"""Walk-forward parameter tuning using Calmar (CAGR/MDD) or Sharpe (CAGR/Vol) objective.

Per the original author's Q&A notes (최하영), starred (*) parameters in Table 1
should be calibrated per asset class using Calmar (default) or Sharpe ratio.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Dict, List, Literal, Sequence

from spx_0dte_bot.backtest import BacktestResult, run_synthetic_demo_backtest
from spx_0dte_bot.config import StrategyConfig


ObjectiveName = Literal["calmar", "sharpe"]


@dataclass(frozen=True)
class TuningTrial:
    """Result of evaluating a single parameter combination."""

    params: Dict[str, float]
    objective: ObjectiveName
    score: float
    cagr: float
    mdd: float
    annualized_vol: float
    trades: int
    win_rate: float


def compute_objective_metrics(
    result: BacktestResult,
    n_days: int,
    trading_days_per_year: int = 252,
) -> tuple[float, float, float, float, float]:
    """Compute (cagr, mdd, ann_vol, calmar, sharpe) from a BacktestResult."""
    if result.initial_equity <= 0.0 or result.final_equity <= 0.0 or n_days <= 0:
        return -1.0, 1.0, 0.0, -math.inf, -math.inf

    cagr = (result.final_equity / result.initial_equity) ** (
        trading_days_per_year / n_days
    ) - 1.0
    mdd = result.max_drawdown_pct / 100.0

    # Daily equity returns for annualized volatility
    eq = result.equity_curve
    daily_rets: List[float] = []
    for i in range(1, len(eq)):
        if eq[i - 1] > 0.0:
            daily_rets.append((eq[i] - eq[i - 1]) / eq[i - 1])

    if len(daily_rets) >= 2:
        mean_r = sum(daily_rets) / len(daily_rets)
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        ann_vol = math.sqrt(var_r * trading_days_per_year)
    else:
        ann_vol = 0.0

    calmar = cagr / mdd if mdd > 1e-9 else (float("inf") if cagr > 0 else 0.0)
    sharpe = cagr / ann_vol if ann_vol > 1e-9 else (float("inf") if cagr > 0 else 0.0)
    return cagr, mdd, ann_vol, calmar, sharpe


def tune_table1_parameters(
    base_cfg: StrategyConfig,
    objective: ObjectiveName = "calmar",
    n_days: int = 40,
    initial_equity: float = 15_000.0,
    seed: int = 42,
    tr_min_edges: Sequence[float] = (0.030, 0.035, 0.040),
    bo_min_edges: Sequence[float] = (0.025, 0.030),
    cv_min_edges: Sequence[float] = (0.025, 0.030),
    tr_betas: Sequence[float] = (0.005, 0.015, 0.025),
    min_trades: int = 5,
) -> List[TuningTrial]:
    """Grid-search Table 1 starred (*) parameters ranked by Calmar or Sharpe ratio."""
    trials: List[TuningTrial] = []
    combos = itertools.product(tr_min_edges, bo_min_edges, cv_min_edges, tr_betas)

    for tr_edge, bo_edge, cv_edge, tr_beta in combos:
        cand_signals = replace(
            base_cfg.signals,
            tr_min_edge=tr_edge,
            bo_min_edge=bo_edge,
            cv_min_edge=cv_edge,
            tr_beta=tr_beta,
        )
        cand_cfg = replace(base_cfg, signals=cand_signals)
        res = run_synthetic_demo_backtest(
            n_days=n_days,
            initial_equity=initial_equity,
            seed=seed,
            cfg=cand_cfg,
        )
        cagr, mdd, ann_vol, calmar, sharpe = compute_objective_metrics(
            res, n_days=n_days, trading_days_per_year=base_cfg.volatility.trading_days_per_year
        )
        raw_score = calmar if objective == "calmar" else sharpe
        score = raw_score if len(res.trades) >= min_trades else -math.inf

        trials.append(
            TuningTrial(
                params={
                    "tr_min_edge": tr_edge,
                    "bo_min_edge": bo_edge,
                    "cv_min_edge": cv_edge,
                    "tr_beta": tr_beta,
                },
                objective=objective,
                score=score,
                cagr=cagr,
                mdd=mdd,
                annualized_vol=ann_vol,
                trades=len(res.trades),
                win_rate=res.win_rate,
            )
        )

    trials.sort(key=lambda t: t.score, reverse=True)
    return trials
