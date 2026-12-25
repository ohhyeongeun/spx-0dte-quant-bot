"""Section 6: Walk-forward validation metrics, synthetic simulator, and backtest engine."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.execution import (
    close_position,
    compute_tp_debit_limit,
    evaluate_exit_decision,
    settle_position_at_expiry,
)
from spx_0dte_bot.models import (
    Bar15m,
    Direction,
    ExitReason,
    OptionQuote,
    Position,
    SignalStage,
)
from spx_0dte_bot.pricing import black_scholes_d2, norm_cdf
from spx_0dte_bot.signals import evaluate_entry_cascade
from spx_0dte_bot.sizing import compute_position_size
from spx_0dte_bot.volatility import (
    build_volatility_snapshot,
    default_u_shaped_weights,
    estimate_intraday_variance_weights,
)


# ---------------------------------------------------------------------------
# Section 6 Validation Metrics
# ---------------------------------------------------------------------------


def brier_score(predicted_probs: Sequence[float], realized_outcomes: Sequence[float]) -> float:
    """Section 6(i): Brier Score = mean((p_i - y_i)^2)."""
    if not predicted_probs or len(predicted_probs) != len(realized_outcomes):
        raise ValueError("predicted_probs and realized_outcomes must have equal non-zero length.")
    return sum((p - y) ** 2 for p, y in zip(predicted_probs, realized_outcomes)) / len(
        predicted_probs
    )


def calibration_bins(
    predicted_probs: Sequence[float],
    realized_outcomes: Sequence[float],
    n_bins: int = 5,
) -> List[Dict[str, float]]:
    """Section 6(i): Probability calibration reliability buckets."""
    bins: List[List[Tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(predicted_probs, realized_outcomes):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((p, y))

    report: List[Dict[str, float]] = []
    for i, bucket in enumerate(bins):
        if not bucket:
            continue
        avg_p = sum(x[0] for x in bucket) / len(bucket)
        avg_y = sum(x[1] for x in bucket) / len(bucket)
        report.append(
            {
                "bin_low": i / n_bins,
                "bin_high": (i + 1) / n_bins,
                "count": float(len(bucket)),
                "mean_predicted": avg_p,
                "mean_realized": avg_y,
                "calibration_error": abs(avg_p - avg_y),
            }
        )
    return report


def max_drawdown_pct(equity_curve: Sequence[float]) -> float:
    """Compute maximum drawdown as a positive fraction (e.g. 0.20 = 20%)."""
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    mdd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = (peak - eq) / peak
            if dd > mdd:
                mdd = dd
    return mdd


def vix_regime_label(vix_decimal: Optional[float]) -> str:
    """Section 6(iii): Classify VIX into <15, 15-22, >22 regimes."""
    if vix_decimal is None:
        return "UNKNOWN"
    vix_pts = vix_decimal * 100.0 if vix_decimal <= 2.0 else vix_decimal
    if vix_pts < 15.0:
        return "VIX<15"
    if vix_pts <= 22.0:
        return "VIX_15-22"
    return "VIX>22"


@dataclass
class BacktestResult:
    """Summary of a simulated or historical backtest run."""

    initial_equity: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    calmar_ratio: float
    trades: List[Position] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    brier: Optional[float] = None
    regime_summary: Dict[str, Dict[str, float]] = field(default_factory=dict)
    stage_counts: Dict[str, int] = field(default_factory=dict)
    exit_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.realized_pnl > 0.0)
        return wins / len(self.trades)


# ---------------------------------------------------------------------------
# Synthetic SPX 0DTE Market Generator (for self-contained demo & testing)
# ---------------------------------------------------------------------------


def _bs_option_price(spot: float, strike: float, sigma: float, tau: float, right: str) -> float:
    """Zero-rate Black-Scholes European 0DTE option price."""
    if tau <= 0.0 or sigma <= 0.0:
        return max(0.0, spot - strike) if right == "C" else max(0.0, strike - spot)
    vol_sqrt = sigma * math.sqrt(tau)
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tau) / vol_sqrt
    d2 = d1 - vol_sqrt
    if right == "C":
        return max(0.05, spot * norm_cdf(d1) - strike * norm_cdf(d2))
    return max(0.05, strike * norm_cdf(-d2) - spot * norm_cdf(-d1))


def generate_synthetic_option_chain(
    spot: float,
    iv_atm: float,
    tau_wall: float,
    strike_step: float = 5.0,
    n_strikes_each_side: int = 20,
    skew_put_boost: float = 0.25,
    skew_call_boost: float = 0.12,
    spread_width_pct: float = 0.06,
) -> List[OptionQuote]:
    """Generate a realistic SPX 0DTE option chain with volatility skew & NBBO spreads."""
    center = round(spot / strike_step) * strike_step
    chain: List[OptionQuote] = []

    for i in range(-n_strikes_each_side, n_strikes_each_side + 1):
        strike = center + i * strike_step
        moneyness = (strike - spot) / spot
        # SPX skew: downside puts trade at higher IV than ATM (variance risk premium)
        if moneyness < 0.0:
            iv = iv_atm * (1.0 + skew_put_boost * abs(moneyness) * 100.0 * 0.15)
        else:
            iv = iv_atm * (1.0 + skew_call_boost * abs(moneyness) * 100.0 * 0.10)

        for right in ("P", "C"):
            theo = _bs_option_price(spot, strike, iv, tau_wall, right)
            half_sp = max(0.05, round((theo * spread_width_pct * 0.5) / 0.05) * 0.05)
            bid = max(0.05, round((theo - half_sp) / 0.05) * 0.05)
            ask = max(bid + 0.05, round((theo + half_sp) / 0.05) * 0.05)
            chain.append(
                OptionQuote(
                    strike=strike,
                    right=right,
                    bid=bid,
                    ask=ask,
                    bid_size=80,
                    ask_size=80,
                    iv=iv,
                )
            )
    return chain


def run_synthetic_demo_backtest(
    n_days: int = 60,
    initial_equity: float = 15_000.0,
    seed: int = 42,
    slippage_concession: float = 0.35,  # Section 6(ii): 25-50% concession from mid to natural
    cfg: Optional[StrategyConfig] = None,
) -> BacktestResult:
    """Run a self-contained multi-day synthetic SPX 0DTE backtest for verification & demo."""
    cfg = cfg or StrategyConfig()
    rng = random.Random(seed)
    weights = default_u_shaped_weights(cfg.volatility.bars_per_day)

    all_bars: List[Bar15m] = []
    spot = 6000.0
    start_date = date(2025, 1, 2)

    # Warm-up 10 trading days so EWMA & Garman-Klass have full history
    warmup_days = 10
    total_days = warmup_days + n_days

    equity = initial_equity
    equity_curve: List[float] = [equity]
    trades: List[Position] = []
    pred_probs: List[float] = []
    realized_wins: List[float] = []

    current_date = start_date
    simulated_days = 0
    while simulated_days < total_days:
        if current_date.weekday() >= 5:
            current_date += timedelta(days=1)
            continue

        # Daily regime: realized vol vs slightly elevated implied vol (VRP)
        vix_level = rng.choice([0.13, 0.16, 0.19, 0.24])
        realized_ann_vol = vix_level * rng.uniform(0.72, 0.98)
        vix1d_level = vix_level * rng.uniform(0.90, 1.18)
        day_drift = rng.gauss(0.0, 0.0022)  # Intraday trend component

        s_open = spot
        today_bars: List[Bar15m] = []
        open_position: Optional[Position] = None
        entries_today = 0

        for b in range(cfg.volatility.bars_per_day):
            bar_close_mins = 9 * 60 + 30 + (b + 1) * 15
            bar_dt = datetime.combine(
                current_date, time(bar_close_mins // 60, bar_close_mins % 60)
            )
            bar_vol = realized_ann_vol * math.sqrt(weights[b] / cfg.volatility.trading_days_per_year)
            bar_ret = day_drift / cfg.volatility.bars_per_day + rng.gauss(0.0, bar_vol)
            o = spot
            c = o * math.exp(bar_ret)
            wick = abs(rng.gauss(0.0, bar_vol * 0.45))
            h = max(o, c) * math.exp(wick)
            l = min(o, c) * math.exp(-wick)
            vol = 100_000.0 * rng.uniform(0.8, 1.6)
            bar = Bar15m(timestamp=bar_dt, open=o, high=h, low=l, close=c, volume=vol)
            today_bars.append(bar)
            all_bars.append(bar)
            spot = c

            if simulated_days < warmup_days:
                continue

            # Evaluate signals / exits on live trading days
            if b >= 2 and b < cfg.volatility.bars_per_day - 1:
                vol_snap = build_volatility_snapshot(
                    current_time=bar_dt.time(),
                    completed_bars=all_bars,
                    vol_cfg=cfg.volatility,
                    variance_weights=weights,
                    vix=vix_level,
                    vix1d=vix1d_level,
                    atm_iv_0dte=vix1d_level * 1.03,
                )
                chain = generate_synthetic_option_chain(
                    spot=spot,
                    iv_atm=vix1d_level * 1.03,
                    tau_wall=vol_snap.tau_wall,
                )

                # Manage open position exits
                if open_position is not None and open_position.is_open:
                    matching = _find_spread_in_chain(
                        chain, open_position.direction, open_position.k1, open_position.k2
                    )
                    if matching is not None:
                        sigma_rem = vol_snap.sigma_med * math.sqrt(vol_snap.tau_eff)
                        exit_dec = evaluate_exit_decision(
                            now=bar_dt,
                            spot=spot,
                            position=open_position,
                            current_spread_quote=matching,
                            sigma_rem=sigma_rem,
                            cfg=cfg,
                        )
                        if exit_dec is not None:
                            reason, exit_debit = exit_dec
                            pnl = close_position(open_position, bar_dt, reason, exit_debit, cfg)
                            equity += pnl
                            trades.append(open_position)
                            pred_probs.append(open_position.metadata.get("v_stage", 0.5))
                            realized_wins.append(1.0 if pnl > 0.0 else 0.0)
                            open_position = None

                # Evaluate new entry if flat
                if open_position is None and entries_today == 0:
                    vol_30m = sum(x.volume for x in today_bars[-2:])
                    vwap = sum(x.close * x.volume for x in today_bars) / max(
                        1.0, sum(x.volume for x in today_bars)
                    )
                    scored = evaluate_entry_cascade(
                        current_dt=bar_dt,
                        s_open=s_open,
                        spot=spot,
                        today_completed_bars=today_bars,
                        option_chain=chain,
                        vol_snapshot=vol_snap,
                        cfg=cfg,
                        vwap=vwap,
                        volume_30m=vol_30m,
                        avg_volume_30m_tod_20d=200_000.0,
                        entries_today=entries_today,
                    )
                    if scored is not None:
                        sizing = compute_position_size(
                            scored=scored,
                            equity=equity,
                            buying_power=equity * 2.0,
                            cfg=cfg,
                            term_structure_inverted=vol_snap.term_structure_inverted,
                        )
                        if sizing.contracts > 0:
                            # Section 6(ii): Realistic fill with concession toward natural
                            cand = scored.candidate
                            fill_credit = cand.credit_mid - slippage_concession * (
                                cand.credit_mid - cand.credit_natural
                            )
                            fill_credit = max(0.05, fill_credit)
                            entry_fee = sizing.contracts * 2.0 * cfg.product.fee_per_leg
                            tp_limit = compute_tp_debit_limit(cand.width, cfg)
                            open_position = Position(
                                entry_time=bar_dt,
                                stage=scored.stage,
                                direction=cand.direction,
                                k1=cand.k1,
                                k2=cand.k2,
                                contracts=sizing.contracts,
                                entry_credit=fill_credit,
                                entry_fee_total=entry_fee,
                                tp_debit_limit=tp_limit,
                                sigma_med_at_entry=vol_snap.sigma_med,
                                vix_at_entry=vix_level,
                                metadata={"v_stage": scored.v_stage},
                            )
                            entries_today += 1

        # 16:00 ET cash settlement if still open
        if open_position is not None and open_position.is_open:
            pnl = settle_position_at_expiry(
                position=open_position,
                settlement_spot=spot,
                expiry_time=today_bars[-1].timestamp,
                cfg=cfg,
            )
            equity += pnl
            trades.append(open_position)
            pred_probs.append(open_position.metadata.get("v_stage", 0.5))
            realized_wins.append(1.0 if pnl > 0.0 else 0.0)
            open_position = None

        if simulated_days >= warmup_days:
            equity_curve.append(equity)

        # Periodically refresh intraday variance weights
        if simulated_days >= warmup_days and simulated_days % 20 == 0:
            weights = estimate_intraday_variance_weights(all_bars, cfg.volatility)

        simulated_days += 1
        current_date += timedelta(days=1)

    total_ret = (equity - initial_equity) / initial_equity
    mdd = max_drawdown_pct(equity_curve)
    ann_ret = ((equity / initial_equity) ** (252.0 / max(1, n_days))) - 1.0 if equity > 0 else -1.0
    calmar = ann_ret / mdd if mdd > 1e-9 else float("inf")

    stage_counts: Dict[str, int] = {}
    exit_counts: Dict[str, int] = {}
    regime_pnls: Dict[str, List[float]] = {}
    for tr in trades:
        stage_counts[tr.stage.value] = stage_counts.get(tr.stage.value, 0) + 1
        reason_key = tr.exit_reason.value if tr.exit_reason else "UNKNOWN"
        exit_counts[reason_key] = exit_counts.get(reason_key, 0) + 1
        reg = vix_regime_label(tr.vix_at_entry)
        regime_pnls.setdefault(reg, []).append(tr.realized_pnl)

    regime_summary: Dict[str, Dict[str, float]] = {}
    for reg, pnls in regime_pnls.items():
        wins = sum(1 for p in pnls if p > 0.0)
        regime_summary[reg] = {
            "trades": float(len(pnls)),
            "win_rate": wins / len(pnls),
            "total_pnl": sum(pnls),
        }

    return BacktestResult(
        initial_equity=initial_equity,
        final_equity=equity,
        total_return_pct=total_ret * 100.0,
        max_drawdown_pct=mdd * 100.0,
        calmar_ratio=calmar,
        trades=trades,
        equity_curve=equity_curve,
        brier=brier_score(pred_probs, realized_wins) if pred_probs else None,
        regime_summary=regime_summary,
        stage_counts=stage_counts,
        exit_counts=exit_counts,
    )


def _find_spread_in_chain(
    chain: Sequence[OptionQuote],
    direction: Direction,
    k1: float,
    k2: float,
):
    from spx_0dte_bot.models import VerticalSpreadCandidate

    right = "P" if direction == Direction.YES else "C"
    by_k = {q.strike: q for q in chain if q.right == right}
    if k1 not in by_k or k2 not in by_k:
        return None
    short_leg = by_k[k2] if direction == Direction.YES else by_k[k1]
    long_leg = by_k[k1] if direction == Direction.YES else by_k[k2]
    return VerticalSpreadCandidate(
        direction=direction,
        k1=k1,
        k2=k2,
        short_leg=short_leg,
        long_leg=long_leg,
    )
