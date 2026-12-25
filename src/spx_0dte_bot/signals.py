"""Section 4: Entry signal cascade (US-TR -> US-BO -> US-CV) and strike selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Optional, Sequence

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.models import (
    Bar15m,
    Direction,
    MacroEventType,
    OptionQuote,
    ScoredCandidate,
    SignalStage,
    VerticalSpreadCandidate,
    VolatilitySnapshot,
)
from spx_0dte_bot.pricing import (
    bs_win_prob,
    effective_cost,
    satisfies_min_width,
    vertical_spread_true_value,
)
from spx_0dte_bot.volatility import is_macro_blocked


@dataclass(frozen=True)
class IntradayFeatures:
    """Eq. (11): Intraday path and regime features at current timestamp t."""

    direction: Optional[Direction]
    efficiency_ratio: float
    same_side: float
    rvol_tod: float
    ret_30m: float
    rho_sigma: float


def compute_intraday_features(
    s_open: float,
    spot: float,
    today_completed_bars: Sequence[Bar15m],
    vol_snapshot: VolatilitySnapshot,
    volume_30m: float = 0.0,
    avg_volume_30m_tod_20d: float = 1.0,
) -> IntradayFeatures:
    """Eq. (11): Compute ER, same_side, RVOL_TOD, ret_30m, and rho_sigma."""
    if spot > s_open:
        direction: Optional[Direction] = Direction.YES
        curr_sign = 1
    elif spot < s_open:
        direction = Direction.NO
        curr_sign = -1
    else:
        direction = None
        curr_sign = 0

    closes = [b.close for b in sorted(today_completed_bars, key=lambda b: b.timestamp)]
    path = [s_open, *closes, spot]
    total_variation = sum(abs(path[i] - path[i - 1]) for i in range(1, len(path)))
    er = abs(spot - s_open) / total_variation if total_variation > 0.0 else 0.0

    if closes and curr_sign != 0:
        same_count = sum(
            1 for c in closes if (1 if c > s_open else (-1 if c < s_open else 0)) == curr_sign
        )
        same_side = same_count / len(closes)
    else:
        same_side = 0.0

    rvol_tod = (
        volume_30m / avg_volume_30m_tod_20d if avg_volume_30m_tod_20d > 0.0 else 0.0
    )

    if len(closes) >= 2 and closes[-2] > 0.0:
        ret_30m = (spot - closes[-2]) / closes[-2]
    elif s_open > 0.0:
        ret_30m = (spot - s_open) / s_open
    else:
        ret_30m = 0.0

    rho_sigma = vol_snapshot.sigma_short / max(0.05, vol_snapshot.sigma_med)

    return IntradayFeatures(
        direction=direction,
        efficiency_ratio=er,
        same_side=same_side,
        rvol_tod=rvol_tod,
        ret_30m=ret_30m,
        rho_sigma=rho_sigma,
    )


def build_otm_vertical_candidates(
    spot: float,
    direction: Direction,
    option_chain: Sequence[OptionQuote],
    cfg: StrategyConfig,
) -> List[VerticalSpreadCandidate]:
    """Generate OTM vertical credit spread candidates satisfying Eq. (3) min width."""
    target_right = "P" if direction == Direction.YES else "C"
    by_strike = {
        q.strike: q for q in option_chain if q.right.upper() == target_right
    }

    candidates: List[VerticalSpreadCandidate] = []
    valid_widths = [
        w for w in cfg.product.candidate_widths if satisfies_min_width(w, cfg.product)
    ]

    for width in valid_widths:
        for strike, quote in sorted(by_strike.items()):
            if direction == Direction.YES:
                # Bull Put: K1 < K2 < S_t (sell K2 put, buy K1 put)
                k2 = strike
                k1 = round(k2 - width, 6)
                if k2 >= spot or k1 not in by_strike:
                    continue
                short_leg = quote
                long_leg = by_strike[k1]
            else:
                # Bear Call: S_t < K1 < K2 (sell K1 call, buy K2 call)
                k1 = strike
                k2 = round(k1 + width, 6)
                if k1 <= spot or k2 not in by_strike:
                    continue
                short_leg = quote
                long_leg = by_strike[k2]

            cand = VerticalSpreadCandidate(
                direction=direction,
                k1=k1,
                k2=k2,
                short_leg=short_leg,
                long_leg=long_leg,
            )
            if 0.0 < cand.credit_mid < cand.width:
                candidates.append(cand)

    return candidates


def passes_liquidity_gate(
    candidate: VerticalSpreadCandidate,
    v_stage: float,
    c_mid: float,
    cfg: StrategyConfig,
) -> bool:
    """Eq. (12): sp_norm <= 0.04, min(BidSz_s, AskSz_l) >= 10, V_stage > c_mid."""
    if candidate.norm_spread > cfg.signals.max_norm_spread:
        return False
    if candidate.min_top_size < cfg.signals.min_top_of_book_size:
        return False
    if v_stage <= c_mid:
        return False
    return True


def expected_log_growth(v_stage: float, c: float, f: float) -> float:
    """Eq. (13): G = V_stage * ln(1 + f * (1 - c) / c) + (1 - V_stage) * ln(1 - f)."""
    if f <= 0.0 or f >= 1.0 or c <= 0.0 or c >= 1.0:
        return 0.0
    win_mult = 1.0 + f * (1.0 - c) / c
    lose_mult = 1.0 - f
    if win_mult <= 0.0 or lose_mult <= 0.0:
        return -math.inf
    return v_stage * math.log(win_mult) + (1.0 - v_stage) * math.log(lose_mult)


def _compute_kelly_f(
    v_stage: float,
    c: float,
    cfg: StrategyConfig,
    term_structure_inverted: bool,
) -> float:
    """Eq. (14): Conservative fractional Kelly allocation f for scoring Eq. (13)."""
    if c >= 1.0:
        return 0.0
    v_eff = min(v_stage, c + cfg.sizing.e_max)
    f_star = max(0.0, (v_eff - c) / (1.0 - c))
    kappa = cfg.sizing.kelly_kappa
    if term_structure_inverted:
        kappa *= cfg.volatility.term_structure_kelly_cut
    return min(cfg.sizing.f_max, kappa * f_star)


def _is_behind_anchor(
    candidate: VerticalSpreadCandidate,
    s_open: float,
    vwap: Optional[float],
) -> bool:
    """Section 4: Prefer short strikes positioned behind S_open or VWAP."""
    anchors = [s_open]
    if vwap is not None:
        anchors.append(vwap)
    if candidate.direction == Direction.YES:
        return any(candidate.short_strike <= a for a in anchors)
    return any(candidate.short_strike >= a for a in anchors)


def _stage_fundamental_ok(
    stage: SignalStage,
    current_dt: datetime,
    features: IntradayFeatures,
    vol_snapshot: VolatilitySnapshot,
    cfg: StrategyConfig,
) -> bool:
    """Check time window and fundamental conditions for a stage (Table 1)."""
    t = current_dt.time()
    sc = cfg.signals

    if stage == SignalStage.US_TR:
        return (
            sc.tr_start <= t <= sc.tr_end
            and features.efficiency_ratio >= sc.tr_min_er
            and features.same_side >= sc.tr_min_same_side
        )

    if stage == SignalStage.US_BO:
        if not (sc.bo_start <= t <= sc.bo_end):
            return False
        sigma_day = vol_snapshot.sigma_med / math.sqrt(cfg.volatility.trading_days_per_year)
        min_ret = max(sc.bo_min_abs_ret30m, sc.bo_sigma_day_mult * sigma_day)
        sign_match = (
            (features.direction == Direction.YES and features.ret_30m > 0.0)
            or (features.direction == Direction.NO and features.ret_30m < 0.0)
        )
        return (
            features.rvol_tod >= sc.bo_min_rvol_tod
            and abs(features.ret_30m) >= min_ret
            and sign_match
            and features.efficiency_ratio >= sc.bo_min_er
            and features.same_side >= sc.bo_min_same_side
        )

    if stage == SignalStage.US_CV:
        return (
            sc.cv_start <= t <= sc.cv_end
            and not vol_snapshot.term_structure_inverted
            and features.rho_sigma <= sc.cv_max_rho_sigma
        )

    return False


def evaluate_entry_cascade(
    current_dt: datetime,
    s_open: float,
    spot: float,
    today_completed_bars: Sequence[Bar15m],
    option_chain: Sequence[OptionQuote],
    vol_snapshot: VolatilitySnapshot,
    cfg: StrategyConfig,
    vwap: Optional[float] = None,
    volume_30m: float = 0.0,
    avg_volume_30m_tod_20d: float = 1.0,
    todays_macro_events: Iterable[MacroEventType] = (),
    entries_today: int = 0,
) -> Optional[ScoredCandidate]:
    """Evaluate 3-stage cascade (US-TR -> US-BO -> US-CV) and pick argmax G(K1, K2)."""
    if entries_today >= cfg.signals.max_entries_per_day:
        return None

    macro_events = tuple(todays_macro_events)
    if is_macro_blocked(
        current_dt,
        macro_events,
        cfg.macro,
        stage=None,
        block_ex_dividend=cfg.product.block_ex_dividend,
    ):
        return None

    features = compute_intraday_features(
        s_open=s_open,
        spot=spot,
        today_completed_bars=today_completed_bars,
        vol_snapshot=vol_snapshot,
        volume_30m=volume_30m,
        avg_volume_30m_tod_20d=avg_volume_30m_tod_20d,
    )
    if features.direction is None:
        return None

    candidates = build_otm_vertical_candidates(
        spot=spot,
        direction=features.direction,
        option_chain=option_chain,
        cfg=cfg,
    )
    if not candidates:
        return None

    cascade = (SignalStage.US_TR, SignalStage.US_BO, SignalStage.US_CV)
    for stage in cascade:
        if is_macro_blocked(current_dt, macro_events, cfg.macro, stage=stage):
            continue
        if not _stage_fundamental_ok(stage, current_dt, features, vol_snapshot, cfg):
            continue

        scored = _score_candidates_for_stage(
            stage=stage,
            spot=spot,
            s_open=s_open,
            vwap=vwap,
            candidates=candidates,
            features=features,
            vol_snapshot=vol_snapshot,
            cfg=cfg,
        )
        if not scored:
            continue

        # US-TR and US-BO prefer short strikes behind S_open or VWAP when available
        if stage in (SignalStage.US_TR, SignalStage.US_BO):
            anchored = [s for s in scored if s.behind_anchor]
            pool = anchored if anchored else scored
        else:
            pool = scored

        return max(pool, key=lambda item: item.expected_log_growth)

    return None


def _score_candidates_for_stage(
    stage: SignalStage,
    spot: float,
    s_open: float,
    vwap: Optional[float],
    candidates: Sequence[VerticalSpreadCandidate],
    features: IntradayFeatures,
    vol_snapshot: VolatilitySnapshot,
    cfg: StrategyConfig,
) -> List[ScoredCandidate]:
    sc = cfg.signals
    if stage == SignalStage.US_TR:
        pbs_min, pbs_max, min_edge = sc.tr_pbs_min, sc.tr_pbs_max, sc.tr_min_edge
        sigma_eval = vol_snapshot.sigma_med
    elif stage == SignalStage.US_BO:
        pbs_min, pbs_max, min_edge = sc.bo_pbs_min, sc.bo_pbs_max, sc.bo_min_edge
        sigma_eval = vol_snapshot.sigma_med
    else:
        pbs_min, pbs_max, min_edge = sc.cv_pbs_min, sc.cv_pbs_max, sc.cv_min_edge
        sigma_eval = (
            sc.cv_short_vol_weight * vol_snapshot.sigma_short
            + sc.cv_med_vol_weight * vol_snapshot.sigma_med
        )

    results: List[ScoredCandidate] = []
    for cand in candidates:
        p_bs_mid = bs_win_prob(
            spot=spot,
            strike=cand.k_mid,
            sigma=sigma_eval,
            tau_wall=vol_snapshot.tau_wall,
            direction=cand.direction,
        )
        if not (pbs_min <= p_bs_mid <= pbs_max):
            continue

        v_true = vertical_spread_true_value(
            spot=spot,
            k1=cand.k1,
            k2=cand.k2,
            sigma=sigma_eval,
            tau_eff=vol_snapshot.tau_eff,
            direction=cand.direction,
            pricing_cfg=cfg.pricing,
        )
        if stage == SignalStage.US_TR:
            v_stage = min(sc.tr_vstage_cap, v_true + sc.tr_beta * features.efficiency_ratio)
        elif stage == SignalStage.US_BO:
            v_stage = min(sc.bo_vstage_cap, v_true + sc.bo_beta)
        else:
            v_stage = v_true

        c_mid = effective_cost(cand.credit_mid, cand.width, cfg.product, include_exit_fee=True)
        c_nat = effective_cost(
            cand.credit_natural, cand.width, cfg.product, include_exit_fee=True
        )
        if not passes_liquidity_gate(cand, v_stage, c_mid, cfg):
            continue

        edge_mid = v_stage - c_mid
        if edge_mid < min_edge:
            continue

        f_alloc = _compute_kelly_f(
            v_stage=v_stage,
            c=c_mid,
            cfg=cfg,
            term_structure_inverted=vol_snapshot.term_structure_inverted,
        )
        if f_alloc <= 0.0:
            continue

        g_val = expected_log_growth(v_stage=v_stage, c=c_mid, f=f_alloc)
        if g_val <= 0.0:
            continue

        results.append(
            ScoredCandidate(
                stage=stage,
                candidate=cand,
                p_bs_mid=p_bs_mid,
                v_true=v_true,
                v_stage=v_stage,
                c_mid=c_mid,
                c_natural=c_nat,
                edge_mid=edge_mid,
                edge_natural=v_stage - c_nat,
                kelly_fraction=f_alloc,
                expected_log_growth=g_val,
                behind_anchor=_is_behind_anchor(cand, s_open, vwap),
            )
        )

    return results
