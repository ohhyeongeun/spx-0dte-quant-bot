"""Section 2: Volatility estimation, U-shaped intraday variance clock, and macro filters."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, time
from typing import Iterable, List, Optional, Sequence

from spx_0dte_bot.config import MacroCalendarConfig, VolatilityConfig
from spx_0dte_bot.models import Bar15m, MacroEventType, SignalStage, VolatilitySnapshot

MARKET_OPEN_MINUTES = 9 * 60 + 30  # 09:30 ET
MARKET_CLOSE_MINUTES = 16 * 60  # 16:00 ET
SESSION_MINUTES = MARKET_CLOSE_MINUTES - MARKET_OPEN_MINUTES  # 390 min
BAR_MINUTES = 15


def default_u_shaped_weights(n_buckets: int = 26) -> List[float]:
    """Default empirical U-shaped intraday variance weights (sum = 1.0).

    Captures elevated variance at the open (09:30-10:30 ET) and close (15:00-16:00 ET)
    with a midday trough, used as a fallback before 180-day calibration.
    """
    raw = []
    for b in range(n_buckets):
        # Normalized position u in [-1, 1] across the trading day
        u = (2.0 * b / (n_buckets - 1)) - 1.0
        # Open is slightly heavier than close in SPX intraday realized variance
        weight = 1.0 + 1.8 * (u ** 4) + 0.35 * max(0.0, -u) ** 2
        raw.append(weight)
    total = sum(raw)
    return [w / total for w in raw]


def _bar_bucket_index(bar_close_time: time, n_buckets: int = 26) -> Optional[int]:
    """Map a completed 15m bar's close timestamp (09:45..16:00 ET) to bucket 0..25."""
    mins = bar_close_time.hour * 60 + bar_close_time.minute
    elapsed = mins - MARKET_OPEN_MINUTES
    if elapsed <= 0 or elapsed > SESSION_MINUTES:
        return None
    bucket = (elapsed - 1) // BAR_MINUTES
    if 0 <= bucket < n_buckets:
        return bucket
    return None


def estimate_intraday_variance_weights(
    bars: Sequence[Bar15m],
    vol_cfg: VolatilityConfig,
) -> List[float]:
    """Estimate 26-bucket intraday variance weights w_b from up to 180 trading days.

    Excludes overnight gaps by computing squared log-returns only between adjacent
    completed bars of the same trading day (or bar open-to-close for bucket 0).
    """
    n_buckets = vol_cfg.bars_per_day
    if not bars:
        return default_u_shaped_weights(n_buckets)

    by_date: dict = defaultdict(list)
    for bar in bars:
        by_date[bar.trading_date].append(bar)

    sorted_dates = sorted(by_date.keys())[-vol_cfg.variance_clock_lookback_days :]
    bucket_sq_returns: List[List[float]] = [[] for _ in range(n_buckets)]

    for d in sorted_dates:
        day_bars = sorted(by_date[d], key=lambda b: b.timestamp)
        prev_close: Optional[float] = None
        for bar in day_bars:
            idx = _bar_bucket_index(bar.timestamp.time(), n_buckets)
            if idx is None:
                continue
            if prev_close is not None and prev_close > 0.0 and bar.close > 0.0:
                r = math.log(bar.close / prev_close)
                bucket_sq_returns[idx].append(r * r)
            elif bar.open > 0.0 and bar.close > 0.0:
                r = math.log(bar.close / bar.open)
                bucket_sq_returns[idx].append(r * r)
            prev_close = bar.close

    if any(len(vals) == 0 for vals in bucket_sq_returns):
        return default_u_shaped_weights(n_buckets)

    means = [sum(vals) / len(vals) for vals in bucket_sq_returns]
    total = sum(means)
    if total <= 0.0:
        return default_u_shaped_weights(n_buckets)
    return [m / total for m in means]


def wall_clock_tau(current_time: time, vol_cfg: VolatilityConfig) -> float:
    """Wall-clock remaining time to 16:00 ET in trading years (1/252 per full day)."""
    mins = current_time.hour * 60 + current_time.minute + current_time.second / 60.0
    rem_minutes = max(0.0, MARKET_CLOSE_MINUTES - mins)
    rem_fraction = max(rem_minutes / SESSION_MINUTES, vol_cfg.min_remaining_variance_fraction)
    return rem_fraction / vol_cfg.trading_days_per_year


def effective_variance_tau(
    current_time: time,
    weights: Sequence[float],
    vol_cfg: VolatilityConfig,
) -> float:
    """Eq. (7): Variance-clock remaining maturity tau_eff(t) = (1/252) * max(sum gamma_b(t) w_b, 1e-6)."""
    n_buckets = len(weights)
    if n_buckets != vol_cfg.bars_per_day:
        raise ValueError(f"Expected {vol_cfg.bars_per_day} variance weights, got {n_buckets}")

    now_mins = current_time.hour * 60 + current_time.minute + current_time.second / 60.0
    rem_var = 0.0
    for b, w_b in enumerate(weights):
        bucket_start = MARKET_OPEN_MINUTES + b * BAR_MINUTES
        bucket_end = bucket_start + BAR_MINUTES
        if now_mins <= bucket_start:
            gamma_b = 1.0
        elif now_mins >= bucket_end:
            gamma_b = 0.0
        else:
            gamma_b = (bucket_end - now_mins) / BAR_MINUTES
        rem_var += gamma_b * w_b

    return max(rem_var, vol_cfg.min_remaining_variance_fraction) / vol_cfg.trading_days_per_year


def estimate_ewma_medium_vol(
    bars: Sequence[Bar15m],
    vol_cfg: VolatilityConfig,
) -> float:
    """Eq. (4): 7-trading-day (182-bar) intraday EWMA volatility sigma_med,raw.

    Strictly excludes overnight gaps (only uses adjacent completed bars on the same date).
    """
    if len(bars) < 2:
        raise ValueError("Need at least 2 completed 15m bars for EWMA volatility.")

    sorted_bars = sorted(bars, key=lambda b: b.timestamp)
    max_bars = vol_cfg.ewma_lookback_days * vol_cfg.bars_per_day
    window = sorted_bars[-max_bars:]

    intraday_returns: List[float] = []
    for i in range(1, len(window)):
        prev_bar = window[i - 1]
        curr_bar = window[i]
        if curr_bar.trading_date != prev_bar.trading_date:
            continue  # Exclude overnight gap
        if prev_bar.close > 0.0 and curr_bar.close > 0.0:
            intraday_returns.append(math.log(curr_bar.close / prev_bar.close))

    if not intraday_returns:
        raise ValueError("No same-day adjacent bars found for EWMA volatility.")

    lam = vol_cfg.ewma_lambda
    v = intraday_returns[0] ** 2
    for r in intraday_returns[1:]:
        v = lam * v + (1.0 - lam) * (r * r)

    return math.sqrt(vol_cfg.bars_per_year * max(v, vol_cfg.gk_var_floor))


def estimate_garman_klass_short_vol(
    bars: Sequence[Bar15m],
    vol_cfg: VolatilityConfig,
) -> float:
    """Eq. (5): Garman-Klass short-term volatility sigma_short,raw over last 6 bars (90m)."""
    k = vol_cfg.gk_lookback_bars
    if len(bars) < k:
        raise ValueError(f"Need at least {k} completed 15m bars for Garman-Klass vol.")

    recent = sorted(bars, key=lambda b: b.timestamp)[-k:]
    c_factor = 2.0 * math.log(2.0) - 1.0
    gk_sum = 0.0
    for bar in recent:
        if bar.low <= 0.0 or bar.open <= 0.0 or bar.high < bar.low:
            raise ValueError(f"Invalid OHLC values in bar {bar}")
        hl = math.log(bar.high / bar.low)
        co = math.log(bar.close / bar.open)
        v_gk = max(0.5 * (hl * hl) - c_factor * (co * co), vol_cfg.gk_var_floor)
        gk_sum += v_gk

    return math.sqrt((vol_cfg.bars_per_year / k) * gk_sum)


def is_term_structure_inverted(
    vix: Optional[float],
    vix1d: Optional[float],
    vix9d: Optional[float],
    vol_cfg: VolatilityConfig,
) -> bool:
    """Section 2: Check VIX1D/VIX > 1.25 or VIX9D/VIX > 1.15."""
    if vix is None or vix <= 0.0:
        return False
    if vix1d is not None and (vix1d / vix) > vol_cfg.vix1d_vix_inversion_threshold:
        return True
    if vix9d is not None and (vix9d / vix) > vol_cfg.vix9d_vix_inversion_threshold:
        return True
    return False


def build_volatility_snapshot(
    current_time: time,
    completed_bars: Sequence[Bar15m],
    vol_cfg: VolatilityConfig,
    variance_weights: Optional[Sequence[float]] = None,
    vix: Optional[float] = None,
    vix1d: Optional[float] = None,
    vix9d: Optional[float] = None,
    atm_iv_0dte: Optional[float] = None,
) -> VolatilitySnapshot:
    """Compute full VolatilitySnapshot applying Eq. (4)-(7) and feed-outage fallback.

    Note: All volatility inputs (vix, vix1d, vix9d, atm_iv_0dte) are expected in
    annualized decimal form (e.g. 0.16 for 16%). If values > 2.0 are passed (index
    points like 16.0), they are automatically converted by dividing by 100.
    """
    norm_vix = _normalize_vol_input(vix)
    norm_vix1d = _normalize_vol_input(vix1d)
    norm_vix9d = _normalize_vol_input(vix9d)
    norm_atm_iv = _normalize_vol_input(atm_iv_0dte)

    sigma_med_raw = estimate_ewma_medium_vol(completed_bars, vol_cfg)
    sigma_short_raw = estimate_garman_klass_short_vol(completed_bars, vol_cfg)

    # Eq. (6): Volatility floor with fallback to realized volatility on feed outage
    floor_components: List[float] = []
    if norm_vix1d is not None:
        floor_components.append(vol_cfg.vix1d_floor_alpha * norm_vix1d)
    if norm_atm_iv is not None:
        floor_components.append(vol_cfg.atm_iv_floor_alpha * norm_atm_iv)
    sigma_floor = max(floor_components) if floor_components else 0.0

    sigma_med = max(sigma_med_raw, sigma_floor)
    sigma_short = max(sigma_short_raw, sigma_floor)

    weights = (
        list(variance_weights)
        if variance_weights is not None
        else default_u_shaped_weights(vol_cfg.bars_per_day)
    )
    t_wall = wall_clock_tau(current_time, vol_cfg)
    t_eff = effective_variance_tau(current_time, weights, vol_cfg)
    inverted = is_term_structure_inverted(norm_vix, norm_vix1d, norm_vix9d, vol_cfg)

    return VolatilitySnapshot(
        sigma_med_raw=sigma_med_raw,
        sigma_short_raw=sigma_short_raw,
        sigma_floor=sigma_floor,
        sigma_med=sigma_med,
        sigma_short=sigma_short,
        tau_wall=t_wall,
        tau_eff=t_eff,
        vix=norm_vix,
        vix1d=norm_vix1d,
        vix9d=norm_vix9d,
        atm_iv_0dte=norm_atm_iv,
        term_structure_inverted=inverted,
    )


def _normalize_vol_input(val: Optional[float]) -> Optional[float]:
    if val is None or val <= 0.0:
        return None
    return val / 100.0 if val > 2.0 else val


def is_macro_blocked(
    current_dt: datetime,
    todays_events: Iterable[MacroEventType],
    macro_cfg: MacroCalendarConfig,
    stage: Optional[SignalStage] = None,
    block_ex_dividend: bool = False,
) -> bool:
    """Section 2 & Table 1: Macro & corporate calendar blackout rules (ET).

    - EARLY_CLOSE: block all entries for the day.
    - EX_DIVIDEND: block all entries for physically settled equities/ETFs when enabled.
    - FOMC: block 10:00-14:45 ET; US-CV allowed only after 14:45 ET.
    - CPI / PPI / NFP (08:30 ET release): delay entry start until 10:30 ET.
    """
    events = set(todays_events)
    if not events:
        return False

    t = current_dt.time()
    if MacroEventType.EARLY_CLOSE in events:
        return True

    if block_ex_dividend and MacroEventType.EX_DIVIDEND in events:
        return True

    if MacroEventType.FOMC in events:
        if macro_cfg.fomc_block_start <= t < macro_cfg.fomc_block_end:
            return True
        if stage == SignalStage.US_CV and t < macro_cfg.fomc_block_end:
            return True

    if events.intersection({MacroEventType.CPI, MacroEventType.PPI, MacroEventType.NFP}):
        if t < macro_cfg.macro_release_entry_start:
            return True

    return False
