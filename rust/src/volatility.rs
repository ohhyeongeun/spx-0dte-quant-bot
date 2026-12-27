//! Section 2: Volatility estimation, U-shaped intraday variance clock, and macro filters.

use crate::config::{MacroCalendarConfig, VolatilityConfig};
use crate::models::{Bar15m, MacroEventType, SignalStage, VolatilitySnapshot};
use chrono::{NaiveDate, NaiveDateTime, NaiveTime, Timelike};
use std::collections::{BTreeMap, HashSet};

pub const MARKET_OPEN_MINUTES: f64 = 9.0 * 60.0 + 30.0; // 09:30 ET
pub const MARKET_CLOSE_MINUTES: f64 = 16.0 * 60.0; // 16:00 ET
pub const SESSION_MINUTES: f64 = MARKET_CLOSE_MINUTES - MARKET_OPEN_MINUTES; // 390 min
pub const BAR_MINUTES: f64 = 15.0;

/// Default empirical U-shaped intraday variance weights (sum = 1.0).
pub fn default_u_shaped_weights(n_buckets: usize) -> Vec<f64> {
    let mut raw = Vec::with_capacity(n_buckets);
    for b in 0..n_buckets {
        let u = (2.0 * b as f64 / (n_buckets - 1) as f64) - 1.0;
        let weight = 1.0 + 1.8 * u.powi(4) + 0.35 * (-u).max(0.0).powi(2);
        raw.push(weight);
    }
    let total: f64 = raw.iter().sum();
    raw.into_iter().map(|w| w / total).collect()
}

fn bar_bucket_index(bar_close_time: NaiveTime, n_buckets: usize) -> Option<usize> {
    let mins = (bar_close_time.hour() * 60 + bar_close_time.minute()) as i32;
    let elapsed = mins - (MARKET_OPEN_MINUTES as i32);
    if elapsed <= 0 || elapsed > (SESSION_MINUTES as i32) {
        return None;
    }
    let bucket = ((elapsed - 1) / (BAR_MINUTES as i32)) as usize;
    if bucket < n_buckets {
        Some(bucket)
    } else {
        None
    }
}

/// Estimate 26-bucket intraday variance weights `w_b` from up to 180 trading days.
pub fn estimate_intraday_variance_weights(bars: &[Bar15m], vol_cfg: &VolatilityConfig) -> Vec<f64> {
    let n_buckets = vol_cfg.bars_per_day;
    if bars.is_empty() {
        return default_u_shaped_weights(n_buckets);
    }

    let mut by_date: BTreeMap<NaiveDate, Vec<&Bar15m>> = BTreeMap::new();
    for bar in bars {
        by_date.entry(bar.trading_date()).or_default().push(bar);
    }

    let dates: Vec<NaiveDate> = by_date.keys().copied().collect();
    let start_idx = dates
        .len()
        .saturating_sub(vol_cfg.variance_clock_lookback_days);
    let mut bucket_sq_returns: Vec<Vec<f64>> = vec![Vec::new(); n_buckets];

    for d in &dates[start_idx..] {
        let mut day_bars = by_date[d].clone();
        day_bars.sort_by_key(|b| b.timestamp);
        let mut prev_close: Option<f64> = None;
        for bar in day_bars {
            let Some(idx) = bar_bucket_index(bar.timestamp.time(), n_buckets) else {
                continue;
            };
            if let Some(pc) = prev_close {
                if pc > 0.0 && bar.close > 0.0 {
                    let r = (bar.close / pc).ln();
                    bucket_sq_returns[idx].push(r * r);
                }
            } else if bar.open > 0.0 && bar.close > 0.0 {
                let r = (bar.close / bar.open).ln();
                bucket_sq_returns[idx].push(r * r);
            }
            prev_close = Some(bar.close);
        }
    }

    if bucket_sq_returns.iter().any(|vals| vals.is_empty()) {
        return default_u_shaped_weights(n_buckets);
    }

    let means: Vec<f64> = bucket_sq_returns
        .iter()
        .map(|vals| vals.iter().sum::<f64>() / vals.len() as f64)
        .collect();
    let total: f64 = means.iter().sum();
    if total <= 0.0 {
        return default_u_shaped_weights(n_buckets);
    }
    means.into_iter().map(|m| m / total).collect()
}

/// Wall-clock remaining time to 16:00 ET in trading years (`1/252` per full day).
pub fn wall_clock_tau(current_time: NaiveTime, vol_cfg: &VolatilityConfig) -> f64 {
    let mins = current_time.hour() as f64 * 60.0
        + current_time.minute() as f64
        + current_time.second() as f64 / 60.0;
    let rem_minutes = (MARKET_CLOSE_MINUTES - mins).max(0.0);
    let rem_fraction =
        (rem_minutes / SESSION_MINUTES).max(vol_cfg.min_remaining_variance_fraction);
    rem_fraction / vol_cfg.trading_days_per_year as f64
}

/// Eq. (7): Variance-clock remaining maturity `tau_eff(t) = (1/252) * max(sum gamma_b(t) w_b, 1e-6)`.
pub fn effective_variance_tau(
    current_time: NaiveTime,
    weights: &[f64],
    vol_cfg: &VolatilityConfig,
) -> Result<f64, String> {
    if weights.len() != vol_cfg.bars_per_day {
        return Err(format!(
            "Expected {} variance weights, got {}",
            vol_cfg.bars_per_day,
            weights.len()
        ));
    }

    let now_mins = current_time.hour() as f64 * 60.0
        + current_time.minute() as f64
        + current_time.second() as f64 / 60.0;
    let mut rem_var = 0.0;
    for (b, &w_b) in weights.iter().enumerate() {
        let bucket_start = MARKET_OPEN_MINUTES + b as f64 * BAR_MINUTES;
        let bucket_end = bucket_start + BAR_MINUTES;
        let gamma_b = if now_mins <= bucket_start {
            1.0
        } else if now_mins >= bucket_end {
            0.0
        } else {
            (bucket_end - now_mins) / BAR_MINUTES
        };
        rem_var += gamma_b * w_b;
    }

    Ok(rem_var.max(vol_cfg.min_remaining_variance_fraction) / vol_cfg.trading_days_per_year as f64)
}

/// Eq. (4): 7-trading-day (182-bar) intraday EWMA volatility `sigma_med,raw`.
/// Strictly excludes overnight gaps.
pub fn estimate_ewma_medium_vol(
    bars: &[Bar15m],
    vol_cfg: &VolatilityConfig,
) -> Result<f64, String> {
    if bars.len() < 2 {
        return Err("Need at least 2 completed 15m bars for EWMA volatility.".into());
    }

    let mut sorted_bars: Vec<&Bar15m> = bars.iter().collect();
    sorted_bars.sort_by_key(|b| b.timestamp);
    let max_bars = vol_cfg.ewma_lookback_days * vol_cfg.bars_per_day;
    let start = sorted_bars.len().saturating_sub(max_bars);
    let window = &sorted_bars[start..];

    let mut intraday_returns = Vec::with_capacity(window.len());
    for pair in window.windows(2) {
        let prev_bar = pair[0];
        let curr_bar = pair[1];
        if curr_bar.trading_date() != prev_bar.trading_date() {
            continue; // Exclude overnight gap
        }
        if prev_bar.close > 0.0 && curr_bar.close > 0.0 {
            intraday_returns.push((curr_bar.close / prev_bar.close).ln());
        }
    }

    if intraday_returns.is_empty() {
        return Err("No same-day adjacent bars found for EWMA volatility.".into());
    }

    let lam = vol_cfg.ewma_lambda;
    let mut v = intraday_returns[0] * intraday_returns[0];
    for &r in &intraday_returns[1..] {
        v = lam * v + (1.0 - lam) * (r * r);
    }

    Ok((vol_cfg.bars_per_year() as f64 * v.max(vol_cfg.gk_var_floor)).sqrt())
}

/// Eq. (5): Garman-Klass short-term volatility `sigma_short,raw` over last 6 bars (90m).
pub fn estimate_garman_klass_short_vol(
    bars: &[Bar15m],
    vol_cfg: &VolatilityConfig,
) -> Result<f64, String> {
    let k = vol_cfg.gk_lookback_bars;
    if bars.len() < k {
        return Err(format!(
            "Need at least {k} completed 15m bars for Garman-Klass vol."
        ));
    }

    let mut sorted_bars: Vec<&Bar15m> = bars.iter().collect();
    sorted_bars.sort_by_key(|b| b.timestamp);
    let recent = &sorted_bars[sorted_bars.len() - k..];

    let c_factor = 2.0 * 2.0_f64.ln() - 1.0;
    let mut gk_sum = 0.0;
    for bar in recent {
        if bar.low <= 0.0 || bar.open <= 0.0 || bar.high < bar.low {
            return Err(format!("Invalid OHLC values in bar {:?}", bar));
        }
        let hl = (bar.high / bar.low).ln();
        let co = (bar.close / bar.open).ln();
        let v_gk = (0.5 * hl * hl - c_factor * co * co).max(vol_cfg.gk_var_floor);
        gk_sum += v_gk;
    }

    Ok(((vol_cfg.bars_per_year() as f64 / k as f64) * gk_sum).sqrt())
}

/// Section 2: Check `VIX1D/VIX > 1.25` or `VIX9D/VIX > 1.15`.
pub fn is_term_structure_inverted(
    vix: Option<f64>,
    vix1d: Option<f64>,
    vix9d: Option<f64>,
    vol_cfg: &VolatilityConfig,
) -> bool {
    let Some(v) = vix else {
        return false;
    };
    if v <= 0.0 {
        return false;
    }
    if let Some(v1) = vix1d {
        if (v1 / v) > vol_cfg.vix1d_vix_inversion_threshold {
            return true;
        }
    }
    if let Some(v9) = vix9d {
        if (v9 / v) > vol_cfg.vix9d_vix_inversion_threshold {
            return true;
        }
    }
    false
}

fn normalize_vol_input(val: Option<f64>) -> Option<f64> {
    val.and_then(|v| {
        if v <= 0.0 {
            None
        } else if v > 2.0 {
            Some(v / 100.0)
        } else {
            Some(v)
        }
    })
}

/// Compute full `VolatilitySnapshot` applying Eq. (4)-(7) and feed-outage fallback.
#[allow(clippy::too_many_arguments)]
pub fn build_volatility_snapshot(
    current_time: NaiveTime,
    completed_bars: &[Bar15m],
    vol_cfg: &VolatilityConfig,
    variance_weights: Option<&[f64]>,
    vix: Option<f64>,
    vix1d: Option<f64>,
    vix9d: Option<f64>,
    atm_iv_0dte: Option<f64>,
) -> Result<VolatilitySnapshot, String> {
    let norm_vix = normalize_vol_input(vix);
    let norm_vix1d = normalize_vol_input(vix1d);
    let norm_vix9d = normalize_vol_input(vix9d);
    let norm_atm_iv = normalize_vol_input(atm_iv_0dte);

    let sigma_med_raw = estimate_ewma_medium_vol(completed_bars, vol_cfg)?;
    let sigma_short_raw = estimate_garman_klass_short_vol(completed_bars, vol_cfg)?;

    let mut sigma_floor = 0.0_f64;
    if let Some(v1) = norm_vix1d {
        sigma_floor = sigma_floor.max(vol_cfg.vix1d_floor_alpha * v1);
    }
    if let Some(iv) = norm_atm_iv {
        sigma_floor = sigma_floor.max(vol_cfg.atm_iv_floor_alpha * iv);
    }

    let sigma_med = sigma_med_raw.max(sigma_floor);
    let sigma_short = sigma_short_raw.max(sigma_floor);

    let owned_default;
    let weights = match variance_weights {
        Some(w) => w,
        None => {
            owned_default = default_u_shaped_weights(vol_cfg.bars_per_day);
            &owned_default
        }
    };

    let t_wall = wall_clock_tau(current_time, vol_cfg);
    let t_eff = effective_variance_tau(current_time, weights, vol_cfg)?;
    let inverted = is_term_structure_inverted(norm_vix, norm_vix1d, norm_vix9d, vol_cfg);

    Ok(VolatilitySnapshot {
        sigma_med_raw,
        sigma_short_raw,
        sigma_floor,
        sigma_med,
        sigma_short,
        tau_wall: t_wall,
        tau_eff: t_eff,
        vix: norm_vix,
        vix1d: norm_vix1d,
        vix9d: norm_vix9d,
        atm_iv_0dte: norm_atm_iv,
        term_structure_inverted: inverted,
    })
}

/// Section 2 & Table 1: Macro & corporate calendar blackout rules (ET).
pub fn is_macro_blocked(
    current_dt: NaiveDateTime,
    todays_events: &[MacroEventType],
    macro_cfg: &MacroCalendarConfig,
    stage: Option<SignalStage>,
    block_ex_dividend: bool,
) -> bool {
    if todays_events.is_empty() {
        return false;
    }
    let events: HashSet<MacroEventType> = todays_events.iter().copied().collect();
    let t = current_dt.time();

    if events.contains(&MacroEventType::EarlyClose) {
        return true;
    }
    if block_ex_dividend && events.contains(&MacroEventType::ExDividend) {
        return true;
    }
    if events.contains(&MacroEventType::Fomc) {
        if t >= macro_cfg.fomc_block_start && t < macro_cfg.fomc_block_end {
            return true;
        }
        if stage == Some(SignalStage::UsCv) && t < macro_cfg.fomc_block_end {
            return true;
        }
    }
    if (events.contains(&MacroEventType::Cpi)
        || events.contains(&MacroEventType::Ppi)
        || events.contains(&MacroEventType::Nfp))
        && t < macro_cfg.macro_release_entry_start
    {
        return true;
    }
    false
}
