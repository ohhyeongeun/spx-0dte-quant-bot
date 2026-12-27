//! Section 2: Volatility estimation, U-shaped intraday variance clock, and macro filters.

use std::collections::BTreeMap;

use crate::config::{MacroCalendarConfig, TimeOfDay, VolatilityConfig};
use crate::models::{Bar15m, DateTimeEt, MacroEventType, SignalStage, VolatilitySnapshot};

pub const MARKET_OPEN_MINUTES: f64 = 9.0 * 60.0 + 30.0; // 09:30 ET
pub const MARKET_CLOSE_MINUTES: f64 = 16.0 * 60.0; // 16:00 ET
pub const SESSION_MINUTES: f64 = MARKET_CLOSE_MINUTES - MARKET_OPEN_MINUTES; // 390 min
pub const BAR_MINUTES: f64 = 15.0;

pub fn default_u_shaped_weights(n_buckets: usize) -> Vec<f64> {
    let mut raw = Vec::with_capacity(n_buckets);
    let denom = (n_buckets.saturating_sub(1)).max(1) as f64;
    for b in 0..n_buckets {
        let u = (2.0 * b as f64 / denom) - 1.0;
        let weight = 1.0 + 1.8 * u.powi(4) + 0.35 * (-u).max(0.0).powi(2);
        raw.push(weight);
    }
    let total: f64 = raw.iter().sum();
    raw.into_iter().map(|w| w / total).collect()
}

fn bar_bucket_index(bar_close_time: TimeOfDay, n_buckets: usize) -> Option<usize> {
    let mins = (bar_close_time.0 / 60) as i32;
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

pub fn estimate_intraday_variance_weights(
    bars: &[Bar15m],
    vol_cfg: &VolatilityConfig,
) -> Vec<f64> {
    let n_buckets = vol_cfg.bars_per_day;
    if bars.is_empty() {
        return default_u_shaped_weights(n_buckets);
    }

    let mut by_date: BTreeMap<i32, Vec<Bar15m>> = BTreeMap::new();
    for &b in bars {
        by_date.entry(b.trading_date()).or_default().push(b);
    }

    let dates: Vec<i32> = by_date.keys().copied().collect();
    let start_idx = dates
        .len()
        .saturating_sub(vol_cfg.variance_clock_lookback_days);
    let mut bucket_sq: Vec<Vec<f64>> = vec![Vec::new(); n_buckets];

    for d in &dates[start_idx..] {
        let mut day_bars = by_date[d].clone();
        day_bars.sort_by_key(|b| b.timestamp);
        let mut prev_close: Option<f64> = None;
        for bar in day_bars {
            let Some(idx) = bar_bucket_index(bar.timestamp.time, n_buckets) else {
                continue;
            };
            if let Some(pc) = prev_close {
                if pc > 0.0 && bar.close > 0.0 {
                    let r = (bar.close / pc).ln();
                    bucket_sq[idx].push(r * r);
                }
            } else if bar.open > 0.0 && bar.close > 0.0 {
                let r = (bar.close / bar.open).ln();
                bucket_sq[idx].push(r * r);
            }
            prev_close = Some(bar.close);
        }
    }

    if bucket_sq.iter().any(|v| v.is_empty()) {
        return default_u_shaped_weights(n_buckets);
    }

    let means: Vec<f64> = bucket_sq
        .iter()
        .map(|vals| vals.iter().sum::<f64>() / vals.len() as f64)
        .collect();
    let total: f64 = means.iter().sum();
    if total <= 0.0 {
        return default_u_shaped_weights(n_buckets);
    }
    means.into_iter().map(|m| m / total).collect()
}

pub fn wall_clock_tau(current_time: TimeOfDay, vol_cfg: &VolatilityConfig) -> f64 {
    let mins = current_time.minutes_f64();
    let rem_minutes = (MARKET_CLOSE_MINUTES - mins).max(0.0);
    let rem_fraction = (rem_minutes / SESSION_MINUTES).max(vol_cfg.min_remaining_variance_fraction);
    rem_fraction / vol_cfg.trading_days_per_year as f64
}

pub fn effective_variance_tau(
    current_time: TimeOfDay,
    weights: &[f64],
    vol_cfg: &VolatilityConfig,
) -> f64 {
    assert_eq!(weights.len(), vol_cfg.bars_per_day);
    let now_mins = current_time.minutes_f64();
    let mut rem_var = 0.0;
    for (b, &w_b) in weights.iter().enumerate() {
        let bucket_start = MARKET_OPEN_MINUTES + (b as f64) * BAR_MINUTES;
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
    rem_var.max(vol_cfg.min_remaining_variance_fraction) / vol_cfg.trading_days_per_year as f64
}

pub fn estimate_ewma_medium_vol(
    bars: &[Bar15m],
    vol_cfg: &VolatilityConfig,
) -> Result<f64, String> {
    if bars.len() < 2 {
        return Err("Need at least 2 completed 15m bars for EWMA volatility.".to_string());
    }
    let mut sorted = bars.to_vec();
    sorted.sort_by_key(|b| b.timestamp);
    let max_bars = vol_cfg.ewma_lookback_days * vol_cfg.bars_per_day;
    let start = sorted.len().saturating_sub(max_bars);
    let window = &sorted[start..];

    let mut intraday_returns = Vec::with_capacity(window.len());
    for i in 1..window.len() {
        let prev_bar = window[i - 1];
        let curr_bar = window[i];
        if curr_bar.trading_date() != prev_bar.trading_date() {
            continue;
        }
        if prev_bar.close > 0.0 && curr_bar.close > 0.0 {
            intraday_returns.push((curr_bar.close / prev_bar.close).ln());
        }
    }

    if intraday_returns.is_empty() {
        return Err("No same-day adjacent bars found for EWMA volatility.".to_string());
    }

    let lam = vol_cfg.ewma_lambda;
    let mut v = intraday_returns[0] * intraday_returns[0];
    for &r in &intraday_returns[1..] {
        v = lam * v + (1.0 - lam) * (r * r);
    }

    Ok((vol_cfg.bars_per_year() as f64 * v.max(vol_cfg.gk_var_floor)).sqrt())
}

pub fn estimate_garman_klass_short_vol(
    bars: &[Bar15m],
    vol_cfg: &VolatilityConfig,
) -> Result<f64, String> {
    let k = vol_cfg.gk_lookback_bars;
    if bars.len() < k {
        return Err(format!(
            "Need at least {} completed 15m bars for Garman-Klass vol.",
            k
        ));
    }
    let mut sorted = bars.to_vec();
    sorted.sort_by_key(|b| b.timestamp);
    let recent = &sorted[sorted.len() - k..];

    let c_factor = 2.0 * 2.0_f64.ln() - 1.0;
    let mut gk_sum = 0.0;
    for bar in recent {
        if bar.low <= 0.0 || bar.open <= 0.0 || bar.high < bar.low {
            return Err("Invalid OHLC values in bar".to_string());
        }
        let hl = (bar.high / bar.low).ln();
        let co = (bar.close / bar.open).ln();
        let v_gk = (0.5 * hl * hl - c_factor * co * co).max(vol_cfg.gk_var_floor);
        gk_sum += v_gk;
    }

    Ok(((vol_cfg.bars_per_year() as f64 / k as f64) * gk_sum).sqrt())
}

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
    let v = val?;
    if v <= 0.0 {
        return None;
    }
    Some(if v > 2.0 { v / 100.0 } else { v })
}

#[allow(clippy::too_many_arguments)]
pub fn build_volatility_snapshot(
    current_time: TimeOfDay,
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
    if let Some(atm) = norm_atm_iv {
        sigma_floor = sigma_floor.max(vol_cfg.atm_iv_floor_alpha * atm);
    }

    let sigma_med = sigma_med_raw.max(sigma_floor);
    let sigma_short = sigma_short_raw.max(sigma_floor);

    let default_w;
    let weights = match variance_weights {
        Some(w) => w,
        None => {
            default_w = default_u_shaped_weights(vol_cfg.bars_per_day);
            &default_w
        }
    };
    let t_wall = wall_clock_tau(current_time, vol_cfg);
    let t_eff = effective_variance_tau(current_time, weights, vol_cfg);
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

pub fn is_macro_blocked(
    current_dt: DateTimeEt,
    todays_events: &[MacroEventType],
    macro_cfg: &MacroCalendarConfig,
    stage: Option<SignalStage>,
    block_ex_dividend: bool,
) -> bool {
    if todays_events.is_empty() {
        return false;
    }
    let t = current_dt.time;
    if todays_events.contains(&MacroEventType::EarlyClose) {
        return true;
    }
    if block_ex_dividend && todays_events.contains(&MacroEventType::ExDividend) {
        return true;
    }
    if todays_events.contains(&MacroEventType::Fomc) {
        if t >= macro_cfg.fomc_block_start && t < macro_cfg.fomc_block_end {
            return true;
        }
        if stage == Some(SignalStage::UsCv) && t < macro_cfg.fomc_block_end {
            return true;
        }
    }
    if todays_events.iter().any(|e| {
        matches!(
            e,
            MacroEventType::Cpi | MacroEventType::Ppi | MacroEventType::Nfp
        )
    }) && t < macro_cfg.macro_release_entry_start
    {
        return true;
    }
    false
}
