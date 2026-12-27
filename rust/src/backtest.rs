//! Section 6: Walk-forward validation metrics, synthetic simulator, backtest engine, and Rayon sweeps.

use crate::config::StrategyConfig;
use crate::execution::{
    close_position, compute_tp_debit_limit, evaluate_exit_decision, settle_position_at_expiry,
};
use crate::models::{Bar15m, Direction, OptionQuote, Position, VerticalSpreadCandidate};
use crate::pricing::bs_option_price;
use crate::signals::evaluate_entry_cascade;
use crate::sizing::compute_position_size;
use crate::volatility::{
    build_volatility_snapshot, default_u_shaped_weights, estimate_intraday_variance_weights,
};
use chrono::{Datelike, Duration, NaiveDate, NaiveTime, Weekday};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Section 6 Validation Metrics
// ---------------------------------------------------------------------------

/// Section 6(i): Brier Score = `mean((p_i - y_i)^2)`.
pub fn brier_score(predicted_probs: &[f64], realized_outcomes: &[f64]) -> Result<f64, String> {
    if predicted_probs.is_empty() || predicted_probs.len() != realized_outcomes.len() {
        return Err(
            "predicted_probs and realized_outcomes must have equal non-zero length.".into(),
        );
    }
    let sum: f64 = predicted_probs
        .iter()
        .zip(realized_outcomes.iter())
        .map(|(p, y)| (p - y).powi(2))
        .sum();
    Ok(sum / predicted_probs.len() as f64)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBin {
    pub bin_low: f64,
    pub bin_high: f64,
    pub count: usize,
    pub mean_predicted: f64,
    pub mean_realized: f64,
    pub calibration_error: f64,
}

/// Section 6(i): Probability calibration reliability buckets.
pub fn calibration_bins(
    predicted_probs: &[f64],
    realized_outcomes: &[f64],
    n_bins: usize,
) -> Vec<CalibrationBin> {
    if n_bins == 0 {
        return Vec::new();
    }
    let mut bins: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_bins];
    for (&p, &y) in predicted_probs.iter().zip(realized_outcomes.iter()) {
        let idx = ((p * n_bins as f64).floor() as isize).clamp(0, n_bins as isize - 1) as usize;
        bins[idx].push((p, y));
    }

    let mut report = Vec::new();
    for (i, bucket) in bins.into_iter().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let n = bucket.len() as f64;
        let avg_p = bucket.iter().map(|x| x.0).sum::<f64>() / n;
        let avg_y = bucket.iter().map(|x| x.1).sum::<f64>() / n;
        report.push(CalibrationBin {
            bin_low: i as f64 / n_bins as f64,
            bin_high: (i + 1) as f64 / n_bins as f64,
            count: bucket.len(),
            mean_predicted: avg_p,
            mean_realized: avg_y,
            calibration_error: (avg_p - avg_y).abs(),
        });
    }
    report
}

/// Compute maximum drawdown as a positive fraction (e.g. `0.20` = 20%).
pub fn max_drawdown_pct(equity_curve: &[f64]) -> f64 {
    if equity_curve.is_empty() {
        return 0.0;
    }
    let mut peak = equity_curve[0];
    let mut mdd = 0.0_f64;
    for &eq in equity_curve {
        if eq > peak {
            peak = eq;
        }
        if peak > 0.0 {
            let dd = (peak - eq) / peak;
            if dd > mdd {
                mdd = dd;
            }
        }
    }
    mdd
}

/// Section 6(iii): Classify VIX into `<15`, `15-22`, `>22` regimes.
pub fn vix_regime_label(vix_decimal: Option<f64>) -> &'static str {
    let Some(v) = vix_decimal else {
        return "UNKNOWN";
    };
    let vix_pts = if v <= 2.0 { v * 100.0 } else { v };
    if vix_pts < 15.0 {
        "VIX<15"
    } else if vix_pts <= 22.0 {
        "VIX_15-22"
    } else {
        "VIX>22"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeStats {
    pub trades: usize,
    pub win_rate: f64,
    pub total_pnl: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestResult {
    pub initial_equity: f64,
    pub final_equity: f64,
    pub total_return_pct: f64,
    pub max_drawdown_pct: f64,
    pub calmar_ratio: f64,
    pub trades: Vec<Position>,
    pub equity_curve: Vec<f64>,
    pub brier: Option<f64>,
    pub regime_summary: BTreeMap<String, RegimeStats>,
    pub stage_counts: BTreeMap<String, usize>,
    pub exit_counts: BTreeMap<String, usize>,
}

impl BacktestResult {
    pub fn win_rate(&self) -> f64 {
        if self.trades.is_empty() {
            return 0.0;
        }
        let wins = self.trades.iter().filter(|t| t.realized_pnl > 0.0).count();
        wins as f64 / self.trades.len() as f64
    }
}

// ---------------------------------------------------------------------------
// Synthetic SPX 0DTE Market Generator
// ---------------------------------------------------------------------------

fn sample_normal(rng: &mut SmallRng, mean: f64, std_dev: f64) -> f64 {
    let u1: f64 = rng.gen::<f64>().max(1e-15);
    let u2: f64 = rng.gen::<f64>();
    let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
    mean + std_dev * z0
}

/// Generate a realistic SPX 0DTE option chain with volatility skew & NBBO spreads.
#[allow(clippy::too_many_arguments)]
pub fn generate_synthetic_option_chain(
    spot: f64,
    iv_atm: f64,
    tau_wall: f64,
    strike_step: f64,
    n_strikes_each_side: i32,
    skew_put_boost: f64,
    skew_call_boost: f64,
    spread_width_pct: f64,
) -> Vec<OptionQuote> {
    let center = (spot / strike_step).round() * strike_step;
    let mut chain = Vec::with_capacity(((2 * n_strikes_each_side + 1) * 2) as usize);

    for i in -n_strikes_each_side..=n_strikes_each_side {
        let strike = center + i as f64 * strike_step;
        let moneyness = (strike - spot) / spot;
        let iv = if moneyness < 0.0 {
            iv_atm * (1.0 + skew_put_boost * moneyness.abs() * 100.0 * 0.15)
        } else {
            iv_atm * (1.0 + skew_call_boost * moneyness.abs() * 100.0 * 0.10)
        };

        for right in ['P', 'C'] {
            let theo = bs_option_price(spot, strike, iv, tau_wall, right);
            let half_sp = (((theo * spread_width_pct * 0.5) / 0.05).round() * 0.05).max(0.05);
            let bid = (((theo - half_sp) / 0.05).round() * 0.05).max(0.05);
            let ask = (((theo + half_sp) / 0.05).round() * 0.05).max(bid + 0.05);
            chain.push(OptionQuote {
                strike,
                right,
                bid,
                ask,
                bid_size: 80,
                ask_size: 80,
                iv: Some(iv),
            });
        }
    }
    chain
}

fn find_spread_in_chain(
    chain: &[OptionQuote],
    direction: Direction,
    k1: f64,
    k2: f64,
) -> Option<VerticalSpreadCandidate> {
    let right = if direction == Direction::YES { 'P' } else { 'C' };
    let mut q_k1: Option<&OptionQuote> = None;
    let mut q_k2: Option<&OptionQuote> = None;
    for q in chain {
        if q.right != right {
            continue;
        }
        if (q.strike - k1).abs() < 1e-6 {
            q_k1 = Some(q);
        } else if (q.strike - k2).abs() < 1e-6 {
            q_k2 = Some(q);
        }
    }
    let (q1, q2) = (q_k1?, q_k2?);
    let (short_leg, long_leg) = if direction == Direction::YES {
        (q2.clone(), q1.clone())
    } else {
        (q1.clone(), q2.clone())
    };
    Some(VerticalSpreadCandidate {
        direction,
        k1,
        k2,
        short_leg,
        long_leg,
    })
}

/// Run a self-contained multi-day synthetic SPX 0DTE backtest.
pub fn run_synthetic_demo_backtest(
    n_days: usize,
    initial_equity: f64,
    seed: u64,
    slippage_concession: f64,
    cfg: &StrategyConfig,
) -> BacktestResult {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut weights = default_u_shaped_weights(cfg.volatility.bars_per_day);

    let mut all_bars: Vec<Bar15m> = Vec::with_capacity((n_days + 10) * cfg.volatility.bars_per_day);
    let mut spot = 6000.0_f64;
    let mut current_date = NaiveDate::from_ymd_opt(2025, 1, 2).expect("valid date");

    let warmup_days = 10;
    let total_days = warmup_days + n_days;

    let mut equity = initial_equity;
    let mut equity_curve = Vec::with_capacity(n_days + 1);
    equity_curve.push(equity);

    let mut trades: Vec<Position> = Vec::new();
    let mut pred_probs: Vec<f64> = Vec::new();
    let mut realized_wins: Vec<f64> = Vec::new();

    const VIX_CHOICES: [f64; 4] = [0.13, 0.16, 0.19, 0.24];
    let mut simulated_days = 0;

    while simulated_days < total_days {
        if matches!(current_date.weekday(), Weekday::Sat | Weekday::Sun) {
            current_date += Duration::days(1);
            continue;
        }

        let vix_level = VIX_CHOICES[rng.gen_range(0..VIX_CHOICES.len())];
        let realized_ann_vol = vix_level * rng.gen_range(0.72..0.98);
        let vix1d_level = vix_level * rng.gen_range(0.90..1.18);
        let day_drift = sample_normal(&mut rng, 0.0, 0.0022);

        let s_open = spot;
        let mut today_bars: Vec<Bar15m> = Vec::with_capacity(cfg.volatility.bars_per_day);
        let mut open_position: Option<Position> = None;
        let mut entries_today = 0usize;

        for b in 0..cfg.volatility.bars_per_day {
            let bar_close_mins = 9 * 60 + 30 + (b + 1) * 15;
            let bar_time =
                NaiveTime::from_hms_opt((bar_close_mins / 60) as u32, (bar_close_mins % 60) as u32, 0)
                    .expect("valid time");
            let bar_dt = current_date.and_time(bar_time);

            let bar_vol =
                realized_ann_vol * (weights[b] / cfg.volatility.trading_days_per_year as f64).sqrt();
            let bar_ret = day_drift / cfg.volatility.bars_per_day as f64
                + sample_normal(&mut rng, 0.0, bar_vol);
            let o = spot;
            let c = o * bar_ret.exp();
            let wick = sample_normal(&mut rng, 0.0, bar_vol * 0.45).abs();
            let h = o.max(c) * wick.exp();
            let l = o.min(c) * (-wick).exp();
            let vol = 100_000.0 * rng.gen_range(0.8..1.6);

            let bar = Bar15m {
                timestamp: bar_dt,
                open: o,
                high: h,
                low: l,
                close: c,
                volume: vol,
            };
            today_bars.push(bar.clone());
            all_bars.push(bar);
            spot = c;

            if simulated_days < warmup_days {
                continue;
            }

            if b >= 2 && b < cfg.volatility.bars_per_day - 1 {
                let Ok(vol_snap) = build_volatility_snapshot(
                    bar_dt.time(),
                    &all_bars,
                    &cfg.volatility,
                    Some(&weights),
                    Some(vix_level),
                    Some(vix1d_level),
                    None,
                    Some(vix1d_level * 1.03),
                ) else {
                    continue;
                };

                let chain = generate_synthetic_option_chain(
                    spot,
                    vix1d_level * 1.03,
                    vol_snap.tau_wall,
                    5.0,
                    20,
                    0.25,
                    0.12,
                    0.06,
                );

                // Manage open position exits
                if let Some(pos) = open_position.as_mut() {
                    if pos.is_open {
                        if let Some(matching) =
                            find_spread_in_chain(&chain, pos.direction, pos.k1, pos.k2)
                        {
                            let sigma_rem = vol_snap.sigma_med * vol_snap.tau_eff.sqrt();
                            if let Some((reason, exit_debit)) = evaluate_exit_decision(
                                bar_dt,
                                spot,
                                pos,
                                &matching,
                                sigma_rem,
                                cfg,
                            ) {
                                let pnl = close_position(pos, bar_dt, reason, exit_debit, cfg);
                                equity += pnl;
                                let v_stage = pos.metadata.get("v_stage").copied().unwrap_or(0.5);
                                pred_probs.push(v_stage);
                                realized_wins.push(if pnl > 0.0 { 1.0 } else { 0.0 });
                                trades.push(open_position.take().unwrap());
                            }
                        }
                    }
                }

                // Evaluate new entry if flat
                if open_position.is_none() && entries_today == 0 {
                    let vol_30m: f64 = today_bars
                        .iter()
                        .rev()
                        .take(2)
                        .map(|x| x.volume)
                        .sum();
                    let total_vol: f64 = today_bars.iter().map(|x| x.volume).sum();
                    let vwap = today_bars
                        .iter()
                        .map(|x| x.close * x.volume)
                        .sum::<f64>()
                        / total_vol.max(1.0);

                    if let Some(scored) = evaluate_entry_cascade(
                        bar_dt,
                        s_open,
                        spot,
                        &today_bars,
                        &chain,
                        &vol_snap,
                        cfg,
                        Some(vwap),
                        vol_30m,
                        200_000.0,
                        &[],
                        entries_today,
                    ) {
                        let sizing = compute_position_size(
                            &scored,
                            equity,
                            equity * 2.0,
                            cfg,
                            vol_snap.term_structure_inverted,
                            None,
                        );
                        if sizing.contracts > 0 {
                            let cand = &scored.candidate;
                            let fill_credit = (cand.credit_mid()
                                - slippage_concession
                                    * (cand.credit_mid() - cand.credit_natural()))
                            .max(0.05);
                            let entry_fee = sizing.contracts as f64 * 2.0 * cfg.product.fee_per_leg;
                            let tp_limit = compute_tp_debit_limit(cand.width(), cfg);
                            let mut metadata = BTreeMap::new();
                            metadata.insert("v_stage".into(), scored.v_stage);
                            open_position = Some(Position {
                                entry_time: bar_dt,
                                stage: scored.stage,
                                direction: cand.direction,
                                k1: cand.k1,
                                k2: cand.k2,
                                contracts: sizing.contracts,
                                entry_credit: fill_credit,
                                entry_fee_total: entry_fee,
                                tp_debit_limit: tp_limit,
                                sigma_med_at_entry: vol_snap.sigma_med,
                                vix_at_entry: Some(vix_level),
                                breach_started_at: None,
                                is_open: true,
                                exit_time: None,
                                exit_reason: None,
                                exit_debit: 0.0,
                                exit_fee_total: 0.0,
                                realized_pnl: 0.0,
                                metadata,
                            });
                            entries_today += 1;
                        }
                    }
                }
            }
        }

        // 16:00 ET cash settlement if still open
        if let Some(mut pos) = open_position.take() {
            if pos.is_open {
                let expiry_time = today_bars.last().unwrap().timestamp;
                if let Ok(pnl) = settle_position_at_expiry(&mut pos, spot, expiry_time, cfg) {
                    equity += pnl;
                    let v_stage = pos.metadata.get("v_stage").copied().unwrap_or(0.5);
                    pred_probs.push(v_stage);
                    realized_wins.push(if pnl > 0.0 { 1.0 } else { 0.0 });
                    trades.push(pos);
                }
            }
        }

        if simulated_days >= warmup_days {
            equity_curve.push(equity);
        }

        if simulated_days >= warmup_days && simulated_days % 20 == 0 {
            weights = estimate_intraday_variance_weights(&all_bars, &cfg.volatility);
        }

        simulated_days += 1;
        current_date += Duration::days(1);
    }

    let total_ret = (equity - initial_equity) / initial_equity;
    let mdd = max_drawdown_pct(&equity_curve);
    let ann_ret = if equity > 0.0 {
        (equity / initial_equity).powf(252.0 / n_days.max(1) as f64) - 1.0
    } else {
        -1.0
    };
    let calmar = if mdd > 1e-9 {
        ann_ret / mdd
    } else {
        f64::INFINITY
    };

    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut exit_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut regime_pnls: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    for tr in &trades {
        *stage_counts
            .entry(tr.stage.as_str().to_string())
            .or_insert(0) += 1;
        let reason_key = tr
            .exit_reason
            .map(|r| r.as_str())
            .unwrap_or("UNKNOWN")
            .to_string();
        *exit_counts.entry(reason_key).or_insert(0) += 1;
        let reg = vix_regime_label(tr.vix_at_entry).to_string();
        regime_pnls.entry(reg).or_default().push(tr.realized_pnl);
    }

    let mut regime_summary = BTreeMap::new();
    for (reg, pnls) in regime_pnls {
        let wins = pnls.iter().filter(|&&p| p > 0.0).count();
        let total_pnl: f64 = pnls.iter().sum();
        regime_summary.insert(
            reg,
            RegimeStats {
                trades: pnls.len(),
                win_rate: wins as f64 / pnls.len() as f64,
                total_pnl,
            },
        );
    }

    let brier = if pred_probs.is_empty() {
        None
    } else {
        brier_score(&pred_probs, &realized_wins).ok()
    };

    BacktestResult {
        initial_equity,
        final_equity: equity,
        total_return_pct: total_ret * 100.0,
        max_drawdown_pct: mdd * 100.0,
        calmar_ratio: calmar,
        trades,
        equity_curve,
        brier,
        regime_summary,
        stage_counts,
        exit_counts,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedSweepSummary {
    pub seeds: usize,
    pub base_seed: u64,
    pub mean_return_pct: f64,
    pub median_return_pct: f64,
    pub mean_max_drawdown_pct: f64,
    pub mean_win_rate_pct: f64,
    pub total_trades: usize,
}

/// Run a multi-seed synthetic backtest sweep in parallel using `rayon`.
pub fn run_parallel_seed_sweep(
    n_days: usize,
    initial_equity: f64,
    base_seed: u64,
    num_seeds: usize,
    slippage_concession: f64,
    cfg: &StrategyConfig,
) -> SeedSweepSummary {
    let n = num_seeds.max(1);
    let results: Vec<BacktestResult> = (0..n)
        .into_par_iter()
        .map(|i| {
            run_synthetic_demo_backtest(
                n_days,
                initial_equity,
                base_seed + i as u64,
                slippage_concession,
                cfg,
            )
        })
        .collect();

    let mut returns: Vec<f64> = results.iter().map(|r| r.total_return_pct).collect();
    returns.sort_by(|a, b| a.total_cmp(b));
    let median_return_pct = if returns.len() % 2 == 1 {
        returns[returns.len() / 2]
    } else {
        0.5 * (returns[returns.len() / 2 - 1] + returns[returns.len() / 2])
    };

    let mean_return_pct = returns.iter().sum::<f64>() / n as f64;
    let mean_max_drawdown_pct =
        results.iter().map(|r| r.max_drawdown_pct).sum::<f64>() / n as f64;
    let mean_win_rate_pct =
        results.iter().map(|r| r.win_rate() * 100.0).sum::<f64>() / n as f64;
    let total_trades = results.iter().map(|r| r.trades.len()).sum();

    SeedSweepSummary {
        seeds: n,
        base_seed,
        mean_return_pct,
        median_return_pct,
        mean_max_drawdown_pct,
        mean_win_rate_pct,
        total_trades,
    }
}
