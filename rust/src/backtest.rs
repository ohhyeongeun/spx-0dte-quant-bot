//! Section 6: Validation metrics, deterministic RNG, synthetic simulator, and backtest engine.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use crate::config::{StrategyConfig, TimeOfDay};
use crate::execution::{
    close_position, compute_tp_debit_limit, evaluate_exit_decision, settle_position_at_expiry,
};
use crate::models::{
    Bar15m, DateTimeEt, Direction, OptionQuote, Position, VerticalSpreadCandidate,
};
use crate::pricing::norm_cdf;
use crate::signals::evaluate_entry_cascade;
use crate::sizing::compute_position_size;
use crate::volatility::{
    build_volatility_snapshot, default_u_shaped_weights, estimate_intraday_variance_weights,
};

/// Fast deterministic SplitMix64 PRNG with Box-Muller normal generator.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            spare_normal: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform01()
    }

    pub fn choose<T: Copy>(&mut self, items: &[T]) -> T {
        let idx = (self.next_u64() as usize) % items.len();
        items[idx]
    }

    pub fn gauss(&mut self, mean: f64, std_dev: f64) -> f64 {
        if let Some(s) = self.spare_normal.take() {
            return mean + std_dev * s;
        }
        let u1 = self.uniform01().max(1e-15);
        let u2 = self.uniform01();
        let mag = (-2.0 * u1.ln()).sqrt();
        let z0 = mag * (TAU * u2).cos();
        let z1 = mag * (TAU * u2).sin();
        self.spare_normal = Some(z1);
        mean + std_dev * z0
    }
}

pub fn brier_score(predicted_probs: &[f64], realized_outcomes: &[f64]) -> Result<f64, String> {
    if predicted_probs.is_empty() || predicted_probs.len() != realized_outcomes.len() {
        return Err("predicted_probs and realized_outcomes must have equal non-zero length.".to_string());
    }
    let sum: f64 = predicted_probs
        .iter()
        .zip(realized_outcomes.iter())
        .map(|(&p, &y)| (p - y).powi(2))
        .sum();
    Ok(sum / predicted_probs.len() as f64)
}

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

#[derive(Debug, Clone, Copy)]
pub struct RegimeStats {
    pub trades: usize,
    pub win_rate: f64,
    pub total_pnl: f64,
}

#[derive(Debug, Clone)]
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

fn bs_option_price(spot: f64, strike: f64, sigma: f64, tau: f64, right: char) -> f64 {
    if tau <= 0.0 || sigma <= 0.0 {
        return if right == 'C' {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        };
    }
    let vol_sqrt = sigma * tau.sqrt();
    let d1 = ((spot / strike).ln() + 0.5 * sigma * sigma * tau) / vol_sqrt;
    let d2 = d1 - vol_sqrt;
    let val = if right == 'C' {
        spot * norm_cdf(d1) - strike * norm_cdf(d2)
    } else {
        strike * norm_cdf(-d2) - spot * norm_cdf(-d1)
    };
    val.max(0.05)
}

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
    let mut chain = Vec::with_capacity((2 * n_strikes_each_side as usize + 1) * 2);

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
            let half_sp = 0.05_f64.max(((theo * spread_width_pct * 0.5) / 0.05).round() * 0.05);
            let bid = 0.05_f64.max(((theo - half_sp) / 0.05).round() * 0.05);
            let ask = (bid + 0.05).max(((theo + half_sp) / 0.05).round() * 0.05);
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
    let right = match direction {
        Direction::Yes => 'P',
        Direction::No => 'C',
    };
    let mut q1 = None;
    let mut q2 = None;
    for &q in chain {
        if q.right != right {
            continue;
        }
        if (q.strike - k1).abs() < 1e-6 {
            q1 = Some(q);
        } else if (q.strike - k2).abs() < 1e-6 {
            q2 = Some(q);
        }
    }
    let q1 = q1?;
    let q2 = q2?;
    let (short_leg, long_leg) = match direction {
        Direction::Yes => (q2, q1),
        Direction::No => (q1, q2),
    };
    Some(VerticalSpreadCandidate {
        direction,
        k1,
        k2,
        short_leg,
        long_leg,
    })
}

pub fn run_synthetic_demo_backtest(
    n_days: usize,
    initial_equity: f64,
    seed: u64,
    slippage_concession: f64,
    cfg: &StrategyConfig,
) -> BacktestResult {
    let mut rng = Rng::new(seed);
    let mut weights = default_u_shaped_weights(cfg.volatility.bars_per_day);
    let mut all_bars: Vec<Bar15m> = Vec::with_capacity((n_days + 10) * cfg.volatility.bars_per_day);
    let mut spot = 6000.0_f64;

    let warmup_days = 10usize;
    let total_days = warmup_days + n_days;

    let mut equity = initial_equity;
    let mut equity_curve = Vec::with_capacity(n_days + 1);
    equity_curve.push(equity);

    let mut trades: Vec<Position> = Vec::new();
    let mut pred_probs: Vec<f64> = Vec::new();
    let mut realized_wins: Vec<f64> = Vec::new();

    for sim_day in 0..total_days {
        let vix_level = rng.choose(&[0.13, 0.16, 0.19, 0.24]);
        let realized_ann_vol = vix_level * rng.uniform(0.72, 0.98);
        let vix1d_level = vix_level * rng.uniform(0.90, 1.18);
        let day_drift = rng.gauss(0.0, 0.0022);

        let s_open = spot;
        let mut today_bars: Vec<Bar15m> = Vec::with_capacity(cfg.volatility.bars_per_day);
        let mut open_position: Option<Position> = None;
        let mut entries_today = 0usize;

        for b in 0..cfg.volatility.bars_per_day {
            let bar_close_mins = 9 * 60 + 30 + (b as u32 + 1) * 15;
            let bar_time = TimeOfDay::hm(bar_close_mins / 60, bar_close_mins % 60);
            let bar_dt = DateTimeEt::new(sim_day as i32, bar_time);

            let bar_vol =
                realized_ann_vol * (weights[b] / cfg.volatility.trading_days_per_year as f64).sqrt();
            let bar_ret = day_drift / cfg.volatility.bars_per_day as f64 + rng.gauss(0.0, bar_vol);
            let o = spot;
            let c = o * bar_ret.exp();
            let wick = rng.gauss(0.0, bar_vol * 0.45).abs();
            let h = o.max(c) * wick.exp();
            let l = o.min(c) * (-wick).exp();
            let vol = 100_000.0 * rng.uniform(0.8, 1.6);

            let bar = Bar15m {
                timestamp: bar_dt,
                open: o,
                high: h,
                low: l,
                close: c,
                volume: vol,
            };
            today_bars.push(bar);
            all_bars.push(bar);
            spot = c;

            if sim_day < warmup_days {
                continue;
            }

            if b >= 2 && b < cfg.volatility.bars_per_day - 1 {
                let Ok(vol_snap) = build_volatility_snapshot(
                    bar_time,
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

                // Manage exits
                if let Some(ref mut pos) = open_position {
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
                                pred_probs.push(pos.v_stage_at_entry);
                                realized_wins.push(if pnl > 0.0 { 1.0 } else { 0.0 });
                                trades.push(open_position.take().unwrap());
                            }
                        }
                    }
                }

                // Evaluate entry
                if open_position.is_none() && entries_today == 0 {
                    let vol_30m: f64 = today_bars.iter().rev().take(2).map(|x| x.volume).sum();
                    let vol_sum: f64 = today_bars.iter().map(|x| x.volume).sum();
                    let vwap = today_bars.iter().map(|x| x.close * x.volume).sum::<f64>()
                        / vol_sum.max(1.0);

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
                            let cand = scored.candidate;
                            let fill_credit = (cand.credit_mid()
                                - slippage_concession
                                    * (cand.credit_mid() - cand.credit_natural()))
                            .max(0.05);
                            let entry_fee = sizing.contracts as f64 * 2.0 * cfg.product.fee_per_leg;
                            let tp_limit = compute_tp_debit_limit(cand.width(), cfg);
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
                                v_stage_at_entry: scored.v_stage,
                                breach_started_at: None,
                                is_open: true,
                                exit_time: None,
                                exit_reason: None,
                                exit_debit: 0.0,
                                exit_fee_total: 0.0,
                                realized_pnl: 0.0,
                            });
                            entries_today += 1;
                        }
                    }
                }
            }
        }

        // EOD cash settlement
        if let Some(mut pos) = open_position.take() {
            if pos.is_open {
                let expiry = today_bars.last().unwrap().timestamp;
                let pnl = settle_position_at_expiry(&mut pos, spot, expiry, cfg);
                equity += pnl;
                pred_probs.push(pos.v_stage_at_entry);
                realized_wins.push(if pnl > 0.0 { 1.0 } else { 0.0 });
                trades.push(pos);
            }
        }

        if sim_day >= warmup_days {
            equity_curve.push(equity);
            if sim_day % 20 == 0 {
                weights = estimate_intraday_variance_weights(&all_bars, &cfg.volatility);
            }
        }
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
        *stage_counts.entry(tr.stage.as_str().to_string()).or_insert(0) += 1;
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

    let brier = if !pred_probs.is_empty() {
        brier_score(&pred_probs, &realized_wins).ok()
    } else {
        None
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
