//! Section 4: Entry signal cascade (US-TR -> US-BO -> US-CV) and strike selection.

use crate::config::StrategyConfig;
use crate::models::{
    Bar15m, Direction, MacroEventType, OptionQuote, ScoredCandidate, SignalStage,
    VerticalSpreadCandidate, VolatilitySnapshot,
};
use crate::pricing::{
    bs_win_prob, effective_cost, satisfies_min_width, vertical_spread_true_value,
};
use crate::volatility::is_macro_blocked;
use chrono::NaiveDateTime;
use std::collections::BTreeMap;

/// Eq. (11): Intraday path and regime features at current timestamp `t`.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayFeatures {
    pub direction: Option<Direction>,
    pub efficiency_ratio: f64,
    pub same_side: f64,
    pub rvol_tod: f64,
    pub ret_30m: f64,
    pub rho_sigma: f64,
}

/// Eq. (11): Compute `ER`, `same_side`, `RVOL_TOD`, `ret_30m`, and `rho_sigma`.
pub fn compute_intraday_features(
    s_open: f64,
    spot: f64,
    today_completed_bars: &[Bar15m],
    vol_snapshot: &VolatilitySnapshot,
    volume_30m: f64,
    avg_volume_30m_tod_20d: f64,
) -> IntradayFeatures {
    let (direction, curr_sign) = if spot > s_open {
        (Some(Direction::YES), 1_i32)
    } else if spot < s_open {
        (Some(Direction::NO), -1_i32)
    } else {
        (None, 0_i32)
    };

    let mut sorted_bars: Vec<&Bar15m> = today_completed_bars.iter().collect();
    sorted_bars.sort_by_key(|b| b.timestamp);
    let closes: Vec<f64> = sorted_bars.iter().map(|b| b.close).collect();

    let mut path = Vec::with_capacity(closes.len() + 2);
    path.push(s_open);
    path.extend_from_slice(&closes);
    path.push(spot);

    let total_variation: f64 = path.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let er = if total_variation > 0.0 {
        (spot - s_open).abs() / total_variation
    } else {
        0.0
    };

    let same_side = if !closes.is_empty() && curr_sign != 0 {
        let same_count = closes
            .iter()
            .filter(|&&c| {
                let s = if c > s_open {
                    1
                } else if c < s_open {
                    -1
                } else {
                    0
                };
                s == curr_sign
            })
            .count();
        same_count as f64 / closes.len() as f64
    } else {
        0.0
    };

    let rvol_tod = if avg_volume_30m_tod_20d > 0.0 {
        volume_30m / avg_volume_30m_tod_20d
    } else {
        0.0
    };

    let ret_30m = if closes.len() >= 2 && closes[closes.len() - 2] > 0.0 {
        let prev = closes[closes.len() - 2];
        (spot - prev) / prev
    } else if s_open > 0.0 {
        (spot - s_open) / s_open
    } else {
        0.0
    };

    let rho_sigma = vol_snapshot.sigma_short / vol_snapshot.sigma_med.max(0.05);

    IntradayFeatures {
        direction,
        efficiency_ratio: er,
        same_side,
        rvol_tod,
        ret_30m,
        rho_sigma,
    }
}

fn strike_key(strike: f64) -> i64 {
    (strike * 1_000_000.0).round() as i64
}

/// Generate OTM vertical credit spread candidates satisfying Eq. (3) min width.
pub fn build_otm_vertical_candidates(
    spot: f64,
    direction: Direction,
    option_chain: &[OptionQuote],
    cfg: &StrategyConfig,
) -> Vec<VerticalSpreadCandidate> {
    let target_right = if direction == Direction::YES { 'P' } else { 'C' };
    let mut by_strike: BTreeMap<i64, &OptionQuote> = BTreeMap::new();
    for q in option_chain {
        if q.right.to_ascii_uppercase() == target_right {
            by_strike.insert(strike_key(q.strike), q);
        }
    }

    let valid_widths: Vec<f64> = cfg
        .product
        .candidate_widths
        .iter()
        .copied()
        .filter(|&w| satisfies_min_width(w, &cfg.product))
        .collect();

    let mut candidates = Vec::new();
    for width in valid_widths {
        for &quote in by_strike.values() {
            let (k1, k2, short_leg, long_leg) = if direction == Direction::YES {
                // Bull Put: K1 < K2 < S_t (sell K2 put, buy K1 put)
                let k2 = quote.strike;
                let k1 = ((k2 - width) * 1_000_000.0).round() / 1_000_000.0;
                if k2 >= spot {
                    continue;
                }
                let Some(&long_q) = by_strike.get(&strike_key(k1)) else {
                    continue;
                };
                (k1, k2, quote, long_q)
            } else {
                // Bear Call: S_t < K1 < K2 (sell K1 call, buy K2 call)
                let k1 = quote.strike;
                let k2 = ((k1 + width) * 1_000_000.0).round() / 1_000_000.0;
                if k1 <= spot {
                    continue;
                }
                let Some(&long_q) = by_strike.get(&strike_key(k2)) else {
                    continue;
                };
                (k1, k2, quote, long_q)
            };

            let cand = VerticalSpreadCandidate {
                direction,
                k1,
                k2,
                short_leg: short_leg.clone(),
                long_leg: long_leg.clone(),
            };
            let cm = cand.credit_mid();
            if cm > 0.0 && cm < cand.width() {
                candidates.push(cand);
            }
        }
    }

    candidates
}

/// Eq. (12): `sp_norm <= 0.04`, `min(BidSz_s, AskSz_l) >= 10`, `V_stage > c_mid`.
pub fn passes_liquidity_gate(
    candidate: &VerticalSpreadCandidate,
    v_stage: f64,
    c_mid: f64,
    cfg: &StrategyConfig,
) -> bool {
    candidate.norm_spread() <= cfg.signals.max_norm_spread
        && candidate.min_top_size() >= cfg.signals.min_top_of_book_size
        && v_stage > c_mid
}

/// Eq. (13): `G = V_stage * ln(1 + f * (1 - c) / c) + (1 - V_stage) * ln(1 - f)`.
pub fn expected_log_growth(v_stage: f64, c: f64, f: f64) -> f64 {
    if f <= 0.0 || f >= 1.0 || c <= 0.0 || c >= 1.0 {
        return 0.0;
    }
    let win_mult = 1.0 + f * (1.0 - c) / c;
    let lose_mult = 1.0 - f;
    if win_mult <= 0.0 || lose_mult <= 0.0 {
        return f64::NEG_INFINITY;
    }
    v_stage * win_mult.ln() + (1.0 - v_stage) * lose_mult.ln()
}

fn compute_kelly_f(
    v_stage: f64,
    c: f64,
    cfg: &StrategyConfig,
    term_structure_inverted: bool,
) -> f64 {
    if c >= 1.0 {
        return 0.0;
    }
    let v_eff = v_stage.min(c + cfg.sizing.e_max);
    let f_star = ((v_eff - c) / (1.0 - c)).max(0.0);
    let mut kappa = cfg.sizing.kelly_kappa;
    if term_structure_inverted {
        kappa *= cfg.volatility.term_structure_kelly_cut;
    }
    (kappa * f_star).min(cfg.sizing.f_max)
}

fn is_behind_anchor(
    candidate: &VerticalSpreadCandidate,
    s_open: f64,
    vwap: Option<f64>,
) -> bool {
    let mut anchors = vec![s_open];
    if let Some(v) = vwap {
        anchors.push(v);
    }
    if candidate.direction == Direction::YES {
        anchors.iter().any(|&a| candidate.short_strike() <= a)
    } else {
        anchors.iter().any(|&a| candidate.short_strike() >= a)
    }
}

fn stage_fundamental_ok(
    stage: SignalStage,
    current_dt: NaiveDateTime,
    features: &IntradayFeatures,
    vol_snapshot: &VolatilitySnapshot,
    cfg: &StrategyConfig,
) -> bool {
    let t = current_dt.time();
    let sc = &cfg.signals;

    match stage {
        SignalStage::UsTr => {
            t >= sc.tr_start
                && t <= sc.tr_end
                && features.efficiency_ratio >= sc.tr_min_er
                && features.same_side >= sc.tr_min_same_side
        }
        SignalStage::UsBo => {
            if !(t >= sc.bo_start && t <= sc.bo_end) {
                return false;
            }
            let sigma_day =
                vol_snapshot.sigma_med / (cfg.volatility.trading_days_per_year as f64).sqrt();
            let min_ret = sc.bo_min_abs_ret30m.max(sc.bo_sigma_day_mult * sigma_day);
            let sign_match = (features.direction == Some(Direction::YES) && features.ret_30m > 0.0)
                || (features.direction == Some(Direction::NO) && features.ret_30m < 0.0);
            features.rvol_tod >= sc.bo_min_rvol_tod
                && features.ret_30m.abs() >= min_ret
                && sign_match
                && features.efficiency_ratio >= sc.bo_min_er
                && features.same_side >= sc.bo_min_same_side
        }
        SignalStage::UsCv => {
            t >= sc.cv_start
                && t <= sc.cv_end
                && !vol_snapshot.term_structure_inverted
                && features.rho_sigma <= sc.cv_max_rho_sigma
        }
    }
}

/// Evaluate 3-stage cascade (`US-TR -> US-BO -> US-CV`) and pick `argmax G(K1, K2)`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_entry_cascade(
    current_dt: NaiveDateTime,
    s_open: f64,
    spot: f64,
    today_completed_bars: &[Bar15m],
    option_chain: &[OptionQuote],
    vol_snapshot: &VolatilitySnapshot,
    cfg: &StrategyConfig,
    vwap: Option<f64>,
    volume_30m: f64,
    avg_volume_30m_tod_20d: f64,
    todays_macro_events: &[MacroEventType],
    entries_today: usize,
) -> Option<ScoredCandidate> {
    if entries_today >= cfg.signals.max_entries_per_day {
        return None;
    }

    if is_macro_blocked(
        current_dt,
        todays_macro_events,
        &cfg.macro_cal,
        None,
        cfg.product.block_ex_dividend,
    ) {
        return None;
    }

    let features = compute_intraday_features(
        s_open,
        spot,
        today_completed_bars,
        vol_snapshot,
        volume_30m,
        avg_volume_30m_tod_20d,
    );
    let direction = features.direction?;

    let candidates = build_otm_vertical_candidates(spot, direction, option_chain, cfg);
    if candidates.is_empty() {
        return None;
    }

    for stage in [SignalStage::UsTr, SignalStage::UsBo, SignalStage::UsCv] {
        if is_macro_blocked(
            current_dt,
            todays_macro_events,
            &cfg.macro_cal,
            Some(stage),
            false,
        ) {
            continue;
        }
        if !stage_fundamental_ok(stage, current_dt, &features, vol_snapshot, cfg) {
            continue;
        }

        let scored = score_candidates_for_stage(
            stage,
            spot,
            s_open,
            vwap,
            &candidates,
            &features,
            vol_snapshot,
            cfg,
        );
        if scored.is_empty() {
            continue;
        }

        let pool: Vec<ScoredCandidate> =
            if matches!(stage, SignalStage::UsTr | SignalStage::UsBo) {
                let anchored: Vec<ScoredCandidate> =
                    scored.iter().filter(|s| s.behind_anchor).cloned().collect();
                if anchored.is_empty() {
                    scored
                } else {
                    anchored
                }
            } else {
                scored
            };

        return pool.into_iter().max_by(|a, b| {
            a.expected_log_growth
                .total_cmp(&b.expected_log_growth)
        });
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn score_candidates_for_stage(
    stage: SignalStage,
    spot: f64,
    s_open: f64,
    vwap: Option<f64>,
    candidates: &[VerticalSpreadCandidate],
    features: &IntradayFeatures,
    vol_snapshot: &VolatilitySnapshot,
    cfg: &StrategyConfig,
) -> Vec<ScoredCandidate> {
    let sc = &cfg.signals;
    let (pbs_min, pbs_max, min_edge, sigma_eval) = match stage {
        SignalStage::UsTr => (sc.tr_pbs_min, sc.tr_pbs_max, sc.tr_min_edge, vol_snapshot.sigma_med),
        SignalStage::UsBo => (sc.bo_pbs_min, sc.bo_pbs_max, sc.bo_min_edge, vol_snapshot.sigma_med),
        SignalStage::UsCv => (
            sc.cv_pbs_min,
            sc.cv_pbs_max,
            sc.cv_min_edge,
            sc.cv_short_vol_weight * vol_snapshot.sigma_short
                + sc.cv_med_vol_weight * vol_snapshot.sigma_med,
        ),
    };

    let mut results = Vec::new();
    for cand in candidates {
        let Ok(p_bs_mid) = bs_win_prob(
            spot,
            cand.k_mid(),
            sigma_eval,
            vol_snapshot.tau_wall,
            cand.direction,
        ) else {
            continue;
        };
        if !(pbs_min..=pbs_max).contains(&p_bs_mid) {
            continue;
        }

        let Ok(v_true) = vertical_spread_true_value(
            spot,
            cand.k1,
            cand.k2,
            sigma_eval,
            vol_snapshot.tau_eff,
            cand.direction,
            &cfg.pricing,
        ) else {
            continue;
        };

        let v_stage = match stage {
            SignalStage::UsTr => (v_true + sc.tr_beta * features.efficiency_ratio).min(sc.tr_vstage_cap),
            SignalStage::UsBo => (v_true + sc.bo_beta).min(sc.bo_vstage_cap),
            SignalStage::UsCv => v_true,
        };

        let Ok(c_mid) = effective_cost(cand.credit_mid(), cand.width(), &cfg.product, true) else {
            continue;
        };
        let Ok(c_nat) = effective_cost(cand.credit_natural(), cand.width(), &cfg.product, true)
        else {
            continue;
        };
        if !passes_liquidity_gate(cand, v_stage, c_mid, cfg) {
            continue;
        }

        let edge_mid = v_stage - c_mid;
        if edge_mid < min_edge {
            continue;
        }

        let f_alloc = compute_kelly_f(v_stage, c_mid, cfg, vol_snapshot.term_structure_inverted);
        if f_alloc <= 0.0 {
            continue;
        }

        let g_val = expected_log_growth(v_stage, c_mid, f_alloc);
        if g_val <= 0.0 {
            continue;
        }

        results.push(ScoredCandidate {
            stage,
            candidate: cand.clone(),
            p_bs_mid,
            v_true,
            v_stage,
            c_mid,
            c_natural: c_nat,
            edge_mid,
            edge_natural: v_stage - c_nat,
            kelly_fraction: f_alloc,
            expected_log_growth: g_val,
            behind_anchor: is_behind_anchor(cand, s_open, vwap),
        });
    }

    results
}
