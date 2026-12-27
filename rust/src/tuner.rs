//! Walk-forward parameter tuning using Calmar (CAGR/MDD) or Sharpe (CAGR/Vol) objective.
//! Uses `rayon` to evaluate parameter grid combinations in parallel across all CPU cores.

use crate::backtest::{run_synthetic_demo_backtest, BacktestResult};
use crate::config::StrategyConfig;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ObjectiveName {
    Calmar,
    Sharpe,
}

impl ObjectiveName {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Calmar => "calmar",
            Self::Sharpe => "sharpe",
        }
    }
}

impl FromStr for ObjectiveName {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "calmar" => Ok(Self::Calmar),
            "sharpe" => Ok(Self::Sharpe),
            other => Err(format!(
                "Invalid objective '{other}'. Expected 'calmar' or 'sharpe'."
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuningTrial {
    pub params: BTreeMap<String, f64>,
    pub objective: ObjectiveName,
    pub score: f64,
    pub cagr: f64,
    pub mdd: f64,
    pub annualized_vol: f64,
    pub trades: usize,
    pub win_rate: f64,
}

/// Compute `(cagr, mdd, ann_vol, calmar, sharpe)` from a `BacktestResult`.
pub fn compute_objective_metrics(
    result: &BacktestResult,
    n_days: usize,
    trading_days_per_year: u32,
) -> (f64, f64, f64, f64, f64) {
    if result.initial_equity <= 0.0 || result.final_equity <= 0.0 || n_days == 0 {
        return (-1.0, 1.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY);
    }

    let tdy = trading_days_per_year as f64;
    let cagr = (result.final_equity / result.initial_equity).powf(tdy / n_days as f64) - 1.0;
    let mdd = result.max_drawdown_pct / 100.0;

    let eq = &result.equity_curve;
    let mut daily_rets = Vec::with_capacity(eq.len());
    for pair in eq.windows(2) {
        if pair[0] > 0.0 {
            daily_rets.push((pair[1] - pair[0]) / pair[0]);
        }
    }

    let ann_vol = if daily_rets.len() >= 2 {
        let mean_r = daily_rets.iter().sum::<f64>() / daily_rets.len() as f64;
        let var_r = daily_rets
            .iter()
            .map(|r| (r - mean_r).powi(2))
            .sum::<f64>()
            / (daily_rets.len() - 1) as f64;
        (var_r * tdy).sqrt()
    } else {
        0.0
    };

    let calmar = if mdd > 1e-9 {
        cagr / mdd
    } else if cagr > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let sharpe = if ann_vol > 1e-9 {
        cagr / ann_vol
    } else if cagr > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    (cagr, mdd, ann_vol, calmar, sharpe)
}

/// Grid-search Table 1 starred (`*`) parameters in parallel using `rayon`, ranked by Calmar or Sharpe.
#[allow(clippy::too_many_arguments)]
pub fn tune_table1_parameters(
    base_cfg: &StrategyConfig,
    objective: ObjectiveName,
    n_days: usize,
    initial_equity: f64,
    seed: u64,
    tr_min_edges: &[f64],
    bo_min_edges: &[f64],
    cv_min_edges: &[f64],
    tr_betas: &[f64],
    min_trades: usize,
) -> Vec<TuningTrial> {
    let mut combos = Vec::new();
    for &tr_edge in tr_min_edges {
        for &bo_edge in bo_min_edges {
            for &cv_edge in cv_min_edges {
                for &tr_beta in tr_betas {
                    combos.push((tr_edge, bo_edge, cv_edge, tr_beta));
                }
            }
        }
    }

    let mut trials: Vec<TuningTrial> = combos
        .into_par_iter()
        .map(|(tr_edge, bo_edge, cv_edge, tr_beta)| {
            let mut cand_cfg = base_cfg.clone();
            cand_cfg.signals.tr_min_edge = tr_edge;
            cand_cfg.signals.bo_min_edge = bo_edge;
            cand_cfg.signals.cv_min_edge = cv_edge;
            cand_cfg.signals.tr_beta = tr_beta;

            let res = run_synthetic_demo_backtest(n_days, initial_equity, seed, 0.35, &cand_cfg);
            let (cagr, mdd, ann_vol, calmar, sharpe) = compute_objective_metrics(
                &res,
                n_days,
                base_cfg.volatility.trading_days_per_year,
            );
            let raw_score = match objective {
                ObjectiveName::Calmar => calmar,
                ObjectiveName::Sharpe => sharpe,
            };
            let score = if res.trades.len() >= min_trades {
                raw_score
            } else {
                f64::NEG_INFINITY
            };

            let mut params = BTreeMap::new();
            params.insert("tr_min_edge".into(), tr_edge);
            params.insert("bo_min_edge".into(), bo_edge);
            params.insert("cv_min_edge".into(), cv_edge);
            params.insert("tr_beta".into(), tr_beta);

            TuningTrial {
                params,
                objective,
                score,
                cagr,
                mdd,
                annualized_vol: ann_vol,
                trades: res.trades.len(),
                win_rate: res.win_rate(),
            }
        })
        .collect();

    trials.sort_by(|a, b| b.score.total_cmp(&a.score));
    trials
}
