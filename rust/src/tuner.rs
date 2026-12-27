//! Parallel walk-forward parameter tuning using Calmar or Sharpe ratio objective.

use std::thread;

use crate::backtest::{run_synthetic_demo_backtest, BacktestResult};
use crate::config::StrategyConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectiveName {
    Calmar,
    Sharpe,
}

impl ObjectiveName {
    pub const fn as_str(self) -> &'static str {
        match self {
            ObjectiveName::Calmar => "calmar",
            ObjectiveName::Sharpe => "sharpe",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TuningTrial {
    pub tr_min_edge: f64,
    pub bo_min_edge: f64,
    pub cv_min_edge: f64,
    pub tr_beta: f64,
    pub objective: ObjectiveName,
    pub score: f64,
    pub cagr: f64,
    pub mdd: f64,
    pub annualized_vol: f64,
    pub trades: usize,
    pub win_rate: f64,
}

pub fn compute_objective_metrics(
    result: &BacktestResult,
    n_days: usize,
    trading_days_per_year: usize,
) -> (f64, f64, f64, f64, f64) {
    if result.initial_equity <= 0.0 || result.final_equity <= 0.0 || n_days == 0 {
        return (-1.0, 1.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY);
    }

    let cagr = (result.final_equity / result.initial_equity)
        .powf(trading_days_per_year as f64 / n_days as f64)
        - 1.0;
    let mdd = result.max_drawdown_pct / 100.0;

    let eq = &result.equity_curve;
    let mut daily_rets = Vec::with_capacity(eq.len());
    for i in 1..eq.len() {
        if eq[i - 1] > 0.0 {
            daily_rets.push((eq[i] - eq[i - 1]) / eq[i - 1]);
        }
    }

    let ann_vol = if daily_rets.len() >= 2 {
        let mean_r: f64 = daily_rets.iter().sum::<f64>() / daily_rets.len() as f64;
        let var_r: f64 = daily_rets
            .iter()
            .map(|&r| (r - mean_r).powi(2))
            .sum::<f64>()
            / (daily_rets.len() - 1) as f64;
        (var_r * trading_days_per_year as f64).sqrt()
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
    let mut combos = Vec::with_capacity(
        tr_min_edges.len() * bo_min_edges.len() * cv_min_edges.len() * tr_betas.len(),
    );
    for &tr_edge in tr_min_edges {
        for &bo_edge in bo_min_edges {
            for &cv_edge in cv_min_edges {
                for &tr_beta in tr_betas {
                    combos.push((tr_edge, bo_edge, cv_edge, tr_beta));
                }
            }
        }
    }

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(combos.len().max(1));
    let chunk_size = combos.len().div_ceil(n_threads);

    let mut trials: Vec<TuningTrial> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in combos.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &(tr_edge, bo_edge, cv_edge, tr_beta) in chunk {
                    let mut cand_cfg = base_cfg.clone();
                    cand_cfg.signals.tr_min_edge = tr_edge;
                    cand_cfg.signals.bo_min_edge = bo_edge;
                    cand_cfg.signals.cv_min_edge = cv_edge;
                    cand_cfg.signals.tr_beta = tr_beta;

                    let res =
                        run_synthetic_demo_backtest(n_days, initial_equity, seed, 0.35, &cand_cfg);
                    let (cagr, mdd, ann_vol, calmar, sharpe) = compute_objective_metrics(
                        &res,
                        n_days,
                        cand_cfg.volatility.trading_days_per_year,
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

                    local.push(TuningTrial {
                        tr_min_edge: tr_edge,
                        bo_min_edge: bo_edge,
                        cv_min_edge: cv_edge,
                        tr_beta,
                        objective,
                        score,
                        cagr,
                        mdd,
                        annualized_vol: ann_vol,
                        trades: res.trades.len(),
                        win_rate: res.win_rate(),
                    });
                }
                local
            }));
        }

        let mut all = Vec::with_capacity(combos.len());
        for h in handles {
            all.extend(h.join().unwrap());
        }
        all
    });

    trials.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    trials
}
