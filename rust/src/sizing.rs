//! Section 5.1: Conservative discrete Kelly position sizing (Eq. 14-15 & Table 2).

use crate::config::StrategyConfig;
use crate::models::{ScoredCandidate, SizingResult};
use serde::{Deserialize, Serialize};

/// Eq. (14)-(15): Conservative discrete Kelly sizing.
/// If `contracts == 0`, never rounds up to 1 contract.
pub fn compute_position_size(
    scored: &ScoredCandidate,
    equity: f64,
    buying_power: f64,
    cfg: &StrategyConfig,
    term_structure_inverted: bool,
    c_margin: Option<f64>,
) -> SizingResult {
    let c = scored.c_mid;
    let width = scored.candidate.width();
    let mult = cfg.product.contract_multiplier as f64;

    if equity <= 0.0 || buying_power <= 0.0 || width <= 0.0 || c <= 0.0 || c >= 1.0 {
        return SizingResult {
            v_eff: scored.v_stage,
            f_star: 0.0,
            f_alloc: 0.0,
            contracts: 0,
            n_equity: 0,
            n_bp: 0,
            n_depth: 0,
        };
    }

    let v_eff = scored.v_stage.min(c + cfg.sizing.e_max);
    let f_star = ((v_eff - c) / (1.0 - c)).max(0.0);
    let mut kappa = cfg.sizing.kelly_kappa;
    if term_structure_inverted {
        kappa *= cfg.volatility.term_structure_kelly_cut;
    }
    let f_alloc = (kappa * f_star).min(cfg.sizing.f_max);

    let margin_unit = c_margin.unwrap_or(c);
    let risk_per_contract = mult * width * c;
    let margin_per_contract = mult * width * margin_unit;

    let n_equity = if risk_per_contract > 0.0 {
        ((equity * f_alloc) / risk_per_contract).floor() as i32
    } else {
        0
    };
    let n_bp = if margin_per_contract > 0.0 {
        (buying_power / margin_per_contract).floor() as i32
    } else {
        0
    };
    let n_depth = (cfg.sizing.depth_participation * scored.candidate.min_top_size() as f64).floor()
        as i32;

    let contracts = n_equity.min(n_bp).min(n_depth).max(0);
    SizingResult {
        v_eff,
        f_star,
        f_alloc,
        contracts,
        n_equity,
        n_bp,
        n_depth,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Table2Row {
    pub width: f64,
    pub max_risk_per_contract: f64,
    pub min_capital_f10: f64,
    pub min_capital_f15: f64,
}

/// Reproduce Table 2: max risk per contract and minimum capital for `f_max = 10% / 15%`.
pub fn minimum_capital_table(cfg: &StrategyConfig, p_mkt: f64) -> Vec<Table2Row> {
    cfg.product
        .candidate_widths
        .iter()
        .map(|&width| {
            let max_risk = cfg.product.contract_multiplier as f64 * width * p_mkt;
            Table2Row {
                width,
                max_risk_per_contract: max_risk,
                min_capital_f10: max_risk / 0.10,
                min_capital_f15: max_risk / 0.15,
            }
        })
        .collect()
}
