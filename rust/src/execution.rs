//! Section 5.2 & 5.3: Atomic Cboe COB execution state machine and exit rules.

use crate::config::StrategyConfig;
use crate::models::{
    Direction, ExitReason, Position, ScoredCandidate, SignalStage, VerticalSpreadCandidate,
};
use crate::pricing::{normalized_payoff, round_to_tick};
use chrono::{Duration, NaiveDateTime};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderStyle {
    #[serde(rename = "COMBO_NATURAL_IOC")]
    ComboNaturalIoc,
    #[serde(rename = "COMBO_PASSIVE_LIMIT")]
    ComboPassiveLimit,
    #[serde(rename = "COMBO_DEBIT_GTC")]
    ComboDebitGtc,
    #[serde(rename = "COMBO_DEBIT_IOC")]
    ComboDebitIoc,
}

impl OrderStyle {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ComboNaturalIoc => "COMBO_NATURAL_IOC",
            Self::ComboPassiveLimit => "COMBO_PASSIVE_LIMIT",
            Self::ComboDebitGtc => "COMBO_DEBIT_GTC",
            Self::ComboDebitIoc => "COMBO_DEBIT_IOC",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkingOrderAction {
    #[serde(rename = "HOLD")]
    Hold,
    #[serde(rename = "REPRICE")]
    Reprice,
    #[serde(rename = "CANCEL_DIRECTION_REVERSAL")]
    CancelDirectionReversal,
    #[serde(rename = "CANCEL_SOFT_BREACH")]
    CancelSoftBreach,
    #[serde(rename = "CANCEL_TTL_EXPIRED")]
    CancelTtlExpired,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntryOrderPlan {
    pub style: OrderStyle,
    pub limit_credit: f64,
    pub min_acceptable_credit: f64,
    pub contracts: i32,
    pub ttl_seconds: i64,
    pub max_reprice_steps: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingComboOrder {
    pub created_at: NaiveDateTime,
    pub last_reprice_at: NaiveDateTime,
    pub stage: SignalStage,
    pub direction: Direction,
    pub k1: f64,
    pub k2: f64,
    pub target_contracts: i32,
    pub filled_contracts: i32,
    pub current_limit_credit: f64,
    pub min_acceptable_credit: f64,
    pub reprice_steps_used: u32,
    pub replenish_attempts_used: u32,
    pub soft_breach_started_at: Option<NaiveDateTime>,
    pub cooldown_until: Option<NaiveDateTime>,
}

/// Section 5.2: Immediate Natural IOC gate.
pub fn should_use_natural_ioc(scored: &ScoredCandidate, cfg: &StrategyConfig) -> bool {
    let ex = &cfg.execution;
    let sc = &cfg.signals;
    if scored.candidate.norm_spread() > ex.ioc_max_norm_combo_spread {
        return false;
    }

    let (pbs_min, edge_min) = match scored.stage {
        SignalStage::UsTr => (sc.tr_pbs_min, sc.tr_min_edge),
        SignalStage::UsBo => (sc.bo_pbs_min, sc.bo_min_edge),
        SignalStage::UsCv => (sc.cv_pbs_min, sc.cv_min_edge),
    };

    scored.p_bs_mid >= pbs_min + ex.ioc_pbs_buffer
        && scored.edge_natural >= edge_min + ex.ioc_natural_edge_buffer
}

/// Compute `Cr_min` that preserves the stage minimum edge after round-trip fees.
pub fn min_acceptable_credit(scored: &ScoredCandidate, cfg: &StrategyConfig) -> f64 {
    let sc = &cfg.signals;
    let min_edge = match scored.stage {
        SignalStage::UsTr => sc.tr_min_edge,
        SignalStage::UsBo => sc.bo_min_edge,
        SignalStage::UsCv => sc.cv_min_edge,
    };

    let width = scored.candidate.width();
    let rt_fee_norm =
        (4.0 * cfg.product.fee_per_leg) / (cfg.product.contract_multiplier as f64 * width);
    let max_p_mkt = scored.v_stage - min_edge - rt_fee_norm;
    let raw_cr_min = width * (1.0 - max_p_mkt);
    round_to_tick(raw_cr_min.max(0.05), &cfg.product)
}

/// Create an atomic Cboe COB vertical combo order plan (no sequential legging).
pub fn build_entry_order_plan(
    scored: &ScoredCandidate,
    contracts: i32,
    cfg: &StrategyConfig,
) -> EntryOrderPlan {
    let cr_min = min_acceptable_credit(scored, cfg);
    if should_use_natural_ioc(scored, cfg) {
        return EntryOrderPlan {
            style: OrderStyle::ComboNaturalIoc,
            limit_credit: round_to_tick(scored.candidate.credit_natural(), &cfg.product),
            min_acceptable_credit: cr_min,
            contracts,
            ttl_seconds: 0,
            max_reprice_steps: 0,
        };
    }

    let cr_mid = round_to_tick(scored.candidate.credit_mid(), &cfg.product);
    EntryOrderPlan {
        style: OrderStyle::ComboPassiveLimit,
        limit_credit: cr_min.max(cr_mid),
        min_acceptable_credit: cr_min,
        contracts,
        ttl_seconds: cfg.execution.order_ttl_seconds,
        max_reprice_steps: cfg.execution.max_reprice_steps,
    }
}

/// Section 5.2: Step the passive working order state machine.
pub fn evaluate_working_order(
    order: &mut WorkingComboOrder,
    now: NaiveDateTime,
    current_direction: Option<Direction>,
    current_pbs: f64,
    current_edge: f64,
    current_er: f64,
    cfg: &StrategyConfig,
) -> (WorkingOrderAction, Option<f64>) {
    let ex = &cfg.execution;
    let sc = &cfg.signals;

    // 1. Immediate cancel on direction reversal
    if current_direction != Some(order.direction) {
        return (WorkingOrderAction::CancelDirectionReversal, None);
    }

    // 2. TTL expiration
    if (now - order.created_at).num_seconds() >= ex.order_ttl_seconds {
        return (WorkingOrderAction::CancelTtlExpired, None);
    }

    // 3. Soft boundary breach check
    let (pbs_floor, edge_floor, er_floor) = match order.stage {
        SignalStage::UsTr => (
            sc.tr_pbs_min - ex.pbs_breach_tolerance,
            sc.tr_min_edge - ex.edge_breach_tolerance,
            sc.tr_min_er - ex.er_breach_tolerance,
        ),
        SignalStage::UsBo => (
            sc.bo_pbs_min - ex.pbs_breach_tolerance,
            sc.bo_min_edge - ex.edge_breach_tolerance,
            sc.bo_min_er - ex.er_breach_tolerance,
        ),
        SignalStage::UsCv => (
            sc.cv_pbs_min - ex.pbs_breach_tolerance,
            sc.cv_min_edge - ex.edge_breach_tolerance,
            0.0,
        ),
    };

    let in_soft_breach = current_pbs < pbs_floor
        || current_edge < edge_floor
        || (er_floor > 0.0 && current_er < er_floor);
    if in_soft_breach {
        match order.soft_breach_started_at {
            None => order.soft_breach_started_at = Some(now),
            Some(started) if (now - started).num_seconds() >= ex.soft_breach_confirm_seconds => {
                return (WorkingOrderAction::CancelSoftBreach, None);
            }
            _ => {}
        }
    } else {
        order.soft_breach_started_at = None;
    }

    // 4. Stepwise 1-tick reprice every 30s within Cr_min limit
    let since_reprice = (now - order.last_reprice_at).num_seconds();
    if since_reprice >= ex.reprice_interval_seconds
        && order.reprice_steps_used < ex.max_reprice_steps
    {
        let tick = if order.current_limit_credit < 3.0 {
            cfg.product.tick_size_below_3
        } else {
            cfg.product.tick_size_at_or_above_3
        };
        let next_credit = round_to_tick(order.current_limit_credit - tick, &cfg.product);
        if next_credit >= order.min_acceptable_credit && next_credit < order.current_limit_credit {
            order.current_limit_credit = next_credit;
            order.reprice_steps_used += 1;
            order.last_reprice_at = now;
            return (WorkingOrderAction::Reprice, Some(next_credit));
        }
    }

    (WorkingOrderAction::Hold, None)
}

/// Section 5.2: Allow 1 replenish attempt on the same strike pair if <50% filled.
pub fn can_replenish_partial_fill(order: &WorkingComboOrder, cfg: &StrategyConfig) -> bool {
    if order.target_contracts <= 0 || order.filled_contracts <= 0 {
        return false;
    }
    let fill_ratio = order.filled_contracts as f64 / order.target_contracts as f64;
    fill_ratio < cfg.execution.partial_fill_replenish_threshold
        && order.replenish_attempts_used < cfg.execution.max_replenish_attempts
}

/// Section 5.2: 60-second cooldown after a zero-fill cancellation.
pub fn apply_cancel_cooldown(
    order: &mut WorkingComboOrder,
    now: NaiveDateTime,
    cfg: &StrategyConfig,
) -> NaiveDateTime {
    let cooldown_until = now + Duration::seconds(cfg.execution.cancel_cooldown_seconds);
    order.cooldown_until = Some(cooldown_until);
    cooldown_until
}

// ---------------------------------------------------------------------------
// Section 5.3: Exit Rules (TP, Breach SL, EOD Pin Guard, Cash Settlement)
// ---------------------------------------------------------------------------

/// Eq. (16): `Debit_TP = round_tick(W * (1 - theta_TP))`.
pub fn compute_tp_debit_limit(width: f64, cfg: &StrategyConfig) -> f64 {
    let raw = width * (1.0 - cfg.exits.theta_tp);
    round_to_tick(raw.max(cfg.product.tick_size_below_3), &cfg.product)
}

/// Section 5.3: Accept fee-free cash settlement if `Debit_TP*100 <= 3*f_leg` and safe distance.
pub fn should_skip_tp_for_cash_settlement(
    spot: f64,
    position: &Position,
    sigma_rem: f64,
    cfg: &StrategyConfig,
) -> bool {
    let tp_cost_dollars = position.tp_debit_limit * cfg.product.contract_multiplier as f64;
    let fee_threshold = cfg.exits.tp_cash_settle_fee_mult * cfg.product.fee_per_leg;
    let safe_distance = cfg.exits.tp_cash_settle_sigma_mult * sigma_rem * spot;
    tp_cost_dollars <= fee_threshold && (spot - position.short_strike()).abs() >= safe_distance
}

/// Eq. (17): `delta_breach = clip(0.15 * sigma_med / sqrt(252), 0.0010, 0.0035)`.
pub fn compute_breach_distance(sigma_med: f64, cfg: &StrategyConfig) -> f64 {
    let daily_sigma = sigma_med / (cfg.volatility.trading_days_per_year as f64).sqrt();
    let raw = cfg.exits.breach_daily_sigma_mult * daily_sigma;
    raw.clamp(cfg.exits.breach_min_pct, cfg.exits.breach_max_pct)
}

/// Section 5.3: Bull Put `S_t <= K2*(1 - delta)`, Bear Call `S_t >= K1*(1 + delta)`.
pub fn is_in_breach_zone(spot: f64, position: &Position, cfg: &StrategyConfig) -> bool {
    let delta = compute_breach_distance(position.sigma_med_at_entry, cfg);
    if position.direction == Direction::YES {
        spot <= position.k2 * (1.0 - delta)
    } else {
        spot >= position.k1 * (1.0 + delta)
    }
}

/// Eq. (18): `|S_t - K_short| < max(1.5 * W, 0.0035 * S_t)` at `t = 15:50 ET`.
pub fn is_in_eod_pin_zone(spot: f64, position: &Position, cfg: &StrategyConfig) -> bool {
    let threshold = (cfg.exits.eod_pin_width_mult * position.width())
        .max(cfg.exits.eod_pin_spot_pct * spot);
    (spot - position.short_strike()).abs() < threshold
}

/// Evaluate TP, Breach SL, and EOD Pin Guard in priority order.
pub fn evaluate_exit_decision(
    now: NaiveDateTime,
    spot: f64,
    position: &mut Position,
    current_spread_quote: &VerticalSpreadCandidate,
    sigma_rem: f64,
    cfg: &StrategyConfig,
) -> Option<(ExitReason, f64)> {
    if !position.is_open {
        return None;
    }

    let close_debit_natural = current_spread_quote.combo_ask_credit().max(0.0);
    let close_debit_mid = current_spread_quote.credit_mid().max(0.0);

    // 1. Take Profit
    if !should_skip_tp_for_cash_settlement(spot, position, sigma_rem, cfg)
        && close_debit_mid <= position.tp_debit_limit
    {
        return Some((
            ExitReason::TakeProfit,
            position.tp_debit_limit.min(close_debit_natural),
        ));
    }

    // 2. Volatility-normalized Breach Stop-Loss
    if is_in_breach_zone(spot, position, cfg) {
        match position.breach_started_at {
            None => position.breach_started_at = Some(now),
            Some(started) if (now - started).num_seconds() >= cfg.exits.breach_confirm_seconds => {
                let residual_recovery = position.width() - close_debit_natural;
                let min_recovery = cfg.exits.breach_min_recovery_width_ratio * position.width()
                    + (2.0 * cfg.product.fee_per_leg) / cfg.product.contract_multiplier as f64;
                if current_spread_quote.norm_spread() <= cfg.exits.breach_max_norm_spread
                    && residual_recovery >= min_recovery
                {
                    return Some((ExitReason::BreachSl, close_debit_natural));
                }
            }
            _ => {}
        }
    } else {
        position.breach_started_at = None;
    }

    // 3. EOD Pin Guard (or mandatory pre-close exit for physically settled equities/ETFs)
    if now.time() >= cfg.exits.eod_guard_time {
        if !cfg.product.is_cash_settled {
            return Some((ExitReason::MandatoryPreClose, close_debit_natural));
        }
        if is_in_eod_pin_zone(spot, position, cfg) {
            return Some((ExitReason::EodPinGuard, close_debit_natural));
        }
    }

    None
}

/// Finalize position PnL for early close (with exit fee) or cash settlement (fee-free).
pub fn close_position(
    position: &mut Position,
    exit_time: NaiveDateTime,
    reason: ExitReason,
    exit_debit: f64,
    cfg: &StrategyConfig,
) -> f64 {
    let mult = cfg.product.contract_multiplier as f64;
    let exit_fee = if reason == ExitReason::CashSettlement {
        0.0
    } else {
        position.contracts as f64 * 2.0 * cfg.product.fee_per_leg
    };
    let gross_pnl = position.contracts as f64 * mult * (position.entry_credit - exit_debit);
    let net_pnl = gross_pnl - position.entry_fee_total - exit_fee;

    position.is_open = false;
    position.exit_time = Some(exit_time);
    position.exit_reason = Some(reason);
    position.exit_debit = exit_debit;
    position.exit_fee_total = exit_fee;
    position.realized_pnl = net_pnl;
    net_pnl
}

/// Cash-settle SPX 0DTE spread at 16:00 ET official index close (0 exit fee).
pub fn settle_position_at_expiry(
    position: &mut Position,
    settlement_spot: f64,
    expiry_time: NaiveDateTime,
    cfg: &StrategyConfig,
) -> Result<f64, String> {
    let pi = normalized_payoff(settlement_spot, position.k1, position.k2, position.direction)?;
    let settlement_debit = position.width() * (1.0 - pi);
    Ok(close_position(
        position,
        expiry_time,
        ExitReason::CashSettlement,
        settlement_debit,
        cfg,
    ))
}

// ---------------------------------------------------------------------------
// Broker Adapter Trait & IBKR Stub
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmittedOrder {
    pub order_id: String,
    pub direction: Direction,
    pub k1: f64,
    pub k2: f64,
    pub contracts: i32,
    pub limit_price: f64,
    pub style: OrderStyle,
    pub cancelled: bool,
}

pub trait BrokerAdapter {
    fn submit_vertical_combo(
        &mut self,
        direction: Direction,
        k1: f64,
        k2: f64,
        contracts: i32,
        limit_price: f64,
        style: OrderStyle,
    ) -> String;

    fn cancel_order(&mut self, order_id: &str);
}

#[derive(Debug, Clone)]
pub struct IbkrBrokerStub {
    pub host: String,
    pub port: u16,
    pub client_id: i32,
    order_seq: u64,
    pub submitted_orders: Vec<SubmittedOrder>,
}

impl Default for IbkrBrokerStub {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 7497,
            client_id: 1,
            order_seq: 0,
            submitted_orders: Vec::new(),
        }
    }
}

impl BrokerAdapter for IbkrBrokerStub {
    fn submit_vertical_combo(
        &mut self,
        direction: Direction,
        k1: f64,
        k2: f64,
        contracts: i32,
        limit_price: f64,
        style: OrderStyle,
    ) -> String {
        self.order_seq += 1;
        let oid = format!("IBKR-SIM-{:05}", self.order_seq);
        self.submitted_orders.push(SubmittedOrder {
            order_id: oid.clone(),
            direction,
            k1,
            k2,
            contracts,
            limit_price,
            style,
            cancelled: false,
        });
        oid
    }

    fn cancel_order(&mut self, order_id: &str) {
        for order in &mut self.submitted_orders {
            if order.order_id == order_id {
                order.cancelled = true;
            }
        }
    }
}
