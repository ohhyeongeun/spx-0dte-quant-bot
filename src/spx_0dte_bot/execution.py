"""Section 5.2 & 5.3: Atomic Cboe COB execution state machine and exit rules."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.models import (
    Direction,
    ExitReason,
    Position,
    ScoredCandidate,
    SignalStage,
    VerticalSpreadCandidate,
)
from spx_0dte_bot.pricing import effective_cost, normalized_payoff, round_to_tick


# ---------------------------------------------------------------------------
# Section 5.2: Atomic Multi-Leg Execution (Cboe COB)
# ---------------------------------------------------------------------------


class OrderStyle(str, Enum):
    COMBO_NATURAL_IOC = "COMBO_NATURAL_IOC"
    COMBO_PASSIVE_LIMIT = "COMBO_PASSIVE_LIMIT"
    COMBO_DEBIT_GTC = "COMBO_DEBIT_GTC"
    COMBO_DEBIT_IOC = "COMBO_DEBIT_IOC"


class WorkingOrderAction(str, Enum):
    HOLD = "HOLD"
    REPRICE = "REPRICE"
    CANCEL_DIRECTION_REVERSAL = "CANCEL_DIRECTION_REVERSAL"
    CANCEL_SOFT_BREACH = "CANCEL_SOFT_BREACH"
    CANCEL_TTL_EXPIRED = "CANCEL_TTL_EXPIRED"


@dataclass
class EntryOrderPlan:
    """Initial Cboe COB atomic vertical combo order decision."""

    style: OrderStyle
    limit_credit: float
    min_acceptable_credit: float
    contracts: int
    ttl_seconds: int
    max_reprice_steps: int


@dataclass
class WorkingComboOrder:
    """Tracks state of an active passive Cboe COB combo limit order."""

    created_at: datetime
    last_reprice_at: datetime
    stage: SignalStage
    direction: Direction
    k1: float
    k2: float
    target_contracts: int
    filled_contracts: int
    current_limit_credit: float
    min_acceptable_credit: float
    reprice_steps_used: int = 0
    replenish_attempts_used: int = 0
    soft_breach_started_at: Optional[datetime] = None
    cooldown_until: Optional[datetime] = None


def should_use_natural_ioc(scored: ScoredCandidate, cfg: StrategyConfig) -> bool:
    """Section 5.2: Immediate Natural IOC gate.

    Triggers when:
    - Normalized combo spread <= 0.008
    - P_BS(K_mid) >= stage_min + 0.015
    - Natural credit edge >= stage_min_edge + 0.010
    """
    ex = cfg.execution
    sc = cfg.signals
    if scored.candidate.norm_spread > ex.ioc_max_norm_combo_spread:
        return False

    if scored.stage == SignalStage.US_TR:
        pbs_min, edge_min = sc.tr_pbs_min, sc.tr_min_edge
    elif scored.stage == SignalStage.US_BO:
        pbs_min, edge_min = sc.bo_pbs_min, sc.bo_min_edge
    else:
        pbs_min, edge_min = sc.cv_pbs_min, sc.cv_min_edge

    return (
        scored.p_bs_mid >= pbs_min + ex.ioc_pbs_buffer
        and scored.edge_natural >= edge_min + ex.ioc_natural_edge_buffer
    )


def min_acceptable_credit(scored: ScoredCandidate, cfg: StrategyConfig) -> float:
    """Compute Cr_min that preserves the stage minimum edge after round-trip fees."""
    sc = cfg.signals
    if scored.stage == SignalStage.US_TR:
        min_edge = sc.tr_min_edge
    elif scored.stage == SignalStage.US_BO:
        min_edge = sc.bo_min_edge
    else:
        min_edge = sc.cv_min_edge

    # V_stage - c >= min_edge => 1 - Cr/W + 2*c_fee_in <= V_stage - min_edge
    width = scored.candidate.width
    rt_fee_norm = (4.0 * cfg.product.fee_per_leg) / (cfg.product.contract_multiplier * width)
    max_p_mkt = scored.v_stage - min_edge - rt_fee_norm
    raw_cr_min = width * (1.0 - max_p_mkt)
    return round_to_tick(max(0.05, raw_cr_min), cfg.product)


def build_entry_order_plan(
    scored: ScoredCandidate,
    contracts: int,
    cfg: StrategyConfig,
) -> EntryOrderPlan:
    """Create an atomic Cboe COB vertical combo order plan (no sequential legging)."""
    cr_min = min_acceptable_credit(scored, cfg)
    if should_use_natural_ioc(scored, cfg):
        return EntryOrderPlan(
            style=OrderStyle.COMBO_NATURAL_IOC,
            limit_credit=round_to_tick(scored.candidate.credit_natural, cfg.product),
            min_acceptable_credit=cr_min,
            contracts=contracts,
            ttl_seconds=0,
            max_reprice_steps=0,
        )

    cr_mid = round_to_tick(scored.candidate.credit_mid, cfg.product)
    return EntryOrderPlan(
        style=OrderStyle.COMBO_PASSIVE_LIMIT,
        limit_credit=max(cr_min, cr_mid),
        min_acceptable_credit=cr_min,
        contracts=contracts,
        ttl_seconds=cfg.execution.order_ttl_seconds,
        max_reprice_steps=cfg.execution.max_reprice_steps,
    )


def evaluate_working_order(
    order: WorkingComboOrder,
    now: datetime,
    current_direction: Optional[Direction],
    current_pbs: float,
    current_edge: float,
    current_er: float,
    cfg: StrategyConfig,
) -> tuple[WorkingOrderAction, Optional[float]]:
    """Section 5.2: Step the passive working order state machine.

    Rules:
    - Immediate cancel on direction reversal.
    - Keep order if underlying moves favorably and P_BS exceeds upper band.
    - Soft boundary breach (P_BS -0.012, edge -0.006, ER -0.03) cancels only
      after 15 consecutive seconds.
    - Cancel when TTL expires.
    - Reprice down by 1 tick every 30s (up to 2-3 times) above Cr_min.
    """
    ex = cfg.execution
    sc = cfg.signals

    # 1. Immediate cancel on direction reversal
    if current_direction is None or current_direction != order.direction:
        return WorkingOrderAction.CANCEL_DIRECTION_REVERSAL, None

    # 2. TTL expiration
    if (now - order.created_at).total_seconds() >= ex.order_ttl_seconds:
        return WorkingOrderAction.CANCEL_TTL_EXPIRED, None

    # 3. Soft boundary breach check (favorable P_BS above upper band is allowed)
    if order.stage == SignalStage.US_TR:
        pbs_floor = sc.tr_pbs_min - ex.pbs_breach_tolerance
        edge_floor = sc.tr_min_edge - ex.edge_breach_tolerance
        er_floor = sc.tr_min_er - ex.er_breach_tolerance
    elif order.stage == SignalStage.US_BO:
        pbs_floor = sc.bo_pbs_min - ex.pbs_breach_tolerance
        edge_floor = sc.bo_min_edge - ex.edge_breach_tolerance
        er_floor = sc.bo_min_er - ex.er_breach_tolerance
    else:
        pbs_floor = sc.cv_pbs_min - ex.pbs_breach_tolerance
        edge_floor = sc.cv_min_edge - ex.edge_breach_tolerance
        er_floor = 0.0

    in_soft_breach = (
        current_pbs < pbs_floor
        or current_edge < edge_floor
        or (er_floor > 0.0 and current_er < er_floor)
    )
    if in_soft_breach:
        if order.soft_breach_started_at is None:
            order.soft_breach_started_at = now
        elif (now - order.soft_breach_started_at).total_seconds() >= ex.soft_breach_confirm_seconds:
            return WorkingOrderAction.CANCEL_SOFT_BREACH, None
    else:
        order.soft_breach_started_at = None

    # 4. Stepwise 1-tick reprice every 30s within Cr_min limit
    since_reprice = (now - order.last_reprice_at).total_seconds()
    if (
        since_reprice >= ex.reprice_interval_seconds
        and order.reprice_steps_used < ex.max_reprice_steps
    ):
        tick = (
            cfg.product.tick_size_below_3
            if order.current_limit_credit < 3.0
            else cfg.product.tick_size_at_or_above_3
        )
        next_credit = round_to_tick(order.current_limit_credit - tick, cfg.product)
        if next_credit >= order.min_acceptable_credit and next_credit < order.current_limit_credit:
            order.current_limit_credit = next_credit
            order.reprice_steps_used += 1
            order.last_reprice_at = now
            return WorkingOrderAction.REPRICE, next_credit

    return WorkingOrderAction.HOLD, None


def can_replenish_partial_fill(order: WorkingComboOrder, cfg: StrategyConfig) -> bool:
    """Section 5.2: Allow 1 replenish attempt on the same strike pair if <50% filled."""
    if order.target_contracts <= 0 or order.filled_contracts <= 0:
        return False
    fill_ratio = order.filled_contracts / order.target_contracts
    return (
        fill_ratio < cfg.execution.partial_fill_replenish_threshold
        and order.replenish_attempts_used < cfg.execution.max_replenish_attempts
    )


def apply_cancel_cooldown(order: WorkingComboOrder, now: datetime, cfg: StrategyConfig) -> datetime:
    """Section 5.2: 60-second cooldown after a zero-fill cancellation."""
    cooldown_until = now + timedelta(seconds=cfg.execution.cancel_cooldown_seconds)
    order.cooldown_until = cooldown_until
    return cooldown_until


# ---------------------------------------------------------------------------
# Section 5.3: Exit Rules (TP, Breach SL, EOD Pin Guard, Cash Settlement)
# ---------------------------------------------------------------------------


def compute_tp_debit_limit(width: float, cfg: StrategyConfig) -> float:
    """Eq. (16): Debit_TP = round_tick(W * (1 - theta_TP))."""
    raw = width * (1.0 - cfg.exits.theta_tp)
    return round_to_tick(max(cfg.product.tick_size_below_3, raw), cfg.product)


def should_skip_tp_for_cash_settlement(
    spot: float,
    position: Position,
    sigma_rem: float,
    cfg: StrategyConfig,
) -> bool:
    """Section 5.3: Accept fee-free cash settlement if Debit_TP*100 <= 3*f_leg and safe distance."""
    tp_cost_dollars = position.tp_debit_limit * cfg.product.contract_multiplier
    fee_threshold = cfg.exits.tp_cash_settle_fee_mult * cfg.product.fee_per_leg
    safe_distance = cfg.exits.tp_cash_settle_sigma_mult * sigma_rem * spot
    return (
        tp_cost_dollars <= fee_threshold
        and abs(spot - position.short_strike) >= safe_distance
    )


def compute_breach_distance(sigma_med: float, cfg: StrategyConfig) -> float:
    """Eq. (17): delta_breach = clip(0.15 * sigma_med / sqrt(252), 0.0010, 0.0035)."""
    daily_sigma = sigma_med / math.sqrt(cfg.volatility.trading_days_per_year)
    raw = cfg.exits.breach_daily_sigma_mult * daily_sigma
    return min(cfg.exits.breach_max_pct, max(cfg.exits.breach_min_pct, raw))


def is_in_breach_zone(spot: float, position: Position, cfg: StrategyConfig) -> bool:
    """Section 5.3: Bull Put S_t <= K2*(1 - delta), Bear Call S_t >= K1*(1 + delta)."""
    delta = compute_breach_distance(position.sigma_med_at_entry, cfg)
    if position.direction == Direction.YES:
        return spot <= position.k2 * (1.0 - delta)
    return spot >= position.k1 * (1.0 + delta)


def is_in_eod_pin_zone(spot: float, position: Position, cfg: StrategyConfig) -> bool:
    """Eq. (18): |S_t - K_short| < max(1.5 * W, 0.0035 * S_t) at t = 15:50 ET."""
    threshold = max(
        cfg.exits.eod_pin_width_mult * position.width,
        cfg.exits.eod_pin_spot_pct * spot,
    )
    return abs(spot - position.short_strike) < threshold


def evaluate_exit_decision(
    now: datetime,
    spot: float,
    position: Position,
    current_spread_quote: VerticalSpreadCandidate,
    sigma_rem: float,
    cfg: StrategyConfig,
) -> Optional[tuple[ExitReason, float]]:
    """Evaluate TP, Breach SL, and EOD Pin Guard in priority order.

    Returns (ExitReason, execution_debit) if position should be closed now, else None.
    """
    if not position.is_open:
        return None

    # Natural debit to close short vertical credit spread: Ask_short - Bid_long
    close_debit_natural = max(0.0, current_spread_quote.combo_ask_credit)
    close_debit_mid = max(0.0, current_spread_quote.credit_mid)

    # 1. Take Profit (GTC combo debit limit)
    if not should_skip_tp_for_cash_settlement(spot, position, sigma_rem, cfg):
        if close_debit_mid <= position.tp_debit_limit:
            return ExitReason.TAKE_PROFIT, min(position.tp_debit_limit, close_debit_natural)

    # 2. Volatility-normalized Breach Stop-Loss
    if is_in_breach_zone(spot, position, cfg):
        if position.breach_started_at is None:
            position.breach_started_at = now
        elif (now - position.breach_started_at).total_seconds() >= cfg.exits.breach_confirm_seconds:
            # Safety gate: sp_norm <= 0.08 and residual recovery >= 0.05*W + 2*f_leg/100
            residual_recovery = position.width - close_debit_natural
            min_recovery = (
                cfg.exits.breach_min_recovery_width_ratio * position.width
                + (2.0 * cfg.product.fee_per_leg) / cfg.product.contract_multiplier
            )
            if (
                current_spread_quote.norm_spread <= cfg.exits.breach_max_norm_spread
                and residual_recovery >= min_recovery
            ):
                return ExitReason.BREACH_SL, close_debit_natural
    else:
        position.breach_started_at = None

    # 3. EOD Pin Guard (or mandatory pre-close exit for physically settled equities/ETFs)
    if now.time() >= cfg.exits.eod_guard_time:
        if not cfg.product.is_cash_settled:
            return ExitReason.MANDATORY_PRE_CLOSE, close_debit_natural
        if is_in_eod_pin_zone(spot, position, cfg):
            return ExitReason.EOD_PIN_GUARD, close_debit_natural

    return None


def close_position(
    position: Position,
    exit_time: datetime,
    reason: ExitReason,
    exit_debit: float,
    cfg: StrategyConfig,
) -> float:
    """Finalize position PnL for early close (with exit fee) or cash settlement (fee-free)."""
    mult = cfg.product.contract_multiplier
    exit_fee = (
        0.0
        if reason == ExitReason.CASH_SETTLEMENT
        else position.contracts * 2.0 * cfg.product.fee_per_leg
    )
    gross_pnl = position.contracts * mult * (position.entry_credit - exit_debit)
    net_pnl = gross_pnl - position.entry_fee_total - exit_fee

    position.is_open = False
    position.exit_time = exit_time
    position.exit_reason = reason
    position.exit_debit = exit_debit
    position.exit_fee_total = exit_fee
    position.realized_pnl = net_pnl
    return net_pnl


def settle_position_at_expiry(
    position: Position,
    settlement_spot: float,
    expiry_time: datetime,
    cfg: StrategyConfig,
) -> float:
    """Cash-settle SPX 0DTE spread at 16:00 ET official index close (0 exit fee)."""
    pi = normalized_payoff(settlement_spot, position.k1, position.k2, position.direction)
    settlement_debit = position.width * (1.0 - pi)
    return close_position(
        position=position,
        exit_time=expiry_time,
        reason=ExitReason.CASH_SETTLEMENT,
        exit_debit=settlement_debit,
        cfg=cfg,
    )


# ---------------------------------------------------------------------------
# Broker Adapter Interface & IBKR Skeleton
# ---------------------------------------------------------------------------


class BrokerAdapter(ABC):
    """Abstract interface for submitting atomic Cboe COB vertical combo orders."""

    @abstractmethod
    def submit_vertical_combo(
        self,
        direction: Direction,
        k1: float,
        k2: float,
        contracts: int,
        limit_price: float,
        style: OrderStyle,
    ) -> str:
        """Submit an atomic vertical combo order and return broker order ID."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> None:
        """Cancel a working combo order by broker order ID."""


class IBKRBrokerStub(BrokerAdapter):
    """Reference skeleton for Interactive Brokers (ib_insync) Cboe COB integration.

    Replace this stub with live `ib_insync.IB` Bag/ComboLeg routing after completing
    Section 6 steps (i)-(iv) including 20-30 trading days of paper trading.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7497, client_id: int = 1) -> None:
        self.host = host
        self.port = port
        self.client_id = client_id
        self._order_seq = 0
        self.submitted_orders: list[dict] = []

    def submit_vertical_combo(
        self,
        direction: Direction,
        k1: float,
        k2: float,
        contracts: int,
        limit_price: float,
        style: OrderStyle,
    ) -> str:
        self._order_seq += 1
        oid = f"IBKR-SIM-{self._order_seq:05d}"
        self.submitted_orders.append(
            {
                "order_id": oid,
                "direction": direction.value,
                "k1": k1,
                "k2": k2,
                "contracts": contracts,
                "limit_price": limit_price,
                "style": style.value,
            }
        )
        return oid

    def cancel_order(self, order_id: str) -> None:
        for order in self.submitted_orders:
            if order["order_id"] == order_id:
                order["cancelled"] = True
