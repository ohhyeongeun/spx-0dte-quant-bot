"""Core domain models for the SPX 0DTE quant bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Optional


class Direction(str, Enum):
    """Market directional bias vs. session open S_open."""

    YES = "YES"  # S_t > S_open -> Bull Put Credit Spread (sell K2 put, buy K1 put)
    NO = "NO"  # S_t < S_open -> Bear Call Credit Spread (sell K1 call, buy K2 call)


class SignalStage(str, Enum):
    """3-stage entry signal cascade (Table 1)."""

    US_TR = "US-TR"  # Trend Continuation
    US_BO = "US-BO"  # Opening Breakout
    US_CV = "US-CV"  # Late Convergence


class MacroEventType(str, Enum):
    """Scheduled macro/corporate events affecting trading hours."""

    EARLY_CLOSE = "EARLY_CLOSE"
    FOMC = "FOMC"
    CPI = "CPI"
    PPI = "PPI"
    NFP = "NFP"
    EX_DIVIDEND = "EX_DIVIDEND"  # Relevant for physically settled equities/ETFs


class ExitReason(str, Enum):
    """Reason for closing or settling a position."""

    TAKE_PROFIT = "TAKE_PROFIT"
    BREACH_SL = "BREACH_SL"
    EOD_PIN_GUARD = "EOD_PIN_GUARD"
    MANDATORY_PRE_CLOSE = "MANDATORY_PRE_CLOSE"  # Physically settled equity/ETF EOD close
    CASH_SETTLEMENT = "CASH_SETTLEMENT"


@dataclass(frozen=True)
class Bar15m:
    """A completed 15-minute OHLCV bar for SPX (ET timezone)."""

    timestamp: datetime  # Bar close timestamp (ET)
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def trading_date(self) -> date:
        return self.timestamp.date()


@dataclass(frozen=True)
class OptionQuote:
    """NBBO quote for a single 0DTE SPX option leg."""

    strike: float
    right: str  # "P" or "C"
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    iv: Optional[float] = None

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread(self) -> float:
        return max(0.0, self.ask - self.bid)


@dataclass(frozen=True)
class VerticalSpreadCandidate:
    """An OTM vertical credit spread pair (K1 < K2, W = K2 - K1)."""

    direction: Direction
    k1: float
    k2: float
    short_leg: OptionQuote
    long_leg: OptionQuote

    @property
    def width(self) -> float:
        return self.k2 - self.k1

    @property
    def short_strike(self) -> float:
        return self.k2 if self.direction == Direction.YES else self.k1

    @property
    def long_strike(self) -> float:
        return self.k1 if self.direction == Direction.YES else self.k2

    @property
    def k_mid(self) -> float:
        return 0.5 * (self.k1 + self.k2)

    @property
    def credit_natural(self) -> float:
        """Immediate executable credit: Bid_short - Ask_long."""
        return self.short_leg.bid - self.long_leg.ask

    @property
    def credit_mid(self) -> float:
        """Mid-market combo credit."""
        return self.short_leg.mid - self.long_leg.mid

    @property
    def combo_ask_credit(self) -> float:
        """Best passive credit: Ask_short - Bid_long."""
        return self.short_leg.ask - self.long_leg.bid

    @property
    def norm_spread(self) -> float:
        """Eq. (12): ((Ask_s - Bid_s) + (Ask_l - Bid_l)) / W."""
        return (self.short_leg.spread + self.long_leg.spread) / self.width

    @property
    def min_top_size(self) -> int:
        """Eq. (12): min(BidSz_s, AskSz_l)."""
        return min(self.short_leg.bid_size, self.long_leg.ask_size)


@dataclass(frozen=True)
class VolatilitySnapshot:
    """Estimated volatility metrics and regime flags at timestamp t."""

    sigma_med_raw: float
    sigma_short_raw: float
    sigma_floor: float
    sigma_med: float
    sigma_short: float
    tau_wall: float
    tau_eff: float
    vix: Optional[float] = None
    vix1d: Optional[float] = None
    vix9d: Optional[float] = None
    atm_iv_0dte: Optional[float] = None
    term_structure_inverted: bool = False


@dataclass(frozen=True)
class ScoredCandidate:
    """Evaluated vertical spread candidate passing stage & liquidity filters."""

    stage: SignalStage
    candidate: VerticalSpreadCandidate
    p_bs_mid: float
    v_true: float
    v_stage: float
    c_mid: float
    c_natural: float
    edge_mid: float
    edge_natural: float
    kelly_fraction: float
    expected_log_growth: float
    behind_anchor: bool


@dataclass(frozen=True)
class SizingResult:
    """Output of conservative discrete Kelly sizing (Eq. 14-15)."""

    v_eff: float
    f_star: float
    f_alloc: float
    contracts: int
    n_equity: int
    n_bp: int
    n_depth: int


@dataclass
class Position:
    """An open SPX 0DTE vertical credit spread position."""

    entry_time: datetime
    stage: SignalStage
    direction: Direction
    k1: float
    k2: float
    contracts: int
    entry_credit: float  # Filled credit per spread ($ points)
    entry_fee_total: float  # Total entry fees ($)
    tp_debit_limit: float
    sigma_med_at_entry: float
    vix_at_entry: Optional[float] = None
    breach_started_at: Optional[datetime] = None
    is_open: bool = True
    exit_time: Optional[datetime] = None
    exit_reason: Optional[ExitReason] = None
    exit_debit: float = 0.0
    exit_fee_total: float = 0.0
    realized_pnl: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.k2 - self.k1

    @property
    def short_strike(self) -> float:
        return self.k2 if self.direction == Direction.YES else self.k1

    @property
    def max_risk_dollars(self) -> float:
        return self.contracts * 100.0 * (self.width - self.entry_credit) + self.entry_fee_total
