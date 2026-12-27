//! Core domain models for the SPX 0DTE quant bot.

use crate::config::TimeOfDay;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    Yes,
    No,
}

impl Direction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Direction::Yes => "YES",
            Direction::No => "NO",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalStage {
    UsTr,
    UsBo,
    UsCv,
}

impl SignalStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            SignalStage::UsTr => "US-TR",
            SignalStage::UsBo => "US-BO",
            SignalStage::UsCv => "US-CV",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacroEventType {
    EarlyClose,
    Fomc,
    Cpi,
    Ppi,
    Nfp,
    ExDividend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExitReason {
    TakeProfit,
    BreachSl,
    EodPinGuard,
    MandatoryPreClose,
    CashSettlement,
}

impl ExitReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            ExitReason::TakeProfit => "TAKE_PROFIT",
            ExitReason::BreachSl => "BREACH_SL",
            ExitReason::EodPinGuard => "EOD_PIN_GUARD",
            ExitReason::MandatoryPreClose => "MANDATORY_PRE_CLOSE",
            ExitReason::CashSettlement => "CASH_SETTLEMENT",
        }
    }
}

/// Lightweight ET timestamp: trading day index + seconds since midnight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DateTimeEt {
    pub day_index: i32,
    pub time: TimeOfDay,
}

impl DateTimeEt {
    pub const fn new(day_index: i32, time: TimeOfDay) -> Self {
        Self { day_index, time }
    }

    pub const fn to_total_seconds(self) -> i64 {
        (self.day_index as i64) * 86_400 + (self.time.0 as i64)
    }

    pub const fn diff_seconds(self, earlier: DateTimeEt) -> i64 {
        self.to_total_seconds() - earlier.to_total_seconds()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Bar15m {
    pub timestamp: DateTimeEt,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl Bar15m {
    pub const fn trading_date(&self) -> i32 {
        self.timestamp.day_index
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OptionQuote {
    pub strike: f64,
    pub right: char, // 'P' or 'C'
    pub bid: f64,
    pub ask: f64,
    pub bid_size: i32,
    pub ask_size: i32,
    pub iv: Option<f64>,
}

impl OptionQuote {
    pub fn mid(&self) -> f64 {
        0.5 * (self.bid + self.ask)
    }

    pub fn spread(&self) -> f64 {
        (self.ask - self.bid).max(0.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VerticalSpreadCandidate {
    pub direction: Direction,
    pub k1: f64,
    pub k2: f64,
    pub short_leg: OptionQuote,
    pub long_leg: OptionQuote,
}

impl VerticalSpreadCandidate {
    pub fn width(&self) -> f64 {
        self.k2 - self.k1
    }

    pub fn short_strike(&self) -> f64 {
        match self.direction {
            Direction::Yes => self.k2,
            Direction::No => self.k1,
        }
    }

    pub fn long_strike(&self) -> f64 {
        match self.direction {
            Direction::Yes => self.k1,
            Direction::No => self.k2,
        }
    }

    pub fn k_mid(&self) -> f64 {
        0.5 * (self.k1 + self.k2)
    }

    pub fn credit_natural(&self) -> f64 {
        self.short_leg.bid - self.long_leg.ask
    }

    pub fn credit_mid(&self) -> f64 {
        self.short_leg.mid() - self.long_leg.mid()
    }

    pub fn combo_ask_credit(&self) -> f64 {
        self.short_leg.ask - self.long_leg.bid
    }

    pub fn norm_spread(&self) -> f64 {
        (self.short_leg.spread() + self.long_leg.spread()) / self.width()
    }

    pub fn min_top_size(&self) -> i32 {
        self.short_leg.bid_size.min(self.long_leg.ask_size)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VolatilitySnapshot {
    pub sigma_med_raw: f64,
    pub sigma_short_raw: f64,
    pub sigma_floor: f64,
    pub sigma_med: f64,
    pub sigma_short: f64,
    pub tau_wall: f64,
    pub tau_eff: f64,
    pub vix: Option<f64>,
    pub vix1d: Option<f64>,
    pub vix9d: Option<f64>,
    pub atm_iv_0dte: Option<f64>,
    pub term_structure_inverted: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ScoredCandidate {
    pub stage: SignalStage,
    pub candidate: VerticalSpreadCandidate,
    pub p_bs_mid: f64,
    pub v_true: f64,
    pub v_stage: f64,
    pub c_mid: f64,
    pub c_natural: f64,
    pub edge_mid: f64,
    pub edge_natural: f64,
    pub kelly_fraction: f64,
    pub expected_log_growth: f64,
    pub behind_anchor: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SizingResult {
    pub v_eff: f64,
    pub f_star: f64,
    pub f_alloc: f64,
    pub contracts: i32,
    pub n_equity: i32,
    pub n_bp: i32,
    pub n_depth: i32,
}

#[derive(Debug, Clone)]
pub struct Position {
    pub entry_time: DateTimeEt,
    pub stage: SignalStage,
    pub direction: Direction,
    pub k1: f64,
    pub k2: f64,
    pub contracts: i32,
    pub entry_credit: f64,
    pub entry_fee_total: f64,
    pub tp_debit_limit: f64,
    pub sigma_med_at_entry: f64,
    pub vix_at_entry: Option<f64>,
    pub v_stage_at_entry: f64,
    pub breach_started_at: Option<DateTimeEt>,
    pub is_open: bool,
    pub exit_time: Option<DateTimeEt>,
    pub exit_reason: Option<ExitReason>,
    pub exit_debit: f64,
    pub exit_fee_total: f64,
    pub realized_pnl: f64,
}

impl Position {
    pub fn width(&self) -> f64 {
        self.k2 - self.k1
    }

    pub fn short_strike(&self) -> f64 {
        match self.direction {
            Direction::Yes => self.k2,
            Direction::No => self.k1,
        }
    }
}
