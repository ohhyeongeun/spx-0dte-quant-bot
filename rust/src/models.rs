//! Core domain models for the SPX 0DTE quant bot.

use chrono::{NaiveDate, NaiveDateTime};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Direction {
    /// S_t > S_open -> Bull Put Credit Spread (sell K2 put, buy K1 put)
    YES,
    /// S_t < S_open -> Bear Call Credit Spread (sell K1 call, buy K2 call)
    NO,
}

impl Direction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::YES => "YES",
            Self::NO => "NO",
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Direction {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "YES" => Ok(Self::YES),
            "NO" => Ok(Self::NO),
            other => Err(format!("Invalid direction '{other}'. Expected YES or NO.")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalStage {
    #[serde(rename = "US-TR")]
    UsTr,
    #[serde(rename = "US-BO")]
    UsBo,
    #[serde(rename = "US-CV")]
    UsCv,
}

impl SignalStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::UsTr => "US-TR",
            Self::UsBo => "US-BO",
            Self::UsCv => "US-CV",
        }
    }
}

impl fmt::Display for SignalStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MacroEventType {
    #[serde(rename = "EARLY_CLOSE")]
    EarlyClose,
    #[serde(rename = "FOMC")]
    Fomc,
    #[serde(rename = "CPI")]
    Cpi,
    #[serde(rename = "PPI")]
    Ppi,
    #[serde(rename = "NFP")]
    Nfp,
    #[serde(rename = "EX_DIVIDEND")]
    ExDividend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExitReason {
    #[serde(rename = "TAKE_PROFIT")]
    TakeProfit,
    #[serde(rename = "BREACH_SL")]
    BreachSl,
    #[serde(rename = "EOD_PIN_GUARD")]
    EodPinGuard,
    #[serde(rename = "MANDATORY_PRE_CLOSE")]
    MandatoryPreClose,
    #[serde(rename = "CASH_SETTLEMENT")]
    CashSettlement,
}

impl ExitReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TakeProfit => "TAKE_PROFIT",
            Self::BreachSl => "BREACH_SL",
            Self::EodPinGuard => "EOD_PIN_GUARD",
            Self::MandatoryPreClose => "MANDATORY_PRE_CLOSE",
            Self::CashSettlement => "CASH_SETTLEMENT",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bar15m {
    pub timestamp: NaiveDateTime,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl Bar15m {
    pub fn trading_date(&self) -> NaiveDate {
        self.timestamp.date()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        if self.direction == Direction::YES {
            self.k2
        } else {
            self.k1
        }
    }

    pub fn long_strike(&self) -> f64 {
        if self.direction == Direction::YES {
            self.k1
        } else {
            self.k2
        }
    }

    pub fn k_mid(&self) -> f64 {
        0.5 * (self.k1 + self.k2)
    }

    /// Immediate executable credit: Bid_short - Ask_long.
    pub fn credit_natural(&self) -> f64 {
        self.short_leg.bid - self.long_leg.ask
    }

    /// Mid-market combo credit.
    pub fn credit_mid(&self) -> f64 {
        self.short_leg.mid() - self.long_leg.mid()
    }

    /// Best passive credit: Ask_short - Bid_long.
    pub fn combo_ask_credit(&self) -> f64 {
        self.short_leg.ask - self.long_leg.bid
    }

    /// Eq. (12): ((Ask_s - Bid_s) + (Ask_l - Bid_l)) / W.
    pub fn norm_spread(&self) -> f64 {
        (self.short_leg.spread() + self.long_leg.spread()) / self.width()
    }

    /// Eq. (12): min(BidSz_s, AskSz_l).
    pub fn min_top_size(&self) -> i32 {
        self.short_leg.bid_size.min(self.long_leg.ask_size)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizingResult {
    pub v_eff: f64,
    pub f_star: f64,
    pub f_alloc: f64,
    pub contracts: i32,
    pub n_equity: i32,
    pub n_bp: i32,
    pub n_depth: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub entry_time: NaiveDateTime,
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
    pub breach_started_at: Option<NaiveDateTime>,
    pub is_open: bool,
    pub exit_time: Option<NaiveDateTime>,
    pub exit_reason: Option<ExitReason>,
    pub exit_debit: f64,
    pub exit_fee_total: f64,
    pub realized_pnl: f64,
    pub metadata: BTreeMap<String, f64>,
}

impl Position {
    pub fn width(&self) -> f64 {
        self.k2 - self.k1
    }

    pub fn short_strike(&self) -> f64 {
        if self.direction == Direction::YES {
            self.k2
        } else {
            self.k1
        }
    }

    pub fn max_risk_dollars(&self) -> f64 {
        self.contracts as f64 * 100.0 * (self.width() - self.entry_credit) + self.entry_fee_total
    }
}
