//! Configuration structs for the SPX 0DTE quant bot specification.

use chrono::NaiveTime;
use serde::{Deserialize, Serialize};

fn hms(h: u32, m: u32) -> NaiveTime {
    NaiveTime::from_hms_opt(h, m, 0).expect("valid time")
}

/// Section 1: Product definition and transaction cost normalization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProductConfig {
    pub symbol: String,
    pub is_cash_settled: bool,
    pub block_ex_dividend: bool,
    pub contract_multiplier: u32,
    pub strike_step: f64,
    pub fee_per_leg: f64,
    pub max_roundtrip_fee_ratio: f64,
    pub candidate_widths: Vec<f64>,
    pub tick_size_below_3: f64,
    pub tick_size_at_or_above_3: f64,
}

impl Default for ProductConfig {
    fn default() -> Self {
        Self {
            symbol: "SPX".into(),
            is_cash_settled: true,
            block_ex_dividend: false,
            contract_multiplier: 100,
            strike_step: 5.0,
            fee_per_leg: 1.25,
            max_roundtrip_fee_ratio: 0.008,
            candidate_widths: vec![10.0, 15.0, 20.0, 25.0],
            tick_size_below_3: 0.05,
            tick_size_at_or_above_3: 0.10,
        }
    }
}

/// Section 2: Volatility estimation and intraday variance clock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolatilityConfig {
    pub trading_days_per_year: u32,
    pub bars_per_day: usize,
    pub ewma_lambda: f64,
    pub ewma_lookback_days: usize,
    pub gk_lookback_bars: usize,
    pub gk_var_floor: f64,
    pub vix1d_floor_alpha: f64,
    pub atm_iv_floor_alpha: f64,
    pub vix1d_vix_inversion_threshold: f64,
    pub vix9d_vix_inversion_threshold: f64,
    pub term_structure_kelly_cut: f64,
    pub variance_clock_lookback_days: usize,
    pub min_remaining_variance_fraction: f64,
}

impl Default for VolatilityConfig {
    fn default() -> Self {
        Self {
            trading_days_per_year: 252,
            bars_per_day: 26,
            ewma_lambda: 0.94,
            ewma_lookback_days: 7,
            gk_lookback_bars: 6,
            gk_var_floor: 1e-10,
            vix1d_floor_alpha: 0.825,
            atm_iv_floor_alpha: 0.825,
            vix1d_vix_inversion_threshold: 1.25,
            vix9d_vix_inversion_threshold: 1.15,
            term_structure_kelly_cut: 0.50,
            variance_clock_lookback_days: 180,
            min_remaining_variance_fraction: 1e-6,
        }
    }
}

impl VolatilityConfig {
    pub fn bars_per_year(&self) -> usize {
        self.trading_days_per_year as usize * self.bars_per_day
    }
}

/// Section 3: Asymmetric fat-tail probability and vertical spread valuation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PricingConfig {
    pub pinning_d2_threshold: f64,
    pub pinning_shrinkage: f64,
    pub normal_tail_weight: f64,
    pub student_t_tail_weight: f64,
    pub nu_down: f64,
    pub nu_up: f64,
}

impl Default for PricingConfig {
    fn default() -> Self {
        Self {
            pinning_d2_threshold: 0.45,
            pinning_shrinkage: 0.88,
            normal_tail_weight: 0.70,
            student_t_tail_weight: 0.30,
            nu_down: 4.0,
            nu_up: 7.0,
        }
    }
}

/// Section 4: Entry signals (Table 1) and liquidity gate (Eq. 12).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalConfig {
    pub max_norm_spread: f64,
    pub min_top_of_book_size: i32,

    // Stage 1: US-TR
    pub tr_start: NaiveTime,
    pub tr_end: NaiveTime,
    pub tr_pbs_min: f64,
    pub tr_pbs_max: f64,
    pub tr_min_edge: f64,
    pub tr_min_er: f64,
    pub tr_min_same_side: f64,
    pub tr_beta: f64,
    pub tr_vstage_cap: f64,

    // Stage 2: US-BO
    pub bo_start: NaiveTime,
    pub bo_end: NaiveTime,
    pub bo_pbs_min: f64,
    pub bo_pbs_max: f64,
    pub bo_min_edge: f64,
    pub bo_min_rvol_tod: f64,
    pub bo_min_abs_ret30m: f64,
    pub bo_sigma_day_mult: f64,
    pub bo_min_er: f64,
    pub bo_min_same_side: f64,
    pub bo_beta: f64,
    pub bo_vstage_cap: f64,

    // Stage 3: US-CV
    pub cv_start: NaiveTime,
    pub cv_end: NaiveTime,
    pub cv_pbs_min: f64,
    pub cv_pbs_max: f64,
    pub cv_min_edge: f64,
    pub cv_max_rho_sigma: f64,
    pub cv_short_vol_weight: f64,
    pub cv_med_vol_weight: f64,

    pub max_entries_per_day: usize,
}

impl Default for SignalConfig {
    fn default() -> Self {
        Self {
            max_norm_spread: 0.04,
            min_top_of_book_size: 10,
            tr_start: hms(10, 45),
            tr_end: hms(14, 0),
            tr_pbs_min: 0.65,
            tr_pbs_max: 0.88,
            tr_min_edge: 0.035,
            tr_min_er: 0.38,
            tr_min_same_side: 0.80,
            tr_beta: 0.015,
            tr_vstage_cap: 0.97,
            bo_start: hms(10, 0),
            bo_end: hms(11, 30),
            bo_pbs_min: 0.62,
            bo_pbs_max: 0.85,
            bo_min_edge: 0.028,
            bo_min_rvol_tod: 1.25,
            bo_min_abs_ret30m: 0.0018,
            bo_sigma_day_mult: 0.20,
            bo_min_er: 0.25,
            bo_min_same_side: 0.60,
            bo_beta: 0.010,
            bo_vstage_cap: 0.95,
            cv_start: hms(13, 30),
            cv_end: hms(15, 0),
            cv_pbs_min: 0.80,
            cv_pbs_max: 0.93,
            cv_min_edge: 0.027,
            cv_max_rho_sigma: 1.10,
            cv_short_vol_weight: 0.60,
            cv_med_vol_weight: 0.40,
            max_entries_per_day: 1,
        }
    }
}

/// Section 5.1: Conservative discrete Kelly sizing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SizingConfig {
    pub e_max: f64,
    pub kelly_kappa: f64,
    pub f_max: f64,
    pub depth_participation: f64,
}

impl Default for SizingConfig {
    fn default() -> Self {
        Self {
            e_max: 0.07,
            kelly_kappa: 0.30,
            f_max: 0.12,
            depth_participation: 0.25,
        }
    }
}

/// Section 5.2: Atomic multi-leg execution on Cboe COB.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionConfig {
    pub ioc_max_norm_combo_spread: f64,
    pub ioc_pbs_buffer: f64,
    pub ioc_natural_edge_buffer: f64,
    pub reprice_interval_seconds: i64,
    pub max_reprice_steps: u32,
    pub order_ttl_seconds: i64,
    pub pbs_breach_tolerance: f64,
    pub edge_breach_tolerance: f64,
    pub er_breach_tolerance: f64,
    pub soft_breach_confirm_seconds: i64,
    pub cancel_cooldown_seconds: i64,
    pub partial_fill_replenish_threshold: f64,
    pub max_replenish_attempts: u32,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            ioc_max_norm_combo_spread: 0.008,
            ioc_pbs_buffer: 0.015,
            ioc_natural_edge_buffer: 0.010,
            reprice_interval_seconds: 30,
            max_reprice_steps: 3,
            order_ttl_seconds: 240,
            pbs_breach_tolerance: 0.012,
            edge_breach_tolerance: 0.006,
            er_breach_tolerance: 0.03,
            soft_breach_confirm_seconds: 15,
            cancel_cooldown_seconds: 60,
            partial_fill_replenish_threshold: 0.50,
            max_replenish_attempts: 1,
        }
    }
}

/// Section 5.3: Exit rules (TP, Breach SL, EOD Pin Guard).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExitConfig {
    pub theta_tp: f64,
    pub tp_cash_settle_fee_mult: f64,
    pub tp_cash_settle_sigma_mult: f64,
    pub breach_daily_sigma_mult: f64,
    pub breach_min_pct: f64,
    pub breach_max_pct: f64,
    pub breach_confirm_seconds: i64,
    pub breach_max_norm_spread: f64,
    pub breach_min_recovery_width_ratio: f64,
    pub eod_guard_time: NaiveTime,
    pub eod_pin_width_mult: f64,
    pub eod_pin_spot_pct: f64,
}

impl Default for ExitConfig {
    fn default() -> Self {
        Self {
            theta_tp: 0.945,
            tp_cash_settle_fee_mult: 3.0,
            tp_cash_settle_sigma_mult: 3.0,
            breach_daily_sigma_mult: 0.15,
            breach_min_pct: 0.0010,
            breach_max_pct: 0.0035,
            breach_confirm_seconds: 240,
            breach_max_norm_spread: 0.08,
            breach_min_recovery_width_ratio: 0.05,
            eod_guard_time: hms(15, 50),
            eod_pin_width_mult: 1.5,
            eod_pin_spot_pct: 0.0035,
        }
    }
}

/// Section 2: Macro event trading restrictions (all times ET).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroCalendarConfig {
    pub fomc_block_start: NaiveTime,
    pub fomc_block_end: NaiveTime,
    pub macro_release_entry_start: NaiveTime,
}

impl Default for MacroCalendarConfig {
    fn default() -> Self {
        Self {
            fomc_block_start: hms(10, 0),
            fomc_block_end: hms(14, 45),
            macro_release_entry_start: hms(10, 30),
        }
    }
}

/// Top-level configuration aggregating all sections of the specification.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StrategyConfig {
    pub product: ProductConfig,
    pub volatility: VolatilityConfig,
    pub pricing: PricingConfig,
    pub signals: SignalConfig,
    pub sizing: SizingConfig,
    pub execution: ExecutionConfig,
    pub exits: ExitConfig,
    pub macro_cal: MacroCalendarConfig,
}

impl StrategyConfig {
    /// Build a `StrategyConfig` preset: `spx`, `xsp`, `equity` (`spym`/`spy`), `btc`.
    pub fn for_preset(preset: &str) -> Result<Self, String> {
        let key = preset.trim().to_ascii_lowercase();
        match key.as_str() {
            "spx" => Ok(Self::default()),
            "xsp" => Ok(Self {
                product: ProductConfig {
                    symbol: "XSP".into(),
                    is_cash_settled: true,
                    block_ex_dividend: false,
                    contract_multiplier: 100,
                    strike_step: 1.0,
                    fee_per_leg: 0.65,
                    max_roundtrip_fee_ratio: 0.010,
                    candidate_widths: vec![3.0, 4.0, 5.0],
                    tick_size_below_3: 0.01,
                    tick_size_at_or_above_3: 0.05,
                },
                ..Self::default()
            }),
            "equity" | "spym" | "spy" => Ok(Self {
                product: ProductConfig {
                    symbol: key.to_ascii_uppercase(),
                    is_cash_settled: false,
                    block_ex_dividend: true,
                    contract_multiplier: 100,
                    strike_step: 1.0,
                    fee_per_leg: 0.65,
                    max_roundtrip_fee_ratio: 0.010,
                    candidate_widths: vec![3.0, 5.0, 10.0],
                    tick_size_below_3: 0.01,
                    tick_size_at_or_above_3: 0.05,
                },
                ..Self::default()
            }),
            "btc" => Ok(Self {
                product: ProductConfig {
                    symbol: "BTC".into(),
                    is_cash_settled: true,
                    block_ex_dividend: false,
                    contract_multiplier: 1,
                    strike_step: 500.0,
                    fee_per_leg: 1.0,
                    max_roundtrip_fee_ratio: 0.008,
                    candidate_widths: vec![500.0, 1000.0, 1500.0, 2000.0],
                    tick_size_below_3: 1.0,
                    tick_size_at_or_above_3: 5.0,
                },
                ..Self::default()
            }),
            _ => Err(format!(
                "Unknown preset '{preset}'. Choose from: spx, xsp, equity, btc."
            )),
        }
    }
}
