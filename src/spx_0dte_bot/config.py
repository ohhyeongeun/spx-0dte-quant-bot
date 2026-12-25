"""Configuration dataclasses for the SPX 0DTE quant bot specification."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from typing import Tuple


@dataclass(frozen=True)
class ProductConfig:
    """Section 1: Product definition and transaction cost normalization."""

    symbol: str = "SPX"
    is_cash_settled: bool = True  # False for individual stocks/ETFs (must close before EOD)
    block_ex_dividend: bool = False  # True for physically settled equities/ETFs
    contract_multiplier: int = 100
    strike_step: float = 5.0
    fee_per_leg: float = 1.25  # Broker + Cboe index fee + OCC combined ($/leg)
    max_roundtrip_fee_ratio: float = 0.008  # Eq. (3): 4 * f_leg / (100 * W) <= 0.008
    candidate_widths: Tuple[float, ...] = (10.0, 15.0, 20.0, 25.0)
    tick_size_below_3: float = 0.05
    tick_size_at_or_above_3: float = 0.10


@dataclass(frozen=True)
class VolatilityConfig:
    """Section 2: Volatility estimation and intraday variance clock."""

    trading_days_per_year: int = 252
    bars_per_day: int = 26  # 09:30 - 16:00 ET in 15-minute bars (390 min)
    ewma_lambda: float = 0.94
    ewma_lookback_days: int = 7  # 7 trading days = 182 bars
    gk_lookback_bars: int = 6  # 6 x 15m = 90 minutes
    gk_var_floor: float = 1e-10
    vix1d_floor_alpha: float = 0.825  # alpha_1 in [0.80, 0.85]
    atm_iv_floor_alpha: float = 0.825  # alpha_2 in [0.80, 0.85]
    vix1d_vix_inversion_threshold: float = 1.25
    vix9d_vix_inversion_threshold: float = 1.15
    term_structure_kelly_cut: float = 0.50
    variance_clock_lookback_days: int = 180
    min_remaining_variance_fraction: float = 1e-6

    @property
    def bars_per_year(self) -> int:
        return self.trading_days_per_year * self.bars_per_day


@dataclass(frozen=True)
class PricingConfig:
    """Section 3: Asymmetric fat-tail probability and vertical spread valuation."""

    pinning_d2_threshold: float = 0.45
    pinning_shrinkage: float = 0.88
    normal_tail_weight: float = 0.70
    student_t_tail_weight: float = 0.30
    nu_down: float = 4.0  # Bull Put (K < S_t), spec range [3.5, 4.5]
    nu_up: float = 7.0  # Bear Call (K > S_t), spec range [6.0, 8.0]


@dataclass(frozen=True)
class SignalConfig:
    """Section 4: Entry signals (Table 1) and liquidity gate (Eq. 12)."""

    # Common liquidity gate Eq. (12)
    max_norm_spread: float = 0.04
    min_top_of_book_size: int = 10

    # Stage 1: US-TR (Trend Continuation)
    tr_start: time = time(10, 45)
    tr_end: time = time(14, 0)
    tr_pbs_min: float = 0.65
    tr_pbs_max: float = 0.88
    tr_min_edge: float = 0.035  # * [0.030, 0.040]
    tr_min_er: float = 0.38
    tr_min_same_side: float = 0.80
    tr_beta: float = 0.015  # * [0, 0.030]
    tr_vstage_cap: float = 0.97

    # Stage 2: US-BO (Opening Breakout)
    bo_start: time = time(10, 0)
    bo_end: time = time(11, 30)
    bo_pbs_min: float = 0.62
    bo_pbs_max: float = 0.85
    bo_min_edge: float = 0.028  # * [0.025, 0.032]
    bo_min_rvol_tod: float = 1.25
    bo_min_abs_ret30m: float = 0.0018
    bo_sigma_day_mult: float = 0.20
    bo_min_er: float = 0.25
    bo_min_same_side: float = 0.60
    bo_beta: float = 0.010  # * [0, 0.020]
    bo_vstage_cap: float = 0.95

    # Stage 3: US-CV (Late Convergence)
    cv_start: time = time(13, 30)
    cv_end: time = time(15, 0)
    cv_pbs_min: float = 0.80
    cv_pbs_max: float = 0.93
    cv_min_edge: float = 0.027  # * [0.025, 0.030]
    cv_max_rho_sigma: float = 1.10
    cv_short_vol_weight: float = 0.60
    cv_med_vol_weight: float = 0.40

    max_entries_per_day: int = 1


@dataclass(frozen=True)
class SizingConfig:
    """Section 5.1: Conservative discrete Kelly sizing."""

    e_max: float = 0.07  # [0.06, 0.08]
    kelly_kappa: float = 0.30  # [0.25, 0.35]
    f_max: float = 0.12  # [0.10, 0.15]
    depth_participation: float = 0.25  # N_depth = floor(0.25 * min(BidSz_s, AskSz_l))


@dataclass(frozen=True)
class ExecutionConfig:
    """Section 5.2: Atomic multi-leg execution on Cboe COB."""

    ioc_max_norm_combo_spread: float = 0.008
    ioc_pbs_buffer: float = 0.015
    ioc_natural_edge_buffer: float = 0.010
    reprice_interval_seconds: int = 30
    max_reprice_steps: int = 3  # 2-3 steps of 1 tick
    order_ttl_seconds: int = 240  # 180-300s
    pbs_breach_tolerance: float = 0.012
    edge_breach_tolerance: float = 0.006
    er_breach_tolerance: float = 0.03
    soft_breach_confirm_seconds: int = 15
    cancel_cooldown_seconds: int = 60
    partial_fill_replenish_threshold: float = 0.50
    max_replenish_attempts: int = 1


@dataclass(frozen=True)
class ExitConfig:
    """Section 5.3: Exit rules (TP, Breach SL, EOD Pin Guard)."""

    theta_tp: float = 0.945  # [0.93, 0.96]
    tp_cash_settle_fee_mult: float = 3.0  # Debit_TP * 100 <= 3 * f_leg
    tp_cash_settle_sigma_mult: float = 3.0  # |S_t - K_short| >= 3 * sigma_rem * S_t
    breach_daily_sigma_mult: float = 0.15
    breach_min_pct: float = 0.0010
    breach_max_pct: float = 0.0035
    breach_confirm_seconds: int = 240  # T_sl = 3-5 min (180-300s)
    breach_max_norm_spread: float = 0.08
    breach_min_recovery_width_ratio: float = 0.05
    eod_guard_time: time = time(15, 50)
    eod_pin_width_mult: float = 1.5
    eod_pin_spot_pct: float = 0.0035


@dataclass(frozen=True)
class MacroCalendarConfig:
    """Section 2: Macro event trading restrictions (all times ET)."""

    fomc_block_start: time = time(10, 0)
    fomc_block_end: time = time(14, 45)
    macro_release_entry_start: time = time(10, 30)  # CPI, PPI, NFP (08:30 ET release)


@dataclass(frozen=True)
class StrategyConfig:
    """Top-level configuration aggregating all sections of the specification."""

    product: ProductConfig = field(default_factory=ProductConfig)
    volatility: VolatilityConfig = field(default_factory=VolatilityConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    sizing: SizingConfig = field(default_factory=SizingConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    exits: ExitConfig = field(default_factory=ExitConfig)
    macro: MacroCalendarConfig = field(default_factory=MacroCalendarConfig)

    @classmethod
    def for_preset(cls, preset: str) -> "StrategyConfig":
        """Build a StrategyConfig preset informed by the author's Q&A notes.

        Supported presets:
        - "spx": Cboe SPX 0DTE ($15k+ recommended, 10-15pt+ widths, cash-settled)
        - "xsp": Cboe Mini-SPX XSP 0DTE ($5k+ recommended, 3-4pt widths, cash-settled)
        - "equity": Physically settled 0DTE ETF/stock (e.g. SPYM/SPY; mandatory pre-close
          exit and ex-dividend day blackout)
        - "btc": Crypto BTC daily/0DTE options (cash-settled, wider strike steps)
        """
        key = preset.strip().lower()
        if key == "spx":
            return cls()
        if key == "xsp":
            return cls(
                product=ProductConfig(
                    symbol="XSP",
                    is_cash_settled=True,
                    block_ex_dividend=False,
                    contract_multiplier=100,
                    strike_step=1.0,
                    fee_per_leg=0.65,
                    max_roundtrip_fee_ratio=0.010,
                    candidate_widths=(3.0, 4.0, 5.0),
                    tick_size_below_3=0.01,
                    tick_size_at_or_above_3=0.05,
                )
            )
        if key in ("equity", "spym", "spy"):
            return cls(
                product=ProductConfig(
                    symbol=key.upper(),
                    is_cash_settled=False,
                    block_ex_dividend=True,
                    contract_multiplier=100,
                    strike_step=1.0,
                    fee_per_leg=0.65,
                    max_roundtrip_fee_ratio=0.010,
                    candidate_widths=(3.0, 5.0, 10.0),
                    tick_size_below_3=0.01,
                    tick_size_at_or_above_3=0.05,
                )
            )
        if key == "btc":
            return cls(
                product=ProductConfig(
                    symbol="BTC",
                    is_cash_settled=True,
                    block_ex_dividend=False,
                    contract_multiplier=1,
                    strike_step=500.0,
                    fee_per_leg=1.0,
                    max_roundtrip_fee_ratio=0.008,
                    candidate_widths=(500.0, 1000.0, 1500.0, 2000.0),
                    tick_size_below_3=1.0,
                    tick_size_at_or_above_3=5.0,
                )
            )
        raise ValueError(f"Unknown preset '{preset}'. Choose from: spx, xsp, equity, btc.")
