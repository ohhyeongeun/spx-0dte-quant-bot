"""Comprehensive unit and integration tests for spx_0dte_bot."""

from __future__ import annotations

import math
import unittest
from datetime import date, datetime, time, timedelta

from spx_0dte_bot.backtest import (
    brier_score,
    calibration_bins,
    generate_synthetic_option_chain,
    max_drawdown_pct,
    run_synthetic_demo_backtest,
)
from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.execution import (
    OrderStyle,
    WorkingComboOrder,
    WorkingOrderAction,
    build_entry_order_plan,
    can_replenish_partial_fill,
    close_position,
    compute_breach_distance,
    compute_tp_debit_limit,
    evaluate_exit_decision,
    evaluate_working_order,
    is_in_eod_pin_zone,
    settle_position_at_expiry,
)
from spx_0dte_bot.models import (
    Bar15m,
    Direction,
    ExitReason,
    MacroEventType,
    OptionQuote,
    Position,
    SignalStage,
    VerticalSpreadCandidate,
)
from spx_0dte_bot.pricing import (
    effective_cost,
    fat_tail_prob_above,
    norm_cdf,
    normalized_market_cost,
    normalized_payoff,
    satisfies_min_width,
    unit_variance_student_t_cdf,
    vertical_spread_true_value,
)
from spx_0dte_bot.signals import (
    compute_intraday_features,
    evaluate_entry_cascade,
    expected_log_growth,
)
from spx_0dte_bot.sizing import compute_position_size, minimum_capital_table
from spx_0dte_bot.tuner import tune_table1_parameters
from spx_0dte_bot.volatility import (
    build_volatility_snapshot,
    default_u_shaped_weights,
    effective_variance_tau,
    estimate_ewma_medium_vol,
    estimate_garman_klass_short_vol,
    is_macro_blocked,
    is_term_structure_inverted,
)


def _make_sample_bars(n_days: int = 3, base_price: float = 6000.0) -> list[Bar15m]:
    bars: list[Bar15m] = []
    d = date(2025, 2, 3)
    price = base_price
    for day_idx in range(n_days):
        cur_date = d + timedelta(days=day_idx)
        for b in range(26):
            mins = 9 * 60 + 30 + (b + 1) * 15
            ts = datetime.combine(cur_date, time(mins // 60, mins % 60))
            o = price
            c = o * (1.0 + (0.0006 if (b % 2 == 0) else -0.0004))
            h = max(o, c) * 1.0005
            l = min(o, c) * 0.9995
            bars.append(Bar15m(timestamp=ts, open=o, high=h, low=l, close=c, volume=100_000.0))
            price = c
    return bars


class TestPricingAndCosts(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = StrategyConfig()

    def test_spec_section1_worked_example(self) -> None:
        # Spec example: 5950/5940 Bull Put (W=10), Cr=$1.50, f_leg=$1.25
        # => p_mkt = 0.850, round-trip fee = 0.005, c = 0.855
        p_mkt = normalized_market_cost(credit=1.50, width=10.0)
        c_rt = effective_cost(credit=1.50, width=10.0, product_cfg=self.cfg.product, include_exit_fee=True)
        c_expiry = effective_cost(credit=1.50, width=10.0, product_cfg=self.cfg.product, include_exit_fee=False)
        self.assertAlmostEqual(p_mkt, 0.850, places=6)
        self.assertAlmostEqual(c_rt, 0.855, places=6)
        self.assertAlmostEqual(c_expiry, 0.8525, places=6)

    def test_min_width_condition_eq3(self) -> None:
        self.assertFalse(satisfies_min_width(5.0, self.cfg.product))
        self.assertTrue(satisfies_min_width(10.0, self.cfg.product))
        self.assertTrue(satisfies_min_width(25.0, self.cfg.product))

    def test_payoff_eq1(self) -> None:
        self.assertEqual(normalized_payoff(5960.0, 5940.0, 5950.0, Direction.YES), 1.0)
        self.assertEqual(normalized_payoff(5930.0, 5940.0, 5950.0, Direction.YES), 0.0)
        self.assertAlmostEqual(normalized_payoff(5945.0, 5940.0, 5950.0, Direction.YES), 0.5)
        self.assertAlmostEqual(normalized_payoff(5945.0, 5940.0, 5950.0, Direction.NO), 0.5)

    def test_unit_variance_student_t_properties(self) -> None:
        self.assertAlmostEqual(unit_variance_student_t_cdf(0.0, 4.0), 0.5, places=10)
        for z in (0.5, 1.5, 2.5):
            self.assertAlmostEqual(
                unit_variance_student_t_cdf(-z, 4.5),
                1.0 - unit_variance_student_t_cdf(z, 4.5),
                places=10,
            )
        # As nu -> large, approaches standard normal CDF
        self.assertAlmostEqual(
            unit_variance_student_t_cdf(1.64485, 500.0),
            norm_cdf(1.64485),
            places=3,
        )

    def test_asymmetric_fat_tail_and_simpson_eq9_eq10(self) -> None:
        tau = 0.5 / 252.0
        # Downside strike (nu_down=4) vs symmetric upside strike (nu_up=7)
        p_down = fat_tail_prob_above(6000.0, 5900.0, 0.18, tau, self.cfg.pricing)
        p_up = fat_tail_prob_above(6000.0, 6100.0, 0.18, tau, self.cfg.pricing)
        self.assertGreater(p_down, 0.90)
        self.assertLess(p_up, 0.10)

        v_yes = vertical_spread_true_value(
            6000.0, 5940.0, 5950.0, 0.18, tau, Direction.YES, self.cfg.pricing
        )
        v_no = vertical_spread_true_value(
            6000.0, 5940.0, 5950.0, 0.18, tau, Direction.NO, self.cfg.pricing
        )
        self.assertAlmostEqual(v_yes + v_no, 1.0, places=12)


class TestVolatilityAndMacro(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = StrategyConfig()

    def test_ewma_excludes_overnight_gaps(self) -> None:
        bars_normal = _make_sample_bars(n_days=2, base_price=6000.0)
        # Create identical bars but inject a massive 10% overnight gap on day 2
        bars_gapped = []
        for b in bars_normal:
            if b.trading_date == date(2025, 2, 4):
                bars_gapped.append(
                    Bar15m(
                        timestamp=b.timestamp,
                        open=b.open * 1.10,
                        high=b.high * 1.10,
                        low=b.low * 1.10,
                        close=b.close * 1.10,
                        volume=b.volume,
                    )
                )
            else:
                bars_gapped.append(b)

        v1 = estimate_ewma_medium_vol(bars_normal, self.cfg.volatility)
        v2 = estimate_ewma_medium_vol(bars_gapped, self.cfg.volatility)
        self.assertAlmostEqual(v1, v2, places=10)

    def test_garman_klass_and_floor_fallback(self) -> None:
        bars = _make_sample_bars(n_days=2)
        gk = estimate_garman_klass_short_vol(bars, self.cfg.volatility)
        self.assertGreater(gk, 0.0)

        # With high VIX1D, floor overrides realized vol
        snap_floored = build_volatility_snapshot(
            current_time=time(11, 0),
            completed_bars=bars,
            vol_cfg=self.cfg.volatility,
            vix=16.0,
            vix1d=25.0,
            atm_iv_0dte=24.0,
        )
        self.assertAlmostEqual(snap_floored.sigma_floor, 0.825 * 0.25, places=6)
        self.assertGreaterEqual(snap_floored.sigma_med, snap_floored.sigma_floor)
        self.assertTrue(snap_floored.term_structure_inverted)  # 25/16 = 1.5625 > 1.25

        # Feed outage fallback (all IV feeds None)
        snap_fallback = build_volatility_snapshot(
            current_time=time(11, 0),
            completed_bars=bars,
            vol_cfg=self.cfg.volatility,
        )
        self.assertEqual(snap_fallback.sigma_floor, 0.0)
        self.assertAlmostEqual(snap_fallback.sigma_med, snap_fallback.sigma_med_raw, places=10)

    def test_variance_clock_boundaries_eq7(self) -> None:
        w = default_u_shaped_weights(26)
        self.assertAlmostEqual(sum(w), 1.0, places=12)
        tau_open = effective_variance_tau(time(9, 30), w, self.cfg.volatility)
        tau_close = effective_variance_tau(time(16, 0), w, self.cfg.volatility)
        self.assertAlmostEqual(tau_open, 1.0 / 252.0, places=10)
        self.assertAlmostEqual(tau_close, 1e-6 / 252.0, places=12)

    def test_macro_calendar_blackouts(self) -> None:
        d = date(2025, 3, 19)
        self.assertTrue(
            is_macro_blocked(datetime.combine(d, time(11, 0)), [MacroEventType.EARLY_CLOSE], self.cfg.macro)
        )
        self.assertTrue(
            is_macro_blocked(datetime.combine(d, time(13, 0)), [MacroEventType.FOMC], self.cfg.macro)
        )
        self.assertFalse(
            is_macro_blocked(
                datetime.combine(d, time(14, 50)),
                [MacroEventType.FOMC],
                self.cfg.macro,
                stage=SignalStage.US_CV,
            )
        )
        self.assertTrue(
            is_macro_blocked(datetime.combine(d, time(10, 15)), [MacroEventType.CPI], self.cfg.macro)
        )
        self.assertFalse(
            is_macro_blocked(datetime.combine(d, time(10, 30)), [MacroEventType.CPI], self.cfg.macro)
        )
        self.assertTrue(is_term_structure_inverted(0.15, None, 0.18, self.cfg.volatility))


class TestSignalsSizingExecutionExits(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = StrategyConfig()

    def test_expected_log_growth_eq13(self) -> None:
        g_pos = expected_log_growth(v_stage=0.90, c=0.85, f=0.10)
        self.assertGreater(g_pos, 0.0)

    def test_table2_minimum_capital(self) -> None:
        rows = minimum_capital_table(self.cfg, p_mkt=0.85)
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(rows[0]["max_risk_per_contract"], 850.0, places=2)
        self.assertAlmostEqual(rows[0]["min_capital_f10"], 8500.0, places=2)
        self.assertAlmostEqual(rows[3]["max_risk_per_contract"], 2125.0, places=2)

    def test_kelly_sizing_no_rounding_up_and_inversion_cut(self) -> None:
        bars = _make_sample_bars(n_days=2)
        snap = build_volatility_snapshot(
            current_time=time(11, 15),
            completed_bars=bars,
            vol_cfg=self.cfg.volatility,
            vix=0.16,
            vix1d=0.16,
            atm_iv_0dte=0.18,
        )
        # Build a strong uptrend day so US-TR triggers
        today_bars = []
        s_open = 6000.0
        px = s_open
        for i in range(6):
            ts = datetime(2025, 2, 5, 9, 45) + timedelta(minutes=15 * i)
            o = px
            c = px + 4.5
            today_bars.append(Bar15m(ts, o, c + 0.5, o - 0.5, c, 120_000.0))
            px = c

        chain = generate_synthetic_option_chain(
            spot=px,
            iv_atm=0.24,
            tau_wall=snap.tau_wall,
            skew_put_boost=0.55,
            spread_width_pct=0.02,
        )
        scored = evaluate_entry_cascade(
            current_dt=datetime(2025, 2, 5, 11, 15),
            s_open=s_open,
            spot=px,
            today_completed_bars=today_bars,
            option_chain=chain,
            vol_snapshot=snap,
            cfg=self.cfg,
            vwap=s_open + 10.0,
            volume_30m=250_000.0,
            avg_volume_30m_tod_20d=200_000.0,
        )
        self.assertIsNotNone(scored)
        assert scored is not None
        self.assertEqual(scored.stage, SignalStage.US_TR)

        # Tiny equity -> N=0 (must NOT round up to 1)
        tiny = compute_position_size(scored, equity=500.0, buying_power=1000.0, cfg=self.cfg)
        self.assertEqual(tiny.contracts, 0)

        # Sufficient equity -> positive contracts; inverted term structure halves f_alloc
        normal = compute_position_size(scored, equity=50_000.0, buying_power=100_000.0, cfg=self.cfg)
        inv = compute_position_size(
            scored, equity=50_000.0, buying_power=100_000.0, cfg=self.cfg, term_structure_inverted=True
        )
        self.assertGreater(normal.contracts, 0)
        self.assertLessEqual(inv.f_alloc, normal.f_alloc)

    def test_working_order_state_machine_and_replenish(self) -> None:
        t0 = datetime(2025, 2, 5, 11, 0, 0)
        order = WorkingComboOrder(
            created_at=t0,
            last_reprice_at=t0,
            stage=SignalStage.US_TR,
            direction=Direction.YES,
            k1=5940.0,
            k2=5950.0,
            target_contracts=4,
            filled_contracts=1,
            current_limit_credit=1.50,
            min_acceptable_credit=1.35,
        )
        # Reprice after 30s
        action, new_px = evaluate_working_order(
            order, t0 + timedelta(seconds=30), Direction.YES, 0.78, 0.045, 0.45, self.cfg
        )
        self.assertEqual(action, WorkingOrderAction.REPRICE)
        self.assertAlmostEqual(new_px, 1.45, places=4)

        # Soft breach < 15s holds; >= 15s cancels
        action1, _ = evaluate_working_order(
            order, t0 + timedelta(seconds=40), Direction.YES, 0.60, 0.045, 0.45, self.cfg
        )
        self.assertEqual(action1, WorkingOrderAction.HOLD)
        action2, _ = evaluate_working_order(
            order, t0 + timedelta(seconds=56), Direction.YES, 0.60, 0.045, 0.45, self.cfg
        )
        self.assertEqual(action2, WorkingOrderAction.CANCEL_SOFT_BREACH)

        # Direction reversal cancels immediately
        action3, _ = evaluate_working_order(
            order, t0 + timedelta(seconds=60), Direction.NO, 0.78, 0.045, 0.45, self.cfg
        )
        self.assertEqual(action3, WorkingOrderAction.CANCEL_DIRECTION_REVERSAL)

        # <50% filled allows 1 replenish
        self.assertTrue(can_replenish_partial_fill(order, self.cfg))

    def test_exits_tp_breach_eod_and_settlement(self) -> None:
        tp_debit = compute_tp_debit_limit(10.0, self.cfg)
        self.assertAlmostEqual(tp_debit, 0.55, places=4)

        delta = compute_breach_distance(0.18, self.cfg)
        self.assertTrue(0.0010 <= delta <= 0.0035)

        pos = Position(
            entry_time=datetime(2025, 2, 5, 11, 0),
            stage=SignalStage.US_TR,
            direction=Direction.YES,
            k1=5940.0,
            k2=5950.0,
            contracts=1,
            entry_credit=1.50,
            entry_fee_total=2.50,
            tp_debit_limit=tp_debit,
            sigma_med_at_entry=0.18,
        )
        self.assertTrue(is_in_eod_pin_zone(5955.0, pos, self.cfg))
        self.assertFalse(is_in_eod_pin_zone(6000.0, pos, self.cfg))

        # Cash settlement at 6000 -> full credit kept, 0 exit fee
        pnl = settle_position_at_expiry(pos, 6000.0, datetime(2025, 2, 5, 16, 0), self.cfg)
        self.assertAlmostEqual(pnl, 150.0 - 2.50, places=4)
        self.assertEqual(pos.exit_reason, ExitReason.CASH_SETTLEMENT)
        self.assertEqual(pos.exit_fee_total, 0.0)


class TestBacktestAndValidationMetrics(unittest.TestCase):
    def test_brier_and_mdd(self) -> None:
        self.assertAlmostEqual(brier_score([0.8, 0.9], [1.0, 1.0]), 0.025, places=6)
        bins = calibration_bins([0.82, 0.88, 0.25], [1.0, 1.0, 0.0], n_bins=5)
        self.assertGreaterEqual(len(bins), 2)
        self.assertAlmostEqual(max_drawdown_pct([100.0, 120.0, 90.0, 110.0]), 0.25, places=6)

    def test_synthetic_demo_backtest_runs_cleanly(self) -> None:
        res = run_synthetic_demo_backtest(n_days=25, initial_equity=15_000.0, seed=7)
        self.assertGreater(len(res.equity_curve), 1)
        self.assertGreaterEqual(res.final_equity, 0.0)

    def test_presets_equity_mandatory_close_and_ex_dividend(self) -> None:
        xsp = StrategyConfig.for_preset("xsp")
        self.assertEqual(xsp.product.symbol, "XSP")
        self.assertTrue(xsp.product.is_cash_settled)
        self.assertEqual(xsp.product.candidate_widths, (3.0, 4.0, 5.0))

        eq_cfg = StrategyConfig.for_preset("equity")
        self.assertFalse(eq_cfg.product.is_cash_settled)
        self.assertTrue(eq_cfg.product.block_ex_dividend)

        # Ex-dividend day blocked for physically settled equity, allowed for cash-settled SPX
        dt = datetime(2025, 3, 20, 11, 0)
        self.assertTrue(
            is_macro_blocked(
                dt,
                [MacroEventType.EX_DIVIDEND],
                eq_cfg.macro,
                block_ex_dividend=eq_cfg.product.block_ex_dividend,
            )
        )
        self.assertFalse(
            is_macro_blocked(
                dt,
                [MacroEventType.EX_DIVIDEND],
                StrategyConfig().macro,
                block_ex_dividend=False,
            )
        )

        # Mandatory pre-close exit at 15:50 ET even far from short strike
        pos = Position(
            entry_time=datetime(2025, 3, 20, 11, 0),
            stage=SignalStage.US_TR,
            direction=Direction.YES,
            k1=500.0,
            k2=505.0,
            contracts=1,
            entry_credit=0.60,
            entry_fee_total=1.30,
            tp_debit_limit=0.10,
            sigma_med_at_entry=0.18,
        )
        spread = VerticalSpreadCandidate(
            direction=Direction.YES,
            k1=500.0,
            k2=505.0,
            short_leg=OptionQuote(505.0, "P", 0.35, 0.40, 50, 50),
            long_leg=OptionQuote(500.0, "P", 0.05, 0.10, 50, 50),
        )
        dec = evaluate_exit_decision(
            now=datetime(2025, 3, 20, 15, 50),
            spot=530.0,
            position=pos,
            current_spread_quote=spread,
            sigma_rem=0.002,
            cfg=eq_cfg,
        )
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec[0], ExitReason.MANDATORY_PRE_CLOSE)

    def test_calmar_tuner_runs(self) -> None:
        trials = tune_table1_parameters(
            base_cfg=StrategyConfig(),
            objective="calmar",
            n_days=20,
            tr_min_edges=(0.030, 0.035),
            bo_min_edges=(0.025,),
            cv_min_edges=(0.025,),
            tr_betas=(0.010, 0.020),
            min_trades=1,
        )
        self.assertEqual(len(trials), 4)
        self.assertGreaterEqual(trials[0].score, trials[-1].score)


if __name__ == "__main__":
    unittest.main()
