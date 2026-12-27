//! Comprehensive unit & integration tests mirroring tests/test_bot.py and tests/test_backend.py.

use chrono::{Duration, NaiveDate, NaiveDateTime, NaiveTime};
use serde_json::json;
use spx_0dte_quant_bot::api::{handle_backtest_request, handle_price_request};
use spx_0dte_quant_bot::backtest::{
    brier_score, calibration_bins, generate_synthetic_option_chain, max_drawdown_pct,
    run_parallel_seed_sweep, run_synthetic_demo_backtest,
};
use spx_0dte_quant_bot::config::StrategyConfig;
use spx_0dte_quant_bot::data_io::{load_bars_15m_csv, load_option_chain_csv};
use spx_0dte_quant_bot::engine::{AuditLogger, RiskLimits, StateStore, TradingEngine};
use spx_0dte_quant_bot::execution::{
    can_replenish_partial_fill, compute_breach_distance, compute_tp_debit_limit,
    evaluate_exit_decision, evaluate_working_order, is_in_eod_pin_zone, settle_position_at_expiry,
    IbkrBrokerStub, WorkingComboOrder, WorkingOrderAction,
};
use spx_0dte_quant_bot::models::{
    Bar15m, Direction, ExitReason, MacroEventType, OptionQuote, Position, ScoredCandidate,
    SignalStage, SizingResult, VerticalSpreadCandidate,
};
use spx_0dte_quant_bot::pricing::{
    bs_option_greeks, effective_cost, fat_tail_prob_above, norm_cdf, normalized_market_cost,
    normalized_payoff, satisfies_min_width, unit_variance_student_t_cdf,
    vertical_spread_true_value,
};
use spx_0dte_quant_bot::signals::{evaluate_entry_cascade, expected_log_growth};
use spx_0dte_quant_bot::sizing::{compute_position_size, minimum_capital_table};
use spx_0dte_quant_bot::tuner::{tune_table1_parameters, ObjectiveName};
use spx_0dte_quant_bot::volatility::{
    build_volatility_snapshot, default_u_shaped_weights, effective_variance_tau,
    estimate_ewma_medium_vol, estimate_garman_klass_short_vol, is_macro_blocked,
    is_term_structure_inverted,
};
use std::collections::BTreeMap;
use std::process::Command;

fn dt(y: i32, m: u32, d: u32, h: u32, min: u32, s: u32) -> NaiveDateTime {
    NaiveDate::from_ymd_opt(y, m, d)
        .unwrap()
        .and_hms_opt(h, min, s)
        .unwrap()
}

fn tm(h: u32, min: u32) -> NaiveTime {
    NaiveTime::from_hms_opt(h, min, 0).unwrap()
}

fn make_sample_bars(n_days: i64, base_price: f64) -> Vec<Bar15m> {
    let mut bars = Vec::new();
    let d = NaiveDate::from_ymd_opt(2025, 2, 3).unwrap();
    let mut price = base_price;
    for day_idx in 0..n_days {
        let cur_date = d + Duration::days(day_idx);
        for b in 0..26 {
            let mins = 9 * 60 + 30 + (b + 1) * 15;
            let ts = cur_date.and_hms_opt((mins / 60) as u32, (mins % 60) as u32, 0).unwrap();
            let o = price;
            let c = o * (1.0 + if b % 2 == 0 { 0.0006 } else { -0.0004 });
            let h = o.max(c) * 1.0005;
            let l = o.min(c) * 0.9995;
            bars.push(Bar15m {
                timestamp: ts,
                open: o,
                high: h,
                low: l,
                close: c,
                volume: 100_000.0,
            });
            price = c;
        }
    }
    bars
}

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} to be within {tol} of {b} (diff = {})",
        (a - b).abs()
    );
}

#[test]
fn test_spec_section1_worked_example() {
    let cfg = StrategyConfig::default();
    let p_mkt = normalized_market_cost(1.50, 10.0).unwrap();
    let c_rt = effective_cost(1.50, 10.0, &cfg.product, true).unwrap();
    let c_expiry = effective_cost(1.50, 10.0, &cfg.product, false).unwrap();
    assert_close(p_mkt, 0.850, 1e-6);
    assert_close(c_rt, 0.855, 1e-6);
    assert_close(c_expiry, 0.8525, 1e-6);
}

#[test]
fn test_min_width_condition_eq3() {
    let cfg = StrategyConfig::default();
    assert!(!satisfies_min_width(5.0, &cfg.product));
    assert!(satisfies_min_width(10.0, &cfg.product));
    assert!(satisfies_min_width(25.0, &cfg.product));
}

#[test]
fn test_payoff_eq1() {
    assert_eq!(normalized_payoff(5960.0, 5940.0, 5950.0, Direction::YES).unwrap(), 1.0);
    assert_eq!(normalized_payoff(5930.0, 5940.0, 5950.0, Direction::YES).unwrap(), 0.0);
    assert_close(normalized_payoff(5945.0, 5940.0, 5950.0, Direction::YES).unwrap(), 0.5, 1e-12);
    assert_close(normalized_payoff(5945.0, 5940.0, 5950.0, Direction::NO).unwrap(), 0.5, 1e-12);
}

#[test]
fn test_unit_variance_student_t_properties() {
    assert_close(unit_variance_student_t_cdf(0.0, 4.0).unwrap(), 0.5, 1e-10);
    for z in [0.5, 1.5, 2.5] {
        assert_close(
            unit_variance_student_t_cdf(-z, 4.5).unwrap(),
            1.0 - unit_variance_student_t_cdf(z, 4.5).unwrap(),
            1e-10,
        );
    }
    assert_close(
        unit_variance_student_t_cdf(1.64485, 500.0).unwrap(),
        norm_cdf(1.64485),
        1e-3,
    );
}

#[test]
fn test_bs_greeks_sanity() {
    let g_put = bs_option_greeks(6000.0, 5950.0, 0.16, 0.5 / 252.0, 'P');
    let g_call = bs_option_greeks(6000.0, 6050.0, 0.16, 0.5 / 252.0, 'C');
    assert!(g_put.delta < 0.0 && g_put.delta > -0.5);
    assert!(g_call.delta > 0.0 && g_call.delta < 0.5);
    assert!(g_put.gamma > 0.0 && g_put.vega > 0.0 && g_put.theta_daily < 0.0);
}

#[test]
fn test_asymmetric_fat_tail_and_simpson_eq9_eq10() {
    let cfg = StrategyConfig::default();
    let tau = 0.5 / 252.0;
    let p_down = fat_tail_prob_above(6000.0, 5900.0, 0.18, tau, &cfg.pricing, None).unwrap();
    let p_up = fat_tail_prob_above(6000.0, 6100.0, 0.18, tau, &cfg.pricing, None).unwrap();
    assert!(p_down > 0.90);
    assert!(p_up < 0.10);

    let v_yes = vertical_spread_true_value(
        6000.0,
        5940.0,
        5950.0,
        0.18,
        tau,
        Direction::YES,
        &cfg.pricing,
    )
    .unwrap();
    let v_no = vertical_spread_true_value(
        6000.0,
        5940.0,
        5950.0,
        0.18,
        tau,
        Direction::NO,
        &cfg.pricing,
    )
    .unwrap();
    assert_close(v_yes + v_no, 1.0, 1e-12);
}

#[test]
fn test_ewma_excludes_overnight_gaps() {
    let cfg = StrategyConfig::default();
    let bars_normal = make_sample_bars(2, 6000.0);
    let day2 = NaiveDate::from_ymd_opt(2025, 2, 4).unwrap();
    let bars_gapped: Vec<Bar15m> = bars_normal
        .iter()
        .map(|b| {
            if b.trading_date() == day2 {
                Bar15m {
                    timestamp: b.timestamp,
                    open: b.open * 1.10,
                    high: b.high * 1.10,
                    low: b.low * 1.10,
                    close: b.close * 1.10,
                    volume: b.volume,
                }
            } else {
                b.clone()
            }
        })
        .collect();

    let v1 = estimate_ewma_medium_vol(&bars_normal, &cfg.volatility).unwrap();
    let v2 = estimate_ewma_medium_vol(&bars_gapped, &cfg.volatility).unwrap();
    assert_close(v1, v2, 1e-10);
}

#[test]
fn test_garman_klass_and_floor_fallback() {
    let cfg = StrategyConfig::default();
    let bars = make_sample_bars(2, 6000.0);
    let gk = estimate_garman_klass_short_vol(&bars, &cfg.volatility).unwrap();
    assert!(gk > 0.0);

    let snap_floored = build_volatility_snapshot(
        tm(11, 0),
        &bars,
        &cfg.volatility,
        None,
        Some(16.0),
        Some(25.0),
        None,
        Some(24.0),
    )
    .unwrap();
    assert_close(snap_floored.sigma_floor, 0.825 * 0.25, 1e-6);
    assert!(snap_floored.sigma_med >= snap_floored.sigma_floor);
    assert!(snap_floored.term_structure_inverted);

    let snap_fallback = build_volatility_snapshot(
        tm(11, 0),
        &bars,
        &cfg.volatility,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(snap_fallback.sigma_floor, 0.0);
    assert_close(snap_fallback.sigma_med, snap_fallback.sigma_med_raw, 1e-10);
}

#[test]
fn test_variance_clock_boundaries_eq7() {
    let cfg = StrategyConfig::default();
    let w = default_u_shaped_weights(26);
    assert_close(w.iter().sum::<f64>(), 1.0, 1e-12);
    let tau_open = effective_variance_tau(tm(9, 30), &w, &cfg.volatility).unwrap();
    let tau_close = effective_variance_tau(tm(16, 0), &w, &cfg.volatility).unwrap();
    assert_close(tau_open, 1.0 / 252.0, 1e-10);
    assert_close(tau_close, 1e-6 / 252.0, 1e-12);
}

#[test]
fn test_macro_calendar_blackouts() {
    let cfg = StrategyConfig::default();
    assert!(is_macro_blocked(
        dt(2025, 3, 19, 11, 0, 0),
        &[MacroEventType::EarlyClose],
        &cfg.macro_cal,
        None,
        false
    ));
    assert!(is_macro_blocked(
        dt(2025, 3, 19, 13, 0, 0),
        &[MacroEventType::Fomc],
        &cfg.macro_cal,
        None,
        false
    ));
    assert!(!is_macro_blocked(
        dt(2025, 3, 19, 14, 50, 0),
        &[MacroEventType::Fomc],
        &cfg.macro_cal,
        Some(SignalStage::UsCv),
        false
    ));
    assert!(is_macro_blocked(
        dt(2025, 3, 19, 10, 15, 0),
        &[MacroEventType::Cpi],
        &cfg.macro_cal,
        None,
        false
    ));
    assert!(!is_macro_blocked(
        dt(2025, 3, 19, 10, 30, 0),
        &[MacroEventType::Cpi],
        &cfg.macro_cal,
        None,
        false
    ));
    assert!(is_term_structure_inverted(
        Some(0.15),
        None,
        Some(0.18),
        &cfg.volatility
    ));
}

#[test]
fn test_expected_log_growth_and_table2() {
    let cfg = StrategyConfig::default();
    assert!(expected_log_growth(0.90, 0.85, 0.10) > 0.0);

    let rows = minimum_capital_table(&cfg, 0.85);
    assert_eq!(rows.len(), 4);
    assert_close(rows[0].max_risk_per_contract, 850.0, 1e-2);
    assert_close(rows[0].min_capital_f10, 8500.0, 1e-2);
    assert_close(rows[3].max_risk_per_contract, 2125.0, 1e-2);
}

#[test]
fn test_kelly_sizing_no_rounding_up_and_inversion_cut() {
    let cfg = StrategyConfig::default();
    let bars = make_sample_bars(2, 6000.0);
    let snap = build_volatility_snapshot(
        tm(11, 15),
        &bars,
        &cfg.volatility,
        None,
        Some(0.16),
        Some(0.16),
        None,
        Some(0.18),
    )
    .unwrap();

    let mut today_bars = Vec::new();
    let s_open = 6000.0;
    let mut px = s_open;
    for i in 0..6 {
        let ts = dt(2025, 2, 5, 9, 45, 0) + Duration::minutes(15 * i);
        let o = px;
        let c = px + 4.5;
        today_bars.push(Bar15m {
            timestamp: ts,
            open: o,
            high: c + 0.5,
            low: o - 0.5,
            close: c,
            volume: 120_000.0,
        });
        px = c;
    }

    let chain = generate_synthetic_option_chain(px, 0.24, snap.tau_wall, 5.0, 20, 0.55, 0.12, 0.02);
    let scored = evaluate_entry_cascade(
        dt(2025, 2, 5, 11, 15, 0),
        s_open,
        px,
        &today_bars,
        &chain,
        &snap,
        &cfg,
        Some(s_open + 10.0),
        250_000.0,
        200_000.0,
        &[],
        0,
    )
    .expect("expected US-TR scored candidate");
    assert_eq!(scored.stage, SignalStage::UsTr);

    // Tiny equity -> N=0 (must NOT round up to 1)
    let tiny = compute_position_size(&scored, 500.0, 1000.0, &cfg, false, None);
    assert_eq!(tiny.contracts, 0);

    // Sufficient equity -> positive contracts; inverted term structure halves f_alloc
    let normal = compute_position_size(&scored, 50_000.0, 100_000.0, &cfg, false, None);
    let inv = compute_position_size(&scored, 50_000.0, 100_000.0, &cfg, true, None);
    assert!(normal.contracts > 0);
    assert!(inv.f_alloc <= normal.f_alloc);
}

#[test]
fn test_working_order_state_machine_and_replenish() {
    let cfg = StrategyConfig::default();
    let t0 = dt(2025, 2, 5, 11, 0, 0);
    let mut order = WorkingComboOrder {
        created_at: t0,
        last_reprice_at: t0,
        stage: SignalStage::UsTr,
        direction: Direction::YES,
        k1: 5940.0,
        k2: 5950.0,
        target_contracts: 4,
        filled_contracts: 1,
        current_limit_credit: 1.50,
        min_acceptable_credit: 1.35,
        reprice_steps_used: 0,
        replenish_attempts_used: 0,
        soft_breach_started_at: None,
        cooldown_until: None,
    };

    let (action, new_px) = evaluate_working_order(
        &mut order,
        t0 + Duration::seconds(30),
        Some(Direction::YES),
        0.78,
        0.045,
        0.45,
        &cfg,
    );
    assert_eq!(action, WorkingOrderAction::Reprice);
    assert_close(new_px.unwrap(), 1.45, 1e-4);

    let (action1, _) = evaluate_working_order(
        &mut order,
        t0 + Duration::seconds(40),
        Some(Direction::YES),
        0.60,
        0.045,
        0.45,
        &cfg,
    );
    assert_eq!(action1, WorkingOrderAction::Hold);

    let (action2, _) = evaluate_working_order(
        &mut order,
        t0 + Duration::seconds(56),
        Some(Direction::YES),
        0.60,
        0.045,
        0.45,
        &cfg,
    );
    assert_eq!(action2, WorkingOrderAction::CancelSoftBreach);

    let (action3, _) = evaluate_working_order(
        &mut order,
        t0 + Duration::seconds(60),
        Some(Direction::NO),
        0.78,
        0.045,
        0.45,
        &cfg,
    );
    assert_eq!(action3, WorkingOrderAction::CancelDirectionReversal);
    assert!(can_replenish_partial_fill(&order, &cfg));
}

#[test]
fn test_exits_tp_breach_eod_and_settlement() {
    let cfg = StrategyConfig::default();
    let tp_debit = compute_tp_debit_limit(10.0, &cfg);
    assert_close(tp_debit, 0.55, 1e-4);

    let delta = compute_breach_distance(0.18, &cfg);
    assert!((0.0010..=0.0035).contains(&delta));

    let mut pos = Position {
        entry_time: dt(2025, 2, 5, 11, 0, 0),
        stage: SignalStage::UsTr,
        direction: Direction::YES,
        k1: 5940.0,
        k2: 5950.0,
        contracts: 1,
        entry_credit: 1.50,
        entry_fee_total: 2.50,
        tp_debit_limit: tp_debit,
        sigma_med_at_entry: 0.18,
        vix_at_entry: None,
        breach_started_at: None,
        is_open: true,
        exit_time: None,
        exit_reason: None,
        exit_debit: 0.0,
        exit_fee_total: 0.0,
        realized_pnl: 0.0,
        metadata: BTreeMap::new(),
    };
    assert!(is_in_eod_pin_zone(5955.0, &pos, &cfg));
    assert!(!is_in_eod_pin_zone(6000.0, &pos, &cfg));

    let pnl = settle_position_at_expiry(&mut pos, 6000.0, dt(2025, 2, 5, 16, 0, 0), &cfg).unwrap();
    assert_close(pnl, 150.0 - 2.50, 1e-4);
    assert_eq!(pos.exit_reason, Some(ExitReason::CashSettlement));
    assert_eq!(pos.exit_fee_total, 0.0);
}

#[test]
fn test_brier_mdd_and_synthetic_backtest_and_sweep() {
    assert_close(brier_score(&[0.8, 0.9], &[1.0, 1.0]).unwrap(), 0.025, 1e-6);
    let bins = calibration_bins(&[0.82, 0.88, 0.25], &[1.0, 1.0, 0.0], 5);
    assert!(bins.len() >= 2);
    assert_close(max_drawdown_pct(&[100.0, 120.0, 90.0, 110.0]), 0.25, 1e-6);

    let cfg = StrategyConfig::default();
    let res = run_synthetic_demo_backtest(25, 15_000.0, 7, 0.35, &cfg);
    assert!(res.equity_curve.len() > 1);
    assert!(res.final_equity >= 0.0);

    let sweep = run_parallel_seed_sweep(15, 15_000.0, 42, 4, 0.35, &cfg);
    assert_eq!(sweep.seeds, 4);
}

#[test]
fn test_presets_equity_mandatory_close_and_ex_dividend() {
    let xsp = StrategyConfig::for_preset("xsp").unwrap();
    assert_eq!(xsp.product.symbol, "XSP");
    assert!(xsp.product.is_cash_settled);
    assert_eq!(xsp.product.candidate_widths, vec![3.0, 4.0, 5.0]);

    let eq_cfg = StrategyConfig::for_preset("equity").unwrap();
    assert!(!eq_cfg.product.is_cash_settled);
    assert!(eq_cfg.product.block_ex_dividend);

    let d = dt(2025, 3, 20, 11, 0, 0);
    assert!(is_macro_blocked(
        d,
        &[MacroEventType::ExDividend],
        &eq_cfg.macro_cal,
        None,
        eq_cfg.product.block_ex_dividend
    ));
    assert!(!is_macro_blocked(
        d,
        &[MacroEventType::ExDividend],
        &StrategyConfig::default().macro_cal,
        None,
        false
    ));

    let mut pos = Position {
        entry_time: dt(2025, 3, 20, 11, 0, 0),
        stage: SignalStage::UsTr,
        direction: Direction::YES,
        k1: 500.0,
        k2: 505.0,
        contracts: 1,
        entry_credit: 0.60,
        entry_fee_total: 1.30,
        tp_debit_limit: 0.10,
        sigma_med_at_entry: 0.18,
        vix_at_entry: None,
        breach_started_at: None,
        is_open: true,
        exit_time: None,
        exit_reason: None,
        exit_debit: 0.0,
        exit_fee_total: 0.0,
        realized_pnl: 0.0,
        metadata: BTreeMap::new(),
    };
    let spread = VerticalSpreadCandidate {
        direction: Direction::YES,
        k1: 500.0,
        k2: 505.0,
        short_leg: OptionQuote {
            strike: 505.0,
            right: 'P',
            bid: 0.35,
            ask: 0.40,
            bid_size: 50,
            ask_size: 50,
            iv: None,
        },
        long_leg: OptionQuote {
            strike: 500.0,
            right: 'P',
            bid: 0.05,
            ask: 0.10,
            bid_size: 50,
            ask_size: 50,
            iv: None,
        },
    };
    let dec = evaluate_exit_decision(
        dt(2025, 3, 20, 15, 50, 0),
        530.0,
        &mut pos,
        &spread,
        0.002,
        &eq_cfg,
    )
    .expect("expected mandatory pre-close exit");
    assert_eq!(dec.0, ExitReason::MandatoryPreClose);
}

#[test]
fn test_calmar_tuner_parallel_runs() {
    let trials = tune_table1_parameters(
        &StrategyConfig::default(),
        ObjectiveName::Calmar,
        20,
        15_000.0,
        42,
        &[0.030, 0.035],
        &[0.025],
        &[0.025],
        &[0.010, 0.020],
        1,
    );
    assert_eq!(trials.len(), 4);
    assert!(trials[0].score >= trials[trials.len() - 1].score);
}

fn dummy_scored() -> ScoredCandidate {
    let cand = VerticalSpreadCandidate {
        direction: Direction::YES,
        k1: 5940.0,
        k2: 5950.0,
        short_leg: OptionQuote {
            strike: 5950.0,
            right: 'P',
            bid: 2.00,
            ask: 2.05,
            bid_size: 50,
            ask_size: 50,
            iv: None,
        },
        long_leg: OptionQuote {
            strike: 5940.0,
            right: 'P',
            bid: 0.50,
            ask: 0.55,
            bid_size: 50,
            ask_size: 50,
            iv: None,
        },
    };
    ScoredCandidate {
        stage: SignalStage::UsTr,
        candidate: cand,
        p_bs_mid: 0.80,
        v_true: 0.90,
        v_stage: 0.91,
        c_mid: 0.855,
        c_natural: 0.860,
        edge_mid: 0.055,
        edge_natural: 0.050,
        kelly_fraction: 0.10,
        expected_log_growth: 0.002,
        behind_anchor: true,
    }
}

#[test]
fn test_trading_engine_idempotency_and_kill_switch() {
    let mut engine = TradingEngine::new(
        StrategyConfig::default(),
        IbkrBrokerStub::default(),
        StateStore::in_memory(),
        AuditLogger::in_memory(),
        RiskLimits {
            max_daily_loss_pct: 0.05,
            max_total_drawdown_pct: 0.20,
            ..RiskLimits::default()
        },
    );
    let sizing = SizingResult {
        v_eff: 0.91,
        f_star: 0.35,
        f_alloc: 0.10,
        contracts: 2,
        n_equity: 2,
        n_bp: 4,
        n_depth: 12,
    };
    let scored = dummy_scored();

    let now = dt(2025, 3, 10, 11, 0, 0);
    let r1 = engine.route_entry(now, now - Duration::seconds(2), &scored, &sizing, 20_000.0);
    let r2 = engine.route_entry(now, now - Duration::seconds(1), &scored, &sizing, 20_000.0);
    assert!(r1.accepted && !r1.idempotent_replay);
    assert!(r2.accepted && r2.idempotent_replay);
    assert_eq!(r1.order_id, r2.order_id);
    assert_eq!(engine.broker.submitted_orders.len(), 1);

    let now2 = dt(2025, 3, 11, 11, 0, 0);
    let stale = engine.route_entry(now2, now2 - Duration::seconds(25), &scored, &sizing, 20_000.0);
    assert!(!stale.accepted);
    assert_eq!(stale.reason, "STALE_QUOTE");

    engine.store.record_pnl(now2.date(), -1200.0, 18_800.0).unwrap();
    let tripped = engine.route_entry(now2, now2 - Duration::seconds(1), &scored, &sizing, 18_800.0);
    assert!(!tripped.accepted);
    assert_eq!(tripped.reason, "MAX_DAILY_LOSS");
    assert!(engine.store.get_day_state(now2.date()).unwrap().kill_switch_active);
}

#[test]
fn test_data_io_csv_loaders() {
    let dir = std::env::temp_dir().join("spx_0dte_rust_test_csv");
    std::fs::create_dir_all(&dir).unwrap();

    let bars_path = dir.join("bars.csv");
    std::fs::write(
        &bars_path,
        "timestamp,open,high,low,close,volume\n\
         2025-03-10T09:45:00,6000,6010,5995,6005,100000\n\
         2025-03-10T10:00:00,6005,6015,6000,6012,110000\n",
    )
    .unwrap();
    let bars = load_bars_15m_csv(&bars_path).unwrap();
    assert_eq!(bars.len(), 2);

    let chain_path = dir.join("chain.csv");
    std::fs::write(
        &chain_path,
        "strike,right,bid,ask,bid_size,ask_size,iv\n\
         5950,P,2.00,2.10,40,40,0.18\n\
         5940,P,2.50,2.00,40,40,0.18\n",
    )
    .unwrap();
    let quotes = load_option_chain_csv(&chain_path).unwrap();
    assert_eq!(quotes.len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_api_handlers_and_cli_binary() {
    let priced = handle_price_request(&json!({
        "preset": "spx",
        "direction": "YES",
        "spot": 6000.0,
        "k_short": 5950.0,
        "width": 10.0,
        "credit": 1.50,
        "sigma": 16.0,
        "time_et": "11:30",
        "equity": 15000.0
    }))
    .unwrap();
    assert_close(priced["c_roundtrip"].as_f64().unwrap(), 0.855, 1e-4);
    assert_eq!(priced["is_otm"].as_bool(), Some(true));

    let bt = handle_backtest_request(&json!({
        "preset": "spx",
        "days": 20,
        "equity": 15000.0,
        "seed": 42
    }))
    .unwrap();
    assert_eq!(bt["symbol"].as_str(), Some("SPX"));

    let err = handle_price_request(&json!({
        "spot": -100.0,
        "k_short": 5950.0,
        "width": 10.0,
        "credit": 1.5
    }));
    assert!(err.is_err());

    let bin = env!("CARGO_BIN_EXE_spx-0dte-bot");
    let out = Command::new(bin)
        .args(["table2", "--preset", "xsp", "--json"])
        .output()
        .expect("run spx-0dte-bot table2");
    assert!(out.status.success());
    let parsed: serde_json::Value =
        serde_json::from_str(&String::from_utf8(out.stdout).unwrap()).unwrap();
    assert_eq!(parsed["symbol"], "XSP");
    assert_eq!(parsed["rows"].as_array().unwrap().len(), 3);
}
