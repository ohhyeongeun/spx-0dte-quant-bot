use spx_0dte_bot_rs::backtest::{brier_score, max_drawdown_pct, run_synthetic_demo_backtest};
use spx_0dte_bot_rs::config::{StrategyConfig, TimeOfDay};
use spx_0dte_bot_rs::execution::{
    close_position, compute_breach_distance, compute_tp_debit_limit, evaluate_exit_decision,
    evaluate_working_order, settle_position_at_expiry, WorkingComboOrder, WorkingOrderAction,
};
use spx_0dte_bot_rs::models::{
    Bar15m, DateTimeEt, Direction, ExitReason, MacroEventType, OptionQuote, Position,
    ScoredCandidate, SignalStage, VerticalSpreadCandidate,
};
use spx_0dte_bot_rs::pricing::{
    effective_cost, fat_tail_prob_above, norm_cdf, normalized_payoff, satisfies_min_width,
    student_t_cdf, unit_variance_student_t_cdf, vertical_spread_true_value,
};
use spx_0dte_bot_rs::sizing::{compute_position_size, minimum_capital_table};
use spx_0dte_bot_rs::tuner::{tune_table1_parameters, ObjectiveName};
use spx_0dte_bot_rs::volatility::{
    default_u_shaped_weights, effective_variance_tau, estimate_ewma_medium_vol,
    estimate_garman_klass_short_vol, is_macro_blocked, is_term_structure_inverted,
};

fn close_eq(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "expected {} ~= {} (diff={})", a, b, (a - b).abs());
}

#[test]
fn test_pricing_special_functions_and_costs() {
    let cfg = StrategyConfig::default();
    close_eq(norm_cdf(0.0), 0.5, 1e-12);
    close_eq(norm_cdf(1.959_963_984_540_054), 0.975, 1e-8);
    close_eq(norm_cdf(-2.5) + norm_cdf(2.5), 1.0, 1e-12);
    close_eq(student_t_cdf(0.0, 4.0), 0.5, 1e-12);
    close_eq(
        unit_variance_student_t_cdf(-2.0, 4.0) + unit_variance_student_t_cdf(2.0, 4.0),
        1.0,
        1e-12,
    );

    assert!(satisfies_min_width(10.0, &cfg.product));
    assert!(!satisfies_min_width(5.0, &cfg.product));
    close_eq(effective_cost(1.5, 10.0, &cfg.product, true), 0.855, 1e-12);
    close_eq(normalized_payoff(6000.0, 5940.0, 5950.0, Direction::Yes), 1.0, 1e-12);
    close_eq(normalized_payoff(5945.0, 5940.0, 5950.0, Direction::Yes), 0.5, 1e-12);
    close_eq(normalized_payoff(5930.0, 5940.0, 5950.0, Direction::No), 1.0, 1e-12);

    let p_down = fat_tail_prob_above(6000.0, 5950.0, 0.16, 1.0 / 504.0, &cfg.pricing, None);
    let v_yes = vertical_spread_true_value(
        6000.0,
        5940.0,
        5955.0,
        0.16,
        1.0 / 504.0,
        Direction::Yes,
        &cfg.pricing,
    );
    assert!(p_down > 0.5 && p_down < 1.0);
    assert!(v_yes > 0.5 && v_yes < 1.0);
}

#[test]
fn test_volatility_and_macro_blocks() {
    let cfg = StrategyConfig::default();
    let w = default_u_shaped_weights(cfg.volatility.bars_per_day);
    close_eq(w.iter().sum(), 1.0, 1e-12);
    assert!(w[0] > w[12]);

    let tau_open = effective_variance_tau(TimeOfDay::hm(9, 30), &w, &cfg.volatility);
    let tau_late = effective_variance_tau(TimeOfDay::hm(15, 30), &w, &cfg.volatility);
    assert!(tau_open > tau_late);

    let mut bars = Vec::new();
    let mut price = 6000.0;
    for b in 0..10 {
        let mins = 9 * 60 + 30 + (b + 1) * 15;
        let next = price * if b % 2 == 0 { 1.001 } else { 0.9992 };
        bars.push(Bar15m {
            timestamp: DateTimeEt::new(0, TimeOfDay::hm(mins / 60, mins % 60)),
            open: price,
            high: price.max(next) * 1.0005,
            low: price.min(next) * 0.9995,
            close: next,
            volume: 100_000.0,
        });
        price = next;
    }
    assert!(estimate_ewma_medium_vol(&bars, &cfg.volatility).unwrap() > 0.0);
    assert!(estimate_garman_klass_short_vol(&bars, &cfg.volatility).unwrap() > 0.0);
    assert!(is_term_structure_inverted(Some(0.16), Some(0.22), None, &cfg.volatility));
    assert!(!is_term_structure_inverted(Some(0.16), Some(0.18), None, &cfg.volatility));

    assert!(is_macro_blocked(
        DateTimeEt::new(0, TimeOfDay::hm(11, 0)),
        &[MacroEventType::Fomc],
        &cfg.macro_cfg,
        Some(SignalStage::UsTr),
        false
    ));
    assert!(!is_macro_blocked(
        DateTimeEt::new(0, TimeOfDay::hm(14, 50)),
        &[MacroEventType::Fomc],
        &cfg.macro_cfg,
        Some(SignalStage::UsCv),
        false
    ));
    assert!(is_macro_blocked(
        DateTimeEt::new(0, TimeOfDay::hm(10, 15)),
        &[MacroEventType::Cpi],
        &cfg.macro_cfg,
        None,
        false
    ));
}

#[test]
fn test_sizing_and_execution_state_machine() {
    let cfg = StrategyConfig::default();
    let short_leg = OptionQuote {
        strike: 5950.0,
        right: 'P',
        bid: 2.0,
        ask: 2.1,
        bid_size: 40,
        ask_size: 40,
        iv: Some(0.16),
    };
    let long_leg = OptionQuote {
        strike: 5940.0,
        right: 'P',
        bid: 0.5,
        ask: 0.6,
        bid_size: 40,
        ask_size: 40,
        iv: Some(0.16),
    };
    let cand = VerticalSpreadCandidate {
        direction: Direction::Yes,
        k1: 5940.0,
        k2: 5950.0,
        short_leg,
        long_leg,
    };
    let scored = ScoredCandidate {
        stage: SignalStage::UsTr,
        candidate: cand,
        p_bs_mid: 0.80,
        v_true: 0.90,
        v_stage: 0.90,
        c_mid: 0.855,
        c_natural: 0.865,
        edge_mid: 0.045,
        edge_natural: 0.035,
        kelly_fraction: 0.09,
        expected_log_growth: 0.002,
        behind_anchor: true,
    };

    let sz = compute_position_size(&scored, 15_000.0, 30_000.0, &cfg, false, None);
    assert!(sz.contracts >= 1);
    let t2 = minimum_capital_table(&cfg, 0.85);
    assert_eq!(t2.len(), 4);
    close_eq(t2[0].max_risk_per_contract, 850.0, 1e-9);

    let t0 = DateTimeEt::new(0, TimeOfDay::hm(11, 0));
    let mut order = WorkingComboOrder {
        created_at: t0,
        last_reprice_at: t0,
        stage: SignalStage::UsTr,
        direction: Direction::Yes,
        k1: 5940.0,
        k2: 5950.0,
        target_contracts: 2,
        filled_contracts: 0,
        current_limit_credit: 1.50,
        min_acceptable_credit: 1.20,
        reprice_steps_used: 0,
        replenish_attempts_used: 0,
        soft_breach_started_at: None,
        cooldown_until_sec: None,
    };
    let (act_rev, _) = evaluate_working_order(
        &mut order,
        DateTimeEt::new(0, TimeOfDay::hms(11, 0, 10)),
        Some(Direction::No),
        0.80,
        0.04,
        0.40,
        &cfg,
    );
    assert_eq!(act_rev, WorkingOrderAction::CancelDirectionReversal);

    let (act_rep, new_px) = evaluate_working_order(
        &mut order,
        DateTimeEt::new(0, TimeOfDay::hms(11, 0, 35)),
        Some(Direction::Yes),
        0.80,
        0.04,
        0.40,
        &cfg,
    );
    assert_eq!(act_rep, WorkingOrderAction::Reprice);
    close_eq(new_px.unwrap(), 1.45, 1e-9);

    // Exits & settlement
    let mut pos = Position {
        entry_time: t0,
        stage: SignalStage::UsTr,
        direction: Direction::Yes,
        k1: 5940.0,
        k2: 5950.0,
        contracts: 1,
        entry_credit: 1.50,
        entry_fee_total: 2.50,
        tp_debit_limit: compute_tp_debit_limit(10.0, &cfg),
        sigma_med_at_entry: 0.16,
        vix_at_entry: Some(0.16),
        v_stage_at_entry: 0.90,
        breach_started_at: None,
        is_open: true,
        exit_time: None,
        exit_reason: None,
        exit_debit: 0.0,
        exit_fee_total: 0.0,
        realized_pnl: 0.0,
    };
    assert!(compute_breach_distance(0.16, &cfg) >= 0.0010);

    let cheap_quote = VerticalSpreadCandidate {
        direction: Direction::Yes,
        k1: 5940.0,
        k2: 5950.0,
        short_leg: OptionQuote { strike: 5950.0, right: 'P', bid: 0.25, ask: 0.35, bid_size: 20, ask_size: 20, iv: None },
        long_leg: OptionQuote { strike: 5940.0, right: 'P', bid: 0.05, ask: 0.10, bid_size: 20, ask_size: 20, iv: None },
    };
    let dec = evaluate_exit_decision(
        DateTimeEt::new(0, TimeOfDay::hm(14, 0)),
        6020.0,
        &mut pos,
        &cheap_quote,
        0.005,
        &cfg,
    );
    assert_eq!(dec.unwrap().0, ExitReason::TakeProfit);

    let pnl = settle_position_at_expiry(
        &mut pos,
        6000.0,
        DateTimeEt::new(0, TimeOfDay::hm(16, 0)),
        &cfg,
    );
    close_eq(pnl, 147.50, 1e-9);
    assert!(!pos.is_open);
    let _ = close_position;
}

#[test]
fn test_synthetic_backtest_and_parallel_tuner() {
    let cfg = StrategyConfig::default();
    let res = run_synthetic_demo_backtest(30, 15_000.0, 42, 0.35, &cfg);
    assert_eq!(res.equity_curve.len(), 31);
    assert!(max_drawdown_pct(&res.equity_curve) >= 0.0);
    close_eq(brier_score(&[0.8, 0.2], &[1.0, 0.0]).unwrap(), 0.04, 1e-12);

    let trials = tune_table1_parameters(
        &cfg,
        ObjectiveName::Calmar,
        20,
        15_000.0,
        42,
        &[0.030, 0.035],
        &[0.025],
        &[0.025],
        &[0.015],
        1,
    );
    assert_eq!(trials.len(), 2);
}
