use std::env;
use std::process;

use spx_0dte_bot_rs::backtest::run_synthetic_demo_backtest;
use spx_0dte_bot_rs::config::{StrategyConfig, TimeOfDay};
use spx_0dte_bot_rs::models::Direction;
use spx_0dte_bot_rs::pricing::{
    fat_tail_prob_above, norm_cdf, student_t_cdf, unit_variance_student_t_cdf,
    vertical_spread_true_value,
};
use spx_0dte_bot_rs::sizing::minimum_capital_table;
use spx_0dte_bot_rs::tuner::{tune_table1_parameters, ObjectiveName};
use spx_0dte_bot_rs::volatility::{default_u_shaped_weights, effective_variance_tau};

fn parse_arg_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn format_num_array(vals: &[f64]) -> String {
    let parts: Vec<String> = vals.iter().map(|v| format!("{:.15e}", v)).collect();
    format!("[{}]", parts.join(", "))
}

fn cmd_demo(args: &[String]) {
    let preset = parse_arg_value(args, "--preset").unwrap_or_else(|| "spx".to_string());
    let days: usize = parse_arg_value(args, "--days")
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    let equity: f64 = parse_arg_value(args, "--equity")
        .and_then(|s| s.parse().ok())
        .unwrap_or(15_000.0);
    let seed: u64 = parse_arg_value(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let slippage: f64 = parse_arg_value(args, "--slippage")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.35);

    let cfg = StrategyConfig::for_preset(&preset).unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        process::exit(1);
    });
    let res = run_synthetic_demo_backtest(days, equity, seed, slippage, &cfg);

    println!(
        "=== SPX 0DTE Quant Bot (Rust) — Synthetic Demo Backtest (preset={}) ===",
        cfg.product.symbol
    );
    println!("Trading Days     : {}", days);
    println!("Cash Settled     : {}", cfg.product.is_cash_settled);
    println!("Initial Equity   : ${:.2}", res.initial_equity);
    println!("Final Equity     : ${:.2}", res.final_equity);
    println!("Total Return     : {:+.2}%", res.total_return_pct);
    println!("Max Drawdown     : {:.2}%", res.max_drawdown_pct);
    println!("Calmar Ratio     : {:.2}", res.calmar_ratio);
    println!("Total Trades     : {}", res.trades.len());
    println!("Win Rate         : {:.2}%", res.win_rate() * 100.0);
    if let Some(brier) = res.brier {
        println!("Brier Score      : {:.4}", brier);
    }
    println!("Stage Breakdown  : {:?}", res.stage_counts);
    println!("Exit Breakdown   : {:?}", res.exit_counts);
    if !res.regime_summary.is_empty() {
        println!("VIX Regimes:");
        for (reg, st) in &res.regime_summary {
            println!(
                "  {:10} -> trades={}, win_rate={:.1}%, pnl=${:+.2}",
                reg,
                st.trades,
                st.win_rate * 100.0,
                st.total_pnl
            );
        }
    }
}

fn cmd_table2(args: &[String]) {
    let preset = parse_arg_value(args, "--preset").unwrap_or_else(|| "spx".to_string());
    let cfg = StrategyConfig::for_preset(&preset).unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        process::exit(1);
    });
    let rows = minimum_capital_table(&cfg, 0.85);
    println!(
        "=== Table 2: {} Spread Width Risk & Minimum Capital (p_mkt = 0.85) ===",
        cfg.product.symbol
    );
    println!(
        "{:>8} | {:>14} | {:>14} | {:>14}",
        "Width", "Max Risk / Ct", "f_max=10% Min", "f_max=15% Min"
    );
    println!("{}", "-".repeat(60));
    for r in rows {
        println!(
            "{:6.0}pt | ${:13.2} | ${:13.2} | ${:13.2}",
            r.width, r.max_risk_per_contract, r.min_capital_f10, r.min_capital_f15
        );
    }
}

fn cmd_tune(args: &[String]) {
    let preset = parse_arg_value(args, "--preset").unwrap_or_else(|| "spx".to_string());
    let obj_str = parse_arg_value(args, "--objective").unwrap_or_else(|| "calmar".to_string());
    let objective = match obj_str.to_ascii_lowercase().as_str() {
        "calmar" => ObjectiveName::Calmar,
        "sharpe" => ObjectiveName::Sharpe,
        other => {
            eprintln!("Unknown objective '{}' (use calmar or sharpe)", other);
            process::exit(1);
        }
    };
    let days: usize = parse_arg_value(args, "--days")
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let equity: f64 = parse_arg_value(args, "--equity")
        .and_then(|s| s.parse().ok())
        .unwrap_or(15_000.0);
    let seed: u64 = parse_arg_value(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let top: usize = parse_arg_value(args, "--top")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    let cfg = StrategyConfig::for_preset(&preset).unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        process::exit(1);
    });

    let trials = tune_table1_parameters(
        &cfg,
        objective,
        days,
        equity,
        seed,
        &[0.030, 0.035, 0.040],
        &[0.025, 0.030],
        &[0.025, 0.030],
        &[0.005, 0.015, 0.025],
        5,
    );

    println!(
        "=== Table 1 Parallel Parameter Tuning (Rust, preset={}, objective={}, days={}) ===",
        cfg.product.symbol,
        objective.as_str().to_ascii_uppercase(),
        days
    );
    for (i, tr) in trials.iter().take(top).enumerate() {
        println!(
            "#{}: {}={:.2} | CAGR={:+.1}% | MDD={:.1}% | trades={} | win={:.1}% | params={{tr_min_edge:{}, bo_min_edge:{}, cv_min_edge:{}, tr_beta:{}}}",
            i + 1,
            objective.as_str(),
            tr.score,
            tr.cagr * 100.0,
            tr.mdd * 100.0,
            tr.trades,
            tr.win_rate * 100.0,
            tr.tr_min_edge,
            tr.bo_min_edge,
            tr.cv_min_edge,
            tr.tr_beta
        );
    }
}

fn cmd_verify_math() {
    let cfg = StrategyConfig::default();

    let norm_xs = [-4.0, -2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.2, 2.5, 4.0];
    let norm_vals: Vec<f64> = norm_xs.iter().map(|&x| norm_cdf(x)).collect();

    let t_xs = [-3.0, -1.5, -0.25, 0.0, 0.25, 1.5, 3.0];
    let t_nu4_vals: Vec<f64> = t_xs.iter().map(|&x| student_t_cdf(x, 4.0)).collect();
    let t_nu7_vals: Vec<f64> = t_xs.iter().map(|&x| student_t_cdf(x, 7.0)).collect();
    let ut_nu4_vals: Vec<f64> = t_xs
        .iter()
        .map(|&x| unit_variance_student_t_cdf(x, 4.0))
        .collect();
    let ut_nu7_vals: Vec<f64> = t_xs
        .iter()
        .map(|&x| unit_variance_student_t_cdf(x, 7.0))
        .collect();

    let strikes = [5900.0, 5950.0, 5985.0, 6000.0, 6015.0, 6050.0, 6100.0];
    let fat_probs: Vec<f64> = strikes
        .iter()
        .map(|&k| fat_tail_prob_above(6000.0, k, 0.16, 1.0 / 504.0, &cfg.pricing, None))
        .collect();

    let v_yes = vertical_spread_true_value(
        6000.0,
        5940.0,
        5955.0,
        0.16,
        1.0 / 504.0,
        Direction::Yes,
        &cfg.pricing,
    );
    let v_no = vertical_spread_true_value(
        6000.0,
        6045.0,
        6060.0,
        0.16,
        1.0 / 504.0,
        Direction::No,
        &cfg.pricing,
    );

    let weights = default_u_shaped_weights(cfg.volatility.bars_per_day);
    let tau_times = [
        TimeOfDay::hm(9, 30),
        TimeOfDay::hm(10, 45),
        TimeOfDay::hm(12, 0),
        TimeOfDay::hm(14, 15),
        TimeOfDay::hm(15, 50),
    ];
    let tau_effs: Vec<f64> = tau_times
        .iter()
        .map(|&t| effective_variance_tau(t, &weights, &cfg.volatility))
        .collect();

    let t2 = minimum_capital_table(&cfg, 0.85);
    let t2_rows: Vec<String> = t2
        .iter()
        .map(|r| {
            format!(
                "{{\"width\": {:.6}, \"max_risk_per_contract\": {:.15e}, \"min_capital_f10\": {:.15e}, \"min_capital_f15\": {:.15e}}}",
                r.width, r.max_risk_per_contract, r.min_capital_f10, r.min_capital_f15
            )
        })
        .collect();

    println!("{{");
    println!("  \"norm_cdf\": {},", format_num_array(&norm_vals));
    println!("  \"student_t_nu4\": {},", format_num_array(&t_nu4_vals));
    println!("  \"student_t_nu7\": {},", format_num_array(&t_nu7_vals));
    println!("  \"unit_var_t_nu4\": {},", format_num_array(&ut_nu4_vals));
    println!("  \"unit_var_t_nu7\": {},", format_num_array(&ut_nu7_vals));
    println!("  \"fat_tail_prob_above\": {},", format_num_array(&fat_probs));
    println!("  \"v_true_bull_put\": {:.15e},", v_yes);
    println!("  \"v_true_bear_call\": {:.15e},", v_no);
    println!("  \"default_u_shaped_weights\": {},", format_num_array(&weights));
    println!("  \"effective_variance_tau\": {},", format_num_array(&tau_effs));
    println!("  \"minimum_capital_table\": [{}]", t2_rows.join(", "));
    println!("}}");
}

fn print_usage() {
    eprintln!(
        "spx-0dte-bot-rs v0.1.0 (Zero-dependency Rust SPX 0DTE Quant Engine)\n\
         \n\
         Usage:\n\
           spx-0dte-bot-rs demo [--preset spx|xsp|equity|btc] [--days N] [--equity E] [--seed S] [--slippage X]\n\
           spx-0dte-bot-rs table2 [--preset spx|xsp|equity|btc]\n\
           spx-0dte-bot-rs tune [--preset ...] [--objective calmar|sharpe] [--days N] [--equity E] [--seed S] [--top K]\n\
           spx-0dte-bot-rs verify-math"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print_usage();
        process::exit(1);
    };
    let rest = &args[1..];
    match cmd.as_str() {
        "demo" => cmd_demo(rest),
        "table2" => cmd_table2(rest),
        "tune" => cmd_tune(rest),
        "verify-math" => cmd_verify_math(),
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("Unknown subcommand '{}'", other);
            print_usage();
            process::exit(1);
        }
    }
}
