use clap::{Parser, Subcommand};
use serde_json::json;
use spx_0dte_quant_bot::api::{handle_price_request, run_server};
use spx_0dte_quant_bot::backtest::{run_parallel_seed_sweep, run_synthetic_demo_backtest};
use spx_0dte_quant_bot::config::StrategyConfig;
use spx_0dte_quant_bot::sizing::minimum_capital_table;
use spx_0dte_quant_bot::tuner::{tune_table1_parameters, ObjectiveName};
use std::process::ExitCode;
use std::str::FromStr;

#[derive(Parser)]
#[command(
    name = "spx-0dte-bot",
    version,
    about = "High-performance Rust SPX 0DTE Vertical Credit Spread Quant Bot"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a synthetic 0DTE demo backtest
    Demo {
        #[arg(long, default_value = "spx")]
        preset: String,
        #[arg(long, default_value_t = 60)]
        days: usize,
        #[arg(long, default_value_t = 15_000.0)]
        equity: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.35)]
        slippage: f64,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print Table 2 minimum capital requirements
    Table2 {
        #[arg(long, default_value = "spx")]
        preset: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Grid-search Table 1 (*) parameters in parallel (Rayon) by Calmar or Sharpe
    Tune {
        #[arg(long, default_value = "spx")]
        preset: String,
        #[arg(long, default_value = "calmar")]
        objective: String,
        #[arg(long, default_value_t = 30)]
        days: usize,
        #[arg(long, default_value_t = 15_000.0)]
        equity: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run a parallel multi-seed synthetic backtest sweep (Rayon)
    Sweep {
        #[arg(long, default_value = "spx")]
        preset: String,
        #[arg(long, default_value_t = 60)]
        days: usize,
        #[arg(long, default_value_t = 15_000.0)]
        equity: f64,
        #[arg(long, default_value_t = 42)]
        base_seed: u64,
        #[arg(long, default_value_t = 16)]
        seeds: usize,
        #[arg(long, default_value_t = 0.35)]
        slippage: f64,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Price a single vertical credit spread with Black-Scholes Greeks & fat-tail valuation
    Price {
        #[arg(long, default_value = "spx")]
        preset: String,
        #[arg(long, default_value = "YES")]
        direction: String,
        #[arg(long)]
        spot: f64,
        #[arg(long)]
        k_short: f64,
        #[arg(long)]
        width: f64,
        #[arg(long)]
        credit: f64,
        #[arg(long, default_value_t = 0.16)]
        sigma: f64,
        #[arg(long, default_value = "11:30")]
        time_et: String,
        #[arg(long, default_value_t = 15_000.0)]
        equity: f64,
    },
    /// Run lightweight JSON REST API server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Demo {
            preset,
            days,
            equity,
            seed,
            slippage,
            json: as_json,
        } => {
            let cfg = StrategyConfig::for_preset(&preset)?;
            let res = run_synthetic_demo_backtest(days, equity, seed, slippage, &cfg);
            if as_json {
                let out = json!({
                    "symbol": cfg.product.symbol,
                    "days": days,
                    "initial_equity": res.initial_equity,
                    "final_equity": res.final_equity,
                    "total_return_pct": res.total_return_pct,
                    "max_drawdown_pct": res.max_drawdown_pct,
                    "calmar_ratio": if res.calmar_ratio.is_finite() { Some(res.calmar_ratio) } else { None },
                    "trades": res.trades.len(),
                    "win_rate_pct": res.win_rate() * 100.0,
                    "brier_score": res.brier,
                    "stage_counts": res.stage_counts,
                    "exit_counts": res.exit_counts,
                    "regime_summary": res.regime_summary,
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!(
                    "=== SPX 0DTE Quant Bot (Rust) — Synthetic Demo Backtest (preset={}) ===",
                    cfg.product.symbol
                );
                println!("Trading Days     : {days}");
                println!("Cash Settled     : {}", cfg.product.is_cash_settled);
                println!("Initial Equity   : ${:.2}", res.initial_equity);
                println!("Final Equity     : ${:.2}", res.final_equity);
                println!("Total Return     : {:+.2}%", res.total_return_pct);
                println!("Max Drawdown     : {:.2}%", res.max_drawdown_pct);
                println!("Calmar Ratio     : {:.2}", res.calmar_ratio);
                println!("Total Trades     : {}", res.trades.len());
                println!("Win Rate         : {:.2}%", res.win_rate() * 100.0);
                if let Some(b) = res.brier {
                    println!("Brier Score      : {b:.4}");
                }
                println!("Stage Breakdown  : {:?}", res.stage_counts);
                println!("Exit Breakdown   : {:?}", res.exit_counts);
                if !res.regime_summary.is_empty() {
                    println!("VIX Regimes:");
                    for (reg, stats) in &res.regime_summary {
                        println!(
                            "  {reg:10} -> trades={}, win_rate={:.1}%, pnl=${:+.2}",
                            stats.trades,
                            stats.win_rate * 100.0,
                            stats.total_pnl
                        );
                    }
                }
            }
        }
        Commands::Table2 {
            preset,
            json: as_json,
        } => {
            let cfg = StrategyConfig::for_preset(&preset)?;
            let rows = minimum_capital_table(&cfg, 0.85);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "symbol": cfg.product.symbol,
                        "p_mkt": 0.85,
                        "rows": rows,
                    }))
                    .unwrap()
                );
            } else {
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
        }
        Commands::Tune {
            preset,
            objective,
            days,
            equity,
            seed,
            top,
            json: as_json,
        } => {
            let cfg = StrategyConfig::for_preset(&preset)?;
            let obj = ObjectiveName::from_str(&objective)?;
            let trials = tune_table1_parameters(
                &cfg,
                obj,
                days,
                equity,
                seed,
                &[0.030, 0.035, 0.040],
                &[0.025, 0.030],
                &[0.025, 0.030],
                &[0.005, 0.015, 0.025],
                5,
            );
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&trials.into_iter().take(top).collect::<Vec<_>>())
                        .unwrap()
                );
            } else {
                println!(
                    "=== Table 1 Parameter Tuning (preset={}, objective={}, days={}) ===",
                    cfg.product.symbol,
                    obj.as_str().to_uppercase(),
                    days
                );
                for (i, tr) in trials.into_iter().take(top).enumerate() {
                    println!(
                        "#{}: {}={:.2} | CAGR={:+.1}% | MDD={:.1}% | trades={} | win={:.1}% | params={:?}",
                        i + 1,
                        obj.as_str(),
                        tr.score,
                        tr.cagr * 100.0,
                        tr.mdd * 100.0,
                        tr.trades,
                        tr.win_rate * 100.0,
                        tr.params
                    );
                }
            }
        }
        Commands::Sweep {
            preset,
            days,
            equity,
            base_seed,
            seeds,
            slippage,
            json: as_json,
        } => {
            let cfg = StrategyConfig::for_preset(&preset)?;
            let summary = run_parallel_seed_sweep(days, equity, base_seed, seeds, slippage, &cfg);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            } else {
                println!(
                    "=== Parallel Multi-Seed Sweep (preset={}, seeds={}, days={}) ===",
                    cfg.product.symbol, summary.seeds, days
                );
                println!("Mean Return      : {:+.2}%", summary.mean_return_pct);
                println!("Median Return    : {:+.2}%", summary.median_return_pct);
                println!("Mean Max DD      : {:.2}%", summary.mean_max_drawdown_pct);
                println!("Mean Win Rate    : {:.2}%", summary.mean_win_rate_pct);
                println!("Total Trades     : {}", summary.total_trades);
            }
        }
        Commands::Price {
            preset,
            direction,
            spot,
            k_short,
            width,
            credit,
            sigma,
            time_et,
            equity,
        } => {
            let payload = json!({
                "preset": preset,
                "direction": direction,
                "spot": spot,
                "k_short": k_short,
                "width": width,
                "credit": credit,
                "sigma": sigma,
                "time_et": time_et,
                "equity": equity,
            });
            let res = handle_price_request(&payload)?;
            println!("{}", serde_json::to_string_pretty(&res).unwrap());
        }
        Commands::Serve { host, port } => {
            run_server(&host, port)?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
