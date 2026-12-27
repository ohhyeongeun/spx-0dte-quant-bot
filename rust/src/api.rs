//! Lightweight zero-external-runtime HTTP/1.1 JSON REST API server for SPX 0DTE Quant Bot.
//!
//! Endpoints:
//! - GET  /health
//! - GET  /api/v1/table2?preset=spx
//! - POST /api/v1/price
//! - POST /api/v1/backtest
//! - POST /api/v1/tune

use crate::backtest::run_synthetic_demo_backtest;
use crate::config::StrategyConfig;
use crate::execution::{compute_breach_distance, compute_tp_debit_limit};
use crate::models::Direction;
use crate::pricing::{
    bs_option_greeks, bs_win_prob, effective_cost, normalized_market_cost, satisfies_min_width,
    vertical_spread_true_value,
};
use crate::signals::expected_log_growth;
use crate::sizing::minimum_capital_table;
use crate::tuner::{tune_table1_parameters, ObjectiveName};
use crate::volatility::{default_u_shaped_weights, effective_variance_tau, wall_clock_tau};
use chrono::NaiveTime;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const MAX_BODY_BYTES: usize = 65_536;
static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

fn round_dp(v: f64, dp: i32) -> f64 {
    let f = 10_f64.powi(dp);
    (v * f).round() / f
}

pub fn parse_et_time(raw: &str) -> Result<NaiveTime, String> {
    let parts: Vec<&str> = raw.trim().split(':').collect();
    if parts.len() != 2 {
        return Err("time_et must be HH:MM (e.g. '11:30')".into());
    }
    let hh: u32 = parts[0]
        .parse()
        .map_err(|_| "time_et hour must be integer".to_string())?;
    let mm: u32 = parts[1]
        .parse()
        .map_err(|_| "time_et minute must be integer".to_string())?;
    if !(9..=16).contains(&hh) || mm > 59 {
        return Err("time_et out of regular trading hours".into());
    }
    NaiveTime::from_hms_opt(hh, mm, 0).ok_or_else(|| "invalid time_et".into())
}

pub fn handle_price_request(payload: &Value) -> Result<Value, String> {
    let preset = payload
        .get("preset")
        .and_then(Value::as_str)
        .unwrap_or("spx");
    let mut cfg = StrategyConfig::for_preset(preset)?;
    if let Some(fee) = payload.get("fee_per_leg").and_then(Value::as_f64) {
        cfg.product.fee_per_leg = fee;
    }
    if let Some(nu_d) = payload.get("nu_down").and_then(Value::as_f64) {
        cfg.pricing.nu_down = nu_d;
    }
    if let Some(nu_u) = payload.get("nu_up").and_then(Value::as_f64) {
        cfg.pricing.nu_up = nu_u;
    }

    let direction = Direction::from_str(
        payload
            .get("direction")
            .and_then(Value::as_str)
            .unwrap_or("YES"),
    )?;
    let spot = payload
        .get("spot")
        .and_then(Value::as_f64)
        .ok_or("missing numeric field 'spot'")?;
    let k_short = payload
        .get("k_short")
        .and_then(Value::as_f64)
        .ok_or("missing numeric field 'k_short'")?;
    let width = payload
        .get("width")
        .and_then(Value::as_f64)
        .ok_or("missing numeric field 'width'")?;
    let credit = payload
        .get("credit")
        .and_then(Value::as_f64)
        .ok_or("missing numeric field 'credit'")?;
    let mut sigma = payload
        .get("sigma")
        .and_then(Value::as_f64)
        .unwrap_or(0.16);
    if sigma > 2.0 {
        sigma /= 100.0;
    }
    let equity = payload
        .get("equity")
        .and_then(Value::as_f64)
        .unwrap_or(15_000.0);
    let t_et = parse_et_time(
        payload
            .get("time_et")
            .and_then(Value::as_str)
            .unwrap_or("11:30"),
    )?;

    if spot <= 0.0 || width <= 0.0 || credit <= 0.0 || credit >= width || sigma <= 0.0 {
        return Err(
            "Invalid numeric inputs: require spot>0, width>0, 0<credit<width, sigma>0".into(),
        );
    }

    let (k1, k2) = if direction == Direction::YES {
        (k_short - width, k_short)
    } else {
        (k_short, k_short + width)
    };
    let k_mid = 0.5 * (k1 + k2);

    let weights = default_u_shaped_weights(cfg.volatility.bars_per_day);
    let t_wall = wall_clock_tau(t_et, &cfg.volatility);
    let t_eff = effective_variance_tau(t_et, &weights, &cfg.volatility)?;

    let p_mkt = normalized_market_cost(credit, width)?;
    let c_rt = effective_cost(credit, width, &cfg.product, true)?;
    let c_exp = effective_cost(credit, width, &cfg.product, false)?;
    let p_bs = bs_win_prob(spot, k_mid, sigma, t_wall, direction)?;
    let v_true = vertical_spread_true_value(spot, k1, k2, sigma, t_eff, direction, &cfg.pricing)?;
    let edge = v_true - c_rt;

    let v_eff = v_true.min(c_rt + cfg.sizing.e_max);
    let f_star = ((v_eff - c_rt) / (1.0 - c_rt).max(1e-9)).max(0.0);
    let f_alloc = (cfg.sizing.kelly_kappa * f_star).min(cfg.sizing.f_max);
    let g_val = expected_log_growth(v_true, c_rt, f_alloc);
    let risk_per_ct = cfg.product.contract_multiplier as f64 * width * c_rt;
    let contracts = if risk_per_ct > 0.0 {
        ((equity * f_alloc) / risk_per_ct).floor() as i32
    } else {
        0
    };

    let delta_breach = compute_breach_distance(sigma, &cfg);
    let breach_price = if direction == Direction::YES {
        k2 * (1.0 - delta_breach)
    } else {
        k1 * (1.0 + delta_breach)
    };

    let right = if direction == Direction::YES { 'P' } else { 'C' };
    let short_greeks = bs_option_greeks(spot, k_short, sigma, t_wall, right);

    Ok(json!({
        "symbol": cfg.product.symbol,
        "direction": direction.as_str(),
        "k1": k1,
        "k2": k2,
        "width": width,
        "is_otm": if direction == Direction::YES { k_short < spot } else { k_short > spot },
        "min_width_ok": satisfies_min_width(width, &cfg.product),
        "p_mkt": round_dp(p_mkt, 6),
        "c_roundtrip": round_dp(c_rt, 6),
        "c_expiry": round_dp(c_exp, 6),
        "p_bs_mid": round_dp(p_bs, 6),
        "v_true": round_dp(v_true, 6),
        "edge": round_dp(edge, 6),
        "f_alloc": round_dp(f_alloc, 6),
        "contracts": contracts,
        "expected_log_growth_bps": round_dp(g_val * 10_000.0, 4),
        "tau_wall_day_pct": round_dp(t_wall * 252.0 * 100.0, 2),
        "tau_eff_day_pct": round_dp(t_eff * 252.0 * 100.0, 2),
        "tp_debit_limit": compute_tp_debit_limit(width, &cfg),
        "breach_price": round_dp(breach_price, 2),
        "is_cash_settled": cfg.product.is_cash_settled,
        "short_leg_greeks": {
            "delta": round_dp(short_greeks.delta, 5),
            "gamma": round_dp(short_greeks.gamma, 6),
            "vega": round_dp(short_greeks.vega, 5),
            "theta_daily": round_dp(short_greeks.theta_daily, 4),
        }
    }))
}

pub fn handle_backtest_request(payload: &Value) -> Result<Value, String> {
    let preset = payload
        .get("preset")
        .and_then(Value::as_str)
        .unwrap_or("spx");
    let days = payload.get("days").and_then(Value::as_u64).unwrap_or(60) as usize;
    let equity = payload
        .get("equity")
        .and_then(Value::as_f64)
        .unwrap_or(15_000.0);
    let seed = payload.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let slippage = payload
        .get("slippage")
        .and_then(Value::as_f64)
        .unwrap_or(0.35);

    if !(5..=252).contains(&days) {
        return Err("days must be between 5 and 252".into());
    }
    if equity <= 0.0 {
        return Err("equity must be positive".into());
    }
    if !(0.0..=1.0).contains(&slippage) {
        return Err("slippage must be in [0, 1]".into());
    }

    let cfg = StrategyConfig::for_preset(preset)?;
    let res = run_synthetic_demo_backtest(days, equity, seed, slippage, &cfg);
    let calmar = if res.calmar_ratio.is_finite() {
        Some(round_dp(res.calmar_ratio, 3))
    } else {
        None
    };

    Ok(json!({
        "symbol": cfg.product.symbol,
        "days": days,
        "initial_equity": res.initial_equity,
        "final_equity": round_dp(res.final_equity, 2),
        "total_return_pct": round_dp(res.total_return_pct, 2),
        "max_drawdown_pct": round_dp(res.max_drawdown_pct, 2),
        "calmar_ratio": calmar,
        "trades_count": res.trades.len(),
        "win_rate_pct": round_dp(res.win_rate() * 100.0, 2),
        "brier_score": res.brier.map(|b| round_dp(b, 5)),
        "stage_counts": res.stage_counts,
        "exit_counts": res.exit_counts,
        "regime_summary": res.regime_summary,
    }))
}

pub fn handle_tune_request(payload: &Value) -> Result<Value, String> {
    let preset = payload
        .get("preset")
        .and_then(Value::as_str)
        .unwrap_or("spx");
    let objective = ObjectiveName::from_str(
        payload
            .get("objective")
            .and_then(Value::as_str)
            .unwrap_or("calmar"),
    )?;
    let days = payload.get("days").and_then(Value::as_u64).unwrap_or(30) as usize;
    let equity = payload
        .get("equity")
        .and_then(Value::as_f64)
        .unwrap_or(15_000.0);
    let seed = payload.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let top = payload
        .get("top")
        .and_then(Value::as_u64)
        .unwrap_or(5)
        .clamp(1, 20) as usize;

    let cfg = StrategyConfig::for_preset(preset)?;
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

    let top_trials: Vec<Value> = trials
        .into_iter()
        .take(top)
        .map(|t| {
            json!({
                "params": t.params,
                "score": if t.score.is_finite() { Some(round_dp(t.score, 4)) } else { None },
                "cagr_pct": round_dp(t.cagr * 100.0, 2),
                "mdd_pct": round_dp(t.mdd * 100.0, 2),
                "trades": t.trades,
                "win_rate_pct": round_dp(t.win_rate * 100.0, 2),
            })
        })
        .collect();

    Ok(json!({
        "symbol": cfg.product.symbol,
        "objective": objective.as_str(),
        "top_trials": top_trials,
    }))
}

fn handle_client(mut stream: TcpStream, started_at: Instant) {
    let t0 = Instant::now();
    let req_id = format!("req-{:08x}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));

    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() || request_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let full_path = parts[1];

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let (status, reason, body) = if method == "OPTIONS" {
        (204, "No Content", Value::Null)
    } else if content_length > MAX_BODY_BYTES {
        (
            413,
            "Payload Too Large",
            json!({"error": "bad_request", "detail": "Payload exceeds 64 KiB limit"}),
        )
    } else {
        let mut raw_body = vec![0u8; content_length];
        if content_length > 0 && reader.read_exact(&mut raw_body).is_err() {
            return;
        }
        let (path, query) = full_path.split_once('?').unwrap_or((full_path, ""));

        match (method, path) {
            ("GET", "/health") => (
                200,
                "OK",
                json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "uptime_seconds": round_dp(started_at.elapsed().as_secs_f64(), 2),
                    "presets": ["spx", "xsp", "equity", "btc"],
                }),
            ),
            ("GET", "/api/v1/table2") => {
                let preset = query
                    .split('&')
                    .find_map(|kv| kv.strip_prefix("preset="))
                    .unwrap_or("spx");
                match StrategyConfig::for_preset(preset) {
                    Ok(cfg) => (
                        200,
                        "OK",
                        json!({
                            "symbol": cfg.product.symbol,
                            "p_mkt": 0.85,
                            "rows": minimum_capital_table(&cfg, 0.85),
                        }),
                    ),
                    Err(e) => (
                        400,
                        "Bad Request",
                        json!({"error": "validation_error", "detail": e}),
                    ),
                }
            }
            ("POST", "/api/v1/price")
            | ("POST", "/api/v1/backtest")
            | ("POST", "/api/v1/tune") => {
                let parsed: Result<Value, _> = if raw_body.is_empty() {
                    Ok(json!({}))
                } else {
                    serde_json::from_slice(&raw_body)
                };
                match parsed {
                    Err(e) => (
                        400,
                        "Bad Request",
                        json!({"error": "bad_request", "detail": format!("Invalid JSON body: {e}")}),
                    ),
                    Ok(payload) => {
                        let res = match path {
                            "/api/v1/price" => handle_price_request(&payload),
                            "/api/v1/backtest" => handle_backtest_request(&payload),
                            "/api/v1/tune" => handle_tune_request(&payload),
                            _ => unreachable!(),
                        };
                        match res {
                            Ok(data) => (200, "OK", data),
                            Err(e) => (
                                400,
                                "Bad Request",
                                json!({"error": "validation_error", "detail": e}),
                            ),
                        }
                    }
                }
            }
            _ => (
                404,
                "Not Found",
                json!({"error": "not_found", "path": path}),
            ),
        }
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let body_bytes = if body.is_null() {
        Vec::new()
    } else {
        serde_json::to_vec(&body).unwrap_or_default()
    };

    let response_head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, X-Request-ID\r\n\
         X-Request-ID: {req_id}\r\n\
         X-Process-Time-Ms: {elapsed_ms:.2}\r\n\
         Connection: close\r\n\r\n",
        body_bytes.len()
    );

    let _ = stream.write_all(response_head.as_bytes());
    let _ = stream.write_all(&body_bytes);
    let _ = stream.flush();
}

/// Run the HTTP/1.1 REST API server on `host:port`.
pub fn run_server(host: &str, port: u16) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    let started_at = Instant::now();
    println!("SPX 0DTE Quant Bot API listening on http://{addr}");
    for stream in listener.incoming().flatten() {
        std::thread::spawn(move || handle_client(stream, started_at));
    }
    Ok(())
}
