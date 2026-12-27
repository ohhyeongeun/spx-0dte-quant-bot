//! Validated CSV loaders for historical 15m OHLCV bars and 1m option chains.

use crate::models::{Bar15m, OptionQuote};
use chrono::NaiveDateTime;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct BarCsvRow {
    timestamp: String,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    #[serde(default)]
    volume: Option<f64>,
}

fn parse_iso_timestamp(raw: &str) -> Result<NaiveDateTime, String> {
    let s = raw.trim();
    NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S")
        .or_else(|_| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S"))
        .or_else(|_| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f"))
        .map_err(|e| format!("Invalid timestamp '{s}': {e}"))
}

/// Load and validate completed 15-minute OHLCV bars from CSV.
pub fn load_bars_15m_csv(path: impl AsRef<Path>) -> Result<Vec<Bar15m>, String> {
    let mut rdr = csv::Reader::from_path(path.as_ref())
        .map_err(|e| format!("Failed to open CSV {:?}: {e}", path.as_ref()))?;

    let mut bars = Vec::new();
    let mut prev_ts: Option<NaiveDateTime> = None;

    for (idx, row_res) in rdr.deserialize::<BarCsvRow>().enumerate() {
        let line_no = idx + 2;
        let row = row_res.map_err(|e| format!("Line {line_no}: CSV parse error: {e}"))?;
        let ts = parse_iso_timestamp(&row.timestamp)?;
        if let Some(pts) = prev_ts {
            if ts <= pts {
                return Err(format!(
                    "Line {line_no}: non-monotonic timestamp {ts} <= {pts}"
                ));
            }
        }
        let o = row.open;
        let h = row.high;
        let l = row.low;
        let c = row.close;
        if l <= 0.0 || o <= 0.0 || h < o.max(c) || l > o.min(c) {
            return Err(format!(
                "Line {line_no}: inconsistent OHLC ({o}, {h}, {l}, {c})"
            ));
        }
        bars.push(Bar15m {
            timestamp: ts,
            open: o,
            high: h,
            low: l,
            close: c,
            volume: row.volume.unwrap_or(0.0),
        });
        prev_ts = Some(ts);
    }

    Ok(bars)
}

#[derive(Debug, Deserialize)]
struct OptionQuoteCsvRow {
    strike: f64,
    right: String,
    bid: f64,
    ask: f64,
    bid_size: f64,
    ask_size: f64,
    #[serde(default)]
    iv: Option<String>,
}

/// Load and sanitize an NBBO 0DTE option chain snapshot from CSV.
/// Automatically skips crossed or negative quotes.
pub fn load_option_chain_csv(path: impl AsRef<Path>) -> Result<Vec<OptionQuote>, String> {
    let mut rdr = csv::Reader::from_path(path.as_ref())
        .map_err(|e| format!("Failed to open CSV {:?}: {e}", path.as_ref()))?;

    let mut quotes = Vec::new();
    for (idx, row_res) in rdr.deserialize::<OptionQuoteCsvRow>().enumerate() {
        let line_no = idx + 2;
        let row = row_res.map_err(|e| format!("Line {line_no}: CSV parse error: {e}"))?;
        let right_str = row.right.trim().to_ascii_uppercase();
        let right = match right_str.as_str() {
            "P" => 'P',
            "C" => 'C',
            _ => continue,
        };
        if row.strike <= 0.0 || row.bid < 0.0 || row.ask < row.bid {
            continue;
        }
        let iv = row
            .iv
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|s| s.parse::<f64>().ok());

        quotes.push(OptionQuote {
            strike: row.strike,
            right,
            bid: row.bid,
            ask: row.ask,
            bid_size: (row.bid_size as i32).max(0),
            ask_size: (row.ask_size as i32).max(0),
            iv,
        });
    }

    Ok(quotes)
}
