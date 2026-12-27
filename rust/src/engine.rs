//! Production backend orchestration: idempotency, risk kill-switches, persistent state, and JSONL audit log.

use crate::config::StrategyConfig;
use crate::execution::{build_entry_order_plan, BrokerAdapter};
use crate::models::{ScoredCandidate, SizingResult};
use chrono::{NaiveDate, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskLimits {
    pub max_daily_loss_pct: f64,
    pub max_total_drawdown_pct: f64,
    pub max_quote_age_seconds: i64,
    pub max_orders_per_day: usize,
}

impl Default for RiskLimits {
    fn default() -> Self {
        Self {
            max_daily_loss_pct: 0.05,
            max_total_drawdown_pct: 0.25,
            max_quote_age_seconds: 10,
            max_orders_per_day: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DayState {
    pub entries_count: usize,
    pub realized_pnl: f64,
    pub start_equity: f64,
    pub high_water_mark: f64,
    pub kill_switch_active: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedState {
    idempotency_keys: HashMap<String, (String, String)>,
    daily_state: HashMap<String, DayState>,
}

/// Persistent state store (in-memory or atomic JSON file-backed) for crash recovery & idempotency.
#[derive(Debug, Default)]
pub struct StateStore {
    path: Option<PathBuf>,
    state: PersistedState,
}

impl StateStore {
    pub fn in_memory() -> Self {
        Self::default()
    }

    pub fn from_file(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        let state = if path.exists() {
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())?
        } else {
            PersistedState::default()
        };
        Ok(Self {
            path: Some(path),
            state,
        })
    }

    /// Persist state atomically: write a temp file in the same directory,
    /// fsync it, then rename over the target (and fsync the directory on
    /// Unix). A crash mid-write therefore leaves either the old or the new
    /// checkpoint, never a truncated one. Errors are returned, never
    /// silently dropped: callers must not trade on unpersisted state.
    fn flush(&self) -> Result<(), String> {
        let Some(ref p) = self.path else {
            return Ok(());
        };
        let json_str = serde_json::to_string_pretty(&self.state).map_err(|e| e.to_string())?;
        let parent: &Path = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| format!("create state dir: {e}"))?;
        static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
        let tmp = parent.join(format!(
            ".{}.tmp-{}-{}",
            p.file_name().and_then(|n| n.to_str()).unwrap_or("state"),
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let write_tmp = || -> Result<(), String> {
            let mut fh = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| format!("create temp state file: {e}"))?;
            fh.write_all(json_str.as_bytes())
                .map_err(|e| format!("write temp state file: {e}"))?;
            fh.sync_all().map_err(|e| format!("fsync temp state file: {e}"))?;
            Ok(())
        };
        if let Err(e) = write_tmp() {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        fs::rename(&tmp, p).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("rename state file: {e}")
        })?;
        #[cfg(unix)]
        {
            if let Ok(dir) = fs::File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        Ok(())
    }

    pub fn get_idempotent_order(&self, key: &str) -> Option<&str> {
        self.state.idempotency_keys.get(key).map(|(oid, _)| oid.as_str())
    }

    pub fn record_idempotent_order(
        &mut self,
        key: &str,
        order_id: &str,
        now: NaiveDateTime,
    ) -> Result<(), String> {
        self.state
            .idempotency_keys
            .entry(key.to_string())
            .or_insert_with(|| (order_id.to_string(), now.to_string()));
        self.flush()
    }

    /// Replace a previously reserved idempotency placeholder with the real
    /// broker order id once submission returns.
    pub fn update_idempotent_order(&mut self, key: &str, order_id: &str) -> Result<(), String> {
        if let Some(entry) = self.state.idempotency_keys.get_mut(key) {
            entry.0 = order_id.to_string();
        }
        self.flush()
    }

    pub fn init_day(
        &mut self,
        trading_date: NaiveDate,
        start_equity: f64,
        hwm: f64,
    ) -> Result<(), String> {
        self.state
            .daily_state
            .entry(trading_date.to_string())
            .or_insert_with(|| DayState {
                entries_count: 0,
                realized_pnl: 0.0,
                start_equity,
                high_water_mark: start_equity.max(hwm),
                kill_switch_active: false,
            });
        self.flush()
    }

    pub fn get_day_state(&self, trading_date: NaiveDate) -> Option<&DayState> {
        self.state.daily_state.get(&trading_date.to_string())
    }

    pub fn record_entry(&mut self, trading_date: NaiveDate) -> Result<(), String> {
        match self.state.daily_state.get_mut(&trading_date.to_string()) {
            Some(ds) => {
                ds.entries_count += 1;
                self.flush()
            }
            None => Err("record_entry before init_day".into()),
        }
    }

    pub fn record_pnl(
        &mut self,
        trading_date: NaiveDate,
        pnl_delta: f64,
        new_equity: f64,
    ) -> Result<(), String> {
        match self.state.daily_state.get_mut(&trading_date.to_string()) {
            Some(ds) => {
                ds.realized_pnl += pnl_delta;
                ds.high_water_mark = ds.high_water_mark.max(new_equity);
                self.flush()
            }
            None => Err("record_pnl before init_day".into()),
        }
    }

    pub fn trigger_kill_switch(&mut self, trading_date: NaiveDate) -> Result<(), String> {
        match self.state.daily_state.get_mut(&trading_date.to_string()) {
            Some(ds) => {
                ds.kill_switch_active = true;
                self.flush()
            }
            None => Err("trigger_kill_switch before init_day".into()),
        }
    }
}

/// Append-only structured JSONL audit log for post-trade traceability.
#[derive(Debug, Default)]
pub struct AuditLogger {
    log_path: Option<PathBuf>,
    pub events: Vec<Value>,
}

impl AuditLogger {
    pub fn in_memory() -> Self {
        Self::default()
    }

    pub fn with_file(path: impl Into<PathBuf>) -> Self {
        let p = path.into();
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        Self {
            log_path: Some(p),
            events: Vec::new(),
        }
    }

    pub fn log(&mut self, event_type: &str, payload: Value, ts: Option<NaiveDateTime>) {
        let ts_str = ts
            .map(|t| t.format("%Y-%m-%dT%H:%M:%S").to_string())
            .unwrap_or_else(|| Utc::now().to_rfc3339());
        let mut obj = serde_json::Map::new();
        obj.insert("ts".into(), json!(ts_str));
        obj.insert("event".into(), json!(event_type));
        if let Value::Object(map) = payload {
            for (k, v) in map {
                obj.insert(k, v);
            }
        }
        let record = Value::Object(obj);
        if let Some(ref path) = self.log_path {
            if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(fh, "{record}");
            }
        }
        self.events.push(record);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingOutcome {
    pub accepted: bool,
    pub reason: String,
    pub order_id: Option<String>,
    pub idempotent_replay: bool,
}

/// Backend execution coordinator with circuit breakers and idempotent routing.
pub struct TradingEngine<B: BrokerAdapter> {
    pub cfg: StrategyConfig,
    pub broker: B,
    pub store: StateStore,
    pub audit: AuditLogger,
    pub risk: RiskLimits,
}

impl<B: BrokerAdapter> TradingEngine<B> {
    pub fn new(
        cfg: StrategyConfig,
        broker: B,
        store: StateStore,
        audit: AuditLogger,
        risk: RiskLimits,
    ) -> Self {
        Self {
            cfg,
            broker,
            store,
            audit,
            risk,
        }
    }

    pub fn route_entry(
        &mut self,
        now: NaiveDateTime,
        quote_timestamp: NaiveDateTime,
        scored: &ScoredCandidate,
        sizing: &SizingResult,
        current_equity: f64,
    ) -> RoutingOutcome {
        let today = now.date();
        if self.store.get_day_state(today).is_none() {
            if let Err(e) = self.store.init_day(today, current_equity, current_equity) {
                self.audit.log(
                    "ORDER_REJECTED",
                    json!({"reason": "STATE_PERSIST_FAILED", "detail": e}),
                    Some(now),
                );
                return RoutingOutcome {
                    accepted: false,
                    reason: "STATE_PERSIST_FAILED".into(),
                    order_id: None,
                    idempotent_replay: false,
                };
            }
        }
        let state = self.store.get_day_state(today).unwrap().clone();

        // 1. Stale market data feed guard
        let quote_age = (now - quote_timestamp).num_milliseconds() as f64 / 1000.0;
        if quote_age < -1.0 || quote_age > self.risk.max_quote_age_seconds as f64 {
            self.audit.log(
                "ORDER_REJECTED",
                json!({"reason": "STALE_QUOTE", "age_sec": quote_age}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: false,
                reason: "STALE_QUOTE".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        // 2. Kill switch & drawdown circuit breakers
        if state.kill_switch_active {
            self.audit.log(
                "ORDER_REJECTED",
                json!({"reason": "KILL_SWITCH_ACTIVE"}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: false,
                reason: "KILL_SWITCH_ACTIVE".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        let daily_loss_pct = if state.start_equity > 0.0 && state.realized_pnl < 0.0 {
            -state.realized_pnl / state.start_equity
        } else {
            0.0
        };
        if daily_loss_pct >= self.risk.max_daily_loss_pct {
            if let Err(e) = self.store.trigger_kill_switch(today) {
                self.audit.log(
                    "STATE_PERSIST_FAILED",
                    json!({"op": "trigger_kill_switch", "detail": e}),
                    Some(now),
                );
            }
            self.audit.log(
                "CIRCUIT_BREAKER_TRIPPED",
                json!({"reason": "MAX_DAILY_LOSS", "daily_loss_pct": daily_loss_pct}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: false,
                reason: "MAX_DAILY_LOSS".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        let hwm = state.high_water_mark.max(current_equity);
        let total_dd = if hwm > 0.0 {
            (hwm - current_equity) / hwm
        } else {
            0.0
        };
        if total_dd >= self.risk.max_total_drawdown_pct {
            if let Err(e) = self.store.trigger_kill_switch(today) {
                self.audit.log(
                    "STATE_PERSIST_FAILED",
                    json!({"op": "trigger_kill_switch", "detail": e}),
                    Some(now),
                );
            }
            self.audit.log(
                "CIRCUIT_BREAKER_TRIPPED",
                json!({"reason": "MAX_TOTAL_DRAWDOWN", "total_dd_pct": total_dd}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: false,
                reason: "MAX_TOTAL_DRAWDOWN".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        // 3. Sizing guard
        if sizing.contracts <= 0 {
            return RoutingOutcome {
                accepted: false,
                reason: "ZERO_CONTRACTS".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        // 4. Idempotency key prevents duplicate orders
        let cand = &scored.candidate;
        let idem_key = format!(
            "{}:{}:{}:{}:{}:{}",
            today,
            self.cfg.product.symbol,
            scored.stage.as_str(),
            cand.direction.as_str(),
            cand.k1,
            cand.k2
        );
        if let Some(existing_oid) = self.store.get_idempotent_order(&idem_key).map(str::to_string) {
            self.audit.log(
                "ORDER_IDEMPOTENT_REPLAY",
                json!({"key": idem_key, "order_id": existing_oid}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: true,
                reason: "IDEMPOTENT_REPLAY".into(),
                order_id: Some(existing_oid),
                idempotent_replay: true,
            };
        }

        if state.entries_count >= self.risk.max_orders_per_day {
            self.audit.log(
                "ORDER_REJECTED",
                json!({"reason": "DAILY_ENTRY_LIMIT"}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: false,
                reason: "DAILY_ENTRY_LIMIT".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        // 5. Reserve the idempotency key and the daily entry slot and
        // persist both BEFORE submitting. If persistence fails we must not
        // trade: after a restart the order would look new and could be
        // submitted again, bypassing the daily limit / kill switch.
        let reserved = self
            .store
            .record_idempotent_order(&idem_key, "PENDING", now)
            .and_then(|()| self.store.record_entry(today));
        if let Err(e) = reserved {
            self.audit.log(
                "ORDER_REJECTED",
                json!({"reason": "STATE_PERSIST_FAILED", "detail": e}),
                Some(now),
            );
            return RoutingOutcome {
                accepted: false,
                reason: "STATE_PERSIST_FAILED".into(),
                order_id: None,
                idempotent_replay: false,
            };
        }

        // 6. Atomic Cboe COB order submission
        let plan = build_entry_order_plan(scored, sizing.contracts, &self.cfg);
        let oid = self.broker.submit_vertical_combo(
            cand.direction,
            cand.k1,
            cand.k2,
            plan.contracts,
            plan.limit_credit,
            plan.style,
        );
        // The order is live now. If recording its id fails, the PENDING
        // reservation still blocks any duplicate after restart; surface
        // the failure instead of claiming a clean submission.
        let mut reason = "SUBMITTED".to_string();
        if let Err(e) = self.store.update_idempotent_order(&idem_key, &oid) {
            self.audit.log(
                "STATE_PERSIST_FAILED",
                json!({"op": "update_idempotent_order", "order_id": oid, "detail": e}),
                Some(now),
            );
            reason = "SUBMITTED_STATE_PERSIST_FAILED".into();
        }
        self.audit.log(
            "ORDER_SUBMITTED",
            json!({
                "order_id": oid,
                "idem_key": idem_key,
                "style": plan.style.as_str(),
                "contracts": plan.contracts,
                "limit_credit": plan.limit_credit,
                "min_credit": plan.min_acceptable_credit,
            }),
            Some(now),
        );
        RoutingOutcome {
            accepted: true,
            reason,
            order_id: Some(oid),
            idempotent_replay: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "spx-engine-test-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn flush_is_atomic_and_reloadable() {
        let dir = temp_dir("atomic");
        let path = dir.join("state.json");
        let date = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
        let mut store = StateStore::from_file(&path).unwrap();
        store.init_day(date, 20_000.0, 20_000.0).unwrap();
        store
            .record_idempotent_order("k", "oid-1", date.and_hms_opt(11, 30, 0).unwrap())
            .unwrap();
        // No temp file is left behind and the checkpoint reloads intact.
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty());
        let reloaded = StateStore::from_file(&path).unwrap();
        assert_eq!(reloaded.get_idempotent_order("k"), Some("oid-1"));
        assert!(reloaded.get_day_state(date).is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_failure_is_returned_not_swallowed() {
        // Parent path is a regular file, so creating the state dir fails.
        let dir = temp_dir("fail");
        let blocker = dir.join("blocker");
        fs::write(&blocker, b"x").unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
        let mut store = StateStore::from_file(blocker.join("state.json")).unwrap();
        assert!(store.init_day(date, 20_000.0, 20_000.0).is_err());
        assert!(store
            .record_idempotent_order("k", "oid", date.and_hms_opt(11, 30, 0).unwrap())
            .is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
