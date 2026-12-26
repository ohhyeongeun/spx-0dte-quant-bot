"""Production backend orchestration: idempotency, risk kill-switches, SQLite state, and JSONL audit log."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.execution import BrokerAdapter, build_entry_order_plan
from spx_0dte_bot.models import ScoredCandidate, SizingResult


@dataclass(frozen=True)
class RiskLimits:
    """Backend safety guardrails enforced before any broker order is routed."""

    max_daily_loss_pct: float = 0.05  # Halt new entries if intraday drawdown >= 5%
    max_total_drawdown_pct: float = 0.25  # Kill switch if equity drawdown from HWM >= 25%
    max_quote_age_seconds: int = 10  # Reject stale market data feeds
    max_orders_per_day: int = 1


class StateStore:
    """SQLite (WAL mode) persistent state store for crash recovery and idempotency."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                key TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS daily_state (
                trading_date TEXT PRIMARY KEY,
                entries_count INTEGER NOT NULL DEFAULT 0,
                realized_pnl REAL NOT NULL DEFAULT 0.0,
                start_equity REAL NOT NULL,
                high_water_mark REAL NOT NULL,
                kill_switch_active INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self._conn.commit()

    def get_idempotent_order(self, key: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT order_id FROM idempotency_keys WHERE key = ?", (key,)
        ).fetchone()
        return str(row[0]) if row else None

    def record_idempotent_order(self, key: str, order_id: str, now: datetime) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO idempotency_keys (key, order_id, created_at) VALUES (?, ?, ?)",
            (key, order_id, now.isoformat()),
        )
        self._conn.commit()

    def init_day(self, trading_date: date, start_equity: float, hwm: float) -> None:
        self._conn.execute(
            """
            INSERT OR IGNORE INTO daily_state
            (trading_date, entries_count, realized_pnl, start_equity, high_water_mark, kill_switch_active)
            VALUES (?, 0, 0.0, ?, ?, 0)
            """,
            (trading_date.isoformat(), start_equity, max(start_equity, hwm)),
        )
        self._conn.commit()

    def get_day_state(self, trading_date: date) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            """
            SELECT entries_count, realized_pnl, start_equity, high_water_mark, kill_switch_active
            FROM daily_state WHERE trading_date = ?
            """,
            (trading_date.isoformat(),),
        ).fetchone()
        if not row:
            return None
        return {
            "entries_count": int(row[0]),
            "realized_pnl": float(row[1]),
            "start_equity": float(row[2]),
            "high_water_mark": float(row[3]),
            "kill_switch_active": bool(row[4]),
        }

    def record_entry(self, trading_date: date) -> None:
        self._conn.execute(
            "UPDATE daily_state SET entries_count = entries_count + 1 WHERE trading_date = ?",
            (trading_date.isoformat(),),
        )
        self._conn.commit()

    def record_pnl(self, trading_date: date, pnl_delta: float, new_equity: float) -> None:
        self._conn.execute(
            """
            UPDATE daily_state
            SET realized_pnl = realized_pnl + ?,
                high_water_mark = MAX(high_water_mark, ?)
            WHERE trading_date = ?
            """,
            (pnl_delta, new_equity, trading_date.isoformat()),
        )
        self._conn.commit()

    def trigger_kill_switch(self, trading_date: date) -> None:
        self._conn.execute(
            "UPDATE daily_state SET kill_switch_active = 1 WHERE trading_date = ?",
            (trading_date.isoformat(),),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class AuditLogger:
    """Append-only structured JSONL audit log for regulatory/post-trade traceability."""

    def __init__(self, log_path: Optional[str | Path] = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self.events: list[Dict[str, Any]] = []
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event_type: str, payload: Dict[str, Any], ts: Optional[datetime] = None) -> None:
        record = {
            "ts": (ts or datetime.utcnow()).isoformat(),
            "event": event_type,
            **payload,
        }
        self.events.append(record)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class RoutingOutcome:
    """Result of passing a scored entry through backend risk gates & broker routing."""

    accepted: bool
    reason: str
    order_id: Optional[str] = None
    idempotent_replay: bool = False


class TradingEngine:
    """Senior-backend execution coordinator with circuit breakers and idempotent routing."""

    def __init__(
        self,
        cfg: StrategyConfig,
        broker: BrokerAdapter,
        store: StateStore,
        audit: AuditLogger,
        risk_limits: Optional[RiskLimits] = None,
    ) -> None:
        self.cfg = cfg
        self.broker = broker
        self.store = store
        self.audit = audit
        self.risk = risk_limits or RiskLimits()

    def route_entry(
        self,
        now: datetime,
        quote_timestamp: datetime,
        scored: ScoredCandidate,
        sizing: SizingResult,
        current_equity: float,
    ) -> RoutingOutcome:
        """Validate feed freshness, circuit breakers, and idempotency before submitting combo order."""
        today = now.date()
        state = self.store.get_day_state(today)
        if state is None:
            self.store.init_day(today, current_equity, current_equity)
            state = self.store.get_day_state(today)
        assert state is not None

        # 1. Stale market data feed guard
        quote_age = (now - quote_timestamp).total_seconds()
        if quote_age < -1.0 or quote_age > self.risk.max_quote_age_seconds:
            self.audit.log("ORDER_REJECTED", {"reason": "STALE_QUOTE", "age_sec": quote_age}, now)
            return RoutingOutcome(accepted=False, reason="STALE_QUOTE")

        # 2. Kill switch & drawdown circuit breakers
        if state["kill_switch_active"]:
            self.audit.log("ORDER_REJECTED", {"reason": "KILL_SWITCH_ACTIVE"}, now)
            return RoutingOutcome(accepted=False, reason="KILL_SWITCH_ACTIVE")

        daily_loss_pct = (
            -state["realized_pnl"] / state["start_equity"]
            if state["start_equity"] > 0 and state["realized_pnl"] < 0
            else 0.0
        )
        if daily_loss_pct >= self.risk.max_daily_loss_pct:
            self.store.trigger_kill_switch(today)
            self.audit.log(
                "CIRCUIT_BREAKER_TRIPPED",
                {"reason": "MAX_DAILY_LOSS", "daily_loss_pct": daily_loss_pct},
                now,
            )
            return RoutingOutcome(accepted=False, reason="MAX_DAILY_LOSS")

        hwm = max(state["high_water_mark"], current_equity)
        total_dd = (hwm - current_equity) / hwm if hwm > 0 else 0.0
        if total_dd >= self.risk.max_total_drawdown_pct:
            self.store.trigger_kill_switch(today)
            self.audit.log(
                "CIRCUIT_BREAKER_TRIPPED",
                {"reason": "MAX_TOTAL_DRAWDOWN", "total_dd_pct": total_dd},
                now,
            )
            return RoutingOutcome(accepted=False, reason="MAX_TOTAL_DRAWDOWN")

        # 3. Sizing & daily entry cap
        if sizing.contracts <= 0:
            return RoutingOutcome(accepted=False, reason="ZERO_CONTRACTS")

        # 4. Idempotency key prevents duplicate orders on retries/restarts
        cand = scored.candidate
        idem_key = f"{today.isoformat()}:{self.cfg.product.symbol}:{scored.stage.value}:{cand.direction.value}:{cand.k1}:{cand.k2}"
        existing_oid = self.store.get_idempotent_order(idem_key)
        if existing_oid is not None:
            self.audit.log("ORDER_IDEMPOTENT_REPLAY", {"key": idem_key, "order_id": existing_oid}, now)
            return RoutingOutcome(
                accepted=True,
                reason="IDEMPOTENT_REPLAY",
                order_id=existing_oid,
                idempotent_replay=True,
            )

        if state["entries_count"] >= self.risk.max_orders_per_day:
            self.audit.log("ORDER_REJECTED", {"reason": "DAILY_ENTRY_LIMIT"}, now)
            return RoutingOutcome(accepted=False, reason="DAILY_ENTRY_LIMIT")

        # 5. Atomic Cboe COB order submission
        plan = build_entry_order_plan(scored, sizing.contracts, self.cfg)
        oid = self.broker.submit_vertical_combo(
            direction=cand.direction,
            k1=cand.k1,
            k2=cand.k2,
            contracts=plan.contracts,
            limit_price=plan.limit_credit,
            style=plan.style,
        )
        self.store.record_idempotent_order(idem_key, oid, now)
        self.store.record_entry(today)
        self.audit.log(
            "ORDER_SUBMITTED",
            {
                "order_id": oid,
                "idem_key": idem_key,
                "style": plan.style.value,
                "contracts": plan.contracts,
                "limit_credit": plan.limit_credit,
                "min_credit": plan.min_acceptable_credit,
            },
            now,
        )
        return RoutingOutcome(accepted=True, reason="SUBMITTED", order_id=oid)
