"""Backend integration tests: idempotency, kill-switches, SQLite WAL, data IO, and REST API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from http.client import HTTPConnection
from pathlib import Path

from spx_0dte_bot.api import create_server
from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.data_io import load_bars_15m_csv, load_option_chain_csv
from spx_0dte_bot.engine import AuditLogger, RiskLimits, StateStore, TradingEngine
from spx_0dte_bot.execution import IBKRBrokerStub
from spx_0dte_bot.models import (
    Direction,
    OptionQuote,
    ScoredCandidate,
    SignalStage,
    SizingResult,
    VerticalSpreadCandidate,
)


def _dummy_scored() -> ScoredCandidate:
    cand = VerticalSpreadCandidate(
        direction=Direction.YES,
        k1=5940.0,
        k2=5950.0,
        short_leg=OptionQuote(5950.0, "P", 2.00, 2.05, 50, 50),
        long_leg=OptionQuote(5940.0, "P", 0.50, 0.55, 50, 50),
    )
    return ScoredCandidate(
        stage=SignalStage.US_TR,
        candidate=cand,
        p_bs_mid=0.80,
        v_true=0.90,
        v_stage=0.91,
        c_mid=0.855,
        c_natural=0.860,
        edge_mid=0.055,
        edge_natural=0.050,
        kelly_fraction=0.10,
        expected_log_growth=0.002,
        behind_anchor=True,
    )


class TestTradingEngineBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = StrategyConfig()
        self.broker = IBKRBrokerStub()
        self.store = StateStore(":memory:")
        self.audit = AuditLogger()
        self.engine = TradingEngine(
            cfg=self.cfg,
            broker=self.broker,
            store=self.store,
            audit=self.audit,
            risk_limits=RiskLimits(max_daily_loss_pct=0.05, max_total_drawdown_pct=0.20),
        )
        self.sizing = SizingResult(0.91, 0.35, 0.10, 2, 2, 4, 12)

    def tearDown(self) -> None:
        self.store.close()

    def test_idempotency_prevents_duplicate_orders(self) -> None:
        now = datetime(2025, 3, 10, 11, 0, 0)
        scored = _dummy_scored()
        r1 = self.engine.route_entry(now, now - timedelta(seconds=2), scored, self.sizing, 20_000.0)
        r2 = self.engine.route_entry(now, now - timedelta(seconds=1), scored, self.sizing, 20_000.0)
        self.assertTrue(r1.accepted)
        self.assertFalse(r1.idempotent_replay)
        self.assertTrue(r2.accepted)
        self.assertTrue(r2.idempotent_replay)
        self.assertEqual(r1.order_id, r2.order_id)
        self.assertEqual(len(self.broker.submitted_orders), 1)

    def test_stale_quote_and_daily_loss_kill_switch(self) -> None:
        now = datetime(2025, 3, 11, 11, 0, 0)
        scored = _dummy_scored()
        stale = self.engine.route_entry(now, now - timedelta(seconds=25), scored, self.sizing, 20_000.0)
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.reason, "STALE_QUOTE")

        # Trip daily loss limit (-6% loss > 5% max)
        self.store.record_pnl(now.date(), -1200.0, 18_800.0)
        tripped = self.engine.route_entry(now, now - timedelta(seconds=1), scored, self.sizing, 18_800.0)
        self.assertFalse(tripped.accepted)
        self.assertEqual(tripped.reason, "MAX_DAILY_LOSS")
        self.assertTrue(self.store.get_day_state(now.date())["kill_switch_active"])


class TestDataIO(unittest.TestCase):
    def test_bars_and_chain_csv_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bars_path = Path(tmp) / "bars.csv"
            bars_path.write_text(
                "timestamp,open,high,low,close,volume\n"
                "2025-03-10T09:45:00,6000,6010,5995,6005,100000\n"
                "2025-03-10T10:00:00,6005,6015,6000,6012,110000\n",
                encoding="utf-8",
            )
            bars = load_bars_15m_csv(bars_path)
            self.assertEqual(len(bars), 2)

            chain_path = Path(tmp) / "chain.csv"
            chain_path.write_text(
                "strike,right,bid,ask,bid_size,ask_size,iv\n"
                "5950,P,2.00,2.10,40,40,0.18\n"
                "5940,P,2.50,2.00,40,40,0.18\n",  # crossed quote skipped
                encoding="utf-8",
            )
            quotes = load_option_chain_csv(chain_path)
            self.assertEqual(len(quotes), 1)


class TestRestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict, dict]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data is not None else {}
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return resp.status, parsed, dict(resp.getheaders())
        finally:
            conn.close()

    def test_health_and_table2(self) -> None:
        code, body, hdrs = self._req("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertIn("X-Request-ID", hdrs)

        code2, body2, _ = self._req("GET", "/api/v1/table2?preset=xsp")
        self.assertEqual(code2, 200)
        self.assertEqual(body2["symbol"], "XSP")
        self.assertEqual(len(body2["rows"]), 3)

    def test_price_and_backtest_and_validation(self) -> None:
        code, body, _ = self._req(
            "POST",
            "/api/v1/price",
            {
                "preset": "spx",
                "direction": "YES",
                "spot": 6000,
                "k_short": 5950,
                "width": 10,
                "credit": 1.50,
                "sigma": 16.0,
                "time_et": "11:30",
                "equity": 15000,
            },
        )
        self.assertEqual(code, 200)
        self.assertAlmostEqual(body["c_roundtrip"], 0.855, places=4)
        self.assertTrue(body["is_otm"])

        code_bt, body_bt, _ = self._req(
            "POST", "/api/v1/backtest", {"preset": "spx", "days": 20, "equity": 15000, "seed": 42}
        )
        self.assertEqual(code_bt, 200)
        self.assertEqual(body_bt["symbol"], "SPX")

        # Invalid payload returns 400
        code_err, body_err, _ = self._req("POST", "/api/v1/price", {"spot": -100, "k_short": 5950, "width": 10, "credit": 1.5})
        self.assertEqual(code_err, 400)
        self.assertEqual(body_err["error"], "validation_error")


if __name__ == "__main__":
    unittest.main()
