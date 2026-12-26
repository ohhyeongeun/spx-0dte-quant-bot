"""Zero-dependency HTTP REST API server for the SPX 0DTE Quant Bot backend.

Provides JSON endpoints aligned with the browser web app:
- GET  /health
- GET  /api/v1/table2?preset=spx
- POST /api/v1/price
- POST /api/v1/backtest
- POST /api/v1/tune
"""

from __future__ import annotations

import json
import time as time_mod
import uuid
from dataclasses import replace
from datetime import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

from spx_0dte_bot import __version__
from spx_0dte_bot.backtest import run_synthetic_demo_backtest
from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.execution import compute_breach_distance, compute_tp_debit_limit
from spx_0dte_bot.models import Direction
from spx_0dte_bot.pricing import (
    bs_win_prob,
    effective_cost,
    normalized_market_cost,
    satisfies_min_width,
    vertical_spread_true_value,
)
from spx_0dte_bot.signals import expected_log_growth
from spx_0dte_bot.sizing import minimum_capital_table
from spx_0dte_bot.tuner import tune_table1_parameters
from spx_0dte_bot.volatility import (
    default_u_shaped_weights,
    effective_variance_tau,
    wall_clock_tau,
)

MAX_BODY_BYTES = 65_536  # 64 KiB DoS guard
SERVER_STARTED_AT = time_mod.time()


def _parse_et_time(raw: str) -> time:
    parts = raw.strip().split(":")
    if len(parts) != 2:
        raise ValueError("time_et must be HH:MM (e.g. '11:30')")
    hh, mm = int(parts[0]), int(parts[1])
    if not (9 <= hh <= 16 and 0 <= mm <= 59):
        raise ValueError("time_et out of regular trading hours")
    return time(hh, mm)


def handle_price_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a vertical credit spread under Sections 1, 3, and 5."""
    preset = str(payload.get("preset", "spx"))
    cfg = StrategyConfig.for_preset(preset)
    if "fee_per_leg" in payload:
        cfg = replace(cfg, product=replace(cfg.product, fee_per_leg=float(payload["fee_per_leg"])))
    if "nu_down" in payload or "nu_up" in payload:
        cfg = replace(
            cfg,
            pricing=replace(
                cfg.pricing,
                nu_down=float(payload.get("nu_down", cfg.pricing.nu_down)),
                nu_up=float(payload.get("nu_up", cfg.pricing.nu_up)),
            ),
        )

    direction = Direction(str(payload.get("direction", "YES")).upper())
    spot = float(payload["spot"])
    k_short = float(payload["k_short"])
    width = float(payload["width"])
    credit = float(payload["credit"])
    sigma = float(payload.get("sigma", 0.16))
    if sigma > 2.0:
        sigma /= 100.0
    equity = float(payload.get("equity", 15_000.0))
    t_et = _parse_et_time(str(payload.get("time_et", "11:30")))

    if spot <= 0 or width <= 0 or credit <= 0 or credit >= width or sigma <= 0:
        raise ValueError("Invalid numeric inputs: require spot>0, width>0, 0<credit<width, sigma>0")

    k1 = k_short - width if direction == Direction.YES else k_short
    k2 = k_short if direction == Direction.YES else k_short + width
    k_mid = 0.5 * (k1 + k2)

    weights = default_u_shaped_weights(cfg.volatility.bars_per_day)
    t_wall = wall_clock_tau(t_et, cfg.volatility)
    t_eff = effective_variance_tau(t_et, weights, cfg.volatility)

    p_mkt = normalized_market_cost(credit, width)
    c_rt = effective_cost(credit, width, cfg.product, include_exit_fee=True)
    c_exp = effective_cost(credit, width, cfg.product, include_exit_fee=False)
    p_bs = bs_win_prob(spot, k_mid, sigma, t_wall, direction)
    v_true = vertical_spread_true_value(spot, k1, k2, sigma, t_eff, direction, cfg.pricing)
    edge = v_true - c_rt

    v_eff = min(v_true, c_rt + cfg.sizing.e_max)
    f_star = max(0.0, (v_eff - c_rt) / max(1e-9, 1.0 - c_rt))
    f_alloc = min(cfg.sizing.f_max, cfg.sizing.kelly_kappa * f_star)
    g_val = expected_log_growth(v_true, c_rt, f_alloc)
    risk_per_ct = cfg.product.contract_multiplier * width * c_rt
    contracts = int((equity * f_alloc) // risk_per_ct) if risk_per_ct > 0 else 0

    delta_breach = compute_breach_distance(sigma, cfg)
    breach_price = k2 * (1.0 - delta_breach) if direction == Direction.YES else k1 * (1.0 + delta_breach)

    return {
        "symbol": cfg.product.symbol,
        "direction": direction.value,
        "k1": k1,
        "k2": k2,
        "width": width,
        "is_otm": (k_short < spot) if direction == Direction.YES else (k_short > spot),
        "min_width_ok": satisfies_min_width(width, cfg.product),
        "p_mkt": round(p_mkt, 6),
        "c_roundtrip": round(c_rt, 6),
        "c_expiry": round(c_exp, 6),
        "p_bs_mid": round(p_bs, 6),
        "v_true": round(v_true, 6),
        "edge": round(edge, 6),
        "f_alloc": round(f_alloc, 6),
        "contracts": contracts,
        "expected_log_growth_bps": round(g_val * 10_000.0, 4),
        "tau_wall_day_pct": round(t_wall * 252.0 * 100.0, 2),
        "tau_eff_day_pct": round(t_eff * 252.0 * 100.0, 2),
        "tp_debit_limit": compute_tp_debit_limit(width, cfg),
        "breach_price": round(breach_price, 2),
        "is_cash_settled": cfg.product.is_cash_settled,
    }


def handle_backtest_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run synthetic walk-forward demo backtest and return structured JSON."""
    preset = str(payload.get("preset", "spx"))
    days = int(payload.get("days", 60))
    equity = float(payload.get("equity", 15_000.0))
    seed = int(payload.get("seed", 42))
    slippage = float(payload.get("slippage", 0.35))

    if not (5 <= days <= 252):
        raise ValueError("days must be between 5 and 252")
    if equity <= 0:
        raise ValueError("equity must be positive")
    if not (0.0 <= slippage <= 1.0):
        raise ValueError("slippage must be in [0, 1]")

    cfg = StrategyConfig.for_preset(preset)
    res = run_synthetic_demo_backtest(
        n_days=days,
        initial_equity=equity,
        seed=seed,
        slippage_concession=slippage,
        cfg=cfg,
    )
    return {
        "symbol": cfg.product.symbol,
        "days": days,
        "initial_equity": res.initial_equity,
        "final_equity": round(res.final_equity, 2),
        "total_return_pct": round(res.total_return_pct, 2),
        "max_drawdown_pct": round(res.max_drawdown_pct, 2),
        "calmar_ratio": round(res.calmar_ratio, 3) if res.calmar_ratio != float("inf") else None,
        "trades_count": len(res.trades),
        "win_rate_pct": round(res.win_rate * 100.0, 2),
        "brier_score": round(res.brier, 5) if res.brier is not None else None,
        "stage_counts": res.stage_counts,
        "exit_counts": res.exit_counts,
        "regime_summary": res.regime_summary,
    }


def handle_tune_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run Calmar or Sharpe parameter grid search."""
    preset = str(payload.get("preset", "spx"))
    objective = str(payload.get("objective", "calmar")).lower()
    if objective not in ("calmar", "sharpe"):
        raise ValueError("objective must be 'calmar' or 'sharpe'")
    days = int(payload.get("days", 30))
    equity = float(payload.get("equity", 15_000.0))
    seed = int(payload.get("seed", 42))
    top = max(1, min(20, int(payload.get("top", 5))))

    cfg = StrategyConfig.for_preset(preset)
    trials = tune_table1_parameters(
        base_cfg=cfg,
        objective=objective,  # type: ignore[arg-type]
        n_days=days,
        initial_equity=equity,
        seed=seed,
    )
    return {
        "symbol": cfg.product.symbol,
        "objective": objective,
        "top_trials": [
            {
                "params": t.params,
                "score": round(t.score, 4) if t.score not in (float("inf"), float("-inf")) else None,
                "cagr_pct": round(t.cagr * 100.0, 2),
                "mdd_pct": round(t.mdd * 100.0, 2),
                "trades": t.trades,
                "win_rate_pct": round(t.win_rate * 100.0, 2),
            }
            for t in trials[:top]
        ],
    }


class QuantBotAPIHandler(BaseHTTPRequestHandler):
    """Thread-safe JSON API handler with CORS, request IDs, and strict validation."""

    server_version = f"spx-0dte-quant-bot/{__version__}"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean in library/test usage; override for structured access logs
        return

    def _send_json(
        self,
        status: int,
        body: Dict[str, Any],
        req_id: str,
        elapsed_ms: float,
    ) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Request-ID")
        self.send_header("X-Request-ID", req_id)
        self.send_header("X-Process-Time-Ms", f"{elapsed_ms:.2f}")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, str]]]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > MAX_BODY_BYTES:
            return None, (HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Payload exceeds 64 KiB limit")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return None, (HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
        if not isinstance(parsed, dict):
            return None, (HTTPStatus.BAD_REQUEST, "JSON body must be an object")
        return parsed, None

    def do_OPTIONS(self) -> None:  # noqa: N802
        req_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        self._send_json(HTTPStatus.NO_CONTENT, {}, req_id, 0.0)

    def do_GET(self) -> None:  # noqa: N802
        t0 = time_mod.perf_counter()
        req_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        parsed = urlparse(self.path)

        try:
            if parsed.path == "/health":
                data = {
                    "status": "ok",
                    "version": __version__,
                    "uptime_seconds": round(time_mod.time() - SERVER_STARTED_AT, 2),
                    "presets": ["spx", "xsp", "equity", "btc"],
                }
                self._send_json(HTTPStatus.OK, data, req_id, (time_mod.perf_counter() - t0) * 1000)
                return

            if parsed.path == "/api/v1/table2":
                qs = parse_qs(parsed.query)
                preset = qs.get("preset", ["spx"])[0]
                cfg = StrategyConfig.for_preset(preset)
                data = {
                    "symbol": cfg.product.symbol,
                    "p_mkt": 0.85,
                    "rows": minimum_capital_table(cfg, p_mkt=0.85),
                }
                self._send_json(HTTPStatus.OK, data, req_id, (time_mod.perf_counter() - t0) * 1000)
                return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "path": parsed.path},
                req_id,
                (time_mod.perf_counter() - t0) * 1000,
            )
        except ValueError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "validation_error", "detail": str(exc)},
                req_id,
                (time_mod.perf_counter() - t0) * 1000,
            )

    def do_POST(self) -> None:  # noqa: N802
        t0 = time_mod.perf_counter()
        req_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        parsed = urlparse(self.path)

        payload, err = self._read_json_body()
        if err is not None:
            code, msg = err
            self._send_json(code, {"error": "bad_request", "detail": msg}, req_id, (time_mod.perf_counter() - t0) * 1000)
            return
        assert payload is not None

        try:
            if parsed.path == "/api/v1/price":
                data = handle_price_request(payload)
            elif parsed.path == "/api/v1/backtest":
                data = handle_backtest_request(payload)
            elif parsed.path == "/api/v1/tune":
                data = handle_tune_request(payload)
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "path": parsed.path},
                    req_id,
                    (time_mod.perf_counter() - t0) * 1000,
                )
                return
            self._send_json(HTTPStatus.OK, data, req_id, (time_mod.perf_counter() - t0) * 1000)
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "validation_error", "detail": str(exc)},
                req_id,
                (time_mod.perf_counter() - t0) * 1000,
            )


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), QuantBotAPIHandler)


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Run the REST API server until interrupted."""
    server = create_server(host=host, port=port)
    print(f"SPX 0DTE Quant Bot API listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
