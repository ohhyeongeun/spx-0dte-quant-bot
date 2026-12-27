"""Cross-verification and benchmark script comparing Python vs Rust SPX 0DTE engine."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import time as dt_time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.models import Direction
from spx_0dte_bot.pricing import (
    fat_tail_prob_above,
    norm_cdf,
    student_t_cdf,
    unit_variance_student_t_cdf,
    vertical_spread_true_value,
)
from spx_0dte_bot.sizing import minimum_capital_table
from spx_0dte_bot.tuner import tune_table1_parameters
from spx_0dte_bot.volatility import default_u_shaped_weights, effective_variance_tau

RUST_BIN = ROOT / "rust" / "target" / "release" / "spx-0dte-bot-rs.exe"
TOL = 1e-10


def max_abs_diff(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b), f"Length mismatch: {len(a)} != {len(b)}"
    return max(abs(x - y) for x, y in zip(a, b))


def verify_math() -> None:
    raw = subprocess.check_output([str(RUST_BIN), "verify-math"], text=True)
    rs = json.loads(raw)
    cfg = StrategyConfig()

    norm_xs = [-4.0, -2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.2, 2.5, 4.0]
    t_xs = [-3.0, -1.5, -0.25, 0.0, 0.25, 1.5, 3.0]
    strikes = [5900.0, 5950.0, 5985.0, 6000.0, 6015.0, 6050.0, 6100.0]
    tau_times = [dt_time(9, 30), dt_time(10, 45), dt_time(12, 0), dt_time(14, 15), dt_time(15, 50)]
    weights = default_u_shaped_weights(cfg.volatility.bars_per_day)

    checks = {
        "norm_cdf": max_abs_diff(rs["norm_cdf"], [norm_cdf(x) for x in norm_xs]),
        "student_t_nu4": max_abs_diff(rs["student_t_nu4"], [student_t_cdf(x, 4.0) for x in t_xs]),
        "student_t_nu7": max_abs_diff(rs["student_t_nu7"], [student_t_cdf(x, 7.0) for x in t_xs]),
        "unit_var_t_nu4": max_abs_diff(
            rs["unit_var_t_nu4"], [unit_variance_student_t_cdf(x, 4.0) for x in t_xs]
        ),
        "unit_var_t_nu7": max_abs_diff(
            rs["unit_var_t_nu7"], [unit_variance_student_t_cdf(x, 7.0) for x in t_xs]
        ),
        "fat_tail_prob_above": max_abs_diff(
            rs["fat_tail_prob_above"],
            [fat_tail_prob_above(6000.0, k, 0.16, 1.0 / 504.0, cfg.pricing) for k in strikes],
        ),
        "v_true_bull_put": abs(
            rs["v_true_bull_put"]
            - vertical_spread_true_value(
                6000.0, 5940.0, 5955.0, 0.16, 1.0 / 504.0, Direction.YES, cfg.pricing
            )
        ),
        "v_true_bear_call": abs(
            rs["v_true_bear_call"]
            - vertical_spread_true_value(
                6000.0, 6045.0, 6060.0, 0.16, 1.0 / 504.0, Direction.NO, cfg.pricing
            )
        ),
        "default_u_shaped_weights": max_abs_diff(rs["default_u_shaped_weights"], weights),
        "effective_variance_tau": max_abs_diff(
            rs["effective_variance_tau"],
            [effective_variance_tau(t, weights, cfg.volatility) for t in tau_times],
        ),
    }

    py_t2 = minimum_capital_table(cfg, 0.85)
    t2_err = 0.0
    for r_rs, r_py in zip(rs["minimum_capital_table"], py_t2):
        for k in ("width", "max_risk_per_contract", "min_capital_f10", "min_capital_f15"):
            t2_err = max(t2_err, abs(r_rs[k] - r_py[k]))
    checks["minimum_capital_table"] = t2_err

    print("=== Python <-> Rust Mathematical Cross-Verification ===")
    overall_max = 0.0
    for name, err in checks.items():
        status = "PASS" if err < TOL else "FAIL"
        print(f"  {name:26s}: max_abs_err = {err:.3e} [{status}]")
        overall_max = max(overall_max, err)
        if err >= TOL:
            raise AssertionError(f"{name} exceeded tolerance {TOL}: {err}")

    print(f"Overall max error: {overall_max:.3e} (tolerance={TOL:.1e})")


def benchmark_tuner(n_days: int = 40) -> None:
    cfg = StrategyConfig()
    print(f"\n=== Benchmark: tune (36 grid trials, days={n_days}) ===")

    t0 = time.perf_counter()
    tune_table1_parameters(base_cfg=cfg, objective="calmar", n_days=n_days, seed=42)
    py_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    subprocess.check_call(
        [str(RUST_BIN), "tune", "--days", str(n_days), "--top", "3"],
        stdout=subprocess.DEVNULL,
    )
    rs_sec = time.perf_counter() - t1

    speedup = py_sec / rs_sec if rs_sec > 0 else float("inf")
    print(f"  Python (single-thread) : {py_sec:.3f}s")
    print(f"  Rust (release parallel): {rs_sec:.3f}s")
    print(f"  Speedup                : {speedup:.1f}x")


if __name__ == "__main__":
    verify_math()
    benchmark_tuner(n_days=40)
