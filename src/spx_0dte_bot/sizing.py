"""Section 5.1: Conservative discrete Kelly position sizing (Eq. 14-15 & Table 2)."""

from __future__ import annotations

import math
from typing import Dict, List

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.models import ScoredCandidate, SizingResult


def compute_position_size(
    scored: ScoredCandidate,
    equity: float,
    buying_power: float,
    cfg: StrategyConfig,
    term_structure_inverted: bool = False,
    c_margin: float | None = None,
) -> SizingResult:
    """Eq. (14)-(15): Conservative discrete Kelly sizing.

    - V_eff = min(V_stage, c + e_max)
    - f* = max(0, (V_eff - c) / (1 - c))
    - f = min(f_max, kappa * f*)  (kappa halved if term structure inverted)
    - N = min(floor(Equity*f / (100*W*c)), floor(BP / (100*W*c_margin)), N_depth)
    - If N == 0, do NOT round up to 1 contract; skip entry for the day.
    """
    c = scored.c_mid
    width = scored.candidate.width
    mult = cfg.product.contract_multiplier

    if equity <= 0.0 or buying_power <= 0.0 or width <= 0.0 or c <= 0.0 or c >= 1.0:
        return SizingResult(
            v_eff=scored.v_stage,
            f_star=0.0,
            f_alloc=0.0,
            contracts=0,
            n_equity=0,
            n_bp=0,
            n_depth=0,
        )

    v_eff = min(scored.v_stage, c + cfg.sizing.e_max)
    f_star = max(0.0, (v_eff - c) / (1.0 - c))
    kappa = cfg.sizing.kelly_kappa
    if term_structure_inverted:
        kappa *= cfg.volatility.term_structure_kelly_cut
    f_alloc = min(cfg.sizing.f_max, kappa * f_star)

    margin_unit = c if c_margin is None else c_margin
    risk_per_contract = mult * width * c
    margin_per_contract = mult * width * margin_unit

    n_equity = math.floor((equity * f_alloc) / risk_per_contract) if risk_per_contract > 0 else 0
    n_bp = math.floor(buying_power / margin_per_contract) if margin_per_contract > 0 else 0
    n_depth = math.floor(cfg.sizing.depth_participation * scored.candidate.min_top_size)

    contracts = max(0, min(n_equity, n_bp, n_depth))
    return SizingResult(
        v_eff=v_eff,
        f_star=f_star,
        f_alloc=f_alloc,
        contracts=contracts,
        n_equity=n_equity,
        n_bp=n_bp,
        n_depth=n_depth,
    )


def minimum_capital_table(
    cfg: StrategyConfig,
    p_mkt: float = 0.85,
) -> List[Dict[str, float]]:
    """Reproduce Table 2: max risk per contract and minimum capital for f_max=10%/15%."""
    rows: List[Dict[str, float]] = []
    for width in cfg.product.candidate_widths:
        max_risk = cfg.product.contract_multiplier * width * p_mkt
        rows.append(
            {
                "width": width,
                "max_risk_per_contract": max_risk,
                "min_capital_f10": max_risk / 0.10,
                "min_capital_f15": max_risk / 0.15,
            }
        )
    return rows
