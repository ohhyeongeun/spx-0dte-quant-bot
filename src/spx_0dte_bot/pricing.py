"""Section 1 & Section 3: Cost normalization, fat-tail probabilities, and spread valuation."""

from __future__ import annotations

import math
from typing import Optional

from spx_0dte_bot.config import PricingConfig, ProductConfig
from spx_0dte_bot.models import Direction


# ---------------------------------------------------------------------------
# Pure-Python special functions (zero external dependencies)
# ---------------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_val: float, nu: float) -> float:
    """Standard Student-t CDF with nu > 0 degrees of freedom."""
    if nu <= 0.0:
        raise ValueError(f"Degrees of freedom nu must be > 0, got {nu}")
    if t_val == 0.0:
        return 0.5
    x = nu / (nu + t_val * t_val)
    ib = regularized_incomplete_beta(x, 0.5 * nu, 0.5)
    if t_val > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def unit_variance_student_t_cdf(z: float, nu: float) -> float:
    """Unit-variance normalized Student-t CDF T_nu(z) (requires nu > 2).

    A standard Student-t random variable t_nu has variance nu / (nu - 2).
    Scaling Z = t_nu * sqrt((nu - 2) / nu) gives Var(Z) = 1, so:
        T_nu(z) = P(Z <= z) = F_{t_nu}(z * sqrt(nu / (nu - 2))).
    """
    if nu <= 2.0:
        raise ValueError(f"Unit-variance Student-t requires nu > 2, got {nu}")
    scale = math.sqrt(nu / (nu - 2.0))
    return student_t_cdf(z * scale, nu)


# ---------------------------------------------------------------------------
# Section 1: Payoff & Transaction Cost Normalization
# ---------------------------------------------------------------------------


def normalized_payoff(s_t: float, k1: float, k2: float, direction: Direction) -> float:
    """Eq. (1): Normalized expiry payoff Pi_YES(S_T) or Pi_NO(S_T) in [0, 1]."""
    width = k2 - k1
    if width <= 0.0:
        raise ValueError(f"Spread width must be positive, got K1={k1}, K2={k2}")
    pi_yes = min(1.0, max(0.0, (s_t - k1) / width))
    return pi_yes if direction == Direction.YES else 1.0 - pi_yes


def normalized_market_cost(credit: float, width: float) -> float:
    """Eq. (2): p_mkt = 1 - Cr / W."""
    if width <= 0.0:
        raise ValueError(f"Width must be positive, got {width}")
    return 1.0 - credit / width


def normalized_one_way_fee(
    width: float,
    fee_per_leg: float,
    multiplier: int = 100,
) -> float:
    """Eq. (2): c_fee,in = 2 * f_leg / (M * W)."""
    if width <= 0.0:
        raise ValueError(f"Width must be positive, got {width}")
    return (2.0 * fee_per_leg) / (multiplier * width)


def effective_cost(
    credit: float,
    width: float,
    product_cfg: ProductConfig,
    include_exit_fee: bool = True,
) -> float:
    """Eq. (2): Conservative effective unit cost c = p_mkt + c_fee,in + c_fee,out."""
    p_mkt = normalized_market_cost(credit, width)
    c_fee_in = normalized_one_way_fee(
        width=width,
        fee_per_leg=product_cfg.fee_per_leg,
        multiplier=product_cfg.contract_multiplier,
    )
    c_fee_out = c_fee_in if include_exit_fee else 0.0
    return p_mkt + c_fee_in + c_fee_out


def satisfies_min_width(width: float, product_cfg: ProductConfig) -> bool:
    """Eq. (3): 4 * f_leg / (M * W) <= 0.008."""
    if width <= 0.0:
        return False
    roundtrip_ratio = (4.0 * product_cfg.fee_per_leg) / (
        product_cfg.contract_multiplier * width
    )
    return roundtrip_ratio <= product_cfg.max_roundtrip_fee_ratio + 1e-12


def round_to_tick(price: float, product_cfg: ProductConfig) -> float:
    """Round an SPX option/combo price to the Cboe tick increment ($0.05 or $0.10)."""
    tick = (
        product_cfg.tick_size_below_3
        if price < 3.0
        else product_cfg.tick_size_at_or_above_3
    )
    return round(round(price / tick) * tick, 4)


# ---------------------------------------------------------------------------
# Section 3: Asymmetric Fat-Tail Probability & Vertical Spread Valuation
# ---------------------------------------------------------------------------


def black_scholes_d2(spot: float, strike: float, sigma: float, tau: float) -> float:
    """Eq. (8): d2(K; tau) = (ln(S_t / K) - 0.5 * sigma^2 * tau) / (sigma * sqrt(tau))."""
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError(f"Spot and strike must be positive: S={spot}, K={strike}")
    if sigma <= 0.0 or tau <= 0.0:
        raise ValueError(f"Sigma and tau must be positive: sigma={sigma}, tau={tau}")
    vol_sqrt_t = sigma * math.sqrt(tau)
    return (math.log(spot / strike) - 0.5 * sigma * sigma * tau) / vol_sqrt_t


def bs_prob_above(spot: float, strike: float, sigma: float, tau_wall: float) -> float:
    """Eq. (8): P_BS(K) = Phi(d2(K; tau_wall)) = P(S_T >= K) under BS."""
    return norm_cdf(black_scholes_d2(spot, strike, sigma, tau_wall))


def bs_win_prob(
    spot: float,
    strike: float,
    sigma: float,
    tau_wall: float,
    direction: Direction,
) -> float:
    """Directional Black-Scholes probability for Table 1 P_BS(K_mid) bands."""
    p_above = bs_prob_above(spot, strike, sigma, tau_wall)
    return p_above if direction == Direction.YES else 1.0 - p_above


def fat_tail_prob_above(
    spot: float,
    strike: float,
    sigma: float,
    tau_eff: float,
    pricing_cfg: PricingConfig,
    nu_override: Optional[float] = None,
) -> float:
    """Eq. (9): Physical measure P_fat(K) = P(S_T >= K) with pinning & asymmetric tails."""
    d2_eff = black_scholes_d2(spot, strike, sigma, tau_eff)
    phi = norm_cdf(d2_eff)

    if abs(d2_eff) < pricing_cfg.pinning_d2_threshold:
        prob = 0.50 + pricing_cfg.pinning_shrinkage * (phi - 0.50)
    else:
        if nu_override is not None:
            nu = nu_override
        else:
            # Downside strikes (K < S_t, Bull Put) use heavier left tail nu_down;
            # Upside strikes (K >= S_t, Bear Call) use lighter right tail nu_up.
            nu = pricing_cfg.nu_down if strike < spot else pricing_cfg.nu_up
        t_cdf = unit_variance_student_t_cdf(d2_eff, nu)
        prob = pricing_cfg.normal_tail_weight * phi + pricing_cfg.student_t_tail_weight * t_cdf

    return min(1.0, max(0.0, prob))


def vertical_spread_true_value(
    spot: float,
    k1: float,
    k2: float,
    sigma: float,
    tau_eff: float,
    direction: Direction,
    pricing_cfg: PricingConfig,
) -> float:
    """Eq. (10): Simpson 3-point physical expected value V_true^{YES/NO}(K1, K2)."""
    if k2 <= k1:
        raise ValueError(f"Expected K1 < K2, got K1={k1}, K2={k2}")
    k_mid = 0.5 * (k1 + k2)
    p1 = fat_tail_prob_above(spot, k1, sigma, tau_eff, pricing_cfg)
    p_mid = fat_tail_prob_above(spot, k_mid, sigma, tau_eff, pricing_cfg)
    p2 = fat_tail_prob_above(spot, k2, sigma, tau_eff, pricing_cfg)

    v_yes = (p1 + 4.0 * p_mid + p2) / 6.0
    v_yes = min(1.0, max(0.0, v_yes))
    return v_yes if direction == Direction.YES else 1.0 - v_yes
