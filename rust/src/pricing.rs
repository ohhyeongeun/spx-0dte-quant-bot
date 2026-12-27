//! Section 1 & Section 3: Cost normalization, Black-Scholes & Greeks, fat-tail probabilities, and spread valuation.

use crate::config::{PricingConfig, ProductConfig};
use crate::models::Direction;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

// ---------------------------------------------------------------------------
// High-precision pure-Rust special functions (~1e-15 accuracy)
// ---------------------------------------------------------------------------

/// High-precision error function `erf(x)` using Maclaurin series (|x| < 3.5)
/// and Lentz continued fraction for `erfc(|x|)` (|x| >= 3.5).
pub fn erf_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs();
    let val = if ax < 3.5 {
        // erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{n=0}^\infty (2^n * x^{2n+1}) / (2n+1)!!
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = term;
        for n in 1..100 {
            term *= 2.0 * x2 / (2 * n + 1) as f64;
            sum += term;
            if term.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        (2.0 / PI.sqrt()) * (-x2).exp() * sum
    } else {
        // Lentz continued fraction for erfc(x):
        // erfc(x) = (exp(-x^2)/sqrt(pi)) * 1 / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
        let fpmin = 1e-300;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / ax;
        let mut h = d;
        for n in 1..100 {
            let a = 0.5 * n as f64;
            d = ax + a * d;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = ax + a / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let delta = c * d;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let erfc_val = ((-ax * ax).exp() / PI.sqrt()) * h;
        1.0 - erfc_val
    };
    sign * val.clamp(0.0, 1.0)
}

/// Lanczos approximation for `ln(Gamma(z))` (z > 0, ~1e-15 accuracy).
pub fn lgamma_f64(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Standard normal PDF `phi(x)`.
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Standard normal CDF `Phi(x)`.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_f64(x * FRAC_1_SQRT_2))
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-12;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }

    let log_bt =
        lgamma_f64(a + b) - lgamma_f64(a) - lgamma_f64(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = log_bt.exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Standard Student-t CDF with `nu > 0` degrees of freedom.
pub fn student_t_cdf(t_val: f64, nu: f64) -> Result<f64, String> {
    if nu <= 0.0 {
        return Err(format!("Degrees of freedom nu must be > 0, got {nu}"));
    }
    if t_val == 0.0 {
        return Ok(0.5);
    }
    let x = nu / (nu + t_val * t_val);
    let ib = regularized_incomplete_beta(x, 0.5 * nu, 0.5);
    if t_val > 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Unit-variance normalized Student-t CDF `T_nu(z)` (requires `nu > 2`).
pub fn unit_variance_student_t_cdf(z: f64, nu: f64) -> Result<f64, String> {
    if nu <= 2.0 {
        return Err(format!("Unit-variance Student-t requires nu > 2, got {nu}"));
    }
    let scale = (nu / (nu - 2.0)).sqrt();
    student_t_cdf(z * scale, nu)
}

// ---------------------------------------------------------------------------
// Section 1: Payoff & Transaction Cost Normalization
// ---------------------------------------------------------------------------

/// Eq. (1): Normalized expiry payoff `Pi_YES(S_T)` or `Pi_NO(S_T)` in `[0, 1]`.
pub fn normalized_payoff(s_t: f64, k1: f64, k2: f64, direction: Direction) -> Result<f64, String> {
    let width = k2 - k1;
    if width <= 0.0 {
        return Err(format!("Spread width must be positive, got K1={k1}, K2={k2}"));
    }
    let pi_yes = ((s_t - k1) / width).clamp(0.0, 1.0);
    Ok(if direction == Direction::YES {
        pi_yes
    } else {
        1.0 - pi_yes
    })
}

/// Eq. (2): `p_mkt = 1 - Cr / W`.
pub fn normalized_market_cost(credit: f64, width: f64) -> Result<f64, String> {
    if width <= 0.0 {
        return Err(format!("Width must be positive, got {width}"));
    }
    Ok(1.0 - credit / width)
}

/// Eq. (2): `c_fee,in = 2 * f_leg / (M * W)`.
pub fn normalized_one_way_fee(width: f64, fee_per_leg: f64, multiplier: u32) -> Result<f64, String> {
    if width <= 0.0 {
        return Err(format!("Width must be positive, got {width}"));
    }
    Ok((2.0 * fee_per_leg) / (multiplier as f64 * width))
}

/// Eq. (2): Conservative effective unit cost `c = p_mkt + c_fee,in + c_fee,out`.
pub fn effective_cost(
    credit: f64,
    width: f64,
    product_cfg: &ProductConfig,
    include_exit_fee: bool,
) -> Result<f64, String> {
    let p_mkt = normalized_market_cost(credit, width)?;
    let c_fee_in =
        normalized_one_way_fee(width, product_cfg.fee_per_leg, product_cfg.contract_multiplier)?;
    let c_fee_out = if include_exit_fee { c_fee_in } else { 0.0 };
    Ok(p_mkt + c_fee_in + c_fee_out)
}

/// Eq. (3): `4 * f_leg / (M * W) <= max_roundtrip_fee_ratio`.
pub fn satisfies_min_width(width: f64, product_cfg: &ProductConfig) -> bool {
    if width <= 0.0 {
        return false;
    }
    let roundtrip_ratio =
        (4.0 * product_cfg.fee_per_leg) / (product_cfg.contract_multiplier as f64 * width);
    roundtrip_ratio <= product_cfg.max_roundtrip_fee_ratio + 1e-12
}

/// Round an SPX option/combo price to the Cboe tick increment ($0.05 or $0.10).
pub fn round_to_tick(price: f64, product_cfg: &ProductConfig) -> f64 {
    let tick = if price < 3.0 {
        product_cfg.tick_size_below_3
    } else {
        product_cfg.tick_size_at_or_above_3
    };
    let rounded = (price / tick).round() * tick;
    (rounded * 10_000.0).round() / 10_000.0
}

// ---------------------------------------------------------------------------
// Section 3: Black-Scholes, Greeks, Fat-Tail Probability & Spread Valuation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptionGreeks {
    pub price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta_daily: f64,
}

/// Zero-rate Black-Scholes European 0DTE option price and Greeks.
pub fn bs_option_greeks(spot: f64, strike: f64, sigma: f64, tau: f64, right: char) -> OptionGreeks {
    if tau <= 0.0 || sigma <= 0.0 || spot <= 0.0 || strike <= 0.0 {
        let intrinsic = if right == 'C' {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        };
        return OptionGreeks {
            price: intrinsic,
            delta: if right == 'C' {
                if spot > strike { 1.0 } else { 0.0 }
            } else if spot < strike {
                -1.0
            } else {
                0.0
            },
            gamma: 0.0,
            vega: 0.0,
            theta_daily: 0.0,
        };
    }
    let sqrt_t = tau.sqrt();
    let vol_sqrt = sigma * sqrt_t;
    let d1 = ((spot / strike).ln() + 0.5 * sigma * sigma * tau) / vol_sqrt;
    let d2 = d1 - vol_sqrt;
    let pdf_d1 = norm_pdf(d1);

    let (price, delta) = if right == 'C' {
        (
            (spot * norm_cdf(d1) - strike * norm_cdf(d2)).max(0.0),
            norm_cdf(d1),
        )
    } else {
        (
            (strike * norm_cdf(-d2) - spot * norm_cdf(-d1)).max(0.0),
            norm_cdf(d1) - 1.0,
        )
    };
    let gamma = pdf_d1 / (spot * vol_sqrt);
    let vega = spot * pdf_d1 * sqrt_t / 100.0; // per 1 vol point
    let theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t);
    let theta_daily = theta_annual / 252.0;

    OptionGreeks {
        price,
        delta,
        gamma,
        vega,
        theta_daily,
    }
}

/// Zero-rate Black-Scholes European 0DTE option price (floored at $0.05 for synthetic quotes).
pub fn bs_option_price(spot: f64, strike: f64, sigma: f64, tau: f64, right: char) -> f64 {
    if tau <= 0.0 || sigma <= 0.0 {
        return if right == 'C' {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        };
    }
    bs_option_greeks(spot, strike, sigma, tau, right)
        .price
        .max(0.05)
}

/// Eq. (8): `d2(K; tau) = (ln(S_t / K) - 0.5 * sigma^2 * tau) / (sigma * sqrt(tau))`.
pub fn black_scholes_d2(spot: f64, strike: f64, sigma: f64, tau: f64) -> Result<f64, String> {
    if spot <= 0.0 || strike <= 0.0 {
        return Err(format!(
            "Spot and strike must be positive: S={spot}, K={strike}"
        ));
    }
    if sigma <= 0.0 || tau <= 0.0 {
        return Err(format!(
            "Sigma and tau must be positive: sigma={sigma}, tau={tau}"
        ));
    }
    let vol_sqrt_t = sigma * tau.sqrt();
    Ok(((spot / strike).ln() - 0.5 * sigma * sigma * tau) / vol_sqrt_t)
}

/// Eq. (8): `P_BS(K) = Phi(d2(K; tau_wall)) = P(S_T >= K)` under BS.
pub fn bs_prob_above(spot: f64, strike: f64, sigma: f64, tau_wall: f64) -> Result<f64, String> {
    Ok(norm_cdf(black_scholes_d2(spot, strike, sigma, tau_wall)?))
}

/// Directional Black-Scholes probability for Table 1 `P_BS(K_mid)` bands.
pub fn bs_win_prob(
    spot: f64,
    strike: f64,
    sigma: f64,
    tau_wall: f64,
    direction: Direction,
) -> Result<f64, String> {
    let p_above = bs_prob_above(spot, strike, sigma, tau_wall)?;
    Ok(if direction == Direction::YES {
        p_above
    } else {
        1.0 - p_above
    })
}

/// Eq. (9): Physical measure `P_fat(K) = P(S_T >= K)` with pinning & asymmetric tails.
pub fn fat_tail_prob_above(
    spot: f64,
    strike: f64,
    sigma: f64,
    tau_eff: f64,
    pricing_cfg: &PricingConfig,
    nu_override: Option<f64>,
) -> Result<f64, String> {
    let d2_eff = black_scholes_d2(spot, strike, sigma, tau_eff)?;
    let phi = norm_cdf(d2_eff);

    let prob = if d2_eff.abs() < pricing_cfg.pinning_d2_threshold {
        0.50 + pricing_cfg.pinning_shrinkage * (phi - 0.50)
    } else {
        let nu = nu_override.unwrap_or_else(|| {
            if strike < spot {
                pricing_cfg.nu_down
            } else {
                pricing_cfg.nu_up
            }
        });
        let t_cdf = unit_variance_student_t_cdf(d2_eff, nu)?;
        pricing_cfg.normal_tail_weight * phi + pricing_cfg.student_t_tail_weight * t_cdf
    };

    Ok(prob.clamp(0.0, 1.0))
}

/// Eq. (10): Simpson 3-point physical expected value `V_true^{YES/NO}(K1, K2)`.
pub fn vertical_spread_true_value(
    spot: f64,
    k1: f64,
    k2: f64,
    sigma: f64,
    tau_eff: f64,
    direction: Direction,
    pricing_cfg: &PricingConfig,
) -> Result<f64, String> {
    if k2 <= k1 {
        return Err(format!("Expected K1 < K2, got K1={k1}, K2={k2}"));
    }
    let k_mid = 0.5 * (k1 + k2);
    let p1 = fat_tail_prob_above(spot, k1, sigma, tau_eff, pricing_cfg, None)?;
    let p_mid = fat_tail_prob_above(spot, k_mid, sigma, tau_eff, pricing_cfg, None)?;
    let p2 = fat_tail_prob_above(spot, k2, sigma, tau_eff, pricing_cfg, None)?;

    let v_yes = ((p1 + 4.0 * p_mid + p2) / 6.0).clamp(0.0, 1.0);
    Ok(if direction == Direction::YES {
        v_yes
    } else {
        1.0 - v_yes
    })
}

/// Helper to keep SQRT_2 used if needed in tests.
pub fn inv_sqrt_2() -> f64 {
    1.0 / SQRT_2
}
