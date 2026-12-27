//! Section 1 & Section 3: Cost normalization, fat-tail probabilities, and spread valuation.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::config::{PricingConfig, ProductConfig};
use crate::models::Direction;

/// High-precision error function erf(x) (Taylor for |x| < 2.2, Lentz CF for erfc for |x| >= 2.2).
pub fn erf_approx(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    let val = if ax < 2.2 {
        // Taylor series: erf(x) = (2/sqrt(pi)) * sum_{n=0}^\infty (-1)^n x^(2n+1) / (n! (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..80 {
            term *= -x2 / (n as f64);
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        sum * (2.0 / PI.sqrt())
    } else {
        // Lentz continued fraction for erfc(x) = (e^{-x^2} / sqrt(pi)) * (1 / (x + (1/2)/(x + (2/2)/(x + ...))))
        let mut b = ax;
        let mut c = 1.0e300;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100 {
            let an = (i as f64) * 0.5;
            b = ax;
            d = an * d + b;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = b + an / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let erfc_val = (-ax * ax).exp() * h / PI.sqrt();
        1.0 - erfc_val
    };
    sign * val.clamp(0.0, 1.0)
}

/// High-precision log-gamma function ln(Gamma(x)) via Lanczos approximation (g=7, 9 coefficients).
pub fn lgamma_approx(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().abs().ln() - lgamma_approx(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Standard normal cumulative distribution function Phi(x).
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_approx(x * FRAC_1_SQRT_2))
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let max_iter = 200;
    let eps = 3.0e-12;
    let fpmin = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=max_iter {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < eps {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_bt = lgamma_approx(a + b) - lgamma_approx(a) - lgamma_approx(b)
        + a * x.ln()
        + b * (1.0 - x).ln();
    let bt = log_bt.exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Standard Student-t CDF with nu > 0 degrees of freedom.
pub fn student_t_cdf(t_val: f64, nu: f64) -> f64 {
    assert!(nu > 0.0, "Degrees of freedom nu must be > 0");
    if t_val == 0.0 {
        return 0.5;
    }
    let x = nu / (nu + t_val * t_val);
    let ib = regularized_incomplete_beta(x, 0.5 * nu, 0.5);
    if t_val > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

/// Unit-variance normalized Student-t CDF T_nu(z) (requires nu > 2).
pub fn unit_variance_student_t_cdf(z: f64, nu: f64) -> f64 {
    assert!(nu > 2.0, "Unit-variance Student-t requires nu > 2");
    let scale = (nu / (nu - 2.0)).sqrt();
    student_t_cdf(z * scale, nu)
}

/// Eq. (1): Normalized expiry payoff Pi_YES(S_T) or Pi_NO(S_T) in [0, 1].
pub fn normalized_payoff(s_t: f64, k1: f64, k2: f64, direction: Direction) -> f64 {
    let width = k2 - k1;
    assert!(width > 0.0, "Spread width must be positive");
    let pi_yes = ((s_t - k1) / width).clamp(0.0, 1.0);
    match direction {
        Direction::Yes => pi_yes,
        Direction::No => 1.0 - pi_yes,
    }
}

/// Eq. (2): p_mkt = 1 - Cr / W.
pub fn normalized_market_cost(credit: f64, width: f64) -> f64 {
    1.0 - credit / width
}

/// Eq. (2): c_fee,in = 2 * f_leg / (M * W).
pub fn normalized_one_way_fee(width: f64, fee_per_leg: f64, multiplier: i32) -> f64 {
    (2.0 * fee_per_leg) / (multiplier as f64 * width)
}

/// Eq. (2): Conservative effective unit cost c = p_mkt + c_fee,in + c_fee,out.
pub fn effective_cost(
    credit: f64,
    width: f64,
    product_cfg: &ProductConfig,
    include_exit_fee: bool,
) -> f64 {
    let p_mkt = normalized_market_cost(credit, width);
    let c_fee_in =
        normalized_one_way_fee(width, product_cfg.fee_per_leg, product_cfg.contract_multiplier);
    let c_fee_out = if include_exit_fee { c_fee_in } else { 0.0 };
    p_mkt + c_fee_in + c_fee_out
}

/// Eq. (3): 4 * f_leg / (M * W) <= max_roundtrip_fee_ratio.
pub fn satisfies_min_width(width: f64, product_cfg: &ProductConfig) -> bool {
    if width <= 0.0 {
        return false;
    }
    let roundtrip_ratio =
        (4.0 * product_cfg.fee_per_leg) / (product_cfg.contract_multiplier as f64 * width);
    roundtrip_ratio <= product_cfg.max_roundtrip_fee_ratio + 1e-12
}

/// Round an SPX option/combo price to the Cboe tick increment.
pub fn round_to_tick(price: f64, product_cfg: &ProductConfig) -> f64 {
    let tick = if price < 3.0 {
        product_cfg.tick_size_below_3
    } else {
        product_cfg.tick_size_at_or_above_3
    };
    (((price / tick).round() * tick) * 10_000.0).round() / 10_000.0
}

/// Eq. (8): d2(K; tau) = (ln(S_t / K) - 0.5 * sigma^2 * tau) / (sigma * sqrt(tau)).
pub fn black_scholes_d2(spot: f64, strike: f64, sigma: f64, tau: f64) -> f64 {
    let vol_sqrt_t = sigma * tau.sqrt();
    ((spot / strike).ln() - 0.5 * sigma * sigma * tau) / vol_sqrt_t
}

/// Eq. (8): P_BS(K) = Phi(d2(K; tau_wall)).
pub fn bs_prob_above(spot: f64, strike: f64, sigma: f64, tau_wall: f64) -> f64 {
    norm_cdf(black_scholes_d2(spot, strike, sigma, tau_wall))
}

/// Directional Black-Scholes probability for Table 1 P_BS(K_mid) bands.
pub fn bs_win_prob(
    spot: f64,
    strike: f64,
    sigma: f64,
    tau_wall: f64,
    direction: Direction,
) -> f64 {
    let p_above = bs_prob_above(spot, strike, sigma, tau_wall);
    match direction {
        Direction::Yes => p_above,
        Direction::No => 1.0 - p_above,
    }
}

/// Eq. (9): Physical measure P_fat(K) = P(S_T >= K) with pinning & asymmetric tails.
pub fn fat_tail_prob_above(
    spot: f64,
    strike: f64,
    sigma: f64,
    tau_eff: f64,
    pricing_cfg: &PricingConfig,
    nu_override: Option<f64>,
) -> f64 {
    let d2_eff = black_scholes_d2(spot, strike, sigma, tau_eff);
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
        let t_cdf = unit_variance_student_t_cdf(d2_eff, nu);
        pricing_cfg.normal_tail_weight * phi + pricing_cfg.student_t_tail_weight * t_cdf
    };
    prob.clamp(0.0, 1.0)
}

/// Eq. (10): Simpson 3-point physical expected value V_true^{YES/NO}(K1, K2).
pub fn vertical_spread_true_value(
    spot: f64,
    k1: f64,
    k2: f64,
    sigma: f64,
    tau_eff: f64,
    direction: Direction,
    pricing_cfg: &PricingConfig,
) -> f64 {
    assert!(k2 > k1, "Expected K1 < K2");
    let k_mid = 0.5 * (k1 + k2);
    let p1 = fat_tail_prob_above(spot, k1, sigma, tau_eff, pricing_cfg, None);
    let p_mid = fat_tail_prob_above(spot, k_mid, sigma, tau_eff, pricing_cfg, None);
    let p2 = fat_tail_prob_above(spot, k2, sigma, tau_eff, pricing_cfg, None);

    let v_yes = ((p1 + 4.0 * p_mid + p2) / 6.0).clamp(0.0, 1.0);
    match direction {
        Direction::Yes => v_yes,
        Direction::No => 1.0 - v_yes,
    }
}
