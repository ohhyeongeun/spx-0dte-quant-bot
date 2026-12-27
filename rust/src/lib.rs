//! Zero-dependency high-speed Rust pricing & Kelly sizing engine for `spx-0dte-quant-bot`.
//!
//! Mirrors `spx_0dte_bot/pricing.py` & `sizing.py`:
//! - Lanczos `lgamma` + Lentz continued-fraction regularized incomplete beta I_x(a, b)
//! - Unit-variance normalized Student-t CDF T_nu(z) (Eq. 9)
//! - Asymmetric fat-tail Simpson 3-point spread valuation V_true (Eq. 10)
//! - Conservative discrete Kelly sizing (Eq. 14-15)

/// Lanczos approximation of ln(Gamma(z)) for z > 0 (accurate to ~15 digits).
pub fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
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

pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = log_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

pub fn student_t_cdf(t_val: f64, nu: f64) -> f64 {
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
    let scale = (nu / (nu - 2.0)).sqrt();
    student_t_cdf(z * scale, nu)
}

/// Eq. (10): Simpson 3-point spread fair value V_true for a Bull Put credit spread (K1 < K2).
pub fn simpson_bull_put_v_true(
    spot: f64,
    k1: f64,
    k2: f64,
    sigma_eff: f64,
    tau_eff: f64,
    nu_down: f64,
) -> f64 {
    let vol = (sigma_eff * tau_eff.sqrt()).max(1e-9);
    let p_above = |k: f64| -> f64 {
        let d2 = ((spot / k).ln() - 0.5 * vol * vol) / vol;
        unit_variance_student_t_cdf(d2, nu_down)
    };
    let k_mid = 0.5 * (k1 + k2);
    let p1 = p_above(k1);
    let pm = p_above(k_mid);
    let p2 = p_above(k2);
    (p1 + 4.0 * pm + p2) / 6.0
}

/// Eq. (14)-(15): Conservative discrete Kelly sizing.
pub fn discrete_kelly_contracts(
    v_stage: f64,
    c_mid: f64,
    e_max: f64,
    kelly_kappa: f64,
    f_max: f64,
    equity: f64,
    buying_power: f64,
    width: f64,
    n_depth: u64,
    term_structure_inverted: bool,
) -> u64 {
    if equity <= 0.0 || buying_power <= 0.0 || width <= 0.0 || c_mid <= 0.0 || c_mid >= 1.0 {
        return 0;
    }
    let v_eff = v_stage.min(c_mid + e_max);
    let f_star = ((v_eff - c_mid) / (1.0 - c_mid)).max(0.0);
    let kappa = if term_structure_inverted { 0.5 * kelly_kappa } else { kelly_kappa };
    let f_alloc = f_max.min(kappa * f_star);
    let risk_per_contract = 100.0 * width * c_mid;
    let n_eq = ((equity * f_alloc) / risk_per_contract).floor().max(0.0) as u64;
    let n_bp = (buying_power / risk_per_contract).floor().max(0.0) as u64;
    n_eq.min(n_bp).min(n_depth)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_student_t_symmetry_and_tails() {
        assert!((unit_variance_student_t_cdf(0.0, 4.0) - 0.5).abs() < 1e-12);
        let p_pos = unit_variance_student_t_cdf(1.5, 4.0);
        let p_neg = unit_variance_student_t_cdf(-1.5, 4.0);
        assert!((p_pos + p_neg - 1.0).abs() < 1e-12);
        assert!(p_pos > 0.9 && p_pos < 0.98);
    }

    #[test]
    fn test_kelly_never_rounds_up() {
        let n = discrete_kelly_contracts(0.90, 0.85, 0.04, 0.25, 0.10, 5_000.0, 5_000.0, 20.0, 10, false);
        assert_eq!(n, 0);
    }
}
