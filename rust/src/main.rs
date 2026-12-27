//! Benchmark CLI for `spx-0dte-rs` fat-tail pricing & discrete Kelly sizing.

use spx_0dte_rs::{discrete_kelly_contracts, simpson_bull_put_v_true};
use std::time::Instant;

fn main() {
    let n: usize = 200_000;
    let t0 = Instant::now();
    let mut acc_v = 0.0_f64;
    let mut acc_n = 0_u64;
    for i in 0..n {
        let spot = 5800.0 + (i % 40) as f64;
        let k2 = spot - 40.0;
        let k1 = k2 - 15.0;
        let v = simpson_bull_put_v_true(spot, k1, k2, 0.16, 0.0015, 4.0);
        acc_v += v;
        acc_n += discrete_kelly_contracts(v, 0.84, 0.05, 0.25, 0.12, 100_000.0, 80_000.0, 15.0, 20, false);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "spx-0dte-rs: {n} Simpson Student-t + Kelly evals in {dt:.4}s ({:.0} evals/s) | mean_v={:.6}, total_contracts={acc_n}",
        n as f64 / dt.max(1e-6),
        acc_v / n as f64
    );
}
