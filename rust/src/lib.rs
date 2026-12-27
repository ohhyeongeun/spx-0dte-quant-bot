//! High-performance Rust implementation of the asymmetric fat-tail SPX 0DTE vertical credit spread quant bot.

pub mod api;
pub mod backtest;
pub mod config;
pub mod data_io;
pub mod engine;
pub mod execution;
pub mod models;
pub mod pricing;
pub mod signals;
pub mod sizing;
pub mod tuner;
pub mod volatility;
