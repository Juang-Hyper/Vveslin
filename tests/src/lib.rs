//! Vveslin 22-category integration and adversarial verification suite.
//!
//! This crate is the external, black-box verification harness for the Vveslin
//! workspace. It is intentionally dependency-light and contains no production
//! code: every module either exercises a public contract across crate
//! boundaries or attempts to break one under adversarial scheduling, resource
//! pressure, malformed input, or lifecycle churn.
//!
//! The suite is organized into 22 categories (`t01` through `t22`). Each
//! category is a separate Cargo test target so failures remain isolated and can
//! be run independently in CI. Tests in this crate must never use `unsafe`; the
//! crates under test own all low-level invariants and must expose enough safe
//! API to prove them.

#![forbid(unsafe_code)]

/// Number of verification categories covered by this integration suite.
pub const CATEGORY_COUNT: usize = 22;
