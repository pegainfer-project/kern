//! Real call inputs and state, exported as bytes with their manifest bindings.

pub mod artifact;
pub mod capture;
pub mod plan;
pub mod replay;

mod cli;
mod stage;

pub use cli::{run, DumpOpts};
