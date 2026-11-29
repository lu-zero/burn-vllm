//! Olala GGUF architecture: P1 config, tensor inventory and shared weight helpers.
//!
//! The forward pass itself is not implemented here yet (P2).

pub mod config;
pub mod geodesic;
pub mod moe;
pub mod tensors;
pub mod tpa;
pub mod util;

pub use config::{OlalaConfig, parse_layer_types};
pub use tensors::validate;
