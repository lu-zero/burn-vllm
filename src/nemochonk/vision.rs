//! ViT tower (C10 owner, deferred): 30 layers, patch merge projector and the
//! vision-language adapter. Text-only support lands first.
//!
//! The public shape is frozen by `super`; C10 owns the exact tensor arguments
//! once the tower is implemented.

use anyhow::{Result, bail};

use super::NemoConfig;

/// Vision tower weights.
#[derive(Debug, Default)]
pub struct VisionW;

/// Embeds an RGB image into image tokens (`[tokens, dim]`).
///
/// `pixels` is `width * height * 3` interleaved f32 RGB values.
pub fn embed_images(
    _cfg: &NemoConfig,
    _w: &VisionW,
    _pixels: &[f32],
    _width: usize,
    _height: usize,
) -> Result<Vec<f32>> {
    bail!("nemochonk: vision tower is deferred")
}
