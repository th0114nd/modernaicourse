//! Problem 6g: Two-layer `MLP` feed-forward network.

use candle_core::{Device, Result, Tensor, Var, bail};

use crate::{Linear, silu};

/// Standard two-layer feed-forward network with SiLU nonlinearity:
///
/// $$\text{MLP}(X) = \text{SiLU}(X W_1^T) W_2^T$$
///
/// # Requirements (difference from HW4's `GatedMLP`)
/// - Contains two bias-free linear layers:
///   - `pub w1: Linear` (`dim -> ffn_dim`)
///   - `pub w2: Linear` (`ffn_dim -> dim`)
/// - `parameters(&self)` returns all trainable parameters from `w1` and `w2`.
#[derive(Debug, Clone)]
pub struct MLP {
    /// Up-projection (`dim -> ffn_dim`).
    pub w1: Linear,
    /// Down-projection (`ffn_dim -> dim`).
    pub w2: Linear,
}

impl MLP {
    /// Initialize the two-layer `MLP`.
    pub fn new(dim: usize, ffn_dim: usize, device: &Device) -> Result<Self> {
        if dim == 0 || ffn_dim == 0 {
            bail!("bad dims");
        }
        Ok(Self {
            w1: Linear::new(dim, ffn_dim, device)?,
            w2: Linear::new(ffn_dim, dim, device)?,
        })
    }

    /// Apply $\text{SiLU}(X W_1^T) W_2^T$ to `x` of shape `[..., dim]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.w2.forward(&silu(&self.w1.forward(x)?)?)
    }

    /// Return all trainable parameters owned by this layer.
    pub fn parameters(&self) -> Vec<Var> {
        self.w1
            .parameters()
            .iter()
            .chain(self.w2.parameters().iter())
            .cloned()
            .collect()
    }
}
