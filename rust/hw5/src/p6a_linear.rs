//! Problem 6a: `Linear` layer (no bias) with Kaiming-style random initialization.

use candle_core::{Device, Result, Tensor, Var, bail};

/// A trainable linear (fully connected) layer without bias, implementing $f(X) = X W^T$.
///
/// # Requirements (difference from HW4)
/// - Store `pub weight: Var` of shape `[out_dim, in_dim]` (`DType::F32`).
/// - Initialize `weight` with random normal entries scaled by $\sqrt{2 / \text{in\_dim}}$:
///   `Var::randn(0.0_f32, (2.0 / in_dim as f64).sqrt() as f32, (out_dim, in_dim), device)?`.
/// - `forward(&self, x)` computes $X W^T$ for arbitrary leading dimensions
///   `[..., in_dim]` $\to$ `[..., out_dim]`.
/// - `parameters(&self)` returns `vec![self.weight.clone()]`.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix of shape `[out_dim, in_dim]`.
    pub weight: Var,
}

impl Linear {
    /// Initialize the `Linear` layer with $\mathcal{N}(0, 2 / \text{in\_dim})$ weights.
    pub fn new(in_dim: usize, out_dim: usize, device: &Device) -> Result<Self> {
        if in_dim == 0 || out_dim == 0 {
            bail!("bad dims");
        }
        Ok(Self {
            weight: Var::randn(
                0.0_f32,
                (2.0 / in_dim as f64).sqrt() as f32,
                (out_dim, in_dim),
                device,
            )?,
        })
    }

    /// Apply $X W^T$ to an input tensor of shape `[..., in_dim]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_matmul(&self.weight.t()?.contiguous()?)
    }

    /// Return all trainable parameters owned by this layer.
    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone()]
    }
}
