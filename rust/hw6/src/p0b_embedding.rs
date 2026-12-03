//! Part 0b: `Embedding` layer with standard normal random initialization.
//!
//! Identical to HW5 (`Embedding`); copy your implementation from `hw5`.

use candle_core::{Device, Result, Tensor, Var};

/// Trainable token embedding lookup table mapping integer token IDs to dense vectors.
///
/// # Requirements (difference from HW4)
/// - Store `pub weight: Var` of shape `[num_tokens, dim]` (`DType::F32`).
/// - Initialize `weight` with standard normal entries $\mathcal{N}(0, 1)$ (unscaled):
///   `Var::randn(0.0_f32, 1.0_f32, (num_tokens, dim), device)?`.
/// - `forward(&self, y)` maps integer token IDs of arbitrary shape `[...]` (`DType::U32`)
///   to embeddings of shape `[..., dim]`.
/// - `parameters(&self)` returns `vec![self.weight.clone()]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    /// Embedding table of shape `[num_tokens, dim]`.
    pub weight: Var,
}

impl Embedding {
    /// Initialize the `Embedding` table with $\mathcal{N}(0, 1)$ weights.
    pub fn new(num_tokens: usize, dim: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: Var::randn(0.0_f32, 1.0_f32, (num_tokens, dim), device)?,
        })
    }

    /// Look up embeddings for an arbitrary-rank `u32` token ID tensor `y`.
    pub fn forward(&self, y: &Tensor) -> Result<Tensor> {
        // y: [[t1, t2], [t3, t4]]
        // weight: t_i => mbd_i
        // expected output: [[m1, m2], [m3, m4]]
        // dims(output) = [dims(y); dim]
        let mut out_dims = y.dims().to_owned();
        out_dims.push(self.weight.dims()[1]);
        self.weight
            .index_select(&y.flatten_all()?, 0)?
            .reshape(out_dims)
    }

    /// Return all trainable parameters owned by this layer.
    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone()]
    }
}
