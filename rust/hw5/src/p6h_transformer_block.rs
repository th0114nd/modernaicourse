//! Problem 6h: Pre-norm `TransformerBlock` with functional `rms_norm` and `MLP`.

use candle_core::{Device, Result, Tensor, Var};

use crate::{MLP, MultiHeadAttentionKVCache, rms_norm};

/// Pre-norm Transformer decoder block with residual connections:
///
/// $$Z = X + \text{Attention}(\text{rms\_norm}(X))$$
/// $$\text{out} = Z + \text{MLP}(\text{rms\_norm}(Z))$$
///
/// # Requirements (differences from HW4)
/// - Uses functional [`rms_norm`] with `eps = 1e-5` (no learned norm weights).
/// - Uses the two-layer [`MLP`] instead of `GatedMLP`.
/// - `parameters(&self)` returns all trainable parameters from `attn` and `mlp`.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attn: MultiHeadAttentionKVCache,
    pub mlp: MLP,
}

impl TransformerBlock {
    /// Initialize a `TransformerBlock`.
    pub fn new(
        dim: usize,
        n_heads: usize,
        ffn_dim: usize,
        max_cache_size: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            attn: MultiHeadAttentionKVCache::new(dim, n_heads, max_cache_size, device)?,
            mlp: MLP::new(dim, ffn_dim, device)?,
        })
    }

    /// Apply one Transformer block to `x` of shape `[batch, seq_len, dim]`.
    pub fn forward(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        seq_pos: usize,
        use_kv_cache: bool,
    ) -> Result<Tensor> {
        let eps = 1e-5;
        let attn_out = self
            .attn
            .forward(&rms_norm(x, eps)?, mask, seq_pos, use_kv_cache)?;
        let z = (attn_out + x)?;
        self.mlp.forward(&rms_norm(&z, eps)?)? + z
    }

    /// Return all trainable parameters owned by this block.
    pub fn parameters(&self) -> Vec<Var> {
        self.attn
            .parameters()
            .iter()
            .chain(self.mlp.parameters().iter())
            .cloned()
            .collect()
    }
}
