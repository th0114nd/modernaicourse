//! Problem 6i: Complete trainable `LLM` decoder-only Transformer.

use candle_core::{DType, Device, Result, Tensor, Var};

use crate::{rms_norm, CausalLM, Embedding, Linear, TransformerBlock};

/// Complete decoder-only Transformer language model trained from scratch on TinyStories.
///
/// # Requirements (differences from HW4's `Llama3Simplified`)
/// - `embedding: Embedding` (`num_tokens`, `dim`) — initialized $\mathcal{N}(0, 1)$.
/// - `pos_embeddings: Var` of shape `[max_seq_len, dim]` — trainable, initialized $\mathcal{N}(0, 1)$.
/// - `layers: Vec<TransformerBlock>` of length `num_layers`.
/// - `output: Linear` (`dim -> num_tokens`).
/// - `mask: Tensor` of shape `[max_seq_len, max_seq_len]` (`DType::F32`), causal upper-triangular
///   mask (`0.0` on and below diagonal, `-inf` strictly above diagonal).
/// - Final normalization uses functional [`rms_norm`] with `eps = 1e-5`.
/// - `parameters(&self)` collects all trainable [`Var`]s across `embedding`, `pos_embeddings`,
///   all `layers`, and `output`.
#[derive(Debug, Clone)]
pub struct LLM {
    pub embedding: Embedding,
    /// Trainable positional embeddings of shape `[max_seq_len, dim]`.
    pub pos_embeddings: Var,
    pub layers: Vec<TransformerBlock>,
    pub output: Linear,
    /// Precomputed causal attention mask of shape `[max_seq_len, max_seq_len]`.
    pub mask: Tensor,
}

impl LLM {
    /// Initialize the `LLM` model.
    pub fn new(
        num_tokens: usize,
        dim: usize,
        n_heads: usize,
        max_seq_len: usize,
        ffn_dim: usize,
        num_layers: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(TransformerBlock::new(
                dim,
                n_heads,
                ffn_dim,
                max_seq_len,
                device,
            )?);
        }
        let mask = {
            let lower_tri = Tensor::tril2(max_seq_len, DType::U8, device)?;
            let mask_shape = (max_seq_len, max_seq_len);
            let zeros = Tensor::new(0.0_f32, device)?.broadcast_as(mask_shape)?;
            let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?.broadcast_as(mask_shape)?;
            lower_tri.where_cond(&zeros, &neg_inf)?
        };

        Ok(Self {
            embedding: Embedding::new(num_tokens, dim, device)?,
            pos_embeddings: Var::randn(0.0_f32, 1.0_f32, (max_seq_len, dim), device)?,
            layers,
            output: Linear::new(dim, num_tokens, device)?,
            mask,
        })
    }

    /// Run the forward pass over `tokens` (`[batch, seq_len]`, `DType::U32`).
    ///
    /// Returns logits of shape `[batch, seq_len, num_tokens]`.
    pub fn forward(
        &mut self,
        tokens: &Tensor,
        seq_pos: usize,
        use_kv_cache: bool,
    ) -> Result<Tensor> {
        let (_batch, seq_len) = tokens.dims2()?;
        let mut z = self
            .embedding
            .forward(tokens)?
            .broadcast_add(&self.pos_embeddings.narrow(0, seq_pos, seq_len)?)?;
        let mask = if seq_len == 1 {
            None
        } else {
            let row_start = if use_kv_cache { seq_pos } else { 0 };
            Some(
                self.mask
                    .narrow(0, row_start, seq_len)?
                    .narrow(1, 0, row_start + seq_len)?
                    .contiguous()?,
            )
        };
        for layer in &mut self.layers {
            z = layer.forward(&z, mask.as_ref(), seq_pos, use_kv_cache)?;
        }
        self.output.forward(&rms_norm(&z, 1e-5)?)
    }

    /// Return all trainable parameters owned by the model.
    pub fn parameters(&self) -> Vec<Var> {
        let mut params = Vec::new();
        params.extend(self.embedding.parameters());
        params.push(self.pos_embeddings.clone());
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params.extend(self.output.parameters());
        params
    }
}

/// Provided trait impl (do not modify): wires [`LLM`] into [`crate::train_llm`] and [`crate::generate`].
impl CausalLM for LLM {
    fn forward(&mut self, tokens: &Tensor, seq_pos: usize, use_kv_cache: bool) -> Result<Tensor> {
        LLM::forward(self, tokens, seq_pos, use_kv_cache)
    }

    fn device(&self) -> &Device {
        self.embedding.weight.device()
    }
}
