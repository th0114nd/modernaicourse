//! Part 0k: Complete trainable `LLM` decoder-only Transformer with checkpoint I/O
//! (`load_weights`, `save_weights`) and independent reference-model snapshotting (`deep_clone`).
//!
//! Copy your `new`, `forward`, and `parameters` implementations from HW5.
//! Leave the provided `load_weights`, `save_weights`, `deep_clone`, and `CausalLM` methods untouched.

use std::collections::HashMap;
use std::path::Path;

#[allow(unused_imports)]
use candle_core::{DType, Device, Error, Result, Tensor, Var};

#[allow(unused_imports)]
use crate::{
    load_checkpoint_tensors, rms_norm, CausalLM, Embedding, Linear, MultiHeadAttentionKVCache,
    TransformerBlock, MLP,
};

/// Complete decoder-only Transformer language model used for SFT chat tuning and DPO.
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

impl LLM {
    /// Provided method (do not modify): load weights from either a PyTorch `.pth` checkpoint
    /// (`candle_core::pickle::read_all`) or a `.safetensors` checkpoint
    /// (`candle_core::safetensors::load`), using the Llama-like key layout from `hw6.py`.
    ///
    /// All tensors are converted to `DType::F32` on the model's current device.
    pub fn load_weights<P: AsRef<Path>>(&mut self, filename: P) -> Result<()> {
        let device = self.embedding.weight.device().clone();
        let checkpoint = load_checkpoint_tensors(filename, &device)?;

        let get = |key: &str| -> Result<&Tensor> {
            checkpoint
                .get(key)
                .ok_or_else(|| Error::Msg(format!("missing checkpoint tensor '{key}'")))
        };

        self.embedding.weight.set(get("tok_embeddings.weight")?)?;
        self.pos_embeddings.set(get("pos_embeddings.weight")?)?;
        self.output.weight.set(get("output.weight")?)?;

        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer
                .attn
                .wq
                .weight
                .set(get(&format!("layers.{i}.attention.wq.weight"))?)?;
            layer
                .attn
                .wk
                .weight
                .set(get(&format!("layers.{i}.attention.wk.weight"))?)?;
            layer
                .attn
                .wv
                .weight
                .set(get(&format!("layers.{i}.attention.wv.weight"))?)?;
            // Note: Llama checkpoints store the output projection under `.wo.weight`.
            layer
                .attn
                .wp
                .weight
                .set(get(&format!("layers.{i}.attention.wo.weight"))?)?;

            layer
                .mlp
                .w1
                .weight
                .set(get(&format!("layers.{i}.feed_forward.w1.weight"))?)?;
            layer
                .mlp
                .w2
                .weight
                .set(get(&format!("layers.{i}.feed_forward.w2.weight"))?)?;
        }
        Ok(())
    }

    /// Provided method (do not modify): save weights to a `.safetensors` file using the
    /// exact Llama-like key layout from `hw6.py` (readable back via [`LLM::load_weights`]).
    ///
    /// Saves detached `DType::F32` tensors on CPU so saving/reloading is lossless during
    /// local finetuning; use [`LLM::save_weights_bf16`] for compact `bfloat16` checkpoints
    /// matching `hw6.py`'s disk footprint.
    pub fn save_weights<P: AsRef<Path>>(&self, filename: P) -> Result<()> {
        self.save_weights_with_dtype(filename, DType::F32)
    }

    /// Provided method (do not modify): save weights in `DType::BF16` `.safetensors` format
    /// (matching `hw6.py`'s `.to(torch.bfloat16).cpu()` checkpoint compression).
    pub fn save_weights_bf16<P: AsRef<Path>>(&self, filename: P) -> Result<()> {
        self.save_weights_with_dtype(filename, DType::BF16)
    }

    fn save_weights_with_dtype<P: AsRef<Path>>(&self, filename: P, dtype: DType) -> Result<()> {
        let prep = |v: &Var| -> Result<Tensor> {
            v.as_detached_tensor()
                .to_device(&Device::Cpu)?
                .to_dtype(dtype)
        };

        let mut checkpoint: HashMap<String, Tensor> =
            HashMap::with_capacity(3 + self.layers.len() * 6);
        checkpoint.insert(
            "tok_embeddings.weight".to_string(),
            prep(&self.embedding.weight)?,
        );
        checkpoint.insert(
            "pos_embeddings.weight".to_string(),
            prep(&self.pos_embeddings)?,
        );
        checkpoint.insert("output.weight".to_string(), prep(&self.output.weight)?);

        for (i, layer) in self.layers.iter().enumerate() {
            checkpoint.insert(
                format!("layers.{i}.attention.wq.weight"),
                prep(&layer.attn.wq.weight)?,
            );
            checkpoint.insert(
                format!("layers.{i}.attention.wk.weight"),
                prep(&layer.attn.wk.weight)?,
            );
            checkpoint.insert(
                format!("layers.{i}.attention.wv.weight"),
                prep(&layer.attn.wv.weight)?,
            );
            checkpoint.insert(
                format!("layers.{i}.attention.wo.weight"),
                prep(&layer.attn.wp.weight)?,
            );
            checkpoint.insert(
                format!("layers.{i}.feed_forward.w1.weight"),
                prep(&layer.mlp.w1.weight)?,
            );
            checkpoint.insert(
                format!("layers.{i}.feed_forward.w2.weight"),
                prep(&layer.mlp.w2.weight)?,
            );
        }

        candle_core::safetensors::save(&checkpoint, filename)
    }

    /// Provided method (do not modify): create a **deep** independent copy of this `LLM`
    /// with freshly allocated [`Var`]s and distinct [`TensorId`](candle_core::TensorId)s.
    ///
    /// # Why `deep_clone` instead of `.clone()`?
    /// In Candle, `Var::clone()` is a shallow `Arc` clone sharing the same underlying
    /// mutable storage! Updating `model` via `Adam::step` (`var.set(...)`) would silently
    /// mutate `model.clone()`. Always use `model.deep_clone()?` to create the frozen
    /// reference model `model_ref` for DPO (counterpart to `copy.deepcopy(model)` in PyTorch).
    pub fn deep_clone(&self) -> Result<Self> {
        let clone_var = |v: &Var| -> Result<Var> {
            let copied = v.as_detached_tensor().copy()?;
            Var::from_tensor(&copied)
        };
        let clone_linear = |l: &Linear| -> Result<Linear> {
            Ok(Linear {
                weight: clone_var(&l.weight)?,
            })
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layers.push(TransformerBlock {
                attn: MultiHeadAttentionKVCache {
                    wq: clone_linear(&layer.attn.wq)?,
                    wk: clone_linear(&layer.attn.wk)?,
                    wv: clone_linear(&layer.attn.wv)?,
                    wp: clone_linear(&layer.attn.wp)?,
                    k_cache: layer.attn.k_cache.copy()?,
                    v_cache: layer.attn.v_cache.copy()?,
                    dim: layer.attn.dim,
                    n_heads: layer.attn.n_heads,
                    max_cache_size: layer.attn.max_cache_size,
                },
                mlp: MLP {
                    w1: clone_linear(&layer.mlp.w1)?,
                    w2: clone_linear(&layer.mlp.w2)?,
                },
            });
        }

        Ok(Self {
            embedding: Embedding {
                weight: clone_var(&self.embedding.weight)?,
            },
            pos_embeddings: clone_var(&self.pos_embeddings)?,
            layers,
            output: clone_linear(&self.output)?,
            mask: self.mask.copy()?,
        })
    }
}

/// Provided trait impl (do not modify): wires [`LLM`] into [`crate::train_llm_chat`],
/// [`crate::dpo_loss`], [`crate::train_dpo`], and [`crate::generate`].
impl CausalLM for LLM {
    fn forward(&mut self, tokens: &Tensor, seq_pos: usize, use_kv_cache: bool) -> Result<Tensor> {
        LLM::forward(self, tokens, seq_pos, use_kv_cache)
    }

    fn device(&self) -> &Device {
        self.embedding.weight.device()
    }
}
