//! Problem 6f: Multi-head attention with KV caching.

use candle_core::{DType, Device, Result, Tensor, Var, bail};

use crate::{Linear, self_attention};

/// Multi-head self-attention with a pre-allocated KV cache for fast autoregressive decoding.
///
/// # Requirements
/// - Contains linear projections `wq`, `wk`, `wv`, `wp` (each `dim -> dim`).
/// - Contains `k_cache` and `v_cache` of shape `[1, max_cache_size, dim]` (`DType::F32`),
///   initialized to all zeros.
/// - When `use_kv_cache == true`:
///   write new `K = wk(x)` and `V = wv(x)` into `k_cache` / `v_cache` at `seq_pos .. seq_pos + seq_len`,
///   and attend over cached positions `0 .. seq_pos + seq_len`.
/// - When `use_kv_cache == false`:
///   run standard multi-head self-attention for any `batch_size >= 1` without mutating the caches
///   (used during training).
/// - `parameters(&self)` returns all trainable `Var`s from `wq`, `wk`, `wv`, and `wp`.
#[derive(Debug, Clone)]
pub struct MultiHeadAttentionKVCache {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wp: Linear,
    /// Cached keys of shape `[1, max_cache_size, dim]`.
    pub k_cache: Tensor,
    /// Cached values of shape `[1, max_cache_size, dim]`.
    pub v_cache: Tensor,
    pub dim: usize,
    pub n_heads: usize,
    pub max_cache_size: usize,
}

impl MultiHeadAttentionKVCache {
    /// Initialize multi-head attention with zero-filled KV caches of shape `[1, max_cache_size, dim]`.
    pub fn new(dim: usize, n_heads: usize, max_cache_size: usize, device: &Device) -> Result<Self> {
        if dim == 0 || n_heads == 0 || max_cache_size == 0 || !dim.is_multiple_of(n_heads) {
            bail!("bad input");
        }
        Ok(Self {
            wq: Linear::new(dim, dim, device)?,
            wk: Linear::new(dim, dim, device)?,
            wv: Linear::new(dim, dim, device)?,
            wp: Linear::new(dim, dim, device)?,
            k_cache: Tensor::zeros((1, max_cache_size, dim), DType::F32, device)?,
            v_cache: Tensor::zeros((1, max_cache_size, dim), DType::F32, device)?,
            dim,
            n_heads,
            max_cache_size,
        })
    }

    /// Compute multi-head self-attention, optionally updating and attending over the KV cache.
    pub fn forward(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        seq_pos: usize,
        use_kv_cache: bool,
    ) -> Result<Tensor> {
        let (batch, seq_len, dim) = x.dims3()?;
        if dim != self.dim {
            bail!("dim mismatch");
        }
        let split_heads = |t: Tensor| -> Result<Tensor> {
            // TODO: dedup with line 66?<C-F10>
            let (b, s, d) = t.dims3()?;
            if d != dim {
                bail!("bad dim")
            };
            t.reshape(&[b, s, self.n_heads, self.dim / self.n_heads])?
                .transpose(1, 2)
        };
        let merge_heads = |t: Tensor| -> Result<Tensor> {
            t.transpose(1, 2)?
                .contiguous()?
                .reshape(&[batch, seq_len, dim])
        };
        let sa = {
            let mut k = self.wk.forward(x)?;
            let mut v = self.wv.forward(x)?;
            let q = split_heads(self.wq.forward(x)?)?;
            if use_kv_cache {
                if batch != 1 {
                    bail!("bad batch");
                }
                let kv_seq_len = seq_len + seq_pos;
                let target = &[0..1, seq_pos..kv_seq_len, 0..dim];
                self.k_cache = self.k_cache.slice_assign(target, &k)?.detach();
                self.v_cache = self.v_cache.slice_assign(target, &v)?.detach();
                k = self.k_cache.narrow(1, 0, kv_seq_len)?;
                v = self.v_cache.narrow(1, 0, kv_seq_len)?;
            }
            k = split_heads(k)?;
            v = split_heads(v)?;
            self_attention(&q, &k, &v, mask)?
        };
        self.wp.forward(&merge_heads(sa)?)
    }

    /// Return all trainable parameters owned by this layer.
    pub fn parameters(&self) -> Vec<Var> {
        let mut params = Vec::new();
        params.extend(self.wq.parameters());
        params.extend(self.wk.parameters());
        params.extend(self.wv.parameters());
        params.extend(self.wp.parameters());
        params
    }
}
