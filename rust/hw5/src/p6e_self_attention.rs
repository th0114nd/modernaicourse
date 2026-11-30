//! Problem 6e: Scaled dot-product self-attention.

use candle_core::{D, Result, Tensor, bail};

/// Compute scaled dot-product attention with an optional additive mask:
///
/// $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d}} + M\right) V$$
///
/// Supports arbitrary leading batch/head dimensions:
/// - `q`: `[..., query_len, d]`
/// - `k`: `[..., key_len, d]`
/// - `v`: `[..., key_len, d_v]`
/// - `mask`: optional additive mask broadcastable to `[..., query_len, key_len]`
///
/// # Output
/// Attention output tensor of shape `[..., query_len, d_v]`.
pub fn self_attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let d = q.dim(D::Minus1)?;
    if d == 0 {
        bail!("degenerate dim");
    }
    let v = v.contiguous()?;
    let k_t = k.t()?.contiguous()?;
    let mut z = q
        .affine((d as f64).sqrt().recip(), 0.0)?
        .broadcast_matmul(&k_t)?;
    if let Some(mask) = mask {
        z = z.broadcast_add(mask)?;
    }
    // softmax: e^si / \sum e^si
    let m = z.max_keepdim(D::Minus1)?;
    z = z.broadcast_sub(&m)?;
    let numer = z.exp()?;
    let denom = numer.sum_keepdim(D::Minus1)?;
    numer.broadcast_div(&denom)?.broadcast_matmul(&v)
}
