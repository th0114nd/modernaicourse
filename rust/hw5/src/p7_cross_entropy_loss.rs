//! Problem 7: Arbitrary-rank cross-entropy loss.

use candle_core::{bail, Error, Result, Tensor};

/// Compute the average cross-entropy loss over an arbitrary-rank batch of logits and targets:
///
/// $$\mathcal{L} = \frac{1}{M} \sum_{i=1}^{M} \left( \log \sum_{j=1}^{k} e^{z_{i,j}} - z_{i, y_i} \right)$$
///
/// # Inputs
/// - `logits`: $N$-D float tensor of shape `[..., k]`
/// - `y`: $(N-1)$-D integer (`DType::U32`) tensor of target class indices in `[0, k)` with shape `[...]`
///
/// # Output
/// Scalar (rank-0 `[]`) `Tensor` containing the mean cross-entropy loss.
///
/// # Implementation hints
/// - Reshape `logits` to `[M, k]` and `y` to `[M]` (where `M = y.elem_count()`).
/// - Subtract row-wise maxima (`logits_2d.max_keepdim(D::Minus1)?`) before `exp()` for numerical stability.
/// - Extract target logits with `logits_2d.gather(&y_1d.unsqueeze(1)?, 1)?.squeeze(1)?`.
pub fn cross_entropy_loss(logits: &Tensor, y: &Tensor) -> Result<Tensor> {
    let (&k, others) = logits
        .dims()
        .split_last()
        .ok_or_else(|| Error::msg("no dims"))?;
    if others != y.dims() {
        bail!("dim mismatch");
    }
    let m = y.elem_count();
    let logits = logits.reshape((m, k))?;
    let lse = logits.log_sum_exp(1)?;
    let y = y.reshape((m, 1))?;
    let indexed = logits.gather(&y, 1)?.squeeze(1)?;
    lse.sub(&indexed)?.mean_all()
}
