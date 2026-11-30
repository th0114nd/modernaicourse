//! Problem 10: `Adam` optimizer with per-parameter moment buffers keyed by `TensorId`.

use std::collections::HashMap;

use candle_core::{backprop::GradStore, bail, Error, Result, Tensor, TensorId, Var};

use crate::Optimizer;

/// Adam optimizer maintaining bias-corrected first (`m`) and second (`v`) moment estimates:
///
/// $$
/// \begin{aligned}
/// m &\leftarrow \beta_1 m + (1 - \beta_1) g \\
/// v &\leftarrow \beta_2 v + (1 - \beta_2) g^2 \\
/// \hat{m} &\leftarrow \frac{m}{1 - \beta_1^t}, \quad \hat{v} \leftarrow \frac{v}{1 - \beta_2^t} \\
/// w &\leftarrow w - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
/// \end{aligned}
/// $$
///
/// # Candle Design Note
/// Each [`Var`] has a stable [`TensorId`] (`var.id()`) that persists across in-place
/// `var.set(&new_tensor)?` updates. Store the per-parameter first- and second-moment
/// tensors in `self.m` and `self.v` keyed by `var.id()`, pre-initialized to zeros in
/// [`Adam::new`]. Parameters without a gradient in `grads` should be skipped gracefully.
#[derive(Debug, Clone)]
pub struct Adam {
    pub params: Vec<Var>,
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    /// First-moment buffers (`u` in `hw5.py`), keyed by `var.id()`.
    pub m: HashMap<TensorId, Tensor>,
    /// Second-moment buffers (`v` in `hw5.py`), keyed by `var.id()`.
    pub v: HashMap<TensorId, Tensor>,
    /// Step counter `t` (starts at `0`, incremented to `1` on the first `step`).
    pub t: usize,
}

impl Adam {
    /// Initialize `Adam` with zero-filled `m` and `v` buffers for every parameter in `params`.
    ///
    /// # Inputs
    /// - `params`: trainable parameters (`model.parameters()`)
    /// - `lr`: learning rate $\eta$ (e.g. `1e-3`)
    /// - `betas`: `(\beta_1, \beta_2)` decay rates (e.g. `(0.9, 0.999)` or `(0.9, 0.95)`)
    /// - `eps`: numerical stability constant $\epsilon$ (e.g. `1e-8`)
    pub fn new(params: Vec<Var>, lr: f64, betas: (f64, f64), eps: f64) -> Result<Self> {
        if lr < 0.0 {
            bail!("learning rate");
        }
        let mut m = HashMap::new();
        let mut v = HashMap::new();
        for p in params.iter() {
            m.insert(p.id(), p.zeros_like()?);
            v.insert(p.id(), p.zeros_like()?);
        }
        Ok(Self {
            params,
            lr,
            betas,
            eps,
            m,
            v,
            t: 0,
        })
    }

    /// Provided convenience method (do not modify): delegates to [`Optimizer::step`].
    pub fn step(&mut self, grads: &GradStore) -> Result<()> {
        <Self as Optimizer>::step(self, grads)
    }

    /// Provided no-op (do not modify): Candle produces a fresh [`GradStore`] on every `backward()`.
    pub fn zero_grad(&mut self) {
        <Self as Optimizer>::zero_grad(self);
    }
}

impl Optimizer for Adam {
    /// Apply one bias-corrected Adam update using gradients from `grads`.
    fn step(&mut self, grads: &GradStore) -> Result<()> {
        self.t += 1;
        for param in &self.params {
            let pid = param.id();
            let m = self.m.get_mut(&pid).ok_or_else(|| Error::msg("no m"))?;
            let v = self.v.get_mut(&pid).ok_or_else(|| Error::msg("no v"))?;
            let g = grads
                .get(param.as_tensor())
                .ok_or_else(|| Error::msg("no g"))?;
            let (b1, b2) = self.betas;
            // m <- b1 m + (1 - b1) g
            *m = m.affine(b1, 0.0)?.add(&g.affine(1.0 - b1, 0.0)?)?;
            // v <- b2 v + (1 - b2) g^2
            *v = v.affine(b2, 0.0)?.add(&g.sqr()?.affine(1.0 - b2, 0.0)?)?;
            // mhat <- m/(1-b1^t)
            let mhat = m.affine((1.0 - b1.powi(self.t as i32)).recip(), 0.0)?;
            // vhat <- v/(1-b2^t)
            let vhat = v.affine((1.0 - b2.powi(self.t as i32)).recip(), 0.0)?;
            // w <- w - eta * mhat/(sqrt(vhat) + eps)
            let w = param.as_tensor();
            let wp = w.sub(
                &mhat
                    .div(&vhat.sqrt()?.affine(1.0, self.eps)?)?
                    .affine(self.lr, 0.0)?,
            )?;
            param.set(&wp)?;
        }
        Ok(())
    }
}
