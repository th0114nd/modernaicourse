//! Problem 12: Autoregressive text generation with KV caching and EOT stopping.

use std::io::{self, Write};

use candle_core::{bail, IndexOp, Result, Tensor};

use crate::nn::multinomial;
use crate::nn::CausalLM;
use crate::tinystories::Tokenizer;

/// Generate tokens autoregressively using KV caching, optionally streaming decoded
/// tokens to `writer`.
///
/// # Algorithm (differences from HW4)
/// 1. If `max_tokens == 0`, return `Ok(Vec::new())` immediately.
/// 2. Determine the model's device via `let device = model.device().clone();` and build
///    input token tensors on `&device` (so CPU and CUDA models both work seamlessly).
/// 3. **Prefill**: create a `[1, prompt_tokens.len()]` `u32` tensor on `&device` and call
///    `model.forward(&prompt_tensor, 0, true)?`. Track `seq_pos = prompt_tokens.len()`.
/// 4. Repeat up to `max_tokens` times:
///    - Extract the logits of the **last** sequence position as a 1D `DType::F32` tensor
///      of shape `[vocab_size]`.
///    - Compute temperature-scaled probabilities: divide logits by `temp`, apply numerically
///      stable softmax (`max`-shifted `exp` divided by sum), and sample `next_token` via
///      [`multinomial`].
///    - Append `next_token` to `generated`.
///    - If `writer` is `Some(w)`, write `tokenizer.decode(&[next_token])?` to `w` and flush `w`.
///      *(Matches `hw5_tests.py`: the token is written before checking `eot_token`.)*
///    - If `next_token == tokenizer.eot_token()` or `generated.len() == max_tokens`, break.
///    - **Decode step**: wrap `[next_token]` as a `[1, 1]` `u32` tensor on `&device`, call
///      `model.forward(&next_tensor, seq_pos, true)?`, and advance `seq_pos += 1`.
/// 5. Return `generated` (excluding `prompt_tokens`, including `eot_token` if sampled).
pub fn generate_with_writer<M: CausalLM, T: Tokenizer>(
    model: &mut M,
    prompt_tokens: &[u32],
    tokenizer: &T,
    temp: f64,
    max_tokens: usize,
    mut writer: Option<&mut dyn Write>,
) -> Result<Vec<u32>> {
    // early exit
    if max_tokens == 0 {
        return Ok(Vec::new());
    }
    if temp == 0.0 {
        bail!("0T");
    }
    // prefill
    let device = model.device().clone();
    let prompt_tensor = Tensor::new(prompt_tokens, &device)?.reshape((1, prompt_tokens.len()))?;
    let seq_len = prompt_tokens.len();
    if seq_len == 0 {
        bail!("no prompt");
    }
    let mut logits = model
        .forward(&prompt_tensor, 0, true)?
        .i((0, seq_len - 1))?;
    let mut generated = vec![];
    // loop
    for seq_pos in prompt_tokens.len()..prompt_tokens.len() + max_tokens {
        logits = logits.affine(temp.recip(), 0.0)?;
        let m = logits.max_all()?;
        let likelihoods = logits.broadcast_sub(&m)?.exp()?;
        let probs = likelihoods.broadcast_div(&likelihoods.sum_all()?)?;
        let next_token = multinomial(&probs)?;
        generated.push(next_token);
        if let Some(w) = writer.as_deref_mut() {
            let msg = tokenizer.decode(&[next_token])?;
            w.write_all(msg.as_bytes())?;
            w.flush()?;
        }
        if next_token == tokenizer.eot_token() || generated.len() == max_tokens {
            break;
        }
        let next_tensor = Tensor::new(next_token, &device)?.reshape((1, 1))?;
        logits = model.forward(&next_tensor, seq_pos, true)?.i((0, 0))?;
    }
    Ok(generated)
}

/// Provided wrapper (do not modify): autoregressive generation matching `hw5.py`'s signature.
///
/// When `verbose` is `true`, streams decoded tokens directly to stdout.
pub fn generate<M: CausalLM, T: Tokenizer>(
    model: &mut M,
    prompt_tokens: &[u32],
    tokenizer: &T,
    temp: f64,
    max_tokens: usize,
    verbose: bool,
) -> Result<Vec<u32>> {
    if verbose {
        let mut stdout = io::stdout();
        generate_with_writer(
            model,
            prompt_tokens,
            tokenizer,
            temp,
            max_tokens,
            Some(&mut stdout),
        )
    } else {
        generate_with_writer(model, prompt_tokens, tokenizer, temp, max_tokens, None)
    }
}
