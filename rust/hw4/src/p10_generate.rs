//! Problem 10: Autoregressive text generation with KV caching.

use std::io::{self, Write};

use candle_core::{bail, Device, IndexOp, Result, Tensor};

use crate::llama::multinomial;
use crate::llama::CausalLM;
use crate::tokenizer::Tokenizer;

/// Generate tokens autoregressively using KV caching, optionally streaming decoded
/// tokens to `writer`.
///
/// # Algorithm
/// 1. If `max_tokens == 0`, return `Ok(Vec::new())` immediately.
/// 2. **Prefill**: construct a `[1, prompt_tokens.len()]` `u32` tensor on `Device::Cpu` and call
///    `model.forward(&prompt_tensor, 0, true)?` to populate the KV cache and obtain initial logits.
///    Track `seq_pos = prompt_tokens.len()`.
/// 3. Repeat up to `max_tokens` times:
///    - Extract the logits of the **last** sequence position (1D tensor of shape `[vocab_size]`).
///    - Compute temperature-scaled probabilities: divide logits by `temp`, apply numerically
///      stable softmax (`max`-shifted `exp` normalized by sum), and sample `next_token` via
///      [`multinomial`].
///    - Append `next_token` to `generated`.
///    - If `writer` is `Some(w)`, write `tokenizer.decode(&[next_token])?` to `w` and flush `w`.
///      *(Note: matching `hw4_tests.py`, the token is written before checking stop tokens.)*
///    - If `tokenizer.is_stop_token(next_token)` or `generated.len() == max_tokens`, break.
///    - **Decode step**: wrap `[next_token]` as a `[1, 1]` `u32` tensor and call
///      `model.forward(&next_tensor, seq_pos, true)?`, then advance `seq_pos`.
/// 4. Return `generated` (not including `prompt_tokens`, but including the stop token if one was
///    sampled).
pub fn generate_with_writer<M: CausalLM, T: Tokenizer>(
    model: &mut M,
    prompt_tokens: &[u32],
    tokenizer: &T,
    temp: f64,
    max_tokens: usize,
    mut writer: Option<&mut dyn Write>,
    device: &Device,
) -> Result<Vec<u32>> {
    // BEGIN YOUR CODE
    // 1. early exit
    if max_tokens == 0 {
        return Ok(Vec::new());
    }
    if temp == 0.0 {
        bail!("0T");
    }
    // 2: prefill
    let prompt_tensor = Tensor::new(prompt_tokens, device)?.reshape((1, prompt_tokens.len()))?;
    let seq_len = prompt_tokens.len();
    if seq_len == 0 {
        bail!("no prompt");
    }
    let mut logits = model
        .forward(&prompt_tensor, 0, true)?
        .i((0, seq_len - 1))?;
    let mut generated = vec![];
    // 3: loop
    for seq_pos in prompt_tokens.len()..prompt_tokens.len() + max_tokens {
        // Extract the logits of the **last** sequence position (1D tensor of shape `[vocab_size]`).
        logits = logits.affine(temp.recip(), 0.0)?;
        // Compute temperature-scaled probabilities: divide logits by `temp`, apply numerically
        // stable softmax (`max`-shifted `exp` normalized by sum), and sample `next_token` via
        // [`multinomial`].
        let m = logits.max_all()?;
        let likelihoods = logits.broadcast_sub(&m)?.exp()?;
        let probs = likelihoods.broadcast_div(&likelihoods.sum_all()?)?;
        let next_token = multinomial(&probs)?;
        // Append `next_token` to `generated`.
        generated.push(next_token);
        // If `writer` is `Some(w)`, write `tokenizer.decode(&[next_token])?` to `w` and flush `w`.
        // *(Note: matching `hw4_tests.py`, the token is written before checking stop tokens.)*
        if let Some(w) = writer.as_deref_mut() {
            let msg = tokenizer.decode(&[next_token])?;
            w.write_all(msg.as_bytes())?;
            w.flush()?;
        }
        if tokenizer.is_stop_token(next_token) || generated.len() == max_tokens {
            break;
        }
        let next_tensor = Tensor::new(next_token, device)?.reshape((1, 1))?;
        logits = model.forward(&next_tensor, seq_pos, true)?.i((0, 0))?;
    }
    Ok(generated)

    // END YOUR CODE
}

/// Provided wrapper (do not modify): autoregressive generation matching `hw4.py`'s signature.
///
/// When `verbose` is `true`, streams decoded tokens directly to stdout.
pub fn generate<M: CausalLM, T: Tokenizer>(
    model: &mut M,
    prompt_tokens: &[u32],
    tokenizer: &T,
    temp: f64,
    max_tokens: usize,
    verbose: bool,
    device: &Device,
) -> Result<Vec<u32>> {
    let mut writer = if verbose { Some(io::stdout()) } else { None };

    generate_with_writer(
        model,
        prompt_tokens,
        tokenizer,
        temp,
        max_tokens,
        writer.as_mut().map(|w| w as _),
        device,
    )
}
