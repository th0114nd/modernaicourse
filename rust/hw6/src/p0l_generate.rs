//! Part 0l: Autoregressive text generation with KV caching and configurable stop token.
//!
//! Updated from HW5 to accept an arbitrary `eot_token: Option<u32>` so chat generation
//! can stop on `</ASSISTANT>` (`Some(50300)`) while base-model generation can pass `None`
//! or `Some(tokenizer.eot_token())`.

use std::io::{self, Write};

use candle_core::{bail, IndexOp, Result, Tensor};

use crate::chat::Tokenizer;
use crate::nn::multinomial;
use crate::nn::CausalLM;

/// Generate tokens autoregressively using KV caching, optionally stopping at `eot_token`
/// and optionally streaming decoded tokens to `writer`.
///
/// # Algorithm (difference from HW5)
/// Identical to HW5's `generate_with_writer`, except instead of hardcoding
/// `tokenizer.eot_token()`, stop when `eot_token == Some(next_token)` (after appending
/// `next_token` to `generated` and writing it to `writer`). If `eot_token` is `None`,
/// generate all `max_tokens` tokens.
pub fn generate_with_writer<M: CausalLM, T: Tokenizer>(
    model: &mut M,
    prompt_tokens: &[u32],
    tokenizer: &T,
    eot_token: Option<u32>,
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
        if Some(next_token) == eot_token || generated.len() == max_tokens {
            break;
        }
        let next_tensor = Tensor::new(next_token, &device)?.reshape((1, 1))?;
        logits = model.forward(&next_tensor, seq_pos, true)?.i((0, 0))?;
    }
    Ok(generated)
}

/// Provided wrapper (do not modify): autoregressive generation matching `hw6.py`'s signature.
///
/// When `verbose` is `true`, streams decoded tokens directly to stdout.
pub fn generate<M: CausalLM, T: Tokenizer>(
    model: &mut M,
    prompt_tokens: &[u32],
    tokenizer: &T,
    eot_token: Option<u32>,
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
            eot_token,
            temp,
            max_tokens,
            Some(&mut stdout),
        )
    } else {
        generate_with_writer(
            model,
            prompt_tokens,
            tokenizer,
            eot_token,
            temp,
            max_tokens,
            None,
        )
    }
}
