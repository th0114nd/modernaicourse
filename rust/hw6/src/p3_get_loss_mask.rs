//! Problem 3: Building the assistant-response loss mask for chat SFT and DPO.

#[allow(unused_imports)]
use crate::chat::{Tokenizer, ASSISTANT_CLOSE, ASSISTANT_OPEN};

/// Build a boolean mask selecting only the assistant-response tokens for training.
///
/// Specifically, `mask[i]` is `true` **only** for tokens that occur strictly *after*
/// an `<ASSISTANT>` token up through (and **including**) the matching `</ASSISTANT>` token.
///
/// # Inputs
/// - `tokens`: tokenized chat conversation (`&[u32]`)
/// - `tokenizer`: tokenizer providing `tokenizer.special_token("<ASSISTANT>")` and
///   `tokenizer.special_token("</ASSISTANT>")`
///
/// # Output
/// `Vec<bool>` of the same length as `tokens`.
///
/// # Example
/// Given `[7, <ASSISTANT>, 1, 2, </ASSISTANT>, 8]`:
/// returns `[false, false, true, true, true, false]`.
pub fn get_loss_mask<T: Tokenizer>(tokens: &[u32], tokenizer: &T) -> Vec<bool> {
    let start = tokenizer
        .special_token("<ASSISTANT>")
        .expect("<ASSISTANT> must be special");
    let end = tokenizer
        .special_token("</ASSISTANT>")
        .expect("</ASSISTANT> must be special");
    let mut out = Vec::with_capacity(tokens.len());
    let mut state = 0;
    for &token in tokens {
        out.push(state >= 1);
        if token == start {
            state += 1;
        } else if token == end {
            state -= 1;
        }
    }
    out
}
