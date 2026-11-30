//! Problem 5b: Decoding token IDs with a trained BPE tokenizer.

use std::collections::HashMap;

/// Decode a sequence of BPE token IDs back into raw text.
///
/// # Inputs
/// - `seq`: slice of token IDs
/// - `tokens`: mapping from token string to token ID
///
/// # Output
/// Decoded string obtained by concatenating the token string for each ID in `seq`.
pub fn bpe_decode(seq: &[usize], tokens: &HashMap<String, usize>) -> String {
    let inverted: HashMap<usize, &str> = tokens.iter().map(|(k, v)| (*v, k.as_str())).collect();
    let mut out = String::with_capacity(3 * seq.len());
    for token in seq {
        out.push_str(inverted[token]);
    }
    out
}
