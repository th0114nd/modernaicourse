//! Problem 5a: Encoding text with a trained BPE tokenizer.

use std::collections::HashMap;

use crate::{merge_pair, split_keep_whitespace};

/// Encode `text` into a flat sequence of token IDs using learned BPE `merges` and `tokens`.
///
/// # Algorithm
/// 1. Split `text` with [`split_keep_whitespace`] (preserving duplicates and original order)
///    and convert each word to a `Vec<String>` of single-character tokens.
/// 2. For each `(left, right)` in `merges` (in order), call [`merge_pair`] on the corpus.
/// 3. Flatten all tokens across all words and map each token string through `tokens`.
///
/// # Inputs
/// - `text`: input string to encode
/// - `merges`: ordered list of learned merge pairs
/// - `tokens`: mapping from token string to token ID
///
/// # Output
/// Flat `Vec<usize>` of encoded token IDs.
pub fn bpe_encode(
    text: &str,
    merges: &[(String, String)],
    tokens: &HashMap<String, usize>,
) -> Vec<usize> {
    // BEGIN YOUR CODE
    // 1. split
    let mut corpus: Vec<Vec<String>> = split_keep_whitespace(text)
        .into_iter()
        .map(|word| word.chars().map(String::from).collect())
        .collect();
    // 2. merge
    for (left, right) in merges {
        merge_pair(&mut corpus, (left, right));
    }
    // 3. flatten
    corpus
        .into_iter()
        .flatten()
        .map(|tok| tokens[&tok])
        .collect()
    // END YOUR CODE
}
