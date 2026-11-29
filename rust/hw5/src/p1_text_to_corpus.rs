//! Problem 1: Splitting a document into a unique-word corpus with counts.

use std::collections::{hash_map::Entry, HashMap};

use crate::split_keep_whitespace;

/// Convert raw text into a deduplicated whitespace-delimited corpus and occurrence counts.
///
/// Each unique whitespace-prefixed word (as produced by [`split_keep_whitespace`], the Rust
/// counterpart to Python's `re.split(r'(?=\s)', text)`) is represented as a `Vec<String>` of
/// single-character tokens, paired with the number of times that word occurs in `text`.
///
/// # Requirements
/// - Preserve **first-appearance order** for unique words (matching Python's `Counter`).
/// - Omit empty segments (e.g. a leading space `" test"` produces `[" ", "t", "e", "s", "t"]`,
///   not an empty word before it).
///
/// # Inputs
/// - `text`: raw input document
///
/// # Output
/// `(corpus, counts)` where `corpus[i]` is the `i`-th unique word as single-character tokens
/// and `counts[i]` is its occurrence count.
pub fn text_to_corpus(text: &str) -> (Vec<Vec<String>>, Vec<usize>) {
    let words = split_keep_whitespace(text);
    let mut indices = HashMap::new();
    let mut unique_words = Vec::new();
    let mut counts = Vec::new();
    for word in words {
        match indices.entry(word) {
            Entry::Occupied(occ) => {
                let idx = occ.get();
                counts[*idx] += 1;
            }
            Entry::Vacant(vac) => {
                let idx = unique_words.len();
                unique_words.push(word);
                counts.push(1);
                vac.insert(idx);
            }
        }
    }
    let out = unique_words
        .into_iter()
        .map(|unique_word| unique_word.chars().map(String::from).collect())
        .collect();
    (out, counts)
    // END YOUR CODE
}
