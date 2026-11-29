//! Problem 2: Finding the most common adjacent token pair.

use std::cmp::Reverse;
use std::collections::HashMap;

/// Find the most frequent adjacent token pair in a weighted corpus.
///
/// Each occurrence of an adjacent pair `(word[j], word[j + 1])` inside `corpus[i]`
/// contributes `counts[i]` to that pair's total frequency.
///
/// # Tie-breaking
/// Break ties in favor of the pair that appears **first** when scanning `corpus` from left
/// to right (matching Python's `Counter.most_common(1)` insertion-order tie-breaking).
///
/// # Inputs
/// - `corpus`: slice of unique words, each represented as a `Vec<String>` of tokens
/// - `counts`: slice of occurrence counts aligned with `corpus`
///
/// # Output
/// `(left, right)` — the highest-frequency adjacent token pair.
pub fn most_common_pair(corpus: &[Vec<String>], counts: &[usize]) -> (String, String) {
    // BEGIN YOUR CODE
    assert_eq!(corpus.len(), counts.len());
    let mut twogram_counts: HashMap<(&str, &str), (usize, Reverse<usize>)> = HashMap::new();
    for (word, &count) in corpus.iter().zip(counts) {
        for [tok1, tok2] in word.array_windows() {
            let key = (tok1.as_str(), tok2.as_str());
            let idx = twogram_counts.len();
            twogram_counts.entry(key).or_insert((0, Reverse(idx))).0 += count;
        }
    }

    let (key, _) = twogram_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .expect("non empty");
    (key.0.to_string(), key.1.to_string())
    // END YOUR CODE
}
