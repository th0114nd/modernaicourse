//! Problem 3: Merging an adjacent token pair in place across the corpus.

use std::mem;
/// Merge every non-overlapping left-to-right occurrence of `pair` in `corpus` in place.
///
/// For example, merging `(" ", "t")` in `[[" ", "t", "e", "s", "t"]]` mutates it into
/// `[[" t", "e", "s", "t"]]`.
///
/// # Inputs
/// - `corpus`: mutable slice of tokenized words to modify in place
/// - `pair`: `(left, right)` adjacent token pair to replace with `format!("{left}{right}")`
pub fn merge_pair(corpus: &mut [Vec<String>], pair: (&str, &str)) {
    // BEGIN YOUR CODE
    for word in corpus {
        let mut read_index = 0;
        let mut write_index = 0;
        let word_len = word.len();
        // invariant: write_index <= read_index
        while read_index < word_len {
            let found = word
                .get(read_index..=read_index + 1)
                .is_some_and(|ts| ts == [pair.0, pair.1]);
            word.swap(write_index, read_index);
            read_index += 1;
            if found {
                read_index += 1;
                word[write_index].push_str(pair.1);
            }
            write_index += 1;
        }
        word.truncate(write_index);
    }
}
