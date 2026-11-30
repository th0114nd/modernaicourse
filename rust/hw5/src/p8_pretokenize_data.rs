//! Problem 8: Chunked pretokenization of a text file to a binary `u16` token file.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use candle_core::Result;

use crate::{read_char_chunk, Tokenizer};

/// Tokenize a text file in chunks of `chunk_size` characters and write the resulting token IDs
/// as packed little-endian `u16` integers to `out_filename`.
///
/// # Algorithm
/// 1. Open `in_filename` wrapped in a [`BufReader`] and create/truncate `out_filename`
///    wrapped in a [`BufWriter`].
/// 2. Loop up to `max_chunks` times (or until EOF if `max_chunks` is `None`):
///    - Read up to `chunk_size` characters using [`read_char_chunk`].
///    - Stop if the returned chunk is empty (EOF).
///    - Encode the chunk via `tokenizer.encode(&chunk)`.
///    - Write each token ID as 2 little-endian bytes (`(tok as u16).to_le_bytes()`) to the output file.
/// 3. Flush the output writer.
///
/// # Inputs
/// - `tokenizer`: tokenizer implementing [`Tokenizer`]
/// - `in_filename`: input `.txt` file path
/// - `out_filename`: output binary `.bin` file path (packed little-endian `u16`)
/// - `chunk_size`: maximum number of Unicode characters read per chunk (e.g. `1 << 20`)
/// - `max_chunks`: optional cap on the number of chunks to process
pub fn pretokenize_data<T, P1, P2>(
    tokenizer: &T,
    in_filename: P1,
    out_filename: P2,
    chunk_size: usize,
    max_chunks: Option<usize>,
) -> Result<()>
where
    T: Tokenizer,
    P1: AsRef<Path>,
    P2: AsRef<Path>,
{
    let in_file = File::open(in_filename)?;
    let mut in_reader = BufReader::with_capacity(1 << 20, in_file);
    let out_file = File::create(out_filename)?;
    let mut out_writer = BufWriter::with_capacity(1 << 20, out_file);

    for _ in 0..max_chunks.unwrap_or(usize::MAX) {
        let chunk = read_char_chunk(&mut in_reader, chunk_size)?;
        if chunk.is_empty() {
            break;
        }
        let encoded = tokenizer.encode(&chunk);
        for token in encoded {
            let token: u16 = token.try_into()?;
            out_writer.write_all(&token.to_le_bytes())?;
        }
    }
    out_writer.flush()?;
    Ok(())
}
