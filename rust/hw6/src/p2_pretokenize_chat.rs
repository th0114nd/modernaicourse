//! Problem 2: Pretokenizing a JSON chat dataset into a JSON list of token ID sequences.

use std::fs::File;
use std::io::prelude::*;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use candle_core::{Error, Result};

use crate::chat::{Message, Tokenizer};
use crate::convert_to_chat_format;

/// Convert a JSON chat dataset (`Vec<Vec<Message>>`) at `in_filename` into a JSON file
/// of token ID lists (`Vec<Vec<u32>>`) written to `out_filename`.
///
/// # Algorithm
/// 1. Deserialize `Vec<Vec<Message>>` from `in_filename` via `serde_json`.
/// 2. For each conversation `messages`, format it with [`convert_to_chat_format`] and
///    encode it with `tokenizer.encode(&text)` (which allows all special tokens,
///    matching `tokenizer.encode(text, allowed_special="all")` in `hw6.py`).
/// 3. Serialize the resulting `Vec<Vec<u32>>` as JSON to `out_filename`.
pub fn pretokenize_chat<T: Tokenizer, P1: AsRef<Path>, P2: AsRef<Path>>(
    tokenizer: &T,
    in_filename: P1,
    out_filename: P2,
) -> Result<()> {
    let in_file = File::open(in_filename)?;
    let r = BufReader::new(in_file);
    let out_file = File::create(out_filename)?;
    let mut w = BufWriter::new(out_file);

    let messages: Vec<Vec<Message>> = serde_json::from_reader(r).map_err(Error::msg)?;
    let tokenized: Vec<_> = messages
        .iter()
        .map(|m| convert_to_chat_format(m))
        .map(|chat| tokenizer.encode(&chat))
        .collect();

    serde_json::to_writer(&mut w, &tokenized).map_err(Error::msg)?;
    w.flush()?;
    Ok(())
}
