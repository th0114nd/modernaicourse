//! Problem 4: Chat minibatch `DataLoaderChat` yielding `(x, y, mask)` tensors.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use candle_core::{bail, Device, Error, Result, Tensor};

use crate::chat::Tokenizer;
use crate::get_loss_mask;

/// Chat data loader backed by a pretokenized JSON file (`Vec<Vec<u32>>`).
///
/// Each row in a minibatch contains a **single** conversation:
/// - `x`: `[batch_size, seq_len]` (`DType::U32`) — tokens `chat[0..seq_len]`, zero-padded with `0`
/// - `y`: `[batch_size, seq_len]` (`DType::U32`) — next-token targets `chat[1..seq_len + 1]`,
///   zero-padded with `0`
/// - `mask`: `[batch_size, seq_len]` (`DType::U8`, `1` for `true`, `0` for `false`) —
///   assistant-response mask shifted to align with `y` (`get_loss_mask(chat)[1..seq_len + 1]`),
///   padded with `0` (`false`) so padding positions are ignored by the loss
///
/// Incomplete trailing batches (fewer than `batch_size` conversations) are dropped.
/// Iterating via `loader.iter()` or `for batch in &loader` always starts fresh at batch `0`.
#[derive(Debug, Clone)]
pub struct DataLoaderChat {
    chats: Vec<Vec<u32>>,
    masks: Vec<Vec<u8>>,
    seq_len: usize,
    batch_size: usize,
    device: Device,
    num_batches: usize,
}

/// Iterator over `(x, y, mask)` minibatches yielded by [`DataLoaderChat::iter`].
#[derive(Debug)]
pub struct DataLoaderChatIter<'a> {
    loader: &'a DataLoaderChat,
    current_batch: usize,
}

impl DataLoaderChat {
    /// Load a pretokenized JSON file (`Vec<Vec<u32>>`) and precompute assistant loss masks
    /// via [`get_loss_mask`].
    ///
    /// # Requirements
    /// - Return an error if `seq_len == 0` or `batch_size == 0`, or if `filename` cannot be parsed.
    pub fn new<P: AsRef<Path>, T: Tokenizer>(
        filename: P,
        seq_len: usize,
        batch_size: usize,
        tokenizer: &T,
        device: Device,
    ) -> Result<Self> {
        if seq_len == 0 || batch_size == 0 {
            bail!("DataLoaderChat::new");
        }
        let f = File::open(filename)?;
        let r = BufReader::new(f);
        let mut chats: Vec<Vec<u32>> = serde_json::from_reader(r).map_err(Error::msg)?;
        // Both masks and chats are [num_chats x seq_len+1] even though its not strictly necessary
        // for mask, so that masking and tensor construction is consistent
        let masks: Vec<Vec<u8>> = chats
            .iter()
            // calculate mask before padding chats for safety r.e. terminating
            // a mask while inside ASSISTANT tags
            .map(|chat| get_loss_mask(chat, tokenizer))
            .map(|mut mask| {
                mask.resize(seq_len + 1, false);
                mask.into_iter().map(|b| b as u8).collect()
            })
            .collect();
        for chat in chats.iter_mut() {
            chat.resize(seq_len + 1, 0);
        }

        let num_batches = chats.len() / batch_size;
        Ok(Self {
            chats,
            masks,
            seq_len,
            batch_size,
            device,
            num_batches,
        })
    }

    /// Number of complete minibatches in this dataset.
    pub fn len(&self) -> usize {
        self.num_batches
    }

    /// Returns `true` if the dataset contains zero complete minibatches.
    pub fn is_empty(&self) -> bool {
        self.num_batches == 0
    }

    /// Create a fresh iterator starting at batch `0`.
    pub fn iter(&self) -> DataLoaderChatIter<'_> {
        DataLoaderChatIter {
            loader: self,
            current_batch: 0,
        }
    }
    fn get_batch(&self, current_batch: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let shape = (self.batch_size, self.seq_len);
        let size = shape.0 * shape.1;
        let row_start = current_batch * self.batch_size;
        let row_end = row_start + self.batch_size;
        let device = &self.device;

        let mut x_vec = Vec::with_capacity(size);
        let mut y_vec = Vec::with_capacity(size);
        let chat_rows = &self.chats[row_start..row_end];
        for chat in chat_rows {
            x_vec.extend_from_slice(&chat[0..self.seq_len]);
            y_vec.extend_from_slice(&chat[1..self.seq_len + 1]);
        }
        let x = Tensor::from_vec(x_vec, shape, device)?;
        let y = Tensor::from_vec(y_vec, shape, device)?;

        let mut mask_vec = Vec::with_capacity(size);
        let mask_rows = &self.masks[row_start..row_end];
        for mask in mask_rows {
            mask_vec.extend_from_slice(&mask[1..self.seq_len + 1]);
        }
        let masks = Tensor::from_vec(mask_vec, shape, device)?;
        Ok((x, y, masks))
    }
}

impl<'a> Iterator for DataLoaderChatIter<'a> {
    type Item = Result<(Tensor, Tensor, Tensor)>;

    /// Build and return the next `(x, y, mask)` minibatch of shape `[batch_size, seq_len]`.
    fn next(&mut self) -> Option<Self::Item> {
        if self.current_batch >= self.loader.num_batches {
            return None;
        }
        let batch = self.loader.get_batch(self.current_batch);
        self.current_batch += 1;
        Some(batch)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.loader.num_batches - self.current_batch;
        (rem, Some(rem))
    }
}

impl<'a> ExactSizeIterator for DataLoaderChatIter<'a> {}

/// Provided `IntoIterator` impl (do not modify): enables `for batch in &loader`.
impl<'a> IntoIterator for &'a DataLoaderChat {
    type Item = Result<(Tensor, Tensor, Tensor)>;
    type IntoIter = DataLoaderChatIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
