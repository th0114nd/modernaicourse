//! Problem 9: Disk-backed sequential token `DataLoader`.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use candle_core::{bail, Device, Result, Tensor};

/// Sequential token data loader backed by a packed little-endian `u16` binary file.
///
/// Instead of loading the entire tokenized dataset into RAM, each step seeks to byte offset
/// `batch_idx * seq_len * batch_size * 2`, reads `(seq_len + 1) * batch_size` 16-bit tokens,
/// reshapes to `[batch_size, seq_len + 1]` (`DType::U32` on `device`), and yields:
/// - `x`: columns `0 .. seq_len` (`[batch_size, seq_len]`)
/// - `y`: columns `1 .. seq_len + 1` (`[batch_size, seq_len]`)
///
/// Iterating over `&loader` (via `loader.iter()` or `for batch in &loader`) always starts
/// fresh at batch `0`.
#[derive(Debug, Clone)]
pub struct DataLoader {
    filename: PathBuf,
    seq_len: usize,
    batch_size: usize,
    device: Device,
    num_batches: usize,
}

/// Iterator over `(x, y)` token minibatches yielded by [`DataLoader::iter`].
#[derive(Debug)]
pub struct DataLoaderIter<'a> {
    loader: &'a DataLoader,
    current_batch: usize,
    file: Option<File>,
}

impl DataLoader {
    /// Initialize a disk-backed `DataLoader` for a packed little-endian `u16` token file.
    ///
    /// # Requirements
    /// - Return an error if `seq_len == 0` or `batch_size == 0`, or if `filename` cannot be stat'd.
    /// - Compute `num_batches`: batch `b` starts at byte offset `b * seq_len * batch_size * 2`
    ///   and requires `(seq_len + 1) * batch_size * 2` bytes, so `num_batches` is the number of
    ///   batches `b >= 0` for which `b * seq_len * batch_size * 2 + (seq_len + 1) * batch_size * 2 <= file_size`.
    pub fn new<P: AsRef<Path>>(
        filename: P,
        seq_len: usize,
        batch_size: usize,
        device: Device,
    ) -> Result<Self> {
        if seq_len == 0 || batch_size == 0 {
            bail!("bad input");
        }
        let filesize = fs::metadata(&filename)?.len() as usize;
        let num_batches = if filesize < (seq_len + 1) * batch_size * 2 {
            0
        } else {
            1 + filesize
                .checked_sub((seq_len + 1) * batch_size * 2)
                .unwrap_or(usize::MAX)
                / (seq_len * batch_size * 2)
        };
        Ok(Self {
            filename: filename.as_ref().into(),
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
    pub fn iter(&self) -> DataLoaderIter<'_> {
        DataLoaderIter {
            loader: self,
            current_batch: 0,
            file: None,
        }
    }
}

impl<'a> Iterator for DataLoaderIter<'a> {
    type Item = Result<(Tensor, Tensor)>;

    /// Seek to the current batch, read `(seq_len + 1) * batch_size` `u16` tokens,
    /// and return `(x, y)` of shape `[batch_size, seq_len]` (`DType::U32`).
    fn next(&mut self) -> Option<Self::Item> {
        if self.current_batch == self.loader.num_batches {
            return None;
        }
        Some((|| {
            let seq_len = self.loader.seq_len;
            let batch_size = self.loader.batch_size;
            let window_bytes = (seq_len + 1) * batch_size * 2;
            let stride_bytes = seq_len * batch_size * 2;
            let file = match self.file.as_mut() {
                Some(f) => f,
                None => {
                    let f = File::open(&self.loader.filename)?;
                    self.file.insert(f)
                }
            };
            file.seek(SeekFrom::Start((self.current_batch * stride_bytes) as u64))?;
            let mut buf = vec![0u8; window_bytes];
            file.read_exact(&mut buf)?;
            let tokens: Vec<_> = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[b0, b1]| u16::from_le_bytes([*b0, *b1]) as u32)
                .collect();
            let xy = Tensor::from_vec(tokens, (batch_size, seq_len + 1), &self.loader.device)?;
            self.current_batch += 1;
            Ok((
                xy.narrow(1, 0, seq_len)?.contiguous()?,
                xy.narrow(1, 1, seq_len)?.contiguous()?,
            ))
        })())
    }
}

/// Provided `IntoIterator` impl (do not modify): enables `for batch in &loader`.
impl<'a> IntoIterator for &'a DataLoader {
    type Item = Result<(Tensor, Tensor)>;
    type IntoIter = DataLoaderIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
