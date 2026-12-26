// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use crate::errors::{ParquetError, Result};

/// A buffer that supports padding with nulls
pub trait ValuesBuffer {
    /// Create a new buffer with capacity for at least `capacity` logical values
    fn with_capacity(capacity: usize) -> Self;

    /// Reserve capacity for `additional` more logical values.
    ///
    /// Callers should use this once the level decoders have determined how
    /// many output slots are actually needed for the next read.
    fn reserve_exact(&mut self, additional: usize);

    /// If a column contains nulls, more level data may be read than value data, as null
    /// values are not encoded. Therefore, first the levels data is read, the null count
    /// determined, and then the corresponding number of values read to a [`ValuesBuffer`].
    ///
    /// It is then necessary to move this values data into positions that correspond to
    /// the non-null level positions. This is what this method does.
    ///
    /// It is provided with:
    ///
    /// - `read_offset` - the offset in [`ValuesBuffer`] to start null padding from
    /// - `values_read` - the number of values read
    /// - `levels_read` - the number of levels read
    /// - `valid_mask` - a packed mask of valid levels
    ///
    /// Returns an error if the inputs are inconsistent, for example because the
    /// decoded data was corrupt. This must not panic on such input.
    fn pad_nulls(
        &mut self,
        read_offset: usize,
        values_read: usize,
        levels_read: usize,
        valid_mask: &[u8],
    ) -> Result<()>;
}

impl<T: Copy + Default> ValuesBuffer for Vec<T> {
    fn with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    fn reserve_exact(&mut self, additional: usize) {
        Vec::reserve_exact(self, additional)
    }

    fn pad_nulls(
        &mut self,
        read_offset: usize,
        values_read: usize,
        levels_read: usize,
        valid_mask: &[u8],
    ) -> Result<()> {
        let total = read_offset + levels_read;
        if values_read > levels_read || valid_mask.len().saturating_mul(8) < total {
            return Err(general_err!(
                "pad_nulls: {values_read} values for {levels_read} levels at {read_offset}, \
                 with a {} byte mask",
                valid_mask.len()
            ));
        }
        self.resize(total, T::default());
        spread(self, read_offset, read_offset + values_read, total, valid_mask)
    }
}

/// `RANK[m][j]`: how many rows below row `j` byte `m` marks valid, which for a valid row `j` is
/// its index among the byte's packed values. A row the byte marks null gets the last valid
/// row's index (or 0), so every lookup stays among the byte's own values and the loads in
/// [`spread`] need no branch on validity.
static RANK: [[u8; 8]; 256] = rank_table();

const fn rank_table() -> [[u8; 8]; 256] {
    let mut table = [[0u8; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let valid = (m as u8).count_ones() as u8;
        let (mut j, mut below) = (0, 0u8);
        while j < 8 {
            table[m][j] = if below < valid { below } else { valid.saturating_sub(1) };
            below += ((m >> j) & 1) as u8;
            j += 1;
        }
        m += 1;
    }
    table
}

/// Move the packed values `buf[start..packed_end]` out to the positions `valid_mask` marks
/// valid in `buf[start..total]`, writing `T::default()` to the positions it marks null.
///
/// Patched: upstream walks the set bits backwards through an iterator chain and moves one
/// value per valid row, which on TPC-DS's nullable fact columns took 10.9% of q62's CPU and
/// 18.3% of q90's at sf10. This walks backwards a validity byte at a time: for each byte, the
/// eight rows' sources come from [`RANK`], all eight are loaded before any is stored (the packed
/// values can overlap the rows they move to), and null rows take the default by a select
/// rather than a branch. The unaligned rows at either end go one at a time. Positions below
/// the point where the packed values already sit where they belong are left alone, as
/// upstream leaves them; a null position above it holds `T::default()` instead of whatever
/// value upstream happened to leave there, which no reader may look at.
fn spread<T: Copy + Default>(
    buf: &mut [T],
    start: usize,
    packed_end: usize,
    total: usize,
    valid_mask: &[u8],
) -> Result<()> {
    // Rows `pos..total` are final; the packed values still to move are `start..src`. Once
    // `src == pos` every row below is already in place.
    let (mut src, mut pos) = (packed_end, total);
    while src < pos && pos % 8 != 0 {
        one_row(buf, start, &mut src, &mut pos, valid_mask)?;
    }
    while src < pos && pos >= start + 8 {
        let row = pos - 8;
        let byte = valid_mask[row / 8];
        let count = byte.count_ones() as usize;
        if src < start + count {
            return Err(inconsistent());
        }
        let base = src - count;
        let rank = &RANK[byte as usize];
        let mut rows = [T::default(); 8];
        for (j, slot) in rows.iter_mut().enumerate() {
            let value = buf[base + rank[j] as usize];
            if (byte >> j) & 1 == 1 {
                *slot = value;
            }
        }
        buf[row..pos].copy_from_slice(&rows);
        src = base;
        pos = row;
    }
    while src < pos {
        one_row(buf, start, &mut src, &mut pos, valid_mask)?;
    }
    // More packed values than valid rows: the loops stop with values left over.
    if src != pos {
        return Err(inconsistent());
    }
    Ok(())
}

/// One row of [`spread`]: row `pos - 1` takes the next packed value down if it is valid, and the
/// default if not.
fn one_row<T: Copy + Default>(
    buf: &mut [T],
    start: usize,
    src: &mut usize,
    pos: &mut usize,
    valid_mask: &[u8],
) -> Result<()> {
    *pos -= 1;
    if (valid_mask[*pos / 8] >> (*pos % 8)) & 1 == 1 {
        *src = src.checked_sub(1).filter(|s| *s >= start).ok_or_else(inconsistent)?;
        buf[*pos] = buf[*src];
    } else {
        buf[*pos] = T::default();
    }
    Ok(())
}

fn inconsistent() -> ParquetError {
    general_err!("pad_nulls: the valid mask does not match the values read")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's `pad_nulls`, the oracle: every valid row the new one fills must match it.
    fn reference(buf: &mut Vec<i64>, read_offset: usize, values: usize, levels: usize, mask: &[u8]) {
        buf.resize(read_offset + levels, 0);
        let set: Vec<usize> = (0..mask.len() * 8)
            .filter(|&i| (mask[i / 8] >> (i % 8)) & 1 == 1)
            .collect();
        let range = read_offset..read_offset + values;
        for (value_pos, level_pos) in range.rev().zip(set.into_iter().rev()) {
            if level_pos <= value_pos {
                break;
            }
            buf[level_pos] = buf[value_pos];
        }
    }

    /// Random validity at several null rates, offsets that do and do not fall on a byte, and a
    /// prefix of earlier rows that must come through untouched: every valid row matches
    /// upstream's, and every null row holds the default. The first null row ends the run of
    /// rows already in place, so no null row is left with a stale value.
    #[test]
    fn pad_nulls_matches_upstream_on_valid_rows() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..4_000 {
            let read_offset = (next() % 70) as usize;
            let levels = (next() % 300) as usize;
            let total = read_offset + levels;
            let null_per_256 = [0u64, 13, 128, 256][case % 4];
            let mut mask = vec![0u8; total.div_ceil(8) + (next() % 2) as usize];
            for i in 0..total {
                if i < read_offset || next() % 256 >= null_per_256 {
                    mask[i / 8] |= 1 << (i % 8);
                }
            }
            let values = (read_offset..total).filter(|&i| (mask[i / 8] >> (i % 8)) & 1 == 1).count();
            let prefix: Vec<i64> = (0..read_offset as i64).map(|i| -1 - i).collect();
            let packed: Vec<i64> = (0..values as i64).map(|i| 1_000 + i).collect();
            let mut want = [prefix.clone(), packed.clone()].concat();
            let mut got = want.clone();
            reference(&mut want, read_offset, values, levels, &mask);
            got.pad_nulls(read_offset, values, levels, &mask).unwrap();
            assert_eq!(got.len(), total, "case {case}");
            assert_eq!(&got[..read_offset], &prefix[..], "case {case}: the prefix moved");
            for i in read_offset..total {
                if (mask[i / 8] >> (i % 8)) & 1 == 1 {
                    assert_eq!(got[i], want[i], "case {case}: valid row {i}");
                } else {
                    assert_eq!(got[i], 0, "case {case}: null row {i}");
                }
            }
        }
    }

    /// A mask too short for the rows, or with too few valid rows above the in-place point for
    /// the values left to place there, is an error and never a panic. One wrong only below that
    /// point is not noticed, as upstream's early stop does not notice it: the walk stops once
    /// the packed values already sit where they belong.
    #[test]
    fn pad_nulls_refuses_an_inconsistent_mask() {
        let mut buf: Vec<i64> = (0..10).collect();
        assert!(buf.clone().pad_nulls(0, 10, 16, &[0b0000_0001, 0]).is_err());
        assert!(buf.clone().pad_nulls(0, 10, 16, &[0xFF]).is_err());
        assert!(buf.pad_nulls(0, 12, 10, &[0xFF, 0xFF]).is_err());
        let mut below = vec![100i64, 101];
        assert!(below.pad_nulls(0, 2, 3, &[0b0000_0001]).is_ok());
        assert_eq!(below, [100, 101, 0]);
    }
}
