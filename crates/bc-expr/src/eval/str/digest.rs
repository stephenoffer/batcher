//! Lowercase-hex digests, written straight into one values buffer.
//!
//! `md5`, `sha1` and `sha256` answer a fixed number of hex characters per row, so the output's
//! size is known before the first row is hashed. Each row used to build a `String` one character
//! at a time and then be copied into the array: a heap allocation, a free and a copy per row on
//! top of the hash itself. Profiled on Anyscale, `count(DISTINCT md5(l_comment))` over 6M rows
//! had 10% of its samples in that formatting (`hex_lower`, `map_str`) and another 14% in
//! `memmove`, against 23% in MD5's compression function.

use arrow::array::{Array, StringArray};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};

use crate::{ExprError, StrFunc};

const HEX: &[u8; 16] = b"0123456789abcdef";

/// The lowercase-hex `digest` of every non-null value of `s`; null stays null.
///
/// The same string `hex_lower(digest(v))` builds per row, so the array is identical to
/// collecting those. An output past Arrow's 32-bit offsets is refused, naming `func`.
pub(super) fn hex_digests<D: AsRef<[u8]>>(
    s: &StringArray,
    func: StrFunc,
    digest: impl Fn(&[u8]) -> D,
) -> Result<StringArray, ExprError> {
    let mut offsets: Vec<i32> = Vec::with_capacity(s.len() + 1);
    offsets.push(0);
    let mut values: Vec<u8> = Vec::new();
    for i in 0..s.len() {
        if s.is_valid(i) {
            let d = digest(s.value(i).as_bytes());
            let d = d.as_ref();
            if values.is_empty() {
                values.reserve((s.len() - s.null_count()) * 2 * d.len());
            }
            for &b in d {
                values.push(HEX[usize::from(b >> 4)]);
                values.push(HEX[usize::from(b & 0x0f)]);
            }
        }
        let end = i32::try_from(values.len()).map_err(|_| ExprError::InvalidArgument {
            func: format!("{func:?}"),
            reason: "result exceeds the maximum string length of 2147483647 bytes".into(),
        })?;
        offsets.push(end);
    }
    Ok(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        values.into(),
        s.nulls().cloned(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::str::hex_lower;

    /// Values with a null, an empty string, multi-byte UTF-8 and a long value; sliced so the
    /// array's offsets and validity do not start at zero.
    fn sample() -> StringArray {
        let long = "x".repeat(1_000);
        let all = StringArray::from(vec![
            Some("skip"),
            Some(""),
            None,
            Some("abc"),
            Some("héllo wörld ✓"),
            Some(long.as_str()),
            None,
        ]);
        all.slice(1, 6)
    }

    /// Every digest the arms use matches the per-row `hex_lower` formatting it replaces.
    #[test]
    fn matches_formatting_each_row() {
        use md5::Digest;
        let s = sample();
        let per_row = |f: &dyn Fn(&[u8]) -> Vec<u8>| -> StringArray {
            s.iter()
                .map(|o| o.map(|v| hex_lower(&f(v.as_bytes()))))
                .collect()
        };
        let md5 = |v: &[u8]| md5::Md5::digest(v).to_vec();
        let sha1 = |v: &[u8]| sha1::Sha1::digest(v).to_vec();
        let sha256 = |v: &[u8]| sha2::Sha256::digest(v).to_vec();
        for (f, func) in [
            (&md5 as &dyn Fn(&[u8]) -> Vec<u8>, StrFunc::Md5),
            (&sha1, StrFunc::Sha1),
            (&sha256, StrFunc::Sha256),
        ] {
            let got = hex_digests(&s, func, f).unwrap();
            assert_eq!(got.to_data(), per_row(f).to_data(), "{func:?}");
        }
        let got = hex_digests(&s, StrFunc::Md5, md5).unwrap();
        assert_eq!(got.value(0), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(got.value(2), "900150983cd24fb0d6963f7d28e17f72");
        assert!(got.is_null(1) && got.is_null(5));
    }
}
