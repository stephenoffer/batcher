//! Skip the row groups a runtime join filter's key range cannot reach.
//!
//! A runtime join filter ([`bc_interp::ScanKeyFilter`]) reaches the scan with the build side's
//! keys, and the keyed read tests them while decoding. That still decodes the key column of every
//! row group. On a table clustered by the key, most row groups hold no key inside the build side's
//! `[min, max]`, and their footers say so: TPC-DS `inventory` is written week by week, so a year's
//! dates touch about a fifth of its row groups, and q39 decoded all 11.7M rows at sf1 to keep
//! 2.3M. DuckDB's dynamic join filters skip those row groups, and so does this.
//!
//! Skipping a unit is the keyed read's own law applied a row group at a time: a filter is placed
//! only where dropping a probe row its build side cannot match is invisible in the result
//! (`Inner`/`Semi`), and a row outside the build keys' range cannot match. The decision is made
//! by `bc_io`'s footer pruner over a range predicate, so a row group with no statistics for the
//! column, or a column the footer does not name, is read as before.

/// Whether each of `units` may hold a key inside every filter's range, in unit order; `None`
/// when nothing can be decided, and every unit is read.
pub(super) fn units_in_range(
    uris: &[String],
    units: &[(usize, usize)],
    keys: &[bc_interp::ScanKeyFilter],
) -> Option<Vec<bool>> {
    let predicate = keys
        .iter()
        .map(|(column, filter)| {
            let (lo, hi) = filter.bounds();
            serde_json::json!({
                "node": "and",
                "left": {"node": "cmp", "col": column, "op": "ge", "lit": lo},
                "right": {"node": "cmp", "col": column, "op": "le", "lit": hi},
            })
        })
        .reduce(|left, right| serde_json::json!({"node": "and", "left": left, "right": right}))?;
    let kept = bc_io::parquet_row_groups_surviving(uris, Some(&predicate.to_string())).ok()?;
    let kept: std::collections::HashSet<(usize, usize)> =
        kept.into_iter().map(|(file, rg, _)| (file, rg)).collect();
    Some(units.iter().map(|unit| kept.contains(unit)).collect())
}
