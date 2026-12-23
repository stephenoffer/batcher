//! Every `to_ir()` shape Python pins in `tests/unit/data/ir_snapshot_golden.json` decodes here.
//!
//! The JSON IR is one contract with two halves (`CLAUDE.md` invariant #8). The Python half is
//! pinned byte for byte by `tests/unit/test_ir_snapshot.py`, which also fails when an IR node
//! type has no representative in the file. This is the Rust half: every shape in that file
//! must deserialize as what it is. A Python node with no Rust variant, a field whose type
//! changed on either side, or a tag that drifted fails here as a named entry, in the
//! `just test-rust` step that the release's full gate runs before anything is published,
//! instead of as a serde error inside a user's query. The unit tests beside the enums decode
//! a handful of these shapes by hand; this decodes all of them.
//!
//! The two controls show the decode can fail: a shape whose tag is replaced, and a shape whose
//! numeric field becomes a string, must each be rejected.

use std::path::Path;

use bc_expr::Expr;
use bc_ir::AggregateItem;
use serde_json::{Map, Value};

fn golden() -> Map<String, Value> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/unit/data/ir_snapshot_golden.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    serde_json::from_str(&text).expect("the golden file is one JSON object")
}

/// Aggregate specifications are named `agg_*` and carry their function as `func`; every other
/// entry is a scalar expression tagged by `e`.
fn tag_field(name: &str) -> &'static str {
    if name.starts_with("agg_") {
        "func"
    } else {
        "e"
    }
}

/// Why `shape` does not decode as the type its name says it is, or `None` when it does.
fn rejection(name: &str, shape: &Value) -> Option<String> {
    let decoded = if tag_field(name) == "func" {
        serde_json::from_value::<AggregateItem>(shape.clone()).map(drop)
    } else {
        serde_json::from_value::<Expr>(shape.clone()).map(drop)
    };
    decoded.err().map(|e| format!("{name}: {e}"))
}

#[test]
fn every_python_shape_in_the_golden_file_decodes() {
    let golden = golden();
    assert!(
        golden.len() >= 100,
        "the golden file holds the whole vocabulary, found {} entries",
        golden.len()
    );
    let rejected: Vec<String> = golden.iter().filter_map(|(n, s)| rejection(n, s)).collect();
    assert!(
        rejected.is_empty(),
        "Python emits {} shape(s) Rust cannot decode:\n{}",
        rejected.len(),
        rejected.join("\n")
    );
}

#[test]
fn a_shape_with_an_unknown_tag_is_rejected() {
    for (name, shape) in golden() {
        let mut changed = shape.clone();
        changed[tag_field(&name)] = Value::from("__not_a_tag__");
        assert!(
            rejection(&name, &changed).is_some(),
            "{name} decoded under an unknown tag"
        );
    }
}

#[test]
fn a_numeric_field_that_becomes_a_string_is_rejected() {
    let mut checked = 0;
    for (name, shape) in golden() {
        let Value::Object(fields) = &shape else {
            continue;
        };
        for (field, value) in fields {
            if !value.is_number() {
                continue;
            }
            let mut changed = shape.clone();
            changed[field.as_str()] = Value::from(value.to_string());
            assert!(
                rejection(&name, &changed).is_some(),
                "{name}.{field} decoded from a string where Python emits a number"
            );
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "no numeric field to change, so the control proves nothing"
    );
}
