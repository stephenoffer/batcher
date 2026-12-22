//! `CASE`: the first branch whose condition holds supplies the row's value.
//!
//! See the [module docs](super) for why the branches are evaluated selectively and what
//! that changes about errors.

use arrow::array::{Array, ArrayRef, BooleanArray, RecordBatch};
use arrow::buffer::BooleanBuffer;
use arrow::compute::kernels::zip::zip;
use arrow::compute::nullif;
use arrow::datatypes::DataType;

use super::eval_over;
use crate::eval::coerce::{as_bool, coerce_numeric};
use crate::subset::truthy;
use crate::{CaseBranch, Expr, ExprError};

/// Evaluate a `CASE` expression, computing each branch only over the rows it selects.
pub(crate) fn eval_case(
    branches: &[CaseBranch],
    otherwise: &Expr,
    batch: &RecordBatch,
) -> Result<ArrayRef, ExprError> {
    if let Some((value, fallback)) = coalesce_shape(branches, otherwise) {
        return super::coalesce::coalesce_of(&[value, fallback], batch);
    }
    let n = batch.num_rows();

    // Pass one: the conditions, folded into **disjoint** selections. `unclaimed` is the
    // rows no earlier branch has taken, so intersecting it with each condition is what
    // turns "first matching WHEN wins" into a partition of the rows — and the partition
    // is what makes pass two's combination order-independent.
    //
    // Every mask here is null-free (`truthy` folds a null condition into false, which is
    // the SQL rule: a `WHEN` that evaluates to NULL is not taken). That is why the fold
    // runs on the bit buffers directly rather than through the boolean kernels: with no
    // validity to reconcile there is nothing for them to do, and `unclaimed ^ selection`
    // removes exactly the newly claimed rows because a selection is always a subset of
    // what was unclaimed.
    let mut selections: Vec<BooleanArray> = Vec::with_capacity(branches.len());
    let mut unclaimed = BooleanBuffer::new_set(n);
    for branch in branches {
        // The condition is itself evaluated only over the rows still unclaimed, on the
        // same terms as a body: an expensive `WHEN` in a ladder — several `LIKE`s, a
        // regex per arm — is exactly as wasteful over rows an earlier arm already took.
        // The first arm always sees the whole batch (nothing is claimed yet), so the
        // common single-condition `CASE` pays nothing for this.
        let still = BooleanArray::new(unclaimed.clone(), None);
        let evaluated = eval_over(&branch.when, batch, &still, n)?;
        let mask = truthy(as_bool(&evaluated, "case")?);
        let selection = mask.values() & &unclaimed;
        unclaimed = &unclaimed ^ &selection;
        selections.push(BooleanArray::new(selection, None));
    }

    if let Some(out) = masked_column(branches, otherwise, &selections, batch) {
        return Ok(out);
    }

    // Pass two, when every arm is a literal: build the column directly from the selections.
    // The general fold below is one full-length array per arm plus a `zip` each, which is
    // where a four-arm string `CASE` over six million rows spends its time. See `literal_case`.
    if let Some(out) = super::literal_case::eval_literal_case(branches, otherwise, &selections, n) {
        return Ok(out);
    }

    // Pass two: the bodies, each over its own rows. The `otherwise` arm takes whatever
    // no branch claimed.
    let mut acc = eval_over(otherwise, batch, &BooleanArray::new(unclaimed, None), n)?;
    for (branch, selection) in branches.iter().zip(&selections).rev() {
        let value = eval_over(&branch.then, batch, selection, n)?;
        // `zip` requires matching branch types; coerce Int64/Float64 (and decimal) to a
        // common numeric type the way COALESCE and the binary ops do, so a
        // `when(...).then(0).otherwise(x)` over a float column (or `clip`/`fill_nan`)
        // doesn't error on a mixed int/float literal.
        let (value, acc_c) = coerce_numeric(&value, &acc)?;
        acc = zip(selection, &value.as_ref(), &acc_c.as_ref())?;
    }
    Ok(acc)
}

/// `(e, o)` when this `CASE` is `CASE WHEN e IS NOT NULL THEN e ELSE o END` — which is
/// `COALESCE(e, o)`, and is what the SQL front end lowers `COALESCE` to.
///
/// Evaluated as written it computes `e` twice (once for the condition, once for the body over
/// the rows it selects), gathers and scatters for the body, and `zip`s the two arms; on
/// `SUM(COALESCE(NULLIF(l_discount, 0.00), 1.00))` that was over half the query. `COALESCE`
/// computes `e` once and evaluates `o` only over the rows where `e` is null — exactly the rows
/// `CASE` hands its `ELSE` — with the same numeric coercion between the two, so the answer, its
/// type and which rows can raise are all unchanged.
///
/// The two `e`s are matched on their derived `Debug` rendering, which is structural: equal
/// renderings are the same expression, and anything it fails to match keeps the general path.
/// The shape test runs first, so a `CASE` of any other form never formats anything.
fn coalesce_shape<'a>(
    branches: &'a [CaseBranch],
    otherwise: &'a Expr,
) -> Option<(&'a Expr, &'a Expr)> {
    let [CaseBranch {
        when: Expr::IsNotNull { input },
        then,
    }] = branches
    else {
        return None;
    };
    (format!("{input:?}") == format!("{then:?}")).then_some((input.as_ref(), otherwise))
}

/// `CASE WHEN p THEN c ELSE NULL END`, for a column `c`, without evaluating anything over a
/// subset: `c` itself, nulled wherever `p` did not select it.
///
/// It is what a `FILTER (WHERE p)` aggregate and every `pivot` cell lower to, and the general
/// path makes it a gather of `c`'s selected rows, a scatter back, and a `zip` with a full-length
/// null array. Pivoting `lineitem` on its seven ship modes spent 65% of its profile there. The
/// answer is `c`'s own values under `c`'s validity ANDed with the selection, which arrow's
/// `nullif` builds without copying a value.
///
/// Only a column `THEN` qualifies, and only an `ELSE` of `NULLIF(a, a)` over a column of `c`'s
/// type, the typed null both `otherwise(None)` and `pivot` lower to: reading a column cannot
/// raise, so no row whose error the general path would report is skipped, and the type is the
/// one the general path's `zip` would produce. Types whose arrays carry no validity buffer keep
/// the general path.
fn masked_column(
    branches: &[CaseBranch],
    otherwise: &Expr,
    selections: &[BooleanArray],
    batch: &RecordBatch,
) -> Option<ArrayRef> {
    let [CaseBranch {
        then: Expr::Col { name },
        ..
    }] = branches
    else {
        return None;
    };
    let column = batch.column_by_name(name)?;
    let null_else = match otherwise {
        Expr::NullIf { left, right } => match (left.as_ref(), right.as_ref()) {
            (Expr::Col { name: a }, Expr::Col { name: b }) if a == b => batch
                .column_by_name(a)
                .is_some_and(|c| c.data_type() == column.data_type()),
            _ => false,
        },
        _ => false,
    };
    if !null_else
        || matches!(
            column.data_type(),
            DataType::Null | DataType::Union(..) | DataType::RunEndEncoded(..)
        )
    {
        return None;
    }
    let rejected = BooleanArray::new(!selections[0].values(), None);
    nullif(column.as_ref(), &rejected).ok()
}

#[cfg(test)]
mod tests {
    use arrow::array::{Array, Float64Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::{BinaryOp, Literal};

    fn col(name: &str) -> Expr {
        Expr::Col { name: name.into() }
    }

    fn lit_int(v: i64) -> Expr {
        Expr::Lit {
            value: Literal::Int(v),
        }
    }

    fn cmp(op: BinaryOp, name: &str, v: i64) -> Expr {
        Expr::Binary {
            op,
            left: Box::new(col(name)),
            right: Box::new(lit_int(v)),
        }
    }

    /// `i` = 1..=5 then null; `f` = 1.5, null, 3.5, 4.5, null, 6.5; `s` = non-numeric text.
    fn sample() -> RecordBatch {
        let i = Int64Array::from(vec![Some(1), Some(2), Some(3), Some(4), Some(5), None]);
        let f = Float64Array::from(vec![Some(1.5), None, Some(3.5), Some(4.5), None, Some(6.5)]);
        let s = StringArray::from(vec!["a", "b", "c", "d", "e", "f"]);
        let schema = Schema::new(vec![
            Field::new("i", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
            Field::new("s", DataType::Utf8, true),
        ]);
        RecordBatch::try_new(
            std::sync::Arc::new(schema),
            vec![
                std::sync::Arc::new(i),
                std::sync::Arc::new(f),
                std::sync::Arc::new(s),
            ],
        )
        .expect("sample batch")
    }

    fn floats(arr: &ArrayRef) -> Vec<Option<f64>> {
        let a = arr
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("float result");
        (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i)))
            .collect()
    }

    /// `CASE WHEN p THEN c ELSE NULLIF(c, c) END` answers through `masked_column`; it must give
    /// the general path's array and type. The general path is reached by casting `c` to its own
    /// type, which reads the same values and is not the shape. A null condition is not taken, and
    /// a sliced batch checks the selection lines up with an offset column.
    #[test]
    fn a_masked_column_case_matches_the_general_path() {
        use arrow::array::Date32Array;
        let n = 13usize;
        let k = StringArray::from_iter((0..n).map(|i| match i % 4 {
            0 => None,
            1 | 2 => Some("x"),
            _ => Some("y"),
        }));
        let v = Int64Array::from_iter((0..n).map(|i| (i % 5 != 0).then_some(i as i64 - 6)));
        let f = Float64Array::from_iter((0..n).map(|i| match i % 6 {
            0 => None,
            1 => Some(f64::NAN),
            2 => Some(-0.0),
            _ => Some(i as f64 / 3.0),
        }));
        let s = StringArray::from_iter((0..n).map(|i| (i % 3 != 0).then(|| format!("s{i}"))));
        let d = Date32Array::from_iter((0..n).map(|i| (i % 7 != 1).then_some(i as i32 * 400)));
        let schema = Schema::new(vec![
            Field::new("k", DataType::Utf8, true),
            Field::new("v", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("d", DataType::Date32, true),
        ]);
        let arc = |a: ArrayRef| a;
        let whole = RecordBatch::try_new(
            std::sync::Arc::new(schema),
            vec![
                arc(std::sync::Arc::new(k)),
                arc(std::sync::Arc::new(v)),
                arc(std::sync::Arc::new(f)),
                arc(std::sync::Arc::new(s)),
                arc(std::sync::Arc::new(d)),
            ],
        )
        .unwrap();
        let is_x = Expr::Binary {
            op: BinaryOp::Eq,
            left: Box::new(col("k")),
            right: Box::new(Expr::Lit {
                value: Literal::Str("x".into()),
            }),
        };
        let typed_null = |c: &str| Expr::NullIf {
            left: Box::new(col(c)),
            right: Box::new(col(c)),
        };
        let case = |then: Expr, otherwise: Expr| {
            (
                vec![CaseBranch {
                    when: is_x.clone(),
                    then,
                }],
                otherwise,
            )
        };
        for batch in [whole.clone(), whole.slice(3, 9)] {
            for (c, dtype) in [
                ("v", "int64"),
                ("f", "float64"),
                ("s", "utf8"),
                ("d", "date32"),
            ] {
                let (fast, otherwise) = case(col(c), typed_null(c));
                assert!(masked_column(&fast, &otherwise, &[select(&batch)], &batch).is_some());
                let got = eval_case(&fast, &otherwise, &batch).unwrap();
                let recast = Expr::Cast {
                    input: Box::new(col(c)),
                    dtype: dtype.into(),
                    try_cast: false,
                };
                let (general, otherwise) = case(recast, typed_null(c));
                let want = eval_case(&general, &otherwise, &batch).unwrap();
                assert_eq!(got.data_type(), want.data_type(), "{c}");
                assert_eq!(got.to_data(), want.to_data(), "{c}");
            }
            // An `ELSE` null of another type is coerced by the general path, so it is not taken.
            let (mixed, otherwise) = case(col("v"), typed_null("f"));
            assert!(masked_column(&mixed, &otherwise, &[select(&batch)], &batch).is_none());
            assert_eq!(
                eval_case(&mixed, &otherwise, &batch).unwrap().data_type(),
                &DataType::Float64
            );
        }
    }

    /// The selection `eval_case`'s first pass makes for `k = 'x'`, a null `k` not taken.
    fn select(batch: &RecordBatch) -> BooleanArray {
        let k = batch
            .column_by_name("k")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        BooleanArray::from_iter((0..k.len()).map(|i| Some(k.is_valid(i) && k.value(i) == "x")))
    }

    /// `CASE WHEN e IS NOT NULL THEN e ELSE o END` answers through `COALESCE(e, o)`; it must
    /// give the general path's array and type. The general path is reached by spelling the
    /// condition `NOT (e IS NULL)`, which means the same and is not the shape.
    #[test]
    fn a_coalesce_shaped_case_matches_the_general_path() {
        let batch = sample();
        let nullif_f = Expr::NullIf {
            left: Box::new(col("f")),
            right: Box::new(Expr::Lit {
                value: Literal::Float(3.5),
            }),
        };
        for (e, o) in [
            (
                nullif_f.clone(),
                Expr::Lit {
                    value: Literal::Float(-0.0),
                },
            ),
            (col("f"), col("i")),
            (
                col("i"),
                Expr::Lit {
                    value: Literal::Float(0.5),
                },
            ),
            (col("i"), lit_int(9)),
        ] {
            let shaped = [CaseBranch {
                when: Expr::IsNotNull {
                    input: Box::new(e.clone()),
                },
                then: e.clone(),
            }];
            assert!(coalesce_shape(&shaped, &o).is_some());
            let general = [CaseBranch {
                when: Expr::Not {
                    input: Box::new(Expr::IsNull {
                        input: Box::new(e.clone()),
                    }),
                },
                then: e.clone(),
            }];
            assert!(coalesce_shape(&general, &o).is_none());
            let got = eval_case(&shaped, &o, &batch).expect("coalesce shape");
            let want = eval_case(&general, &o, &batch).expect("general");
            assert_eq!(got.data_type(), want.data_type(), "{e:?} / {o:?}");
            assert_eq!(&got, &want, "{e:?} / {o:?}");
        }
        // A body that is not the condition's operand is not the shape.
        let other = [CaseBranch {
            when: Expr::IsNotNull {
                input: Box::new(col("f")),
            },
            then: col("i"),
        }];
        assert!(coalesce_shape(&other, &lit_int(0)).is_none());
    }

    /// A branch no row selects is not evaluated, so a body that would fail on the rows it
    /// does not claim cannot fail the query. SQL says so and DuckDB agrees; this engine
    /// used to raise.
    #[test]
    fn an_unselected_case_branch_does_not_raise() {
        let batch = sample();
        let branches = vec![CaseBranch {
            when: cmp(BinaryOp::Lt, "i", 0),
            then: Expr::Cast {
                input: Box::new(col("s")),
                dtype: "int64".into(),
                try_cast: false,
            },
        }];
        let out = eval_case(&branches, &lit_int(7), &batch).expect("case");
        let a = out
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("int result");
        assert_eq!(
            (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>(),
            vec![7; 6]
        );
    }

    /// A `WHEN` is not evaluated on rows an earlier arm already took, so a condition that
    /// would fail on those rows cannot fail the query. SQL evaluates a `CASE` ladder in
    /// order and stops at the first match; DuckDB does too.
    #[test]
    fn a_condition_after_a_matching_arm_does_not_raise() {
        let batch = sample();
        let numeric = Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Cast {
                input: Box::new(col("s")),
                dtype: "int64".into(),
                try_cast: false,
            }),
            right: Box::new(lit_int(0)),
        };
        let branches = vec![
            // `i IS NULL OR i IS NOT NULL` is true on every row, so nothing is left for
            // the second condition to be asked about.
            CaseBranch {
                when: Expr::Binary {
                    op: BinaryOp::Or,
                    left: Box::new(Expr::IsNull {
                        input: Box::new(col("i")),
                    }),
                    right: Box::new(Expr::IsNotNull {
                        input: Box::new(col("i")),
                    }),
                },
                then: lit_int(1),
            },
            CaseBranch {
                when: numeric,
                then: lit_int(2),
            },
        ];
        let out = eval_case(&branches, &lit_int(3), &batch).expect("case");
        let a = out
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("int result");
        assert_eq!(
            (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>(),
            vec![1; 6]
        );
    }

    /// The other half: a branch a row *does* select still raises.
    #[test]
    fn a_selected_case_branch_still_raises() {
        let batch = sample();
        let branches = vec![CaseBranch {
            when: cmp(BinaryOp::Gt, "i", 0),
            then: Expr::Cast {
                input: Box::new(col("s")),
                dtype: "int64".into(),
                try_cast: false,
            },
        }];
        assert!(eval_case(&branches, &lit_int(7), &batch).is_err());
    }

    /// Overlapping conditions still resolve first-match-wins after the rewrite turned the
    /// masks into a disjoint partition.
    #[test]
    fn the_first_matching_branch_wins() {
        let batch = sample();
        let branches = vec![
            CaseBranch {
                when: cmp(BinaryOp::Ge, "i", 3),
                then: Expr::Lit {
                    value: Literal::Float(30.0),
                },
            },
            CaseBranch {
                when: cmp(BinaryOp::Ge, "i", 1),
                then: Expr::Lit {
                    value: Literal::Float(10.0),
                },
            },
        ];
        let out = eval_case(
            &branches,
            &Expr::Lit {
                value: Literal::Float(-1.0),
            },
            &batch,
        )
        .expect("case");
        assert_eq!(
            floats(&out),
            vec![
                Some(10.0),
                Some(10.0),
                Some(30.0),
                Some(30.0),
                Some(30.0),
                // `i` is null on the last row, so neither condition is true.
                Some(-1.0)
            ]
        );
    }

    /// A `WHEN` that evaluates to NULL is not taken — it falls through to `ELSE` rather
    /// than letting a null mask pick the `THEN`.
    #[test]
    fn a_null_condition_falls_through() {
        let batch = sample();
        let branches = vec![CaseBranch {
            when: cmp(BinaryOp::Gt, "i", 4),
            then: Expr::Lit {
                value: Literal::Float(1.0),
            },
        }];
        let out = eval_case(
            &branches,
            &Expr::Lit {
                value: Literal::Float(0.0),
            },
            &batch,
        )
        .expect("case");
        assert_eq!(
            floats(&out),
            vec![
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(1.0),
                Some(0.0)
            ]
        );
    }

    /// A `CASE` over nested branch values with no `ELSE`, as the control plane lowers it:
    /// the missing arm is `nullif(v, v)`, a NULL typed like `v`. It used to fail with
    /// "Nested comparison: List(Int64) == List(Int64)" because that typed NULL went
    /// through the flat equality kernel. The masks select values; nothing compares them.
    fn nested_case(value: ArrayRef, cond: Vec<Option<bool>>) -> ArrayRef {
        use arrow::array::BooleanArray;
        let schema = Schema::new(vec![
            Field::new("c", DataType::Boolean, true),
            Field::new("v", value.data_type().clone(), true),
        ]);
        let batch = RecordBatch::try_new(
            std::sync::Arc::new(schema),
            vec![std::sync::Arc::new(BooleanArray::from(cond)), value],
        )
        .expect("nested batch");
        let typed_null = Expr::NullIf {
            left: Box::new(col("v")),
            right: Box::new(col("v")),
        };
        let branches = vec![CaseBranch {
            when: col("c"),
            then: col("v"),
        }];
        let out = eval_case(&branches, &typed_null, &batch).expect("nested case");
        assert_eq!(out.data_type(), batch.column(1).data_type());
        out
    }

    fn nulls(arr: &ArrayRef) -> Vec<bool> {
        (0..arr.len()).map(|i| arr.is_null(i)).collect()
    }

    fn int_list(rows: Vec<Option<Vec<Option<i64>>>>) -> ArrayRef {
        use arrow::array::ListArray;
        use arrow::datatypes::Int64Type;
        std::sync::Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(rows))
    }

    #[test]
    fn a_list_case_without_else_selects_by_mask() {
        let v = int_list(vec![
            Some(vec![Some(1), Some(2)]),
            Some(vec![None]),
            None,
            Some(vec![]),
        ]);
        let out = nested_case(v.clone(), vec![Some(true), Some(true), Some(true), None]);
        assert_eq!(nulls(&out), vec![false, false, true, true]);
        assert_eq!(out.slice(0, 2).to_data(), v.slice(0, 2).to_data());
    }

    #[test]
    fn a_large_list_case_without_else_selects_by_mask() {
        use arrow::array::LargeListArray;
        use arrow::datatypes::Int64Type;
        let v: ArrayRef =
            std::sync::Arc::new(LargeListArray::from_iter_primitive::<Int64Type, _, _>(
                vec![Some(vec![Some(1)]), Some(vec![Some(2)])],
            ));
        let out = nested_case(v, vec![Some(false), Some(true)]);
        assert_eq!(nulls(&out), vec![true, false]);
    }

    #[test]
    fn a_struct_case_without_else_selects_by_mask() {
        use arrow::array::StructArray;
        let x: ArrayRef = std::sync::Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]));
        let v: ArrayRef = std::sync::Arc::new(StructArray::from(vec![(
            std::sync::Arc::new(Field::new("x", DataType::Int64, true)),
            x,
        )]));
        let out = nested_case(v, vec![Some(true), Some(true), Some(false)]);
        assert_eq!(nulls(&out), vec![false, false, true]);
    }

    #[test]
    fn a_map_case_without_else_selects_by_mask() {
        use arrow::array::{Int64Builder, MapBuilder};
        let mut b = MapBuilder::new(None, Int64Builder::new(), Int64Builder::new());
        b.keys().append_value(1);
        b.values().append_value(10);
        b.append(true).expect("map row");
        b.append(true).expect("empty map row");
        let v: ArrayRef = std::sync::Arc::new(b.finish());
        let out = nested_case(v, vec![Some(false), Some(true)]);
        assert_eq!(nulls(&out), vec![true, false]);
    }

    /// No row selected, and every row selected: the two ends of the mask.
    #[test]
    fn a_nested_case_under_an_all_false_or_all_true_mask() {
        let v = int_list(vec![Some(vec![Some(1)]), None, Some(vec![Some(2)])]);
        let none = nested_case(v.clone(), vec![None, Some(false), None]);
        assert_eq!(nulls(&none), vec![true; 3]);
        let all = nested_case(v.clone(), vec![Some(true); 3]);
        assert_eq!(all.to_data(), v.to_data());
    }

    #[test]
    fn a_nested_case_over_an_empty_batch() {
        let out = nested_case(int_list(vec![]), vec![]);
        assert_eq!(out.len(), 0);
    }
}
