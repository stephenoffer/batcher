//! Which columns of a scan a reader may hand over dictionary-encoded.
//!
//! A low-cardinality string column read from Parquet arrives dictionary-encoded, and expanding it
//! into plain strings copies every row's bytes out of the dictionary. A column whose only use is
//! as a group key never needs the expansion: grouping reads its codes and reports each group
//! decoded (`bc_runtime`'s `assign_groups`), so the aggregate's output is what the plain column
//! gives. TPC-H q1 is the shape: `l_returnflag` and `l_linestatus` are its group keys and nothing
//! else, and expanding them row by row was about 13% of its CPU at sf100.

use bc_expr::Expr;
use bc_ir::RelOp;

/// The columns of source `source` that `plan` reads only as bare group keys of one aggregate,
/// directly over a run of filters on the plan's only scan of that source.
///
/// A column a filter predicate, an aggregate's input or ordering, or a computed group key reads
/// is excluded, and so is one named by two group keys: each of those reads the column's values.
/// Empty for every other shape, including a source the plan scans more than once.
pub fn dictionary_group_keys(plan: &RelOp, source: usize) -> Vec<String> {
    if scans_of(plan, source) != 1 {
        return Vec::new();
    }
    let Some(RelOp::Aggregate {
        input,
        group_keys,
        aggregates,
    }) = aggregate_over(plan, source)
    else {
        return Vec::new();
    };
    let mut read: Vec<&str> = Vec::new();
    let mut node = input.as_ref();
    while let RelOp::Filter { input, predicate } = node {
        predicate.collect_columns(&mut read);
        node = input;
    }
    for item in aggregates {
        let order = item.order_by.iter().map(|k| &k.expr);
        for expr in item.input.iter().chain(item.input2.iter()).chain(order) {
            expr.collect_columns(&mut read);
        }
    }
    let mut bare: Vec<&str> = Vec::new();
    for key in group_keys {
        match &key.expr {
            Expr::Col { name } => bare.push(name),
            computed => computed.collect_columns(&mut read),
        }
    }
    bare.iter()
        .filter(|name| {
            !read.contains(name) && bare.iter().filter(|other| other == name).count() == 1
        })
        .map(|name| (*name).to_string())
        .collect()
}

/// The first aggregate in `plan` whose input is a run of filters over a scan of `source`.
fn aggregate_over(plan: &RelOp, source: usize) -> Option<&RelOp> {
    if let RelOp::Aggregate { input, .. } = plan {
        let mut node = input.as_ref();
        while let RelOp::Filter { input, .. } = node {
            node = input;
        }
        if matches!(node, RelOp::Scan { source_id } if *source_id == source) {
            return Some(plan);
        }
    }
    plan.children()
        .into_iter()
        .find_map(|child| aggregate_over(child, source))
}

/// How many times `plan` scans `source`.
fn scans_of(plan: &RelOp, source: usize) -> usize {
    usize::from(matches!(plan, RelOp::Scan { source_id } if *source_id == source))
        + plan
            .children()
            .into_iter()
            .map(|child| scans_of(child, source))
            .sum::<usize>()
}

#[cfg(test)]
mod tests {
    use bc_expr::{BinaryOp, Literal};
    use bc_ir::{AggFunc, AggregateItem, ProjectionItem};

    use super::*;

    fn col(name: &str) -> Expr {
        Expr::Col { name: name.into() }
    }

    fn lt(name: &str) -> Expr {
        Expr::Binary {
            op: BinaryOp::Lt,
            left: Box::new(col(name)),
            right: Box::new(Expr::Lit {
                value: Literal::Int(5),
            }),
        }
    }

    fn sum(input: Expr) -> AggregateItem {
        AggregateItem {
            alias: "s".into(),
            func: AggFunc::Sum,
            input: Some(input),
            input2: None,
            order_by: Vec::new(),
            param: None,
            interpolation: None,
        }
    }

    fn aggregate(input: RelOp, keys: Vec<Expr>, aggregates: Vec<AggregateItem>) -> RelOp {
        RelOp::Aggregate {
            input: Box::new(input),
            group_keys: keys
                .into_iter()
                .enumerate()
                .map(|(i, expr)| ProjectionItem {
                    alias: format!("k{i}"),
                    expr,
                })
                .collect(),
            aggregates,
        }
    }

    fn filtered(predicate: Expr) -> RelOp {
        RelOp::Filter {
            input: Box::new(RelOp::Scan { source_id: 0 }),
            predicate,
        }
    }

    /// q1's shape gives both keys; a key the filter, an aggregate or a computed key also reads is
    /// held back, and so is every key of an aggregate that is not directly over the scan, or of a
    /// source scanned twice.
    #[test]
    fn only_a_column_read_as_nothing_but_a_group_key_is_given() {
        let q1 = RelOp::Sort {
            input: Box::new(aggregate(
                filtered(lt("d")),
                vec![col("f"), col("s")],
                vec![sum(col("v"))],
            )),
            keys: Vec::new(),
            limit: None,
        };
        assert_eq!(dictionary_group_keys(&q1, 0), ["f", "s"]);
        assert!(dictionary_group_keys(&q1, 1).is_empty(), "another source");

        let in_filter = aggregate(
            filtered(lt("f")),
            vec![col("f"), col("s")],
            vec![sum(col("v"))],
        );
        assert_eq!(dictionary_group_keys(&in_filter, 0), ["s"]);
        let in_input = aggregate(
            filtered(lt("d")),
            vec![col("f"), col("s")],
            vec![sum(col("s"))],
        );
        assert_eq!(dictionary_group_keys(&in_input, 0), ["f"]);
        let computed = aggregate(
            filtered(lt("d")),
            vec![col("f"), lt("s"), col("s")],
            vec![sum(col("v"))],
        );
        assert_eq!(dictionary_group_keys(&computed, 0), ["f"]);
        let twice = aggregate(
            filtered(lt("d")),
            vec![col("f"), col("f")],
            vec![sum(col("v"))],
        );
        assert!(dictionary_group_keys(&twice, 0).is_empty());

        let projected = aggregate(
            RelOp::Project {
                input: Box::new(RelOp::Scan { source_id: 0 }),
                exprs: vec![ProjectionItem {
                    alias: "f".into(),
                    expr: col("f"),
                }],
            },
            vec![col("f")],
            vec![sum(col("v"))],
        );
        assert!(
            dictionary_group_keys(&projected, 0).is_empty(),
            "not directly over the scan"
        );
        let self_union = RelOp::Union {
            inputs: vec![
                aggregate(filtered(lt("d")), vec![col("f")], vec![sum(col("v"))]),
                RelOp::Scan { source_id: 0 },
            ],
            distinct: false,
        };
        assert!(
            dictionary_group_keys(&self_union, 0).is_empty(),
            "scanned twice"
        );
    }
}
