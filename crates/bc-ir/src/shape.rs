//! Scheduling signals read off a plan's shape, beside [`RelOp::multiplies_rows`].

use crate::RelOp;

impl RelOp {
    /// True if this plan groups its input with no join anywhere in it.
    ///
    /// A *scheduling* signal. `par::auto_width` sizes a pool at the physical cores plus a third
    /// of their SMT siblings, because a plan that interleaves joins' memory stalls with
    /// bandwidth-bound gathers runs better without the rest of the siblings: 164 of 198
    /// benchmark queries preferred it. A plan that only scans, filters and groups one relation
    /// is the other shape, one long hash-and-aggregate region, and it takes every logical CPU:
    /// H2O's groupby queries ran 8-13% faster on all 45 of a node's granted CPUs than on the 30
    /// the narrower width gives them.
    #[must_use]
    pub fn is_join_free_aggregate(&self) -> bool {
        let mut grouped = false;
        let mut stack: Vec<&RelOp> = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                RelOp::HashJoin { .. } | RelOp::AsofJoin { .. } | RelOp::RangeJoin { .. } => {
                    return false
                }
                RelOp::Aggregate { .. } | RelOp::Distinct { .. } => grouped = true,
                _ => {}
            }
            stack.extend(node.children());
        }
        grouped
    }
}

#[cfg(test)]
mod tests {
    use crate::RelOp;

    fn plan(json: &str) -> RelOp {
        RelOp::from_json(json).expect("plan")
    }

    const SCAN: &str = r#"{"op":"scan","source_id":0}"#;

    #[test]
    fn grouping_one_relation_qualifies_and_a_join_never_does() {
        assert!(plan(&format!(r#"{{"op":"distinct","input":{SCAN}}}"#)).is_join_free_aggregate());
        assert!(
            !plan(SCAN).is_join_free_aggregate(),
            "no grouping, nothing to widen for"
        );
        let joined = format!(
            r#"{{"op":"distinct","input":{{"op":"hash_join","left":{SCAN},
                "right":{{"op":"scan","source_id":1}},"left_keys":["k"],"right_keys":["k"],
                "join_type":"inner","output":[{{"side":"left","name":"k","alias":"k"}}],
                "strategy":"hash"}}}}"#
        );
        assert!(!plan(&joined).is_join_free_aggregate());
    }
}
