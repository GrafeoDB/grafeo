//! An `ORDER BY ... LIMIT` reads what cannot raise after its top-k.

use std::collections::HashSet;

use super::Optimizer;
use crate::query::plan::{
    LimitOp, LogicalExpression, LogicalOperator, ProjectOp, Projection, ReturnItem, ReturnOp,
    SortKey, has_subquery, reads_a_record,
};
use crate::query::planner::common::{output_column_name, resolved_column_name};
use crate::query::sort_by_column::read_returned_columns;

impl Optimizer {
    /// Moves the items of the `RETURN` under the statement's `ORDER BY ... LIMIT`
    /// that cannot raise, and that no sort key reads, above the limit: a property of
    /// a node or an edge the pattern binds (null for an `OPTIONAL MATCH`'s
    /// null), a literal, a parameter. They are then read for the rows the limit
    /// keeps instead of for every row. The `RETURN` below keeps the sort keys,
    /// every other item, and the variables the moved items read; the one above
    /// gives the columns in their order and with their names. A `SKIP` may stand between
    /// the two.
    ///
    /// A sort key may read a variable the `RETURN` does not give (`RETURN n.text AS t
    /// ORDER BY n.at LIMIT 50`, #890) where it is a property of a node or an edge the
    /// pattern binds, which cannot raise: the `RETURN` below passes the variable on.
    ///
    /// Nothing moves under `DISTINCT` (its set needs every item), in a `RETURN` whose
    /// rows go on to another query (one above would make records of its nodes and
    /// edges), beside an item without a name that has to stay, when any other sort key reads a
    /// name the `RETURN` does not make or one has a subquery (which may read any variable of the
    /// row, #868), when one reads what only the record of a returned node or edge has
    /// (`ORDER BY m._id`, #882),
    /// when one repeats an item beside a column that hides a variable (`RETURN p.name AS p ORDER BY
    /// p.name`: the planner knows which columns need no check in each row),
    /// or when no property moves (nothing to gain). With a key that is not returned, an item
    /// without a name or a `SKIP`, nothing moves above a write either, nor when each property
    /// that moves is a sort key, read before the limit anyway. A function call or a
    /// property of a value `WITH` or `UNWIND` binds stays: it may raise, and an
    /// error must neither move nor disappear.
    ///
    /// The limit is the first one down the statement's chain of single-input
    /// operators from the root (through `RETURN`, a projection and `SKIP`),
    /// where an `ORDER BY ... LIMIT` of a query sits; finding it builds
    /// nothing, so a plan without one costs nothing.
    pub(super) fn project_after_top_k(op: &mut LogicalOperator) {
        let mut op = op;
        loop {
            match op {
                LogicalOperator::Limit(_) => break,
                LogicalOperator::Return(ReturnOp { input, .. })
                | LogicalOperator::Project(ProjectOp { input, .. })
                | LogicalOperator::Skip(crate::query::plan::SkipOp { input, .. }) => {
                    op = input.as_mut();
                }
                _ => return,
            }
        }
        if let LogicalOperator::Limit(limit) = std::mem::replace(op, LogicalOperator::Empty) {
            *op = Self::defer_past(limit);
        }
    }

    /// [`project_after_top_k`](Self::project_after_top_k) of one limit.
    fn defer_past(mut limit: LimitOp) -> LogicalOperator {
        let (sorted, skips) = match limit.input.as_mut() {
            LogicalOperator::Skip(skip) => (skip.input.as_mut(), true),
            sorted => (sorted, false),
        };
        let LogicalOperator::Sort(sort) = sorted else {
            return LogicalOperator::Limit(limit);
        };
        let passes_on = sort.passes_on;
        let LogicalOperator::Return(ret) = sort.input.as_mut() else {
            return LogicalOperator::Limit(limit);
        };
        // Only a property read gains anything: nothing is built for a `RETURN`
        // without one (an aggregate's columns, plain variables).
        if passes_on
            || ret.distinct
            || !ret
                .items
                .iter()
                .any(|item| matches!(item.expression, LogicalExpression::Property { .. }))
            || sort.keys.iter().any(|key| has_subquery(&key.expression))
            || reads_a_record(&sort.keys, ret)
        {
            return LogicalOperator::Limit(limit);
        }
        let names: Vec<String> = (ret.items.iter())
            .map(|item| output_column_name(item.alias.as_deref(), &item.expression))
            .collect();
        let keys = read_returned_columns(ret, &sort.keys, false, None, &|_| false).1;
        let repeats = |(written, key): (&SortKey, &SortKey)| {
            let written = resolved_column_name(&written.expression);
            let mut items = ret.items.iter();
            written != resolved_column_name(&key.expression)
                && items.any(|item| resolved_column_name(&item.expression) == written)
        };
        if sort.keys.iter().zip(&keys).any(repeats) {
            return LogicalOperator::Limit(limit);
        }
        // What the sort keys read: columns, and variables that are none.
        let mut sorted = HashSet::new();
        let mut unreturned: Vec<&String> = Vec::new();
        for key in &keys {
            let mut read = HashSet::new();
            Self::collect_variables(&key.expression, &mut read);
            if !read.iter().all(|variable| names.contains(variable)) {
                match &key.expression {
                    LogicalExpression::Property { variable, .. }
                        if binds_entity(&ret.input, variable) =>
                    {
                        unreturned.push(variable);
                    }
                    _ => return LogicalOperator::Limit(limit),
                }
            }
            sorted.extend(read);
        }
        let moves: Vec<bool> = ret
            .items
            .iter()
            .zip(&names)
            .map(|(item, name)| {
                !sorted.contains(name)
                    && match &item.expression {
                        LogicalExpression::Literal(_) | LogicalExpression::Parameter(_) => true,
                        LogicalExpression::Property { variable, .. } => {
                            binds_entity(&ret.input, variable)
                        }
                        _ => false,
                    }
            })
            .collect();
        // One above gives the item's name only where it is the item that moves.
        let unnamed = |item: &ReturnItem| {
            item.alias.is_none() && !matches!(item.expression, LogicalExpression::Variable(_))
        };
        if (ret.items.iter().zip(&moves)).any(|(item, moved)| !moved && unnamed(item)) {
            return LogicalOperator::Limit(limit);
        }
        // The variables the moved properties read, passed through below; a
        // kept item of that name must be the variable itself.
        let mut passed: Vec<String> = Vec::new();
        for (item, moved) in ret.items.iter().zip(&moves) {
            if let (true, LogicalExpression::Property { variable, .. }) = (moved, &item.expression)
                && !passed.contains(variable)
            {
                passed.push(variable.clone());
            }
        }
        if passed.is_empty() {
            return LogicalOperator::Limit(limit);
        }
        if skips || !unreturned.is_empty() || ret.items.iter().any(unnamed) {
            let is_a_key = |item: &ReturnItem| {
                (sort.keys.iter()).any(|key| {
                    resolved_column_name(&key.expression) == resolved_column_name(&item.expression)
                })
            };
            let gains = (ret.items.iter().zip(&moves)).any(|(item, moved)| {
                *moved
                    && matches!(item.expression, LogicalExpression::Property { .. })
                    && !is_a_key(item)
            });
            if !gains || ret.input.has_mutations() {
                return LogicalOperator::Limit(limit);
            }
        }
        for variable in unreturned {
            if !passed.contains(variable) {
                passed.push(variable.clone());
            }
        }
        let clashes = ret.items.iter().zip(&names).zip(&moves).any(|((item, name), moved)| {
            !moved
                && passed.contains(name)
                && !matches!(&item.expression, LogicalExpression::Variable(variable) if variable == name)
        });
        if clashes {
            return LogicalOperator::Limit(limit);
        }
        sort.keys = keys;

        let mut below = Vec::with_capacity(ret.items.len() + passed.len());
        let mut above = Vec::with_capacity(ret.items.len());
        for ((item, name), moved) in std::mem::take(&mut ret.items)
            .into_iter()
            .zip(names)
            .zip(moves)
        {
            if moved {
                above.push(item);
            } else {
                above.push(ReturnItem {
                    expression: LogicalExpression::Variable(name),
                    alias: item.alias.clone(),
                });
                below.push(item);
            }
        }
        for variable in passed {
            // A kept column of that name is the variable itself (no clash above);
            // `m AS node` makes no column `m`.
            let made = below.iter().any(|item| {
                item.alias.as_deref().map_or_else(
                    || matches!(&item.expression, LogicalExpression::Variable(v) if *v == variable),
                    |alias| alias == variable,
                )
            });
            if !made {
                below.push(ReturnItem {
                    expression: LogicalExpression::Variable(variable.clone()),
                    alias: Some(variable),
                });
            }
        }
        // Below, a projection as `WITH` makes one: a node or an edge stays its
        // id, read by the batch above, where a `RETURN` would build every row's
        // whole value before the top-k.
        let input = std::mem::replace(&mut ret.input, Box::new(LogicalOperator::Empty));
        *sort.input = LogicalOperator::Project(ProjectOp {
            projections: below
                .into_iter()
                .map(|item| Projection {
                    expression: item.expression,
                    alias: item.alias,
                })
                .collect(),
            input,
            pass_through_input: false,
            group_variables: Vec::new(),
        });
        LogicalOperator::Return(ReturnOp {
            items: above,
            distinct: false,
            input: Box::new(LogicalOperator::Limit(limit)),
        })
    }
}

/// Whether `op` binds `variable` to a node or a single edge of its pattern
/// (a scan, a one-hop expand, either side of a join), whose property reads
/// cannot raise. A variable another operator binds (`WITH`, `UNWIND`, a
/// variable-length edge list) is not.
fn binds_entity(op: &LogicalOperator, variable: &str) -> bool {
    match op {
        LogicalOperator::NodeScan(scan) => {
            scan.variable == variable
                || scan
                    .input
                    .as_deref()
                    .is_some_and(|input| binds_entity(input, variable))
        }
        LogicalOperator::Expand(expand) => {
            expand.to_variable == variable
                || (expand.edge_variable.as_deref() == Some(variable) && expand.binds_one_edge())
                || binds_entity(&expand.input, variable)
        }
        LogicalOperator::Filter(filter) => binds_entity(&filter.input, variable),
        LogicalOperator::Join(join) => join.passed_on().any(|side| binds_entity(side, variable)),
        LogicalOperator::SubqueryJoin(join) => binds_entity(&join.left, variable),
        LogicalOperator::LeftJoin(join) => {
            binds_entity(&join.left, variable) || binds_entity(&join.right, variable)
        }
        _ => false,
    }
}
