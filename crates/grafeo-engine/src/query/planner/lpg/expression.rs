//! Expression conversion from logical to physical representations.
//!
//! `convert_expression` is a recursive walk that mirrors
//! `LogicalExpression` to `FilterExpression`. The walk is *not* a pure
//! translation: a few match arms recognise patterns that deserve a
//! specialised physical shape rather than the straight equivalent.
//!
//! The most load-bearing case is `LogicalExpression::Exists`: the fast
//! path invokes `extract_exists_pattern` to turn a single-hop EXISTS
//! into an inline predicate that can evaluate during the scan, avoiding
//! a semi-join for the common `EXISTS { (n)-[:R]->() }` shape. Multi-hop
//! or otherwise complex EXISTS instead falls through and is rewritten
//! at the filter layer via `exists_joins` (see
//! [`super::filter`]). The two entry points are coupled: `plan_filter`
//! checks for the complex form *before* calling `convert_expression`
//! so the fast path here only ever sees shapes it can actually handle
//! inline.

use super::{
    BuiltinFunction, Direction, Error, ExpandDirection, FilterExpression, LogicalExpression,
    LogicalOperator, Result, Value, convert_binary_op, convert_unary_op,
};
use crate::query::functions::check_pattern_match;
use crate::query::plan::{BinaryOp, Callee, HIDDEN_COLUMN};
use grafeo_common::utils::error::QueryError;
use grafeo_core::execution::operators::{FunctionGroup, InSet, UnaryFilterOp};
use std::sync::Arc;

/// The right side of an `IN` that needs no evaluation per row: its items once, and as a set when
/// long enough (see [`InSet::of`]). A list of literals is built per row otherwise, and a list value
/// gains only from a set.
fn constant_in_list(list: &LogicalExpression) -> Option<(Arc<[Value]>, Option<InSet>)> {
    match list {
        LogicalExpression::Literal(Value::List(items)) => {
            let refs: Vec<&Value> = items.iter().collect();
            let set = InSet::of(&refs)?;
            Some((Arc::clone(items), Some(set)))
        }
        LogicalExpression::List(items) => {
            let refs: Vec<&Value> = items
                .iter()
                .map(|item| match item {
                    LogicalExpression::Literal(value) => Some(value),
                    _ => None,
                })
                .collect::<Option<_>>()?;
            let set = InSet::of(&refs);
            let items: Vec<Value> = refs.into_iter().cloned().collect();
            Some((items.into(), set))
        }
        _ => None,
    }
}

/// An argument that takes a vector: a constant list of numbers becomes its vector here, once,
/// where the evaluator would convert it for every row.
fn constant_vector(argument: FilterExpression) -> FilterExpression {
    let vector = match &argument {
        FilterExpression::Literal(list) => list.list_as_vector(),
        FilterExpression::List(items) => items
            .iter()
            .map(|item| match item {
                FilterExpression::Literal(value) => Some(value.clone()),
                _ => None,
            })
            .collect::<Option<Vec<Value>>>()
            .and_then(|items| Value::List(items.into()).list_as_vector()),
        _ => None,
    };
    vector.map_or(argument, FilterExpression::Literal)
}

impl super::Planner {
    /// The condition of a filter. The node or edge it reads stays in it, so
    /// no RETURN has to look for that reference (see [`Self::references`]).
    pub(super) fn convert_predicate(&self, expr: &LogicalExpression) -> Result<FilterExpression> {
        let references = self.references.get();
        let predicate = self.convert_expression(expr);
        self.references.set(references);
        predicate
    }

    /// Converts a logical expression to a filter expression.
    ///
    /// # Errors
    ///
    /// A call to a function the evaluator does not compute in this build, and
    /// a `=~` or LIKE this build cannot match (see [`crate::query::functions`]),
    /// are errors here, before any row is read: the evaluator would answer
    /// them with a null for every row.
    pub(super) fn convert_expression(&self, expr: &LogicalExpression) -> Result<FilterExpression> {
        match expr {
            LogicalExpression::Literal(v) => Ok(FilterExpression::Literal(v.clone())),
            LogicalExpression::Variable(name) => {
                // The evaluator gives a node or an edge as its reference.
                if !self.scalar_columns.borrow().contains(name) {
                    self.references.set(true);
                }
                Ok(FilterExpression::Variable(name.clone()))
            }
            LogicalExpression::Property { variable, property } => Ok(FilterExpression::Property {
                variable: variable.clone(),
                property: property.clone(),
            }),
            LogicalExpression::Binary { left, op, right } => {
                // `=~` and LIKE need regular expressions, and a `=~` pattern
                // the query gives must be one.
                check_pattern_match(*op, right)?;
                let left_expr = self.convert_expression(left)?;
                let filter_op = convert_binary_op(*op)?;
                if *op == BinaryOp::In
                    && let Some((items, set)) = constant_in_list(right)
                {
                    return Ok(FilterExpression::InConstantList {
                        needle: Box::new(left_expr),
                        items,
                        set: set.map(Arc::new),
                    });
                }
                Ok(FilterExpression::Binary {
                    left: Box::new(left_expr),
                    op: filter_op,
                    right: Box::new(self.convert_expression(right)?),
                })
            }
            LogicalExpression::Unary { op, operand } => {
                let operand_expr = self.convert_expression(operand)?;
                let filter_op = convert_unary_op(*op)?;
                Ok(FilterExpression::Unary {
                    op: filter_op,
                    operand: Box::new(operand_expr),
                })
            }
            LogicalExpression::FunctionCall {
                callee, name, args, ..
            } => {
                #[cfg(feature = "text-index")]
                if let Callee::Builtin(
                    function @ (BuiltinFunction::TextMatch | BuiltinFunction::TextScore),
                ) = callee
                {
                    self.check_text_index(*function, args)?;
                }
                // The translator resolved the call and checked its arguments.
                let filter_args: Vec<FilterExpression> = args
                    .iter()
                    .map(|a| self.convert_expression(a))
                    .collect::<Result<Vec<_>>>()?;
                match callee {
                    Callee::Builtin(BuiltinFunction::Vector) => {
                        let args: Vec<_> = filter_args.into_iter().map(constant_vector).collect();
                        Ok(match args.as_slice() {
                            [FilterExpression::Literal(Value::Vector(vector))] => {
                                FilterExpression::Literal(Value::Vector(Arc::clone(vector)))
                            }
                            _ => FilterExpression::FunctionCall {
                                function: BuiltinFunction::Vector,
                                args,
                            },
                        })
                    }
                    Callee::Builtin(function) if function.group() == FunctionGroup::Vector => {
                        Ok(FilterExpression::FunctionCall {
                            function: *function,
                            args: filter_args.into_iter().map(constant_vector).collect(),
                        })
                    }
                    Callee::Builtin(function) => Ok(FilterExpression::FunctionCall {
                        function: *function,
                        args: filter_args,
                    }),
                    // An aggregate the planner did not group (`WHERE count(p)
                    // > 0` on a match): the evaluator has no value for it.
                    Callee::Aggregate(_) => Err(Error::from(QueryError::semantic(format!(
                        "Aggregate function '{name}' cannot be used here: it needs a RETURN or WITH that groups rows"
                    )))),
                }
            }
            // SPARQL calls reach only the RDF planner; here they have no value.
            LogicalExpression::SparqlCall { name, args } => Ok(FilterExpression::SparqlCall {
                name: name.clone(),
                args: args
                    .iter()
                    .map(|a| self.convert_expression(a))
                    .collect::<Result<Vec<_>>>()?,
            }),
            LogicalExpression::Case {
                operand,
                when_clauses,
                else_clause,
            } => {
                let filter_operand = operand
                    .as_ref()
                    .map(|e| self.convert_expression(e))
                    .transpose()?
                    .map(Box::new);
                let filter_when_clauses: Vec<(FilterExpression, FilterExpression)> = when_clauses
                    .iter()
                    .map(|(cond, result)| {
                        Ok((
                            self.convert_expression(cond)?,
                            self.convert_expression(result)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let filter_else = else_clause
                    .as_ref()
                    .map(|e| self.convert_expression(e))
                    .transpose()?
                    .map(Box::new);
                Ok(FilterExpression::Case {
                    operand: filter_operand,
                    when_clauses: filter_when_clauses,
                    else_clause: filter_else,
                })
            }
            LogicalExpression::List(items) => {
                let filter_items: Vec<FilterExpression> = items
                    .iter()
                    .map(|item| self.convert_expression(item))
                    .collect::<Result<Vec<_>>>()?;
                Ok(FilterExpression::List(filter_items))
            }
            LogicalExpression::Map(pairs) => {
                let filter_pairs: Vec<(String, FilterExpression)> = pairs
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), self.convert_expression(v)?)))
                    .collect::<Result<Vec<_>>>()?;
                Ok(FilterExpression::Map(filter_pairs))
            }
            LogicalExpression::IndexAccess { base, index } => {
                let base_expr = self.convert_expression(base)?;
                let index_expr = self.convert_expression(index)?;
                Ok(FilterExpression::IndexAccess {
                    base: Box::new(base_expr),
                    index: Box::new(index_expr),
                })
            }
            LogicalExpression::MapAccess { base, key } => Ok(FilterExpression::IndexAccess {
                base: Box::new(self.convert_expression(base)?),
                index: Box::new(FilterExpression::Literal(Value::from(key.as_str()))),
            }),
            LogicalExpression::SliceAccess { base, start, end } => {
                let base_expr = self.convert_expression(base)?;
                let start_expr = start
                    .as_ref()
                    .map(|s| self.convert_expression(s))
                    .transpose()?
                    .map(Box::new);
                let end_expr = end
                    .as_ref()
                    .map(|e| self.convert_expression(e))
                    .transpose()?
                    .map(Box::new);
                Ok(FilterExpression::SliceAccess {
                    base: Box::new(base_expr),
                    start: start_expr,
                    end: end_expr,
                })
            }
            LogicalExpression::Parameter(name) => Err(Error::Internal(format!(
                "Unresolved parameter ${name} in filter: substitution should have replaced this before planning"
            ))),
            LogicalExpression::Labels(var) => Ok(FilterExpression::Labels(var.clone())),
            LogicalExpression::Type(var) => Ok(FilterExpression::Type(var.clone())),
            LogicalExpression::Id(var) => Ok(FilterExpression::Id(var.clone())),
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => {
                let list = self.convert_expression(list_expr)?;
                let filter = filter_expr
                    .as_ref()
                    .map(|f| self.convert_expression(f))
                    .transpose()?
                    .map(Box::new);
                let map = self.convert_expression(map_expr)?;
                Ok(FilterExpression::ListComprehension {
                    variable: variable.clone(),
                    list_expr: Box::new(list),
                    filter_expr: filter,
                    map_expr: Box::new(map),
                })
            }
            LogicalExpression::ListPredicate {
                kind,
                variable,
                list_expr,
                predicate,
            } => {
                let filter_kind = match kind {
                    crate::query::plan::ListPredicateKind::All => {
                        grafeo_core::execution::operators::ListPredicateKind::All
                    }
                    crate::query::plan::ListPredicateKind::Any => {
                        grafeo_core::execution::operators::ListPredicateKind::Any
                    }
                    crate::query::plan::ListPredicateKind::None => {
                        grafeo_core::execution::operators::ListPredicateKind::None
                    }
                    crate::query::plan::ListPredicateKind::Single => {
                        grafeo_core::execution::operators::ListPredicateKind::Single
                    }
                };
                let list = self.convert_expression(list_expr)?;
                let pred = self.convert_expression(predicate)?;
                Ok(FilterExpression::ListPredicate {
                    kind: filter_kind,
                    variable: variable.clone(),
                    list_expr: Box::new(list),
                    predicate: Box::new(pred),
                })
            }
            LogicalExpression::ExistsSubquery(subplan) => {
                // For EXISTS { MATCH (n)-[:TYPE]->() }: a check on n's own edges. The condition on
                // a name in a bare pattern is always true, but for a column of a call, which this
                // check cannot read.
                let no_column = |item: &LogicalExpression| {
                    matches!(item, LogicalExpression::Variable(name)
                        if name.starts_with(HIDDEN_COLUMN)
                            && !self.scalar_columns.borrow().contains(name))
                };
                let mut pattern = subplan.as_ref();
                while let LogicalOperator::Filter(filter) = pattern
                    && let LogicalExpression::Unary { operand, .. } = &filter.predicate
                    && let LogicalExpression::List(items) = operand.as_ref()
                    && !items.is_empty()
                    && items.iter().all(no_column)
                {
                    pattern = &filter.input;
                }
                let check = self.extract_exists_pattern(pattern)?;
                Ok(FilterExpression::ExistsSubquery {
                    start_var: check.start_var,
                    end_var: check.end_var,
                    edge_var: check.edge_var,
                    direction: check.direction,
                    edge_types: check.edge_types.into_iter().map(Into::into).collect(),
                    end_labels: check.end_labels,
                    min_hops: (!check.one_edge).then_some(1),
                    max_hops: check.max_hops,
                })
            }
            LogicalExpression::CountSubquery(subplan) => {
                // The same edge check, counted; only a single edge counts the same.
                let check = self.extract_exists_pattern(subplan)?;
                if !check.one_edge {
                    return Err(unsupported_here());
                }
                Ok(FilterExpression::CountSubquery {
                    start_var: check.start_var,
                    end_var: check.end_var,
                    edge_var: check.edge_var,
                    direction: check.direction,
                    edge_types: check.edge_types.into_iter().map(Into::into).collect(),
                    end_labels: check.end_labels,
                })
            }
            LogicalExpression::ValueSubquery(_) => {
                // It runs as a subquery of its own, which this place has no plan for.
                Err(Error::from(QueryError::unsupported(
                    "a VALUE subquery is not supported here; compute it in a LET or WITH before \
                     this clause and use its name",
                )))
            }
            LogicalExpression::MapProjection { base, entries } => {
                let physical_entries: Vec<(String, FilterExpression)> = entries
                    .iter()
                    .map(|entry| match entry {
                        crate::query::plan::MapProjectionEntry::PropertySelector(name) => Ok((
                            name.clone(),
                            FilterExpression::Property {
                                variable: base.clone(),
                                property: name.clone(),
                            },
                        )),
                        crate::query::plan::MapProjectionEntry::LiteralEntry(key, expr) => {
                            Ok((key.clone(), self.convert_expression(expr)?))
                        }
                        crate::query::plan::MapProjectionEntry::AllProperties => {
                            // AllProperties is handled at runtime as a special marker
                            Ok((
                                grafeo_common::types::STAR.to_string(),
                                FilterExpression::FunctionCall {
                                    function: BuiltinFunction::Properties,
                                    args: vec![FilterExpression::Variable(base.clone())],
                                },
                            ))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                // The projection of null is null, not a map of nulls.
                Ok(FilterExpression::Case {
                    operand: None,
                    when_clauses: vec![(
                        FilterExpression::Unary {
                            op: UnaryFilterOp::IsNotNull,
                            operand: Box::new(FilterExpression::Variable(base.clone())),
                        },
                        FilterExpression::Map(physical_entries),
                    )],
                    else_clause: None,
                })
            }
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                let init = self.convert_expression(initial)?;
                let list_expr = self.convert_expression(list)?;
                let body = self.convert_expression(expression)?;
                Ok(FilterExpression::Reduce {
                    accumulator: accumulator.clone(),
                    initial: Box::new(init),
                    variable: variable.clone(),
                    list: Box::new(list_expr),
                    expression: Box::new(body),
                })
            }
            // The Cypher translator rewrites the ones in projections, aggregates
            // and `WHERE`; one left here sits in a position it does not reach.
            LogicalExpression::PatternComprehension { .. } => {
                Err(Error::from(QueryError::unsupported(
                    "a pattern comprehension is not supported here yet: it runs in RETURN, \
                     WITH, an aggregate and WHERE, not yet in ORDER BY, SET, UNWIND, a \
                     property map or the body of a list comprehension, list predicate or reduce",
                )))
            }
        }
    }

    /// Extracts the edge check that an `EXISTS` subplan reduces to, for the
    /// fast path that looks only at the start node's own edges.
    ///
    /// Accepts a single edge, like `(n)-[:TYPE]->()`, `(n)-[:TYPE]->(:Label)`
    /// or `()-[:TYPE]->(n)`, and a path of at least one edge with no
    /// condition on its end, like `(n)-[:TYPE*]->()`, in the WALK path mode
    /// (or a directed TRAIL, which reaches the same nodes).
    /// Everything else goes to the semi-join rewrite in `plan_filter`: a path
    /// with a minimum other than one hop, a labeled end or another path mode,
    /// a label on the start, an inner `WHERE` other than a label on the end,
    /// a node pattern apart from the edge, and patterns with no named node.
    ///
    /// The start is the pattern's named source, or its target when the source
    /// is anonymous (e.g. `()-[:CALLS]->(m)`, with the direction flipped).
    /// Which of the pattern's variables the outer row binds is known only per
    /// row: the evaluation matches its end and edge to the row's when it binds
    /// them, and `plan_filter` takes the fast path only for a start the
    /// outer row binds.
    pub(super) fn extract_exists_pattern(&self, subplan: &LogicalOperator) -> Result<EdgeCheck> {
        match subplan {
            LogicalOperator::Expand(expand) => {
                // The Expand's input must be the plain scan of its source: another
                // Expand means more edges, a Filter an inner WHERE or a second label,
                // and a scan with an input a pattern before this one.
                let LogicalOperator::NodeScan(source) = expand.input.as_ref() else {
                    return Err(unsupported_here());
                };
                if expand.min_hops != 1 || source.input.is_some() {
                    return Err(unsupported_here());
                }
                let one_edge = expand.max_hops == Some(1) && !expand.quantified;
                // The check follows walks: a path mode that reaches other nodes
                // (an undirected TRAIL, SIMPLE, ACYCLIC) limits the paths of a
                // longer pattern, which the check does not; a single edge is
                // expanded the same way in every mode.
                if !one_edge && !super::reachability::reaches_as_walks(expand) {
                    return Err(unsupported_here());
                }

                let from_is_anon = expand.from_variable.starts_with("_anon_");
                let to_is_anon = expand.to_variable.starts_with("_anon_");

                if from_is_anon && to_is_anon {
                    // Both endpoints anonymous: non-correlated subquery.
                    // Must go through the semi-join path.
                    return Err(unsupported_here());
                }

                if from_is_anon {
                    // Outer variable on the target side, e.g. ()-[:CALLS]->(m).
                    // Flip direction: "does m have an incoming CALLS edge?" The
                    // source's label becomes a label of the far end.
                    let direction = match expand.direction {
                        ExpandDirection::Outgoing => Direction::Incoming,
                        ExpandDirection::Incoming => Direction::Outgoing,
                        ExpandDirection::Both => Direction::Both,
                    };
                    let end_labels = source.label.clone().map(|label| vec![label]);
                    if end_labels.is_some() && !one_edge {
                        return Err(unsupported_here());
                    }
                    Ok(EdgeCheck {
                        start_var: expand.to_variable.clone(),
                        end_var: expand.from_variable.clone(),
                        edge_var: expand.edge_variable.clone(),
                        direction,
                        edge_types: self.stored_edge_types(&expand.edge_types)?,
                        end_labels,
                        one_edge,
                        max_hops: expand.max_hops,
                    })
                } else {
                    // Outer variable on the source side, e.g. (m)-[:CALLS]->(). A
                    // label on it here (`(m:Label)-[:CALLS]->()`) is a condition
                    // the edge check cannot make.
                    if source.label.is_some() {
                        return Err(unsupported_here());
                    }
                    let direction = match expand.direction {
                        ExpandDirection::Outgoing => Direction::Outgoing,
                        ExpandDirection::Incoming => Direction::Incoming,
                        ExpandDirection::Both => Direction::Both,
                    };
                    Ok(EdgeCheck {
                        start_var: expand.from_variable.clone(),
                        end_var: expand.to_variable.clone(),
                        edge_var: expand.edge_variable.clone(),
                        direction,
                        edge_types: self.stored_edge_types(&expand.edge_types)?,
                        end_labels: None,
                        one_edge,
                        max_hops: expand.max_hops,
                    })
                }
            }
            // A node pattern after the edge, like the second MATCH of
            // `MATCH (n)-[:R]->(m) MATCH (m:Label)`, reuses the node of the edge it
            // names: a label on the end joins the end labels. Any other node is a
            // pattern of its own, which the edge check cannot make.
            LogicalOperator::NodeScan(scan) => {
                let Some(input) = &scan.input else {
                    return Err(unsupported_here());
                };
                let mut check = self.extract_exists_pattern(input)?;
                if scan.variable == check.end_var && (scan.label.is_none() || check.one_edge) {
                    if let Some(label) = &scan.label {
                        check
                            .end_labels
                            .get_or_insert_with(Vec::new)
                            .push(label.clone());
                    }
                    Ok(check)
                } else if scan.variable == check.start_var && scan.label.is_none() {
                    Ok(check)
                } else {
                    Err(unsupported_here())
                }
            }
            // A label on the far end of a single edge, e.g.
            // EXISTS { (u)<-[:AUTH]-(:Identity) }, joins the end labels. Any other
            // filter (a property, a label on another variable, a label on the end
            // of a longer path) goes to the semi-join path.
            LogicalOperator::Filter(filter_op) => {
                let (variable, label) = self
                    .label_condition(&filter_op.predicate)
                    .ok_or_else(unsupported_here)?;
                let mut check = self.extract_exists_pattern(&filter_op.input)?;
                if variable != check.end_var || !check.one_edge {
                    return Err(unsupported_here());
                }
                check.end_labels.get_or_insert_with(Vec::new).push(label);
                Ok(check)
            }
            _ => Err(unsupported_here()),
        }
    }

    /// `text_match` and `text_score` read a text index on their property:
    /// without one under any label they would match no row, so the query is
    /// refused before it runs (#308). This replaced the rule that scored such
    /// a node 0 (user, 2026-10-22). A query over several labels runs while
    /// one of them has the index; a node of the others scores null. The store
    /// is asked on a store of its own too, which scores each row as the
    /// query's view sees it.
    #[cfg(feature = "text-index")]
    fn check_text_index(
        &self,
        function: BuiltinFunction,
        args: &[LogicalExpression],
    ) -> Result<()> {
        let Some(LogicalExpression::Property { variable, property }) = args.first() else {
            return Ok(());
        };
        let name = if function == BuiltinFunction::TextMatch {
            "text_match"
        } else {
            "text_score"
        };
        let labels = self.store.all_labels()?;
        if labels
            .iter()
            .any(|label| self.store.has_text_index(label, property))
        {
            return Ok(());
        }
        // A store of its own may serve no CREATE INDEX, so it gets no hint (#809).
        if self.store_kind == super::StoreKind::External {
            return Err(Error::from(QueryError::unsupported(format!(
                "{name}({variable}.{property}, ...) needs a text index on '{property}', \
                 and the store reports none"
            ))));
        }
        Err(Error::from(QueryError::semantic(format!(
            "{name}({variable}.{property}, ...) needs a text index on '{property}': \
             create one with CREATE INDEX FOR (n:Label) ON (n.{property}) USING TEXT"
        ))))
    }

    /// The variable and label of a `hasLabel(variable, 'Label')` predicate.
    fn label_condition<'a>(&self, predicate: &'a LogicalExpression) -> Option<(&'a str, String)> {
        match predicate {
            LogicalExpression::FunctionCall {
                callee: Callee::Builtin(BuiltinFunction::HasLabel),
                args,
                ..
            } => match (args.first(), args.get(1)) {
                (
                    Some(LogicalExpression::Variable(variable)),
                    Some(LogicalExpression::Literal(Value::String(label))),
                ) => Some((variable, label.to_string())),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The error for a subquery in an expression that no semi-join answers, such as
/// one in a list predicate, and that is no edge check either.
fn unsupported_here() -> Error {
    Error::from(QueryError::unsupported(
        "an EXISTS or COUNT subquery is supported here only when it follows one edge from a \
         variable, as in (a)-[:KNOWS]->(:Person)",
    ))
}

/// The check on a node's own edges that an `EXISTS` or `COUNT` subquery
/// reduces to (see `extract_exists_pattern`).
pub(super) struct EdgeCheck {
    /// The variable the check starts from.
    pub start_var: String,
    /// The pattern's other end.
    pub end_var: String,
    /// The pattern's edge variable, if it has one.
    pub edge_var: Option<String>,
    /// The direction of the edge, seen from the start.
    pub direction: Direction,
    /// The edge types to match (empty matches any).
    pub edge_types: Vec<String>,
    /// The labels the other end must all have.
    pub end_labels: Option<Vec<String>>,
    /// Whether the pattern is a single edge. A longer path is accepted only for
    /// `EXISTS`, where it exists when its first edge does (unless the row
    /// binds its other end or edge), but counts differently.
    pub one_edge: bool,
    /// The maximum number of hops of a longer path (`None`: unbounded).
    pub max_hops: Option<u32>,
}
