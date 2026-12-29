//! Refuses a row whose value stands where a subquery's pattern needs a node, an edge or a list of
//! edges.

use super::filter::Predicate;
use super::{
    IdKind, Operator, OperatorError, OperatorResult, edge_at, edge_list_at, id_kind, node_at,
};
use crate::execution::{DataChunk, ValueVector};

/// Passes its input's rows on, and fails (22G12) at the first one that holds a value, or an
/// element of the other kind, in a column the pattern after it reads as a node, as an edge or
/// as the list of edges of a longer one. A null passes: it matches nothing.
///
/// The pattern itself finds such a value only when it gets there: a condition on the name, or
/// a pattern beside it without a match, ends it first, and `NOT EXISTS` would then be true.
pub struct ElementCheckOperator {
    input: Box<dyn Operator>,
    /// The columns the pattern reads as nodes.
    nodes: Vec<usize>,
    /// The columns it reads as edges.
    edges: Vec<usize>,
    /// The columns it reads as lists of edges.
    edge_lists: Vec<usize>,
    /// The rows the pattern runs for, if not all.
    guard: Option<Box<dyn Predicate>>,
}

impl ElementCheckOperator {
    /// The rows of `input`, whose columns `nodes` must hold nodes, `edges` edges and
    /// `edge_lists` lists of edges.
    #[must_use]
    pub fn new(
        input: Box<dyn Operator>,
        nodes: Vec<usize>,
        edges: Vec<usize>,
        edge_lists: Vec<usize>,
    ) -> Self {
        Self {
            input,
            nodes,
            edges,
            edge_lists,
            guard: None,
        }
    }

    /// Checks only the rows `guard` accepts: the pattern does not run for the others.
    #[must_use]
    pub fn with_guard(mut self, guard: Box<dyn Predicate>) -> Self {
        self.guard = Some(guard);
        self
    }
}

impl ElementCheckOperator {
    /// Refuses the first row of `chunk` that the pattern runs for and that `holds` finds nothing
    /// in, neither what the pattern needs nor a null, with what `refuse` says of it. A column
    /// typed as elements of the `kind` is not looked at.
    fn check(
        &self,
        chunk: &DataChunk,
        columns: &[usize],
        kind: Option<IdKind>,
        holds: impl Fn(&ValueVector, usize) -> bool,
        refuse: impl Fn(&ValueVector, usize) -> Result<(), OperatorError>,
    ) -> Result<(), OperatorError> {
        for column in columns.iter().filter_map(|&column| chunk.column(column)) {
            // A column typed as what the pattern needs holds nothing else.
            if kind.is_some() && id_kind(column) == kind {
                continue;
            }
            for row in chunk.selected_indices() {
                if holds(column, row) || column.is_null(row) {
                    continue;
                }
                let runs = match &self.guard {
                    Some(guard) => guard.evaluate(chunk, row)?,
                    None => true,
                };
                if runs {
                    refuse(column, row)?;
                }
            }
        }
        Ok(())
    }
}

impl Operator for ElementCheckOperator {
    fn next(&mut self) -> OperatorResult {
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        self.check(
            &chunk,
            &self.nodes,
            Some(IdKind::Node),
            |column, row| column.get_node_id(row).is_some(),
            |column, row| node_at(column, row).map(|_| ()),
        )?;
        self.check(
            &chunk,
            &self.edges,
            Some(IdKind::Edge),
            |column, row| column.get_edge_id(row).is_some(),
            |column, row| edge_at(column, row).map(|_| ()),
        )?;
        self.check(
            &chunk,
            &self.edge_lists,
            None,
            |column, row| edge_list_at(column, row).is_ok(),
            |column, row| edge_list_at(column, row).map(|_| ()),
        )?;
        Ok(Some(chunk))
    }

    fn reset(&mut self) {
        self.input.reset();
    }

    fn name(&self) -> &'static str {
        "ElementCheck"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}
