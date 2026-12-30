//! Converts pull-based operator trees into push-based pipelines.
//!
//! The converter walks the operator tree top-down, decomposing operators that
//! have push equivalents. Source operators (scan, expand, join) stay pull-based
//! and get wrapped in [`OperatorSource`](super::source::OperatorSource).
//!
//! This enables the documented push-based execution model without modifying
//! the planner, which continues to emit pull-based operator trees.

use super::chunk::DataChunk;
use super::operators::push::FilterPredicate;
use super::operators::{
    AggregatePushOperator, DistinctPushOperator, FilterPushOperator, LimitPushOperator,
    SkipPushOperator, SortPushOperator, SortedProjectPushOperator,
};
use super::operators::{
    DistinctOperator, EmptyOperator, FilterOperator, HashAggregateOperator, LimitOperator,
    Operator, OperatorError, Predicate, ProjectOperator, SkipOperator, SortOperator,
};
use super::pipeline::PushOperator;

// -------------------------------------------------------------------------
// Type adapters (bridge pull types to push types)
// -------------------------------------------------------------------------

/// Adapts a pull-based [`Predicate`] to the push [`FilterPredicate`] trait.
pub struct PredicateAdapter(pub Box<dyn Predicate>);

impl FilterPredicate for PredicateAdapter {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        self.0.evaluate(chunk, row)
    }

    fn evaluate_batch(&self, chunk: &DataChunk) -> Result<super::SelectionVector, OperatorError> {
        self.0.evaluate_batch(chunk)
    }
}

/// Converts a pull-based sort key to the push-based equivalent.
///
/// Both types have identical fields but are separate types in separate modules.
pub(crate) fn convert_sort_key(
    pull: &super::operators::SortKey,
) -> super::operators::push::SortKey {
    use super::operators::{NullOrder, SortDirection};
    super::operators::push::SortKey {
        column: pull.column,
        direction: match pull.direction {
            SortDirection::Ascending => super::operators::push::SortDirection::Ascending,
            SortDirection::Descending => super::operators::push::SortDirection::Descending,
        },
        null_order: match pull.null_order {
            NullOrder::NullsFirst => super::operators::push::NullOrder::First,
            NullOrder::NullsLast => super::operators::push::NullOrder::Last,
        },
    }
}

// -------------------------------------------------------------------------
// Pipeline converter
// -------------------------------------------------------------------------

/// Converts a pull-based operator tree into a source operator and a chain of push operators.
///
/// Walks the tree from the root, decomposing operators that have push equivalents
/// (Filter, Sort, Aggregate, Limit, Distinct). Stops at source operators
/// (scan, expand, join, etc.) which stay pull-based.
///
/// Returns `(source, push_ops)` where:
/// - `source` is the deepest non-convertible operator (pull-based)
/// - `push_ops` is the chain of push operators in pipeline order (source-first)
///
/// If the root operator has no push equivalent (e.g., a bare scan), returns
/// an empty `push_ops` vec.
pub fn convert_to_pipeline(
    root: Box<dyn Operator>,
) -> (Box<dyn Operator>, Vec<Box<dyn PushOperator>>) {
    let mut push_ops: Vec<Box<dyn PushOperator>> = Vec::new();
    let source = decompose_recursive(root, &mut push_ops);
    // Push ops are collected root-first (outermost first), reverse for pipeline order
    push_ops.reverse();
    (source, push_ops)
}

/// Converts a pull-based operator tree into a push pipeline with memory-aware spilling.
///
/// When `memory_ctx` is `Some`, Sort and Aggregate operators are created as their
/// spillable variants that register with the `BufferManager` and spill based on
/// system memory pressure. When `memory_ctx` is `None`, delegates to
/// [`convert_to_pipeline`] (non-spillable operators).
#[cfg(feature = "spill")]
pub fn convert_to_pipeline_with_memory(
    root: Box<dyn Operator>,
    memory_ctx: Option<super::memory::OperatorMemoryContext>,
) -> (Box<dyn Operator>, Vec<Box<dyn PushOperator>>) {
    // The statement's context, passed by the session; the ambient planning
    // scope (patch 9) is captured by the pull operators at construction.
    let Some(ctx) = memory_ctx else {
        return convert_to_pipeline(root);
    };
    let mut push_ops: Vec<Box<dyn PushOperator>> = Vec::new();
    let source = decompose_recursive_memory(root, &mut push_ops, &ctx);
    push_ops.reverse();
    (source, push_ops)
}

/// A skip as a push operator over what `decompose` makes of its input, so a
/// sort, grouping or distinct below it runs (and spills) in the pipeline; it
/// sits after them, where their order is final, as a limit does. With nothing
/// convertible below, the skip stays a pull operator over its source.
fn decompose_skip(
    op: Box<dyn Operator>,
    push_ops: &mut Vec<Box<dyn PushOperator>>,
    decompose: impl FnOnce(Box<dyn Operator>, &mut Vec<Box<dyn PushOperator>>) -> Box<dyn Operator>,
) -> Box<dyn Operator> {
    let skip = op
        .into_any()
        .downcast::<SkipOperator>()
        .expect("name() returned 'Skip' but downcast failed");
    let (child, count) = skip.into_parts();
    let below = push_ops.len();
    push_ops.push(Box::new(SkipPushOperator::new(count)));
    let source = decompose(child, push_ops);
    if push_ops.len() == below + 1 {
        push_ops.pop();
        return Box::new(SkipOperator::new(source, count));
    }
    source
}

/// A projection that finishes the sort below it
/// ([`ProjectOperator::finishing_a_sort`]) as one push operator with that sort,
/// so the sort runs (and spills) in the pipeline. Over a sort that stays a pull
/// operator (a top-k) it stays one too, and so does every other projection.
fn decompose_project(
    op: Box<dyn Operator>,
    push_ops: &mut Vec<Box<dyn PushOperator>>,
    decompose: impl FnOnce(Box<dyn Operator>, &mut Vec<Box<dyn PushOperator>>) -> Box<dyn Operator>,
) -> Box<dyn Operator> {
    let mut project = op
        .into_any()
        .downcast::<ProjectOperator>()
        .expect("name() returned 'Project' but downcast failed");
    if !project.finishes_a_sort() {
        return project;
    }
    let sort = project.replace_child(Box::new(EmptyOperator::new(Vec::new())));
    let at = push_ops.len();
    let source = decompose(sort, push_ops);
    if push_ops.len() == at {
        project.replace_child(source);
        return project;
    }
    // A decomposition pushes itself before its input: the sort is at `at`
    let sort = push_ops.remove(at);
    push_ops.insert(at, Box::new(SortedProjectPushOperator::new(sort, *project)));
    source
}

/// A profiled operator (`PROFILE`) converted as the operator it wraps: what that becomes, a push
/// operator of the pipeline or a pull source, records into the same stats. A plain plan has none,
/// so this changes nothing of its conversion.
fn decompose_profiled(
    op: Box<dyn Operator>,
    push_ops: &mut Vec<Box<dyn PushOperator>>,
    decompose: impl FnOnce(Box<dyn Operator>, &mut Vec<Box<dyn PushOperator>>) -> Box<dyn Operator>,
) -> Box<dyn Operator> {
    let (inner, stats) = op
        .into_any()
        .downcast::<super::profile::ProfiledOperator>()
        .expect("is_profiled() returned true but the downcast failed")
        .into_parts();
    let at = push_ops.len();
    let source = decompose(inner, push_ops);
    if push_ops.len() == at {
        // It stayed a pull operator, over its own converted input
        return Box::new(super::profile::ProfiledOperator::new(source, stats));
    }
    // It became the push operator at `at` (a decomposition pushes itself before its input)
    let pushed = push_ops.remove(at);
    push_ops.insert(
        at,
        Box::new(super::profile::ProfiledPushOperator::new(pushed, stats)),
    );
    source
}

/// The input of a projection that stays a pull operator, which stays one too: the sort or top-k
/// below its LIMIT and SKIP goes on in a spilling sort once the statement's memory refuses it.
#[cfg(feature = "spill")]
fn with_a_spilling_sort(
    op: Box<dyn Operator>,
    ctx: &super::memory::OperatorMemoryContext,
) -> Box<dyn Operator> {
    if op.is_profiled() {
        let (inner, stats) = op
            .into_any()
            .downcast::<super::profile::ProfiledOperator>()
            .expect("is_profiled() returned true but the downcast failed")
            .into_parts();
        let inner = with_a_spilling_sort(inner, ctx);
        return Box::new(super::profile::ProfiledOperator::new(inner, stats));
    }
    match op.name() {
        "Limit" => {
            let limit = op
                .into_any()
                .downcast::<LimitOperator>()
                .expect("name() returned 'Limit' but downcast failed");
            let runs_input_to_the_end = limit.runs_input_to_the_end();
            let (child, count) = limit.into_parts();
            let limit = LimitOperator::new(with_a_spilling_sort(child, ctx), count);
            Box::new(if runs_input_to_the_end {
                limit.running_its_input_to_the_end()
            } else {
                limit
            })
        }
        "Skip" => {
            let skip = op
                .into_any()
                .downcast::<SkipOperator>()
                .expect("name() returned 'Skip' but downcast failed");
            let (child, count) = skip.into_parts();
            Box::new(SkipOperator::new(with_a_spilling_sort(child, ctx), count))
        }
        "Sort" => {
            let sort = op
                .into_any()
                .downcast::<SortOperator>()
                .expect("name() returned 'Sort' but downcast failed");
            Box::new(sort.with_spill_fallback(ctx.clone()))
        }
        // It stays a pull operator there too, and gets the same fallback.
        "TopK" => decompose_recursive_memory(op, &mut Vec::new(), ctx),
        _ => op,
    }
}

/// Recursively decomposes operators with memory-aware spillable variants.
#[cfg(feature = "spill")]
fn decompose_recursive_memory(
    op: Box<dyn Operator>,
    push_ops: &mut Vec<Box<dyn PushOperator>>,
    ctx: &super::memory::OperatorMemoryContext,
) -> Box<dyn Operator> {
    use super::operators::{SpillableAggregatePushOperator, SpillableSortPushOperator};

    if op.is_profiled() {
        return decompose_profiled(op, push_ops, |inner, push_ops| {
            decompose_recursive_memory(inner, push_ops, ctx)
        });
    }
    match op.name() {
        "Filter" => {
            let any = op.into_any();
            let filter = any
                .downcast::<FilterOperator>()
                .expect("name() returned 'Filter' but downcast failed");
            let (child, predicate) = filter.into_parts();
            push_ops.push(Box::new(FilterPushOperator::new(Box::new(
                PredicateAdapter(predicate),
            ))));
            decompose_recursive_memory(child, push_ops, ctx)
        }
        "Sort" => {
            let any = op.into_any();
            let sort = any
                .downcast::<SortOperator>()
                .expect("name() returned 'Sort' but downcast failed");
            let temporal = sort.temporal();
            let (child, sort_keys, output_width) = sort.into_parts();
            let push_keys: Vec<_> = sort_keys.iter().map(convert_sort_key).collect();
            let mut push_sort =
                SpillableSortPushOperator::with_memory_context(push_keys, ctx.clone())
                    .with_temporal(temporal);
            if let Some(width) = output_width {
                push_sort = push_sort.with_output_width(width);
            }
            push_ops.push(Box::new(push_sort));
            decompose_recursive_memory(child, push_ops, ctx)
        }
        "TopK" => {
            // It stays a pull operator, and goes on in the spilling sort of its keys once its
            // heap outgrows the statement's memory.
            let any = op.into_any();
            let top = *any
                .downcast::<super::operators::TopKOperator>()
                .expect("name() returned 'TopK' but downcast failed");
            let temporal = top.temporal();
            let output_width = top.output_width();
            let push_keys: Vec<_> = top.sort_keys().iter().map(convert_sort_key).collect();
            let ctx = ctx.clone();
            Box::new(top.with_spill_fallback(Box::new(move || {
                let mut sort = SpillableSortPushOperator::with_memory_context(push_keys, ctx)
                    .with_temporal(temporal);
                if let Some(width) = output_width {
                    sort = sort.with_output_width(width);
                }
                Box::new(sort) as Box<dyn PushOperator>
            })))
        }
        "HashAggregate" => {
            let any = op.into_any();
            let agg = any
                .downcast::<HashAggregateOperator>()
                .expect("name() returned 'HashAggregate' but downcast failed");
            let temporal = agg.temporal();
            let (child, group_columns, aggregates) = agg.into_parts();
            push_ops.push(Box::new(
                SpillableAggregatePushOperator::with_memory_context(
                    group_columns,
                    aggregates,
                    ctx.clone(),
                )
                .with_temporal(temporal),
            ));
            decompose_recursive_memory(child, push_ops, ctx)
        }
        "Limit" => {
            let any = op.into_any();
            let limit = any
                .downcast::<LimitOperator>()
                .expect("name() returned 'Limit' but downcast failed");
            // A limit over a write stays a source: see `decompose_recursive`.
            if limit.runs_input_to_the_end() {
                return limit;
            }
            let (child, count) = limit.into_parts();
            push_ops.push(Box::new(LimitPushOperator::new(count)));
            decompose_recursive_memory(child, push_ops, ctx)
        }
        "Skip" => decompose_skip(op, push_ops, |child, push_ops| {
            decompose_recursive_memory(child, push_ops, ctx)
        }),
        "Project" => {
            let mut project = op
                .into_any()
                .downcast::<ProjectOperator>()
                .expect("name() returned 'Project' but downcast failed");
            if project.finishes_a_sort() {
                return decompose_project(project, push_ops, |child, push_ops| {
                    decompose_recursive_memory(child, push_ops, ctx)
                });
            }
            if matches!(project.child_name(), "Limit" | "Skip" | "Sort" | "TopK") {
                let input = project.replace_child(Box::new(EmptyOperator::new(Vec::new())));
                project.replace_child(with_a_spilling_sort(input, ctx));
            }
            project
        }
        "Distinct" => {
            let any = op.into_any();
            let distinct = any
                .downcast::<DistinctOperator>()
                .expect("name() returned 'Distinct' but downcast failed");
            let temporal = distinct.temporal();
            let (child, columns) = distinct.into_parts();
            let push_distinct = if let Some(cols) = columns {
                DistinctPushOperator::on_columns(cols)
            } else {
                DistinctPushOperator::new()
            }
            .with_temporal(temporal);
            push_ops.push(Box::new(push_distinct));
            decompose_recursive_memory(child, push_ops, ctx)
        }
        _ => op,
    }
}

/// Recursively decomposes operators, collecting push equivalents.
///
/// Uses `name()` to identify the operator type, then `into_any()` + downcast
/// to decompose it into child + push operator.
fn decompose_recursive(
    op: Box<dyn Operator>,
    push_ops: &mut Vec<Box<dyn PushOperator>>,
) -> Box<dyn Operator> {
    if op.is_profiled() {
        return decompose_profiled(op, push_ops, decompose_recursive);
    }
    match op.name() {
        "Filter" => {
            let any = op.into_any();
            let filter = any
                .downcast::<FilterOperator>()
                .expect("name() returned 'Filter' but downcast failed");
            let (child, predicate) = filter.into_parts();
            push_ops.push(Box::new(FilterPushOperator::new(Box::new(
                PredicateAdapter(predicate),
            ))));
            decompose_recursive(child, push_ops)
        }
        // A projection stays a pull operator, the source of what is above it,
        // unless it finishes a sort.
        "Project" => decompose_project(op, push_ops, decompose_recursive),
        "Sort" => {
            let any = op.into_any();
            let sort = any
                .downcast::<SortOperator>()
                .expect("name() returned 'Sort' but downcast failed");
            let temporal = sort.temporal();
            let (child, sort_keys, output_width) = sort.into_parts();
            let push_keys: Vec<_> = sort_keys.iter().map(convert_sort_key).collect();
            let mut push_sort = SortPushOperator::new(push_keys).with_temporal(temporal);
            if let Some(width) = output_width {
                push_sort = push_sort.with_output_width(width);
            }
            push_ops.push(Box::new(push_sort));
            decompose_recursive(child, push_ops)
        }
        "HashAggregate" => {
            let any = op.into_any();
            let agg = any
                .downcast::<HashAggregateOperator>()
                .expect("name() returned 'HashAggregate' but downcast failed");
            let temporal = agg.temporal();
            let (child, group_columns, aggregates) = agg.into_parts();
            push_ops.push(Box::new(
                AggregatePushOperator::new(group_columns, aggregates).with_temporal(temporal),
            ));
            decompose_recursive(child, push_ops)
        }
        "Limit" => {
            let any = op.into_any();
            let limit = any
                .downcast::<LimitOperator>()
                .expect("name() returned 'Limit' but downcast failed");
            // A limit over a write runs its input to the end, which a push
            // limit cannot: once it has its rows, the pipeline stops reading
            // the source. It stays a source, pulled to its end.
            if limit.runs_input_to_the_end() {
                return limit;
            }
            let (child, count) = limit.into_parts();
            push_ops.push(Box::new(LimitPushOperator::new(count)));
            decompose_recursive(child, push_ops)
        }
        "Skip" => decompose_skip(op, push_ops, decompose_recursive),
        "Distinct" => {
            let any = op.into_any();
            let distinct = any
                .downcast::<DistinctOperator>()
                .expect("name() returned 'Distinct' but downcast failed");
            let temporal = distinct.temporal();
            let (child, columns) = distinct.into_parts();
            let push_distinct = if let Some(cols) = columns {
                DistinctPushOperator::on_columns(cols)
            } else {
                DistinctPushOperator::new()
            }
            .with_temporal(temporal);
            push_ops.push(Box::new(push_distinct));
            decompose_recursive(child, push_ops)
        }
        // Not convertible: this is a source operator (scan, expand, join, etc.)
        _ => op,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::operators::{OperatorResult, SortKey};
    use grafeo_common::types::LogicalType;

    /// A trivial predicate that always returns true (for testing decomposition only).
    struct AlwaysTruePredicate;

    impl Predicate for AlwaysTruePredicate {
        fn evaluate(&self, _chunk: &DataChunk, _row: usize) -> Result<bool, OperatorError> {
            Ok(true)
        }
    }

    /// A minimal test operator that produces one chunk.
    struct TestScanOperator {
        emitted: bool,
    }

    impl TestScanOperator {
        fn new() -> Self {
            Self { emitted: false }
        }
    }

    impl Operator for TestScanOperator {
        fn next(&mut self) -> OperatorResult {
            if self.emitted {
                return Ok(None);
            }
            self.emitted = true;
            let mut col = crate::execution::vector::ValueVector::with_type(LogicalType::Int64);
            col.push_int64(1);
            col.push_int64(2);
            col.push_int64(3);
            Ok(Some(DataChunk::new(vec![col])))
        }

        fn reset(&mut self) {
            self.emitted = false;
        }

        fn name(&self) -> &'static str {
            "TestScan"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// A test operator that produces one chunk: nodes 7, 8 and 9 with the
    /// sort keys 3, 1 and 2 in a second column.
    struct NodesWithKeys {
        emitted: bool,
    }

    impl Operator for NodesWithKeys {
        fn next(&mut self) -> OperatorResult {
            if self.emitted {
                return Ok(None);
            }
            self.emitted = true;
            let mut builder = crate::execution::chunk::DataChunkBuilder::new(&[
                LogicalType::Node,
                LogicalType::Int64,
            ]);
            for (id, key) in [(7_u64, 3_i64), (8, 1), (9, 2)] {
                builder
                    .column_mut(0)
                    .unwrap()
                    .push_node_id(grafeo_common::types::NodeId::new(id));
                builder.column_mut(1).unwrap().push_int64(key);
                builder.advance_row();
            }
            Ok(Some(builder.finish()))
        }

        fn reset(&mut self) {
            self.emitted = false;
        }

        fn name(&self) -> &'static str {
            "NodesWithKeys"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// The nodes of [`NodesWithKeys`] sorted by their key, which the sort
    /// drops: like `RETURN n ORDER BY n.key`.
    fn nodes_sorted_by_a_dropped_key() -> Box<dyn Operator> {
        let scan = Box::new(NodesWithKeys { emitted: false });
        Box::new(SortOperator::new(scan, vec![SortKey::ascending(1)]).with_output_width(1))
    }

    /// Runs a converted pipeline and returns the node IDs it produces, after
    /// checking that each chunk holds one node column.
    fn run_for_node_ids(
        source: Box<dyn Operator>,
        push_ops: Vec<Box<dyn PushOperator>>,
    ) -> Vec<u64> {
        use crate::execution::pipeline::Pipeline;
        use crate::execution::sink::CollectorSink;
        use crate::execution::source::OperatorSource;

        let source = Box::new(OperatorSource::new(source));
        let mut pipeline = Pipeline::new(source, push_ops, Box::new(CollectorSink::new()));
        pipeline.execute().unwrap();
        let collector = pipeline
            .into_sink()
            .into_any()
            .downcast::<CollectorSink>()
            .unwrap();
        let mut ids = Vec::new();
        for chunk in collector.into_chunks() {
            assert_eq!(chunk.column_count(), 1);
            let nodes = chunk.column(0).unwrap();
            assert_eq!(nodes.data_type(), &LogicalType::Node);
            ids.extend(
                chunk
                    .selected_indices()
                    .map(|row| nodes.get_node_id(row).unwrap().as_u64()),
            );
        }
        ids
    }

    /// A sort that drops its trailing sort-key columns becomes a push sort
    /// like any other (so it can spill), and returns only the leading column,
    /// still a node column, in the order of the dropped key.
    #[test]
    fn convert_sort_that_drops_columns_produces_one_push_op() {
        let (source, push_ops) = convert_to_pipeline(nodes_sorted_by_a_dropped_key());
        assert_eq!(source.name(), "NodesWithKeys");
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Sort"));
        assert_eq!(run_for_node_ids(source, push_ops), [8, 9, 7]);
    }

    /// With a memory context the same sort is the spillable push sort.
    #[test]
    #[cfg(feature = "spill")]
    fn convert_sort_that_drops_columns_with_memory_produces_a_spillable_sort() {
        use crate::execution::memory::OperatorMemoryContext;
        use crate::execution::spill::SpillManager;
        use grafeo_common::memory::buffer::BufferManager;
        use std::sync::Arc;

        let temp_dir = tempfile::TempDir::new().unwrap();
        let context = OperatorMemoryContext::new(BufferManager::with_budget(1024 * 1024))
            .with_spill_manager(Some(Arc::new(SpillManager::new(temp_dir.path()).unwrap())));
        let (source, push_ops) =
            convert_to_pipeline_with_memory(nodes_sorted_by_a_dropped_key(), Some(context));
        assert_eq!(source.name(), "NodesWithKeys");
        assert_eq!(push_ops.len(), 1);
        assert_eq!(push_ops[0].name(), "SpillableSortPush");
        assert_eq!(run_for_node_ids(source, push_ops), [8, 9, 7]);
    }

    #[test]
    fn convert_bare_scan_produces_empty_pipeline() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let (source, push_ops) = convert_to_pipeline(scan);
        assert!(push_ops.is_empty());
        assert_eq!(source.name(), "TestScan");
    }

    #[test]
    fn convert_filter_scan_produces_one_push_op() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let predicate: Box<dyn Predicate> = Box::new(AlwaysTruePredicate);
        let filter: Box<dyn Operator> = Box::new(FilterOperator::new(scan, predicate));

        let (source, push_ops) = convert_to_pipeline(filter);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 1);
        assert_eq!(push_ops.len(), 1);
        // Push operators have their own naming convention
        assert!(
            push_ops[0].name().contains("Filter"),
            "expected filter push op, got {}",
            push_ops[0].name()
        );
    }

    #[test]
    fn convert_limit_filter_scan_produces_two_push_ops() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let predicate: Box<dyn Predicate> = Box::new(AlwaysTruePredicate);
        let filter: Box<dyn Operator> = Box::new(FilterOperator::new(scan, predicate));
        let limit: Box<dyn Operator> = Box::new(LimitOperator::new(filter, 10));

        let (source, push_ops) = convert_to_pipeline(limit);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 2);
        // Pipeline order: filter first, then limit
        assert!(push_ops[0].name().contains("Filter"));
        assert!(push_ops[1].name().contains("Limit"));
    }

    /// A limit over a write runs its input to the end, so it stays the
    /// source: a push limit would stop the pipeline at its last row.
    #[test]
    fn a_limit_running_its_input_to_the_end_stays_a_source() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let limit = LimitOperator::new(scan, 0).running_its_input_to_the_end();
        let predicate: Box<dyn Predicate> = Box::new(AlwaysTruePredicate);
        let filter: Box<dyn Operator> = Box::new(FilterOperator::new(Box::new(limit), predicate));

        let (source, push_ops) = convert_to_pipeline(filter);
        assert_eq!(source.name(), "Limit");
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Filter"));
    }

    #[test]
    fn convert_sort_scan_produces_one_push_op() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let keys = vec![SortKey::ascending(0)];
        let sort: Box<dyn Operator> = Box::new(SortOperator::new(scan, keys));

        let (source, push_ops) = convert_to_pipeline(sort);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Sort"));
    }

    #[test]
    fn convert_aggregate_scan_produces_one_push_op() {
        use crate::execution::operators::{AggregateExpr, AggregateFunction};

        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let aggregates = vec![AggregateExpr {
            function: AggregateFunction::Count,
            column: None,
            column2: None,
            distinct: false,
            alias: None,
            percentile: None,
            separator: None,
            keep_nulls: false,
            rdf_literals: false,
            temporal: grafeo_common::types::TemporalComparison::TypesApart,
        }];
        let agg: Box<dyn Operator> = Box::new(HashAggregateOperator::new(
            scan,
            vec![],
            aggregates,
            vec![LogicalType::Int64],
        ));

        let (source, push_ops) = convert_to_pipeline(agg);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Aggregate"));
    }

    #[test]
    fn convert_distinct_scan_produces_one_push_op() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let distinct: Box<dyn Operator> = Box::new(DistinctOperator::new(scan));

        let (source, push_ops) = convert_to_pipeline(distinct);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Distinct"));
    }

    #[test]
    fn convert_distinct_on_columns_scan() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let distinct: Box<dyn Operator> = Box::new(DistinctOperator::on_columns(scan, vec![0]));

        let (source, push_ops) = convert_to_pipeline(distinct);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Distinct"));
    }

    #[test]
    fn convert_deep_pipeline_sort_filter_limit() {
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let predicate: Box<dyn Predicate> = Box::new(AlwaysTruePredicate);
        let filter: Box<dyn Operator> = Box::new(FilterOperator::new(scan, predicate));
        let keys = vec![SortKey::ascending(0)];
        let sort: Box<dyn Operator> = Box::new(SortOperator::new(filter, keys));
        let limit: Box<dyn Operator> = Box::new(LimitOperator::new(sort, 5));

        let (source, push_ops) = convert_to_pipeline(limit);
        assert_eq!(source.name(), "TestScan");
        assert_eq!(push_ops.len(), 3);
        // Pipeline order: filter, sort, limit (source-first)
        assert!(push_ops[0].name().contains("Filter"));
        assert!(push_ops[1].name().contains("Sort"));
        assert!(push_ops[2].name().contains("Limit"));
    }

    #[test]
    fn pipeline_roundtrip_produces_correct_results() {
        use crate::execution::pipeline::Pipeline;
        use crate::execution::sink::CollectorSink;
        use crate::execution::source::OperatorSource;

        // Build: Scan -> Filter(always true) -> Sort(col 0 ASC)
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let predicate: Box<dyn Predicate> = Box::new(AlwaysTruePredicate);
        let filter: Box<dyn Operator> = Box::new(FilterOperator::new(scan, predicate));
        let keys = vec![SortKey::ascending(0)];
        let sort: Box<dyn Operator> = Box::new(SortOperator::new(filter, keys));

        // Convert to pipeline
        let (source, push_ops) = convert_to_pipeline(sort);
        assert_eq!(push_ops.len(), 2); // Filter + Sort

        // Execute the pipeline
        let source = Box::new(OperatorSource::new(source));
        let collector = CollectorSink::new();
        let mut pipeline = Pipeline::new(source, push_ops, Box::new(collector));
        pipeline.execute().unwrap();

        // Extract results
        let sink_box = pipeline.into_sink();
        let any_sink: Box<dyn std::any::Any> = sink_box.into_any();
        let collector = any_sink.downcast::<CollectorSink>().unwrap();
        assert_eq!(collector.row_count(), 3);
    }

    #[test]
    fn predicate_adapter_delegates_correctly() {
        let mut col = crate::execution::vector::ValueVector::with_type(LogicalType::Int64);
        col.push_int64(42);
        let chunk = DataChunk::new(vec![col]);

        let adapter = PredicateAdapter(Box::new(AlwaysTruePredicate));
        assert!(adapter.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn convert_sort_key_maps_directions() {
        use crate::execution::operators::{NullOrder, SortDirection};

        use crate::execution::operators::push::{
            NullOrder as PushNullOrder, SortDirection as PushSortDirection,
        };

        let asc = super::convert_sort_key(&SortKey {
            column: 3,
            direction: SortDirection::Ascending,
            null_order: NullOrder::NullsFirst,
        });
        assert_eq!(asc.column, 3);
        assert_eq!(asc.direction, PushSortDirection::Ascending);
        assert_eq!(asc.null_order, PushNullOrder::First);

        let desc = super::convert_sort_key(&SortKey {
            column: 7,
            direction: SortDirection::Descending,
            null_order: NullOrder::NullsLast,
        });
        assert_eq!(desc.column, 7);
        assert_eq!(desc.direction, PushSortDirection::Descending);
        assert_eq!(desc.null_order, PushNullOrder::Last);
    }

    #[test]
    fn test_distinct_on_columns_pipeline_execution() {
        use crate::execution::pipeline::Pipeline;
        use crate::execution::sink::CollectorSink;

        // Build: Scan -> Distinct(on column 0)
        let scan: Box<dyn Operator> = Box::new(TestScanOperator::new());
        let distinct: Box<dyn Operator> = Box::new(DistinctOperator::on_columns(scan, vec![0]));

        let (source, push_ops) = convert_to_pipeline(distinct);
        assert_eq!(push_ops.len(), 1);
        assert!(push_ops[0].name().contains("Distinct"));

        // Execute the pipeline and verify results
        let source = Box::new(crate::execution::source::OperatorSource::new(source));
        let collector = CollectorSink::new();
        let mut pipeline = Pipeline::new(source, push_ops, Box::new(collector));
        pipeline.execute().unwrap();

        let sink_box = pipeline.into_sink();
        let any_sink: Box<dyn std::any::Any> = sink_box.into_any();
        let collector = any_sink.downcast::<CollectorSink>().unwrap();
        // TestScan produces [1, 2, 3], all distinct, so 3 rows
        assert_eq!(collector.row_count(), 3);
    }

    #[test]
    fn test_unrecognized_operator_stays_as_source() {
        /// A custom operator with an unrecognized name.
        struct CustomJoinOperator;

        impl Operator for CustomJoinOperator {
            fn next(&mut self) -> OperatorResult {
                Ok(None)
            }

            fn reset(&mut self) {}

            fn name(&self) -> &'static str {
                "CustomNestedLoopJoin"
            }

            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
                self
            }
        }

        let join: Box<dyn Operator> = Box::new(CustomJoinOperator);
        let (source, push_ops) = convert_to_pipeline(join);
        assert_eq!(source.name(), "CustomNestedLoopJoin");
        assert!(
            push_ops.is_empty(),
            "unrecognized operator should produce no push ops"
        );
    }

    /// A sort below a projection that stays a pull operator (a RETURN over `ORDER BY ... SKIP ...
    /// LIMIT`, #890): it sorts in memory, and goes on in a spilling sort where the statement's
    /// memory ends. The same operators with room for every row are the oracle.
    #[cfg(feature = "spill")]
    mod a_sort_that_goes_on_in_a_spilling_one {
        use std::sync::Arc;

        use grafeo_common::memory::buffer::BufferManager;
        use grafeo_common::types::{LogicalType, Value};

        use super::super::*;
        use crate::execution::memory::{self, OperatorMemoryContext, StatementMemory};
        use crate::execution::operators::{OperatorResult, SortKey, TopKOperator};
        use crate::execution::spill::SpillManager;
        use crate::execution::vector::ValueVector;

        const ROWS: usize = 20_000;
        const LIMIT: usize = 1 << 20;

        /// Rows of a key of 100 values, the row's number and a text of `text` bytes, in chunks of
        /// 1,024. The chunk of row `fails_at` is an error.
        struct Tied {
            next: usize,
            text: usize,
            fails_at: usize,
        }

        impl Operator for Tied {
            fn next(&mut self) -> OperatorResult {
                if self.next >= ROWS {
                    return Ok(None);
                }
                let end = (self.next + 1024).min(ROWS);
                if (self.next..end).contains(&self.fails_at) {
                    return Err(OperatorError::Execution("the input fails".to_string()));
                }
                let mut columns = [
                    ValueVector::with_type(LogicalType::Int64),
                    ValueVector::with_type(LogicalType::Int64),
                    ValueVector::with_type(LogicalType::String),
                ];
                for i in self.next..end {
                    columns[0].push_int64(i64::try_from(i * 7919 % 100).unwrap());
                    columns[1].push_int64(i64::try_from(i).unwrap());
                    columns[2].push_string("x".repeat(self.text));
                }
                self.next = end;
                Ok(Some(DataChunk::new(columns.into())))
            }

            fn reset(&mut self) {
                self.next = 0;
            }

            fn name(&self) -> &'static str {
                "Tied"
            }

            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
                self
            }
        }

        fn sort_of(text: usize, fails_at: usize) -> SortOperator {
            let input = Tied {
                next: 0,
                text,
                fails_at,
            };
            SortOperator::new(Box::new(input), vec![SortKey::descending(0)])
        }

        fn sort() -> SortOperator {
            sort_of(8, usize::MAX)
        }

        /// The first two columns of `input`, swapped.
        fn swapped(input: Box<dyn Operator>) -> Box<dyn Operator> {
            Box::new(ProjectOperator::select_columns(
                input,
                vec![1, 0],
                vec![LogicalType::Int64, LogicalType::Int64],
            ))
        }

        fn skip(input: Box<dyn Operator>, count: usize) -> Box<dyn Operator> {
            Box::new(SkipOperator::new(input, count))
        }

        fn limit(input: Box<dyn Operator>, count: usize) -> Box<dyn Operator> {
            Box::new(LimitOperator::new(input, count))
        }

        /// The rows `op` still gives, up to its first error.
        fn rows(op: &mut dyn Operator) -> Result<Vec<Vec<Value>>, OperatorError> {
            let mut rows = Vec::new();
            while let Some(chunk) = op.next()? {
                for row in chunk.selected_indices() {
                    let columns = chunk.columns().iter();
                    rows.push(columns.map(|c| c.get_value(row).unwrap()).collect());
                }
            }
            Ok(rows)
        }

        /// A statement of `limit` bytes with a directory to spill in.
        struct Statement {
            ctx: OperatorMemoryContext,
            spill: Arc<SpillManager>,
            _dir: tempfile::TempDir,
        }

        impl Statement {
            fn of(limit: usize) -> Self {
                let dir = tempfile::TempDir::new().unwrap();
                let spill = Arc::new(SpillManager::new(dir.path()).unwrap());
                let ctx = OperatorMemoryContext::new(BufferManager::with_budget(256 << 20))
                    .with_query_limit(limit)
                    .with_spill_manager(Some(Arc::clone(&spill)));
                Self {
                    ctx,
                    spill,
                    _dir: dir,
                }
            }

            /// What `build` makes under the statement's memory.
            fn plan<T>(&self, build: impl FnOnce() -> T) -> T {
                let _scope = memory::enter(StatementMemory::Budgeted(self.ctx.clone()));
                build()
            }

            fn sort(&self, text: usize, fails_at: usize) -> SortOperator {
                self.plan(|| sort_of(text, fails_at))
                    .with_spill_fallback(self.ctx.clone())
            }
        }

        #[test]
        fn below_a_projection_it_spills_and_stays_a_pull_operator() {
            let cases: [(&str, fn() -> Box<dyn Operator>); 7] = [
                ("sort", || swapped(Box::new(sort()))),
                ("skip", || swapped(skip(Box::new(sort()), ROWS - 10))),
                ("limit", || swapped(limit(Box::new(sort()), 5))),
                ("limit and skip", || {
                    swapped(limit(skip(Box::new(sort()), 17), 5000))
                }),
                ("limit running its input to the end", || {
                    let limit = LimitOperator::new(Box::new(sort()), 3000);
                    swapped(Box::new(limit.running_its_input_to_the_end()))
                }),
                ("dropped key", || {
                    let sort = sort().with_output_width(2);
                    swapped(skip(Box::new(sort), 100))
                }),
                ("top-k", || {
                    let input = Tied {
                        next: 0,
                        text: 8,
                        fails_at: usize::MAX,
                    };
                    let keys = vec![SortKey::descending(0)];
                    swapped(Box::new(TopKOperator::new(Box::new(input), keys, ROWS - 9)))
                }),
            ];
            for (what, build) in cases {
                let statement = Statement::of(LIMIT);
                let (mut source, push_ops) = convert_to_pipeline_with_memory(
                    statement.plan(build),
                    Some(statement.ctx.clone()),
                );
                assert_eq!((source.name(), push_ops.len()), ("Project", 0), "{what}");
                let got = rows(&mut *source).unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(got, rows(&mut *build()).unwrap(), "{what}");
                assert!(statement.spill.rows_read_back() > 0, "{what}: it spilled");
                drop(source);
                assert_eq!(statement.spill.active_file_count(), 0, "{what}");
            }
        }

        /// Equal keys keep the order they came in, those from before the change and those from
        /// after it; and the chunks it held fill the spilling sort's runs, not one run each.
        #[test]
        fn ties_keep_the_input_order_across_the_change() {
            let statement = Statement::of(LIMIT);
            let mut spilling = statement.sort(8, usize::MAX);
            let first = spilling.next().unwrap().unwrap();
            assert_eq!(first.row_count(), 2048, "a batch, not the whole sort");
            let runs = statement.spill.active_file_count();
            assert!((2..8).contains(&runs), "{runs} runs for 20 chunks");
            assert!(spilling.profile_note().unwrap().starts_with("spilled "));
            spilling.reset();
            assert_eq!(rows(&mut spilling).unwrap(), rows(&mut sort()).unwrap());
        }

        #[test]
        fn a_first_chunk_past_the_limit_spills() {
            let statement = Statement::of(256 << 10);
            let mut spilling = statement.sort(300, usize::MAX);
            assert_eq!(
                rows(&mut spilling).unwrap(),
                rows(&mut sort_of(300, usize::MAX)).unwrap()
            );
        }

        /// A reader that stops early, a LIMIT, and an input that fails after the change leave no
        /// file.
        #[test]
        fn no_file_stays_when_it_ends_early() {
            let statement = Statement::of(LIMIT);
            let mut spilling = statement.sort(8, usize::MAX);
            assert!(spilling.next().unwrap().is_some());
            assert!(statement.spill.active_file_count() > 0);
            drop(spilling);
            assert_eq!(statement.spill.active_file_count(), 0, "dropped");

            let mut failing = statement.sort(8, ROWS - 1);
            let error = failing.next().expect_err("its input fails");
            assert!(error.to_string().contains("the input fails"), "{error}");
            assert_eq!(statement.spill.active_file_count(), 0, "failed");
        }

        /// A subquery runs its sort once per row: each run spills again, also after one that was
        /// not read to its end.
        #[test]
        fn a_second_run_spills_again() {
            let statement = Statement::of(LIMIT);
            let want = rows(&mut sort()).unwrap();
            let mut spilling = statement.sort(8, usize::MAX);
            for run in 0..3 {
                let read = statement.spill.rows_read_back();
                assert_eq!(rows(&mut spilling).unwrap(), want, "run {run}");
                assert!(statement.spill.rows_read_back() > read, "run {run}");
                spilling.reset();
                assert!(spilling.next().unwrap().is_some());
                spilling.reset();
                assert_eq!(statement.spill.active_file_count(), 0, "run {run}");
            }
        }

        /// With room for every row it writes nothing, and without a directory to spill in it is
        /// refused at the query memory limit.
        #[test]
        fn it_spills_only_past_the_limit_and_only_with_a_directory() {
            let roomy = Statement::of(64 << 20);
            let mut in_memory = roomy.sort(8, usize::MAX);
            assert_eq!(rows(&mut in_memory).unwrap(), rows(&mut sort()).unwrap());
            assert_eq!(roomy.spill.rows_read_back(), 0);
            assert_eq!(in_memory.profile_note(), None);

            let mut statement = Statement::of(LIMIT);
            statement.ctx = statement.ctx.with_spill_manager(None);
            let refused = rows(&mut statement.sort(8, usize::MAX)).expect_err("no directory");
            assert!(refused.to_string().contains("GRAFEO-S001"), "{refused}");
        }
    }

    /// SKIP in the pipeline: a skip over a sort, a grouping or a distinct runs
    /// as a push skip after them, so the sort spills. The pull tree's rows are
    /// the oracle.
    #[cfg(feature = "spill")]
    mod skip {
        use std::sync::Arc;

        use grafeo_common::memory::buffer::BufferManager;
        use grafeo_common::types::{LogicalType, TemporalComparison, Value};

        use super::super::*;
        use crate::execution::memory::OperatorMemoryContext;
        use crate::execution::operators::{
            AggregateExpr, AggregateFunction, OperatorResult, SortKey,
        };
        use crate::execution::pipeline::Pipeline;
        use crate::execution::sink::CollectorSink;
        use crate::execution::source::OperatorSource;
        use crate::execution::spill::SpillManager;
        use crate::execution::vector::ValueVector;

        const ROWS: usize = 20_000;

        /// `total` integers, `value(i)` for row `i`, in chunks of 1,024.
        struct Numbers {
            total: usize,
            next: usize,
            value: fn(usize) -> i64,
        }

        impl Operator for Numbers {
            fn next(&mut self) -> OperatorResult {
                if self.next >= self.total {
                    return Ok(None);
                }
                let end = (self.next + 1024).min(self.total);
                let mut column = ValueVector::with_type(LogicalType::Int64);
                for i in self.next..end {
                    column.push_int64((self.value)(i));
                }
                self.next = end;
                Ok(Some(DataChunk::new(vec![column])))
            }

            fn reset(&mut self) {
                self.next = 0;
            }

            fn name(&self) -> &'static str {
                "Numbers"
            }

            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
                self
            }
        }

        fn numbers(value: fn(usize) -> i64) -> Box<dyn Operator> {
            Box::new(Numbers {
                total: ROWS,
                next: 0,
                value,
            })
        }

        /// A permutation of `0..ROWS`.
        fn shuffled(i: usize) -> i64 {
            i64::try_from(i * 7919 % ROWS).unwrap()
        }

        /// `0..100`, each 200 times.
        fn repeated(i: usize) -> i64 {
            i64::try_from(i * 7919 % 100).unwrap()
        }

        fn sorted() -> Box<dyn Operator> {
            Box::new(SortOperator::new(
                numbers(shuffled),
                vec![SortKey::descending(0)],
            ))
        }

        fn distinct() -> Box<dyn Operator> {
            Box::new(DistinctOperator::new(numbers(repeated)))
        }

        fn grouped() -> Box<dyn Operator> {
            let count = AggregateExpr {
                function: AggregateFunction::Count,
                column: None,
                column2: None,
                distinct: false,
                alias: None,
                percentile: None,
                separator: None,
                keep_nulls: false,
                rdf_literals: false,
                temporal: TemporalComparison::TypesApart,
            };
            Box::new(HashAggregateOperator::new(
                numbers(repeated),
                vec![0],
                vec![count],
                vec![LogicalType::Int64, LogicalType::Int64],
            ))
        }

        fn skip(input: Box<dyn Operator>, count: usize) -> Box<dyn Operator> {
            Box::new(SkipOperator::new(input, count))
        }

        fn limit(input: Box<dyn Operator>, count: usize) -> Box<dyn Operator> {
            Box::new(LimitOperator::new(input, count))
        }

        fn rows_of(chunk: &DataChunk, rows: &mut Vec<Vec<Value>>) {
            for row in chunk.selected_indices() {
                rows.push(
                    (0..chunk.column_count())
                        .map(|column| {
                            chunk
                                .column(column)
                                .and_then(|values| values.get_value(row))
                                .unwrap_or(Value::Null)
                        })
                        .collect(),
                );
            }
        }

        /// The pull tree's rows: the oracle.
        fn pulled(mut op: Box<dyn Operator>) -> Vec<Vec<Value>> {
            let mut rows = Vec::new();
            while let Some(chunk) = op.next().unwrap() {
                rows_of(&chunk, &mut rows);
            }
            rows
        }

        /// The converted tree's rows, its push operators' names and the rows
        /// its merges read back from spill files (none unless it spilled),
        /// under a 256 KiB statement cap with a spill directory.
        fn pushed(op: Box<dyn Operator>) -> (Vec<Vec<Value>>, Vec<&'static str>, u64) {
            let dir = tempfile::TempDir::new().unwrap();
            let spill = Arc::new(SpillManager::new(dir.path()).unwrap());
            let ctx = OperatorMemoryContext::new(BufferManager::with_budget(256 << 20))
                .with_query_limit(256 << 10)
                .with_spill_manager(Some(Arc::clone(&spill)));
            let (source, push_ops) = convert_to_pipeline_with_memory(op, Some(ctx));
            let names = push_ops.iter().map(|op| op.name()).collect();
            let mut pipeline = Pipeline::new(
                Box::new(OperatorSource::new(source)),
                push_ops,
                Box::new(CollectorSink::new()),
            );
            pipeline.execute().unwrap();
            let collector = pipeline
                .into_sink()
                .into_any()
                .downcast::<CollectorSink>()
                .unwrap();
            let mut rows = Vec::new();
            for chunk in collector.into_chunks() {
                rows_of(&chunk, &mut rows);
            }
            (rows, names, spill.rows_read_back())
        }

        /// A sort under SKIP, with and without a LIMIT above, spills past the
        /// statement's cap and gives the pull tree's rows; without a memory
        /// context its whole output is one chunk, which the skip cuts too.
        #[test]
        fn a_sort_under_skip_spills_and_answers_as_pulled() {
            let cases: [(&str, fn() -> Box<dyn Operator>); 2] = [
                ("skip", || skip(sorted(), ROWS - 10)),
                ("skip and limit", || limit(skip(sorted(), 17), 5)),
            ];
            for (what, build) in cases {
                let (rows, names, spilled) = pushed(build());
                assert_eq!(rows, pulled(build()), "{what}");
                assert!(names.contains(&"SkipPush"), "{what}: {names:?}");
                assert!(spilled > 0, "{what}: the sort spilled");
                let (source, push_ops) = convert_to_pipeline(build());
                let mut pipeline = Pipeline::new(
                    Box::new(OperatorSource::new(source)),
                    push_ops,
                    Box::new(CollectorSink::new()),
                );
                pipeline.execute().unwrap();
                let collector = pipeline
                    .into_sink()
                    .into_any()
                    .downcast::<CollectorSink>()
                    .unwrap();
                let mut unspilled = Vec::new();
                for chunk in collector.into_chunks() {
                    rows_of(&chunk, &mut unspilled);
                }
                assert_eq!(unspilled, pulled(build()), "{what}, in memory");
            }
        }

        /// SKIP 0, and SKIP at or past the row count, with and without a
        /// LIMIT, give the pull tree's rows.
        #[test]
        fn skip_zero_and_skip_at_or_past_the_end_answer_as_pulled() {
            for count in [0, ROWS - 1, ROWS, ROWS + 1] {
                for with_limit in [false, true] {
                    let build = || {
                        let skipped = skip(sorted(), count);
                        if with_limit {
                            limit(skipped, 3)
                        } else {
                            skipped
                        }
                    };
                    let (rows, _, _) = pushed(build());
                    let want = pulled(build());
                    assert_eq!(rows, want, "skip {count}, limit {with_limit}");
                }
            }
        }

        /// SKIP over a distinct and over a grouping runs after them in the
        /// pipeline and gives the pull tree's rows.
        #[test]
        fn skip_over_a_distinct_or_a_grouping_answers_as_pulled() {
            let cases: [(&str, fn() -> Box<dyn Operator>); 2] = [
                ("distinct", || skip(distinct(), 37)),
                ("grouping", || skip(grouped(), 37)),
            ];
            for (what, build) in cases {
                let (rows, names, _) = pushed(build());
                assert_eq!(rows, pulled(build()), "{what}");
                assert_eq!(rows.len(), 63, "{what}");
                assert!(names.contains(&"SkipPush"), "{what}: {names:?}");
            }
        }

        /// With nothing convertible below, a skip stays a pull operator over
        /// its source, as before; a limit above it still converts.
        #[test]
        fn a_skip_with_nothing_convertible_below_stays_pulled() {
            let (source, push_ops) = convert_to_pipeline(skip(numbers(shuffled), 5));
            assert_eq!(source.name(), "Skip");
            assert!(push_ops.is_empty());
            let (source, push_ops) = convert_to_pipeline(limit(skip(numbers(shuffled), 5), 3));
            assert_eq!(source.name(), "Skip");
            assert_eq!(push_ops.len(), 1);
            assert_eq!(push_ops[0].name(), "LimitPush");

            let (rows, names, _) = pushed(skip(numbers(shuffled), 5));
            assert!(names.is_empty(), "{names:?}");
            assert_eq!(rows, pulled(skip(numbers(shuffled), 5)));
        }
    }
}
