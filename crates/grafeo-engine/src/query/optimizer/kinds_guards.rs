//! The early guard of a comparison that may raise under SQL/PGQ.
//!
//! In SQL/PGQ a comparison of two values of two kinds raises (22G04), so the comparison waits for
//! the checks written before it. Its guard, `OfTwoKinds(x, y) OR x < y`, cannot raise: it keeps
//! every row the comparison would raise on and drops only the rows the comparison drops without
//! an error (false or null). It also keeps every row a comparison written before it raises on
//! (`OfTwoKinds(a, b) OR OfTwoKinds(x, y) OR x < y`), so a row dropped early is one no earlier
//! check raises on; after a check that may raise otherwise (a division, a function) a comparison
//! gets no guard. Push-down moves the guard to where its values are bound, as GQL moves the
//! comparison, while the comparison stays in its written place.

//!
//! Only SQL/PGQ builds guards, so only a build with it has the passes that do; every build
//! recognizes a guard (see [`is_guard`]), which the push-down and the join search read. The
//! statement paths set [`EqualAcrossKinds::Raises`] only through
//! `QueryLanguage::equal_across_kinds` (the query processor and the session), which gives it to
//! SQL/PGQ alone and only with `sql-pgq`. A caller of `Optimizer::with_equal_across_kinds` that
//! sets it in a build without `sql-pgq` gets no guards: its comparisons stay in place, which is
//! slower and still correct.

#[cfg(feature = "sql-pgq")]
use std::collections::HashSet;

use crate::query::plan::{BinaryOp, LogicalExpression};
#[cfg(feature = "sql-pgq")]
use crate::query::plan::{FilterOp, LogicalOperator};

use super::reads_a_value;
#[cfg(feature = "sql-pgq")]
use super::{
    EqualAcrossKinds, Optimizer, cannot_raise, conjuncts, is_written_check, literals_of_one_kind,
};
#[cfg(feature = "sql-pgq")]
use crate::query::planner::lpg::seek::split_conjuncts;

/// Whether `op` may get a guard from [`add_kinds_guards`]: its filters hold two written checks or
/// more, reading two variables or more. A plan that may not is left as it is, without a rebuild
/// or a walk for idle guards.
#[cfg(feature = "sql-pgq")]
pub(super) fn may_guard(op: &LogicalOperator) -> bool {
    two_written_checks(op) && written_checks_read_two_variables(op)
}

/// Whether the written checks in the filters of `op` read two variables or more: a comparison
/// waits only behind a written check that reads a variable it does not (see [`reads_beyond`]).
#[cfg(feature = "sql-pgq")]
fn written_checks_read_two_variables(op: &LogicalOperator) -> bool {
    fn collect(op: &LogicalOperator, reads: &mut HashSet<String>) {
        if let LogicalOperator::Filter(filter) = op {
            for_each_conjunct(&filter.predicate, &mut |check| {
                if is_written_check(check) {
                    Optimizer::collect_variables(check, reads);
                }
            });
        }
        for child in op.children() {
            if reads.len() >= 2 {
                return;
            }
            collect(child, reads);
        }
    }
    let mut reads = HashSet::new();
    collect(op, &mut reads);
    reads.len() >= 2
}

/// Whether the filters of `op` hold two written checks or more: a comparison gets a guard only
/// behind a written check, so a plan with fewer is left as it is, without a rebuild.
#[cfg(feature = "sql-pgq")]
fn two_written_checks(op: &LogicalOperator) -> bool {
    fn count(op: &LogicalOperator, seen: &mut usize) {
        if let LogicalOperator::Filter(filter) = op {
            for_each_conjunct(&filter.predicate, &mut |check| {
                *seen += usize::from(is_written_check(check));
            });
        }
        for child in op.children() {
            if *seen >= 2 {
                return;
            }
            count(child, seen);
        }
    }
    let mut seen = 0;
    count(op, &mut seen);
    seen >= 2
}

/// Calls `f` on each conjunct of `predicate`'s `AND` chain.
#[cfg(feature = "sql-pgq")]
fn for_each_conjunct(predicate: &LogicalExpression, f: &mut impl FnMut(&LogicalExpression)) {
    match predicate {
        LogicalExpression::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            for_each_conjunct(left, f);
            for_each_conjunct(right, f);
        }
        check => f(check),
    }
}

/// `op` with the guard of each comparison that may raise under SQL/PGQ right after it, in every
/// filter, when a written check comes before it there or in a filter below (a property map the
/// pattern writes): only then does the comparison wait. Only a comparison at the top of a
/// filter's `AND` chain gets one: under an `OR` or a `NOT` a dropped row could be one the
/// expression keeps.
#[cfg(feature = "sql-pgq")]
pub(super) fn add_kinds_guards(op: LogicalOperator) -> LogicalOperator {
    let op = op.map_children(add_kinds_guards);
    let LogicalOperator::Filter(filter) = op else {
        return op;
    };
    let mut earlier = Some(Earlier::default());
    note_written_below(&filter.input, &mut earlier);
    let mut checks = Vec::new();
    for conjunct in conjuncts(filter.predicate) {
        let guard = earlier
            .as_ref()
            .filter(|earlier| earlier.written && reads_beyond(&earlier.reads, &conjunct))
            .and_then(|earlier| guard_of(&conjunct, &earlier.raising));
        note_written(&conjunct, &mut earlier);
        checks.push(conjunct);
        checks.extend(guard);
    }
    LogicalOperator::Filter(FilterOp {
        predicate: LogicalExpression::conjunction(checks).expect("a filter holds a check"),
        ..filter
    })
}

/// `op` without each guard that ends up beside its own comparison: in its filter, or under it
/// with only filters between, where it keeps nothing from the comparison (and would stand
/// between a pinned read and its scan).
#[cfg(feature = "sql-pgq")]
pub(super) fn drop_idle_guards(op: LogicalOperator) -> LogicalOperator {
    if holds_a_guard(&op) {
        drop_guards_under(op, &[])
    } else {
        op
    }
}

/// Whether a filter in `op` holds a guard.
#[cfg(feature = "sql-pgq")]
fn holds_a_guard(op: &LogicalOperator) -> bool {
    let mut held = false;
    if let LogicalOperator::Filter(filter) = op {
        for_each_conjunct(&filter.predicate, &mut |check| held |= is_guard(check));
    }
    held || op.children().into_iter().any(holds_a_guard)
}

/// `op` without the guards of `above`, the comparisons of the filters right above it, and
/// without those idle in it.
#[cfg(feature = "sql-pgq")]
fn drop_guards_under(op: LogicalOperator, above: &[LogicalExpression]) -> LogicalOperator {
    let LogicalOperator::Filter(filter) = op else {
        return op.map_children(|child| drop_guards_under(child, &[]));
    };
    let (all, input) = into_its_guard(conjuncts(filter.predicate), *filter.input);
    let mut compared = above.to_vec();
    compared.extend(
        all.iter()
            .filter(|conjunct| is_plain_comparison(conjunct))
            .cloned(),
    );
    let kept: Vec<_> = all
        .into_iter()
        .filter(|conjunct| {
            guarded(conjunct).is_none_or(|comparison| {
                !compared
                    .iter()
                    .any(|other| same_comparison(other, comparison))
            })
        })
        .collect();
    let input = drop_guards_under(input, &compared);
    match LogicalExpression::conjunction(kept) {
        Some(predicate) => LogicalOperator::Filter(FilterOp {
            predicate,
            input: Box::new(input),
            pushdown_hint: filter.pushdown_hint,
        }),
        None => input,
    }
}

/// `checks` over `input`, with the comparison whose guard ends the filter right below moved
/// into the guard's place, when what runs before the guard there is shape (label checks, a
/// cycle's closing check), true or false and never null, and no written check comes before the
/// comparison in `checks`: the comparison then meets the rows it met above, one filter fewer.
#[cfg(feature = "sql-pgq")]
fn into_its_guard(
    mut checks: Vec<LogicalExpression>,
    input: LogicalOperator,
) -> (Vec<LogicalExpression>, LogicalOperator) {
    // A filter with a hint (an intersection's closing check, a key read) holds what it holds.
    let LogicalOperator::Filter(below) = input else {
        return (checks, input);
    };
    if below.pushdown_hint.is_some() {
        return (checks, LogicalOperator::Filter(below));
    }
    let mut under = conjuncts(below.predicate);
    let settles = under.split_last().and_then(|(last, before)| {
        let comparison = guarded(last)?;
        let shape = before
            .iter()
            .all(|check| !is_written_check(check) && !is_guard(check));
        let at = checks
            .iter()
            .position(|check| same_comparison(check, comparison))?;
        // A written check before the comparison here stayed in place: moved down, the
        // comparison would run before it. No such check leaves a guard made today (what stays in
        // place, a volatile call or a subquery, may raise, so `note_written` makes no guard after
        // it); this keeps the order should one ever be allowed.
        let first_here = checks[..at].iter().all(|check| !is_written_check(check));
        (shape && first_here).then_some(at)
    });
    if let Some(at) = settles {
        let comparison = checks.remove(at);
        *under.last_mut().expect("a guard ends it") = comparison;
    }
    let below = LogicalOperator::Filter(FilterOp {
        predicate: LogicalExpression::conjunction(under).expect("a filter holds a check"),
        ..below
    });
    (checks, below)
}

/// The written checks before a comparison: whether there is one, and what keeps the rows they
/// may raise on (`OfTwoKinds` of each comparison that may raise). `None` once one may raise in a
/// way no guard keeps.
#[cfg(feature = "sql-pgq")]
#[derive(Default)]
struct Earlier {
    written: bool,
    /// The variables the written checks read.
    reads: HashSet<String>,
    raising: Vec<LogicalExpression>,
}

/// Whether the written checks before `comparison` read a variable it does not: only then can
/// its guard run before them. Checks of its own variables run where it does, in written order.
#[cfg(feature = "sql-pgq")]
fn reads_beyond(earlier: &HashSet<String>, comparison: &LogicalExpression) -> bool {
    let mut reads = HashSet::new();
    Optimizer::collect_variables(comparison, &mut reads);
    !earlier.is_subset(&reads)
}

/// Adds `check` to `earlier`, when it is a written check.
#[cfg(feature = "sql-pgq")]
fn note_written(check: &LogicalExpression, earlier: &mut Option<Earlier>) {
    let Some(noted) = earlier else {
        return;
    };
    if !is_written_check(check) {
        return;
    }
    noted.written = true;
    Optimizer::collect_variables(check, &mut noted.reads);
    if cannot_raise(check, EqualAcrossKinds::Raises) {
        return;
    }
    match check {
        LogicalExpression::Binary { left, op, right }
            if is_comparison(*op) && is_plain(left) && is_plain(right) =>
        {
            noted.raising.push(of_two_kinds(left, right));
        }
        _ => *earlier = None,
    }
}

/// Adds the written checks of the filters in `op` to `earlier`.
#[cfg(feature = "sql-pgq")]
fn note_written_below(op: &LogicalOperator, earlier: &mut Option<Earlier>) {
    if let LogicalOperator::Filter(filter) = op {
        let mut checks = Vec::new();
        split_conjuncts(&filter.predicate, &mut checks);
        for check in checks {
            note_written(check, earlier);
        }
    }
    for child in op.children() {
        note_written_below(child, earlier);
    }
}

#[cfg(feature = "sql-pgq")]
fn of_two_kinds(left: &LogicalExpression, right: &LogicalExpression) -> LogicalExpression {
    LogicalExpression::Binary {
        left: Box::new(left.clone()),
        op: BinaryOp::OfTwoKinds,
        right: Box::new(right.clone()),
    }
}

/// The guard of `conjunct`, when it is a comparison of two values that may raise, keeping the
/// rows `raising` (the checks written before it) may raise on as well.
#[cfg(feature = "sql-pgq")]
fn guard_of(
    conjunct: &LogicalExpression,
    raising: &[LogicalExpression],
) -> Option<LogicalExpression> {
    let LogicalExpression::Binary { left, op, right } = conjunct else {
        return None;
    };
    if !is_comparison(*op) || !is_plain(left) || !is_plain(right) {
        return None;
    }
    if literals_of_one_kind(left, right) {
        return None;
    }
    // An equality of two values that vary is a join key: the value join answers as the
    // comparison of every pair does, and needs the equality where the join is.
    let constant = |expr: &LogicalExpression| {
        matches!(
            expr,
            LogicalExpression::Literal(_) | LogicalExpression::Parameter(_)
        )
    };
    if *op == BinaryOp::Eq && !constant(left) && !constant(right) {
        return None;
    }
    let kinds = raising
        .iter()
        .fold(of_two_kinds(left, right), |kinds, earlier| {
            LogicalExpression::Binary {
                left: Box::new(kinds),
                op: BinaryOp::Or,
                right: Box::new(earlier.clone()),
            }
        });
    Some(LogicalExpression::Binary {
        left: Box::new(kinds),
        op: BinaryOp::Or,
        right: Box::new(conjunct.clone()),
    })
}

/// Whether `expr` is the guard of a comparison (see [`add_kinds_guards`]): it cannot raise.
pub(super) fn is_guard(expr: &LogicalExpression) -> bool {
    guarded(expr).is_some()
}

/// The comparison `expr` guards, when it is a guard.
pub(super) fn guarded(expr: &LogicalExpression) -> Option<&LogicalExpression> {
    let LogicalExpression::Binary {
        left: kinds,
        op: BinaryOp::Or,
        right: comparison,
    } = expr
    else {
        return None;
    };
    // No language writes `OfTwoKinds`: only `guard_of` builds this shape.
    if !only_kinds(kinds) {
        return None;
    }
    is_plain_comparison(comparison).then_some(comparison.as_ref())
}

/// Whether `expr` is `OfTwoKinds`, or an `OR` of those.
fn only_kinds(expr: &LogicalExpression) -> bool {
    match expr {
        LogicalExpression::Binary {
            op: BinaryOp::OfTwoKinds,
            ..
        } => true,
        LogicalExpression::Binary {
            left,
            op: BinaryOp::Or,
            right,
        } => only_kinds(left) && only_kinds(right),
        _ => false,
    }
}

/// Whether `expr` compares two plain values: the comparison a guard keeps.
fn is_plain_comparison(expr: &LogicalExpression) -> bool {
    matches!(expr, LogicalExpression::Binary { left, op, right }
        if is_comparison(*op) && is_plain(left) && is_plain(right))
}

/// Whether `a` and `b` are the same comparison of plain values, the comparison a guard keeps.
pub(super) fn same_comparison(a: &LogicalExpression, b: &LogicalExpression) -> bool {
    match (a, b) {
        (
            LogicalExpression::Binary {
                left: a_left,
                op: a_op,
                right: a_right,
            },
            LogicalExpression::Binary {
                left: b_left,
                op: b_op,
                right: b_right,
            },
        ) => a_op == b_op && same_plain(a_left, b_left) && same_plain(a_right, b_right),
        _ => false,
    }
}

fn same_plain(a: &LogicalExpression, b: &LogicalExpression) -> bool {
    use LogicalExpression::{Id, Literal, Parameter, Property};
    match (a, b) {
        (
            Property {
                variable: a_variable,
                property: a_property,
            },
            Property {
                variable: b_variable,
                property: b_property,
            },
        ) => a_variable == b_variable && a_property == b_property,
        (Parameter(a), Parameter(b)) | (Id(a), Id(b)) => a == b,
        (Literal(x), Literal(y)) if x == y => true,
        // A literal NaN, `id(v)` as a call, a search call: rare, compared in full.
        _ => {
            std::mem::discriminant(a) == std::mem::discriminant(b)
                && format!("{a:?}") == format!("{b:?}")
        }
    }
}

fn is_comparison(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
    )
}

/// A value whose reading cannot raise and that holds no comparison of its own: a property,
/// `id(variable)`, a literal or a parameter (a list or map value makes the guard keep the row).
fn is_plain(expr: &LogicalExpression) -> bool {
    !matches!(expr, LogicalExpression::List(_)) && reads_a_value(expr)
}
