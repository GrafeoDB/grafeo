//! The operators a statement's plan would run, as data for tests of plan
//! shapes (feature `testing-physical-shape`): such a test asserts operator
//! kinds and index names, never `EXPLAIN`'s text.
//!
//! A shape is taken where `EXPLAIN` plans the statement
//! ([`Session::physical_shape`](crate::Session::physical_shape) says what that
//! leaves out). The calling thread asks for one with `capture`, and the
//! `EXPLAIN` paths hand their plan to `record` while it does.

use std::cell::RefCell;

use grafeo_common::utils::error::Result;

use super::plan::LogicalOperator;
use super::profile::{ProfileEntry, ProfileNode, build_profile_tree};

/// The operators of a statement's plan, as a tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalShape {
    root: ShapeNode,
}

/// One operator of a [`PhysicalShape`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeNode {
    kind_name: String,
    index_name: Option<String>,
    absorbed: Vec<String>,
    children: Vec<ShapeNode>,
}

impl PhysicalShape {
    /// The operator that gives the statement's result.
    #[must_use]
    pub fn root(&self) -> &ShapeNode {
        &self.root
    }

    /// Every operator, each before the ones it reads from.
    #[must_use]
    pub fn nodes(&self) -> Vec<&ShapeNode> {
        fn visit<'a>(node: &'a ShapeNode, nodes: &mut Vec<&'a ShapeNode>) {
            nodes.push(node);
            for child in &node.children {
                visit(child, nodes);
            }
        }
        let mut nodes = Vec::new();
        visit(&self.root, &mut nodes);
        nodes
    }
}

impl ShapeNode {
    /// The operator's name, as `PROFILE` shows it (`Filter`, `NodeSeek`).
    #[must_use]
    pub fn kind_name(&self) -> &str {
        &self.kind_name
    }

    /// The property, text or vector index the operator reads, or its plan was
    /// made from: `Label:property`, `property` for an index on every label,
    /// and `A|B:property` for the indexes of several labels. `None` when it
    /// reads none.
    #[must_use]
    pub fn index_name(&self) -> Option<&str> {
        self.index_name.as_deref()
    }

    /// The names of the operators the plan ran as part of this one (the scan
    /// an index lookup replaced).
    #[must_use]
    pub fn absorbed(&self) -> &[String] {
        &self.absorbed
    }

    /// The operators it reads from.
    #[must_use]
    pub fn children(&self) -> &[ShapeNode] {
        &self.children
    }

    fn of(node: &ProfileNode) -> Self {
        Self {
            kind_name: node.name.clone(),
            index_name: node.index.clone(),
            absorbed: node.took.clone(),
            children: node.children.iter().map(Self::of).collect(),
        }
    }
}

/// What this thread asks for.
enum Capture {
    Off,
    Waiting,
    Taken(PhysicalShape),
}

thread_local! {
    static CAPTURE: RefCell<Capture> = const { RefCell::new(Capture::Off) };
}

/// Ends the capture when dropped, also during a panic.
struct End;

impl Drop for End {
    fn drop(&mut self) {
        CAPTURE.with(|capture| capture.replace(Capture::Off));
    }
}

/// Runs `explain` and gives the shape of the plan it recorded; `None` when it
/// planned nothing.
///
/// # Errors
///
/// The error of `explain`.
pub(crate) fn capture<T>(explain: impl FnOnce() -> Result<T>) -> Result<Option<PhysicalShape>> {
    CAPTURE.with(|capture| capture.replace(Capture::Waiting));
    let _end = End;
    explain()?;
    Ok(
        match CAPTURE.with(|capture| capture.replace(Capture::Off)) {
            Capture::Taken(shape) => Some(shape),
            Capture::Off | Capture::Waiting => None,
        },
    )
}

/// Whether this thread asks for the shape of the plan it makes.
pub(crate) fn wanted() -> bool {
    CAPTURE.with(|capture| !matches!(*capture.borrow(), Capture::Off))
}

/// Records the shape of the plan of `root`, from the `entries` its planning
/// with profiling gave.
///
/// # Errors
///
/// As [`build_profile_tree`].
pub(crate) fn record(root: &LogicalOperator, entries: Vec<ProfileEntry>) -> Result<()> {
    let tree = build_profile_tree(root, entries)?;
    let shape = PhysicalShape {
        root: ShapeNode::of(&tree),
    };
    CAPTURE.with(|capture| capture.replace(Capture::Taken(shape)));
    Ok(())
}
