//! The cases: each checks one guarantee of a store behind the change set,
//! through `GraphBackend` and the read traits only.

use grafeo_common::change::{Before, DataOp, Table};
use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, PropertyKey, ReadView, Value};

use super::{
    Image, LABELS, Outcome, Reader, Rng, Store, Tx, apply_all, committed, committed_view, counts,
    counts_of, ensure, image, labels, next_epoch, ok, people, properties, random_write,
    reserve_edge, reserve_node, same,
};
use crate::graph::Direction;
use crate::graph::apply::{Applied, ApplyError, Writer};
use crate::graph::traits::{EdgeTypeFilter, FilteredHop, HopFrom};

/// The nodes and edges two images hold, without their problems.
fn data(
    image: &Image,
) -> (
    &std::collections::BTreeMap<u64, super::NodeView>,
    &std::collections::BTreeMap<u64, super::EdgeView>,
) {
    (&image.nodes, &image.edges)
}

/// Fails unless `found` holds the same nodes and edges as `expected`, and
/// every access path of `found` agrees.
fn same_data(found: &Image, expected: &Image, what: &str) -> Outcome {
    found.consistent(what)?;
    same(&data(found), &data(expected), what)
}

/// One write of every kind on [`People`](super::People): Jules is created
/// with an edge to Alix, Alix moves to Berlin, Gus loses his age and the
/// label `Employee`, Mia becomes a `Traveller` and then goes with her edge,
/// and the edge from Alix to Gus gets a new `since`.
fn every_op_kind<S: Store>(
    tx: &mut Tx<'_, S>,
    people: &super::People,
) -> Result<(NodeId, EdgeId), String> {
    let jules = tx.create_node(&["Person"], &[("name", Value::from("Jules"))])?;
    let jules_alix = tx.create_edge(
        jules,
        people.alix,
        "KNOWS",
        &[("since", Value::Int64(2088))],
    )?;
    tx.set_node(people.alix, "city", Value::from("Berlin"))?;
    tx.remove_node_value(people.gus, "age")?;
    tx.remove_label(people.gus, "Employee")?;
    tx.add_label(people.mia, "Traveller")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(2019))?;
    tx.remove_edge_value(people.gus_mia, "since")?;
    tx.delete_edge(people.gus_mia)?;
    tx.delete_node(people.mia)?;
    Ok((jules, jules_alix))
}

/// Checks that `image` shows what [`every_op_kind`] wrote.
fn shows_every_op_kind(
    image: &Image,
    people: &super::People,
    jules: NodeId,
    jules_alix: EdgeId,
) -> Outcome {
    image.has_node(jules, &["Person"], "name", Some(&Value::from("Jules")))?;
    image.has_node(
        people.alix,
        &["Person"],
        "city",
        Some(&Value::from("Berlin")),
    )?;
    image.has_node(people.gus, &["Person"], "age", None)?;
    ensure(!image.nodes.contains_key(&people.mia.as_u64()), || {
        "Mia is deleted".to_string()
    })?;
    ensure(!image.edges.contains_key(&people.gus_mia.as_u64()), || {
        "the edge to Mia is deleted".to_string()
    })?;
    same(
        &image
            .edges
            .get(&jules_alix.as_u64())
            .map(|edge| (edge.0, edge.1, edge.3.clone())),
        &Some((
            jules.as_u64(),
            people.alix.as_u64(),
            vec![("since".to_string(), Value::Int64(2088))],
        )),
        "Jules knows Alix",
    )?;
    same(
        &image
            .edges
            .get(&people.alix_gus.as_u64())
            .map(|edge| edge.3.clone()),
        &Some(vec![("since".to_string(), Value::Int64(2019))]),
        "the edge from Alix to Gus has its new since",
    )
}

/// A transaction sees each of its writes as it makes them; its commit makes
/// them what every later reader sees, through every access path.
pub(crate) fn each_op_is_seen_by_its_transaction_and_committed_by_stamp<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut tx = Tx::begin(&store, 10);
    let (jules, jules_alix) = every_op_kind(&mut tx, &people)?;
    let own = tx.view();
    own.consistent("the transaction's own view")?;
    shows_every_op_kind(&own, &people, jules, jules_alix)?;

    let epoch = tx.commit()?;
    let after = image(&store, Reader::At(epoch));
    same_data(
        &after,
        &own,
        "a reader at the commit epoch sees what the transaction saw",
    )?;
    let later = Tx::begin(&store, 11);
    same_data(&later.view(), &own, "a later transaction sees the commit")
}

/// A full rollback leaves the committed state as it was, for the
/// transaction's reads and everyone else's, through every access path.
pub(crate) fn undo_restores_the_committed_state<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut tx = Tx::begin(&store, 10);
    every_op_kind(&mut tx, &people)?;
    tx.roll_back()?;
    same_data(
        &committed(&store),
        &before,
        "the committed state after a rollback",
    )?;
    same_data(
        &Tx::begin(&store, 11).view(),
        &before,
        "a later transaction after a rollback",
    )
}

/// Rolling back to each savepoint, latest first, gives back what the
/// transaction saw when it took it; back at the first, the committed state.
pub(crate) fn a_savepoint_rollback_restores_each_tail<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut tx = Tx::begin(&store, 10);
    let mut marks = vec![(tx.mark(), tx.view())];

    let jules = tx.create_node(&["Person", "Traveller"], &[("name", Value::from("Jules"))])?;
    tx.create_edge(jules, people.alix, "KNOWS", &[])?;
    tx.set_node(people.alix, "city", Value::from("Berlin"))?;
    marks.push((tx.mark(), tx.view()));

    tx.add_label(people.mia, "City")?;
    tx.remove_label(people.gus, "Employee")?;
    tx.remove_node_value(people.alix, "age")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(2019))?;
    marks.push((tx.mark(), tx.view()));

    tx.delete_edge(people.gus_mia)?;
    tx.delete_node(people.mia)?;
    tx.set_node(jules, "city", Value::from("Paris"))?;

    for (stage, (mark, view)) in marks.into_iter().enumerate().rev() {
        tx.roll_back_to(mark)?;
        same_data(&tx.view(), &view, &format!("back at savepoint {stage}"))?;
    }
    tx.commit()?;
    same_data(
        &committed(&store),
        &before,
        "after rolling back everything and committing",
    )
}

/// A savepoint rollback keeps what the transaction wrote before the
/// savepoint, also for a value and a label it wrote again after it.
pub(crate) fn a_savepoint_rollback_keeps_the_transactions_own_value<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut tx = Tx::begin(&store, 10);
    tx.set_node(people.alix, "age", Value::Int64(3))?;
    tx.add_label(people.alix, "Traveller")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(2019))?;
    let mark = tx.mark();
    tx.set_node(people.alix, "age", Value::Int64(19))?;
    tx.set_node(people.alix, "age", Value::Int64(88))?;
    tx.remove_label(people.alix, "Traveller")?;
    tx.add_label(people.alix, "City")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(1988))?;
    tx.roll_back_to(mark)?;

    let own = tx.view();
    own.has_node(
        people.alix,
        &["Person", "Traveller"],
        "age",
        Some(&Value::Int64(3)),
    )?;
    same(
        &own.edges
            .get(&people.alix_gus.as_u64())
            .map(|edge| edge.3.clone()),
        &Some(vec![("since".to_string(), Value::Int64(2019))]),
        "the edge keeps the transaction's value",
    )?;
    let epoch = tx.commit()?;
    image(&store, Reader::At(epoch)).has_node(
        people.alix,
        &["Person", "Traveller"],
        "age",
        Some(&Value::Int64(3)),
    )
}

/// A node the transaction created and then deleted comes back, with its
/// labels and values, when it rolls back to a savepoint between the two.
pub(crate) fn a_node_created_and_deleted_in_one_transaction_comes_back_at_a_savepoint<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    people(&store)?;
    let mut tx = Tx::begin(&store, 10);
    let jules = tx.create_node(&["Person", "Traveller"], &[("name", Value::from("Jules"))])?;
    let mark = tx.mark();
    tx.delete_node(jules)?;
    ensure(!tx.view().nodes.contains_key(&jules.as_u64()), || {
        "Jules is deleted".to_string()
    })?;
    tx.roll_back_to(mark)?;
    tx.view().has_node(
        jules,
        &["Person", "Traveller"],
        "name",
        Some(&Value::from("Jules")),
    )?;
    let epoch = tx.commit()?;
    image(&store, Reader::At(epoch)).has_node(
        jules,
        &["Person", "Traveller"],
        "name",
        Some(&Value::from("Jules")),
    )
}

/// A detach delete (the node's edges first, then the node) is undone whole:
/// the node, its edges, both adjacencies and the label scans come back.
pub(crate) fn a_detach_delete_is_undone_with_its_edges<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut tx = Tx::begin(&store, 10);
    tx.detach_delete(people.gus)?;
    let own = tx.view();
    own.consistent("after the detach delete")?;
    ensure(
        own.edges.is_empty() && !own.nodes.contains_key(&people.gus.as_u64()),
        || format!("Gus and his edges are gone: {own:?}"),
    )?;
    tx.roll_back()?;
    same_data(
        &committed(&store),
        &before,
        "after undoing the detach delete",
    )
}

/// Each write reports what it replaced: nothing for a create, the old value
/// (or none) for a value, the label set before for a label op, the whole
/// entity for a delete.
pub(crate) fn before_images_describe_what_each_write_replaced<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut tx = Tx::begin(&store, 10);
    let before = |applied: Result<Applied, ApplyError>, what: &str| match applied {
        Ok(Applied::Changed { before, .. }) => Ok(before),
        other => Err(format!("{what}: expected a change, got {other:?}")),
    };
    let sorted_labels = |labels: &grafeo_common::change::Labels| {
        let mut names: Vec<String> = labels.iter().map(ToString::to_string).collect();
        names.sort();
        names
    };
    let sorted_properties = |values: &grafeo_common::change::Properties| {
        let mut pairs: Vec<(String, Value)> = values
            .iter()
            .map(|(key, value)| (key.as_str().to_string(), value.clone()))
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        pairs
    };

    let jules = NodeId::new(reserve_node(&store)?);
    let created = before(
        tx.apply(DataOp::CreateNode {
            id: jules,
            labels: labels(&["Person"]),
            properties: properties(&[("name", Value::from("Jules"))]),
        }),
        "create Jules",
    )?;
    same(&created, &Before::Absent, "a create replaced nothing")?;

    let city = before(
        tx.apply(DataOp::SetNodeProperty {
            id: people.alix,
            key: PropertyKey::new("city"),
            value: Value::from("Berlin"),
        }),
        "set Alix's city",
    )?;
    same(
        &city,
        &Before::Value(Some(Value::from("Amsterdam"))),
        "a set replaced the old value",
    )?;
    let new_key = before(
        tx.apply(DataOp::SetNodeProperty {
            id: people.mia,
            key: PropertyKey::new("city"),
            value: Value::from("Prague"),
        }),
        "set Mia's city",
    )?;
    same(
        &new_key,
        &Before::Value(None),
        "a set of a new key replaced no value",
    )?;
    let removed = before(
        tx.apply(DataOp::RemoveNodeProperty {
            id: people.gus,
            key: PropertyKey::new("age"),
        }),
        "remove Gus's age",
    )?;
    same(
        &removed,
        &Before::Value(Some(Value::Int64(3))),
        "a removal replaced the old value",
    )?;

    let added = before(
        tx.apply(DataOp::AddNodeLabel {
            id: people.alix,
            label: ArcStr::from("Traveller"),
        }),
        "add Traveller to Alix",
    )?;
    match &added {
        Before::Labels(labels) => same(
            &sorted_labels(labels),
            &vec!["Person".to_string()],
            "the labels before the add",
        )?,
        other => return Err(format!("a label add replaced {other:?}")),
    }
    let taken = before(
        tx.apply(DataOp::RemoveNodeLabel {
            id: people.gus,
            label: ArcStr::from("Employee"),
        }),
        "remove Employee from Gus",
    )?;
    match &taken {
        Before::Labels(labels) => same(
            &sorted_labels(labels),
            &vec!["Employee".to_string(), "Person".to_string()],
            "the labels before the removal",
        )?,
        other => return Err(format!("a label removal replaced {other:?}")),
    }

    let since = before(
        tx.apply(DataOp::SetEdgeProperty {
            id: people.alix_gus,
            key: PropertyKey::new("since"),
            value: Value::Int64(2019),
        }),
        "set the edge's since",
    )?;
    same(
        &since,
        &Before::Value(Some(Value::Int64(1988))),
        "an edge set replaced the old value",
    )?;
    let edge = before(
        tx.apply(DataOp::DeleteEdge { id: people.gus_mia }),
        "delete the edge to Mia",
    )?;
    match &edge {
        Before::Edge(image) => same(
            &(
                image.src,
                image.dst,
                image.edge_type.to_string(),
                sorted_properties(&image.properties),
            ),
            &(
                people.gus,
                people.mia,
                "KNOWS".to_string(),
                vec![("since".to_string(), Value::Int64(319))],
            ),
            "an edge delete replaced the whole edge",
        )?,
        other => return Err(format!("an edge delete replaced {other:?}")),
    }
    let node = before(
        tx.apply(DataOp::DeleteNode { id: people.mia }),
        "delete Mia",
    )?;
    match &node {
        Before::Node(image) => same(
            &(
                sorted_labels(&image.labels),
                sorted_properties(&image.properties),
            ),
            &(
                vec!["Person".to_string()],
                vec![
                    ("city".to_string(), Value::from("Prague")),
                    ("name".to_string(), Value::from("Mia")),
                ],
            ),
            "a node delete replaced the whole node, the transaction's own value included",
        ),
        other => Err(format!("a node delete replaced {other:?}")),
    }
}

/// A write that changes nothing (removing a value or label the entity does
/// not have, adding a label it has) is `Unchanged` for a transaction and an
/// immediate write, and changes nothing a reader sees.
pub(crate) fn writes_that_change_nothing_are_unchanged<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let no_ops = [
        DataOp::RemoveNodeProperty {
            id: people.mia,
            key: PropertyKey::new("age"),
        },
        DataOp::RemoveNodeLabel {
            id: people.alix,
            label: ArcStr::from("Employee"),
        },
        DataOp::AddNodeLabel {
            id: people.gus,
            label: ArcStr::from("Employee"),
        },
        DataOp::RemoveEdgeProperty {
            id: people.alix_gus,
            key: PropertyKey::new("weight"),
        },
    ];
    let mut tx = Tx::begin(&store, 10);
    for op in &no_ops {
        same(
            &tx.apply(op.clone()),
            &Ok(Applied::Unchanged),
            &format!("{op:?} in a transaction"),
        )?;
    }
    tx.commit()?;
    for op in &no_ops {
        for before_images in [true, false] {
            let writer = Writer::Immediate {
                epoch: next_epoch(&store),
                before_images,
            };
            same(
                &store.apply(op, writer),
                &Ok(Applied::Unchanged),
                &format!("{op:?} as {writer:?}"),
            )?;
        }
    }
    same_data(&committed(&store), &before, "nothing changed")
}

/// Replay is strict: a create at an id in use, a write to a missing entity,
/// removing what is not there, adding a label that is, and deleting a node
/// with edges are errors, and each leaves the store as it was.
pub(crate) fn replay_refuses_what_a_log_cannot_hold<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let missing = NodeId::new(people.mia.as_u64() + 1_000);
    let cases: Vec<(DataOp, fn(&ApplyError) -> bool)> = vec![
        (
            DataOp::CreateNode {
                id: people.gus,
                labels: labels(&["Person"]),
                properties: properties(&[]),
            },
            |error| matches!(error, ApplyError::Exists(_)),
        ),
        (
            DataOp::SetNodeProperty {
                id: missing,
                key: PropertyKey::new("name"),
                value: Value::from("Vincent"),
            },
            |error| matches!(error, ApplyError::Missing(_)),
        ),
        (
            DataOp::RemoveNodeProperty {
                id: people.mia,
                key: PropertyKey::new("age"),
            },
            |error| matches!(error, ApplyError::Missing(_)),
        ),
        (
            DataOp::RemoveNodeLabel {
                id: people.alix,
                label: ArcStr::from("Employee"),
            },
            |error| matches!(error, ApplyError::Missing(_)),
        ),
        (
            DataOp::AddNodeLabel {
                id: people.gus,
                label: ArcStr::from("Employee"),
            },
            |error| matches!(error, ApplyError::Exists(_)),
        ),
        (DataOp::DeleteNode { id: people.gus }, |error| {
            matches!(error, ApplyError::HasEdges(_))
        }),
        (
            DataOp::CreateEdge {
                id: EdgeId::new(reserve_edge(&store)?),
                src: people.alix,
                dst: missing,
                edge_type: ArcStr::from("KNOWS"),
                properties: properties(&[]),
            },
            |error| matches!(error, ApplyError::Missing(_)),
        ),
    ];
    for (op, expected) in cases {
        let applied = store.apply(
            &op,
            Writer::Replay {
                epoch: next_epoch(&store),
            },
        );
        ensure(matches!(&applied, Err(error) if expected(error)), || {
            format!("replay of {op:?} gave {applied:?}")
        })?;
        same_data(
            &committed(&store),
            &before,
            &format!("after the refused {op:?}"),
        )?;
    }
    Ok(())
}

/// A value or label write to a node or edge the writer cannot see (an id
/// never given out, one a commit deleted, a node another open transaction
/// created) changes nothing and adds no label or key name: `Unchanged` for
/// a transaction and an immediate write, `Missing` for replay. Every kind
/// of such write is refused alike: a new name or one in use, a set, a set
/// to null, a remove of what the entity had or of a name never used.
pub(crate) fn writes_to_what_the_writer_cannot_see_change_nothing<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut tx = Tx::begin(&store, 10);
    tx.delete_edge(people.gus_mia)?;
    tx.delete_node(people.mia)?;
    tx.commit()?;
    let mut open = Tx::begin(&store, 11);
    let jules = open.create_node(&["Person"], &[("name", Value::from("Jules"))])?;
    let never = NodeId::new(people.mia.as_u64() + 1_000);
    let never_edge = EdgeId::new(people.gus_mia.as_u64() + 1_000);
    let names = |store: &S| {
        let mut labels = ok(store.all_labels(), "all_labels");
        let mut keys = ok(store.all_property_keys(), "all_property_keys");
        labels.sort();
        keys.sort();
        (labels, keys)
    };
    let names_before = names(&store);
    let before = committed(&store);
    let node_ops = |id: NodeId| {
        let set = |key: &str, value: Value| DataOp::SetNodeProperty {
            id,
            key: PropertyKey::new(key),
            value,
        };
        let remove = |key: &str| DataOp::RemoveNodeProperty {
            id,
            key: PropertyKey::new(key),
        };
        let label = |label: &str, add: bool| {
            let label = ArcStr::from(label);
            if add {
                DataOp::AddNodeLabel { id, label }
            } else {
                DataOp::RemoveNodeLabel { id, label }
            }
        };
        vec![
            set("nickname", Value::from("Vince")),
            set("name", Value::from("Vincent")),
            set("name", Value::Null),
            remove("name"),
            remove("nickname"),
            label("Traveller", true),
            label("Person", true),
            label("Person", false),
            label("Traveller", false),
        ]
    };
    let edge_ops = |id: EdgeId| {
        vec![
            DataOp::SetEdgeProperty {
                id,
                key: PropertyKey::new("nickname"),
                value: Value::from("Vince"),
            },
            DataOp::SetEdgeProperty {
                id,
                key: PropertyKey::new("since"),
                value: Value::Int64(2019),
            },
            DataOp::RemoveEdgeProperty {
                id,
                key: PropertyKey::new("since"),
            },
        ]
    };
    // Jules is pending, which a replay never meets: no replay of his.
    let targets = [
        ("an id never given out", node_ops(never), true),
        ("a node a commit deleted", node_ops(people.mia), true),
        ("a node an open transaction created", node_ops(jules), false),
        ("an edge id never given out", edge_ops(never_edge), true),
        ("an edge a commit deleted", edge_ops(people.gus_mia), true),
    ];
    let mut transaction = 20;
    for (what, ops, replayed) in targets {
        for op in ops {
            transaction += 1;
            let mut tx = Tx::begin(&store, transaction);
            same(
                &tx.apply(op.clone()),
                &Ok(Applied::Unchanged),
                &format!("{op:?} on {what} in a transaction"),
            )?;
            tx.commit()?;
            for before_images in [true, false] {
                let writer = Writer::Immediate {
                    epoch: next_epoch(&store),
                    before_images,
                };
                same(
                    &store.apply(&op, writer),
                    &Ok(Applied::Unchanged),
                    &format!("{op:?} on {what} as {writer:?}"),
                )?;
            }
            if replayed {
                let applied = store.apply(
                    &op,
                    Writer::Replay {
                        epoch: next_epoch(&store),
                    },
                );
                ensure(matches!(applied, Err(ApplyError::Missing(_))), || {
                    format!("replay of {op:?} on {what} gave {applied:?}")
                })?;
            }
            same_data(
                &committed(&store),
                &before,
                &format!("after {op:?} on {what}"),
            )?;
        }
    }
    open.roll_back()?;
    same_data(&committed(&store), &before, "after the open transaction")?;
    same(&names(&store), &names_before, "no name was added")
}

/// A transaction that began before a node's delete committed still sees the
/// node, and its value and label writes to it apply (the engine's claims,
/// not the store, keep two writers of one entity apart); rolled back, they
/// leave the committed data as it was.
pub(crate) fn a_write_from_before_a_delete_applies_to_what_it_sees<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut early = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    tx.delete_edge(people.gus_mia)?;
    tx.delete_node(people.mia)?;
    tx.commit()?;
    let before = committed(&store);
    for op in [
        DataOp::SetNodeProperty {
            id: people.mia,
            key: PropertyKey::new("nickname"),
            value: Value::from("Mimi"),
        },
        DataOp::AddNodeLabel {
            id: people.mia,
            label: ArcStr::from("Traveller"),
        },
    ] {
        let applied = early.apply(op.clone());
        ensure(matches!(applied, Ok(Applied::Changed { .. })), || {
            format!("{op:?} from before the delete gave {applied:?}")
        })?;
    }
    same_data(&committed(&store), &before, "a committed reader")?;
    early.roll_back()?;
    same_data(&committed(&store), &before, "after the rollback")
}

/// A create at an id in use is refused with `Exists` by every writer, before
/// anything else is checked (an edge's missing end too), and changes nothing
/// and adds no label, key or edge type name.
pub(crate) fn a_create_at_an_id_in_use_changes_nothing<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let never = NodeId::new(people.mia.as_u64() + 1_000);
    let names = |store: &S| {
        let mut labels = ok(store.all_labels(), "all_labels");
        let mut keys = ok(store.all_property_keys(), "all_property_keys");
        let mut edge_types = ok(store.all_edge_types(), "all_edge_types");
        labels.sort();
        keys.sort();
        edge_types.sort();
        (labels, keys, edge_types)
    };
    let names_before = names(&store);
    let before = committed(&store);
    let edge = |dst: NodeId| DataOp::CreateEdge {
        id: people.alix_gus,
        src: people.alix,
        dst,
        edge_type: ArcStr::from("VISITED"),
        properties: properties(&[("nickname", Value::from("Vince"))]),
    };
    let ops = [
        DataOp::CreateNode {
            id: people.gus,
            labels: labels(&["Traveller"]),
            properties: properties(&[("nickname", Value::from("Vince"))]),
        },
        edge(people.mia),
        edge(never),
    ];
    let mut transaction = 20;
    for op in &ops {
        transaction += 1;
        let mut tx = Tx::begin(&store, transaction);
        let applied = tx.apply(op.clone());
        ensure(matches!(applied, Err(ApplyError::Exists(_))), || {
            format!("{op:?} in a transaction gave {applied:?}")
        })?;
        tx.roll_back()?;
        let writers = [
            Writer::Immediate {
                epoch: next_epoch(&store),
                before_images: true,
            },
            Writer::Immediate {
                epoch: next_epoch(&store),
                before_images: false,
            },
            Writer::Replay {
                epoch: next_epoch(&store),
            },
        ];
        for writer in writers {
            let applied = store.apply(op, writer);
            ensure(matches!(applied, Err(ApplyError::Exists(_))), || {
                format!("{op:?} as {writer:?} gave {applied:?}")
            })?;
        }
        same_data(&committed(&store), &before, &format!("after {op:?}"))?;
    }
    same(&names(&store), &names_before, "no name was added")
}

/// The committed transactions of a seeded workload, replayed into a new
/// store at their commit epochs, give the same data and counts as the live
/// store; the rolled-back ones and the undone savepoint tails leave no trace.
pub(crate) fn replay_rebuilds_what_live_commits_wrote<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    for seed in 1..=24 {
        let live = make();
        let mut rng = Rng::new(seed);
        let mut log: Vec<(EpochId, Vec<DataOp>)> = Vec::new();
        for transaction in 0..12_u64 {
            let mut tx = Tx::begin(&live, 100 + transaction);
            for step in 0..10 {
                if step == 5 && rng.below(3) == 0 {
                    let mark = tx.mark();
                    random_write(&mut tx, &mut rng)?;
                    random_write(&mut tx, &mut rng)?;
                    tx.roll_back_to(mark)?;
                }
                random_write(&mut tx, &mut rng)?;
            }
            if rng.below(4) == 0 {
                tx.roll_back()?;
            } else {
                let ops = tx.ops();
                let epoch = tx.commit()?;
                log.push((epoch, ops));
            }
        }

        let replayed = make();
        for (epoch, ops) in &log {
            apply_all(&replayed, ops, Writer::Replay { epoch: *epoch })?;
        }
        let what = |part: &str| format!("seed {seed}: {part}");
        same_data(
            &committed(&replayed),
            &committed(&live),
            &what("the replayed data"),
        )?;
        same(
            &replayed.committed_epoch(),
            &live.committed_epoch(),
            &what("the epoch"),
        )?;
        same(
            &counts(&replayed, &LABELS),
            &counts(&live, &LABELS),
            &what("the counts"),
        )?;
    }
    Ok(())
}

/// An immediate write commits as it applies: readers see it at its epoch,
/// it reports the before-image only when asked to, and the store's epoch
/// moves to it.
pub(crate) fn immediate_writes_commit_at_once<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let epoch = next_epoch(&store);
    let applied = store.apply(
        &DataOp::SetNodeProperty {
            id: people.alix,
            key: PropertyKey::new("city"),
            value: Value::from("Berlin"),
        },
        Writer::Immediate {
            epoch,
            before_images: true,
        },
    );
    ensure(
        matches!(&applied, Ok(Applied::Changed { before: Before::Value(Some(value)), .. }) if *value == Value::from("Amsterdam")),
        || format!("an immediate write with images gave {applied:?}"),
    )?;
    ensure(store.committed_epoch() >= epoch, || {
        "the store's epoch moved to the write".to_string()
    })?;
    image(&store, Reader::At(epoch)).has_node(
        people.alix,
        &["Person"],
        "city",
        Some(&Value::from("Berlin")),
    )?;

    let epoch = next_epoch(&store);
    let jules = NodeId::new(reserve_node(&store)?);
    let applied = store.apply(
        &DataOp::CreateNode {
            id: jules,
            labels: labels(&["Person"]),
            properties: properties(&[("name", Value::from("Jules"))]),
        },
        Writer::Immediate {
            epoch,
            before_images: false,
        },
    );
    same(
        &applied,
        &Ok(Applied::Committed),
        "an immediate write without images",
    )?;
    let after = image(&store, Reader::At(epoch));
    after.has_node(jules, &["Person"], "name", Some(&Value::from("Jules")))?;
    after.consistent("after the immediate writes")?;
    same(
        &counts(&store, &LABELS),
        &counts_of(&after, &LABELS),
        "the counts include the immediate writes",
    )
}

/// The same writes applied as immediate writes and replayed give the same
/// store.
pub(crate) fn immediate_writes_and_replay_agree<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let immediate = make();
    let replayed = make();
    let people_now = people(&immediate)?;
    people(&replayed)?;
    let jules = NodeId::new(reserve_node(&immediate)?);
    reserve_node(&replayed)?;
    let edge = EdgeId::new(reserve_edge(&immediate)?);
    reserve_edge(&replayed)?;
    let ops = vec![
        DataOp::CreateNode {
            id: jules,
            labels: labels(&["Person", "Traveller"]),
            properties: properties(&[("name", Value::from("Jules"))]),
        },
        DataOp::CreateEdge {
            id: edge,
            src: jules,
            dst: people_now.mia,
            edge_type: ArcStr::from("KNOWS"),
            properties: properties(&[("since", Value::Int64(2088))]),
        },
        DataOp::SetNodeProperty {
            id: people_now.alix,
            key: PropertyKey::new("city"),
            value: Value::from("Paris"),
        },
        DataOp::RemoveNodeLabel {
            id: people_now.gus,
            label: ArcStr::from("Employee"),
        },
        DataOp::DeleteEdge {
            id: people_now.alix_gus,
        },
        DataOp::DeleteNode {
            id: people_now.alix,
        },
    ];
    for op in &ops {
        let epoch = next_epoch(&immediate);
        immediate
            .apply(
                op,
                Writer::Immediate {
                    epoch,
                    before_images: true,
                },
            )
            .map_err(|error| format!("{op:?} immediate: {error:?}"))?;
        replayed
            .apply(op, Writer::Replay { epoch })
            .map_err(|error| format!("{op:?} replayed: {error:?}"))?;
    }
    same_data(
        &committed(&immediate),
        &committed(&replayed),
        "immediate writes and replay",
    )?;
    same(
        &counts(&immediate, &LABELS),
        &counts(&replayed, &LABELS),
        "their counts",
    )
}

/// Reserved ids are never given out again, also after the transaction that
/// used them rolled back, and a replayed create keeps the allocators above
/// its id.
pub(crate) fn reserved_ids_are_never_given_out_again<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    people(&store)?;
    let nodes = store
        .reserve_node_ids(3)
        .map_err(|error| format!("{error:?}"))?;
    let edges = store
        .reserve_edge_ids(2)
        .map_err(|error| format!("{error:?}"))?;
    let mut tx = Tx::begin(&store, 10);
    let node = NodeId::new(nodes.start);
    tx.change(DataOp::CreateNode {
        id: node,
        labels: labels(&["Person"]),
        properties: properties(&[]),
    })?;
    tx.change(DataOp::CreateEdge {
        id: EdgeId::new(edges.start),
        src: node,
        dst: node,
        edge_type: ArcStr::from("KNOWS"),
        properties: properties(&[]),
    })?;
    tx.roll_back()?;
    let next_node = reserve_node(&store)?;
    let next_edge = reserve_edge(&store)?;
    ensure(next_node >= nodes.end && next_edge >= edges.end, || {
        format!(
            "after reserving {nodes:?} and {edges:?}, the next ids are {next_node} and {next_edge}"
        )
    })?;

    let far = NodeId::new(next_node + 1_000);
    let far_edge = EdgeId::new(next_edge + 1_000);
    let epoch = next_epoch(&store);
    apply_all(
        &store,
        &[
            DataOp::CreateNode {
                id: far,
                labels: labels(&["City"]),
                properties: properties(&[]),
            },
            DataOp::CreateEdge {
                id: far_edge,
                src: far,
                dst: far,
                edge_type: ArcStr::from("LIVES_IN"),
                properties: properties(&[]),
            },
        ],
        Writer::Replay { epoch },
    )?;
    let after_node = reserve_node(&store)?;
    let after_edge = reserve_edge(&store)?;
    ensure(
        after_node > far.as_u64() && after_edge > far_edge.as_u64(),
        || {
            format!(
                "after replayed creates at {far:?} and {far_edge:?}, the next ids are {after_node} and {after_edge}"
            )
        },
    )
}

/// A bulk write's reserved range is one entry: its commit makes the rows it
/// created visible and counted (absent ids skipped), its rollback removes
/// them.
pub(crate) fn bulk_ranges_are_stamped_and_undone_by_range<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let (nodes_before, edges_before, _) = counts(&store, &LABELS);
    let mut tx = Tx::begin(&store, 10);
    let ids = store
        .reserve_node_ids(5)
        .map_err(|error| format!("{error:?}"))?;
    let mut rows = Vec::new();
    for (row, raw) in ids.clone().enumerate() {
        if row == 2 || row == 4 {
            continue;
        }
        let op = DataOp::CreateNode {
            id: NodeId::new(raw),
            labels: labels(&["City"]),
            properties: properties(&[("name", Value::from("Prague"))]),
        };
        let applied = store.apply(&op, tx.writer());
        ensure(matches!(applied, Ok(Applied::Changed { .. })), || {
            format!("bulk row {raw}: {applied:?}")
        })?;
        rows.push(raw);
    }
    tx.push_bulk(Table::Nodes, ids)?;
    let epoch = tx.commit()?;
    let after = image(&store, Reader::At(epoch));
    for raw in &rows {
        after.has_node(
            NodeId::new(*raw),
            &["City"],
            "name",
            Some(&Value::from("Prague")),
        )?;
    }
    same(
        &counts(&store, &LABELS).0,
        &(nodes_before + rows.len()),
        "the bulk rows are counted",
    )?;

    let before = committed(&store);
    let mut tx = Tx::begin(&store, 11);
    let edge_ids = store
        .reserve_edge_ids(3)
        .map_err(|error| format!("{error:?}"))?;
    for (raw, (src, dst)) in edge_ids
        .clone()
        .zip([(rows[0], rows[1]), (rows[1], people.alix.as_u64())])
    {
        let op = DataOp::CreateEdge {
            id: EdgeId::new(raw),
            src: NodeId::new(src),
            dst: NodeId::new(dst),
            edge_type: ArcStr::from("ROUTE"),
            properties: properties(&[]),
        };
        let applied = store.apply(&op, tx.writer());
        ensure(matches!(applied, Ok(Applied::Changed { .. })), || {
            format!("bulk edge {raw}: {applied:?}")
        })?;
    }
    tx.push_bulk(Table::Edges, edge_ids)?;
    tx.roll_back()?;
    same_data(&committed(&store), &before, "after the bulk rollback")?;
    same(
        &counts(&store, &LABELS).1,
        &edges_before,
        "no bulk edge is counted",
    )
}

/// A bulk range across row groups, with rows at its ends, at the edges of
/// the groups and nowhere else, commits each row it holds and counts it; a
/// rolled-back range takes its rows out again.
pub(crate) fn a_bulk_range_across_row_groups_commits_each_row<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    const GROUP: u64 = 65_536;
    let store = make();
    let people = people(&store)?;
    let (nodes_before, edges_before, labels_before) = counts(&store, &LABELS);
    let mut tx = Tx::begin(&store, 10);
    let ids = store
        .reserve_node_ids(3 * GROUP + 2)
        .map_err(|error| format!("{error:?}"))?;
    let base = ids.start;
    let rows: Vec<u64> = [
        0,
        1,
        GROUP - base - 1,
        GROUP - base,
        2 * GROUP + 7,
        3 * GROUP + 1,
    ]
    .iter()
    .map(|offset| base + offset)
    .filter(|raw| ids.contains(raw))
    .collect();
    for (index, raw) in rows.iter().enumerate() {
        let names: &[&str] = if index % 2 == 0 {
            &["City"]
        } else {
            &["City", "Traveller"]
        };
        let op = DataOp::CreateNode {
            id: NodeId::new(*raw),
            labels: labels(names),
            properties: properties(&[("name", Value::from("Berlin"))]),
        };
        store
            .apply(&op, tx.writer())
            .map_err(|error| format!("bulk row {raw}: {error:?}"))?;
    }
    tx.push_bulk(Table::Nodes, ids)?;
    let epoch = tx.commit()?;
    let after = image(&store, Reader::At(epoch));
    after.consistent("after the bulk commit")?;
    for raw in &rows {
        ensure(after.nodes.contains_key(raw), || {
            format!("bulk row {raw} is committed")
        })?;
    }
    let mut expected_labels = labels_before.clone();
    expected_labels[LABELS
        .iter()
        .position(|label| *label == "City")
        .expect("City")] += rows.len();
    expected_labels[LABELS
        .iter()
        .position(|label| *label == "Traveller")
        .expect("Traveller")] += rows.len() / 2;
    same(
        &counts(&store, &LABELS),
        &(nodes_before + rows.len(), edges_before, expected_labels),
        "the bulk rows are counted, with their labels",
    )?;

    let before = committed(&store);
    let mut tx = Tx::begin(&store, 11);
    let edge_ids = store
        .reserve_edge_ids(GROUP + 2)
        .map_err(|error| format!("{error:?}"))?;
    let ends = [
        (rows[0], people.alix.as_u64()),
        (people.gus.as_u64(), rows[rows.len() - 1]),
    ];
    for (raw, (src, dst)) in [edge_ids.start, edge_ids.end - 1].into_iter().zip(ends) {
        let op = DataOp::CreateEdge {
            id: EdgeId::new(raw),
            src: NodeId::new(src),
            dst: NodeId::new(dst),
            edge_type: ArcStr::from("ROUTE"),
            properties: properties(&[]),
        };
        store
            .apply(&op, tx.writer())
            .map_err(|error| format!("bulk edge {raw}: {error:?}"))?;
    }
    tx.push_bulk(Table::Edges, edge_ids)?;
    tx.roll_back()?;
    same_data(&committed(&store), &before, "after the bulk rollback")
}

/// A chunk of a bulk write applies its creates in order and commits with its
/// range; a chunk refused at its last row (an end no one sees) fails, and the
/// transaction's rollback of its range leaves the store as it was. A chunk
/// that mixes nodes and edges, or holds an op that is no create, is refused.
pub(crate) fn a_chunk_applies_in_order_and_a_refused_one_is_taken_back<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let (nodes_before, edges_before, _) = counts(&store, &LABELS);
    let mut tx = Tx::begin(&store, 10);
    let ids = store
        .reserve_node_ids(3)
        .map_err(|error| format!("{error:?}"))?;
    let cities: Vec<DataOp> = ids
        .clone()
        .zip(["Amsterdam", "Utrecht", "Leiden"])
        .map(|(raw, name)| DataOp::CreateNode {
            id: NodeId::new(raw),
            labels: labels(&["City"]),
            properties: properties(&[("name", Value::from(name))]),
        })
        .collect();
    store
        .apply_chunk(&cities, tx.writer())
        .map_err(|error| format!("a chunk of nodes: {error:?}"))?;
    let edge_ids = store
        .reserve_edge_ids(3)
        .map_err(|error| format!("{error:?}"))?;
    let city = |index: usize| NodeId::new(ids.start + index as u64);
    let routes: Vec<DataOp> = edge_ids
        .clone()
        .zip([
            (city(0), city(1)),
            (city(1), city(2)),
            (people.alix, city(0)),
        ])
        .map(|(raw, (src, dst))| DataOp::CreateEdge {
            id: EdgeId::new(raw),
            src,
            dst,
            edge_type: ArcStr::from("ROUTE"),
            properties: properties(&[]),
        })
        .collect();
    store
        .apply_chunk(&routes, tx.writer())
        .map_err(|error| format!("a chunk of edges: {error:?}"))?;
    let mixed = [cities[0].clone(), routes[0].clone()];
    ensure(
        matches!(
            store.apply_chunk(&mixed, tx.writer()),
            Err(ApplyError::Refused(_))
        ),
        || "a chunk of nodes and edges is refused".to_string(),
    )?;
    tx.push_bulk(Table::Nodes, ids.clone())?;
    tx.push_bulk(Table::Edges, edge_ids.clone())?;
    let epoch = tx.commit()?;
    let after = image(&store, Reader::At(epoch));
    after.consistent("after the chunks commit")?;
    after.has_node(city(2), &["City"], "name", Some(&Value::from("Leiden")))?;
    same(
        &(after.nodes.len(), after.edges.len()),
        &(nodes_before + 3, edges_before + 3),
        "the chunks' rows are seen",
    )?;
    let route = |raw: u64| after.edges.get(&raw).map(|edge| (edge.0, edge.1));
    same(
        &edge_ids.clone().map(route).collect::<Vec<_>>(),
        &vec![
            Some((city(0).as_u64(), city(1).as_u64())),
            Some((city(1).as_u64(), city(2).as_u64())),
            Some((people.alix.as_u64(), city(0).as_u64())),
        ],
        "each edge has its ends, in the chunk's order",
    )?;

    let before = committed(&store);
    let mut tx = Tx::begin(&store, 11);
    let edge_ids = store
        .reserve_edge_ids(3)
        .map_err(|error| format!("{error:?}"))?;
    let nowhere = NodeId::new(
        store
            .reserve_node_ids(1)
            .map_err(|error| format!("{error:?}"))?
            .start,
    );
    let refused: Vec<DataOp> = edge_ids
        .clone()
        .zip([
            (city(0), people.gus),
            (people.gus, city(2)),
            (city(1), nowhere),
        ])
        .map(|(raw, (src, dst))| DataOp::CreateEdge {
            id: EdgeId::new(raw),
            src,
            dst,
            edge_type: ArcStr::from("ROUTE"),
            properties: properties(&[]),
        })
        .collect();
    let failed = store.apply_chunk(&refused, tx.writer());
    ensure(matches!(failed, Err(ApplyError::Missing(_))), || {
        format!("a chunk whose last edge ends nowhere fails: {failed:?}")
    })?;
    tx.push_bulk(Table::Edges, edge_ids)?;
    tx.roll_back()?;
    same_data(
        &committed(&store),
        &before,
        "after the refused chunk's rollback",
    )
}

/// Replay of a logged group's creates as chunks builds what replay of the
/// same creates one at a time builds: the same nodes, edges, counts, epoch
/// and next ids. Self-loops and parallel edges included.
pub(crate) fn a_replayed_chunk_builds_what_its_rows_build<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let (one_at_a_time, chunked) = (make(), make());
    let first = reserve_node(&one_at_a_time)?;
    let epoch = next_epoch(&one_at_a_time);
    let names = ["Vincent", "Jules", "Mia", "Butch", "Django"];
    let node = |index: usize| NodeId::new(first + index as u64);
    let nodes: Vec<DataOp> = names
        .iter()
        .enumerate()
        .map(|(index, name)| DataOp::CreateNode {
            id: node(index),
            labels: labels(&["Person"]),
            properties: properties(&[("name", Value::from(*name))]),
        })
        .collect();
    let first_edge = reserve_edge(&one_at_a_time)?;
    let ends = [(0, 1), (1, 2), (2, 0), (3, 3), (3, 4), (3, 4), (4, 0)];
    let edges: Vec<DataOp> = ends
        .iter()
        .enumerate()
        .map(|(index, &(src, dst))| DataOp::CreateEdge {
            id: EdgeId::new(first_edge + index as u64),
            src: node(src),
            dst: node(dst),
            edge_type: ArcStr::from(if index % 2 == 0 { "KNOWS" } else { "LIKES" }),
            properties: properties(&[(
                "since",
                Value::Int64(2_000 + i64::try_from(index).expect("a few edges")),
            )]),
        })
        .collect();
    let writer = Writer::Replay { epoch };
    apply_all(&one_at_a_time, &nodes, writer)?;
    apply_all(&one_at_a_time, &edges, writer)?;
    for chunk in [&nodes, &edges] {
        chunked
            .apply_chunk(chunk, writer)
            .map_err(|error| format!("a replayed chunk: {error:?}"))?;
    }
    same_data(
        &committed(&chunked),
        &committed(&one_at_a_time),
        "the replayed chunks",
    )?;
    same(
        &counts(&chunked, &LABELS),
        &counts(&one_at_a_time, &LABELS),
        "the counts",
    )?;
    same(
        &chunked.committed_epoch(),
        &one_at_a_time.committed_epoch(),
        "the epoch",
    )?;
    same(
        &(reserve_node(&chunked)?, reserve_edge(&chunked)?),
        &(reserve_node(&one_at_a_time)?, reserve_edge(&one_at_a_time)?),
        "the next ids",
    )
}

/// The counts move when a transaction commits, by what it wrote, and not
/// while it is open or when it rolls back.
pub(crate) fn counts_move_at_commit_only<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = counts(&store, &LABELS);
    same(
        &before,
        &counts_of(&committed(&store), &LABELS),
        "the counts start right",
    )?;

    let mut tx = Tx::begin(&store, 10);
    let jules = tx.create_node(&["Person", "Traveller"], &[])?;
    tx.create_edge(jules, people.alix, "KNOWS", &[])?;
    tx.remove_label(people.gus, "Employee")?;
    tx.detach_delete(people.mia)?;
    same(
        &counts(&store, &LABELS),
        &before,
        "the counts while the transaction is open",
    )?;
    let own = tx.view();
    tx.commit()?;
    same(
        &counts(&store, &LABELS),
        &counts_of(&own, &LABELS),
        "the counts after the commit",
    )?;

    let after = counts(&store, &LABELS);
    let mut tx = Tx::begin(&store, 11);
    tx.create_node(&["City"], &[])?;
    tx.detach_delete(people.gus)?;
    tx.roll_back()?;
    same(
        &counts(&store, &LABELS),
        &after,
        "the counts after a rollback",
    )
}

/// After a seeded workload of commits, rollbacks and savepoint rollbacks,
/// every access path agrees with the nodes and edges: both adjacencies, the
/// label scans and counts, the property index, the point reads and the
/// degrees.
pub(crate) fn every_access_path_agrees<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    for seed in 1..=12 {
        let store = make();
        let mut rng = Rng::new(seed);
        for transaction in 0..10_u64 {
            let mut tx = Tx::begin(&store, 100 + transaction);
            for step in 0..12 {
                if step == 6 && rng.below(2) == 0 {
                    let mark = tx.mark();
                    random_write(&mut tx, &mut rng)?;
                    tx.roll_back_to(mark)?;
                }
                random_write(&mut tx, &mut rng)?;
            }
            tx.view().consistent(&format!(
                "seed {seed}, transaction {transaction}, its own view"
            ))?;
            if rng.below(3) == 0 {
                tx.roll_back()?;
            } else {
                tx.commit()?;
            }
        }
        let now = committed(&store);
        now.consistent(&format!("seed {seed}"))?;
        same(
            &counts(&store, &LABELS),
            &counts_of(&now, &LABELS),
            &format!("seed {seed}: the counts"),
        )?;
        for (raw, (_, values)) in &now.nodes {
            let id = NodeId::new(*raw);
            for (key, value) in values {
                same(
                    &ok(
                        store.node_property(id, key, committed_view(&store)),
                        "node_property",
                    ),
                    &Some(value.clone()),
                    &format!("seed {seed}: node {raw}'s {key} read alone"),
                )?;
            }
            let out = now.edges.values().filter(|edge| edge.0 == *raw).count();
            let incoming = now.edges.values().filter(|edge| edge.1 == *raw).count();
            same(
                &ok(
                    store.degree(id, Direction::Outgoing, committed_view(&store)),
                    "degree",
                ),
                &out,
                &format!("seed {seed}: node {raw}'s out-degree"),
            )?;
            same(
                &ok(
                    store.degree(id, Direction::Incoming, committed_view(&store)),
                    "degree",
                ),
                &incoming,
                &format!("seed {seed}: node {raw}'s in-degree"),
            )?;
        }
        for (raw, (_, _, _, values)) in &now.edges {
            for (key, value) in values {
                same(
                    &ok(
                        store.edge_property(EdgeId::new(*raw), key, committed_view(&store)),
                        "edge_property",
                    ),
                    &Some(value.clone()),
                    &format!("seed {seed}: edge {raw}'s {key} read alone"),
                )?;
            }
        }
    }
    Ok(())
}

/// No edge read shows an edge whose other end the reader does not see:
/// after each transaction of a seeded workload of commits, rollbacks and
/// savepoint rollbacks (the histories the engine lets through: its claims
/// keep an edge's create and a delete of one of its ends from both
/// committing), a committed reader at every epoch so far, and the next
/// transaction at its snapshot with its own writes, find every listed
/// edge's other end, in both directions, through `edges`, `neighbors` and
/// `degree` alike. A store answers it without checking the other end on
/// its reads.
pub(crate) fn no_edge_read_shows_an_end_the_reader_does_not_see<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    for seed in 1..=8 {
        let store = make();
        let mut rng = Rng::new(seed);
        for transaction in 0..10_u64 {
            let mut tx = Tx::begin(&store, 200 + transaction);
            for step in 0..14 {
                if step == 7 && rng.below(2) == 0 {
                    let mark = tx.mark();
                    random_write(&mut tx, &mut rng)?;
                    tx.roll_back_to(mark)?;
                }
                random_write(&mut tx, &mut rng)?;
            }
            let own = Reader::Transaction(tx.id, tx.snapshot);
            ends_seen(
                &store,
                own,
                &format!("seed {seed}, transaction {transaction}"),
            )?;
            if rng.below(3) == 0 {
                tx.roll_back()?;
            } else {
                tx.commit()?;
            }
            for epoch in 0..=store.committed_epoch().as_u64() {
                ends_seen(
                    &store,
                    Reader::At(EpochId::new(epoch)),
                    &format!("seed {seed}, after transaction {transaction}, at epoch {epoch}"),
                )?;
            }
        }
    }
    Ok(())
}

/// Every edge `reader` reads of every node it sees ends at a node it sees.
fn ends_seen<S: Store>(store: &S, reader: Reader, what: &str) -> Outcome {
    let view = super::read_view(reader);
    let nodes: std::collections::BTreeSet<u64> = ok(store.node_ids(view), "node_ids")
        .iter()
        .map(|id| id.as_u64())
        .collect();
    for &raw in &nodes {
        let node = NodeId::new(raw);
        for direction in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
            let edges = ok(store.edges(node, direction, &[], view), "edges");
            for (other, edge) in &edges {
                ensure(nodes.contains(&other.as_u64()), || {
                    format!(
                        "{what}: edge {} of node {raw} ({direction:?}) ends at node {}, which the reader does not see",
                        edge.as_u64(),
                        other.as_u64()
                    )
                })?;
            }
            let neighbors = ok(store.neighbors(node, direction, view), "neighbors");
            ensure(
                neighbors
                    .iter()
                    .all(|other| nodes.contains(&other.as_u64())),
                || {
                    format!(
                        "{what}: a neighbor of node {raw} ({direction:?}) the reader does not see"
                    )
                },
            )?;
            same(
                &ok(store.degree(node, direction, view), "degree"),
                &edges.len(),
                &format!("{what}: node {raw}'s degree ({direction:?})"),
            )?;
        }
    }
    Ok(())
}

/// The reads that take an edge type filter answer as the reads by name: the same edges in
/// the same order, and the same nodes in common with the same entries read, for every type
/// list, way and pair of nodes, at a transaction's view and at a committed reader's. The
/// filters are made before any edge type exists and kept through a seeded workload, so a
/// read after a new type resolves again.
pub(crate) fn the_edge_type_filter_reads_as_the_names<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let lists: Vec<Vec<ArcStr>> = std::iter::once(&[][..])
        .chain(super::TYPES)
        .map(|types| types.iter().map(|name| ArcStr::from(*name)).collect())
        .collect();
    for seed in 1..=6 {
        let store = make();
        let mut rng = Rng::new(seed);
        let filters = || -> Vec<EdgeTypeFilter> {
            lists
                .iter()
                .map(|names| store.edge_type_filter(names))
                .collect()
        };
        let (mut near, mut far) = (filters(), filters());
        for transaction in 0..8_u64 {
            let mut tx = Tx::begin(&store, 300 + transaction);
            for _ in 0..12 {
                random_write(&mut tx, &mut rng)?;
            }
            let what = format!("seed {seed}, transaction {transaction}");
            let own = super::read_view(Reader::Transaction(tx.id, tx.snapshot));
            filters_read_as_names(&store, own, &lists, (&mut near, &mut far), &what)?;
            if rng.below(3) == 0 {
                tx.roll_back()?;
            } else {
                tx.commit()?;
            }
            let committed = committed_view(&store);
            let what = format!("{what}, committed");
            filters_read_as_names(&store, committed, &lists, (&mut near, &mut far), &what)?;
        }
    }
    Ok(())
}

/// [`the_edge_type_filter_reads_as_the_names`] at `view`: `near` and `far` hold a filter of
/// each of `lists`, in its order.
fn filters_read_as_names<S: Store>(
    store: &S,
    view: ReadView,
    lists: &[Vec<ArcStr>],
    (near, far): (&mut [EdgeTypeFilter], &mut [EdgeTypeFilter]),
    what: &str,
) -> Outcome {
    const WAYS: [Direction; 3] = [Direction::Outgoing, Direction::Incoming, Direction::Both];
    let mut nodes = ok(store.node_ids(view), "node_ids");
    // A node no reader sees has no edges either way.
    nodes.push(NodeId::new(1 << 40));
    for (index, names) in lists.iter().enumerate() {
        for &node in &nodes {
            for direction in WAYS {
                same(
                    &ok(
                        store.edges_with_filter(node, direction, &mut near[index], view),
                        "edges_with_filter",
                    ),
                    &ok(store.edges(node, direction, names, view), "edges"),
                    &format!("{what}: edges of {node:?} {direction:?} {names:?}"),
                )?;
            }
        }
        for far_index in [index, (index + 1) % lists.len()] {
            let far_names = &lists[far_index];
            for &a in nodes.iter().take(6) {
                for &b in nodes.iter().rev().take(6) {
                    for (near_way, far_way) in WAYS.into_iter().flat_map(|near_way| {
                        WAYS.into_iter().map(move |far_way| (near_way, far_way))
                    }) {
                        let by_filter = ok(
                            store.common_edges_with_filter(
                                FilteredHop {
                                    node: a,
                                    direction: near_way,
                                    filter: &mut near[index],
                                },
                                FilteredHop {
                                    node: b,
                                    direction: far_way,
                                    filter: &mut far[far_index],
                                },
                                view,
                            ),
                            "common_edges_with_filter",
                        );
                        let by_names = ok(
                            store.common_edges(
                                &HopFrom {
                                    node: a,
                                    direction: near_way,
                                    edge_types: names,
                                },
                                &HopFrom {
                                    node: b,
                                    direction: far_way,
                                    edge_types: far_names,
                                },
                                view,
                            ),
                            "common_edges",
                        );
                        same(
                            &by_filter,
                            &by_names,
                            &format!(
                                "{what}: common edges of {a:?} {near_way:?} {names:?} and {b:?} {far_way:?} {far_names:?}"
                            ),
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// A node delete while the writer sees an edge of the node is refused
/// (`HasEdges`), for outgoing and incoming edges (a store without backward
/// adjacency finds the incoming ones by a scan); detach deletes remove the
/// edges first.
pub(crate) fn a_node_with_edges_cannot_be_deleted<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut tx = Tx::begin(&store, 10);
    for node in [people.alix, people.gus, people.mia] {
        let applied = tx.apply(DataOp::DeleteNode { id: node });
        ensure(
            matches!(applied, Err(ApplyError::HasEdges(id)) if id == node),
            || {
                format!(
                    "deleting node {} with edges gave {applied:?}",
                    node.as_u64()
                )
            },
        )?;
    }
    tx.roll_back()?;
    same_data(&committed(&store), &before, "after the refused deletes")
}

/// A label or edge type first used by a transaction that rolled back stays
/// listed: name dictionaries are not transactional (change target R12).
pub(crate) fn names_first_used_by_a_rolled_back_transaction_stay_listed<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut tx = Tx::begin(&store, 10);
    tx.add_label(people.alix, "Traveller")?;
    tx.create_edge(people.alix, people.mia, "VISITED", &[])?;
    tx.roll_back()?;
    let labels = ok(store.all_labels(), "all_labels");
    ensure(labels.iter().any(|label| label == "Traveller"), || {
        format!("the labels {labels:?} list Traveller")
    })?;
    let edge_types = ok(store.all_edge_types(), "all_edge_types");
    ensure(
        edge_types.iter().any(|edge_type| edge_type == "VISITED"),
        || format!("the edge types {edge_types:?} list VISITED"),
    )
}

/// The nodes and edges an open transaction creates are seen by no one else.
pub(crate) fn an_open_transactions_creates_are_invisible_to_others<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let other = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    let jules = tx.create_node(&["Person"], &[("name", Value::from("Jules"))])?;
    tx.create_edge(jules, people.alix, "KNOWS", &[])?;
    tx.create_edge(people.mia, jules, "KNOWS", &[])?;
    same_data(&other.view(), &before, "another transaction")?;
    same_data(&committed(&store), &before, "a committed reader")
}

/// The values and labels an open transaction writes are seen by no one
/// else (#412).
pub(crate) fn an_open_transactions_value_and_label_writes_are_invisible_to_others<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let other = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    tx.set_node(people.alix, "city", Value::from("Berlin"))?;
    tx.remove_node_value(people.gus, "age")?;
    tx.add_label(people.mia, "Traveller")?;
    tx.remove_label(people.gus, "Employee")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(2019))?;
    same_data(&other.view(), &before, "another transaction")?;
    same_data(&committed(&store), &before, "a committed reader")
}

/// The nodes and edges an open transaction deletes are still seen by
/// everyone else (#412).
pub(crate) fn an_open_transactions_deletes_are_invisible_to_others<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let other = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    tx.delete_edge(people.gus_mia)?;
    tx.delete_node(people.mia)?;
    same_data(&other.view(), &before, "another transaction")?;
    same_data(&committed(&store), &before, "a committed reader")
}

/// A reader at an earlier epoch keeps the values and labels of that epoch
/// after later commits change them (snapshot reads, and history).
pub(crate) fn a_reader_at_an_earlier_epoch_keeps_its_values_and_labels<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let epoch = store.committed_epoch();
    let before = committed(&store);
    let reader = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    tx.set_node(people.alix, "city", Value::from("Berlin"))?;
    tx.remove_node_value(people.gus, "age")?;
    tx.add_label(people.mia, "Traveller")?;
    tx.remove_label(people.gus, "Employee")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(2019))?;
    tx.commit()?;
    same_data(
        &reader.view(),
        &before,
        "a transaction that began before the commit",
    )?;
    same_data(
        &image(&store, Reader::At(epoch)),
        &before,
        "a reader at the earlier epoch",
    )
}

/// A reader at an earlier epoch keeps the nodes and edges a later commit
/// deleted, with their adjacency.
pub(crate) fn a_reader_at_an_earlier_epoch_keeps_deleted_entities<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let epoch = store.committed_epoch();
    let before = committed(&store);
    let reader = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    tx.delete_edge(people.gus_mia)?;
    tx.delete_node(people.mia)?;
    tx.delete_edge(people.alix_gus)?;
    tx.commit()?;
    same_data(
        &reader.view(),
        &before,
        "a transaction that began before the commit",
    )?;
    same_data(
        &image(&store, Reader::At(epoch)),
        &before,
        "a reader at the earlier epoch",
    )
}

/// A delete takes effect at its commit epoch: a reader at an epoch after
/// the deleting transaction began but before it committed still sees the
/// node, and replay of the log agrees with the live store at every epoch
/// (inbox: a transactional delete is marked at the start epoch).
pub(crate) fn a_delete_is_marked_at_its_commit_epoch<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let mut deleting = Tx::begin(&store, 10);
    deleting.delete_edge(people.gus_mia)?;
    deleting.delete_node(people.mia)?;

    let mut other = Tx::begin(&store, 11);
    other.set_node(people.alix, "city", Value::from("Paris"))?;
    let between = other.commit()?;
    let ops = deleting.ops();
    let commit = deleting.commit()?;

    let at_between = image(&store, Reader::At(between));
    ensure(at_between.nodes.contains_key(&people.mia.as_u64()), || {
        format!(
            "a reader at epoch {between:?}, before the delete committed at {commit:?}, sees Mia"
        )
    })?;
    ensure(
        at_between.edges.contains_key(&people.gus_mia.as_u64()),
        || "it sees the edge to Mia too".to_string(),
    )?;
    ensure(
        !image(&store, Reader::At(commit))
            .nodes
            .contains_key(&people.mia.as_u64()),
        || "a reader at the commit epoch does not see Mia".to_string(),
    )?;

    let replayed = make();
    let replayed_people = super::people(&replayed)?;
    apply_all(
        &replayed,
        &[DataOp::SetNodeProperty {
            id: replayed_people.alix,
            key: PropertyKey::new("city"),
            value: Value::from("Paris"),
        }],
        Writer::Replay { epoch: between },
    )?;
    apply_all(&replayed, &ops, Writer::Replay { epoch: commit })?;
    for epoch in [between, commit] {
        same_data(
            &image(&replayed, Reader::At(epoch)),
            &image(&store, Reader::At(epoch)),
            &format!("replay and the live store at epoch {epoch:?}"),
        )?;
    }
    Ok(())
}

// ── Every read path at a view ───────────────────────────────────────

/// The open writes of values and labels the view cases make: Alix moves to
/// Berlin and turns 88, Gus loses his age and the label `Employee`, Mia
/// becomes a `Traveller`, the edge from Alix to Gus gets a new `since`.
pub(crate) fn value_and_label_writes<S: Store>(
    tx: &mut Tx<'_, S>,
    people: &super::People,
) -> Outcome {
    tx.set_node(people.alix, "city", Value::from("Berlin"))?;
    tx.set_node(people.alix, "age", Value::Int64(88))?;
    tx.remove_node_value(people.gus, "age")?;
    tx.remove_label(people.gus, "Employee")?;
    tx.add_label(people.mia, "Traveller")?;
    tx.set_edge(people.alix_gus, "since", Value::Int64(2019))
}

/// The open creates and deletes the view cases make: Jules, a `Traveller`
/// of 40 from Paris, is created with edges to Gus and from Mia; the edge
/// from Gus to Mia goes, and then Alix's edge and Alix.
pub(crate) fn create_and_delete_writes<S: Store>(
    tx: &mut Tx<'_, S>,
    people: &super::People,
) -> Outcome {
    let jules = tx.create_node(
        &["Person", "Traveller"],
        &[
            ("name", Value::from("Jules")),
            ("age", Value::Int64(40)),
            ("city", Value::from("Paris")),
        ],
    )?;
    tx.create_edge(jules, people.gus, "KNOWS", &[("since", Value::Int64(2088))])?;
    tx.create_edge(people.mia, jules, "KNOWS", &[])?;
    tx.delete_edge(people.gus_mia)?;
    tx.delete_edge(people.alix_gus)?;
    tx.delete_node(people.alix)
}

/// Every read at a transaction's view sees its own writes of every kind,
/// as its point reads do.
pub(crate) fn every_read_path_sees_the_transactions_own_writes<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut tx = Tx::begin(&store, 10);
    let (jules, jules_alix) = every_op_kind(&mut tx, &people)?;
    tx.set_node(jules, "age", Value::Int64(40))?;
    let own = tx.view();
    own.consistent("the transaction's own view")?;
    shows_every_op_kind(&own, &people, jules, jules_alix)?;
    super::paths_at(
        &store,
        Reader::Transaction(tx.id, tx.snapshot),
        &own,
        &[&before],
    )
}

/// Another transaction and a committed reader see none of an open
/// transaction's creates and deletes, through every read at their views.
pub(crate) fn every_read_path_hides_an_open_transactions_creates_and_deletes<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let other = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    create_and_delete_writes(&mut tx, &people)?;
    let own = tx.view();
    super::paths_at(
        &store,
        Reader::Transaction(other.id, other.snapshot),
        &before,
        &[&own],
    )?;
    super::paths_at(
        &store,
        Reader::At(store.committed_epoch()),
        &before,
        &[&own],
    )
}

/// Another transaction and a committed reader see none of an open
/// transaction's values and labels, through every read at their views
/// (#412).
pub(crate) fn every_read_path_hides_an_open_transactions_values_and_labels<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let other = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    value_and_label_writes(&mut tx, &people)?;
    let own = tx.view();
    super::paths_at(
        &store,
        Reader::Transaction(other.id, other.snapshot),
        &before,
        &[&own],
    )?;
    super::paths_at(
        &store,
        Reader::At(store.committed_epoch()),
        &before,
        &[&own],
    )
}

/// A transaction that began before a commit, and a reader at the epoch
/// before it, keep the nodes and edges the commit deleted and miss the ones
/// it created, through every read at their views.
pub(crate) fn every_read_path_at_an_earlier_epoch_keeps_creates_and_deletes<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let epoch = store.committed_epoch();
    let before = committed(&store);
    let reader = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    create_and_delete_writes(&mut tx, &people)?;
    tx.commit()?;
    let now = committed(&store);
    super::paths_at(
        &store,
        Reader::Transaction(reader.id, reader.snapshot),
        &before,
        &[&now],
    )?;
    super::paths_at(&store, Reader::At(epoch), &before, &[&now])
}

/// A transaction that began before a commit, and a reader at the epoch
/// before it, keep the values and labels of their epoch through every read
/// at their views (#412).
pub(crate) fn every_read_path_at_an_earlier_epoch_keeps_values_and_labels<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let epoch = store.committed_epoch();
    let before = committed(&store);
    let reader = Tx::begin(&store, 11);
    let mut tx = Tx::begin(&store, 10);
    value_and_label_writes(&mut tx, &people)?;
    tx.commit()?;
    let now = committed(&store);
    super::paths_at(
        &store,
        Reader::Transaction(reader.id, reader.snapshot),
        &before,
        &[&now],
    )?;
    super::paths_at(&store, Reader::At(epoch), &before, &[&now])
}

/// A reader at a commit's epoch, and a transaction that begins after it,
/// see what the transaction saw through every read at their views, and
/// nothing of what it replaced.
pub(crate) fn every_read_path_at_the_commit_epoch_sees_the_commit<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut tx = Tx::begin(&store, 10);
    value_and_label_writes(&mut tx, &people)?;
    let jules = tx.create_node(
        &["Person", "City"],
        &[("name", Value::from("Jules")), ("age", Value::Int64(19))],
    )?;
    tx.create_edge(jules, people.mia, "KNOWS", &[])?;
    let own = tx.view();
    let epoch = tx.commit()?;
    super::paths_at(&store, Reader::At(epoch), &own, &[&before])?;
    let later = Tx::begin(&store, 11);
    super::paths_at(
        &store,
        Reader::Transaction(later.id, later.snapshot),
        &own,
        &[&before],
    )
}

/// Immediate writes, with and without their before-images, are what every
/// read at their epoch and after sees.
pub(crate) fn an_immediate_write_is_seen_at_its_epoch_through_every_read_path<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let before = committed(&store);
    let mut expected = before.clone();
    for (op, before_images) in [
        (
            DataOp::SetNodeProperty {
                id: people.alix,
                key: PropertyKey::new("city"),
                value: Value::from("Paris"),
            },
            true,
        ),
        (
            DataOp::AddNodeLabel {
                id: people.mia,
                label: ArcStr::from("Traveller"),
            },
            false,
        ),
        (
            DataOp::SetEdgeProperty {
                id: people.gus_mia,
                key: PropertyKey::new("since"),
                value: Value::Int64(2019),
            },
            true,
        ),
    ] {
        let writer = Writer::Immediate {
            epoch: next_epoch(&store),
            before_images,
        };
        store
            .apply(&op, writer)
            .map_err(|error| format!("{op:?} as {writer:?}: {error:?}"))?;
    }
    expected.set_value(people.alix, "city", Some(Value::from("Paris")));
    expected.set_labels(people.mia, &["Person", "Traveller"]);
    expected.set_edge_value(people.gus_mia, "since", Some(Value::Int64(2019)));
    super::paths_at(
        &store,
        Reader::At(store.committed_epoch()),
        &expected,
        &[&before],
    )?;
    let later = Tx::begin(&store, 11);
    super::paths_at(
        &store,
        Reader::Transaction(later.id, later.snapshot),
        &expected,
        &[&before],
    )
}

/// A reader older than an immediate write keeps what it read before the
/// write, through every read at its view: an immediate write keeps the
/// value it replaced while an older reader is pinned (#412 decision Q6).
pub(crate) fn an_immediate_write_keeps_the_old_value_for_an_older_reader<S: Store>(
    make: &dyn Fn() -> S,
) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let epoch = store.committed_epoch();
    let before = committed(&store);
    let reader = Tx::begin(&store, 11);
    for op in [
        DataOp::SetNodeProperty {
            id: people.gus,
            key: PropertyKey::new("age"),
            value: Value::Int64(19),
        },
        DataOp::RemoveNodeLabel {
            id: people.gus,
            label: ArcStr::from("Employee"),
        },
    ] {
        let writer = Writer::Immediate {
            epoch: next_epoch(&store),
            before_images: true,
        };
        store
            .apply(&op, writer)
            .map_err(|error| format!("{op:?} as {writer:?}: {error:?}"))?;
    }
    let now = committed(&store);
    super::paths_at(
        &store,
        Reader::Transaction(reader.id, reader.snapshot),
        &before,
        &[&now],
    )?;
    super::paths_at(&store, Reader::At(epoch), &before, &[&now])
}

/// Setting a property to null removes it (#412 decision Q8): in a
/// transaction, as an immediate write and in replay, every read sees no
/// value, never a stored null, and the write reports the value it removed.
pub(crate) fn a_property_set_to_null_is_removed<S: Store>(make: &dyn Fn() -> S) -> Outcome {
    let store = make();
    let people = people(&store)?;
    let fresh = committed(&store);
    let mut expected = fresh.clone();
    let mut tx = Tx::begin(&store, 10);
    let applied = tx.apply(DataOp::SetNodeProperty {
        id: people.alix,
        key: PropertyKey::new("age"),
        value: Value::Null,
    });
    ensure(
        matches!(&applied, Ok(Applied::Changed { before: Before::Value(Some(value)), .. }) if *value == Value::Int64(19)),
        || format!("a set to null in a transaction gave {applied:?}"),
    )?;
    tx.set_edge(people.alix_gus, "since", Value::Null)?;
    expected.set_value(people.alix, "age", None);
    expected.set_edge_value(people.alix_gus, "since", None);
    super::paths_at(
        &store,
        Reader::Transaction(tx.id, tx.snapshot),
        &expected,
        &[],
    )?;
    let epoch = tx.commit()?;
    super::paths_at(&store, Reader::At(epoch), &expected, &[])?;

    let writer = Writer::Immediate {
        epoch: next_epoch(&store),
        before_images: true,
    };
    store
        .apply(
            &DataOp::SetNodeProperty {
                id: people.gus,
                key: PropertyKey::new("age"),
                value: Value::Null,
            },
            writer,
        )
        .map_err(|error| format!("an immediate set to null: {error:?}"))?;
    expected.set_value(people.gus, "age", None);
    super::paths_at(&store, Reader::At(store.committed_epoch()), &expected, &[])?;

    let replayed = make();
    let replayed_people = super::people(&replayed)?;
    apply_all(
        &replayed,
        &[DataOp::SetNodeProperty {
            id: replayed_people.mia,
            key: PropertyKey::new("name"),
            value: Value::Null,
        }],
        Writer::Replay {
            epoch: next_epoch(&replayed),
        },
    )?;
    let mut expected = fresh;
    expected.set_value(replayed_people.mia, "name", None);
    super::paths_at(
        &replayed,
        Reader::At(replayed.committed_epoch()),
        &expected,
        &[],
    )
}
