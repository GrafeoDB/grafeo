---
title: Rust Extensions
description: Extending Grafeo with Rust code.
tags:
  - extending
  - rust
---

# Rust Extensions

Extend Grafeo with custom Rust code for maximum performance.

## Why Rust Extensions?

- **Performance** - Native speed for computationally intensive operations
- **Type Safety** - Compile-time guarantees
- **Direct Access** - Read the graph store as a query does
- **Integration** - Use any Rust crate

## Creating an Extension Crate

### Cargo.toml

```toml
[package]
name = "my-grafeo-extension"
version = "0.1.0"
edition = "2024"

[dependencies]
grafeo = "0.6"
```

### Extension Code

```rust
use grafeo::{GrafeoDB, Result};

/// Custom graph analysis function
pub fn analyze_connectivity(db: &GrafeoDB) -> Result<ConnectivityReport> {
    // A snapshot of the graph: its store and the view its reads take, one
    // pinned state for every read. Every read can fail (an external store's
    // own error), so it returns a Result.
    let snapshot = db.snapshot()?;
    let (store, view) = (snapshot.store(), snapshot.view());

    let node_count = store.node_count(view)?;
    let edge_count = store.edge_count(view)?;
    let avg_degree = (edge_count as f64 * 2.0) / node_count as f64;

    Ok(ConnectivityReport {
        nodes: node_count,
        edges: edge_count,
        average_degree: avg_degree,
    })
}

pub struct ConnectivityReport {
    pub nodes: usize,
    pub edges: usize,
    pub average_degree: f64,
}
```

## Reading the Graph


```rust
use grafeo::Result;
use grafeo::store::{Direction, GraphStore, ReadView};

/// Every read names who reads (`view`): the nodes and edges that reader sees.
fn process_graph(store: &dyn GraphStore, view: ReadView) -> Result<()> {
    for id in store.node_ids(view)? {
        let Some(node) = store.node(id, view)? else { continue };
        println!("Node: {:?}", node.id);
        for label in &node.labels {
            println!("  Label: {label}");
        }
        // Its outgoing edges of any type (`&[]`): those the view sees, whose
        // other end it sees
        for (target, edge) in store.edges(id, Direction::Outgoing, &[], view)? {
            if let Some(edge_type) = store.edge_type(edge, view)? {
                println!("Edge: {:?} -[{edge_type}]-> {:?}", node.id, target);
            }
        }
    }
    Ok(())
}
```

## Building and Using

### Build

```bash
cargo build --release
```

### Use in Application

```rust
use my_grafeo_extension::analyze_connectivity;

let db = GrafeoDB::open("my_graph.grafeo")?;
let report = analyze_connectivity(&db)?;

println!("Nodes: {}", report.nodes);
println!("Edges: {}", report.edges);
println!("Avg Degree: {:.2}", report.average_degree);
```

To make such code callable from queries, register it as a [procedure](procedures.md).
