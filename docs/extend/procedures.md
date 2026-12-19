---
title: Procedures
description: Adding procedures of your own, called with CALL from GQL, Cypher and SQL/PGQ.
tags:
  - extending
  - procedures
---

# Procedures

A procedure of your own is Rust code that queries call with `CALL`, as they call the built-in procedures. Register it on the database's configuration before the database opens; GQL, Cypher and SQL/PGQ then call it by its whole name, and `CALL grafeo.procedures()` lists it.

!!! warning "Experimental"
    Registration and the `Procedure` trait may change in a 0.6.x release. Registration is in the Rust API only; the other bindings call registered procedures but cannot register them.

## An example

```rust
use std::sync::Arc;

use grafeo::procedures::{
    AlgorithmResult, ExternalAccess, GraphAccess, ParameterDef, Prepared, Procedure,
    ProcedureContext, Ticker,
};
use grafeo::{Config, GrafeoDB, Result, Value};

/// `myapp.labels`: the labels in use.
struct Labels;

impl Procedure for Labels {
    fn name(&self) -> &str {
        "myapp.labels"
    }
    fn description(&self) -> &str {
        "Lists the node labels in use"
    }
    fn parameters(&self) -> &[ParameterDef] {
        &[]
    }
    fn external_access(&self) -> ExternalAccess {
        ExternalAccess::None
    }
    fn graph_access(&self) -> GraphAccess {
        GraphAccess::Reads
    }
    fn output_columns(&self) -> Vec<String> {
        vec!["label".into()]
    }
    fn compute(&self, ctx: &ProcedureContext<'_>, _: &Prepared) -> Result<AlgorithmResult> {
        let mut ticker = Ticker::new();
        let mut labels = Vec::new();
        for id in ctx.store().node_ids(ctx.view())? {
            ticker.tick()?;
            if let Some(node_labels) = ctx.store().node_labels(id, ctx.view())? {
                labels.extend(node_labels.iter().map(|label| label.to_string()));
            }
        }
        labels.sort();
        labels.dedup();
        let mut result = AlgorithmResult::new(self.output_columns());
        for label in labels {
            result.add_row(vec![Value::from(label.as_str())]);
        }
        Ok(result)
    }
}

let db = GrafeoDB::with_config(Config::in_memory().with_procedure(Arc::new(Labels)))?;
db.execute("INSERT (:Person {name: 'Alix'}), (:City {name: 'Amsterdam'})")?;

let labels = db.execute("CALL myapp.labels() YIELD label RETURN label")?;
assert_eq!(labels.rows().len(), 2);
```

## What a procedure declares

| Method | What it says |
|--------|--------------|
| `name` | The whole name, a namespace and a name: `myapp.labels` |
| `description` | One line for `CALL grafeo.procedures()` |
| `parameters` | A `ParameterDef` per argument: its name, type (`ParameterType`), whether it is required, its default, and the values it allows (`Domain`) |
| `external_access` | Whether it reads or writes anything outside the database, such as a file or a URL; a session without external access refuses the call |
| `graph_access` | `GraphAccess::Reads`: a registered procedure only reads the graph |
| `output_columns` | The columns it returns, which `YIELD` names |
| `compute` | The work: it reads the graph through its `ProcedureContext`, as the calling query sees it, and returns the rows |

Arguments are checked against the `ParameterDef`s before `compute` runs: a missing required argument, or a value outside its type or domain, fails the statement, and an optional argument left out takes its default. Read the prepared arguments with `Prepared::get_int`, `get_float` and `get_string`.

In its work loops a procedure calls `Ticker::tick`, which stops it at the query timeout, and the rows it returns count against the query's memory limit.

## Names

A registration that breaks one of these rules fails the open with `ConfigError::RegisteredProcedure`, naming the procedure and the rule:

- The name has a namespace of its own: `myapp.score`, not `score`.
- Each part is an identifier: a letter or `_`, then letters, digits or `_`.
- The namespaces `grafeo`, `db` and `search` belong to the built-in procedures, in any case.
- No two procedures have the same name, or names that differ only in case.
- The procedure declares `GraphAccess::Reads`.

Names match exactly when called: `CALL MyApp.Labels()` does not call `myapp.labels`.
