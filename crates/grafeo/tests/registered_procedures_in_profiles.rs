//! A procedure registered on the configuration (#802) is called and listed in the small
//! profiles too, which have no graph algorithms (`algos`): `edge` (GQL only, no search
//! indexes) and `lpg`. `search` stays reserved where the search procedures are not built.
//!
//! ```bash
//! cargo test -p grafeo --no-default-features --features edge --test main registered_procedures_in_profiles::
//! cargo test -p grafeo --no-default-features --features lpg --test main registered_procedures_in_profiles::
//! ```

#![cfg(feature = "gql")]

use std::sync::Arc;

use grafeo::procedures::{
    AlgorithmResult, ExternalAccess, GraphAccess, ParameterDef, Prepared, Procedure,
    ProcedureContext, Ticker,
};
use grafeo::{Config, GrafeoDB, Result, Value};

/// A procedure named `name` that counts the nodes the calling query sees.
struct NodeCount(&'static str);

impl Procedure for NodeCount {
    fn name(&self) -> &str {
        self.0
    }

    fn description(&self) -> &str {
        "Counts the nodes"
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
        vec!["count".into()]
    }

    fn compute(&self, ctx: &ProcedureContext<'_>, _: &Prepared) -> Result<AlgorithmResult> {
        let mut ticker = Ticker::new();
        let mut count = 0_i64;
        for _ in ctx.store().node_ids(ctx.view())? {
            ticker.tick()?;
            count += 1;
        }
        let mut result = AlgorithmResult::new(self.output_columns());
        result.add_row(vec![Value::Int64(count)]);
        Ok(result)
    }
}

#[test]
fn a_registered_procedure_is_called_and_listed() {
    let db = GrafeoDB::with_config(
        Config::in_memory().with_procedure(Arc::new(NodeCount("myapp.node_count"))),
    )
    .unwrap();
    db.execute("INSERT (:Person {name: 'Alix'}), (:Person {name: 'Gus'})")
        .unwrap();
    let result = db
        .execute("CALL myapp.node_count() YIELD count RETURN count")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(2));
    let listed = db
        .execute("CALL grafeo.procedures() YIELD name FILTER name = 'myapp.node_count' RETURN name")
        .unwrap();
    assert_eq!(listed.rows().len(), 1);
}

#[test]
fn search_is_reserved_without_the_search_procedures() {
    let error = GrafeoDB::with_config(
        Config::in_memory().with_procedure(Arc::new(NodeCount("search.text"))),
    )
    .err()
    .expect("the open fails")
    .to_string();
    assert!(error.contains("reserved"), "{error}");
}
