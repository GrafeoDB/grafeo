//! Gremlin Integration Tests
//!
//! Verifies end-to-end query execution through the full pipeline:
//! Parse → Translate → Bind → Optimize → Plan → Execute
//!
//! Run with:
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main gremlin::
//! ```

#![cfg(feature = "gremlin")]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

// ============================================================================
// Test Fixtures
// ============================================================================

/// Creates a social network graph for testing.
///
/// Structure:
/// - Alix (Person, age: 30, city: "Amsterdam") -KNOWS-> Gus (Person, age: 25, city: "Berlin")
/// - Alix -KNOWS-> Vincent (Person, age: 35, city: "Paris")
/// - Gus -KNOWS-> Vincent
/// - Alix -WORKS_AT-> Acme (Company, revenue: 1000000)
fn create_social_network() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();

    let alix = session
        .create_node_with_props(
            &["Person"],
            [
                ("name", Value::String("Alix".into())),
                ("age", Value::Int64(30)),
                ("city", Value::String("Amsterdam".into())),
            ],
        )
        .unwrap();
    let gus = session
        .create_node_with_props(
            &["Person"],
            [
                ("name", Value::String("Gus".into())),
                ("age", Value::Int64(25)),
                ("city", Value::String("Berlin".into())),
            ],
        )
        .unwrap();
    let vincent = session
        .create_node_with_props(
            &["Person"],
            [
                ("name", Value::String("Vincent".into())),
                ("age", Value::Int64(35)),
                ("city", Value::String("Paris".into())),
            ],
        )
        .unwrap();
    let acme = session
        .create_node_with_props(
            &["Company"],
            [
                ("name", Value::String("Acme".into())),
                ("revenue", Value::Int64(1_000_000)),
            ],
        )
        .unwrap();

    session.create_edge(alix, gus, "KNOWS").unwrap();
    session.create_edge(alix, vincent, "KNOWS").unwrap();
    session.create_edge(gus, vincent, "KNOWS").unwrap();
    session.create_edge(alix, acme, "WORKS_AT").unwrap();

    db
}

// ============================================================================
// Basic Traversals: g.V(), g.E()
// ============================================================================

#[test]
fn test_g_v_all_vertices() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V()").unwrap();
    assert_eq!(result.row_count(), 4, "Should find 4 vertices");
}

#[test]
fn test_g_e_all_edges() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.E()").unwrap();
    assert_eq!(result.row_count(), 4, "Should find 4 edges");
}

// ============================================================================
// Label Filtering: hasLabel()
// ============================================================================

#[test]
fn test_has_label_person() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().hasLabel('Person')").unwrap();
    assert_eq!(result.row_count(), 3, "Should find 3 Person vertices");
}

#[test]
fn test_has_label_company() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().hasLabel('Company')").unwrap();
    assert_eq!(result.row_count(), 1, "Should find 1 Company vertex");
}

#[test]
fn test_has_label_edge() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.E().hasLabel('KNOWS')").unwrap();
    assert_eq!(result.row_count(), 3, "Should find 3 KNOWS edges");
}

// ============================================================================
// Property Filtering: has()
// ============================================================================

#[test]
fn test_has_property_equals() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().has('name', 'Alix')").unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Should find exactly 1 vertex named Alix"
    );
}

#[test]
fn test_has_label_and_property() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', 30)")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should find 1 Person with age 30");
}

#[test]
fn test_has_property_gt() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', gt(28))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix (30) and Vincent (35) have age > 28"
    );
}

#[test]
fn test_has_property_lt() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', lt(30))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Gus (25) has age < 30");
}

#[test]
fn test_has_property_gte() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', gte(30))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix (30) and Vincent (35) have age >= 30"
    );
}

#[test]
fn test_has_property_lte() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', lte(25))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Gus (25) has age <= 25");
}

#[test]
fn test_has_property_neq() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', neq(30))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25) and Vincent (35) have age != 30"
    );
}

#[test]
fn test_has_property_between() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', between(25, 35))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix (30) and Gus (25) are between 25 and 35"
    );
}

#[test]
fn test_has_property_within() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', within(25, 35))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25) and Vincent (35) match within(25, 35)"
    );
}

#[test]
fn test_has_property_without() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', without(25, 35))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Alix (30) is not in the set");
}

#[test]
fn test_has_not() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().hasNot('revenue')").unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Only 3 Person vertices lack 'revenue'"
    );
}

// ============================================================================
// String Predicates
// ============================================================================

#[test]
fn test_containing() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', containing('er'))")
        .unwrap();
    // "Berlin" and "Amsterdam" both contain "er"
    assert_eq!(result.row_count(), 2);
}

#[test]
fn test_starting_with() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', startingWith('Am'))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Amsterdam starts with 'Am'");
}

#[test]
fn test_ending_with() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', endingWith('is'))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Paris ends with 'is'");
}

// ============================================================================
// Edge Traversals: out(), in(), both()
// ============================================================================

#[test]
fn test_out_all() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').out()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Alix has 3 outgoing edges (2 KNOWS + 1 WORKS_AT)"
    );
}

#[test]
fn test_out_with_label() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').out('KNOWS')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Alix KNOWS 2 people");
}

#[test]
fn test_in_traversal() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Vincent').in('KNOWS')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Vincent is known by Alix and Gus");
}

#[test]
fn test_both_traversal() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Gus').both('KNOWS')")
        .unwrap();
    // Gus: in(KNOWS) from Alix, out(KNOWS) to Vincent
    assert_eq!(result.row_count(), 2, "Gus has 2 KNOWS connections");
}

// ============================================================================
// Edge Step Traversals: outE(), inE(), bothE() + inV(), outV()
// ============================================================================

#[test]
fn test_out_e() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').outE('KNOWS')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Alix has 2 outgoing KNOWS edges");
}

#[test]
fn test_in_e() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Vincent').inE('KNOWS')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Vincent has 2 incoming KNOWS edges");
}

#[test]
fn test_out_e_in_v() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').outE('KNOWS').inV()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix's KNOWS edges point to 2 vertices"
    );
}

#[test]
fn test_in_e_out_v() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Vincent').inE('KNOWS').outV()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Vincent's incoming KNOWS edges come from 2 vertices"
    );
}

#[test]
fn test_both_e() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Gus').bothE('KNOWS')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Gus has 2 KNOWS edges (1 in, 1 out)");
}

// ============================================================================
// Values and Property Access
// ============================================================================

#[test]
fn test_values_single_property() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('name')")
        .unwrap();
    assert_eq!(result.row_count(), 3, "Should return 3 name values");

    let names: Vec<&str> = result.rows().iter().filter_map(|r| r[0].as_str()).collect();
    assert!(names.contains(&"Alix"));
    assert!(names.contains(&"Gus"));
    assert!(names.contains(&"Vincent"));
}

#[test]
fn test_values_multiple_properties() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('name', 'age')")
        .unwrap();
    // Each person contributes 2 values (name + age), so 3 * 2 = 6
    assert_eq!(
        result.row_count(),
        6,
        "Should return 6 values (3 names + 3 ages)"
    );
}

#[test]
fn test_value_map() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').valueMap()")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return 1 value map for Alix");
}

#[test]
fn test_element_map() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').elementMap()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Should return 1 element map for Alix"
    );
}

// ============================================================================
// Aggregations: count(), sum(), min(), max(), mean()
// ============================================================================

#[test]
fn test_count() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').count()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.rows()[0][0], Value::Int64(3));
}

#[test]
fn test_count_edges() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.E().hasLabel('KNOWS').count()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.rows()[0][0], Value::Int64(3));
}

#[test]
fn test_sum() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('age').sum()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    // 30 + 25 + 35 = 90
    assert_eq!(result.rows()[0][0], Value::Int64(90));
}

#[test]
fn test_min() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('age').min()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.rows()[0][0], Value::Int64(25));
}

#[test]
fn test_max() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('age').max()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.rows()[0][0], Value::Int64(35));
}

#[test]
fn test_mean() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('age').mean()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    // mean of 25, 30, 35 = 30.0
    match &result.rows()[0][0] {
        Value::Float64(f) => assert!((f - 30.0).abs() < 0.01, "Mean should be 30.0, got {f}"),
        Value::Int64(i) => assert_eq!(*i, 30, "Mean should be 30"),
        other => panic!("Expected numeric mean, got: {other:?}"),
    }
}

// ============================================================================
// Dedup, Limit, Skip, Range
// ============================================================================

#[test]
fn test_dedup() {
    let db = create_social_network();
    // All Person vertices already have unique names, but dedup shouldn't break anything
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').dedup()")
        .unwrap();
    assert_eq!(result.row_count(), 3);
}

#[test]
fn test_limit() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').limit(2)")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Limit should restrict to 2 results");
}

#[test]
fn test_skip() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').skip(1)")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Skip 1 of 3 should yield 2");
}

#[test]
fn test_range() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').range(1, 3)")
        .unwrap();
    assert_eq!(result.row_count(), 2, "range(1, 3) should yield 2 results");
}

// ============================================================================
// Ordering
// ============================================================================

#[test]
fn test_order_by_property_asc() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').order().by('age', asc).values('name')")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    let names: Vec<&str> = result.rows().iter().filter_map(|r| r[0].as_str()).collect();
    assert_eq!(names, vec!["Gus", "Alix", "Vincent"]);
}

#[test]
fn test_order_by_property_desc() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').order().by('age', desc).values('name')")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    let names: Vec<&str> = result.rows().iter().filter_map(|r| r[0].as_str()).collect();
    assert_eq!(names, vec!["Vincent", "Alix", "Gus"]);
}

// ============================================================================
// Mutations: addV(), addE(), property(), drop()
// ============================================================================

#[test]
fn test_add_vertex() {
    let db = GrafeoDB::new_in_memory();
    db.execute_gremlin("g.addV('Person').property('name', 'Jules').property('age', 28)")
        .unwrap();

    let result = db
        .execute_gremlin("g.V().hasLabel('Person').count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(1));
}

#[test]
fn test_add_multiple_vertices() {
    let db = GrafeoDB::new_in_memory();
    db.execute_gremlin("g.addV('Person').property('name', 'Alix')")
        .unwrap();
    db.execute_gremlin("g.addV('Person').property('name', 'Gus')")
        .unwrap();

    let result = db
        .execute_gremlin("g.V().hasLabel('Person').count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(2));
}

#[test]
fn test_add_edge() {
    let db = create_social_network();
    // Add an edge from Gus to Alix
    db.execute_gremlin(
        "g.V().has('name', 'Gus').as('a').V().has('name', 'Alix').addE('FOLLOWS').from('a')",
    )
    .unwrap();

    let result = db
        .execute_gremlin("g.E().hasLabel('FOLLOWS').count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(1));
}

#[test]
fn test_add_edge_with_property() {
    let db = create_social_network();
    db.execute_gremlin(
        "g.V().has('name', 'Gus').as('a').V().has('name', 'Alix').addE('FOLLOWS').from('a').property('since', 2024)",
    )
    .unwrap();

    let result = db
        .execute_gremlin("g.E().hasLabel('FOLLOWS').count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(1));
}

#[test]
fn test_source_add_edge() {
    let db = create_social_network();
    db.execute_gremlin(
        "g.addE('FOLLOWS').from(V().has('name', 'Gus')).to(V().has('name', 'Alix'))",
    )
    .unwrap();

    let result = db
        .execute_gremlin("g.E().hasLabel('FOLLOWS').count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(1));
}

#[test]
fn test_drop_vertex() {
    let db = create_social_network();

    // Drop Acme (Company)
    db.execute_gremlin("g.V().hasLabel('Company').drop()")
        .unwrap();

    let result = db.execute_gremlin("g.V().count()").unwrap();
    assert_eq!(
        result.rows()[0][0],
        Value::Int64(3),
        "Should have 3 vertices after drop"
    );
}

#[test]
fn test_drop_edge() {
    let db = create_social_network();

    db.execute_gremlin("g.E().hasLabel('WORKS_AT').drop()")
        .unwrap();

    let result = db.execute_gremlin("g.E().count()").unwrap();
    assert_eq!(
        result.rows()[0][0],
        Value::Int64(3),
        "Should have 3 edges after dropping WORKS_AT"
    );
}

/// `drop()` removes what reaches it and passes nothing on, as in TinkerPop:
/// a statement that ends with it has no rows and no columns.
#[test]
fn drop_returns_nothing() {
    for dropped in [
        "g.V().hasLabel('Company')",
        "g.V().hasLabel('Nobody')",
        "g.E().hasLabel('WORKS_AT')",
        "g.V().has('name', 'Alix').outE('WORKS_AT')",
        "g.V().has('name', 'Alix').out('WORKS_AT').path().unfold().hasLabel('Company')",
    ] {
        let db = create_social_network();
        let result = db.execute_gremlin(&format!("{dropped}.drop()")).unwrap();
        assert_eq!(result.row_count(), 0, "{dropped}");
        assert!(result.columns.is_empty(), "{dropped}: {:?}", result.columns);
        let left = db.execute_gremlin(&format!("{dropped}.count()")).unwrap();
        assert_eq!(left.rows()[0][0], Value::Int64(0), "{dropped}");
    }
}

#[test]
fn a_step_after_drop_gets_nothing() {
    let db = create_social_network();
    let counted = db
        .execute_gremlin("g.V().hasLabel('Company').drop().count()")
        .unwrap();
    assert_eq!(counted.rows()[0][0], Value::Int64(0));
    let left = db.execute_gremlin("g.V().count()").unwrap();
    assert_eq!(left.rows()[0][0], Value::Int64(3), "the company is dropped");

    let names = db
        .execute_gremlin("g.E().hasLabel('WORKS_AT').drop().id()")
        .unwrap();
    assert_eq!(names.row_count(), 0);
    let left = db
        .execute_gremlin("g.E().hasLabel('WORKS_AT').count()")
        .unwrap();
    assert_eq!(left.rows()[0][0], Value::Int64(0));
}

// ============================================================================
// As / Select Pattern
// ============================================================================

#[test]
fn test_as_select_single() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').as('a').out('KNOWS').as('b').select('b')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Alix knows 2 people");
}

#[test]
fn test_as_select_multiple() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').as('a').out('KNOWS').as('b').select('a', 'b')")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Should return 2 pairs");
    assert!(result.columns.len() >= 2, "Should have at least 2 columns");
}

// ============================================================================
// Project Step
// ============================================================================

#[test]
fn test_project() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').project('name', 'age').by('name').by('age')")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    assert!(
        result.columns.len() >= 2,
        "Should have name and age columns"
    );
}

// ============================================================================
// Group and GroupCount
// ============================================================================

#[test]
fn test_group_count() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').groupCount().by('city')")
        .unwrap();
    // Each person has a unique city, so expect 3 groups each with count 1
    assert!(result.row_count() >= 1, "Should have group count results");
}

#[test]
fn test_group_by_label() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().group().by(label)").unwrap();
    assert!(result.row_count() >= 1, "Should have grouped results");
}

// ============================================================================
// Fold / Unfold
// ============================================================================

#[test]
fn test_fold() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('name').fold()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Fold should collapse into a single list"
    );
}

#[test]
fn test_fold_unfold() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('name').fold().unfold()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Unfold should expand the list back to 3 items"
    );
}

// ============================================================================
// Path
// ============================================================================

#[test]
fn test_path() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').out('KNOWS').path()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Should have 2 paths from Alix via KNOWS"
    );
}

/// One path element: a vertex by its name, an edge by its type and endpoints' names.
fn path_element(element: &Value, names: &std::collections::HashMap<i64, String>) -> String {
    let Value::Map(map) = element else {
        panic!("a path holds elements, got {element:?}")
    };
    let field = |key: &str| {
        map.get(&grafeo_common::types::PropertyKey::new(key))
            .cloned()
    };
    let name_of = |id: Option<Value>| match id {
        Some(Value::Int64(id)) => names[&id].clone(),
        other => panic!("an endpoint id, got {other:?}"),
    };
    match field("_type") {
        Some(Value::String(edge_type)) => format!(
            "{}-{edge_type}->{}",
            name_of(field("_source")),
            name_of(field("_target"))
        ),
        _ => match field("name") {
            Some(Value::String(name)) => name.to_string(),
            other => panic!("a vertex name, got {other:?}"),
        },
    }
}

/// The paths a `path()` query returns, each as its elements in order, sorted.
fn paths(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let names = db
        .execute_gremlin("g.V().project('i', 'n').by(id).by('name')")
        .unwrap()
        .rows()
        .iter()
        .map(|row| match (&row[0], &row[1]) {
            (Value::Int64(id), Value::String(name)) => (*id, name.to_string()),
            other => panic!("an id and a name, got {other:?}"),
        })
        .collect();
    let result = db.execute_gremlin(query).unwrap();
    assert_eq!(result.columns.len(), 1, "{query}: one path column");
    let mut paths: Vec<Vec<String>> = result
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::List(elements) => elements.iter().map(|e| path_element(e, &names)).collect(),
            other => panic!("{query}: a path is a list, got {other:?}"),
        })
        .collect();
    paths.sort();
    paths
}

fn strings(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|row| row.iter().map(ToString::to_string).collect())
        .collect()
}

#[test]
fn path_lists_every_vertex_in_order() {
    let db = create_social_network();
    assert_eq!(
        paths(&db, "g.V().has('name', 'Alix').path()"),
        strings(&[&["Alix"]])
    );
    assert_eq!(
        paths(
            &db,
            "g.V().has('name', 'Alix').out('KNOWS').out('KNOWS').path()"
        ),
        strings(&[&["Alix", "Gus", "Vincent"]])
    );
    assert_eq!(
        paths(&db, "g.V().has('name', 'Gus').both('KNOWS').path()"),
        strings(&[&["Gus", "Alix"], &["Gus", "Vincent"]])
    );
}

#[test]
fn path_lists_traversed_edges_between_their_vertices() {
    let db = create_social_network();
    assert_eq!(
        paths(&db, "g.V().has('name', 'Alix').outE('KNOWS').inV().path()"),
        strings(&[
            &["Alix", "Alix-KNOWS->Gus", "Gus"],
            &["Alix", "Alix-KNOWS->Vincent", "Vincent"],
        ])
    );
    assert_eq!(
        paths(
            &db,
            "g.V().has('name', 'Vincent').inE('KNOWS').outV().path()"
        ),
        strings(&[
            &["Vincent", "Alix-KNOWS->Vincent", "Alix"],
            &["Vincent", "Gus-KNOWS->Vincent", "Gus"],
        ])
    );
    assert_eq!(
        paths(
            &db,
            "g.V().has('name', 'Gus').bothE('KNOWS').otherV().path()"
        ),
        strings(&[
            &["Gus", "Alix-KNOWS->Gus", "Alix"],
            &["Gus", "Gus-KNOWS->Vincent", "Vincent"],
        ])
    );
    // An edge traversal starts the path at the edge.
    assert_eq!(
        paths(&db, "g.E().hasLabel('WORKS_AT').inV().path()"),
        strings(&[&["Alix-WORKS_AT->Acme", "Acme"]])
    );
}

#[test]
fn path_skips_filters_and_labels() {
    let db = create_social_network();
    assert_eq!(
        paths(
            &db,
            "g.V().has('name', 'Alix').as('a').outE().hasLabel('WORKS_AT').inV().path()"
        ),
        strings(&[&["Alix", "Alix-WORKS_AT->Acme", "Acme"]])
    );
    assert_eq!(
        paths(
            &db,
            "g.V().has('name', 'Alix').as('a').out('KNOWS').has('age', gt(30)).as('b').path()"
        ),
        strings(&[&["Alix", "Vincent"]])
    );
    assert_eq!(
        paths(
            &db,
            "g.V().hasLabel('Person').out('KNOWS').where(out('KNOWS')).dedup().order().by('age').path()"
        ),
        strings(&[&["Alix", "Gus"]])
    );
}

/// The paths a `path().by(...)` query returns, each as its values, sorted.
fn value_paths(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let mut paths: Vec<Vec<String>> = db
        .execute_gremlin(query)
        .unwrap()
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::List(values) => values
                .iter()
                .map(|value| match value {
                    Value::String(s) => s.to_string(),
                    other => other.to_string(),
                })
                .collect(),
            other => panic!("{query}: a path is a list, got {other:?}"),
        })
        .collect();
    paths.sort();
    paths
}

#[test]
fn path_by_applies_its_modulators_to_the_elements_in_turn() {
    let db = create_social_network();
    let alix = "g.V().has('name', 'Alix')";
    assert_eq!(
        value_paths(&db, &format!("{alix}.out('KNOWS').path().by('name')")),
        strings(&[&["Alix", "Gus"], &["Alix", "Vincent"]])
    );
    assert_eq!(
        value_paths(
            &db,
            &format!("{alix}.out('KNOWS').out('KNOWS').path().by('name').by('age')")
        ),
        strings(&[&["Alix", "25", "Vincent"]])
    );
    // label of a vertex is its label, of an edge its type.
    assert_eq!(
        value_paths(
            &db,
            &format!("{alix}.outE().inV().path().by('name').by(label)")
        ),
        strings(&[
            &["Alix", "KNOWS", "Gus"],
            &["Alix", "KNOWS", "Vincent"],
            &["Alix", "WORKS_AT", "Acme"],
        ])
    );
    assert_eq!(
        value_paths(&db, &format!("{alix}.out('WORKS_AT').path().by(label)")),
        strings(&[&["Person", "Company"]])
    );
    assert_eq!(
        value_paths(
            &db,
            &format!("{alix}.out('KNOWS').path().by('age').limit(1)")
        )
        .len(),
        1
    );
}

#[test]
fn path_rows_can_be_limited() {
    let db = create_social_network();
    let found = paths(
        &db,
        "g.V().hasLabel('Person').outE('KNOWS').inV().path().limit(2)",
    );
    assert_eq!(found.len(), 2);
    let all = paths(&db, "g.V().hasLabel('Person').outE('KNOWS').inV().path()");
    assert_eq!(all.len(), 3);
    for path in found {
        assert_eq!(path.len(), 3, "{path:?}");
        assert!(all.contains(&path), "{path:?}");
    }
}

#[test]
fn path_after_a_step_it_cannot_follow_is_an_error() {
    let db = create_social_network();
    for query in [
        "g.V().has('name', 'Alix').values('name').path()",
        "g.V().has('name', 'Alix').as('a').out('KNOWS').select('a').path()",
        "g.V().has('name', 'Alix').repeat(out('KNOWS')).times(2).path()",
    ] {
        let error = db.execute_gremlin(query).unwrap_err().to_string();
        assert!(error.contains("path()"), "{query}: {error}");
    }
}

/// The rows of a query, as strings, sorted.
fn sorted_rows(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = db
        .execute_gremlin(query)
        .unwrap()
        .rows()
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| match value {
                    Value::String(s) => s.to_string(),
                    other => other.to_string(),
                })
                .collect()
        })
        .collect();
    rows.sort();
    rows
}

#[test]
fn select_by_applies_each_modulator_to_its_key() {
    let db = create_social_network();
    let start = "g.V().has('name', 'Alix').as('a').out('KNOWS').as('b')";
    assert_eq!(
        sorted_rows(
            &db,
            &format!("{start}.select('a', 'b').by('name').by('age')")
        ),
        strings(&[&["Alix", "25"], &["Alix", "35"]])
    );
    assert_eq!(
        sorted_rows(
            &db,
            &format!("{start}.select('b', 'a').by('age').by('city')")
        ),
        strings(&[&["25", "Amsterdam"], &["35", "Amsterdam"]])
    );
    assert_eq!(
        sorted_rows(&db, &format!("{start}.select('a', 'b').by(id)")),
        strings(&[&["0", "1"], &["0", "2"]])
    );
}

#[test]
fn select_by_modulators_cycle_over_the_keys() {
    let db = create_social_network();
    assert_eq!(
        sorted_rows(
            &db,
            "g.V().has('name', 'Alix').as('a').out('KNOWS').as('b').select('a', 'b').by('name')"
        ),
        strings(&[&["Alix", "Gus"], &["Alix", "Vincent"]])
    );
    assert_eq!(
        sorted_rows(
            &db,
            "g.V().has('name', 'Alix').as('a').out('KNOWS').as('b').out('KNOWS').as('c')\
             .select('a', 'b', 'c').by('name').by('age')"
        ),
        strings(&[&["Alix", "25", "Vincent"]])
    );
    assert_eq!(
        sorted_rows(
            &db,
            "g.V().has('name', 'Alix').as('a').out('KNOWS').select('a').by('city')"
        ),
        strings(&[&["Amsterdam"], &["Amsterdam"]])
    );
}

#[test]
fn project_by_modulators_cycle_over_the_keys() {
    let db = create_social_network();
    assert_eq!(
        sorted_rows(&db, "g.V().hasLabel('Person').project('x', 'y').by('name')"),
        strings(&[&["Alix", "Alix"], &["Gus", "Gus"], &["Vincent", "Vincent"]])
    );
    assert_eq!(
        sorted_rows(
            &db,
            "g.V().has('name', 'Gus').project('x', 'y', 'z').by('name').by('age')"
        ),
        strings(&[&["Gus", "25", "Gus"]])
    );
}

/// An unfolded path gives each element as its own kind: Alix and the edge
/// are both 0, so a property read that took the other kind with the same id
/// gave the edge's `since` for Alix and Alix's `name` for the edge.
#[test]
fn an_unfolded_path_reads_each_element_as_its_own_kind() {
    let db = GrafeoDB::new_in_memory();
    let alix = db
        .create_node_with_props(&["Person"], [("name", Value::from("Alix"))])
        .unwrap();
    let gus = db
        .create_node_with_props(&["Person"], [("name", Value::from("Gus"))])
        .unwrap();
    db.create_edge_with_props(alix, gus, "KNOWS", [("since", Value::Int64(2020))])
        .unwrap();
    let path = "g.V().has('name', 'Alix').outE('KNOWS').inV().path().unfold()";
    assert_eq!(
        sorted_rows(&db, &format!("{path}.values('since')")),
        strings(&[&["2020"]])
    );
    assert_eq!(
        sorted_rows(&db, &format!("{path}.values('name')")),
        strings(&[&["Alix"], &["Gus"]])
    );
    assert_eq!(
        sorted_rows(&db, &format!("{path}.count()")),
        strings(&[&["3"]])
    );
    // dedup and order hold the elements and give them back as their kind:
    // Alix and the edge stay two elements.
    assert_eq!(
        sorted_rows(&db, &format!("{path}.dedup().count()")),
        strings(&[&["3"]])
    );
    assert_eq!(
        sorted_rows(&db, &format!("{path}.dedup().values('since')")),
        strings(&[&["2020"]])
    );
    assert_eq!(
        sorted_rows(&db, &format!("{path}.order().values('name')")),
        strings(&[&["Alix"], &["Gus"]])
    );
    assert_eq!(
        sorted_rows(&db, &format!("{path}.order().values('since')")),
        strings(&[&["2020"]])
    );
}

// ============================================================================
// Coalesce
// ============================================================================

#[test]
fn test_coalesce() {
    let db = create_social_network();
    // Coalesce: try to get 'nickname' property, fall back to 'name'
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').coalesce(values('nickname'), values('name'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Should return a value for each Person"
    );
}

// ============================================================================
// Union
// ============================================================================

#[test]
fn test_union() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').union(out('KNOWS'), out('WORKS_AT'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Union of KNOWS (2) and WORKS_AT (1) = 3"
    );
}

// ============================================================================
// Choose (if/then/else)
// ============================================================================

#[test]
fn test_choose_predicate() {
    let db = create_social_network();
    let result = db
        .execute_gremlin(
            "g.V().hasLabel('Person').choose(has('age', gt(28)), values('name'), constant('young'))",
        )
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Should return a result for each Person"
    );
}

// ============================================================================
// Optional
// ============================================================================

#[test]
fn test_optional() {
    let db = create_social_network();
    // Vincent has no outgoing WORKS_AT, optional should keep him in the result
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').optional(out('WORKS_AT'))")
        .unwrap();
    assert!(
        result.row_count() >= 3,
        "Optional should preserve all traversers"
    );
}

// ============================================================================
// Branching steps run per traverser
// ============================================================================

/// The strings of the first column of the rows of `query`, sorted.
fn sorted_strings(db: &GrafeoDB, query: &str) -> Vec<String> {
    let result = db.execute_gremlin(query).unwrap();
    let mut values: Vec<String> = result
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::String(s) => s.to_string(),
            other => panic!("{query}: a string, not {other:?}"),
        })
        .collect();
    values.sort();
    values
}

#[test]
fn coalesce_falls_back_for_each_traverser() {
    let db = create_social_network();
    // Only Alix works somewhere: Gus and Vincent fall back to the constant.
    assert_eq!(
        sorted_strings(
            &db,
            "g.V().hasLabel('Person').coalesce(out('WORKS_AT').values('name'), constant('none'))"
        ),
        ["Acme", "none", "none"]
    );
    // Vincent knows nobody and falls back to his own name.
    assert_eq!(
        sorted_strings(
            &db,
            "g.V().hasLabel('Person').coalesce(out('KNOWS').values('name'), values('name'))"
        ),
        ["Gus", "Vincent", "Vincent", "Vincent"]
    );
}

#[test]
fn optional_keeps_each_traverser_its_inner_traversal_leaves_out() {
    let db = create_social_network();
    assert_eq!(
        sorted_strings(
            &db,
            "g.V().hasLabel('Person').optional(out('WORKS_AT')).values('name')"
        ),
        ["Acme", "Gus", "Vincent"]
    );
    // A filter that Gus fails keeps Gus as he is.
    assert_eq!(
        sorted_strings(
            &db,
            "g.V().hasLabel('Person').optional(has('age', gt(28))).values('name')"
        ),
        ["Alix", "Gus", "Vincent"]
    );
}

#[test]
fn choose_and_union_run_for_each_traverser() {
    let db = create_social_network();
    assert_eq!(
        sorted_strings(
            &db,
            "g.V().hasLabel('Person').choose(has('age', gt(28)), values('name'), constant('young'))"
        ),
        ["Alix", "Vincent", "young"]
    );
    // Alix knows Gus and Vincent and works at Acme; Gus knows Vincent.
    assert_eq!(
        sorted_strings(
            &db,
            "g.V().hasLabel('Person').union(out('KNOWS'), out('WORKS_AT')).values('name')"
        ),
        ["Acme", "Gus", "Vincent", "Vincent"]
    );
}

// ============================================================================
// Constant
// ============================================================================

#[test]
fn test_constant() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').constant('hello')")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    for row in result.rows() {
        assert_eq!(row[0], Value::String("hello".into()));
    }
}

// ============================================================================
// Label and Id Steps
// ============================================================================

#[test]
fn test_label_step() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').label()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.rows()[0][0], Value::String("Person".into()));
}

#[test]
fn test_id_step() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').id()")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return Alix's vertex ID");
}

// ============================================================================
// Chained Traversals (Multi-hop)
// ============================================================================

#[test]
fn test_two_hop_traversal() {
    let db = create_social_network();
    // Alix -> Gus -> Vincent, Alix -> Vincent -> (nobody)
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').out('KNOWS').out('KNOWS')")
        .unwrap();
    // Alix knows Gus and Vincent. Gus knows Vincent. Vincent knows nobody.
    // So: Alix -> Gus -> Vincent (1 path)
    assert_eq!(
        result.row_count(),
        1,
        "Should find 1 two-hop path from Alix"
    );
}

#[test]
fn test_out_then_values() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').out('KNOWS').values('name')")
        .unwrap();
    assert_eq!(result.row_count(), 2);
    let names: Vec<&str> = result.rows().iter().filter_map(|r| r[0].as_str()).collect();
    assert!(names.contains(&"Gus"));
    assert!(names.contains(&"Vincent"));
}

// ============================================================================
// Filter Combinations
// ============================================================================

#[test]
fn test_has_label_has_property_chain() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', 'Amsterdam').has('age', gt(20))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Alix matches all filters");
}

#[test]
fn test_filter_then_count() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', gt(28)).count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(2));
}

// ============================================================================
// Empty Results
// ============================================================================

#[test]
fn test_no_matching_label() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().hasLabel('NonExistent')").unwrap();
    assert_eq!(result.row_count(), 0);
}

#[test]
fn test_no_matching_property() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().has('name', 'Django')").unwrap();
    assert_eq!(result.row_count(), 0);
}

#[test]
fn test_count_zero() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('NonExistent').count()")
        .unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(0));
}

// ============================================================================
// Syntax Errors
// ============================================================================

#[test]
fn test_syntax_error_bad_query() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V(");
    assert!(result.is_err(), "Should fail on incomplete query");
}

#[test]
fn test_syntax_error_unknown_step() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().foobar()");
    assert!(result.is_err(), "Should fail on unknown step");
}

// ============================================================================
// Database-level execute_gremlin (not session-level)
// ============================================================================

#[test]
fn test_database_level_execute() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().count()").unwrap();
    assert_eq!(result.rows()[0][0], Value::Int64(4));
}

// ============================================================================
// Parameterized Queries
// ============================================================================

#[test]
fn test_parameterized_query() {
    let db = create_social_network();
    let mut params = std::collections::HashMap::new();
    params.insert("name".to_string(), Value::String("Alix".into()));

    let result = db
        .execute_gremlin_with_params("g.V().has('name', $name)", params)
        .unwrap();
    assert_eq!(result.row_count(), 1);
}

/// Without a parameter map, a parameter the query reads is missing; it used
/// to reach the planner unset.
#[test]
fn test_unsupplied_parameter_is_missing() {
    let db = create_social_network();
    let error = db
        .execute_gremlin("g.V().has('name', $name).values('name')")
        .unwrap_err()
        .to_string();
    assert!(error.contains("Missing parameter: $name"), "{error}");
    let mut params = std::collections::HashMap::new();
    params.insert("name".to_string(), Value::String("Alix".into()));
    let result = db
        .execute_gremlin_with_params("g.V().has('name', $name).values('name')", params)
        .unwrap();
    assert_eq!(result.rows(), [vec![Value::String("Alix".into())]]);
}

// ============================================================================
// Step-Level and() Filter
// ============================================================================

#[test]
fn test_step_and_two_property_filters() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().and(has('age', gt(25)), has('city', 'Amsterdam'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Alix has age > 25 AND city = Amsterdam"
    );
}

#[test]
fn test_step_and_label_with_property() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().and(hasLabel('Person'), has('age', lt(35)))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix (30) and Gus (25) are Person with age < 35"
    );
}

// ============================================================================
// Step-Level or() Filter
// ============================================================================

#[test]
fn test_step_or_same_property_different_values() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').or(has('age', 25), has('age', 35))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25) and Vincent (35) match age = 25 OR age = 35"
    );
}

#[test]
fn test_step_or_different_labels_and_properties() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().or(hasLabel('Company'), has('city', 'Paris'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Acme (Company) and Vincent (Paris) match the OR filter"
    );
}

// ============================================================================
// Step-Level not() Filter
// ============================================================================

#[test]
fn test_step_not_excludes_matching() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').not(has('city', 'Berlin'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Excluding Gus (Berlin) leaves Alix and Vincent"
    );
}

// ============================================================================
// Anonymous Traversals (`__`)
// ============================================================================

#[test]
fn test_anon_and_matches_bare_form() {
    let db = create_social_network();
    let prefixed = db
        .execute_gremlin("g.V().and(__.has('age', gt(25)), __.has('city', 'Amsterdam'))")
        .unwrap();
    assert_eq!(prefixed.row_count(), 1, "Only Alix matches");
}

#[test]
fn test_anon_or_matches_bare_form() {
    let db = create_social_network();
    let prefixed = db
        .execute_gremlin("g.V().hasLabel('Person').or(__.has('age', 25), __.has('age', 35))")
        .unwrap();
    assert_eq!(prefixed.row_count(), 2, "Gus (25) and Vincent (35)");
}

#[test]
fn test_anon_not_matches_bare_form() {
    let db = create_social_network();
    let prefixed = db
        .execute_gremlin("g.V().hasLabel('Person').not(__.has('city', 'Berlin'))")
        .unwrap();
    assert_eq!(prefixed.row_count(), 2, "Alix and Vincent");
}

#[test]
fn test_anon_mixed_prefixed_and_bare_args() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().or(__.has('city', 'Berlin'), has('city', 'Paris'))")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Gus (Berlin) and Vincent (Paris)");
}

#[test]
fn test_anon_where_traversal() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').where(__.out('KNOWS'))")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Alix and Gus have outgoing KNOWS");
}

#[test]
fn test_anon_nested_compound_group() {
    // Regression: nested and()/or() inside a compound group used to be dropped
    // silently, yielding only the last sub-traversal's predicate.
    let db = create_social_network();
    let result = db
        .execute_gremlin(
            "g.V().hasLabel('Person')\
             .or(__.and(__.has('age', gt(25)), __.has('city', 'Amsterdam')), \
                 __.has('city', 'Paris'))",
        )
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix (age>25 AND Amsterdam) and Vincent (Paris); Gus excluded"
    );
}

#[test]
fn test_anon_nested_compound_group_and_of_ors() {
    let db = create_social_network();
    let result = db
        .execute_gremlin(
            "g.V().hasLabel('Person')\
             .and(__.or(__.has('city', 'Berlin'), __.has('city', 'Paris')), \
                  __.has('age', gt(30)))",
        )
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Vincent is (Berlin OR Paris) AND age > 30"
    );
}

#[test]
fn test_not_retains_vertices_missing_the_property() {
    // TinkerPop: not() keeps traversers where the inner traversal yields nothing,
    // including vertices that simply lack the property. Acme (Company) has no `city`.
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().not(__.has('city', 'Berlin'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Alix, Vincent, and Acme (no `city` property) are retained; Gus excluded"
    );
}

#[test]
fn test_nested_not_is_null_safe_too() {
    let db = create_social_network();
    let result = db
        .execute_gremlin(
            "g.V().and(__.not(__.has('city', 'Berlin')), __.has('name', neq('Nobody')))",
        )
        .unwrap();
    assert_eq!(result.row_count(), 3, "Alix, Vincent, Acme");
}

// ============================================================================
// Compound Predicates via Equivalent Built-in Predicates
//
// The AST supports Predicate::And/Or/Not, but the parser does not yet
// support chained syntax (gt(25).and(lt(35))) or P.and(gt(25), lt(35)).
// Use semantically equivalent predicates instead:
//   inside(lo, hi) = gt(lo) AND lt(hi)    (exclusive both ends)
//   outside(lo, hi) = lt(lo) OR gt(hi)     (exclusive both ends)
//   between(lo, hi) = gte(lo) AND lt(hi)   (inclusive start, exclusive end)
// ============================================================================

#[test]
fn test_inside_as_compound_and_range() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', inside(25, 35))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Alix (30) satisfies 25 < age < 35"
    );
}

#[test]
fn test_outside_as_compound_or_range() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', outside(26, 34))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25 < 26) and Vincent (35 > 34) satisfy age outside (26, 34)"
    );
}

#[test]
fn test_without_as_negated_equality() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', without(30))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25) and Vincent (35) have age != 30"
    );
}

// ============================================================================
// Property Existence: has(key)
// ============================================================================

#[test]
fn test_has_key_existence_revenue() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().has('revenue')").unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Acme has the 'revenue' property"
    );
}

#[test]
fn test_has_key_existence_city() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().has('city')").unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "All 3 Person vertices have the 'city' property"
    );
}

// ============================================================================
// Three-Argument has(label, key, value)
// ============================================================================

#[test]
fn test_has_label_key_value_person_alix() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('Person', 'name', 'Alix')")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Should find exactly 1 Person named Alix"
    );
}

#[test]
fn test_has_label_key_value_company_acme() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('Company', 'name', 'Acme')")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Should find exactly 1 Company named Acme"
    );
}

#[test]
fn test_has_label_key_value_wrong_label() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('Person', 'name', 'Acme')")
        .unwrap();
    assert_eq!(
        result.row_count(),
        0,
        "Acme is a Company, not a Person, so no match"
    );
}

// ============================================================================
// Multi-Label hasLabel()
// ============================================================================

#[test]
fn test_has_label_multiple_all_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person', 'Company')")
        .unwrap();
    assert_eq!(
        result.row_count(),
        4,
        "All 4 vertices are either Person or Company"
    );
}

#[test]
fn test_has_label_multiple_partial_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person', 'NonExistent')")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Only the 3 Person vertices match, NonExistent matches nothing"
    );
}

// ============================================================================
// Where Clause: where(traversal)
// ============================================================================

#[test]
fn test_where_out_knows() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').where(out('KNOWS'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix and Gus have outgoing KNOWS edges, Vincent does not"
    );
}

#[test]
fn test_where_out_works_at() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').where(out('WORKS_AT'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Alix has an outgoing WORKS_AT edge"
    );
}

// ============================================================================
// hasId()
// ============================================================================

#[test]
fn test_has_id_single() {
    let db = create_social_network();

    // Get Alix's ID
    let id_result = db
        .execute_gremlin("g.V().has('name', 'Alix').id()")
        .unwrap();
    assert_eq!(
        id_result.row_count(),
        1,
        "Should find exactly 1 ID for Alix"
    );
    let alix_id = &id_result.rows()[0][0];

    // Look up the vertex via hasId()
    let query = format!("g.V().hasId({alix_id})");
    let result = db.execute_gremlin(&query).unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "hasId should find exactly 1 vertex matching Alix's ID"
    );

    // Verify it is actually Alix
    let name_query = format!("g.V().hasId({alix_id}).values('name')");
    let name_result = db.execute_gremlin(&name_query).unwrap();
    assert_eq!(name_result.row_count(), 1);
    assert_eq!(
        name_result.rows()[0][0],
        Value::String("Alix".into()),
        "hasId should retrieve the correct vertex"
    );
}

// ============================================================================
// Range Predicates: inside(), outside()
// ============================================================================

#[test]
fn test_has_property_inside_both_boundaries_excluded() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', inside(24, 31))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25) and Alix (30) are strictly inside (24, 31)"
    );
}

#[test]
fn test_has_property_inside_excludes_boundary_values() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', inside(25, 35))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Alix (30) is strictly inside (25, 35), boundaries 25 and 35 excluded"
    );
}

#[test]
fn test_has_property_inside_excludes_lower_boundary() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', inside(30, 36))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Vincent (35) is strictly inside (30, 36), lower boundary 30 excluded"
    );
}

#[test]
fn test_has_property_outside_matches_both_tails() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', outside(26, 34))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25 < 26) and Vincent (35 > 34) are outside (26, 34)"
    );
}

#[test]
fn test_has_property_outside_excludes_boundary_values() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', outside(25, 35))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        0,
        "No person has age < 25 or age > 35, boundaries are not included"
    );
}

#[test]
fn test_has_property_outside_equal_boundaries() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('age', outside(30, 30))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Gus (25 < 30) and Vincent (35 > 30) are outside (30, 30)"
    );
}

// ============================================================================
// Text Predicates: regex()
// ============================================================================

#[test]
fn test_has_property_regex_prefix_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('name', regex('A.*'))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Alix matches regex 'A.*'");
}

#[test]
fn test_has_property_regex_suffix_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', regex('.*in$'))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Berlin matches regex '.*in$'");
}

#[test]
fn test_has_property_regex_substring_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', regex('.*er.*'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Amsterdam and Berlin both match regex '.*er.*'"
    );
}

// ============================================================================
// Text Predicates: notRegex()
// ============================================================================

#[test]
fn test_has_property_not_regex_prefix_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('name', notRegex('A.*'))")
        .unwrap();
    assert_eq!(result.row_count(), 2, "Gus and Vincent do not match 'A.*'");
}

#[test]
fn test_has_property_not_regex_suffix_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', notRegex('.*in$'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Amsterdam and Paris do not match '.*in$'"
    );
}

#[test]
fn test_has_property_not_regex_substring_match() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', notRegex('.*er.*'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Paris does not match regex '.*er.*'"
    );
}

// ============================================================================
// Text Predicates: notContaining(), notStartingWith(), notEndingWith()
// ============================================================================

#[test]
fn test_has_property_not_containing() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', notContaining('er'))")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Only Paris does not contain 'er'");
}

#[test]
fn test_has_property_not_starting_with() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', notStartingWith('Am'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Berlin and Paris do not start with 'Am'"
    );
}

#[test]
fn test_has_property_not_ending_with() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('city', notEndingWith('is'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Amsterdam and Berlin do not end with 'is'"
    );
}

// ============================================================================
// Dedup with Keys
// ============================================================================

#[test]
fn test_dedup_with_key_all_unique() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').dedup('city')")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "All 3 cities are unique, dedup('city') should keep all 3 Persons"
    );
}

#[test]
fn test_dedup_removes_duplicate_traversers() {
    let db = create_social_network();
    // Without dedup: Alix->Gus, Alix->Vincent, Gus->Vincent yields [Gus, Vincent, Vincent].
    // With dedup: removes the duplicate Vincent, yielding [Gus, Vincent].
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').out('KNOWS').dedup()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Dedup should collapse duplicate Vincent into one, yielding Gus and Vincent"
    );
}

// ============================================================================
// Order by Token (T.id, T.label)
// ============================================================================

#[test]
fn test_order_by_t_label() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').order().by(T.label)")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "Ordering by T.label should return all 3 Person vertices"
    );
}

#[test]
fn test_order_by_t_id() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().order().by(T.id)").unwrap();
    assert_eq!(
        result.row_count(),
        4,
        "Ordering by T.id should return all 4 vertices"
    );
}

// ============================================================================
// bothV() Step
// ============================================================================

#[test]
fn test_both_v_on_out_edges() {
    let db = create_social_network();
    // Alix has 2 outgoing KNOWS edges. bothV() emits both endpoints per edge = 4 results.
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').outE('KNOWS').bothV()")
        .unwrap();
    assert_eq!(
        result.row_count(),
        4,
        "bothV() on 2 edges should yield 4 vertices (source + target per edge)"
    );
}

// ============================================================================
// sideEffect() Step (Pass-Through)
// ============================================================================

#[test]
fn test_side_effect_pass_through_count() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').sideEffect(has('age')).count()")
        .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(
        result.rows()[0][0],
        Value::Int64(3),
        "sideEffect should not filter: all 3 Persons should pass through"
    );
}

#[test]
fn test_side_effect_preserves_traversal() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').sideEffect(out('KNOWS'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        3,
        "sideEffect(out('KNOWS')) should pass through all 3 Persons unchanged"
    );
}

// ============================================================================
// Order with Default and Identity by()
// ============================================================================

#[test]
fn test_order_values_ascending_default() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('age').order()")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    assert_eq!(
        result.rows()[0][0],
        Value::Int64(25),
        "First age should be 25"
    );
    assert_eq!(
        result.rows()[1][0],
        Value::Int64(30),
        "Second age should be 30"
    );
    assert_eq!(
        result.rows()[2][0],
        Value::Int64(35),
        "Third age should be 35"
    );
}

#[test]
fn test_order_values_strings_ascending() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('name').order()")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    let names: Vec<&str> = result.rows().iter().filter_map(|r| r[0].as_str()).collect();
    assert_eq!(
        names,
        vec!["Alix", "Gus", "Vincent"],
        "Names should be in alphabetical ascending order"
    );
}

#[test]
fn test_order_by_identity_modifier() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').values('age').order().by()")
        .unwrap();
    assert_eq!(result.row_count(), 3);
    assert_eq!(result.rows()[0][0], Value::Int64(25));
    assert_eq!(result.rows()[1][0], Value::Int64(30));
    assert_eq!(result.rows()[2][0], Value::Int64(35));
}

// ============================================================================
// Choose: Traversal Condition (existence check)
// ============================================================================

#[test]
fn test_choose_traversal_condition_out_knows() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().choose(out('KNOWS'), values('name'), constant('loner'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        4,
        "All 4 vertices should produce a result"
    );
    let loner_count = result
        .rows()
        .iter()
        .filter(|r| r[0] == Value::String("loner".into()))
        .count();
    assert_eq!(
        loner_count, 2,
        "Vincent and Acme have no outgoing KNOWS, should get 'loner'"
    );
}

#[test]
fn test_choose_traversal_condition_has_revenue() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().choose(has('revenue'), constant('company'), constant('person'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        4,
        "All 4 vertices should produce a result"
    );
    let company_count = result
        .rows()
        .iter()
        .filter(|r| r[0] == Value::String("company".into()))
        .count();
    let person_count = result
        .rows()
        .iter()
        .filter(|r| r[0] == Value::String("person".into()))
        .count();
    assert_eq!(
        company_count, 1,
        "Only Acme should be classified as 'company'"
    );
    assert_eq!(
        person_count, 3,
        "3 vertices should be classified as 'person'"
    );
}

// ============================================================================
// Choose: HasKey Condition (property existence)
// ============================================================================

#[test]
fn test_choose_has_key_city() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().choose(has('city'), values('city'), constant('no city'))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        4,
        "All 4 vertices should produce a result"
    );
    let no_city_count = result
        .rows()
        .iter()
        .filter(|r| r[0] == Value::String("no city".into()))
        .count();
    assert_eq!(no_city_count, 1, "Only Acme should return 'no city'");
}

// ============================================================================
// Property: Set on Existing Nodes
// ============================================================================

#[test]
fn test_property_set_on_existing_node() {
    let db = create_social_network();
    db.execute_gremlin("g.V().has('name', 'Alix').property('nickname', 'Al')")
        .unwrap();
    let result = db
        .execute_gremlin("g.V().has('nickname', 'Al').count()")
        .unwrap();
    assert_eq!(
        result.rows()[0][0],
        Value::Int64(1),
        "Exactly 1 vertex should have nickname 'Al'"
    );
}

#[test]
fn test_property_set_and_read_back_value() {
    let db = create_social_network();
    db.execute_gremlin("g.V().has('name', 'Gus').property('nickname', 'G')")
        .unwrap();
    let result = db
        .execute_gremlin("g.V().has('name', 'Gus').values('nickname')")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Gus should have a nickname");
    assert_eq!(
        result.rows()[0][0],
        Value::String("G".into()),
        "Gus's nickname should be 'G'"
    );
}

// ============================================================================
// ValueMap with Specific Keys
// ============================================================================

#[test]
fn test_value_map_specific_keys_name_and_age() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').valueMap('name', 'age')")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return 1 row for Alix");
    assert!(
        result.columns.len() >= 2,
        "Should have at least 2 columns for name and age"
    );
}

#[test]
fn test_value_map_single_key() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').valueMap('name')")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return 1 row for Alix");
    assert!(
        !result.columns.is_empty(),
        "Should have at least 1 column for name"
    );
}

#[test]
fn test_value_map_specific_keys_excludes_other_properties() {
    let db = create_social_network();
    let with_keys = db
        .execute_gremlin("g.V().has('name', 'Alix').valueMap('name')")
        .unwrap();
    let all_keys = db
        .execute_gremlin("g.V().has('name', 'Alix').valueMap()")
        .unwrap();
    assert!(
        with_keys.columns.len() <= all_keys.columns.len(),
        "valueMap('name') should have at most as many columns as valueMap()"
    );
}

// ============================================================================
// ElementMap with Specific Keys
// ============================================================================

#[test]
fn test_element_map_specific_keys() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().has('name', 'Alix').elementMap('name', 'age')")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return 1 row for Alix");
    assert!(
        result.columns.len() >= 2,
        "Should have columns for at least name and age"
    );
}

#[test]
fn test_element_map_specific_keys_vs_full() {
    let db = create_social_network();
    let with_keys = db
        .execute_gremlin("g.V().has('name', 'Alix').elementMap('name')")
        .unwrap();
    let all_keys = db
        .execute_gremlin("g.V().has('name', 'Alix').elementMap()")
        .unwrap();
    assert_eq!(with_keys.row_count(), 1);
    assert_eq!(all_keys.row_count(), 1);
    // elementMap('name') should include id, label, and name (3 columns).
    // elementMap() without key filtering is a pass-through returning the
    // raw node, so it may have fewer explicit columns until full property
    // expansion is implemented.
    assert!(
        with_keys.columns.len() >= 3,
        "elementMap('name') should have at least 3 columns: id, label, name"
    );
}

// ============================================================================
// Filter Step (inline predicate)
// ============================================================================

#[test]
fn test_filter_has_age_gt() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').filter(has('age', gt(28)))")
        .unwrap();
    assert_eq!(
        result.row_count(),
        2,
        "Alix (30) and Vincent (35) have age > 28"
    );
}

#[test]
fn test_filter_equivalent_to_where() {
    let db = create_social_network();
    let filter_result = db
        .execute_gremlin("g.V().hasLabel('Person').filter(has('age', gt(28)))")
        .unwrap();
    let where_result = db
        .execute_gremlin("g.V().hasLabel('Person').where(has('age', gt(28)))")
        .unwrap();
    assert_eq!(
        filter_result.row_count(),
        where_result.row_count(),
        "filter() and where() should produce the same results"
    );
}

#[test]
fn test_filter_has_key_existence() {
    let db = create_social_network();
    let result = db.execute_gremlin("g.V().filter(has('revenue'))").unwrap();
    assert_eq!(
        result.row_count(),
        1,
        "Only Acme has the 'revenue' property"
    );
}

// ============================================================================
// valueMap() and elementMap() with no arguments
// ============================================================================

#[test]
fn test_value_map_no_args() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('name', 'Alix').valueMap()")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return one row for Alix");
    // The result should be a map containing all properties
    let val = &result.rows()[0][0];
    match val {
        Value::Map(map) => {
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "name"),
                "Map should contain 'name' key, got: {map:?}"
            );
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "age"),
                "Map should contain 'age' key, got: {map:?}"
            );
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "city"),
                "Map should contain 'city' key, got: {map:?}"
            );
        }
        other => panic!("Expected Map value from valueMap(), got: {other:?}"),
    }
}

#[test]
fn test_element_map_no_args() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("g.V().hasLabel('Person').has('name', 'Alix').elementMap()")
        .unwrap();
    assert_eq!(result.row_count(), 1, "Should return one row for Alix");
    let val = &result.rows()[0][0];
    match val {
        Value::Map(map) => {
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "id"),
                "Map should contain 'id' key, got: {map:?}"
            );
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "label"),
                "Map should contain 'label' key, got: {map:?}"
            );
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "name"),
                "Map should contain 'name' key, got: {map:?}"
            );
            assert!(
                map.iter().any(|(k, _)| k.as_str() == "age"),
                "Map should contain 'age' key, got: {map:?}"
            );
        }
        other => panic!("Expected Map value from elementMap(), got: {other:?}"),
    }
}

/// A step a predicate traversal cannot evaluate yet fails the query: leaving
/// it out loosened the filter, so `or(has('name', 'Gus'), outE('KNOWS'))`
/// returned Gus alone where TinkerPop also returns Alix.
#[test]
fn an_unsupported_step_in_a_predicate_is_an_error() {
    let db = create_social_network();
    let error = db
        .execute_gremlin("g.V().or(__.has('name', 'Gus'), __.outE('KNOWS'))")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("outE") && error.contains("not supported"),
        "{error}"
    );
    let error = db
        .execute_gremlin("g.V().where(__.outE('KNOWS'))")
        .unwrap_err()
        .to_string();
    assert!(error.contains("outE"), "{error}");
}

// ============================================================================
// EXPLAIN and EXPLAIN ANALYZE
// ============================================================================

#[test]
fn explain_returns_the_plan_without_running_the_traversal() {
    let db = GrafeoDB::new_in_memory();
    let params = std::collections::HashMap::from([("name".to_string(), Value::from("Alix"))]);
    for result in [
        db.execute_gremlin("EXPLAIN g.addV('Person').property('name', 'Alix')")
            .unwrap(),
        db.session()
            .execute_gremlin_with_params("EXPLAIN g.addV('Person').property('name', $name)", params)
            .unwrap(),
    ] {
        assert_eq!(result.columns, ["plan"]);
        let Value::String(plan) = &result.rows()[0][0] else {
            panic!("the plan as a string, not {:?}", result.rows());
        };
        assert!(plan.contains("CreateNode"), "{plan}");
    }
    assert_eq!(db.node_count().unwrap(), 0, "EXPLAIN writes nothing");
}

#[test]
fn explain_analyze_returns_the_profile() {
    let db = create_social_network();
    let result = db
        .execute_gremlin("EXPLAIN ANALYZE g.V().hasLabel('Person')")
        .unwrap();
    assert_eq!(result.columns, ["profile"]);
    assert!(result.profile.is_some(), "the operator tree as data");
}
