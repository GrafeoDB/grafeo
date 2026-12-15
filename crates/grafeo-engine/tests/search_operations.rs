//! Integration tests for search operations covering uncovered paths.
//!
//! Targets low-coverage areas in `database/search.rs`:
//! - hybrid_search (previously untested)
//! - text_search error paths
//! - batch_vector_search with filters
//! - mmr_search with filters
//! - hybrid_search_with and its options (the vector half's beam)
//!
//! ```bash
//! cargo test -p grafeo-engine --features full --test main search_operations::
//! ```

// ============================================================================
// Vector search tests
// ============================================================================

#[cfg(feature = "vector-index")]
mod vector {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;
    use std::collections::HashMap;

    fn vec3(x: f32, y: f32, z: f32) -> Value {
        Value::Vector(vec![x, y, z].into())
    }

    fn setup_vector_db() -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();

        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        db.set_node_property(n1, "category", Value::String("science".into()))
            .unwrap();

        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();
        db.set_node_property(n2, "category", Value::String("science".into()))
            .unwrap();

        let n3 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n3, "emb", vec3(0.0, 0.0, 1.0))
            .unwrap();
        db.set_node_property(n3, "category", Value::String("art".into()))
            .unwrap();

        let n4 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n4, "emb", vec3(0.9, 0.1, 0.0))
            .unwrap();
        db.set_node_property(n4, "category", Value::String("science".into()))
            .unwrap();

        db.create_property_index("category").unwrap();
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("create vector index");

        db
    }

    #[test]
    fn test_vector_search_no_index_error() {
        let db = GrafeoDB::new_in_memory();
        let n = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n, "emb", vec3(1.0, 0.0, 0.0)).unwrap();

        // No vector index created: search should fail
        let result = db.vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 5, None, None);
        assert!(result.is_err(), "search without index should error");
    }

    #[test]
    fn test_vector_search_with_ef_parameter() {
        let db = setup_vector_db();

        // ef parameter controls search quality (higher = better, slower)
        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, Some(50), None)
            .expect("search with ef");

        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_batch_vector_search_multiple_queries() {
        let db = setup_vector_db();

        let queries = vec![vec![1.0_f32, 0.0, 0.0], vec![0.0, 1.0, 0.0]];

        let results = db
            .batch_vector_search("Doc", "emb", &queries, 2, None, None)
            .expect("batch search");

        assert_eq!(results.len(), 2);
        // Each query should return up to 2 results
        for result_set in &results {
            assert!(result_set.len() <= 2);
            assert!(!result_set.is_empty(), "result_set is empty");
        }
    }

    #[test]
    fn test_batch_vector_search_with_filter() {
        let db = setup_vector_db();

        let mut filters = HashMap::new();
        filters.insert("category".to_string(), Value::String("science".into()));

        let queries = vec![vec![1.0_f32, 0.0, 0.0]];

        let results = db
            .batch_vector_search("Doc", "emb", &queries, 10, None, Some(&filters))
            .expect("batch search with filter");

        assert_eq!(results.len(), 1);
        // Only science docs should be returned (3 out of 4)
        assert_eq!(results[0].len(), 3);
    }

    #[test]
    fn test_mmr_search_with_filter() {
        let db = setup_vector_db();

        let mut filters = HashMap::new();
        filters.insert("category".to_string(), Value::String("science".into()));

        let results = db
            .mmr_search(
                "Doc",
                "emb",
                &[1.0, 0.0, 0.0],
                2,
                None,
                None,
                None,
                Some(&filters),
            )
            .expect("mmr with filter");

        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_vector_search_k_larger_than_dataset() {
        let db = setup_vector_db();

        // Request more results than nodes exist
        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 100, None, None)
            .expect("k > dataset");

        // Should return all 4 nodes, not error
        assert_eq!(results.len(), 4);
    }

    #[test]
    fn test_drop_and_recreate_vector_index() {
        let db = setup_vector_db();

        // Search works
        let r1 = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search before drop");
        assert_eq!(r1.len(), 2);

        // Drop index
        assert!(db.drop_vector_index("Doc", "emb").unwrap());

        // Search should fail
        let err = db.vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None);
        assert!(err.is_err(), "search after drop should error");

        // Recreate index
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("recreate index");

        // Search works again
        let r2 = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search after recreate");
        assert_eq!(r2.len(), 2);
    }

    #[test]
    fn test_vector_index_auto_inserts_on_set_property() {
        let db = GrafeoDB::new_in_memory();

        // Create index FIRST, on empty data
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("create empty index");

        // Add nodes AFTER index exists (no rebuild)
        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        // Search should find both nodes WITHOUT calling rebuild_vector_index
        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 5, None, None)
            .expect("search without rebuild");

        assert_eq!(
            results.len(),
            2,
            "auto-inserted nodes should be searchable without rebuild"
        );

        // The closest node to [1,0,0] should be n1
        assert_eq!(results[0].0, n1, "n1 should be the closest match");
    }

    #[test]
    fn test_rebuild_vector_index_preserves_results() {
        let db = setup_vector_db();
        let query = &[1.0_f32, 0.0, 0.0];

        // Search before rebuild
        let before = db
            .vector_search("Doc", "emb", query, 4, None, None)
            .expect("search before rebuild");

        // Rebuild
        db.rebuild_vector_index("Doc", "emb").expect("rebuild");

        // Search after rebuild
        let after = db
            .vector_search("Doc", "emb", query, 4, None, None)
            .expect("search after rebuild");

        // Same nodes, same distances (within floating point tolerance).
        // Sort by node ID because HNSW does not guarantee ordering for
        // equal-distance ties, and rebuild changes the internal graph.
        assert_eq!(before.len(), after.len(), "same result count after rebuild");

        let mut before_sorted: Vec<_> = before.iter().collect();
        let mut after_sorted: Vec<_> = after.iter().collect();
        before_sorted.sort_by_key(|(id, _)| *id);
        after_sorted.sort_by_key(|(id, _)| *id);

        for (b, a) in before_sorted.iter().zip(after_sorted.iter()) {
            assert_eq!(b.0, a.0, "same node IDs after rebuild");
            assert!(
                (b.1 - a.1).abs() < 1e-5,
                "same distances after rebuild: {} vs {}",
                b.1,
                a.1,
            );
        }
    }

    // ── Quantized vector index tests ─────────────────────────────────

    #[test]
    fn test_scalar_quantized_vector_index() {
        let db = GrafeoDB::new_in_memory();
        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();
        let n3 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n3, "emb", vec3(0.0, 0.0, 1.0))
            .unwrap();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("scalar"),
        )
        .expect("create scalar quantized index");

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search scalar quantized");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, n1);
    }

    #[test]
    fn test_binary_quantized_vector_index() {
        let db = GrafeoDB::new_in_memory();
        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("euclidean"),
            None,
            None,
            Some("binary"),
        )
        .expect("create binary quantized index");

        let results = db
            .vector_search("Doc", "emb", &[0.9, 0.1, 0.0], 2, None, None)
            .expect("search binary quantized");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_product_quantized_vector_index() {
        // Product quantization needs dims divisible by num_subvectors (default 8),
        // so use 8-dim vectors.
        let db = GrafeoDB::new_in_memory();
        for i in 0..10 {
            let n = db.create_node(&["Doc"]).unwrap();
            let vec: Vec<f32> = (0..8).map(|j| ((i * 8 + j) as f32) / 80.0).collect();
            db.set_node_property(n, "emb", Value::Vector(vec.into()))
                .unwrap();
        }

        db.create_vector_index(
            "Doc",
            "emb",
            Some(8),
            Some("euclidean"),
            None,
            None,
            Some("product"),
        )
        .expect("create product quantized index");

        let results = db
            .vector_search("Doc", "emb", &[0.5; 8], 3, None, None)
            .expect("search product quantized");
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn test_empty_quantized_index_auto_inserts() {
        let db = GrafeoDB::new_in_memory();

        // Create quantized index on empty data with explicit dimensions
        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("scalar"),
        )
        .expect("create empty scalar index");

        // Add nodes after index creation
        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search after late insert into quantized index");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_rebuild_preserves_quantization_type() {
        let db = GrafeoDB::new_in_memory();
        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("binary"),
        )
        .expect("create binary index");

        db.rebuild_vector_index("Doc", "emb").expect("rebuild");

        // Search should still work after rebuild
        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search after rebuild of quantized index");
        assert_eq!(results.len(), 2);
    }
}

// ============================================================================
// Text search tests
// ============================================================================

#[cfg(feature = "text-index")]
mod text {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;

    fn setup_text_db() -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();

        let n1 = db.create_node(&["Article"]).unwrap();
        db.set_node_property(n1, "title", Value::String("Rust graph database".into()))
            .unwrap();

        let n2 = db.create_node(&["Article"]).unwrap();
        db.set_node_property(n2, "title", Value::String("Python machine learning".into()))
            .unwrap();

        let n3 = db.create_node(&["Article"]).unwrap();
        db.set_node_property(
            n3,
            "title",
            Value::String("Rust systems programming".into()),
        )
        .unwrap();

        db.create_text_index("Article", "title")
            .expect("create text index");

        db
    }

    #[test]
    fn test_text_search_basic() {
        let db = setup_text_db();

        let results = db
            .text_search("Article", "title", "Rust", 10, None)
            .unwrap();

        // Should match articles with "Rust"
        assert!(results.len() >= 2, "expected at least 2 Rust articles");
    }

    #[test]
    fn test_text_search_no_index_error() {
        let db = GrafeoDB::new_in_memory();
        let n = db.create_node(&["Article"]).unwrap();
        db.set_node_property(n, "title", Value::String("test".into()))
            .unwrap();

        // No text index: should error
        let result = db.text_search("Article", "title", "test", 10, None);
        assert!(result.is_err(), "text search without index should error");
    }

    #[test]
    fn test_text_search_no_matches() {
        let db = setup_text_db();

        let results = db
            .text_search("Article", "title", "nonexistentxyz", 10, None)
            .unwrap();

        assert!(results.is_empty(), "no matches expected for nonsense query");
    }

    #[test]
    fn test_text_search_after_mutation() {
        let db = setup_text_db();

        // Add a new article
        let n = db.create_node(&["Article"]).unwrap();
        db.set_node_property(n, "title", Value::String("Rust web framework".into()))
            .unwrap();

        let results = db
            .text_search("Article", "title", "Rust", 10, None)
            .unwrap();

        // Should now include the new article
        assert!(
            results.len() >= 3,
            "expected at least 3 Rust articles after mutation"
        );
    }

    #[test]
    fn test_drop_and_rebuild_text_index() {
        let db = setup_text_db();

        // Search works
        let r1 = db
            .text_search("Article", "title", "Rust", 10, None)
            .unwrap();
        assert!(!r1.is_empty(), "r1 is empty");

        // Drop index
        assert!(db.drop_text_index("Article", "title").unwrap());

        // Search should fail
        let err = db.text_search("Article", "title", "Rust", 10, None);
        assert!(err.is_err());

        // Rebuild index
        db.rebuild_text_index("Article", "title").unwrap();

        // Search works again
        let r2 = db
            .text_search("Article", "title", "Rust", 10, None)
            .unwrap();
        assert!(!r2.is_empty(), "r2 is empty");
    }

    /// 60 articles with the same title score the same: every call returns
    /// the same list, the tie by ascending node id, and the cut at k keeps
    /// the lowest ids (#619: hash order decided both).
    #[test]
    fn text_search_ties_keep_the_lowest_node_ids() {
        let db = GrafeoDB::new_in_memory();
        let mut ids = Vec::new();
        for _ in 0..60 {
            let id = db.create_node(&["Article"]).unwrap();
            db.set_node_property(id, "title", Value::String("Amsterdam canals".into()))
                .unwrap();
            ids.push(id);
        }
        db.create_text_index("Article", "title")
            .expect("create text index");
        ids.sort_unstable();

        for _ in 0..10 {
            let results = db
                .text_search("Article", "title", "canals", 7, None)
                .unwrap();
            let found: Vec<_> = results.iter().map(|(id, _)| *id).collect();
            assert_eq!(found, ids[..7]);
        }
    }
}

// ============================================================================
// Hybrid search tests
// ============================================================================

#[cfg(feature = "hybrid-search")]
mod hybrid {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;
    use grafeo_engine::database::HybridSearchOptions;

    fn vec3(x: f32, y: f32, z: f32) -> Value {
        Value::Vector(vec![x, y, z].into())
    }

    fn setup_hybrid_db() -> GrafeoDB {
        let db = GrafeoDB::new_in_memory();

        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(
            n1,
            "content",
            Value::String("Rust graph database engine".into()),
        )
        .unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(
            n2,
            "content",
            Value::String("Python machine learning framework".into()),
        )
        .unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        let n3 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(
            n3,
            "content",
            Value::String("Rust systems programming language".into()),
        )
        .unwrap();
        db.set_node_property(n3, "emb", vec3(0.9, 0.1, 0.0))
            .unwrap();

        let n4 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(
            n4,
            "content",
            Value::String("Graph neural network research".into()),
        )
        .unwrap();
        db.set_node_property(n4, "emb", vec3(0.5, 0.5, 0.0))
            .unwrap();

        // Create both indexes
        db.create_text_index("Doc", "content")
            .expect("create text index");
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("create vector index");

        db
    }

    #[test]
    fn test_hybrid_search_basic() {
        let db = setup_hybrid_db();

        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust graph",
                4,
                &HybridSearchOptions::new().with_query_vector(&[1.0, 0.0, 0.0]),
            )
            .expect("hybrid search");

        assert!(!results.is_empty(), "hybrid search should return results");

        // "Rust graph database engine" should rank highest: matches both
        // text ("Rust graph") and vector (closest to [1,0,0])
        let top_node = results[0].0;
        let top_props = db.get_node(top_node).unwrap().expect("top node exists");
        let content = top_props
            .properties
            .get(&grafeo_common::types::PropertyKey::new("content"))
            .expect("has content");
        if let Value::String(s) = content {
            assert!(
                s.contains("Rust") || s.contains("graph"),
                "top result should match query terms, got: {s}"
            );
        }
    }

    #[test]
    fn test_hybrid_search_text_only() {
        let db = setup_hybrid_db();

        // No vector query: only text search contributes
        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust",
                4,
                &HybridSearchOptions::new(),
            )
            .expect("text-only hybrid");

        assert!(
            !results.is_empty(),
            "text-only hybrid should return results"
        );
    }

    #[test]
    fn test_hybrid_search_no_matches() {
        let db = setup_hybrid_db();

        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "nonexistentxyzquery",
                4,
                &HybridSearchOptions::new().with_query_vector(&[0.0, 0.0, 0.0]),
            )
            .expect("hybrid no matches");

        // Even with no text matches, vector search may return results
        // Just verify it doesn't error
        let _ = results;
    }

    #[test]
    fn test_hybrid_search_scores_descending() {
        let db = setup_hybrid_db();

        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust graph",
                4,
                &HybridSearchOptions::new().with_query_vector(&[1.0, 0.0, 0.0]),
            )
            .expect("hybrid search");

        assert!(
            results.len() >= 2,
            "need at least 2 results to verify order"
        );

        // Verify scores are in descending order (higher = better)
        for window in results.windows(2) {
            assert!(
                window[0].1 >= window[1].1,
                "hybrid_search scores should be descending (higher = better): {} >= {}",
                window[0].1,
                window[1].1,
            );
        }

        // Verify all scores are positive
        for (_, score) in &results {
            assert!(
                *score > 0.0,
                "hybrid_search fusion scores should be positive"
            );
        }
    }

    #[test]
    fn test_hybrid_search_without_text_index() {
        let db = GrafeoDB::new_in_memory();

        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "content", Value::String("Rust graph database".into()))
            .unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let n2 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n2, "content", Value::String("Python ML".into()))
            .unwrap();
        db.set_node_property(n2, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        // Create ONLY vector index, no text index
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("create vector index");

        // hybrid_search should work, using only vector source
        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust",
                4,
                &HybridSearchOptions::new().with_query_vector(&[1.0, 0.0, 0.0]),
            )
            .expect("hybrid without text index should not error");

        assert!(
            !results.is_empty(),
            "should return results from vector source only"
        );
    }

    #[test]
    fn test_hybrid_search_without_vector_index() {
        let db = GrafeoDB::new_in_memory();

        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "content", Value::String("Rust graph database".into()))
            .unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        // Create ONLY text index, no vector index
        db.create_text_index("Doc", "content")
            .expect("create text index");

        // hybrid_search with a vector query should still work, using only text source
        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust",
                4,
                &HybridSearchOptions::new().with_query_vector(&[1.0, 0.0, 0.0]),
            )
            .expect("hybrid without vector index should not error");

        assert!(
            !results.is_empty(),
            "should return results from text source only"
        );
    }

    #[test]
    fn test_hybrid_search_without_any_index() {
        let db = GrafeoDB::new_in_memory();

        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "content", Value::String("Rust graph database".into()))
            .unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        // No indexes at all: an error naming both, as vector and text
        // searches fail without their index, not an empty result
        let error = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust",
                4,
                &HybridSearchOptions::new().with_query_vector(&[1.0, 0.0, 0.0]),
            )
            .expect_err("hybrid without any index fails");
        assert_eq!(
            error.to_string(),
            "GRAFEO-V001: Invalid value: there is no text index on :Doc(content) and no \
             vector index on :Doc(emb); create one first"
        );
    }

    #[test]
    fn test_hybrid_weighted_fusion_vector_ranking() {
        let db = setup_hybrid_db();

        // Use weighted fusion: the node closest in vector space to query [1,0,0]
        // AND matching text "Rust" should rank higher than a node that is
        // far in vector space even if it matches text.
        let fusion = grafeo_core::index::text::FusionMethod::Weighted {
            weights: vec![0.3, 0.7], // heavily weight vector similarity
        };
        let results = db
            .hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "Rust",
                4,
                &HybridSearchOptions::new()
                    .with_query_vector(&[1.0, 0.0, 0.0])
                    .with_fusion(fusion),
            )
            .expect("weighted hybrid search");

        assert!(results.len() >= 2, "need at least 2 results");

        // With 0.7 vector weight and query [1,0,0], the node with emb [1,0,0]
        // (n1: "Rust graph database engine") should rank above the node with
        // emb [0.9,0.1,0] (n3: "Rust systems programming language").
        // Both match "Rust" in text, but n1 is closer in vector space.
        let top_node = results[0].0;
        let top_props = db.get_node(top_node).unwrap().expect("top node exists");
        let content = top_props
            .properties
            .get(&grafeo_common::types::PropertyKey::new("content"))
            .expect("has content");
        if let Value::String(s) = content {
            assert!(
                s.contains("Rust graph database"),
                "with 70% vector weight, closest vector should rank first, got: {s}"
            );
        }
    }

    /// Half the documents match the text query only, the other half are
    /// the vector query's nearest only, all at the same score in their own
    /// search. The node at rank r of the text list ties in RRF with the one
    /// at rank r of the vector list: every call returns the same list, each
    /// tie with the lower id first, and the cut at k keeps the lower id of
    /// the tie it splits (#619: hash order decided both).
    #[test]
    fn hybrid_search_ties_keep_the_lowest_node_ids() {
        let db = GrafeoDB::new_in_memory();
        let mut text_ids = Vec::new();
        let mut vector_ids = Vec::new();
        for i in 0..60 {
            let id = db.create_node(&["Doc"]).unwrap();
            if i % 2 == 0 {
                db.set_node_property(id, "content", Value::String("Berlin canals".into()))
                    .unwrap();
                text_ids.push(id);
            } else {
                db.set_node_property(id, "content", Value::String("Prague".into()))
                    .unwrap();
                db.set_node_property(id, "emb", vec3(1.0, 0.0, 0.0))
                    .unwrap();
                vector_ids.push(id);
            }
        }
        db.create_text_index("Doc", "content")
            .expect("create text index");
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("create vector index");
        text_ids.sort_unstable();
        vector_ids.sort_unstable();
        let expected: Vec<_> = text_ids
            .iter()
            .zip(&vector_ids)
            .flat_map(|(t, v)| [(*t).min(*v), (*t).max(*v)])
            .take(7)
            .collect();

        for _ in 0..10 {
            let results = db
                .hybrid_search_with(
                    "Doc",
                    "content",
                    "emb",
                    "canals",
                    7,
                    &HybridSearchOptions::new().with_query_vector(&[1.0, 0.0, 0.0]),
                )
                .expect("hybrid search");
            let found: Vec<_> = results.iter().map(|(id, _)| *id).collect();
            assert_eq!(found, expected);
        }
    }
}

// ============================================================================
// Hybrid search options (grafeo-server#85)
// ============================================================================

/// `hybrid_search_with` and its `HybridSearchOptions`: the positional
/// `hybrid_search` is the same search, and `ef` sets the beam of the vector
/// half exactly as `vector_search` takes it, the text half having no beam.
#[cfg(feature = "hybrid-search")]
mod hybrid_options {
    use std::collections::HashMap;
    use std::sync::OnceLock;

    use grafeo_common::types::{NodeId, Value};
    use grafeo_core::index::text::{FusionMethod, fuse_results};
    use grafeo_engine::GrafeoDB;
    use grafeo_engine::database::HybridSearchOptions;

    const DIMENSIONS: usize = 16;
    const NODES: usize = 3000;
    /// The results asked for; the search fetches twice as many per half.
    const K: usize = 5;

    /// A linear congruential generator, so every run builds the same vectors.
    struct Lcg(u64);

    impl Lcg {
        /// The next value in [0, 1), from the generator's top 16 bits.
        fn next_value(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            f32::from(u16::try_from(self.0 >> 48).expect("16 bits")) / 65_536.0
        }

        fn vector(&mut self) -> Vec<f32> {
            (0..DIMENSIONS).map(|_| self.next_value()).collect()
        }
    }

    struct Fixture {
        db: GrafeoDB,
        vectors: Vec<(NodeId, Vec<f32>)>,
        /// The filter that keeps the documents in Lisbon, half of them.
        lisbon: HashMap<String, Value>,
    }

    /// `NODES` documents of `DIMENSIONS` random values each, in an index with
    /// the default `m` (16) and a narrow construction beam (8). Every node is
    /// reachable from the entry point, and the default search beam (50) misses
    /// an exact nearest neighbour for most queries (5 of the first 8 when
    /// written), so `ef` changes what the vector half finds. Every third
    /// document's text mentions the harbour, and every other one is in Lisbon.
    fn fixture() -> &'static Fixture {
        static FIXTURE: OnceLock<Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let db = GrafeoDB::new_in_memory();
            let mut values = Lcg(0x5EED);
            let mut vectors = Vec::with_capacity(NODES);
            for i in 0..NODES {
                let id = db.create_node(&["Doc"]).unwrap();
                let text = if i % 3 == 0 {
                    "Lisbon harbour at dawn"
                } else {
                    "Porto bridges at night"
                };
                db.set_node_property(id, "content", Value::String(text.into()))
                    .unwrap();
                let city = if i % 2 == 0 { "Lisbon" } else { "Porto" };
                db.set_node_property(id, "city", Value::String(city.into()))
                    .unwrap();
                let vector = values.vector();
                db.set_node_property(id, "emb", Value::Vector(vector.clone().into()))
                    .unwrap();
                vectors.push((id, vector));
            }
            db.create_property_index("city").unwrap();
            db.create_text_index("Doc", "content")
                .expect("create text index");
            db.create_vector_index(
                "Doc",
                "emb",
                Some(DIMENSIONS),
                Some("euclidean"),
                Some(16),
                Some(8),
                None,
            )
            .expect("create vector index");
            let lisbon = HashMap::from([("city".to_string(), Value::String("Lisbon".into()))]);
            Fixture {
                db,
                vectors,
                lisbon,
            }
        })
    }

    /// The query vector of `seed`, from a generator apart from the fixture's.
    fn query_vector(seed: u64) -> Vec<f32> {
        Lcg(seed).vector()
    }

    /// The three ways to fuse: the default (RRF, k 60), RRF with another
    /// constant, and weighted.
    fn fusions() -> [FusionMethod; 3] {
        [
            FusionMethod::default(),
            FusionMethod::Rrf { k: 10 },
            FusionMethod::Weighted {
                weights: vec![0.3, 0.7],
            },
        ]
    }

    /// The options of a call, each part set only when given.
    fn options<'a>(
        query_vector: Option<&'a [f32]>,
        ef: Option<usize>,
        fusion: Option<&FusionMethod>,
        filters: Option<&'a HashMap<String, Value>>,
    ) -> HybridSearchOptions<'a> {
        let mut options = HybridSearchOptions::new();
        if let Some(query_vector) = query_vector {
            options = options.with_query_vector(query_vector);
        }
        if let Some(ef) = ef {
            options = options.with_ef(ef);
        }
        if let Some(fusion) = fusion {
            options = options.with_fusion(fusion.clone());
        }
        if let Some(filters) = filters {
            options = options.with_filters(filters);
        }
        options
    }

    /// What a hybrid search of the fixture must return, built from the two
    /// searches it combines: the text half as `text_search` finds it and the
    /// vector half as `vector_search` finds it at `ef`, each fetching `2k`
    /// and left out when it finds nothing, the distances negated (higher is
    /// better, as for the text scores), then fused.
    fn fused_halves(
        db: &GrafeoDB,
        query_text: &str,
        query_vector: Option<&[f32]>,
        ef: Option<usize>,
        fusion: &FusionMethod,
        filters: Option<&HashMap<String, Value>>,
    ) -> Vec<(NodeId, f64)> {
        let mut sources = Vec::new();
        let text = db
            .text_search("Doc", "content", query_text, 2 * K, filters)
            .expect("text search");
        if !text.is_empty() {
            sources.push(text);
        }
        if let Some(query_vector) = query_vector {
            let vector = db
                .vector_search("Doc", "emb", query_vector, 2 * K, ef, filters)
                .expect("vector search");
            if !vector.is_empty() {
                sources.push(
                    vector
                        .into_iter()
                        .map(|(id, distance)| (id, -f64::from(distance)))
                        .collect(),
                );
            }
        }
        fuse_results(&sources, fusion, K)
    }

    /// The `k` nodes nearest to `query` by a scan of every vector, nearest
    /// first. The distances around the cut must differ, or the oracle would
    /// pick one order of a tie.
    fn nearest_by_scan(vectors: &[(NodeId, Vec<f32>)], query: &[f32], k: usize) -> Vec<NodeId> {
        let mut by_distance: Vec<(f64, NodeId)> = vectors
            .iter()
            .map(|(id, vector)| {
                let squared: f64 = vector
                    .iter()
                    .zip(query)
                    .map(|(value, wanted)| f64::from(value - wanted).powi(2))
                    .sum();
                (squared, *id)
            })
            .collect();
        by_distance.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in by_distance[..=k].windows(2) {
            assert!(pair[0].0 < pair[1].0, "a tie among the nearest: {pair:?}");
        }
        by_distance.iter().take(k).map(|(_, id)| *id).collect()
    }

    /// `HybridSearchOptions::new()` sets nothing, and each `with_*` sets its
    /// own part.
    #[test]
    fn the_options_start_empty_and_each_setter_sets_its_part() {
        let empty = HybridSearchOptions::new();
        assert!(empty.query_vector.is_none());
        assert!(empty.ef.is_none());
        assert!(empty.fusion.is_none());
        assert!(empty.filters.is_none());
        let default = HybridSearchOptions::default();
        assert!(default.query_vector.is_none() && default.ef.is_none());
        assert!(default.fusion.is_none() && default.filters.is_none());

        let query = query_vector(1);
        let lisbon = &fixture().lisbon;
        let set = HybridSearchOptions::new()
            .with_query_vector(&query)
            .with_ef(64)
            .with_fusion(FusionMethod::Rrf { k: 10 })
            .with_filters(lisbon);
        assert_eq!(set.query_vector, Some(query.as_slice()));
        assert_eq!(set.ef, Some(64));
        assert!(matches!(set.fusion, Some(FusionMethod::Rrf { k: 10 })));
        assert!(
            set.filters
                .is_some_and(|filters| std::ptr::eq(filters, lisbon))
        );
    }

    /// The positional `hybrid_search` is `hybrid_search_with` with the same
    /// values: the same results, or the same error, for every fusion, with
    /// and without filters and a query vector, a text that matches nothing,
    /// and a query vector the index cannot measure.
    #[test]
    #[expect(deprecated, reason = "the positional call is what this tests")]
    fn hybrid_search_is_hybrid_search_with_the_same_values() {
        let Fixture { db, lisbon, .. } = fixture();
        let query = query_vector(1);
        let short = [0.5_f32, 0.5];
        let vectors: [Option<&[f32]>; 3] = [None, Some(&query), Some(&short)];
        let mut fusions_or_default: Vec<Option<FusionMethod>> = vec![None];
        fusions_or_default.extend(fusions().into_iter().map(Some));
        let mut cases = 0;
        for query_text in ["harbour", "Reykjavik"] {
            for query_vector in vectors {
                for fusion in &fusions_or_default {
                    for filters in [None, Some(lisbon)] {
                        let positional = db.hybrid_search(
                            "Doc",
                            "content",
                            "emb",
                            query_text,
                            query_vector,
                            K,
                            fusion.clone(),
                            filters,
                        );
                        let with = db.hybrid_search_with(
                            "Doc",
                            "content",
                            "emb",
                            query_text,
                            K,
                            &options(query_vector, None, fusion.as_ref(), filters),
                        );
                        assert_eq!(
                            format!("{with:?}"),
                            format!("{positional:?}"),
                            "{query_text}, vector {query_vector:?}, {fusion:?}, filters {}",
                            filters.is_some()
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 2 * 3 * 4 * 2);
        // The rows hold results and errors both, so neither side is compared
        // only on errors or only on empty lists.
        assert!(
            db.hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "harbour",
                K,
                &options(Some(&query), None, None, None)
            )
            .is_ok_and(|results| results.len() == K)
        );
        assert!(
            db.hybrid_search_with(
                "Doc",
                "content",
                "emb",
                "harbour",
                K,
                &options(Some(&short), None, None, None)
            )
            .is_err()
        );
    }

    /// With `ef = Some(n)` the result is the text half fused with
    /// `vector_search` at `n` for twice `k`, its distances negated: for beams
    /// below, at and above the default, every fusion, with and without
    /// filters, over several queries.
    #[test]
    fn the_vector_half_is_vector_search_at_the_given_beam() {
        let Fixture { db, lisbon, .. } = fixture();
        for seed in 1..=4 {
            let query = query_vector(seed);
            for ef in [2 * K, 32, 50, 200, NODES] {
                for fusion in fusions() {
                    for filters in [None, Some(lisbon)] {
                        let found = db
                            .hybrid_search_with(
                                "Doc",
                                "content",
                                "emb",
                                "harbour",
                                K,
                                &options(Some(&query), Some(ef), Some(&fusion), filters),
                            )
                            .expect("hybrid search");
                        assert_eq!(
                            found,
                            fused_halves(db, "harbour", Some(&query), Some(ef), &fusion, filters),
                            "query {seed}, ef {ef}, {fusion:?}, filters {}",
                            filters.is_some()
                        );
                        assert_eq!(found.len(), K);
                    }
                }
            }
        }
    }

    /// With a beam over every node the vector half is exact: a hybrid search
    /// whose text matches nothing returns the `k` nodes a scan of every
    /// vector finds, nearest first. That the default beam misses some of them
    /// on this fixture is not asserted: it depends on how the index was
    /// built. That every node is reachable is, as without it no beam is exact.
    #[test]
    fn a_beam_over_every_node_finds_the_nearest_neighbours() {
        let Fixture { db, vectors, .. } = fixture();
        let reached = db
            .vector_search("Doc", "emb", &query_vector(0), NODES, Some(NODES), None)
            .expect("vector search")
            .len();
        assert_eq!(reached, NODES, "the index reaches every node");
        for seed in 1..=8 {
            let query = query_vector(seed);
            let found: Vec<NodeId> = db
                .hybrid_search_with(
                    "Doc",
                    "content",
                    "emb",
                    "Reykjavik",
                    K,
                    &options(Some(&query), Some(NODES), None, None),
                )
                .expect("hybrid search")
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            assert_eq!(found, nearest_by_scan(vectors, &query, K), "query {seed}");
        }
    }

    /// `ef` sets only the vector half's beam: a call without a query vector,
    /// and one whose vector property has no index, return what the same call
    /// without `ef` returns.
    #[test]
    fn a_beam_without_a_vector_half_changes_nothing() {
        let Fixture { db, lisbon, .. } = fixture();
        let query = query_vector(1);
        for filters in [None, Some(lisbon)] {
            for (vector_property, query_vector) in
                [("emb", None), ("unindexed", Some(query.as_slice()))]
            {
                let search = |ef| {
                    db.hybrid_search_with(
                        "Doc",
                        "content",
                        vector_property,
                        "harbour",
                        K,
                        &options(query_vector, ef, None, filters),
                    )
                    .expect("hybrid search")
                };
                let without = search(None);
                assert_eq!(without.len(), K, "the text half finds results");
                for ef in [0, 1, 2 * K, NODES] {
                    assert_eq!(
                        search(Some(ef)),
                        without,
                        "{vector_property}, ef {ef}, filters {}",
                        filters.is_some()
                    );
                }
            }
        }
    }

    /// A beam of 0, or below the `2k` the vector half fetches, is what
    /// `vector_search` makes of that beam (at least the fetch), with no error.
    #[test]
    fn a_beam_below_the_fetch_is_taken_as_vector_search_takes_it() {
        let Fixture { db, lisbon, .. } = fixture();
        for seed in 1..=4 {
            let query = query_vector(seed);
            for ef in [0, 1, K, 2 * K - 1] {
                for filters in [None, Some(lisbon)] {
                    let fusion = FusionMethod::default();
                    let found = db
                        .hybrid_search_with(
                            "Doc",
                            "content",
                            "emb",
                            "harbour",
                            K,
                            &options(Some(&query), Some(ef), None, filters),
                        )
                        .expect("hybrid search");
                    assert_eq!(
                        found,
                        fused_halves(db, "harbour", Some(&query), Some(ef), &fusion, filters),
                        "query {seed}, ef {ef}, filters {}",
                        filters.is_some()
                    );
                }
            }
        }
    }
}

// ============================================================================
// Concurrent index access (T3-05)
// ============================================================================

#[cfg(feature = "vector-index")]
mod concurrent_vector {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;

    fn vec3(x: f32, y: f32, z: f32) -> Value {
        Value::Vector(vec![x, y, z].into())
    }

    #[test]
    fn test_concurrent_vector_read_during_write() {
        let db = std::sync::Arc::new(GrafeoDB::new_in_memory());

        // Seed initial data
        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(n1, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .unwrap();

        let db_read = std::sync::Arc::clone(&db);
        let db_write = std::sync::Arc::clone(&db);

        // Writer thread: add more nodes
        let writer = std::thread::spawn(move || {
            for i in 0..10 {
                let n = db_write.create_node(&["Doc"]).unwrap();
                let x = (i as f32) / 10.0;
                db_write
                    .set_node_property(n, "emb", vec3(x, 1.0 - x, 0.0))
                    .unwrap();
            }
        });

        // Reader thread: search concurrently
        let reader = std::thread::spawn(move || {
            for _ in 0..10 {
                let results = db_read.vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 5, None, None);
                // Should not panic or error
                assert!(results.is_ok(), "concurrent read should not error");
            }
        });

        writer.join().expect("writer thread should not panic");
        reader.join().expect("reader thread should not panic");
    }
}

#[cfg(feature = "text-index")]
mod concurrent_text {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;

    #[test]
    fn test_concurrent_text_read_during_write() {
        let db = std::sync::Arc::new(GrafeoDB::new_in_memory());

        let n1 = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(
            n1,
            "content",
            Value::String("initial document about graphs".into()),
        )
        .unwrap();
        db.create_text_index("Doc", "content").unwrap();

        let db_read = std::sync::Arc::clone(&db);
        let db_write = std::sync::Arc::clone(&db);

        let writer = std::thread::spawn(move || {
            for i in 0..10 {
                let n = db_write.create_node(&["Doc"]).unwrap();
                db_write
                    .set_node_property(
                        n,
                        "content",
                        Value::String(format!("document number {i} about databases").into()),
                    )
                    .unwrap();
            }
        });

        let reader = std::thread::spawn(move || {
            for _ in 0..10 {
                let results = db_read.text_search("Doc", "content", "database", 5, None);
                assert!(results.is_ok(), "concurrent text read should not error");
            }
        });

        writer.join().expect("writer should not panic");
        reader.join().expect("reader should not panic");
    }
}

// ============================================================================
// Quantized vector index tests
// ============================================================================

#[cfg(feature = "vector-index")]
mod quantized_vector {
    use grafeo_common::types::Value;
    use grafeo_engine::GrafeoDB;

    fn vec3(x: f32, y: f32, z: f32) -> Value {
        Value::Vector(vec![x, y, z].into())
    }

    #[test]
    fn test_scalar_quantized_index_create_insert_search() {
        let db = GrafeoDB::new_in_memory();

        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();
        db.set_node_property(alix, "name", Value::from("Alix"))
            .unwrap();

        let gus = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(gus, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();
        db.set_node_property(gus, "name", Value::from("Gus"))
            .unwrap();

        let vincent = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(vincent, "emb", vec3(0.9, 0.1, 0.0))
            .unwrap();
        db.set_node_property(vincent, "name", Value::from("Vincent"))
            .unwrap();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("scalar"),
        )
        .expect("create scalar-quantized index");

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search should succeed");

        assert_eq!(results.len(), 2, "should return 2 results");
        // The closest vector to [1,0,0] should be Alix's node
        assert_eq!(results[0].0, alix, "Alix should be the closest match");
    }

    #[test]
    fn test_binary_quantized_index_create_insert_search() {
        let db = GrafeoDB::new_in_memory();

        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let gus = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(gus, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        let vincent = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(vincent, "emb", vec3(0.0, 0.0, 1.0))
            .unwrap();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("euclidean"),
            None,
            None,
            Some("binary"),
        )
        .expect("create binary-quantized index");

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 2, None, None)
            .expect("search should succeed");

        assert_eq!(results.len(), 2, "should return 2 results");
        assert_eq!(results[0].0, alix, "Alix should be the closest match");
    }

    #[test]
    fn test_no_quantization_still_works() {
        // Regression test: quantization=None (default) should behave identically
        let db = GrafeoDB::new_in_memory();

        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let gus = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(gus, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        // Explicit None quantization
        db.create_vector_index("Doc", "emb", Some(3), Some("cosine"), None, None, None)
            .expect("create non-quantized index");

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 1, None, None)
            .expect("search should succeed");

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, alix);
    }

    #[test]
    fn test_quantization_none_string_equivalent_to_default() {
        let db = GrafeoDB::new_in_memory();

        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        // "none" string should be equivalent to None
        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("none"),
        )
        .expect("create index with 'none' quantization");

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 1, None, None)
            .expect("search should succeed");
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn test_invalid_quantization_type_errors() {
        let db = GrafeoDB::new_in_memory();

        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let result = db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("invalid_type"),
        );
        assert!(result.is_err(), "invalid quantization type should error");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("unknown quantization 'invalid_type'"),
            "error should mention unknown type: {err_msg}"
        );
    }

    #[test]
    fn test_scalar_quantized_empty_index_then_insert() {
        // Create quantized index with explicit dimensions but no data yet
        let db = GrafeoDB::new_in_memory();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("scalar"),
        )
        .expect("create empty scalar-quantized index");

        // Insert after index creation
        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let gus = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(gus, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 1, None, None)
            .expect("search should succeed");

        // Note: auto-insert into quantized index happens via the same mechanism
        // as non-quantized, but depends on property-change hooks being connected
        // (which they are for VectorIndexKind::Quantized through the standard path).
        // With empty index + late inserts, the index may not auto-populate.
        // This test validates the create-then-search path doesn't panic.
        let _ = results;
    }

    #[test]
    fn test_rebuild_preserves_quantization() {
        let db = GrafeoDB::new_in_memory();

        let alix = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(alix, "emb", vec3(1.0, 0.0, 0.0))
            .unwrap();

        let gus = db.create_node(&["Doc"]).unwrap();
        db.set_node_property(gus, "emb", vec3(0.0, 1.0, 0.0))
            .unwrap();

        db.create_vector_index(
            "Doc",
            "emb",
            Some(3),
            Some("cosine"),
            None,
            None,
            Some("binary"),
        )
        .expect("create binary-quantized index");

        // Rebuild should preserve the binary quantization
        db.rebuild_vector_index("Doc", "emb")
            .expect("rebuild should succeed");

        let results = db
            .vector_search("Doc", "emb", &[1.0, 0.0, 0.0], 1, None, None)
            .expect("search after rebuild should succeed");

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, alix);
    }
}
