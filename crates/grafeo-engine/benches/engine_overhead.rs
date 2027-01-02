//! The query path's overhead over the hand-built operator chain (#437), the done check of #435.
//!
//! #437's `group_by` workload, on Person nodes with an `age` uniform over 0 to 99 and one of five
//! cities (and a tenth as many Company nodes the label scan skips), at 100k and 1M persons:
//! keep `age >= 18` and group by city with `count(*)` and `sum(age)`. Two arms on one database:
//!
//! - `push_pipeline_1_thread`: the push chain built by hand, as `grafeo-core`'s `morsel_pipeline`
//!   bench builds it (label scan, a batch read of `age` and `city`, a filter, a grouping);
//! - `gql_path_1_thread`: the same as a GQL statement through `GrafeoDB::execute`, planning and
//!   the result rows included.
//!
//! The threshold: at 1M persons the GQL path runs within 1.3 times the
//! hand-built chain. Before Criterion runs, the two arms are timed in turn (the median of nine
//! runs each) and the ratio is printed; with `GRAFEO_ENGINE_BAR=1` the bench fails when the ratio
//! at 1M is above the threshold. Both arms' answers are asserted equal to the one the data was
//! built to give before anything is timed.
//!
//! ```bash
//! GRAFEO_ENGINE_BAR=1 cargo bench -p grafeo-engine --features gql,parallel --bench engine_overhead
//! ```

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use criterion::{Criterion, Throughput};

use grafeo_common::types::{LogicalType, NodeId, PropertyKey, ReadView, Value};
use grafeo_core::execution::operators::push::CompareOp;
use grafeo_core::execution::operators::{
    AggregateExpr, AggregatePushOperator, FilterPushOperator, OperatorError,
};
use grafeo_core::execution::parallel::ParallelNodeScanSource;
use grafeo_core::execution::{
    ChunkCollector, DataChunk, Pipeline, PushOperator, Sink, ValueVector,
};
use grafeo_core::graph::GraphStore;
use grafeo_core::graph::rowgroup::RowGroupStore;
use grafeo_engine::GrafeoDB;

const CITIES: [&str; 5] = ["Amsterdam", "Berlin", "Paris", "Prague", "Barcelona"];
const SIZES: [usize; 2] = [100_000, 1_000_000];
/// The size the threshold applies at.
const BAR_SIZE: usize = 1_000_000;
/// The GQL path's time over the hand-built chain's, at most.
const THRESHOLD: f64 = 1.3;
/// The lowest age kept.
const MIN_AGE: i64 = 18;

const QUERY: &str = "MATCH (p:Person) WHERE p.age >= 18 \
                     RETURN p.city AS city, count(*) AS n, sum(p.age) AS s";

/// Columns after [`FetchProperties`]: the node, its age, its city.
const ID: usize = 0;
const AGE: usize = 1;
const CITY: usize = 2;

/// Per city: the count and the age sum.
type Answer = BTreeMap<String, (i64, i64)>;

/// Person `i`'s age: every 100 persons hold each age from 0 to 99 once.
fn age_of(i: usize) -> i64 {
    i64::try_from(i * 37 % 100).expect("an age is below 100")
}

fn load(persons: usize) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for i in 0..persons {
        db.create_node_with_props(
            &["Person"],
            [
                ("age", Value::Int64(age_of(i))),
                ("city", Value::from(CITIES[i % CITIES.len()])),
            ],
        )
        .expect("a person");
    }
    for i in 0..persons / 10 {
        db.create_node_with_props(&["Company"], [("age", Value::Int64(age_of(i)))])
            .expect("a company");
    }
    db
}

/// Loads `age` and `city` for the nodes of column 0, in one batch read each.
struct FetchProperties {
    store: Arc<RowGroupStore>,
    age: PropertyKey,
    city: PropertyKey,
}

impl PushOperator for FetchProperties {
    fn push(&mut self, chunk: DataChunk, sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        let column = chunk
            .column(ID)
            .ok_or_else(|| OperatorError::ColumnNotFound("node id".to_string()))?;
        let ids: Vec<NodeId> = match column.as_node_id_slice() {
            Some(slice) => slice.to_vec(),
            None => chunk
                .selected_indices()
                .filter_map(|row| column.get_node_id(row))
                .collect(),
        };
        let mut ages = ValueVector::with_capacity(LogicalType::Int64, ids.len());
        for age in self
            .store
            .node_property_batch(&ids, &self.age, ReadView::latest())
            .expect("the ages read")
        {
            ages.push_value(age.unwrap_or(Value::Null));
        }
        let mut cities = ValueVector::with_capacity(LogicalType::String, ids.len());
        for city in self
            .store
            .node_property_batch(&ids, &self.city, ReadView::latest())
            .expect("the cities read")
        {
            cities.push_value(city.unwrap_or(Value::Null));
        }
        let mut nodes = ValueVector::with_capacity(LogicalType::Node, ids.len());
        for id in ids {
            nodes.push_node_id(id);
        }
        sink.consume(DataChunk::new(vec![nodes, ages, cities]))
    }

    fn finalize(&mut self, _sink: &mut dyn Sink) -> Result<(), OperatorError> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        "FetchProperties"
    }
}

/// The hand-built chain: label scan, batch read, filter, grouping, one thread.
fn push_pipeline(store: &Arc<RowGroupStore>) -> Vec<DataChunk> {
    let scan = ParallelNodeScanSource::with_label(
        Arc::clone(store) as Arc<dyn GraphStore>,
        "Person",
        ReadView::latest(),
    )
    .expect("the label scan");
    let operators: Vec<Box<dyn PushOperator>> = vec![
        Box::new(FetchProperties {
            store: Arc::clone(store),
            age: PropertyKey::from("age"),
            city: PropertyKey::from("city"),
        }),
        Box::new(FilterPushOperator::column_compare(
            AGE,
            CompareOp::Ge,
            Value::Int64(MIN_AGE),
        )),
        Box::new(AggregatePushOperator::new(
            vec![CITY],
            vec![AggregateExpr::count_star(), AggregateExpr::sum(AGE)],
        )),
    ];
    let mut pipeline = Pipeline::new(Box::new(scan), operators, Box::new(ChunkCollector::new()));
    pipeline.execute().expect("the push pipeline runs");
    pipeline
        .into_sink()
        .into_any()
        .downcast::<ChunkCollector>()
        .expect("the sink is the chunk collector")
        .into_chunks()
}

fn int(value: Option<Value>) -> i64 {
    match value {
        Some(Value::Int64(value)) => value,
        other => panic!("{other:?} is not an integer"),
    }
}

fn city(value: Option<Value>) -> String {
    match value {
        Some(Value::String(city)) => city.to_string(),
        other => panic!("{other:?} is not a city"),
    }
}

fn chain_answer(chunks: &[DataChunk]) -> Answer {
    let mut groups = Answer::new();
    for chunk in chunks {
        for row in chunk.selected_indices() {
            let value = |column: usize| chunk.column(column).and_then(|v| v.get_value(row));
            let group = groups.entry(city(value(0))).or_default();
            group.0 += int(value(1));
            group.1 += int(value(2));
        }
    }
    groups
}

fn gql_answer(db: &GrafeoDB) -> Answer {
    let result = db.execute(QUERY).expect("the GQL statement runs");
    result
        .rows()
        .iter()
        .map(|row| {
            (
                city(row.first().cloned()),
                (int(row.get(1).cloned()), int(row.get(2).cloned())),
            )
        })
        .collect()
}

/// What the data was built to give: the persons aged 18 and up, spread over the five cities.
fn assert_built_answer(persons: usize, answer: &Answer) {
    assert_eq!(answer.len(), CITIES.len(), "one group per city");
    let kept = i64::try_from(persons).expect("fits") / 100 * (100 - MIN_AGE);
    let count: i64 = answer.values().map(|group| group.0).sum();
    assert_eq!(count, kept, "every kept person counted once");
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

/// The GQL path's median time over the chain's, the two timed in turn.
fn ratio(db: &GrafeoDB, store: &Arc<RowGroupStore>) -> f64 {
    let (mut chain, mut gql) = (Vec::new(), Vec::new());
    for _ in 0..9 {
        let started = Instant::now();
        black_box(chain_answer(&push_pipeline(store)));
        chain.push(started.elapsed());
        let started = Instant::now();
        black_box(db.execute(QUERY).expect("the GQL statement runs"));
        gql.push(started.elapsed());
    }
    median(gql).as_secs_f64() / median(chain).as_secs_f64()
}

fn bench_engine_overhead(c: &mut Criterion) {
    let enforce = std::env::var_os("GRAFEO_ENGINE_BAR").is_some();
    for persons in SIZES {
        let db = load(persons);
        // The hand-built chain reads the database's own store, read only, as #437's chain does;
        // `snapshot()` lends a `&dyn GraphStore`, and the label scan takes an `Arc`.
        #[expect(
            deprecated,
            reason = "the chain reads the store the GQL path reads, writing nothing"
        )]
        let store = db.store().expect("the database's store");
        let want = chain_answer(&push_pipeline(&store));
        assert_built_answer(persons, &want);
        assert_eq!(gql_answer(&db), want, "the GQL path answers as the chain");

        let ratio = ratio(&db, &store);
        println!(
            "engine bar: {persons} persons, gql_path / push_pipeline = {ratio:.2} \
             (threshold {THRESHOLD} at {BAR_SIZE})"
        );
        if enforce && persons == BAR_SIZE {
            assert!(
                ratio <= THRESHOLD,
                "the GQL path takes {ratio:.2} times the hand-built chain, past {THRESHOLD}"
            );
        }

        let mut group = c.benchmark_group(format!("engine_overhead_group_by/{persons}"));
        group.throughput(Throughput::Elements(u64::try_from(persons).expect("fits")));
        group.sample_size(10);
        group.warm_up_time(Duration::from_secs(1));
        group.measurement_time(Duration::from_secs(if persons > 100_000 { 6 } else { 2 }));
        group.bench_function("push_pipeline_1_thread", |b| {
            b.iter(|| black_box(chain_answer(&push_pipeline(&store))));
        });
        group.bench_function("gql_path_1_thread", |b| {
            b.iter(|| black_box(db.execute(QUERY).expect("the GQL statement runs")));
        });
        group.finish();
    }
}

/// The generated group function is public: a private module keeps it out of the crate's surface.
mod gate {
    criterion::criterion_group!(benches, super::bench_engine_overhead);
}

criterion::criterion_main!(gate::benches);
