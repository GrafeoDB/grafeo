//! Benchmarks for memory allocators.
// reason: criterion_group! expansion from codspeed-criterion-compat does not
// carry doc comments on the generated wrapper functions.
#![allow(missing_docs)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};

use grafeo_common::memory::arena::Arena;
use grafeo_common::memory::bump::BumpAllocator;
use grafeo_common::memory::pool::ObjectPool;
use grafeo_common::types::EpochId;

fn bench_epoch_arena_allocate(c: &mut Criterion) {
    c.bench_function("epoch_arena_allocate_1000", |b| {
        b.iter(|| {
            let arena = Arena::new(EpochId::INITIAL).unwrap();
            for _ in 0..1000 {
                black_box(arena.alloc_value(42u64).unwrap());
            }
        });
    });
}

fn bench_bump_allocator(c: &mut Criterion) {
    c.bench_function("bump_allocate_1000", |b| {
        // Build the allocator once and reset it per iteration, so the loop measures the allocator's
        // alloc path, not malloc/free of the 64 KiB backing chunk: bumpalo rounds with_capacity up
        // to ~68 KiB, and glibc's heap trim on the per-iteration free otherwise lands in the timed
        // loop and makes the row swing with the runner rather than the code.
        let mut bump = BumpAllocator::with_capacity(64 * 1024);
        b.iter(|| {
            bump.reset();
            for _ in 0..1000 {
                black_box(bump.alloc(42u64));
            }
        });
    });
}

fn bench_object_pool(c: &mut Criterion) {
    c.bench_function("object_pool_get_put_1000", |b| {
        let pool: ObjectPool<Vec<u8>> = ObjectPool::new(|| Vec::with_capacity(1024));

        b.iter(|| {
            let mut handles = Vec::with_capacity(100);
            for _ in 0..100 {
                handles.push(pool.get());
            }
            for handle in handles {
                drop(handle);
            }
        });
    });
}

criterion_group!(
    benches,
    bench_epoch_arena_allocate,
    bench_bump_allocator,
    bench_object_pool,
);

criterion_main!(benches);
