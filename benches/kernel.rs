//! Criterion benchmarks for matched public decoding operations.
//!
//! Compares `nearest_batch` against the per-vector `Quantizer::nearest` loop
//! across `Zn(24)`, `Dn(24)`, `DnPlus(24)`, and `e8()` at `1, 4, 8, 16, 64,
//! 257` vectors, plus `Enumerator::nearest_ml` and
//! `PreparedEnumerator::nearest_ml` at dimensions `8, 16, 24`.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lattica::{Basis, Delta, Gram};
use lattice_engine::{
    Dn, DnPlus, EnumerationScratch, Enumerator, PreparedEnumerationScratch, PreparedEnumerator,
    Quantizer, Scratch, Zn, e8, nearest_batch,
};

const BATCH_COUNTS: [usize; 6] = [1, 4, 8, 16, 64, 257];
const ENUM_DIMENSIONS: [usize; 3] = [8, 16, 24];
const NODE_BUDGET: u64 = 1 << 28;

fn batch_inputs(dim: usize, vectors: usize) -> Vec<f64> {
    (0..dim * vectors)
        .map(|i| f64::from(u32::try_from(i % 31).unwrap()) / 16.0 - 0.9375)
        .collect()
}

fn elements(dim: usize, vectors: usize) -> u64 {
    u64::try_from(dim * vectors).unwrap()
}

fn bench_quantizer_family<Q: Quantizer>(c: &mut Criterion, name: &str, quantizer: &Q) {
    let dim = quantizer.dim();
    let mut group = c.benchmark_group(format!("quantizer_batch_{name}"));

    for vectors in BATCH_COUNTS {
        let input = batch_inputs(dim, vectors);
        let mut scalar_output = vec![0i64; input.len()];
        let mut batch_output = vec![0i64; input.len()];
        let mut scratch = Scratch::new(dim);

        for (src, dst) in input
            .chunks_exact(dim)
            .zip(scalar_output.chunks_exact_mut(dim))
        {
            quantizer.nearest(src, dst, &mut scratch).unwrap();
        }
        nearest_batch(quantizer, &input, &mut batch_output, &mut scratch).unwrap();
        assert_eq!(batch_output, scalar_output, "{name} at {vectors} vectors");

        group.throughput(Throughput::Elements(elements(dim, vectors)));
        group.bench_with_input(BenchmarkId::new("per_vector", vectors), &vectors, |b, _| {
            b.iter(|| {
                for (src, dst) in black_box(&input)
                    .chunks_exact(dim)
                    .zip(scalar_output.chunks_exact_mut(dim))
                {
                    quantizer.nearest(src, dst, &mut scratch).unwrap();
                }
                black_box(&scalar_output);
            });
        });
        group.bench_with_input(
            BenchmarkId::new("nearest_batch", vectors),
            &vectors,
            |b, _| {
                b.iter(|| {
                    nearest_batch(
                        quantizer,
                        black_box(&input),
                        black_box(&mut batch_output),
                        &mut scratch,
                    )
                    .unwrap();
                    black_box(&batch_output);
                });
            },
        );
    }

    group.finish();
}

fn quantizer_batch_benchmarks(c: &mut Criterion) {
    bench_quantizer_family(c, "zn24", &Zn::new(24).unwrap());
    bench_quantizer_family(c, "dn24", &Dn::new(24).unwrap());
    bench_quantizer_family(c, "dnplus24", &DnPlus::new(24).unwrap());
    bench_quantizer_family(c, "e8", &e8());
}

fn cvp_gram(dimension: usize) -> Gram<i128> {
    let mut rows = vec![0i128; dimension * dimension];
    for row in 0..dimension {
        rows[row * dimension + row] = 2;
        if row + 1 < dimension {
            rows[row * dimension + row + 1] = 1;
        }
    }
    Basis::from_rows(dimension, dimension, &rows)
        .unwrap()
        .gram()
        .unwrap()
}

fn enumerator_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("enumerator_nearest_ml");

    for dimension in ENUM_DIMENSIONS {
        let gram = cvp_gram(dimension);
        let enumerator = Enumerator::new(&gram).unwrap();
        let prepared = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
        let target: Vec<f64> = (0..dimension)
            .map(|index| if index % 2 == 0 { 0.4375 } else { -0.4375 })
            .collect();

        let mut enum_out = vec![0i64; dimension];
        let mut prep_out = vec![0i64; dimension];
        let mut enum_scratch = EnumerationScratch::new();
        let mut prep_scratch = PreparedEnumerationScratch::new();

        enumerator
            .nearest_ml(&target, &mut enum_out, NODE_BUDGET, &mut enum_scratch)
            .unwrap();
        prepared
            .nearest_ml(&target, &mut prep_out, NODE_BUDGET, &mut prep_scratch)
            .unwrap();
        assert_eq!(
            enum_out, prep_out,
            "Enumerator and PreparedEnumerator diverged at dim {dimension}"
        );

        group.throughput(Throughput::Elements(u64::try_from(dimension).unwrap()));
        group.bench_with_input(
            BenchmarkId::new("enumerator", dimension),
            &dimension,
            |b, _| {
                b.iter(|| {
                    black_box(
                        enumerator
                            .nearest_ml(
                                black_box(&target),
                                black_box(&mut enum_out),
                                NODE_BUDGET,
                                &mut enum_scratch,
                            )
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("prepared_enumerator", dimension),
            &dimension,
            |b, _| {
                b.iter(|| {
                    black_box(
                        prepared
                            .nearest_ml(
                                black_box(&target),
                                black_box(&mut prep_out),
                                NODE_BUDGET,
                                &mut prep_scratch,
                            )
                            .unwrap(),
                    )
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, quantizer_batch_benchmarks, enumerator_benchmarks);
criterion_main!(benches);
