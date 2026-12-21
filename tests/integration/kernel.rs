//! Differential tests for the engine-owned batch kernels.
//!
//! The oracle is the per-vector path: `q.nearest` in a loop is the documented
//! scalar decoder, and `nearest_batch` — whether it ran the dispatched SIMD
//! kernel, the scalar reference kernel, or its per-vector fallback — must
//! produce identical bytes for every input, including the tie set, and the
//! identical error with the identical partial-write state for invalid input.

use lattica_engine::{
    An, COORD_LIMIT, DecodeError, Dn, DnPlus, Quantizer, Scaled, Scratch, Zn, e8, nearest_batch,
};
#[cfg(feature = "internals")]
use lattica_engine::{
    internals::kernel::{
        BatchRoute, DISPATCH_MIN_VECTORS, last_route, reset_last_route, resolved_backend_name,
        round_plane_scalar,
    },
    round_nearest,
};

const COORD_LIMIT_I64: i64 = 4_503_599_627_370_496;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A multiple of `2^-8` in `[-8, 8)`.
    fn dyadic(&mut self) -> f64 {
        (f64::from(u32::try_from(self.next() % 4096).unwrap()) - 2048.0) / 256.0
    }
}

struct ZeroDimQuantizer;

impl Quantizer for ZeroDimQuantizer {
    fn dim(&self) -> usize {
        0
    }

    fn scale(&self) -> i64 {
        1
    }

    fn nearest(
        &self,
        _x: &[f64],
        _out: &mut [i64],
        _scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        Err(DecodeError::LengthMismatch {
            expected: 1,
            found: 0,
        })
    }
}

/// The per-vector reference: exactly what the documented fallback loop does.
fn reference_decode(q: &dyn Quantizer, points: &[f64], out: &mut [i64], scratch: &mut Scratch) {
    let dim = q.dim();
    for (src, dst) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        q.nearest(src, dst, scratch).unwrap();
    }
}

fn check_family(q: &dyn Quantizer, name: &str, rng_seed: u64) {
    let dim = q.dim();
    let mut rng = Rng(rng_seed);
    for vectors in [1usize, 2, 7, 8, 9, 16, 17, 63, 64, 65, 257] {
        // Half the coordinates are exact halves or integers: the tie set,
        // where the away-from-zero and lowest-index rules decide.
        let points: Vec<f64> = (0..dim * vectors)
            .map(|i| {
                let raw = rng.dyadic();
                if i % 2 == 0 {
                    (raw * 2.0).round() / 2.0
                } else {
                    raw
                }
            })
            .collect();

        let mut reference = vec![0i64; points.len()];
        let mut got = vec![0i64; points.len()];
        let (mut a, mut b) = (Scratch::new(dim), Scratch::new(dim));
        reference_decode(q, &points, &mut reference, &mut a);
        nearest_batch(q, &points, &mut got, &mut b).unwrap();
        assert_eq!(reference, got, "{name} diverged at {vectors} vectors");

        // Negation symmetry: same corpus, negated.
        let negated: Vec<f64> = points.iter().map(|v| -v).collect();
        reference_decode(q, &negated, &mut reference, &mut a);
        nearest_batch(q, &negated, &mut got, &mut b).unwrap();
        assert_eq!(reference, got, "{name} diverged under negation");
    }
}

#[test]
fn zn_kernel_matches_the_per_vector_path() {
    for n in [2usize, 3, 5, 8, 24] {
        check_family(
            &Zn::new(n).unwrap(),
            &format!("zn{n}"),
            0x2100_0000 + u64::try_from(n).unwrap(),
        );
    }
}

#[test]
fn dn_kernel_matches_the_per_vector_path() {
    for n in [2usize, 3, 5, 8, 24] {
        check_family(
            &Dn::new(n).unwrap(),
            &format!("dn{n}"),
            0x2200_0000 + u64::try_from(n).unwrap(),
        );
    }
}

#[test]
fn dnplus_and_e8_kernels_match_the_per_vector_path() {
    for n in [2usize, 4, 6, 8, 16] {
        check_family(
            &DnPlus::new(n).unwrap(),
            &format!("dnplus{n}"),
            0x2300_0000 + u64::try_from(n).unwrap(),
        );
    }
    check_family(&e8(), "e8", 0x2300_0008);
}

#[test]
fn an_and_scaled_batches_match_per_vector_path() {
    check_family(&An::new(7).unwrap(), "an7", 0x2400_0007);
    let inner = Dn::new(8).unwrap();
    check_family(&Scaled::new(&inner, 1).unwrap(), "scaled1-dn8", 0x2500_0001);
    check_family(&Scaled::new(&inner, 4).unwrap(), "scaled4-dn8", 0x2500_0004);
    check_family(&Scaled::new(&inner, 3).unwrap(), "scaled3-dn8", 0x2500_0003);
    check_family(&Scaled::new(e8(), 4).unwrap(), "scaled4-e8", 0x2500_0008);
    check_family(
        &Scaled::new(Scaled::new(Dn::new(4).unwrap(), 2).unwrap(), 3).unwrap(),
        "scaled-nested-dn4",
        0x2500_0010,
    );
}

#[test]
fn wide_and_odd_even_dn_and_dnplus_batches_match_per_vector() {
    for n in [3usize, 6, 10, 24, 34] {
        check_family(
            &Dn::new(n).unwrap(),
            &format!("dn{n}"),
            0x2600_0000 + u64::try_from(n).unwrap(),
        );
    }
    for n in [2usize, 6, 10, 24, 34] {
        check_family(
            &DnPlus::new(n).unwrap(),
            &format!("dnplus{n}"),
            0x2700_0000 + u64::try_from(n).unwrap(),
        );
    }
}

#[test]
fn scaled_batch_overflow_and_inner_error_preserve_prefix_writes() {
    struct MockInner {
        coords: [i64; 2],
    }

    impl Quantizer for MockInner {
        fn dim(&self) -> usize {
            2
        }
        fn scale(&self) -> i64 {
            1
        }
        fn nearest(
            &self,
            x: &[f64],
            out: &mut [i64],
            _scratch: &mut Scratch,
        ) -> Result<(), DecodeError> {
            if x[0] < -100.0 {
                return Err(DecodeError::NonFinite { index: 0 });
            }
            if x[0] > 100.0 {
                out.copy_from_slice(&[i64::MAX, 1]);
            } else {
                out.copy_from_slice(&self.coords);
            }
            Ok(())
        }
    }

    let mut scratch = Scratch::new(2);
    let mut points = vec![1.0; 2 * 10];
    points[10] = 500.0;
    let mut out = vec![77i64; points.len()];
    let over = Scaled::new(MockInner { coords: [2, -3] }, 4).unwrap();
    assert!(nearest_batch(&over, &points, &mut out, &mut scratch).is_err());
    assert!(out[..10].iter().all(|&v| v == 8 || v == -12));
    assert!(out[10..].iter().all(|&v| v == 77));

    out.fill(77);
    let mut err_points = vec![1.0; 2 * 10];
    err_points[6] = -500.0;
    let inner_err = Scaled::new(MockInner { coords: [2, -3] }, 4).unwrap();
    assert_eq!(
        nearest_batch(&inner_err, &err_points, &mut out, &mut scratch),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert!(out[..6].iter().all(|&v| v == 8 || v == -12));
    assert!(out[6..].iter().all(|&v| v == 77));
}

#[test]
fn dnplus_and_e8_batches_match_per_vector_at_coord_limit() {
    let q4 = DnPlus::new(4).unwrap();
    let mut points4 = Vec::with_capacity(16 * 4);
    points4.extend_from_slice(&[-COORD_LIMIT, -0.5, 0.5, 0.5]);
    points4.extend_from_slice(&[COORD_LIMIT, 0.5, -0.5, -0.5]);
    points4.extend_from_slice(&[
        -COORD_LIMIT,
        -COORD_LIMIT + 0.5,
        -COORD_LIMIT + 0.5,
        -COORD_LIMIT + 0.5,
    ]);
    points4.extend_from_slice(&[
        COORD_LIMIT,
        COORD_LIMIT - 0.5,
        COORD_LIMIT - 0.5,
        COORD_LIMIT - 0.5,
    ]);
    points4.extend_from_slice(&[
        COORD_LIMIT,
        COORD_LIMIT,
        COORD_LIMIT - 0.5,
        COORD_LIMIT - 0.5,
    ]);
    points4.extend_from_slice(&[
        -COORD_LIMIT,
        -COORD_LIMIT,
        -COORD_LIMIT + 0.5,
        -COORD_LIMIT + 0.5,
    ]);
    points4.extend_from_slice(&[-COORD_LIMIT; 4]);
    points4.extend_from_slice(&[COORD_LIMIT; 4]);
    let mut rng = Rng(0xC00D_1111_2222_3333);
    while points4.len() < 16 * 4 {
        points4.push(rng.dyadic());
    }

    let mut reference4 = vec![0i64; points4.len()];
    let mut batched4 = vec![0i64; points4.len()];
    let mut scratch = Scratch::new(8);
    reference_decode(&q4, &points4, &mut reference4, &mut scratch);
    nearest_batch(&q4, &points4, &mut batched4, &mut scratch).unwrap();
    assert_eq!(batched4, reference4);
    assert_eq!(&batched4[..4], &[-COORD_LIMIT_I64 * 2 - 1, -1, 1, 1]);
    assert_eq!(&batched4[4..8], &[COORD_LIMIT_I64 * 2 + 1, 1, -1, -1]);

    let zn4 = Zn::new(4).unwrap();
    let dn4 = Dn::new(4).unwrap();
    let quantizers4: [&dyn Quantizer; 2] = [&zn4, &dn4];
    for q in quantizers4 {
        let mut r = vec![0i64; points4.len()];
        let mut b = vec![0i64; points4.len()];
        reference_decode(q, &points4, &mut r, &mut scratch);
        nearest_batch(q, &points4, &mut b, &mut scratch).unwrap();
        assert_eq!(b, r);
    }

    let q8 = e8();
    let mut points8 = Vec::with_capacity(16 * 8);
    points8.extend_from_slice(&[-COORD_LIMIT, -0.5, 0.5, 0.5, 0.5, -0.5, 0.5, -0.5]);
    points8.extend_from_slice(&[COORD_LIMIT, 0.5, -0.5, -0.5, -0.5, 0.5, -0.5, 0.5]);
    points8.extend_from_slice(&[-COORD_LIMIT; 8]);
    points8.extend_from_slice(&[COORD_LIMIT; 8]);
    while points8.len() < 16 * 8 {
        points8.push(rng.dyadic());
    }
    let mut reference8 = vec![0i64; points8.len()];
    let mut batched8 = vec![0i64; points8.len()];
    reference_decode(&q8, &points8, &mut reference8, &mut scratch);
    nearest_batch(&q8, &points8, &mut batched8, &mut scratch).unwrap();
    assert_eq!(batched8, reference8);
    assert_eq!(
        &batched8[..8],
        &[-COORD_LIMIT_I64 * 2 - 1, -1, 1, 1, 1, -1, 1, -1]
    );
}

#[test]
fn invalid_batches_reproduce_the_documented_partial_writes() {
    let poisons = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        COORD_LIMIT + 1.0,
        -(COORD_LIMIT + 1.0),
        30_000_000_000_000_000.0,
    ];

    let zn8 = Zn::new(8).unwrap();
    let dn8 = Dn::new(8).unwrap();
    let dnp4 = DnPlus::new(4).unwrap();
    let e8q = e8();
    let named: [(&dyn Quantizer, &str); 4] = [
        (&zn8, "zn8"),
        (&dn8, "dn8"),
        (&dnp4, "dnplus4"),
        (&e8q, "e8"),
    ];
    for (q, name) in named {
        let dim = q.dim();
        let vectors = 16usize;
        let mut rng = Rng(0xBA0D_BA7C_0000_0001);
        let mut points: Vec<f64> = (0..dim * vectors).map(|_| rng.dyadic()).collect();
        let mut reference = vec![77i64; points.len()];
        let mut got = vec![77i64; points.len()];
        let (mut a, mut b) = (Scratch::new(dim), Scratch::new(dim));

        for bad_index in [0, dim, dim * 5, points.len() - 1] {
            let saved = points[bad_index];
            for poison in poisons {
                points[bad_index] = poison;

                reference.fill(77);
                let mut expected_error = None;
                for (src, dst) in points
                    .chunks_exact(dim)
                    .zip(reference.chunks_exact_mut(dim))
                {
                    if let Err(error) = q.nearest(src, dst, &mut a) {
                        expected_error = Some(error);
                        break;
                    }
                }
                if poison.is_finite() {
                    assert!(matches!(
                        expected_error,
                        Some(DecodeError::CoordinateOutOfRange { .. })
                    ));
                } else {
                    assert!(matches!(
                        expected_error,
                        Some(DecodeError::NonFinite { .. })
                    ));
                }

                got.fill(77);
                let got_error = nearest_batch(q, &points, &mut got, &mut b);
                assert_eq!(
                    got_error.err(),
                    expected_error,
                    "{name}: error differs with poison {poison} at {bad_index}"
                );
                assert_eq!(
                    got, reference,
                    "{name}: partial-write state differs with poison {poison} at {bad_index}"
                );

                points[bad_index] = saved;
            }
        }
    }
}

#[test]
fn ragged_batches_are_rejected_unchanged() {
    let q = Zn::new(2).unwrap();
    let mut scratch = Scratch::new(2);

    let mut out3 = [77i64; 3];
    // Three points cannot be whole vectors of dimension two.
    assert_eq!(
        nearest_batch(&q, &[1.0, 2.0, 3.0], &mut out3, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 4,
            found: 3,
        })
    );
    assert_eq!(out3, [77; 3]);

    // Input and output lengths disagree.
    assert_eq!(
        nearest_batch(&q, &[1.0, 2.0], &mut out3, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 3,
        })
    );
    assert_eq!(out3, [77; 3]);

    let mut out2 = [77i64; 2];
    assert_eq!(
        nearest_batch(&q, &[1.0, 2.0, 3.0, 4.0], &mut out2, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 4,
            found: 2,
        })
    );
    assert_eq!(out2, [77; 2]);

    let mut out4 = [77i64; 4];
    assert_eq!(
        nearest_batch(&q, &[1.0, 2.0], &mut out4, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 4,
        })
    );
    assert_eq!(out4, [77; 4]);

    assert_eq!(
        nearest_batch(&ZeroDimQuantizer, &[], &mut [], &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 1,
            found: 0,
        })
    );

    nearest_batch(&q, &[], &mut [], &mut scratch).unwrap();
}

#[cfg(feature = "internals")]
#[test]
fn scalar_round_plane_matches_round_away_elementwise() {
    let mut rng = Rng(0x5CA1_0000_0000_0001);
    let mut x: Vec<f64> = (0..1000)
        .map(|i| {
            let raw = rng.dyadic();
            if i % 3 == 0 { raw.round() } else { raw }
        })
        .collect();
    x.extend_from_slice(&[
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        0.499_999_999_999_999_94,
        -0.499_999_999_999_999_94,
        COORD_LIMIT,
        -COORD_LIMIT,
        COORD_LIMIT - 0.5,
        -COORD_LIMIT + 0.5,
    ]);
    let mut got = vec![0i64; x.len()];
    round_plane_scalar(&x, &mut got);
    let mut expected = vec![0i64; x.len()];
    round_nearest(&x, &mut expected).unwrap();
    assert_eq!(got, expected);
}

#[cfg(all(feature = "internals", feature = "simd", target_arch = "x86_64"))]
#[test]
fn round_plane_avx2_matches_scalar_across_lengths_ties_and_coord_limits() {
    use archmage::{SimdToken, X64V3Token};
    use lattica_engine::internals::kernel::round_plane_avx2;

    let Some(token) = X64V3Token::summon() else {
        return;
    };

    let edge_values = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        0.499_999_999_999_999_94,
        -0.499_999_999_999_999_94,
        COORD_LIMIT,
        -COORD_LIMIT,
        COORD_LIMIT - 0.5,
        -COORD_LIMIT + 0.5,
    ];
    let mut rng = Rng(0xA7E2_0000_1234_5678);
    let mut pattern = Vec::with_capacity(257);
    pattern.extend_from_slice(&edge_values);
    while pattern.len() < 257 {
        let raw = rng.dyadic();
        if pattern.len() % 3 == 0 {
            pattern.push((raw * 2.0).round() / 2.0);
        } else {
            pattern.push(raw);
        }
    }

    for len in (0..=33).chain([64, 65, 257]) {
        let input = &pattern[..len];
        let mut scalar_out = vec![0i64; len];
        let mut avx2_out = vec![0i64; len];
        round_plane_scalar(input, &mut scalar_out);
        round_plane_avx2(token, input, &mut avx2_out);
        assert_eq!(avx2_out, scalar_out, "AVX2 diverged at length {len}");

        let mut exact_out = vec![0i64; len];
        round_nearest(input, &mut exact_out).unwrap();
        assert_eq!(
            avx2_out, exact_out,
            "AVX2 diverged from oracle at length {len}"
        );
    }

    // Rotate every edge value through all four AVX2 lanes and scalar tails.
    for len in [1usize, 2, 3, 4, 5, 6, 7, 8, 65] {
        for start in 0..edge_values.len() {
            let input: Vec<f64> = (0..len)
                .map(|i| edge_values[(start + i) % edge_values.len()])
                .collect();
            let mut scalar_out = vec![0i64; len];
            let mut avx2_out = vec![0i64; len];
            round_plane_scalar(&input, &mut scalar_out);
            round_plane_avx2(token, &input, &mut avx2_out);
            assert_eq!(
                avx2_out, scalar_out,
                "AVX2 lane/tail diverged at length {len}, start {start}"
            );
        }
    }
}

#[cfg(feature = "internals")]
fn expected_kernel_route() -> BatchRoute {
    let backend = resolved_backend_name();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        match backend {
            #[cfg(feature = "simd512")]
            "v4" => BatchRoute::Avx512,
            "v3" | "v3_gfni_crypto" => BatchRoute::Avx2,
            "scalar" => BatchRoute::Scalar,
            _ => panic!("unexpected resolved backend {backend:?}"),
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        assert_eq!(backend, "scalar");
        BatchRoute::Scalar
    }
}

#[cfg(feature = "internals")]
fn assert_route<Q: Quantizer + ?Sized>(
    q: &Q,
    points: &[f64],
    expected: BatchRoute,
    expect_ok: bool,
) {
    let mut scratch = Scratch::new(q.dim());
    let mut out = vec![0i64; points.len()];

    reset_last_route();
    let res_fn = nearest_batch(q, points, &mut out, &mut scratch);
    assert_eq!(res_fn.is_ok(), expect_ok);
    assert_eq!(last_route(), Some(expected));

    out.fill(0);
    reset_last_route();
    let res_method = q.nearest_batch(points, &mut out, &mut scratch);
    assert_eq!(res_method.is_ok(), expect_ok);
    assert_eq!(last_route(), Some(expected));
}

#[cfg(feature = "internals")]
fn assert_route_dyn(q: &dyn Quantizer, points: &[f64], expected: BatchRoute, expect_ok: bool) {
    assert_route(q, points, expected, expect_ok);
}

#[cfg(feature = "internals")]
fn check_kernel_family_routes<Q: Quantizer>(q: &Q, active_route: BatchRoute, rng: &mut Rng) {
    let dim = q.dim();
    for below in [1usize, DISPATCH_MIN_VECTORS - 1] {
        let short: Vec<f64> = (0..dim * below).map(|_| rng.dyadic()).collect();
        assert_route(q, &short, BatchRoute::PerVectorFallback, true);
        assert_route_dyn(q, &short, BatchRoute::PerVectorFallback, true);
    }

    let above_count = DISPATCH_MIN_VECTORS + 5;
    let valid: Vec<f64> = (0..dim * above_count).map(|_| rng.dyadic()).collect();
    for count in [DISPATCH_MIN_VECTORS, above_count] {
        let slice = &valid[..dim * count];
        assert_route(q, slice, active_route, true);
        assert_route_dyn(q, slice, active_route, true);
    }

    let mut poisoned_nan = valid.clone();
    poisoned_nan[dim * 3 + 1] = f64::NAN;
    assert_route(q, &poisoned_nan, BatchRoute::PerVectorFallback, false);
    assert_route_dyn(q, &poisoned_nan, BatchRoute::PerVectorFallback, false);

    let mut poisoned_range = valid;
    poisoned_range[dim * 4 + 2] = COORD_LIMIT + 1.0;
    assert_route(q, &poisoned_range, BatchRoute::PerVectorFallback, false);
    assert_route_dyn(q, &poisoned_range, BatchRoute::PerVectorFallback, false);
}

#[cfg(feature = "internals")]
#[test]
fn nearest_batch_records_expected_active_routes() {
    reset_last_route();
    assert_eq!(last_route(), None);

    let active_route = expected_kernel_route();
    let mut rng = Rng(0x7007_0000_0000_0001);

    check_kernel_family_routes(&Zn::new(8).unwrap(), active_route, &mut rng);
    check_kernel_family_routes(&Dn::new(8).unwrap(), active_route, &mut rng);
    check_kernel_family_routes(&e8(), active_route, &mut rng);

    let an7 = An::new(7).unwrap();
    let scaled_dn8 = Scaled::new(Dn::new(8).unwrap(), 4).unwrap();
    let valid8: Vec<f64> = (0..8 * (DISPATCH_MIN_VECTORS + 5))
        .map(|_| rng.dyadic())
        .collect();
    assert_route(&an7, &valid8, BatchRoute::PerVectorFallback, true);
    assert_route_dyn(&an7, &valid8, BatchRoute::PerVectorFallback, true);
    let expected_scaled_route = if active_route == BatchRoute::Scalar {
        BatchRoute::PerVectorFallback
    } else {
        active_route
    };
    assert_route(&scaled_dn8, &valid8, expected_scaled_route, true);
    assert_route_dyn(&scaled_dn8, &valid8, expected_scaled_route, true);
    let mut bad_scaled = valid8.clone();
    bad_scaled[11] = f64::NAN;
    assert_route(
        &scaled_dn8,
        &bad_scaled,
        BatchRoute::PerVectorFallback,
        false,
    );
    let scaled_nonpow2 = Scaled::new(e8(), 3).unwrap();
    assert_route(&scaled_nonpow2, &valid8, expected_scaled_route, true);
}

#[cfg(all(feature = "internals", feature = "simd512", target_arch = "x86_64"))]
#[test]
fn round_plane_avx512_matches_scalar_across_lengths_ties_and_coord_limits() {
    use archmage::{SimdToken, X64V4Token};
    use lattica_engine::internals::kernel::round_plane_avx512;

    let Some(token) = X64V4Token::summon() else {
        return;
    };

    let edge_values = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        0.499_999_999_999_999_94,
        -0.499_999_999_999_999_94,
        COORD_LIMIT,
        -COORD_LIMIT,
        COORD_LIMIT - 0.5,
        -COORD_LIMIT + 0.5,
    ];
    let mut rng = Rng(0xA512_0000_1234_5678);
    let mut pattern = Vec::with_capacity(257);
    pattern.extend_from_slice(&edge_values);
    while pattern.len() < 257 {
        let raw = rng.dyadic();
        if pattern.len() % 3 == 0 {
            pattern.push((raw * 2.0).round() / 2.0);
        } else {
            pattern.push(raw);
        }
    }

    for len in (0..=33).chain([64, 65, 257]) {
        let input = &pattern[..len];
        let mut scalar_out = vec![0i64; len];
        let mut avx512_out = vec![0i64; len];
        round_plane_scalar(input, &mut scalar_out);
        round_plane_avx512(token, input, &mut avx512_out);
        assert_eq!(avx512_out, scalar_out, "AVX-512 diverged at length {len}");
    }
}
