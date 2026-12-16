//! Acceptance tests: Babai rounding and nearest-plane.
//!
//! # The oracle is exhaustive search, not a stored answer
//!
//! `exact_nearest` walks a box that provably contains the true nearest point
//! (sized by Babai's own answer through `G⁻¹ = adj(G)/det(G)`), so the oracle
//! is independent of the code it checks. The inequality "Babai never beats the
//! optimum" is the gate; how often it matches is the quality measurement.

#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]

use lattica::basis::{Gram, unimodular_inverse};
use lattica::error::{RangeError, ReduceError};
use lattica::gso::Gso;
use lattica::named::{e8, zn};
use lattica::reduce::{Delta, lll};
use lattica_engine::{COORD_LIMIT, DecodeError, babai};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn signed(&mut self, bound: i64) -> i64 {
        i64::try_from(self.next() % u64::try_from(2 * bound + 1).unwrap()).unwrap() - bound
    }

    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// A random positive-definite Gram matrix, from a random full-rank basis.
fn random_gram(rng: &mut Rng, dim: usize, bound: i64) -> Option<Gram<i64>> {
    let data: Vec<i64> = (0..dim * dim).map(|_| rng.signed(bound)).collect();
    let basis = lattica::Basis::from_rows(dim, dim, &data).ok()?;
    let gram = basis.gram().ok()?;
    if gram.det().ok()? <= 0 {
        return None;
    }
    Gso::new(&gram).ok()?;
    Some(gram)
}

/// The true nearest lattice point to the coefficient vector `target`, by
/// exhaustive search over a box that provably contains it.
///
/// If `seed` is any lattice point at squared distance `R²`, then any nearer
/// point satisfies `(target_i - z_i)² ≤ R²·(G⁻¹)_ii`, and `G⁻¹ = adj(G)/det(G)`.
/// The box is therefore exact, and Babai's own answer supplies `R²`.
fn exact_nearest(gram: &Gram<i64>, target: &[f64], seed: &[i64]) -> (Vec<i64>, f64) {
    let dim = gram.dim();
    let det = gram.det().unwrap() as f64;
    let adj = gram.adjugate().unwrap();

    let mut best = seed.to_vec();
    let mut best_distance = babai::distance_sq(gram, target, seed).unwrap();

    let widths: Vec<i64> = (0..dim)
        .map(|idx| {
            let variance = best_distance * (adj.entry(idx, idx) as f64) / det;
            (variance.max(0.0).sqrt() + 1.0).ceil() as i64
        })
        .collect();
    let centre: Vec<i64> = target.iter().map(|val| val.round() as i64).collect();
    let low: Vec<i64> = (0..dim).map(|idx| centre[idx] - widths[idx]).collect();
    let high: Vec<i64> = (0..dim).map(|idx| centre[idx] + widths[idx]).collect();

    let mut point = low.clone();
    loop {
        let dist = babai::distance_sq(gram, target, &point).unwrap();
        if dist < best_distance {
            best_distance = dist;
            best.copy_from_slice(&point);
        }
        let mut idx = 0;
        while idx < dim {
            point[idx] += 1;
            if point[idx] <= high[idx] {
                break;
            }
            point[idx] = low[idx];
            idx += 1;
        }
        if idx == dim {
            break;
        }
    }
    (best, best_distance)
}

#[test]
fn babai_never_beats_the_true_nearest_point_and_often_matches_it() {
    let mut rng = Rng(0x66AA_7799_8811_9922);
    let mut exact_hits = 0usize;
    let mut trials = 0usize;

    for dim in 2..=4 {
        for _ in 0..30 {
            let Some(gram) = random_gram(&mut rng, dim, 4) else {
                continue;
            };
            // Reduce first: nearest-plane is only as good as its basis.
            let Ok(reduced) = lll(&gram, Delta::STRONG) else {
                continue;
            };
            let Ok(gso) = Gso::new(&reduced.gram) else {
                continue;
            };

            for _ in 0..20 {
                let target: Vec<f64> = (0..dim).map(|_| (rng.unit() - 0.5) * 8.0).collect();

                let mut work = target.clone();
                let mut plane = vec![0i64; dim];
                babai::nearest_plane(&gso, &mut work, &mut plane).unwrap();
                let plane_distance = babai::distance_sq(&reduced.gram, &target, &plane).unwrap();

                let (_, optimal) = exact_nearest(&reduced.gram, &target, &plane);

                assert!(
                    plane_distance >= optimal - 1e-9,
                    "Babai beat the optimum, so the oracle is wrong"
                );
                trials += 1;
                if (plane_distance - optimal).abs() < 1e-9 {
                    exact_hits += 1;
                }

                // Rounding is never better than nearest-plane's guarantee, but
                // it must still land on a lattice point at a finite distance.
                let mut rounded = vec![0i64; dim];
                babai::round(&target, &mut rounded).unwrap();
                assert!(
                    babai::distance_sq(&reduced.gram, &target, &rounded).unwrap() >= optimal - 1e-9
                );
            }
        }
    }

    assert!(trials > 300, "only {trials} Babai trials ran");
    // On a strongly reduced basis in low dimension it should usually be exact;
    // this is a quality measurement, and the inequality above is the gate.
    println!("nearest-plane was optimal on {exact_hits} of {trials} targets");
    assert!(
        exact_hits * 10 >= trials * 7,
        "nearest-plane was optimal only {exact_hits}/{trials} times"
    );
}

#[test]
fn nearest_plane_is_exact_on_the_integer_lattice_at_any_dimension() {
    let mut rng = Rng(0x7799_8811_9922_AA33);
    for dim in [2usize, 5, 8, 16] {
        let gram = zn::<i64>(dim).unwrap();
        let gso = Gso::new(&gram).unwrap();
        for _ in 0..200 {
            let target: Vec<f64> = (0..dim).map(|_| (rng.unit() - 0.5) * 20.0).collect();
            let mut work = target.clone();
            let mut plane = vec![0i64; dim];
            babai::nearest_plane(&gso, &mut work, &mut plane).unwrap();

            let mut rounded = vec![0i64; dim];
            babai::round(&target, &mut rounded).unwrap();
            assert_eq!(plane, rounded, "Z^n: nearest-plane is plain rounding");
        }
    }
}

#[test]
fn reduction_improves_what_babai_can_do() {
    // Both decoders evaluate the exact same geometric target `t * B` by mapping
    // `t` into the reduced basis via `U⁻¹` and mapping the reduced integer
    // decision back via `U`.
    let gram = Gram::<i64>::from_rows(2, &[10_001, 9999, 9999, 10_001]).unwrap();
    let reduced = lll(&gram, Delta::STRONG).unwrap();
    let inverse = unimodular_inverse(&reduced.transform).unwrap();

    let raw = Gso::new(&gram).unwrap();
    let good = Gso::new(&reduced.gram).unwrap();

    let mut skewed_loss = 0.0f64;
    let mut reduced_loss = 0.0f64;
    let mut rng = Rng(0x8811_9922_AA33_BB44);
    for _ in 0..200 {
        let target = [(rng.unit() - 0.5) * 6.0, (rng.unit() - 0.5) * 6.0];

        let mut work_raw = target;
        let mut z_raw = [0i64; 2];
        babai::nearest_plane(&raw, &mut work_raw, &mut z_raw).unwrap();
        let (_, optimal) = exact_nearest(&gram, &target, &z_raw);
        let raw_distance = babai::distance_sq(&gram, &target, &z_raw).unwrap();
        assert!(raw_distance >= optimal - 1e-9);
        skewed_loss += raw_distance - optimal;

        let mut target_reduced = [0.0f64; 2];
        for (col, slot) in target_reduced.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (row, &val) in target.iter().enumerate() {
                acc += val * (inverse.get(row, col) as f64);
            }
            *slot = acc;
        }
        let target_reduced_orig = target_reduced;

        let mut z_reduced = [0i64; 2];
        babai::nearest_plane(&good, &mut target_reduced, &mut z_reduced).unwrap();

        let mut z_mapped = [0i64; 2];
        for (col, slot) in z_mapped.iter_mut().enumerate() {
            let mut acc = 0i64;
            for (row, &val) in z_reduced.iter().enumerate() {
                acc += val * reduced.transform.get(row, col);
            }
            *slot = acc;
        }

        let mapped_distance = babai::distance_sq(&gram, &target, &z_mapped).unwrap();
        let reduced_distance =
            babai::distance_sq(&reduced.gram, &target_reduced_orig, &z_reduced).unwrap();
        assert!(
            (mapped_distance - reduced_distance).abs() < 1e-9,
            "mapped distance {mapped_distance} disagreed with reduced distance {reduced_distance}"
        );
        assert!(mapped_distance >= optimal - 1e-9);
        reduced_loss += mapped_distance - optimal;
    }
    assert!(
        reduced_loss < skewed_loss,
        "reduction did not help: {reduced_loss} vs {skewed_loss}"
    );
}

#[test]
fn babai_coefficients_and_distance_validate_inputs() {
    let gram = zn::<i64>(2).unwrap();

    // `coefficients`: wrong `inner.len()`, wrong `out.len()`, singular Gram, and valid recovery.
    let mut coeff_out = [3.5f64, -2.5];
    assert_eq!(
        babai::coefficients(&gram, &[1.0], &mut coeff_out),
        Err(ReduceError::Range(RangeError::Shape {
            expected: 2,
            found: 1,
        }))
    );
    assert_eq!(coeff_out, [3.5, -2.5]);

    let mut short_coeff_out = [3.5f64; 1];
    assert_eq!(
        babai::coefficients(&gram, &[1.0, 2.0], &mut short_coeff_out),
        Err(ReduceError::Range(RangeError::Shape {
            expected: 2,
            found: 1,
        }))
    );
    assert_eq!(short_coeff_out, [3.5]);

    let singular = Gram::<i64>::from_rows(2, &[1, 1, 1, 1]).unwrap();
    assert_eq!(
        babai::coefficients(&singular, &[1.0, 1.0], &mut coeff_out),
        Err(ReduceError::Singular)
    );
    assert_eq!(coeff_out, [3.5, -2.5]);

    let e8_gram = e8::<i64>().unwrap();
    let expected_t = [0.25f64, -1.5, 2.0, 0.5, -0.25, 1.75, 0.0, -3.5];
    let mut inner = [0.0f64; 8];
    for (col, slot) in inner.iter_mut().enumerate() {
        *slot = expected_t
            .iter()
            .enumerate()
            .map(|(row, &val)| val * (e8_gram.entry(row, col) as f64))
            .sum();
    }
    let mut recovered = [0.0f64; 8];
    babai::coefficients(&e8_gram, &inner, &mut recovered).unwrap();
    for (&got, &want) in recovered.iter().zip(&expected_t) {
        assert!((got - want).abs() < 1e-9);
    }

    // `distance_sq`: wrong `target.len()`, wrong `point.len()`, `NonFinite`.
    assert_eq!(
        babai::distance_sq(&gram, &[0.0], &[0, 0]),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    assert_eq!(
        babai::distance_sq(&gram, &[0.0, 0.0], &[0]),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    assert_eq!(
        babai::distance_sq(&gram, &[f64::NAN, 0.0], &[0, 0]),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert_eq!(
        babai::distance_sq(&gram, &[0.0, f64::NEG_INFINITY], &[0, 0]),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert!(babai::distance_sq(&gram, &[COORD_LIMIT * 2.0, 0.0], &[0, 0]).is_ok());
}

#[test]
fn babai_round_and_nearest_plane_validate_inputs() {
    let gram = zn::<i64>(2).unwrap();
    let gso = Gso::new(&gram).unwrap();

    // `round`: wrong `out.len()`, `NonFinite`, `CoordinateOutOfRange`.
    let mut short_int_out = [77i64; 1];
    assert_eq!(
        babai::round(&[1.0, 2.0], &mut short_int_out),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    assert_eq!(short_int_out, [77]);

    let mut int_out = [77i64; 2];
    assert_eq!(
        babai::round(&[1.0], &mut int_out),
        Err(DecodeError::LengthMismatch {
            expected: 1,
            found: 2,
        })
    );
    assert_eq!(
        babai::round(&[1.0, f64::NAN], &mut int_out),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(
        babai::round(&[f64::NEG_INFINITY, 1.0], &mut int_out),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert_eq!(
        babai::round(&[1.0, -(COORD_LIMIT + 1.0)], &mut int_out),
        Err(DecodeError::CoordinateOutOfRange { index: 1 })
    );
    assert_eq!(int_out, [77, 77]);

    // `nearest_plane`: wrong `coefficients.len()`, wrong `out.len()`, `NonFinite`, `CoordinateOutOfRange`.
    let mut ok_work = [0.25f64, 0.25];
    assert_eq!(
        babai::nearest_plane(&gso, &mut [0.0], &mut int_out),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    assert_eq!(
        babai::nearest_plane(&gso, &mut ok_work, &mut short_int_out),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    assert_eq!(ok_work, [0.25, 0.25]);
    assert_eq!(short_int_out, [77]);

    let mut nan_work = [0.5f64, f64::INFINITY];
    assert_eq!(
        babai::nearest_plane(&gso, &mut nan_work, &mut int_out),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(nan_work[0], 0.5);
    assert!(nan_work[1].is_infinite());
    assert_eq!(int_out, [77, 77]);

    let mut big_work = [COORD_LIMIT * 2.0, 0.5];
    assert_eq!(
        babai::nearest_plane(&gso, &mut big_work, &mut int_out),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(big_work, [COORD_LIMIT * 2.0, 0.5]);
    assert_eq!(int_out, [77, 77]);
}

#[test]
fn nearest_plane_rejects_mid_descent_center_out_of_range() {
    let skewed = Gram::<i64>::from_rows(2, &[1, 1000, 1000, 1_000_001]).unwrap();
    let gso = Gso::new(&skewed).unwrap();

    let mut work = [COORD_LIMIT - 100.0, 0.25];
    let mut out = [77i64; 2];
    assert_eq!(
        babai::nearest_plane(&gso, &mut work, &mut out),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    // Step 1 completed before step 0 failed; slot 0 remained untouched.
    assert_eq!(out, [77, 0]);
    assert_eq!(work, [COORD_LIMIT - 100.0, 0.25]);

    let mut neg_work = [-(COORD_LIMIT - 100.0), 0.75];
    let mut neg_out = [77i64; 2];
    assert_eq!(
        babai::nearest_plane(&gso, &mut neg_work, &mut neg_out),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(neg_out, [77, 1]);
    assert_eq!(neg_work, [-(COORD_LIMIT - 100.0), -0.25]);
}
