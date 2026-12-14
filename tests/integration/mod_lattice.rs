//! Acceptance tests: `mod Λ`, dithering, scaling, and the shaping gain.
//!
//! The `mod Λ` identities are asserted *exactly*. Query points are dyadic and
//! lattice points are integers or half-integers, so every intermediate is
//! exactly representable and an approximate comparison would only hide bugs.

#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]

use lattica::error::{LatticeError, Op, RangeError};
use lattica::named::{e8_generator, e8_scaled};
use lattice_engine::{
    COORD_LIMIT, DecodeError, Dn, Quantizer, Scaled, Scratch, Zn, e8 as e8_decoder, mod_lattice,
    mod_lattice_dithered,
};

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
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn norm_sq(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum()
}

fn is_dn_lattice_diff(a: &[f64], b: &[f64]) -> bool {
    let mut sum = 0i64;
    for (&x, &y) in a.iter().zip(b) {
        let diff = x - y;
        let rounded = diff.round();
        if diff != rounded {
            return false;
        }
        sum += rounded as i64;
    }
    sum % 2 == 0
}

struct FixedQuantizer {
    scale: i64,
    coords: [i64; 2],
}

impl Quantizer for FixedQuantizer {
    fn dim(&self) -> usize {
        2
    }

    fn scale(&self) -> i64 {
        self.scale
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        _scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        if x.len() != 2 {
            return Err(DecodeError::LengthMismatch {
                expected: 2,
                found: x.len(),
            });
        }
        if out.len() != 2 {
            return Err(DecodeError::LengthMismatch {
                expected: 2,
                found: out.len(),
            });
        }
        out.copy_from_slice(&self.coords);
        Ok(())
    }
}

// ---------------------------------------------------------------- mod lattice

#[test]
fn reduction_congruence_and_norm_hold_even_on_tie_boundaries() {
    let mut scratch = Scratch::new(8);

    // On a Voronoi tie boundary, `mod_lattice` need not be pointwise idempotent
    // because rounding ties go away from zero (`0.5 mod Z = -0.5`, then
    // `-0.5 mod Z = +0.5`). Congruence modulo Λ and norm equality still hold.
    let z1 = Zn::new(1).unwrap();
    let (mut z_once, mut z_twice) = ([0.0f64; 1], [0.0f64; 1]);
    mod_lattice(&z1, &[0.5], &mut z_once, &mut scratch).unwrap();
    assert_eq!(z_once, [-0.5]);
    mod_lattice(&z1, &z_once, &mut z_twice, &mut scratch).unwrap();
    assert_eq!(z_twice, [0.5]);
    assert_eq!(norm_sq(&z_once), norm_sq(&z_twice));
    assert_eq!(z_once[0] - z_twice[0], -1.0);

    let q = e8_decoder();
    let e8_map = e8_scaled::<i64>()
        .unwrap()
        .numerator()
        .coordinate_map()
        .unwrap();
    let (mut once, mut twice) = ([0.0f64; 8], [0.0f64; 8]);
    let mut point = [0i64; 8];

    // Exact E_8 boundary tie.
    let tie = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    mod_lattice(&q, &tie, &mut once, &mut scratch).unwrap();
    assert_eq!(once, [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    mod_lattice(&q, &once, &mut twice, &mut scratch).unwrap();
    assert_eq!(twice, [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(norm_sq(&once), norm_sq(&twice));
    let tie_diff: Vec<i64> = once
        .iter()
        .zip(&twice)
        .map(|(a, b)| ((a - b) * 2.0) as i64)
        .collect();
    assert!(e8_map.contains(&tie_diff).unwrap());

    let mut rng = Rng(0xA1B2_C3D4_E5F6_0718);
    let mut interior_hits = 0usize;
    for _ in 0..2000 {
        let x: Vec<f64> = (0..8).map(|_| rng.dyadic()).collect();
        mod_lattice(&q, &x, &mut once, &mut scratch).unwrap();
        mod_lattice(&q, &once, &mut twice, &mut scratch).unwrap();
        assert_eq!(
            norm_sq(&once),
            norm_sq(&twice),
            "re-reducing changed the norm"
        );

        q.nearest(&once, &mut point, &mut scratch).unwrap();
        assert!(
            e8_map.contains(&point).unwrap(),
            "decoded offset left E_8: {point:?}"
        );
        for i in 0..8 {
            assert_eq!(once[i] - point[i] as f64 / 2.0, twice[i]);
        }
        if point == [0i64; 8] {
            assert_eq!(once, twice);
            interior_hits += 1;
        }
    }
    assert!(interior_hits > 0);
}

#[test]
fn reduction_is_invariant_under_adding_a_lattice_vector() {
    let mut rng = Rng(0xB2C3_D4E5_F607_1829);
    let q = Dn::new(8).unwrap();
    let mut scratch = Scratch::new(8);
    let (mut plain, mut shifted) = ([0.0f64; 8], [0.0f64; 8]);

    // Half-integer sign-flip tie across zero: (-0.5, -0.5) + (1, 1) -> (0.5, 0.5).
    let tie = [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let tie_moved = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    mod_lattice(&q, &tie, &mut plain, &mut scratch).unwrap();
    mod_lattice(&q, &tie_moved, &mut shifted, &mut scratch).unwrap();
    assert_eq!(norm_sq(&plain), norm_sq(&shifted));
    assert!(is_dn_lattice_diff(&plain, &shifted));

    for _ in 0..1000 {
        let x: Vec<f64> = (0..8).map(|_| rng.dyadic()).collect();
        // An element of D_8: integral with an even coordinate sum.
        let mut lambda: Vec<f64> = (0..8)
            .map(|_| f64::from(i32::try_from(rng.next() % 7).unwrap()) - 3.0)
            .collect();
        if lambda.iter().sum::<f64>() % 2.0 != 0.0 {
            lambda[0] += 1.0;
        }
        let moved: Vec<f64> = x.iter().zip(&lambda).map(|(a, b)| a + b).collect();

        mod_lattice(&q, &x, &mut plain, &mut scratch).unwrap();
        mod_lattice(&q, &moved, &mut shifted, &mut scratch).unwrap();
        assert_eq!(norm_sq(&plain), norm_sq(&shifted));
        assert!(
            is_dn_lattice_diff(&plain, &shifted),
            "residuals differ by a non-D_8 vector"
        );
        if x.iter().all(|v| v - v.floor() != 0.5) {
            assert_eq!(plain, shifted, "(x + lambda) mod L != x mod L");
        }
    }
}

#[test]
fn distance_to_the_lattice_is_translation_invariant() {
    // Translating by a lattice vector cannot change the distance to the lattice,
    // though on Voronoi boundaries it can change which equidistant point wins
    // under the index and coset tie rules.
    let mut rng = Rng(0xB2C3_D4E5_F607_182A);
    let q = e8_decoder();
    let basis = e8_generator();
    let e8_map = e8_scaled::<i64>()
        .unwrap()
        .numerator()
        .coordinate_map()
        .unwrap();
    let mut scratch = Scratch::new(8);
    let (mut plain, mut shifted) = ([0.0f64; 8], [0.0f64; 8]);
    let mut boundary_hits = 0usize;

    for _ in 0..2000 {
        let x: Vec<f64> = (0..8).map(|_| rng.dyadic()).collect();
        let mut lambda = [0.0f64; 8];
        for row in &basis {
            let c = f64::from(i32::try_from(rng.next() % 5).unwrap()) - 2.0;
            for (dst, &b) in lambda.iter_mut().zip(row) {
                *dst += c * b;
            }
        }
        let moved: Vec<f64> = x.iter().zip(&lambda).map(|(a, b)| a + b).collect();

        mod_lattice(&q, &x, &mut plain, &mut scratch).unwrap();
        mod_lattice(&q, &moved, &mut shifted, &mut scratch).unwrap();

        assert_eq!(
            norm_sq(&plain),
            norm_sq(&shifted),
            "distance to the lattice changed under translation"
        );

        if plain != shifted {
            let diff: Vec<f64> = plain.iter().zip(&shifted).map(|(p, r)| p - r).collect();
            let mut point = [0i64; 8];
            let mut residue = [0.0f64; 8];
            mod_lattice(&q, &diff, &mut residue, &mut scratch).unwrap();
            assert_eq!(
                residue, [0.0; 8],
                "the two residuals differ by a non-lattice vector"
            );
            q.nearest(&diff, &mut point, &mut scratch).unwrap();
            assert!(e8_map.contains(&point).unwrap());
            for i in 0..8 {
                assert_eq!(diff[i], point[i] as f64 / 2.0);
            }
            boundary_hits += 1;
        }
    }
    assert!(boundary_hits > 0, "no boundary case was exercised");
}

#[test]
fn reduction_distributes_over_addition() {
    // ((a mod L) + b) mod L and (a + b) mod L are congruent mod L with equal
    // norm everywhere, and equal coordinatewise away from boundary ties.
    let mut rng = Rng(0xC3D4_E5F6_0718_293A);
    let q = Dn::new(6).unwrap();
    let mut scratch = Scratch::new(6);
    let (mut folded, mut direct, mut partial) = ([0.0f64; 6], [0.0f64; 6], [0.0f64; 6]);
    let mut exact_hits = 0usize;

    for _ in 0..2000 {
        let a: Vec<f64> = (0..6).map(|_| rng.dyadic()).collect();
        let b: Vec<f64> = (0..6).map(|_| rng.dyadic()).collect();

        mod_lattice(&q, &a, &mut partial, &mut scratch).unwrap();
        let mixed: Vec<f64> = partial.iter().zip(&b).map(|(p, v)| p + v).collect();
        mod_lattice(&q, &mixed, &mut folded, &mut scratch).unwrap();

        let sum: Vec<f64> = a.iter().zip(&b).map(|(p, v)| p + v).collect();
        mod_lattice(&q, &sum, &mut direct, &mut scratch).unwrap();

        assert_eq!(norm_sq(&folded), norm_sq(&direct));
        assert!(is_dn_lattice_diff(&folded, &direct));
        if folded == direct {
            exact_hits += 1;
        }
    }
    assert!(exact_hits > 1900);
}

#[test]
fn dithering_round_trips() {
    // ((x + d) mod L) - d recovers the plain residual shifted by the dither,
    // and is congruent mod L with equal norm when d is a lattice point.
    let mut rng = Rng(0xD4E5_F607_1829_3A4B);
    let q = Zn::new(5).unwrap();
    let mut scratch = Scratch::new(5);
    let (mut plain, mut dithered) = ([0.0f64; 5], [0.0f64; 5]);

    for _ in 0..1000 {
        let x: Vec<f64> = (0..5).map(|_| rng.dyadic()).collect();
        let lattice_dither: Vec<f64> = (0..5)
            .map(|_| f64::from(i32::try_from(rng.next() % 7).unwrap()) - 3.0)
            .collect();

        mod_lattice(&q, &x, &mut plain, &mut scratch).unwrap();
        mod_lattice_dithered(&q, &x, &lattice_dither, &mut dithered, &mut scratch).unwrap();
        let mut energy_a = 0.0;
        let mut energy_b = 0.0;
        for i in 0..5 {
            let folded = dithered[i] + lattice_dither[i];
            let gap = folded - plain[i];
            assert_eq!(gap, gap.round(), "residuals differ by a non-lattice vector");
            energy_a += folded * folded;
            energy_b += plain[i] * plain[i];
        }
        assert_eq!(energy_a, energy_b, "dithering changed the distance");
    }
}

#[test]
fn nested_scaled_dn_decodes_and_preserves_lattice_invariants() {
    let inner = Dn::new(4).unwrap();
    let nested = Scaled::new(Scaled::new(inner, 2).unwrap(), 3).unwrap();
    assert_eq!(nested.dim(), 4);
    assert_eq!(nested.scale(), 1);
    assert_eq!(nested.factor(), 3);
    assert_eq!(nested.inner().factor(), 2);

    let mut scratch = Scratch::default();
    let mut out = [0i64; 4];

    nested
        .nearest(&[5.9, -6.1, 0.1, -0.1], &mut out, &mut scratch)
        .unwrap();
    assert_eq!(out, [6, -6, 0, 0]);

    nested
        .nearest(&[6.0, 6.0, 6.0, 0.0], &mut out, &mut scratch)
        .unwrap();
    assert_eq!(out, [12, 6, 6, 0]);

    let mut rng = Rng(0x1122_3344_5566_7788);
    let mut ref_out = [0i64; 4];
    for _ in 0..500 {
        let x: [f64; 4] = [rng.dyadic(), rng.dyadic(), rng.dyadic(), rng.dyadic()];
        nested.nearest(&x, &mut out, &mut scratch).unwrap();
        assert!(out.iter().all(|&v| v % 6 == 0));
        assert_eq!(out.iter().map(|&v| v / 6).sum::<i64>() % 2, 0);

        let scaled_x = [
            x[0] / 3.0 / 2.0,
            x[1] / 3.0 / 2.0,
            x[2] / 3.0 / 2.0,
            x[3] / 3.0 / 2.0,
        ];
        inner
            .nearest(&scaled_x, &mut ref_out, &mut scratch)
            .unwrap();
        for i in 0..4 {
            assert_eq!(out[i], ref_out[i] * 6);
        }
    }

    let mut residual = [0.0f64; 4];
    mod_lattice(
        &nested,
        &[6.25, -6.5, 0.25, 0.25],
        &mut residual,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(residual, [0.25, -0.5, 0.25, 0.25]);

    mod_lattice_dithered(
        &nested,
        &[5.75, -6.25, 0.5, -0.25],
        &[0.5, -0.25, -0.25, 0.5],
        &mut residual,
        &mut scratch,
    )
    .unwrap();
    // `x + d = [6.25, -6.5, 0.25, 0.25]`, `Q([6.25, -6.5, 0.25, 0.25]) = [6, -6, 0, 0]`.
    assert_eq!(residual, [-0.25, -0.25, 0.5, -0.25]);

    let batch_points: Vec<f64> = (0..64).map(|_| rng.dyadic()).collect();
    let mut batch_out = vec![0i64; 64];
    let mut single_out = vec![0i64; 64];
    nested
        .nearest_batch(&batch_points, &mut batch_out, &mut scratch)
        .unwrap();
    for (src, dst) in batch_points
        .as_chunks::<4>()
        .0
        .iter()
        .zip(single_out.as_chunks_mut::<4>().0.iter_mut())
    {
        nested.nearest(src, dst, &mut scratch).unwrap();
    }
    assert_eq!(batch_out, single_out);
}

#[test]
fn dithered_scaled_e8_matches_explicit_shift() {
    let shaping = Scaled::new(e8_decoder(), 4).unwrap();
    let mut scratch = Scratch::default();
    let mut dithered = [0.0f64; 8];
    let mut shifted_mod = [0.0f64; 8];

    let x = [2.25, -1.75, 0.5, 1.25, -3.5, 4.0, -0.25, 2.75];
    let d = [0.5, 0.25, -0.5, 0.75, 1.5, -1.25, 0.5, -0.75];
    mod_lattice_dithered(&shaping, &x, &d, &mut dithered, &mut scratch).unwrap();
    let x_plus_d: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
    mod_lattice(&shaping, &x_plus_d, &mut shifted_mod, &mut scratch).unwrap();
    for i in 0..8 {
        assert_eq!(dithered[i], shifted_mod[i] - d[i]);
    }

    let mut rng = Rng(0x5566_7788_99AA_BBCC);
    for _ in 0..500 {
        let rx: Vec<f64> = (0..8).map(|_| rng.dyadic()).collect();
        let rd: Vec<f64> = (0..8).map(|_| rng.dyadic()).collect();
        mod_lattice_dithered(&shaping, &rx, &rd, &mut dithered, &mut scratch).unwrap();
        let sum: Vec<f64> = rx.iter().zip(&rd).map(|(a, b)| a + b).collect();
        mod_lattice(&shaping, &sum, &mut shifted_mod, &mut scratch).unwrap();
        for i in 0..8 {
            assert_eq!(dithered[i], shifted_mod[i] - rd[i]);
        }
    }
}

#[test]
fn dithered_scaled_e8_rejects_non_finite_and_mismatched_inputs() {
    let shaping = Scaled::new(e8_decoder(), 4).unwrap();
    let mut scratch = Scratch::default();
    let x = [2.25, -1.75, 0.5, 1.25, -3.5, 4.0, -0.25, 2.75];
    let d = [0.5, 0.25, -0.5, 0.75, 1.5, -1.25, 0.5, -0.75];
    let mut untouched = [42.0f64; 8];

    for bad_dither in [
        [0.0, 0.0, 0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, f64::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0],
    ] {
        assert_eq!(
            mod_lattice_dithered(&shaping, &x, &bad_dither, &mut untouched, &mut scratch),
            Err(DecodeError::NonFinite { index: 3 })
        );
        assert_eq!(untouched, [42.0; 8]);
    }

    assert_eq!(
        mod_lattice_dithered(&shaping, &x, &[0.0; 7], &mut untouched, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 8,
            found: 7,
        })
    );
    assert_eq!(untouched, [42.0; 8]);

    assert_eq!(
        mod_lattice_dithered(&shaping, &x, &[0.0; 9], &mut untouched, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 8,
            found: 9,
        })
    );
    assert_eq!(untouched, [42.0; 8]);

    assert_eq!(
        mod_lattice_dithered(&shaping, &[0.0; 7], &d, &mut untouched, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 8,
            found: 7,
        })
    );
    assert_eq!(untouched, [42.0; 8]);

    let mut short_out = [42.0f64; 7];
    assert_eq!(
        mod_lattice_dithered(&shaping, &x, &d, &mut short_out, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 8,
            found: 7,
        })
    );
    assert_eq!(short_out, [42.0; 7]);

    assert_eq!(
        mod_lattice_dithered(
            &shaping,
            &[0.0, 0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
            &d,
            &mut untouched,
            &mut scratch,
        ),
        Err(DecodeError::NonFinite { index: 2 })
    );
    assert_eq!(untouched, [42.0; 8]);

    assert_eq!(
        mod_lattice_dithered(
            &shaping,
            &[0.0, 0.0, 0.0, 0.0, 0.0, COORD_LIMIT * 2.0, 0.0, 0.0],
            &d,
            &mut untouched,
            &mut scratch,
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 5 })
    );
    assert_eq!(untouched, [42.0; 8]);

    assert_eq!(
        mod_lattice_dithered(
            &shaping,
            &[COORD_LIMIT; 8],
            &[1.0; 8],
            &mut untouched,
            &mut scratch,
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(untouched, [42.0; 8]);
}

#[test]
fn scaled_rejects_non_positive_factors_and_overflow_leaves_out_untouched() {
    assert_eq!(
        Scaled::new(Zn::new(2).unwrap(), 0),
        Err(LatticeError::InvalidScale)
    );
    assert_eq!(
        Scaled::new(Zn::new(2).unwrap(), -3),
        Err(LatticeError::InvalidScale)
    );
    assert_eq!(
        Scaled::new(Dn::new(4).unwrap(), i64::MIN),
        Err(LatticeError::InvalidScale)
    );

    let mut scratch = Scratch::new(2);
    let mut out = [55i64; 2];

    let max_overflow = Scaled::new(
        FixedQuantizer {
            scale: 1,
            coords: [1, i64::MAX],
        },
        2,
    )
    .unwrap();
    assert_eq!(
        max_overflow.nearest(&[1.0, 2.0], &mut out, &mut scratch),
        Err(DecodeError::Range(RangeError::Overflow {
            op: Op::Mul,
            width_bits: 64,
        }))
    );
    assert_eq!(out, [55, 55]);

    let min_overflow = Scaled::new(
        FixedQuantizer {
            scale: 1,
            coords: [i64::MIN, 1],
        },
        2,
    )
    .unwrap();
    assert_eq!(
        min_overflow.nearest(&[1.0, 2.0], &mut out, &mut scratch),
        Err(DecodeError::Range(RangeError::Overflow {
            op: Op::Mul,
            width_bits: 64,
        }))
    );
    assert_eq!(out, [55, 55]);

    let nested_overflow = Scaled::new(
        Scaled::new(
            FixedQuantizer {
                scale: 1,
                coords: [1, i64::MAX / 2],
            },
            2,
        )
        .unwrap(),
        3,
    )
    .unwrap();
    assert_eq!(
        nested_overflow.nearest(&[1.0, 2.0], &mut out, &mut scratch),
        Err(DecodeError::Range(RangeError::Overflow {
            op: Op::Mul,
            width_bits: 64,
        }))
    );
    assert_eq!(out, [55, 55]);
}

#[test]
fn mod_lattice_rejects_custom_quantizer_with_non_positive_scale() {
    let mut scratch = Scratch::new(2);
    let mut out = [99.0f64; 2];

    let zero_scale = FixedQuantizer {
        scale: 0,
        coords: [0, 0],
    };
    assert_eq!(
        mod_lattice(&zero_scale, &[1.0, 2.0], &mut out, &mut scratch),
        Err(DecodeError::InvalidScale { scale: 0 })
    );
    assert_eq!(out, [99.0, 99.0]);

    let neg_scale = FixedQuantizer {
        scale: -3,
        coords: [0, 0],
    };
    assert_eq!(
        mod_lattice(&neg_scale, &[1.0, 2.0], &mut out, &mut scratch),
        Err(DecodeError::InvalidScale { scale: -3 })
    );
    assert_eq!(out, [99.0, 99.0]);

    assert_eq!(
        mod_lattice_dithered(
            &neg_scale,
            &[1.0, 2.0],
            &[0.5, -0.5],
            &mut out,
            &mut scratch
        ),
        Err(DecodeError::InvalidScale { scale: -3 })
    );
    assert_eq!(out, [99.0, 99.0]);
}

// ---------------------------------------------------------------- shaping gain

/// The shaping gain of a lattice's Voronoi region over a cube of equal volume,
/// in decibels, measured directly through `mod_lattice`.
fn shaping_gain_db<Q: Quantizer>(
    coding: &Q,
    basis: &[[f64; 8]; 8],
    factor: i64,
    samples: usize,
    rng: &mut Rng,
) -> (f64, f64) {
    let dim = coding.dim();
    let shaping = Scaled::new(coding, factor).unwrap();
    let mut scratch = Scratch::new(dim);
    let mut residual = vec![0.0f64; dim];

    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for _ in 0..samples {
        // Uniform over the fundamental parallelepiped of factor*Λ, which
        // `mod_lattice` folds onto the Voronoi region.
        let mut raw = vec![0.0f64; dim];
        for row in basis {
            let u = rng.unit() * factor as f64;
            for (dst, &b) in raw.iter_mut().zip(row) {
                *dst += u * b;
            }
        }
        mod_lattice(&shaping, &raw, &mut residual, &mut scratch).unwrap();
        let energy: f64 = residual.iter().map(|v| v * v).sum();
        sum += energy;
        sum_sq += energy * energy;
    }

    let count = samples as f64;
    let mean = sum / count;
    let power = mean / dim as f64;
    let variance = (sum_sq / count - mean * mean).max(0.0);
    let standard_error = (variance / count).sqrt() / dim as f64;

    let cube = (factor * factor) as f64 / 12.0;
    let gain = 10.0 * (cube / power).log10();
    let error = 10.0 / std::f64::consts::LN_10 * standard_error / power;
    (gain, error)
}

#[test]
fn e8_reproduces_its_published_shaping_gain() {
    // THE RELEASE GATE. G(E_8) = 0.0716821 against G(cube) = 1/12 gives
    // 10*log10((1/12)/0.0716821) = 0.6539 dB. The tolerance is five standard
    // errors of the sample, so it cannot be widened to pass.
    let mut rng = Rng(0x0E80_0E80_0E80_0E81);
    let (gain, error) = shaping_gain_db(&e8_decoder(), &e8_generator(), 4, 200_000, &mut rng);
    assert!(
        (gain - 0.6539).abs() <= 5.0 * error,
        "E_8 shaping gain {gain:.4} dB +/- {error:.4}, published 0.6539 dB"
    );
    // Sanity: it must be well under the ultimate 1.5329 dB and well over zero.
    assert!(gain > 0.4 && gain < 1.0);
}
