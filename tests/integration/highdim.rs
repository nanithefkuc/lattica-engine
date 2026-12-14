//! Acceptance checks for the Barnes–Wall and Leech lattice decoders.

#![allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use lattica::basis::ScaledBasis;
use lattica::named::{bw16_scaled, leech24_scaled};
use lattice_engine::{AmbientScratch, BarnesWall16, COORD_LIMIT, DecodeError, Leech24};

const DECODE_BUDGET: u64 = 1 << 24;

fn reconstruct_numerators<const N: usize>(
    scaled: &ScaledBasis<i64>,
    coords: &[i64; N],
) -> [i64; N] {
    let matrix = scaled.numerator().as_matrix();
    let mut out = [0i64; N];
    for (col, slot) in out.iter_mut().enumerate() {
        let mut acc = 0i128;
        for (row, &coeff) in coords.iter().enumerate() {
            acc = acc
                .checked_add(i128::from(coeff) * i128::from(matrix.get(row, col)))
                .unwrap();
        }
        *slot = i64::try_from(acc).unwrap();
    }
    out
}

fn perturbation_of_norm<const N: usize>(weights: &[f64; N], radius: f64) -> [f64; N] {
    let norm_sq: f64 = weights.iter().map(|&val| val * val).sum();
    let scale = radius / norm_sq.sqrt();
    let mut out = [0.0f64; N];
    for (dst, &src) in out.iter_mut().zip(weights) {
        *dst = src * scale;
    }
    out
}

fn ambient_from_real_coeffs<const N: usize>(
    scaled: &ScaledBasis<i64>,
    coeffs: &[f64; N],
) -> [f64; N] {
    let matrix = scaled.numerator().as_matrix();
    let scale = (scaled.denominator_sq() as f64).sqrt();
    let mut ambient = [0.0f64; N];
    for (col, slot) in ambient.iter_mut().enumerate() {
        let sum: f64 = coeffs
            .iter()
            .enumerate()
            .map(|(row, &val)| val * (matrix.get(row, col) as f64))
            .sum();
        *slot = sum / scale;
    }
    ambient
}

#[test]
fn coefficient_decoders_are_exact_inside_the_packing_radius() {
    let barnes_wall = BarnesWall16::new().unwrap();
    let mut bw_target = [0.0; 16];
    let mut bw_want = [0i64; 16];
    for (idx, (want, target)) in bw_want.iter_mut().zip(&mut bw_target).enumerate() {
        *want = i64::try_from(idx % 3).unwrap() - 1;
        *target = *want as f64 + (idx as f64 - 7.5) / 512.0;
    }
    let mut bw_got = [0i64; 16];
    barnes_wall
        .nearest_coefficients(
            &bw_target,
            &mut bw_got,
            DECODE_BUDGET,
            &mut AmbientScratch::new(),
        )
        .unwrap();
    assert_eq!(bw_got, bw_want);

    let leech = Leech24::new().unwrap();
    let mut leech_target = [0.0; 24];
    let mut leech_want = [0i64; 24];
    for (idx, (want, target)) in leech_want.iter_mut().zip(&mut leech_target).enumerate() {
        *want = i64::try_from(idx % 3).unwrap() - 1;
        *target = *want as f64 + (idx as f64 - 11.5) / 1024.0;
    }
    let mut leech_got = [0i64; 24];
    leech
        .nearest_coefficients(
            &leech_target,
            &mut leech_got,
            DECODE_BUDGET,
            &mut AmbientScratch::new(),
        )
        .unwrap();
    assert_eq!(leech_got, leech_want);
}

#[test]
fn ambient_decoders_reconstruct_exact_numerators_inside_packing_radius() {
    let barnes_wall = BarnesWall16::new().unwrap();
    assert_eq!(barnes_wall.coordinate_denominator_sq(), 4);
    let bw_scaled = bw16_scaled::<i64>().unwrap();
    let bw_map = bw_scaled.numerator().coordinate_map().unwrap();

    let mut bw_scratch = AmbientScratch::new();
    let mut bw_out = [7i64; 16];
    barnes_wall
        .nearest(&[0.01; 16], &mut bw_out, DECODE_BUDGET, &mut bw_scratch)
        .unwrap();
    assert_eq!(bw_out, [0; 16]);

    let bw_weights = [
        1.0, -2.0, 0.5, -1.5, 2.0, -0.5, 1.5, -1.0, 0.25, -0.75, 1.25, -1.75, 0.5, -1.0, 1.5, -0.5,
    ];
    let bw_delta = perturbation_of_norm(&bw_weights, 0.95);
    for coords in [
        [1, -1, 0, 2, -1, 1, 0, 0, -1, 1, 0, -1, 2, 0, 1, -1],
        [0, 1, -1, 1, -1, 0, 2, -1, 0, 1, -1, 0, 1, -1, 1, 0],
    ] {
        let want_num = reconstruct_numerators(&bw_scaled, &coords);
        assert_eq!(
            bw_map.coordinates(&want_num).unwrap(),
            Some(coords.to_vec())
        );

        let mut received = [0.0f64; 16];
        for ((dst, &num), &delta) in received.iter_mut().zip(&want_num).zip(&bw_delta) {
            *dst = (num as f64) / 2.0 + delta;
        }
        barnes_wall
            .nearest(&received, &mut bw_out, DECODE_BUDGET, &mut bw_scratch)
            .unwrap();
        assert_eq!(bw_out, want_num);
        assert_eq!(bw_map.coordinates(&bw_out).unwrap(), Some(coords.to_vec()));
    }

    let leech = Leech24::new().unwrap();
    assert_eq!(leech.coordinate_denominator_sq(), 8);
    let leech_scaled = leech24_scaled::<i64>().unwrap();
    let leech_map = leech_scaled.numerator().coordinate_map().unwrap();

    let mut leech_scratch = AmbientScratch::new();
    let mut leech_out = [7i64; 24];
    leech
        .nearest(
            &[0.01; 24],
            &mut leech_out,
            DECODE_BUDGET,
            &mut leech_scratch,
        )
        .unwrap();
    assert_eq!(leech_out, [0; 24]);

    let leech_weights = [
        1.0, -1.5, 0.5, -0.5, 2.0, -1.0, 0.75, -1.25, 1.5, -0.25, 0.5, -1.0, 1.25, -0.75, 0.5,
        -1.5, 1.0, -0.5, 0.25, -1.25, 1.5, -0.75, 0.5, -1.0,
    ];
    let leech_delta = perturbation_of_norm(&leech_weights, 0.95);
    let leech_scale = 8.0_f64.sqrt();
    for coords in [
        [
            1, 0, -1, 1, 0, -1, 0, 1, -1, 0, 1, 0, -1, 1, 0, -1, 0, 1, 0, -1, 1, 0, -1, 1,
        ],
        [
            0, 1, 0, -1, 2, 0, -1, 1, 0, -1, 1, 0, 0, 1, -1, 0, 1, -1, 0, 0, 1, 0, -1, -1,
        ],
    ] {
        let want_num = reconstruct_numerators(&leech_scaled, &coords);
        assert_eq!(
            leech_map.coordinates(&want_num).unwrap(),
            Some(coords.to_vec())
        );

        let mut received = [0.0f64; 24];
        for ((dst, &num), &delta) in received.iter_mut().zip(&want_num).zip(&leech_delta) {
            *dst = (num as f64) / leech_scale + delta;
        }
        leech
            .nearest(&received, &mut leech_out, DECODE_BUDGET, &mut leech_scratch)
            .unwrap();
        assert_eq!(leech_out, want_num);
        assert_eq!(
            leech_map.coordinates(&leech_out).unwrap(),
            Some(coords.to_vec())
        );
    }
}

#[test]
fn nearest_and_nearest_coefficients_agree_for_same_lattice_point() {
    let barnes_wall = BarnesWall16::new().unwrap();
    let bw_scaled = bw16_scaled::<i64>().unwrap();
    let bw_map = bw_scaled.numerator().coordinate_map().unwrap();
    let mut scratch = AmbientScratch::new();

    let bw_coords = [1, -1, 2, 0, -1, 1, 0, -2, 1, 0, -1, 1, 0, 1, -1, 2];
    let mut bw_target = [0.0f64; 16];
    for (idx, (dst, &coord)) in bw_target.iter_mut().zip(&bw_coords).enumerate() {
        *dst = coord as f64 + (f64::from(u32::try_from(idx % 5).unwrap()) - 2.0) / 512.0;
    }
    let bw_ambient = ambient_from_real_coeffs(&bw_scaled, &bw_target);

    let mut bw_got_coords = [0i64; 16];
    let mut bw_got_num = [0i64; 16];
    barnes_wall
        .nearest_coefficients(&bw_target, &mut bw_got_coords, DECODE_BUDGET, &mut scratch)
        .unwrap();
    barnes_wall
        .nearest(&bw_ambient, &mut bw_got_num, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(bw_got_coords, bw_coords);
    assert_eq!(
        bw_got_num,
        reconstruct_numerators(&bw_scaled, &bw_got_coords)
    );
    assert_eq!(
        bw_map.coordinates(&bw_got_num).unwrap(),
        Some(bw_got_coords.to_vec())
    );

    let leech = Leech24::new().unwrap();
    let leech_scaled = leech24_scaled::<i64>().unwrap();
    let leech_map = leech_scaled.numerator().coordinate_map().unwrap();

    let leech_coords = [
        -1, 1, 0, 2, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, -1, 1, 0, -1, 1, 0, -1,
    ];
    let mut leech_target = [0.0f64; 24];
    for (idx, (dst, &coord)) in leech_target.iter_mut().zip(&leech_coords).enumerate() {
        *dst = coord as f64 + (f64::from(u32::try_from(idx % 5).unwrap()) - 2.0) / 512.0;
    }
    let leech_ambient = ambient_from_real_coeffs(&leech_scaled, &leech_target);

    let mut leech_got_coords = [0i64; 24];
    let mut leech_got_num = [0i64; 24];
    leech
        .nearest_coefficients(
            &leech_target,
            &mut leech_got_coords,
            DECODE_BUDGET,
            &mut scratch,
        )
        .unwrap();
    leech
        .nearest(
            &leech_ambient,
            &mut leech_got_num,
            DECODE_BUDGET,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(leech_got_coords, leech_coords);
    assert_eq!(
        leech_got_num,
        reconstruct_numerators(&leech_scaled, &leech_got_coords)
    );
    assert_eq!(
        leech_map.coordinates(&leech_got_num).unwrap(),
        Some(leech_got_coords.to_vec())
    );
}

#[test]
fn barnes_wall_errors_leave_output_untouched() {
    let barnes_wall = BarnesWall16::new().unwrap();
    let mut scratch = AmbientScratch::new();
    let mut bw_out = [77i64; 16];

    assert!(matches!(
        barnes_wall.nearest(&[0.01; 16], &mut bw_out, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert!(matches!(
        barnes_wall.nearest_coefficients(&[0.01; 16], &mut bw_out, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert_eq!(
        barnes_wall.nearest(&[f64::NAN; 16], &mut bw_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::NonFinite { index: 0 })
    );
    let mut inf_bw = [0.0f64; 16];
    inf_bw[15] = f64::INFINITY;
    assert_eq!(
        barnes_wall.nearest_coefficients(&inf_bw, &mut bw_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::NonFinite { index: 15 })
    );
    assert_eq!(
        barnes_wall.nearest(
            &[COORD_LIMIT * 2.0; 16],
            &mut bw_out,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(
        barnes_wall.nearest_coefficients(
            &[COORD_LIMIT * 2.0; 16],
            &mut bw_out,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    // `ambient = [COORD_LIMIT, 0, ...]` passes ambient validation, then overflows
    // `COORD_LIMIT` when `dual` doubles coordinate 0 (`c_0 = 2 * ambient_0`).
    let mut boundary_ambient = [0.0f64; 16];
    boundary_ambient[0] = COORD_LIMIT;
    assert_eq!(
        barnes_wall.nearest(&boundary_ambient, &mut bw_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(
        barnes_wall.nearest(&[0.0; 15], &mut bw_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 16,
            found: 15,
        })
    );
    let mut short_bw_out = [77i64; 15];
    assert_eq!(
        barnes_wall.nearest(&[0.0; 16], &mut short_bw_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 16,
            found: 15,
        })
    );
    assert_eq!(bw_out, [77; 16]);
    assert_eq!(short_bw_out, [77; 15]);
}

#[test]
fn leech_errors_leave_output_untouched() {
    let leech = Leech24::new().unwrap();
    let mut scratch = AmbientScratch::new();
    let mut leech_out = [88i64; 24];

    assert!(matches!(
        leech.nearest(&[0.01; 24], &mut leech_out, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert!(matches!(
        leech.nearest_coefficients(&[0.01; 24], &mut leech_out, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert_eq!(
        leech.nearest(
            &[f64::NEG_INFINITY; 24],
            &mut leech_out,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert_eq!(
        leech.nearest_coefficients(&[f64::NAN; 24], &mut leech_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert_eq!(
        leech.nearest(
            &[COORD_LIMIT * 2.0; 24],
            &mut leech_out,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(
        leech.nearest_coefficients(
            &[-(COORD_LIMIT + 1.0); 24],
            &mut leech_out,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(
        leech.nearest(&[0.0; 23], &mut leech_out, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 24,
            found: 23,
        })
    );
    let mut short_leech_out = [88i64; 23];
    assert_eq!(
        leech.nearest(
            &[0.0; 24],
            &mut short_leech_out,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::LengthMismatch {
            expected: 24,
            found: 23,
        })
    );
    assert_eq!(leech_out, [88; 24]);
    assert_eq!(short_leech_out, [88; 23]);
}

#[test]
fn ambient_scratch_reuses_cleanly_across_successes_and_failures() {
    let barnes_wall = BarnesWall16::new().unwrap();
    let leech = Leech24::new().unwrap();
    let bw_scaled = bw16_scaled::<i64>().unwrap();
    let leech_scaled = leech24_scaled::<i64>().unwrap();

    let bw_coords = [1, 0, -1, 1, 0, 0, -1, 1, 1, 0, 0, -1, 1, -1, 0, 1];
    let bw_want = reconstruct_numerators(&bw_scaled, &bw_coords);
    let mut bw_ambient = [0.0f64; 16];
    for (dst, &num) in bw_ambient.iter_mut().zip(&bw_want) {
        *dst = (num as f64) / 2.0 + 0.05;
    }

    let leech_coords = [
        1, -1, 0, 1, 0, -1, 1, 0, 0, 1, -1, 0, 1, 0, -1, 1, 0, -1, 0, 1, -1, 0, 1, 0,
    ];
    let leech_want = reconstruct_numerators(&leech_scaled, &leech_coords);
    let leech_scale = 8.0_f64.sqrt();
    let mut leech_ambient = [0.0f64; 24];
    for (dst, &num) in leech_ambient.iter_mut().zip(&leech_want) {
        *dst = (num as f64) / leech_scale - 0.04;
    }

    let mut scratch = AmbientScratch::new();
    let mut bw_out = [0i64; 16];
    let mut leech_out = [0i64; 24];

    // 1. Success at dim 16 -> failure -> success at dim 16.
    barnes_wall
        .nearest(&bw_ambient, &mut bw_out, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(bw_out, bw_want);

    let _ = barnes_wall.nearest(&bw_ambient, &mut bw_out, 1, &mut scratch);
    let _ = barnes_wall.nearest(&[f64::NAN; 16], &mut bw_out, DECODE_BUDGET, &mut scratch);
    bw_out.fill(0);
    barnes_wall
        .nearest(&bw_ambient, &mut bw_out, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(bw_out, bw_want);

    // 2. Grow scratch to dim 24 -> failure -> success at dim 24.
    leech
        .nearest(&leech_ambient, &mut leech_out, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(leech_out, leech_want);

    let _ = leech.nearest(&leech_ambient, &mut leech_out, 1, &mut scratch);
    let _ = leech.nearest(
        &[COORD_LIMIT * 2.0; 24],
        &mut leech_out,
        DECODE_BUDGET,
        &mut scratch,
    );
    leech_out.fill(0);
    leech
        .nearest(&leech_ambient, &mut leech_out, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(leech_out, leech_want);

    // 3. Reuse the 24-dim scratch back on dim 16 (`nearest` and `nearest_coefficients`).
    bw_out.fill(0);
    barnes_wall
        .nearest(&bw_ambient, &mut bw_out, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(bw_out, bw_want);

    let mut bw_coeff_target = [0.0f64; 16];
    for (dst, &coord) in bw_coeff_target.iter_mut().zip(&bw_coords) {
        *dst = coord as f64 + 0.02;
    }
    let mut bw_coeff_out = [0i64; 16];
    barnes_wall
        .nearest_coefficients(
            &bw_coeff_target,
            &mut bw_coeff_out,
            DECODE_BUDGET,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(bw_coeff_out, bw_coords);
}
