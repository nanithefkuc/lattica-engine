//! Independent acceptance checks for budgeted real-target enumeration.

#![allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use lattica::Basis;
use lattica::basis::{Gram, unimodular_inverse};
use lattica::named::{d_n, d_n_basis, e6, e7, e8_generator_bridge, e8_scaled, zn};
use lattica::reduce::Delta;
use lattica_engine::closed::{Dn, e8 as e8_quantizer};
use lattica_engine::{
    COORD_LIMIT, DecodeError, EnumerationScratch, Enumerator, PreparedEnumerationScratch,
    PreparedEnumerator, Quantizer, Scratch,
};

const DECODE_BUDGET: u64 = 1 << 20;

fn for_each_box(
    dimension: usize,
    low: i64,
    high: i64,
    point: &mut [i64],
    depth: usize,
    visit: &mut impl FnMut(&[i64]),
) {
    if depth == dimension {
        visit(point);
        return;
    }
    for value in low..=high {
        point[depth] = value;
        for_each_box(dimension, low, high, point, depth + 1, visit);
    }
}

/// Exact integer quadratic form `(t_num - denom * point) G (t_num - denom * point)ᵀ`,
/// scaled by `denom²`.
fn scaled_distance_sq(gram: &Gram<i64>, target_num: &[i64], denom: i128, point: &[i64]) -> i128 {
    let dim = gram.dim();
    assert_eq!(target_num.len(), dim);
    assert_eq!(point.len(), dim);
    let diff: Vec<i128> = target_num
        .iter()
        .zip(point)
        .map(|(&num, &coord)| i128::from(num) - denom * i128::from(coord))
        .collect();
    let mut total = 0i128;
    for (row, &d_row) in diff.iter().enumerate() {
        if d_row == 0 {
            continue;
        }
        let mut inner = 0i128;
        for (col, &d_col) in diff.iter().enumerate() {
            if d_col != 0 {
                inner += i128::from(gram.entry(row, col)) * d_col;
            }
        }
        total += d_row * inner;
    }
    total
}

fn coupled_padded_gram(dim: usize) -> Gram<i64> {
    assert!(dim >= 23);
    let mut data = vec![0i64; dim * dim];
    for idx in 0..23 {
        data[idx * dim + idx] = 4;
        if idx + 1 < 23 {
            data[idx * dim + idx + 1] = 1;
            data[(idx + 1) * dim + idx] = 1;
        }
    }
    data[22] = 1;
    data[22 * dim] = 1;
    for idx in 23..dim {
        data[idx * dim + idx] = 100;
    }
    Gram::from_rows(dim, &data).unwrap()
}

#[test]
fn nearest_agrees_with_brute_force_through_dimension_six() {
    const DENOM: i64 = 16;
    for dim in 1..=6 {
        let mut basis_data = vec![0i64; dim * dim];
        for row in 0..dim {
            basis_data[row * dim + row] = 1;
            if row > 0 {
                basis_data[row * dim + row - 1] = if row % 2 == 0 { -1 } else { 1 };
            }
        }
        let gram = Basis::from_rows(dim, dim, &basis_data)
            .unwrap()
            .gram()
            .unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();

        let target_num: Vec<i64> = (0..dim)
            .map(|idx| 2 * i64::try_from(idx).unwrap() - i64::try_from(dim).unwrap())
            .collect();
        let target: Vec<f64> = target_num
            .iter()
            .map(|&num| (num as f64) / (DENOM as f64))
            .collect();

        let mut brute = vec![0i64; dim];
        let mut candidate = vec![0i64; dim];
        let mut brute_distance = i128::MAX;
        for_each_box(dim, -3, 3, &mut candidate, 0, &mut |point| {
            let dist = scaled_distance_sq(&gram, &target_num, i128::from(DENOM), point);
            if dist < brute_distance || (dist == brute_distance && point < brute.as_slice()) {
                brute_distance = dist;
                brute.copy_from_slice(point);
            }
        });

        let mut got = vec![i64::MAX; dim];
        let mut scratch = EnumerationScratch::new();
        enumerator
            .nearest(&target, &mut got, 100.0, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert_eq!(got, brute, "dimension {dim}");
        assert_eq!(
            scaled_distance_sq(&gram, &target_num, i128::from(DENOM), &got),
            brute_distance
        );

        let mut ml_got = vec![i64::MAX; dim];
        enumerator
            .nearest_ml(&target, &mut ml_got, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert_eq!(ml_got, brute, "nearest_ml dimension {dim}");
    }
}

#[test]
fn list_mode_matches_brute_force_and_pins_order() {
    const DENOM: i64 = 8;
    const TARGET_NUM: [i64; 2] = [2, -3];
    let gram = zn::<i64>(2).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let target = [
        (TARGET_NUM[0] as f64) / (DENOM as f64),
        (TARGET_NUM[1] as f64) / (DENOM as f64),
    ];
    let radius_sq = 2.0;
    let radius_scaled = 2 * i128::from(DENOM) * i128::from(DENOM);

    let mut scratch = EnumerationScratch::new();
    let got = enumerator
        .list(&target, radius_sq, DECODE_BUDGET, &mut scratch)
        .unwrap();

    let mut want = Vec::new();
    let mut point = [0i64; 2];
    for_each_box(2, -2, 2, &mut point, 0, &mut |candidate| {
        let dist = scaled_distance_sq(&gram, &TARGET_NUM, i128::from(DENOM), candidate);
        if dist <= radius_scaled {
            want.push((dist, candidate.to_vec()));
        }
    });
    want.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));

    assert_eq!(got.len(), want.len());
    for (actual, (dist_scaled, expected_point)) in got.iter().zip(want) {
        assert_eq!(actual.point(), expected_point);
        assert_eq!(actual.distance_sq(), (dist_scaled as f64) / 64.0);
    }
}

#[test]
fn f1_regression_preserves_large_coordinate_center() {
    let mut data = vec![0i64; 24 * 24];
    for idx in 0..24 {
        data[idx * 24 + idx] = 1;
    }
    data[0] = 1;
    data[1] = 4;
    data[24] = 4;
    data[24 + 1] = 17;
    let gram = Gram::from_rows(24, &data).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();

    let mut target = [0.0f64; 24];
    target[0] = 1.0;
    target[1] = COORD_LIMIT;

    let mut expected = [0i64; 24];
    expected[0] = 1;
    expected[1] = COORD_LIMIT as i64;

    let mut scratch = EnumerationScratch::new();
    let mut out = [9i64; 24];
    enumerator
        .nearest(&target, &mut out, 0.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(out, expected);

    let points = enumerator
        .list(&target, 0.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].point(), &expected);
    assert_eq!(points[0].distance_sq(), 0.0);

    let mut ml_out = [9i64; 24];
    enumerator
        .nearest_ml(&target, &mut ml_out, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(ml_out, expected);
}

#[test]
fn f2_regression_keeps_exact_boundary_points_in_list_and_nearest() {
    let gram = Gram::<i64>::from_rows(2, &[3, 1, 1, 2]).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let mut scratch = EnumerationScratch::new();

    let list = enumerator
        .list(&[0.0, 0.0], 2.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(list.len(), 3);
    assert_eq!(list[0].point(), &[0, 0]);
    assert_eq!(list[0].distance_sq(), 0.0);
    assert_eq!(list[1].point(), &[0, -1]);
    assert_eq!(list[1].distance_sq(), 2.0);
    assert_eq!(list[2].point(), &[0, 1]);
    assert_eq!(list[2].distance_sq(), 2.0);

    let mut out = [99i64; 2];
    enumerator
        .nearest(&[0.0, 0.0], &mut out, 2.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(out, [0, 0]);

    for (target, radius_sq, want) in [
        ([0.0, -0.5], 0.5, [0, -1]),
        ([0.0, -0.6], 2.0, [0, -1]),
        ([0.0, 0.6], 2.0, [0, 1]),
        ([0.0, -1.0], 2.0, [0, -1]),
        ([0.0, 1.0], 2.0, [0, 1]),
    ] {
        enumerator
            .nearest(&target, &mut out, radius_sq, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert_eq!(out, want, "target={target:?}, radius_sq={radius_sq}");
    }

    // Exercise the same exact-boundary pruning edge on the iterative `dim = 24` path.
    let mut data24 = vec![0i64; 24 * 24];
    for idx in 0..24 {
        data24[idx * 24 + idx] = 4;
    }
    data24[0] = 3;
    data24[1] = 1;
    data24[24] = 1;
    data24[25] = 2;
    let gram24 = Gram::from_rows(24, &data24).unwrap();
    let enum24 = Enumerator::new(&gram24).unwrap();
    let list24 = enum24
        .list(&[0.0; 24], 2.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(list24.len(), 3);
    assert_eq!(list24[1].point()[..2], [0, -1]);
    assert_eq!(list24[2].point()[..2], [0, 1]);
}

#[test]
fn recursive_and_iterative_search_agree_across_threshold() {
    let mut base_target = [0.0f64; 23];
    base_target[0] = 0.375;
    base_target[1] = -0.5;
    base_target[2] = 0.25;
    base_target[11] = -0.375;
    base_target[21] = 0.5;
    base_target[22] = -0.25;

    let mut ref_nearest = [0i64; 23];
    let mut ref_ml = [0i64; 23];
    let mut ref_list: Vec<(Vec<i64>, f64)> = Vec::new();
    let mut scratch = EnumerationScratch::new();

    for dim in [23usize, 24, 25] {
        let gram = coupled_padded_gram(dim);
        let enumerator = Enumerator::new(&gram).unwrap();
        let mut target = vec![0.0f64; dim];
        target[..23].copy_from_slice(&base_target);

        let mut got_nearest = vec![i64::MAX; dim];
        enumerator
            .nearest(&target, &mut got_nearest, 5.0, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert!(got_nearest[23..].iter().all(|&coord| coord == 0));

        let mut got_ml = vec![i64::MAX; dim];
        enumerator
            .nearest_ml(&target, &mut got_ml, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert!(got_ml[23..].iter().all(|&coord| coord == 0));

        let got_list = enumerator
            .list(&target, 5.0, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert_ne!(got_list.len(), 0);
        assert!(
            got_list
                .iter()
                .all(|pt| pt.point()[23..].iter().all(|&coord| coord == 0))
        );

        if dim == 23 {
            ref_nearest.copy_from_slice(&got_nearest);
            ref_ml.copy_from_slice(&got_ml);
            ref_list = got_list
                .iter()
                .map(|pt| (pt.point().to_vec(), pt.distance_sq()))
                .collect();
        } else {
            assert_eq!(&got_nearest[..23], &ref_nearest, "nearest dim {dim}");
            assert_eq!(&got_ml[..23], &ref_ml, "nearest_ml dim {dim}");
            assert_eq!(got_list.len(), ref_list.len(), "list len dim {dim}");
            for (actual, (expected_prefix, expected_dist)) in got_list.iter().zip(&ref_list) {
                assert_eq!(&actual.point()[..23], expected_prefix.as_slice());
                assert!((actual.distance_sq() - expected_dist).abs() < 1e-12);
            }
        }
    }

    // Tie-ordering equivalence on `Z^dim` at `dim = 23, 24, 25`.
    for dim in [23usize, 24, 25] {
        let gram = zn::<i64>(dim).unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();
        let mut target = vec![0.0f64; dim];
        target[0] = 0.5;
        target[1] = -0.5;
        target[2] = 0.5;

        let mut out = vec![99i64; dim];
        enumerator
            .nearest(&target, &mut out, 1.0, DECODE_BUDGET, &mut scratch)
            .unwrap();
        let mut want = vec![0i64; dim];
        want[1] = -1;
        assert_eq!(out, want, "tie nearest dim {dim}");

        let list = enumerator
            .list(&target, 0.75, DECODE_BUDGET, &mut scratch)
            .unwrap();
        assert_eq!(list.len(), 8);
        assert_eq!(list[0].point(), want.as_slice());
    }
}

#[test]
fn prepared_enumerator_handles_both_transform_determinant_signs() {
    const DENOM: i64 = 8;

    let cases = [
        (Gram::<i64>::from_rows(2, &[109, 33, 33, 10]).unwrap(), 1i64),
        (Gram::<i64>::from_rows(2, &[10, 3, 3, 1]).unwrap(), -1i64),
    ];

    for (gram, expected_det) in cases {
        let direct = Enumerator::new(&gram).unwrap();
        let prepared = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
        assert_eq!(prepared.transform().det().unwrap(), expected_det);

        let mut d_scratch = EnumerationScratch::new();
        let mut p_scratch = PreparedEnumerationScratch::new();

        for target_num in [[10i64, -3], [-7, 5], [1, 2], [-11, -5]] {
            let target = [
                (target_num[0] as f64) / (DENOM as f64),
                (target_num[1] as f64) / (DENOM as f64),
            ];
            let mut direct_out = [0i64; 2];
            let mut prepared_out = [0i64; 2];
            direct
                .nearest_ml(&target, &mut direct_out, DECODE_BUDGET, &mut d_scratch)
                .unwrap();
            prepared
                .nearest_ml(&target, &mut prepared_out, DECODE_BUDGET, &mut p_scratch)
                .unwrap();

            let d_exact = scaled_distance_sq(&gram, &target_num, i128::from(DENOM), &direct_out);
            let p_exact = scaled_distance_sq(&gram, &target_num, i128::from(DENOM), &prepared_out);
            assert_eq!(p_exact, d_exact, "det={expected_det}, target={target:?}");
        }
    }

    // Also verify a coupled 4D skewed basis.
    let basis = Basis::from_rows(
        4,
        4,
        &[
            7i64, 2, 0, 0, //
            5, 3, 1, 0, //
            4, -2, 5, 1, //
            9, 1, -3, 4,
        ],
    )
    .unwrap();
    let gram4 = basis.gram().unwrap();
    let direct4 = Enumerator::new(&gram4).unwrap();
    let prepared4 = PreparedEnumerator::new(&gram4, Delta::STRONG).unwrap();
    assert_eq!(prepared4.transform().det().unwrap().abs(), 1);
    let target4 = [1.25, -0.375, 2.125, -1.75];
    let mut direct_out4 = [0i64; 4];
    let mut prepared_out4 = [0i64; 4];
    direct4
        .nearest_ml(
            &target4,
            &mut direct_out4,
            DECODE_BUDGET,
            &mut EnumerationScratch::new(),
        )
        .unwrap();
    prepared4
        .nearest_ml(
            &target4,
            &mut prepared_out4,
            DECODE_BUDGET,
            &mut PreparedEnumerationScratch::new(),
        )
        .unwrap();
    assert_eq!(prepared_out4, direct_out4);
}

#[test]
fn e6_and_e7_enumeration_matches_root_shells_and_packing_radius() {
    let mut scratch = EnumerationScratch::new();
    let mut p_scratch = PreparedEnumerationScratch::new();

    // `E_6`: 72 roots of norm^2 = 2, plus the origin.
    let g6 = e6::<i64>().unwrap();
    let e6_enum = Enumerator::new(&g6).unwrap();
    let e6_prep = PreparedEnumerator::new(&g6, Delta::STRONG).unwrap();
    let shell6 = e6_enum
        .list(&[0.0; 6], 2.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(shell6.len(), 73);
    assert_eq!(shell6[0].point(), &[0; 6]);
    for pt in &shell6[1..] {
        assert_eq!(g6.norm_sq_wide(pt.point()).unwrap(), 2);
    }

    let want6 = [1i64, -1, 0, 2, -1, 0];
    let perturb6 = [0.04f64, -0.03, 0.02, -0.02, 0.03, -0.02];
    let target6: Vec<f64> = want6
        .iter()
        .zip(perturb6)
        .map(|(&coord, delta)| coord as f64 + delta)
        .collect();
    let mut out6 = [0i64; 6];
    e6_enum
        .nearest(&target6, &mut out6, 0.5, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(out6, want6);
    e6_prep
        .nearest_ml(&target6, &mut out6, DECODE_BUDGET, &mut p_scratch)
        .unwrap();
    assert_eq!(out6, want6);

    // `E_7`: 126 roots of norm^2 = 2, plus the origin.
    let g7 = e7::<i64>().unwrap();
    let e7_enum = Enumerator::new(&g7).unwrap();
    let e7_prep = PreparedEnumerator::new(&g7, Delta::STRONG).unwrap();
    let shell7 = e7_enum
        .list(&[0.0; 7], 2.0, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(shell7.len(), 127);
    assert_eq!(shell7[0].point(), &[0; 7]);
    for pt in &shell7[1..] {
        assert_eq!(g7.norm_sq_wide(pt.point()).unwrap(), 2);
    }

    let want7 = [-1i64, 1, 0, -1, 2, -1, 1];
    let perturb7 = [-0.03f64, 0.02, -0.02, 0.03, -0.02, 0.02, -0.03];
    let target7: Vec<f64> = want7
        .iter()
        .zip(perturb7)
        .map(|(&coord, delta)| coord as f64 + delta)
        .collect();
    let mut out7 = [0i64; 7];
    e7_enum
        .nearest(&target7, &mut out7, 0.5, DECODE_BUDGET, &mut scratch)
        .unwrap();
    assert_eq!(out7, want7);
    e7_prep
        .nearest_ml(&target7, &mut out7, DECODE_BUDGET, &mut p_scratch)
        .unwrap();
    assert_eq!(out7, want7);
}

#[test]
fn enumeration_agrees_with_closed_dn_decoder() {
    for dim in 3..=6 {
        let gram = d_n::<i64>(dim).unwrap();
        let basis = d_n_basis::<i64>(dim).unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();
        let quantizer = Dn::new(dim).unwrap();
        let target: Vec<f64> = (0..dim)
            .map(|idx| f64::from(u32::try_from(idx).unwrap()) * 0.271 - 0.613)
            .collect();
        let mut ambient = vec![0.0; dim];
        for (row, &coefficient) in target.iter().enumerate() {
            for (col, slot) in ambient.iter_mut().enumerate() {
                *slot += coefficient * (basis.as_matrix().get(row, col) as f64);
            }
        }

        let mut closed = vec![0i64; dim];
        quantizer
            .nearest(&ambient, &mut closed, &mut Scratch::new(dim))
            .unwrap();
        let mut coordinates = vec![0i64; dim];
        enumerator
            .nearest(
                &target,
                &mut coordinates,
                100.0,
                DECODE_BUDGET,
                &mut EnumerationScratch::new(),
            )
            .unwrap();
        let mut enumerated_ambient = vec![0i64; dim];
        for (row, &coefficient) in coordinates.iter().enumerate() {
            for (col, slot) in enumerated_ambient.iter_mut().enumerate() {
                *slot += coefficient * basis.as_matrix().get(row, col);
            }
        }
        assert_eq!(enumerated_ambient, closed, "D_{dim}");
    }
}

#[test]
fn enumeration_agrees_with_closed_e8_decoder() {
    let scaled = e8_scaled::<i64>().unwrap();
    let gram = scaled.gram().unwrap();
    let numerators = scaled.numerator().as_matrix();
    let bridge = e8_generator_bridge::<i64>().unwrap();
    let inv_bridge = unimodular_inverse(&bridge).unwrap();

    // Exact legacy Gram matrix `U⁻¹ G_bourbaki U⁻ᵀ`, derived without float rounding.
    let legacy_gram = Gram::new(
        inv_bridge
            .mul(gram.as_matrix())
            .unwrap()
            .mul(&inv_bridge.transpose().unwrap())
            .unwrap(),
    )
    .unwrap();
    let legacy_numerators = inv_bridge.mul(numerators).unwrap();

    let bourbaki_enum = Enumerator::new(&gram).unwrap();
    let legacy_enum = Enumerator::new(&legacy_gram).unwrap();
    let mut e8_scratch = Scratch::new(8);
    let mut enum_scratch = EnumerationScratch::new();

    let targets = [
        // Integer (`D_8`) coset.
        [-0.61, -0.39, -0.17, 0.05, 0.27, 0.49, 0.71, 0.93],
        // Shifted (`D_8 + ½·1`) coset.
        [0.07, 0.91, -0.08, 0.03, -0.05, 0.04, -0.06, 0.09],
    ];

    for target in targets {
        let mut ambient = [0.0; 8];
        for (row, &coeff) in target.iter().enumerate() {
            for (col, slot) in ambient.iter_mut().enumerate() {
                *slot += coeff * (numerators.get(row, col) as f64) / 2.0;
            }
        }

        let mut closed = [0i64; 8];
        e8_quantizer()
            .nearest(&ambient, &mut closed, &mut e8_scratch)
            .unwrap();

        let mut bourbaki_coords = [0i64; 8];
        bourbaki_enum
            .nearest(
                &target,
                &mut bourbaki_coords,
                100.0,
                DECODE_BUDGET,
                &mut enum_scratch,
            )
            .unwrap();

        let mut doubled_bourbaki = [0i64; 8];
        for (row, &coeff) in bourbaki_coords.iter().enumerate() {
            for (col, slot) in doubled_bourbaki.iter_mut().enumerate() {
                *slot += coeff * numerators.get(row, col);
            }
        }
        assert_eq!(doubled_bourbaki, closed);

        let mut legacy_target = [0.0; 8];
        for (col, slot) in legacy_target.iter_mut().enumerate() {
            *slot = target
                .iter()
                .enumerate()
                .map(|(row, &val)| val * (bridge.get(row, col) as f64))
                .sum();
        }
        let mut legacy_coords = [0i64; 8];
        legacy_enum
            .nearest(
                &legacy_target,
                &mut legacy_coords,
                100.0,
                DECODE_BUDGET,
                &mut enum_scratch,
            )
            .unwrap();

        let mut mapped_legacy = [0i64; 8];
        for (col, slot) in mapped_legacy.iter_mut().enumerate() {
            *slot = bourbaki_coords
                .iter()
                .enumerate()
                .map(|(row, &val)| val * bridge.get(row, col))
                .sum();
        }
        assert_eq!(legacy_coords, mapped_legacy);

        let mut doubled_legacy = [0i64; 8];
        for (row, &coeff) in legacy_coords.iter().enumerate() {
            for (col, slot) in doubled_legacy.iter_mut().enumerate() {
                *slot += coeff * legacy_numerators.get(row, col);
            }
        }
        assert_eq!(doubled_legacy, closed);
    }
}

#[test]
fn budget_exhaustion_before_and_after_provisional_candidate_leaves_output_untouched() {
    let mut scratch = EnumerationScratch::new();

    // Before any candidate on recursive path (`dim = 6`).
    let gram6 = zn::<i64>(6).unwrap();
    let enum6 = Enumerator::new(&gram6).unwrap();
    let mut out6 = [77i64; 6];
    assert_eq!(
        enum6.nearest(&[0.1; 6], &mut out6, 100.0, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted {
            nodes: 1,
            radius_sq: 100.0,
        })
    );
    assert_eq!(out6, [77; 6]);
    assert_eq!(
        enum6.list(&[0.1; 6], 100.0, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted {
            nodes: 1,
            radius_sq: 100.0,
        })
    );

    // After finding a provisional candidate on recursive path (`dim = 3`):
    // `[0, 0, 0]` shrinks `radius_sq` from `10.0` to `0.5^2 + 2 * 0.25^2 = 0.375`,
    // and `[1, 0, 0]` stays inside `0.375`, hitting the budget cap at `nodes = 3`.
    let gram3 = zn::<i64>(3).unwrap();
    let enum3 = Enumerator::new(&gram3).unwrap();
    let mut out3 = [77i64; 3];
    assert_eq!(
        enum3.nearest(&[0.5, 0.25, 0.25], &mut out3, 10.0, 3, &mut scratch),
        Err(DecodeError::BudgetExhausted {
            nodes: 3,
            radius_sq: 0.375,
        })
    );
    assert_eq!(out3, [77; 3]);

    // After finding a provisional candidate on iterative path (`dim = 24`):
    // `[0; 24]` shrinks `radius_sq` from `10.0` to `0.5^2 + 23 * 0.25^2 = 1.6875`,
    // and `[1, 0, ..., 0]` stays inside `1.6875`, hitting the budget cap at `nodes = 24`.
    let gram24 = zn::<i64>(24).unwrap();
    let enum24 = Enumerator::new(&gram24).unwrap();
    let mut out24 = [77i64; 24];
    let mut target24 = [0.25; 24];
    target24[0] = 0.5;
    assert_eq!(
        enum24.nearest(&target24, &mut out24, 10.0, 24, &mut scratch),
        Err(DecodeError::BudgetExhausted {
            nodes: 24,
            radius_sq: 1.6875,
        })
    );
    assert_eq!(out24, [77; 24]);

    // `nearest_ml` and `PreparedEnumerator::nearest_ml` also preserve `out`.
    assert!(matches!(
        enum24.nearest_ml(&[0.25; 24], &mut out24, 1, &mut scratch),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert_eq!(out24, [77; 24]);

    let prepared = PreparedEnumerator::new(&gram6, Delta::STRONG).unwrap();
    let mut p_scratch = PreparedEnumerationScratch::new();
    assert!(matches!(
        prepared.nearest_ml(&[0.1; 6], &mut out6, 1, &mut p_scratch),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert_eq!(out6, [77; 6]);
}

#[test]
fn outside_radius_versus_empty_list() {
    let mut scratch = EnumerationScratch::new();

    // `OutsideRadius` vs empty `list` on recursive (`dim = 3`) and iterative (`dim = 24`).
    let gram3 = zn::<i64>(3).unwrap();
    let enum3 = Enumerator::new(&gram3).unwrap();
    let mut out3 = [55i64; 3];
    assert_eq!(
        enum3.nearest(&[0.4; 3], &mut out3, 0.25, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::OutsideRadius { radius_sq: 0.25 })
    );
    assert_eq!(out3, [55; 3]);
    assert_eq!(
        enum3
            .list(&[0.4; 3], 0.25, DECODE_BUDGET, &mut scratch)
            .unwrap()
            .len(),
        0
    );

    let gram24 = zn::<i64>(24).unwrap();
    let enum24 = Enumerator::new(&gram24).unwrap();
    let mut out24 = [55i64; 24];
    assert_eq!(
        enum24.nearest(&[0.4; 24], &mut out24, 1.0, DECODE_BUDGET, &mut scratch),
        Err(DecodeError::OutsideRadius { radius_sq: 1.0 })
    );
    assert_eq!(out24, [55; 24]);
    assert_eq!(
        enum24
            .list(&[0.4; 24], 1.0, DECODE_BUDGET, &mut scratch)
            .unwrap()
            .len(),
        0
    );
}

#[test]
fn validation_rejects_invalid_radius_nonfinite_and_out_of_range() {
    let mut scratch = EnumerationScratch::new();
    let gram2 = zn::<i64>(2).unwrap();
    let enum2 = Enumerator::new(&gram2).unwrap();
    let mut out2 = [99i64; 2];
    for bad_radius in [-0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = enum2
            .nearest(&[0.0, 0.0], &mut out2, bad_radius, 100, &mut scratch)
            .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidRadius { .. }));
        assert!(matches!(
            enum2.list(&[0.0, 0.0], bad_radius, 100, &mut scratch),
            Err(DecodeError::InvalidRadius { .. })
        ));
    }

    assert_eq!(
        enum2.nearest(&[0.0, f64::NAN], &mut out2, 1.0, 100, &mut scratch),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(
        enum2.list(&[f64::INFINITY, 0.0], 1.0, 100, &mut scratch),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert_eq!(
        enum2.nearest_ml(&[0.0, f64::NEG_INFINITY], &mut out2, 100, &mut scratch),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(
        enum2.nearest(&[0.0, COORD_LIMIT * 2.0], &mut out2, 1.0, 100, &mut scratch),
        Err(DecodeError::CoordinateOutOfRange { index: 1 })
    );
    assert_eq!(
        enum2.list(&[-(COORD_LIMIT + 1.0), 0.0], 1.0, 100, &mut scratch),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(
        enum2.nearest(&[0.0], &mut out2, 1.0, 100, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    let mut short_out = [99i64; 1];
    assert_eq!(
        enum2.nearest(&[0.0, 0.0], &mut short_out, 1.0, 100, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 2,
            found: 1,
        })
    );
    assert_eq!(out2, [99, 99]);
    assert_eq!(short_out, [99]);

    // Derived center out of range in `Enumerator` and transformed target out of
    // range in `PreparedEnumerator`.
    let skewed = Gram::<i64>::from_rows(2, &[1, 1000, 1000, 1_000_001]).unwrap();
    let skewed_enum = Enumerator::new(&skewed).unwrap();
    assert_eq!(
        skewed_enum.nearest(
            &[COORD_LIMIT - 100.0, 0.25],
            &mut out2,
            100.0,
            1000,
            &mut scratch
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(out2, [99, 99]);

    let prepared = PreparedEnumerator::new(&skewed, Delta::STRONG).unwrap();
    let mut p_scratch = PreparedEnumerationScratch::new();
    assert_eq!(
        prepared.nearest_ml(&[0.0, COORD_LIMIT / 100.0], &mut out2, 1000, &mut p_scratch),
        Err(DecodeError::CoordinateOutOfRange { index: 0 })
    );
    assert_eq!(
        prepared.nearest_ml(&[f64::NAN, 0.0], &mut out2, 1000, &mut p_scratch),
        Err(DecodeError::NonFinite { index: 0 })
    );
    assert_eq!(out2, [99, 99]);
}

#[cfg(feature = "internals")]
#[test]
fn seeded_nearest_accepts_valid_seeds_and_proves_optimum() {
    use lattica_engine::internals::enumerate::nearest_seeded;

    let gram = zn::<i64>(3).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let mut scratch = EnumerationScratch::new();
    let mut out = [91i64; 3];

    // Exact boundary seed succeeds (dyadic coordinates keep distance exact and unique).
    nearest_seeded(
        &enumerator,
        &[0.25, -0.25, 0.25],
        &mut out,
        &[0, 0, 0],
        0.1875,
        DECODE_BUDGET,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(out, [0, 0, 0]);

    // A suboptimal valid seed shrinks the search ball and proves the true optimum.
    nearest_seeded(
        &enumerator,
        &[0.75, 0.0, 0.0],
        &mut out,
        &[0, 0, 0],
        0.5625,
        DECODE_BUDGET,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(out, [1, 0, 0]);

    // Iterative `dim = 24` seeded path.
    let gram24 = zn::<i64>(24).unwrap();
    let enum24 = Enumerator::new(&gram24).unwrap();
    let mut target24 = [0.0f64; 24];
    target24[0] = 0.75;
    let mut out24 = [0i64; 24];
    nearest_seeded(
        &enum24,
        &target24,
        &mut out24,
        &[0; 24],
        0.5625,
        DECODE_BUDGET,
        &mut scratch,
    )
    .unwrap();
    let mut want24 = [0i64; 24];
    want24[0] = 1;
    assert_eq!(out24, want24);
}

#[cfg(feature = "internals")]
#[test]
fn seeded_nearest_rejects_invalid_seeds_and_budgets() {
    use lattica_engine::internals::enumerate::nearest_seeded;

    let gram = zn::<i64>(3).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let mut scratch = EnumerationScratch::new();
    let mut out = [91i64; 3];
    let target = [0.2, -0.3, 0.1];

    assert_eq!(
        nearest_seeded(
            &enumerator,
            &target,
            &mut out,
            &[0, 0, 0],
            0.0,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::InvalidRadius { radius_sq: 0.0 })
    );
    assert_eq!(
        nearest_seeded(
            &enumerator,
            &target,
            &mut out,
            &[1, 1, 1],
            1.0,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::InvalidRadius { radius_sq: 1.0 })
    );
    assert_eq!(
        nearest_seeded(
            &enumerator,
            &target,
            &mut out,
            &[0, 0, 0],
            -1.0,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::InvalidRadius { radius_sq: -1.0 })
    );
    assert_eq!(
        nearest_seeded(
            &enumerator,
            &target,
            &mut out,
            &[0, 0],
            1.0,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::LengthMismatch {
            expected: 3,
            found: 2,
        })
    );
    assert_eq!(
        nearest_seeded(
            &enumerator,
            &[0.2, f64::NAN, 0.1],
            &mut out,
            &[0, 0, 0],
            1.0,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(
        nearest_seeded(
            &enumerator,
            &[0.2, COORD_LIMIT * 2.0, 0.1],
            &mut out,
            &[0, 0, 0],
            1.0,
            DECODE_BUDGET,
            &mut scratch
        ),
        Err(DecodeError::CoordinateOutOfRange { index: 1 })
    );
    assert!(matches!(
        nearest_seeded(
            &enumerator,
            &target,
            &mut out,
            &[0, 0, 0],
            1.0,
            1,
            &mut scratch
        ),
        Err(DecodeError::BudgetExhausted { nodes: 1, .. })
    ));
    assert_eq!(out, [91; 3]);
}
