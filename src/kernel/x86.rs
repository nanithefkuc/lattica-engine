//! x86-64 batch-decode kernels for layouts owned by `lattica-engine`.
//!
//! All kernels use safe `archmage` capability tokens (`#[attune]`) under
//! `simdispatch` selection, with zero `unsafe`, zero FMA, zero reassociation,
//! and zero transcendentals (`K1`, `K4`). Outputs are bit-identical to the
//! scalar reference across all validated inputs, tie rules, and
//! `±COORD_LIMIT` boundaries.

use archmage::prelude::*;

use crate::{COORD_LIMIT, round_away};

/// Upper magnitude bound for the branchless AVX2 IEEE-754 magic-number
/// `f64 -> i64` conversion (`2^51 - 2`), leaving room for `±0.5` shift and
/// `±1` rounding adjustments without changing the exponent of `MAGIC_F64`.
const FAST_LIMIT: f64 = 2_251_799_813_685_246.0;
const MAGIC_F64: f64 = 6_755_399_441_055_744.0; // 2^52 + 2^51
const MAGIC_I64: i64 = 0x4338_0000_0000_0000;
#[cfg(feature = "simd512")]
const COORD_LIMIT_I64: i64 = 4_503_599_627_370_496;
const ABS_MASK_F64: f64 = f64::from_bits(0x7FFF_FFFF_FFFF_FFFF);
const MAX_STACK_DIM: usize = 32;

/// Returns `true` iff every coordinate is finite and within `[-COORD_LIMIT, COORD_LIMIT]`.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn all_valid_avx2(_token: X64V3Token, points: &[f64]) -> bool {
    let abs_mask = _mm256_set1_pd(ABS_MASK_F64);
    let limit = _mm256_set1_pd(COORD_LIMIT);
    let mut ok = _mm256_cmp_pd(limit, limit, _CMP_EQ_OQ);

    let tile_end = points.len() / 4 * 4;
    for chunk in points[..tile_end].as_chunks::<4>().0 {
        let v = _mm256_loadu_pd(chunk);
        let abs_v = _mm256_and_pd(v, abs_mask);
        // `_CMP_LE_OQ` returns false for NaN and ±inf as well as |v| > COORD_LIMIT.
        ok = _mm256_and_pd(ok, _mm256_cmp_pd(abs_v, limit, _CMP_LE_OQ));
    }
    if _mm256_movemask_pd(ok) != 0b1111 {
        return false;
    }
    points[tile_end..]
        .iter()
        .all(|&v| v.is_finite() && v.abs() <= COORD_LIMIT)
}

/// Rounds one flat plane of validated coordinates, ties away from zero.
///
/// Uses the IEEE-754 magic-number conversion on the fast path
/// (`|v| <= 2^51 - 2`), avoiding stack round-trips for normal inputs, and
/// falls back to scalar `round_away` per tile if any lane exceeds `FAST_LIMIT`.
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
#[attune(wrap, import_intrinsics)]
pub fn round_plane_avx2(_token: X64V3Token, x: &[f64], out: &mut [i64]) {
    let half = _mm256_set1_pd(0.5);
    let minus_half = _mm256_set1_pd(-0.5);
    let one = _mm256_set1_pd(1.0);
    let minus_one = _mm256_set1_pd(-1.0);
    let abs_mask = _mm256_set1_pd(ABS_MASK_F64);
    let fast_limit = _mm256_set1_pd(FAST_LIMIT);
    let magic = _mm256_set1_pd(MAGIC_F64);
    let magic_i = _mm256_set1_epi64x(MAGIC_I64);

    let tile_end = x.len() / 4 * 4;
    for (values, destination) in x[..tile_end]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<4>().0.iter_mut())
    {
        let v = _mm256_loadu_pd(values);
        let in_fast = _mm256_cmp_pd(_mm256_and_pd(v, abs_mask), fast_limit, _CMP_LE_OQ);
        if _mm256_movemask_pd(in_fast) == 0b1111 {
            let truncated = _mm256_round_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            let fraction = _mm256_sub_pd(v, truncated);
            let up = _mm256_cmp_pd(fraction, half, _CMP_GE_OQ);
            let down = _mm256_cmp_pd(fraction, minus_half, _CMP_LE_OQ);
            let adjusted = _mm256_add_pd(
                _mm256_add_pd(truncated, _mm256_and_pd(up, one)),
                _mm256_and_pd(down, minus_one),
            );
            let biased = _mm256_castpd_si256(_mm256_add_pd(adjusted, magic));
            let ints = _mm256_sub_epi64(biased, magic_i);
            _mm256_storeu_si256(destination, ints);
        } else {
            for (dst, &value) in destination.iter_mut().zip(values.iter()) {
                *dst = round_away(value);
            }
        }
    }
    for (dst, &value) in out[tile_end..].iter_mut().zip(x[tile_end..].iter()) {
        *dst = round_away(value);
    }
}

#[allow(clippy::used_underscore_binding)]
#[attune(v3, import_intrinsics)]
fn hmax_f64_avx2(_token: X64V3Token, v: __m256d) -> __m256d {
    let shuf = _mm256_permute_pd(v, 0b0101);
    let m1 = _mm256_max_pd(v, shuf);
    let hi = _mm256_permute2f128_pd(m1, m1, 0x11);
    let lo = _mm256_permute2f128_pd(m1, m1, 0x00);
    _mm256_max_pd(lo, hi)
}

#[allow(clippy::used_underscore_binding)]
#[attune(v3, import_intrinsics)]
fn transpose_4x4_pd(
    _token: X64V3Token,
    r0: __m256d,
    r1: __m256d,
    r2: __m256d,
    r3: __m256d,
) -> [__m256d; 4] {
    let t0 = _mm256_unpacklo_pd(r0, r1);
    let t1 = _mm256_unpackhi_pd(r0, r1);
    let t2 = _mm256_unpacklo_pd(r2, r3);
    let t3 = _mm256_unpackhi_pd(r2, r3);
    [
        _mm256_permute2f128_pd(t0, t2, 0x20),
        _mm256_permute2f128_pd(t1, t3, 0x20),
        _mm256_permute2f128_pd(t0, t2, 0x31),
        _mm256_permute2f128_pd(t1, t3, 0x31),
    ]
}

#[allow(clippy::used_underscore_binding)]
#[attune(v3, import_intrinsics)]
fn transpose_4x4_epi64(
    _token: X64V3Token,
    r0: __m256i,
    r1: __m256i,
    r2: __m256i,
    r3: __m256i,
) -> [__m256i; 4] {
    let t0 = _mm256_unpacklo_epi64(r0, r1);
    let t1 = _mm256_unpackhi_epi64(r0, r1);
    let t2 = _mm256_unpacklo_epi64(r2, r3);
    let t3 = _mm256_unpackhi_epi64(r2, r3);
    [
        _mm256_permute2x128_si256(t0, t2, 0x20),
        _mm256_permute2x128_si256(t1, t3, 0x20),
        _mm256_permute2x128_si256(t0, t2, 0x31),
        _mm256_permute2x128_si256(t1, t3, 0x31),
    ]
}

/// Branchless AVX2 batch decoder for `D_n` (`dim >= 2`).
///
/// Parity XOR and `max(|delta|)` are associative/commutative, so vectors with
/// `4 <= dim <= 32` run contiguously in YMM registers with zero transpose and
/// zero branch misprediction on the 50/50 parity check.
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
#[attune(wrap, import_intrinsics)]
pub fn dn_batch_avx2(_token: X64V3Token, dim: usize, points: &[f64], out: &mut [i64]) {
    if !(4..=MAX_STACK_DIM).contains(&dim) {
        round_plane_avx2(_token, points, out);
        super::fixup_all_dn(dim, points, out);
        return;
    }

    let half = _mm256_set1_pd(0.5);
    let minus_half = _mm256_set1_pd(-0.5);
    let one = _mm256_set1_pd(1.0);
    let minus_one = _mm256_set1_pd(-1.0);
    let zero = _mm256_setzero_pd();
    let abs_mask = _mm256_set1_pd(ABS_MASK_F64);
    let fast_limit = _mm256_set1_pd(FAST_LIMIT);
    let magic = _mm256_set1_pd(MAGIC_F64);
    let magic_i = _mm256_set1_epi64x(MAGIC_I64);

    let full_chunks = dim / 4;
    let simd_end = full_chunks * 4;
    let mut dists = [zero; MAX_STACK_DIM / 4];

    for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut all_fast = _mm256_cmp_pd(zero, zero, _CMP_EQ_OQ);
        for chunk_idx in 0..full_chunks {
            let chunk: &[f64; 4] = x[chunk_idx * 4..][..4].try_into().unwrap();
            let v = _mm256_loadu_pd(chunk);
            all_fast = _mm256_and_pd(
                all_fast,
                _mm256_cmp_pd(_mm256_and_pd(v, abs_mask), fast_limit, _CMP_LE_OQ),
            );
        }
        if _mm256_movemask_pd(all_fast) != 0b1111 {
            for (dst, &v) in o.iter_mut().zip(x) {
                *dst = round_away(v);
            }
            crate::closed::fixup_dn_with_offset(x, o, 0.0);
            continue;
        }

        let mut parity_vec = _mm256_setzero_si256();
        let mut max_vec = _mm256_set1_pd(-1.0);
        let mut neg_bits = 0u32;

        for chunk_idx in 0..full_chunks {
            let chunk: &[f64; 4] = x[chunk_idx * 4..][..4].try_into().unwrap();
            let dst_chunk: &mut [i64; 4] = (&mut o[chunk_idx * 4..][..4]).try_into().unwrap();
            let v = _mm256_loadu_pd(chunk);
            let truncated = _mm256_round_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            let fraction = _mm256_sub_pd(v, truncated);
            let up = _mm256_cmp_pd(fraction, half, _CMP_GE_OQ);
            let down = _mm256_cmp_pd(fraction, minus_half, _CMP_LE_OQ);
            let res_f = _mm256_add_pd(
                _mm256_add_pd(truncated, _mm256_and_pd(up, one)),
                _mm256_and_pd(down, minus_one),
            );
            let ints = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(res_f, magic)), magic_i);
            _mm256_storeu_si256(dst_chunk, ints);
            parity_vec = _mm256_xor_si256(parity_vec, ints);

            let delta = _mm256_sub_pd(v, res_f);
            let dist = _mm256_and_pd(delta, abs_mask);
            dists[chunk_idx] = dist;
            max_vec = _mm256_max_pd(max_vec, dist);
            let lt_zero = _mm256_movemask_pd(_mm256_cmp_pd(delta, zero, _CMP_LT_OQ)) as u32;
            neg_bits |= lt_zero << (chunk_idx * 4);
        }

        let parity_sign =
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_slli_epi64(parity_vec, 63)));
        let mut odd = i64::from(parity_sign.count_ones() & 1);
        let max_bcast = hmax_f64_avx2(_token, max_vec);
        let mut max_scalar = _mm256_cvtsd_f64(max_bcast);

        let mut tail_worst_idx = 0usize;
        let mut tail_worst_neg = 0i64;
        let mut tail_won = false;
        for i in simd_end..dim {
            let xi = x[i];
            let vi = round_away(xi);
            o[i] = vi;
            odd ^= vi & 1;
            let delta = xi - vi as f64;
            let dist = if delta < 0.0 { -delta } else { delta };
            if dist > max_scalar {
                max_scalar = dist;
                tail_worst_idx = i;
                tail_worst_neg = i64::from(delta < 0.0);
                tail_won = true;
            }
        }

        let (worst_idx, adj) = if tail_won {
            (tail_worst_idx, 1 - 2 * tail_worst_neg)
        } else {
            let mut tie_bits = 0u32;
            for (chunk_idx, &d) in dists[..full_chunks].iter().enumerate() {
                let eq = _mm256_movemask_pd(_mm256_cmp_pd(d, max_bcast, _CMP_EQ_OQ)) as u32;
                tie_bits |= eq << (chunk_idx * 4);
            }
            let idx = tie_bits.trailing_zeros() as usize;
            let neg = i64::from((neg_bits >> idx) & 1);
            (idx, 1 - 2 * neg)
        };
        o[worst_idx] += odd * adj;
    }
}

/// Evaluates one cross-vector `D_n^+` tile of `4` vectors in AVX2 registers
/// (exact ascending coordinate order, zero horizontal reductions).
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
#[attune(v3, import_intrinsics)]
fn dnplus_tile_avx2(
    _token: X64V3Token,
    dim: usize,
    r: &[__m256d],
    bi: &mut [__m256i],
    ai: &mut [__m256i],
) -> bool {
    let half = _mm256_set1_pd(0.5);
    let minus_half = _mm256_set1_pd(-0.5);
    let one_f = _mm256_set1_pd(1.0);
    let minus_one_f = _mm256_set1_pd(-1.0);
    let zero_f = _mm256_setzero_pd();
    let abs_mask = _mm256_set1_pd(ABS_MASK_F64);
    let fast_limit = _mm256_set1_pd(FAST_LIMIT);
    let magic = _mm256_set1_pd(MAGIC_F64);
    let magic_i = _mm256_set1_epi64x(MAGIC_I64);
    let one_i = _mm256_set1_epi64x(1);
    let neg_one_i = _mm256_set1_epi64x(-1);

    let mut all_fast = _mm256_cmp_pd(zero_f, zero_f, _CMP_EQ_OQ);
    for &v in &r[..dim] {
        all_fast = _mm256_and_pd(
            all_fast,
            _mm256_cmp_pd(_mm256_and_pd(v, abs_mask), fast_limit, _CMP_LE_OQ),
        );
    }
    if _mm256_movemask_pd(all_fast) != 0b1111 {
        return false;
    }

    let mut parity_b = _mm256_setzero_si256();
    let mut worst_dist_b = _mm256_set1_pd(-1.0);
    let mut worst_idx_b = _mm256_setzero_si256();
    let mut worst_adj_b = one_i;

    let mut parity_a = _mm256_setzero_si256();
    let mut worst_dist_a = _mm256_set1_pd(-1.0);
    let mut worst_idx_a = _mm256_setzero_si256();
    let mut worst_adj_a = one_i;

    for i in 0..dim {
        let v = r[i];
        let cur_idx = _mm256_set1_epi64x(i64::try_from(i).unwrap());

        // Plain D_n coset: round_away(v).
        let bt = _mm256_round_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        let bfrac = _mm256_sub_pd(v, bt);
        let bup = _mm256_cmp_pd(bfrac, half, _CMP_GE_OQ);
        let bdown = _mm256_cmp_pd(bfrac, minus_half, _CMP_LE_OQ);
        let bf = _mm256_add_pd(
            _mm256_add_pd(bt, _mm256_and_pd(bup, one_f)),
            _mm256_and_pd(bdown, minus_one_f),
        );
        let bv = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(bf, magic)), magic_i);
        bi[i] = bv;
        parity_b = _mm256_xor_si256(parity_b, bv);

        let bdelta = _mm256_sub_pd(v, bf);
        let bdist = _mm256_and_pd(bdelta, abs_mask);
        let bbetter = _mm256_cmp_pd(bdist, worst_dist_b, _CMP_GT_OQ);
        worst_dist_b = _mm256_blendv_pd(worst_dist_b, bdist, bbetter);
        let bbetter_i = _mm256_castpd_si256(bbetter);
        worst_idx_b = _mm256_blendv_epi8(worst_idx_b, cur_idx, bbetter_i);
        let bge = _mm256_castpd_si256(_mm256_cmp_pd(bdelta, zero_f, _CMP_GE_OQ));
        let badj = _mm256_blendv_epi8(neg_one_i, one_i, bge);
        worst_adj_b = _mm256_blendv_epi8(worst_adj_b, badj, bbetter_i);

        // Shifted D_n + 0.5 coset: round_away(v - 0.5).
        let vs = _mm256_sub_pd(v, half);
        let at = _mm256_round_pd(vs, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        let afrac = _mm256_sub_pd(vs, at);
        let aup = _mm256_cmp_pd(afrac, half, _CMP_GE_OQ);
        let adown = _mm256_cmp_pd(afrac, minus_half, _CMP_LE_OQ);
        let af = _mm256_add_pd(
            _mm256_add_pd(at, _mm256_and_pd(aup, one_f)),
            _mm256_and_pd(adown, minus_one_f),
        );
        let av = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(af, magic)), magic_i);
        ai[i] = av;
        parity_a = _mm256_xor_si256(parity_a, av);

        // Exact scalar order: (v - af) - 0.5.
        let adelta = _mm256_sub_pd(_mm256_sub_pd(v, af), half);
        let adist = _mm256_and_pd(adelta, abs_mask);
        let abetter = _mm256_cmp_pd(adist, worst_dist_a, _CMP_GT_OQ);
        worst_dist_a = _mm256_blendv_pd(worst_dist_a, adist, abetter);
        let abetter_i = _mm256_castpd_si256(abetter);
        worst_idx_a = _mm256_blendv_epi8(worst_idx_a, cur_idx, abetter_i);
        let age = _mm256_castpd_si256(_mm256_cmp_pd(adelta, zero_f, _CMP_GE_OQ));
        let aadj = _mm256_blendv_epi8(neg_one_i, one_i, age);
        worst_adj_a = _mm256_blendv_epi8(worst_adj_a, aadj, abetter_i);
    }

    let odd_b = _mm256_cmpeq_epi64(_mm256_and_si256(parity_b, one_i), one_i);
    let odd_a = _mm256_cmpeq_epi64(_mm256_and_si256(parity_a, one_i), one_i);
    let flip_delta_b = _mm256_and_si256(odd_b, worst_adj_b);
    let flip_delta_a = _mm256_and_si256(odd_a, worst_adj_a);

    let mut plain_sq = zero_f;
    let mut shifted_sq = zero_f;

    for i in 0..dim {
        let v = r[i];
        let cur_idx = _mm256_set1_epi64x(i64::try_from(i).unwrap());

        let is_b = _mm256_cmpeq_epi64(worst_idx_b, cur_idx);
        let add_bi = _mm256_and_si256(is_b, flip_delta_b);
        let bv_new = _mm256_add_epi64(bi[i], add_bi);
        bi[i] = bv_new;
        // Exact integer->f64 conversion: |bv_new| <= 2^51, so magic trick is exact.
        let bf_new = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_add_epi64(bv_new, magic_i)),
            magic,
        );
        let db = _mm256_sub_pd(v, bf_new);
        plain_sq = _mm256_add_pd(plain_sq, _mm256_mul_pd(db, db));

        let is_a = _mm256_cmpeq_epi64(worst_idx_a, cur_idx);
        let add_ai = _mm256_and_si256(is_a, flip_delta_a);
        let av_new = _mm256_add_epi64(ai[i], add_ai);
        ai[i] = av_new;
        let af_new = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_add_epi64(av_new, magic_i)),
            magic,
        );
        let da = _mm256_sub_pd(_mm256_sub_pd(v, af_new), half);
        shifted_sq = _mm256_add_pd(shifted_sq, _mm256_mul_pd(da, da));
    }

    // Strict `<` prefers the D_n coset on a tie.
    let use_shifted = _mm256_castpd_si256(_mm256_cmp_pd(shifted_sq, plain_sq, _CMP_LT_OQ));
    for i in 0..dim {
        let b_scaled = _mm256_slli_epi64(bi[i], 1);
        let a_scaled = _mm256_or_si256(_mm256_slli_epi64(ai[i], 1), one_i);
        bi[i] = _mm256_blendv_epi8(b_scaled, a_scaled, use_shifted);
    }
    true
}

/// Cross-vector AVX2 batch decoder for `E_8` (`D_8^+`), processing 4 vectors in lockstep.
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
#[attune(wrap, import_intrinsics)]
pub fn e8_batch_avx2(_token: X64V3Token, points: &[f64], out: &mut [i64]) {
    const DIM: usize = 8;
    let vectors = points.len() / DIM;
    let vec_end = vectors / 4 * 4;
    let mut r = [_mm256_setzero_pd(); DIM];
    let mut bi = [_mm256_setzero_si256(); DIM];
    let mut ai = [_mm256_setzero_si256(); DIM];

    for base_vec in (0..vec_end).step_by(4) {
        let pbase = base_vec * DIM;
        let t_lo = transpose_4x4_pd(
            _token,
            _mm256_loadu_pd(points[pbase..][..4].try_into().unwrap()),
            _mm256_loadu_pd(points[pbase + 8..][..4].try_into().unwrap()),
            _mm256_loadu_pd(points[pbase + 16..][..4].try_into().unwrap()),
            _mm256_loadu_pd(points[pbase + 24..][..4].try_into().unwrap()),
        );
        let t_hi = transpose_4x4_pd(
            _token,
            _mm256_loadu_pd(points[pbase + 4..][..4].try_into().unwrap()),
            _mm256_loadu_pd(points[pbase + 12..][..4].try_into().unwrap()),
            _mm256_loadu_pd(points[pbase + 20..][..4].try_into().unwrap()),
            _mm256_loadu_pd(points[pbase + 28..][..4].try_into().unwrap()),
        );
        r[0] = t_lo[0];
        r[1] = t_lo[1];
        r[2] = t_lo[2];
        r[3] = t_lo[3];
        r[4] = t_hi[0];
        r[5] = t_hi[1];
        r[6] = t_hi[2];
        r[7] = t_hi[3];

        if dnplus_tile_avx2(_token, DIM, &r, &mut bi, &mut ai) {
            let o_lo = transpose_4x4_epi64(_token, bi[0], bi[1], bi[2], bi[3]);
            let o_hi = transpose_4x4_epi64(_token, bi[4], bi[5], bi[6], bi[7]);
            for v in 0..4 {
                let obase = (base_vec + v) * DIM;
                _mm256_storeu_si256::<[i64; 4]>(
                    (&mut out[obase..][..4]).try_into().unwrap(),
                    o_lo[v],
                );
                _mm256_storeu_si256::<[i64; 4]>(
                    (&mut out[obase + 4..][..4]).try_into().unwrap(),
                    o_hi[v],
                );
            }
        } else {
            super::decode_dnplus_scalar_slice(
                DIM,
                &points[pbase..pbase + 4 * DIM],
                &mut out[pbase..pbase + 4 * DIM],
            );
        }
    }
    if vec_end < vectors {
        let pbase = vec_end * DIM;
        super::decode_dnplus_scalar_slice(DIM, &points[pbase..], &mut out[pbase..]);
    }
}

/// Cross-vector AVX2 batch decoder for `D_n^+` (even `dim >= 2`).
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
#[attune(wrap, import_intrinsics)]
pub fn dnplus_batch_avx2(_token: X64V3Token, dim: usize, points: &[f64], out: &mut [i64]) {
    if dim == 8 {
        e8_batch_avx2(_token, points, out);
        return;
    }
    if dim > MAX_STACK_DIM {
        super::decode_dnplus_scalar_slice(dim, points, out);
        return;
    }

    let vectors = points.len() / dim;
    let vec_end = vectors / 4 * 4;
    let mut r = [_mm256_setzero_pd(); MAX_STACK_DIM];
    let mut bi = [_mm256_setzero_si256(); MAX_STACK_DIM];
    let mut ai = [_mm256_setzero_si256(); MAX_STACK_DIM];

    let mult4 = dim.is_multiple_of(4);
    for base_vec in (0..vec_end).step_by(4) {
        let pbase = base_vec * dim;
        if mult4 {
            for c in (0..dim).step_by(4) {
                let t = transpose_4x4_pd(
                    _token,
                    _mm256_loadu_pd(points[pbase + c..][..4].try_into().unwrap()),
                    _mm256_loadu_pd(points[pbase + dim + c..][..4].try_into().unwrap()),
                    _mm256_loadu_pd(points[pbase + 2 * dim + c..][..4].try_into().unwrap()),
                    _mm256_loadu_pd(points[pbase + 3 * dim + c..][..4].try_into().unwrap()),
                );
                r[c] = t[0];
                r[c + 1] = t[1];
                r[c + 2] = t[2];
                r[c + 3] = t[3];
            }
        } else {
            for c in 0..dim {
                r[c] = _mm256_set_pd(
                    points[pbase + 3 * dim + c],
                    points[pbase + 2 * dim + c],
                    points[pbase + dim + c],
                    points[pbase + c],
                );
            }
        }

        if dnplus_tile_avx2(_token, dim, &r, &mut bi, &mut ai) {
            if mult4 {
                for c in (0..dim).step_by(4) {
                    let o = transpose_4x4_epi64(_token, bi[c], bi[c + 1], bi[c + 2], bi[c + 3]);
                    for (v, reg) in o.iter().enumerate() {
                        let obase = (base_vec + v) * dim + c;
                        _mm256_storeu_si256::<[i64; 4]>(
                            (&mut out[obase..][..4]).try_into().unwrap(),
                            *reg,
                        );
                    }
                }
            } else {
                let mut lane = [0i64; 4];
                for c in 0..dim {
                    _mm256_storeu_si256(&mut lane, bi[c]);
                    for v in 0..4 {
                        out[(base_vec + v) * dim + c] = lane[v];
                    }
                }
            }
        } else {
            super::decode_dnplus_scalar_slice(
                dim,
                &points[pbase..pbase + 4 * dim],
                &mut out[pbase..pbase + 4 * dim],
            );
        }
    }
    if vec_end < vectors {
        let pbase = vec_end * dim;
        super::decode_dnplus_scalar_slice(dim, &points[pbase..], &mut out[pbase..]);
    }
}

/// Multiplies a flat `f64` plane by an exact power-of-two reciprocal (`1.0 / factor`).
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn mul_plane_avx2(_token: X64V3Token, x: &[f64], factor_recip: f64, out: &mut [f64]) {
    let s = _mm256_set1_pd(factor_recip);
    let tile_end = x.len() / 4 * 4;
    for (src, dst) in x[..tile_end]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<4>().0.iter_mut())
    {
        _mm256_storeu_pd(dst, _mm256_mul_pd(_mm256_loadu_pd(src), s));
    }
    for (dst, &v) in out[tile_end..].iter_mut().zip(&x[tile_end..]) {
        *dst = v * factor_recip;
    }
}

/// Divides a flat `f64` plane by a positive integer factor (IEEE-754 exact rounding).
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn div_plane_avx2(_token: X64V3Token, x: &[f64], factor: f64, out: &mut [f64]) {
    let s = _mm256_set1_pd(factor);
    let tile_end = x.len() / 4 * 4;
    for (src, dst) in x[..tile_end]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<4>().0.iter_mut())
    {
        _mm256_storeu_pd(dst, _mm256_div_pd(_mm256_loadu_pd(src), s));
    }
    for (dst, &v) in out[tile_end..].iter_mut().zip(&x[tile_end..]) {
        *dst = v / factor;
    }
}

/// Checks `min_safe <= v <= max_safe` for all `i64` entries in AVX2 lanes.
#[allow(clippy::used_underscore_binding)]
#[attune(v3, import_intrinsics)]
fn all_in_range_i64_avx2(_token: X64V3Token, src: &[i64], min_safe: i64, max_safe: i64) -> bool {
    let lo = _mm256_set1_epi64x(min_safe);
    let hi = _mm256_set1_epi64x(max_safe);
    let mut bad = _mm256_setzero_si256();
    let tile_end = src.len() / 4 * 4;
    for chunk in src[..tile_end].as_chunks::<4>().0 {
        let v = _mm256_loadu_si256(chunk);
        bad = _mm256_or_si256(bad, _mm256_cmpgt_epi64(v, hi));
        bad = _mm256_or_si256(bad, _mm256_cmpgt_epi64(lo, v));
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return false;
    }
    src[tile_end..]
        .iter()
        .all(|&v| v >= min_safe && v <= max_safe)
}

/// Overflow-checked power-of-two `i64` scaling in AVX2; returns `false` without
/// mutating `out` if any element would overflow.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn scale_i64_pow2_checked_avx2(
    _token: X64V3Token,
    src: &[i64],
    factor: i64,
    out: &mut [i64],
) -> bool {
    let min_safe = i64::MIN / factor;
    let max_safe = i64::MAX / factor;
    if !all_in_range_i64_avx2(_token, src, min_safe, max_safe) {
        return false;
    }
    let shift = i64::from(factor.trailing_zeros());
    let shift_v = _mm_cvtsi64_si128(shift);
    let tile_end = src.len() / 4 * 4;
    for (s, d) in src[..tile_end]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<4>().0.iter_mut())
    {
        _mm256_storeu_si256(d, _mm256_sll_epi64(_mm256_loadu_si256(s), shift_v));
    }
    for (d, &v) in out[tile_end..].iter_mut().zip(&src[tile_end..]) {
        *d = v << shift;
    }
    true
}

/// Overflow-checked `i64` scaling in AVX2 (SIMD range check + pipelined multiply).
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn scale_i64_checked_avx2(
    _token: X64V3Token,
    src: &[i64],
    factor: i64,
    out: &mut [i64],
) -> bool {
    let min_safe = i64::MIN / factor;
    let max_safe = i64::MAX / factor;
    if !all_in_range_i64_avx2(_token, src, min_safe, max_safe) {
        return false;
    }
    for (d, &v) in out.iter_mut().zip(src) {
        *d = v.wrapping_mul(factor);
    }
    true
}

// ============================================================================
// AVX-512 (x86-64 v4) kernels (opt-in `simd512`)
// ============================================================================

/// Returns `true` iff every coordinate is finite and within `[-COORD_LIMIT, COORD_LIMIT]`.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn all_valid_avx512(_token: X64V4Token, points: &[f64]) -> bool {
    let abs_mask = _mm512_set1_pd(ABS_MASK_F64);
    let limit = _mm512_set1_pd(COORD_LIMIT);
    let mut ok = 0xFFu8;
    let tile_end = points.len() / 8 * 8;
    for chunk in points[..tile_end].as_chunks::<8>().0 {
        let v = _mm512_loadu_pd(chunk);
        let abs_v = _mm512_and_pd(v, abs_mask);
        ok &= _mm512_cmp_pd_mask(abs_v, limit, _CMP_LE_OQ);
    }
    if ok != 0xFF {
        return false;
    }
    points[tile_end..]
        .iter()
        .all(|&v| v.is_finite() && v.abs() <= COORD_LIMIT)
}

/// Rounds one flat plane of validated coordinates in 8-wide AVX-512 lanes using
/// native `vcvttpd2qq` (`_mm512_cvttpd_epi64`), ties away from zero.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn round_plane_avx512(_token: X64V4Token, x: &[f64], out: &mut [i64]) {
    let half = _mm512_set1_pd(0.5);
    let minus_half = _mm512_set1_pd(-0.5);
    let one_i = _mm512_set1_epi64(1);
    let tile_end = x.len() / 8 * 8;

    for (values, destination) in x[..tile_end]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<8>().0.iter_mut())
    {
        let v = _mm512_loadu_pd(values);
        let trunc_f = _mm512_roundscale_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        let frac = _mm512_sub_pd(v, trunc_f);
        let trunc_i = _mm512_cvttpd_epi64(trunc_f);
        let up = _mm512_cmp_pd_mask(frac, half, _CMP_GE_OQ);
        let down = _mm512_cmp_pd_mask(frac, minus_half, _CMP_LE_OQ);
        let res_i = _mm512_mask_add_epi64(trunc_i, up, trunc_i, one_i);
        let res_i = _mm512_mask_sub_epi64(res_i, down, res_i, one_i);
        _mm512_storeu_epi64(destination, res_i);
    }
    for (dst, &value) in out[tile_end..].iter_mut().zip(x[tile_end..].iter()) {
        *dst = round_away(value);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(v4, import_intrinsics)]
fn hmax_f64_avx512(_token: X64V4Token, v: __m512d) -> __m512d {
    let p1 = _mm512_shuffle_pd(v, v, 0b0101_0101);
    let m1 = _mm512_max_pd(v, p1);
    let p2 = _mm512_shuffle_f64x2(m1, m1, 0b1011_0001);
    let m2 = _mm512_max_pd(m1, p2);
    let p3 = _mm512_shuffle_f64x2(m2, m2, 0b0100_1110);
    _mm512_max_pd(m2, p3)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[attune(v4, import_intrinsics)]
fn transpose_8x8_pd(
    _token: X64V4Token,
    r0: __m512d,
    r1: __m512d,
    r2: __m512d,
    r3: __m512d,
    r4: __m512d,
    r5: __m512d,
    r6: __m512d,
    r7: __m512d,
) -> [__m512d; 8] {
    let t0 = _mm512_unpacklo_pd(r0, r1);
    let t1 = _mm512_unpackhi_pd(r0, r1);
    let t2 = _mm512_unpacklo_pd(r2, r3);
    let t3 = _mm512_unpackhi_pd(r2, r3);
    let t4 = _mm512_unpacklo_pd(r4, r5);
    let t5 = _mm512_unpackhi_pd(r4, r5);
    let t6 = _mm512_unpacklo_pd(r6, r7);
    let t7 = _mm512_unpackhi_pd(r6, r7);

    let s0 = _mm512_shuffle_f64x2(t0, t2, 0x44);
    let s1 = _mm512_shuffle_f64x2(t1, t3, 0x44);
    let s2 = _mm512_shuffle_f64x2(t0, t2, 0xEE);
    let s3 = _mm512_shuffle_f64x2(t1, t3, 0xEE);
    let s4 = _mm512_shuffle_f64x2(t4, t6, 0x44);
    let s5 = _mm512_shuffle_f64x2(t5, t7, 0x44);
    let s6 = _mm512_shuffle_f64x2(t4, t6, 0xEE);
    let s7 = _mm512_shuffle_f64x2(t5, t7, 0xEE);

    [
        _mm512_shuffle_f64x2(s0, s4, 0x88),
        _mm512_shuffle_f64x2(s1, s5, 0x88),
        _mm512_shuffle_f64x2(s0, s4, 0xDD),
        _mm512_shuffle_f64x2(s1, s5, 0xDD),
        _mm512_shuffle_f64x2(s2, s6, 0x88),
        _mm512_shuffle_f64x2(s3, s7, 0x88),
        _mm512_shuffle_f64x2(s2, s6, 0xDD),
        _mm512_shuffle_f64x2(s3, s7, 0xDD),
    ]
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[attune(v4, import_intrinsics)]
fn transpose_8x8_epi64(
    _token: X64V4Token,
    r0: __m512i,
    r1: __m512i,
    r2: __m512i,
    r3: __m512i,
    r4: __m512i,
    r5: __m512i,
    r6: __m512i,
    r7: __m512i,
) -> [__m512i; 8] {
    let t0 = _mm512_unpacklo_epi64(r0, r1);
    let t1 = _mm512_unpackhi_epi64(r0, r1);
    let t2 = _mm512_unpacklo_epi64(r2, r3);
    let t3 = _mm512_unpackhi_epi64(r2, r3);
    let t4 = _mm512_unpacklo_epi64(r4, r5);
    let t5 = _mm512_unpackhi_epi64(r4, r5);
    let t6 = _mm512_unpacklo_epi64(r6, r7);
    let t7 = _mm512_unpackhi_epi64(r6, r7);

    let s0 = _mm512_shuffle_i64x2(t0, t2, 0x44);
    let s1 = _mm512_shuffle_i64x2(t1, t3, 0x44);
    let s2 = _mm512_shuffle_i64x2(t0, t2, 0xEE);
    let s3 = _mm512_shuffle_i64x2(t1, t3, 0xEE);
    let s4 = _mm512_shuffle_i64x2(t4, t6, 0x44);
    let s5 = _mm512_shuffle_i64x2(t5, t7, 0x44);
    let s6 = _mm512_shuffle_i64x2(t4, t6, 0xEE);
    let s7 = _mm512_shuffle_i64x2(t5, t7, 0xEE);

    [
        _mm512_shuffle_i64x2(s0, s4, 0x88),
        _mm512_shuffle_i64x2(s1, s5, 0x88),
        _mm512_shuffle_i64x2(s0, s4, 0xDD),
        _mm512_shuffle_i64x2(s1, s5, 0xDD),
        _mm512_shuffle_i64x2(s2, s6, 0x88),
        _mm512_shuffle_i64x2(s3, s7, 0x88),
        _mm512_shuffle_i64x2(s2, s6, 0xDD),
        _mm512_shuffle_i64x2(s3, s7, 0xDD),
    ]
}

/// Branchless AVX-512 batch decoder for `D_n` (`dim >= 2`).
#[cfg(feature = "simd512")]
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
#[attune(wrap, import_intrinsics)]
pub fn dn_batch_avx512(_token: X64V4Token, dim: usize, points: &[f64], out: &mut [i64]) {
    if !(8..=64).contains(&dim) {
        round_plane_avx512(_token, points, out);
        super::fixup_all_dn(dim, points, out);
        return;
    }

    let half = _mm512_set1_pd(0.5);
    let minus_half = _mm512_set1_pd(-0.5);
    let one_f = _mm512_set1_pd(1.0);
    let one_i = _mm512_set1_epi64(1);
    let zero_f = _mm512_setzero_pd();
    let abs_mask = _mm512_set1_pd(ABS_MASK_F64);

    let full_chunks = dim / 8;
    let simd_end = full_chunks * 8;
    let mut dists = [zero_f; 8];

    for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut parity_vec = _mm512_setzero_si512();
        let mut max_vec = _mm512_set1_pd(-1.0);
        let mut neg_bits = 0u64;

        for chunk_idx in 0..full_chunks {
            let chunk: &[f64; 8] = x[chunk_idx * 8..][..8].try_into().unwrap();
            let dst_chunk: &mut [i64; 8] = (&mut o[chunk_idx * 8..][..8]).try_into().unwrap();
            let v = _mm512_loadu_pd(chunk);
            let trunc_f = _mm512_roundscale_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            let frac = _mm512_sub_pd(v, trunc_f);
            let trunc_i = _mm512_cvttpd_epi64(trunc_f);
            let up = _mm512_cmp_pd_mask(frac, half, _CMP_GE_OQ);
            let down = _mm512_cmp_pd_mask(frac, minus_half, _CMP_LE_OQ);
            let res_i = _mm512_mask_add_epi64(trunc_i, up, trunc_i, one_i);
            let res_i = _mm512_mask_sub_epi64(res_i, down, res_i, one_i);
            let res_f = _mm512_mask_add_pd(trunc_f, up, trunc_f, one_f);
            let res_f = _mm512_mask_sub_pd(res_f, down, res_f, one_f);
            _mm512_storeu_epi64(dst_chunk, res_i);
            parity_vec = _mm512_xor_si512(parity_vec, res_i);

            let delta = _mm512_sub_pd(v, res_f);
            let dist = _mm512_and_pd(delta, abs_mask);
            dists[chunk_idx] = dist;
            max_vec = _mm512_max_pd(max_vec, dist);
            let lt_zero = u64::from(_mm512_cmp_pd_mask(delta, zero_f, _CMP_LT_OQ));
            neg_bits |= lt_zero << (chunk_idx * 8);
        }

        let odd_mask = _mm512_test_epi64_mask(parity_vec, one_i);
        let mut odd = i64::from(odd_mask.count_ones() & 1);
        let max_bcast = hmax_f64_avx512(_token, max_vec);
        let mut max_scalar = _mm512_cvtsd_f64(max_bcast);

        let mut tail_worst_idx = 0usize;
        let mut tail_worst_neg = 0i64;
        let mut tail_won = false;
        for i in simd_end..dim {
            let xi = x[i];
            let vi = round_away(xi);
            o[i] = vi;
            odd ^= vi & 1;
            let delta = xi - vi as f64;
            let dist = if delta < 0.0 { -delta } else { delta };
            if dist > max_scalar {
                max_scalar = dist;
                tail_worst_idx = i;
                tail_worst_neg = i64::from(delta < 0.0);
                tail_won = true;
            }
        }

        let (worst_idx, adj) = if tail_won {
            (tail_worst_idx, 1 - 2 * tail_worst_neg)
        } else {
            let mut tie_bits = 0u64;
            for (chunk_idx, &d) in dists[..full_chunks].iter().enumerate() {
                let eq = u64::from(_mm512_cmp_pd_mask(d, max_bcast, _CMP_EQ_OQ));
                tie_bits |= eq << (chunk_idx * 8);
            }
            let idx = tie_bits.trailing_zeros() as usize;
            let neg = i64::try_from((neg_bits >> idx) & 1).unwrap();
            (idx, 1 - 2 * neg)
        };
        o[worst_idx] += odd * adj;
    }
}

/// Evaluates one cross-vector `D_n^+` tile of `8` vectors in AVX-512 registers.
///
/// Exact across the entire `[-COORD_LIMIT, COORD_LIMIT]` domain using native
/// `vcvttpd2qq` and masked `-COORD_LIMIT` patching with zero cold fallback.
#[cfg(feature = "simd512")]
#[allow(
    clippy::used_underscore_binding,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
#[attune(v4, import_intrinsics)]
fn dnplus_tile_avx512(
    _token: X64V4Token,
    dim: usize,
    r: &[__m512d],
    bi: &mut [__m512i],
    ai: &mut [__m512i],
) {
    let half = _mm512_set1_pd(0.5);
    let minus_half = _mm512_set1_pd(-0.5);
    let one_f = _mm512_set1_pd(1.0);
    let zero_f = _mm512_setzero_pd();
    let abs_mask = _mm512_set1_pd(ABS_MASK_F64);
    let neg_lim_f = _mm512_set1_pd(-COORD_LIMIT);
    let neg_lim_minus_one_f = _mm512_set1_pd(-COORD_LIMIT - 1.0);
    let neg_lim_minus_one_i = _mm512_set1_epi64(-COORD_LIMIT_I64 - 1);
    let one_i = _mm512_set1_epi64(1);
    let neg_one_i = _mm512_set1_epi64(-1);

    let mut parity_b = _mm512_setzero_si512();
    let mut worst_dist_b = _mm512_set1_pd(-1.0);
    let mut worst_idx_b = _mm512_setzero_si512();
    let mut worst_adj_b = one_i;

    let mut parity_a = _mm512_setzero_si512();
    let mut worst_dist_a = _mm512_set1_pd(-1.0);
    let mut worst_idx_a = _mm512_setzero_si512();
    let mut worst_adj_a = one_i;

    for i in 0..dim {
        let v = r[i];
        let cur_idx = _mm512_set1_epi64(i64::try_from(i).unwrap());

        // Plain D_n coset.
        let bt = _mm512_roundscale_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        let bfrac = _mm512_sub_pd(v, bt);
        let bup = _mm512_cmp_pd_mask(bfrac, half, _CMP_GE_OQ);
        let bdown = _mm512_cmp_pd_mask(bfrac, minus_half, _CMP_LE_OQ);
        let bti = _mm512_cvttpd_epi64(bt);
        let bv = _mm512_mask_add_epi64(bti, bup, bti, one_i);
        let bv = _mm512_mask_sub_epi64(bv, bdown, bv, one_i);
        let bf = _mm512_mask_add_pd(bt, bup, bt, one_f);
        let bf = _mm512_mask_sub_pd(bf, bdown, bf, one_f);
        bi[i] = bv;
        parity_b = _mm512_xor_si512(parity_b, bv);

        let bdelta = _mm512_sub_pd(v, bf);
        let bdist = _mm512_and_pd(bdelta, abs_mask);
        let bbetter = _mm512_cmp_pd_mask(bdist, worst_dist_b, _CMP_GT_OQ);
        worst_dist_b = _mm512_mask_blend_pd(bbetter, worst_dist_b, bdist);
        worst_idx_b = _mm512_mask_blend_epi64(bbetter, worst_idx_b, cur_idx);
        let bge = _mm512_cmp_pd_mask(bdelta, zero_f, _CMP_GE_OQ);
        let badj = _mm512_mask_blend_epi64(bge, neg_one_i, one_i);
        worst_adj_b = _mm512_mask_blend_epi64(bbetter, worst_adj_b, badj);

        // Shifted D_n + 0.5 coset with masked `-COORD_LIMIT` fixup.
        let vs = _mm512_sub_pd(v, half);
        let at = _mm512_roundscale_pd(vs, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        let afrac = _mm512_sub_pd(vs, at);
        let aup = _mm512_cmp_pd_mask(afrac, half, _CMP_GE_OQ);
        let adown = _mm512_cmp_pd_mask(afrac, minus_half, _CMP_LE_OQ);
        let ati = _mm512_cvttpd_epi64(at);
        let av = _mm512_mask_add_epi64(ati, aup, ati, one_i);
        let av = _mm512_mask_sub_epi64(av, adown, av, one_i);
        let af = _mm512_mask_add_pd(at, aup, at, one_f);
        let af = _mm512_mask_sub_pd(af, adown, af, one_f);
        let is_neg_lim = _mm512_cmp_pd_mask(v, neg_lim_f, _CMP_EQ_OQ);
        let av = _mm512_mask_blend_epi64(is_neg_lim, av, neg_lim_minus_one_i);
        let af = _mm512_mask_blend_pd(is_neg_lim, af, neg_lim_minus_one_f);
        ai[i] = av;
        parity_a = _mm512_xor_si512(parity_a, av);

        let adelta = _mm512_sub_pd(_mm512_sub_pd(v, af), half);
        let adist = _mm512_and_pd(adelta, abs_mask);
        let abetter = _mm512_cmp_pd_mask(adist, worst_dist_a, _CMP_GT_OQ);
        worst_dist_a = _mm512_mask_blend_pd(abetter, worst_dist_a, adist);
        worst_idx_a = _mm512_mask_blend_epi64(abetter, worst_idx_a, cur_idx);
        let age = _mm512_cmp_pd_mask(adelta, zero_f, _CMP_GE_OQ);
        let aadj = _mm512_mask_blend_epi64(age, neg_one_i, one_i);
        worst_adj_a = _mm512_mask_blend_epi64(abetter, worst_adj_a, aadj);
    }

    let odd_b = _mm512_test_epi64_mask(parity_b, one_i);
    let odd_a = _mm512_test_epi64_mask(parity_a, one_i);
    let mut plain_sq = zero_f;
    let mut shifted_sq = zero_f;

    for i in 0..dim {
        let v = r[i];
        let cur_idx = _mm512_set1_epi64(i64::try_from(i).unwrap());

        let flip_b = odd_b & _mm512_cmpeq_epi64_mask(worst_idx_b, cur_idx);
        let bv_new = _mm512_mask_add_epi64(bi[i], flip_b, bi[i], worst_adj_b);
        bi[i] = bv_new;
        let db = _mm512_sub_pd(v, _mm512_cvtepi64_pd(bv_new));
        plain_sq = _mm512_add_pd(plain_sq, _mm512_mul_pd(db, db));

        let flip_a = odd_a & _mm512_cmpeq_epi64_mask(worst_idx_a, cur_idx);
        let av_new = _mm512_mask_add_epi64(ai[i], flip_a, ai[i], worst_adj_a);
        ai[i] = av_new;
        let da = _mm512_sub_pd(_mm512_sub_pd(v, _mm512_cvtepi64_pd(av_new)), half);
        shifted_sq = _mm512_add_pd(shifted_sq, _mm512_mul_pd(da, da));
    }

    let use_shifted = _mm512_cmp_pd_mask(shifted_sq, plain_sq, _CMP_LT_OQ);
    for i in 0..dim {
        let b_scaled = _mm512_slli_epi64(bi[i], 1);
        let a_scaled = _mm512_or_si512(_mm512_slli_epi64(ai[i], 1), one_i);
        bi[i] = _mm512_mask_blend_epi64(use_shifted, b_scaled, a_scaled);
    }
}

/// Cross-vector AVX-512 batch decoder for `E_8` (`D_8^+`), processing 8 vectors in lockstep.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn e8_batch_avx512(_token: X64V4Token, points: &[f64], out: &mut [i64]) {
    const DIM: usize = 8;
    let vectors = points.len() / DIM;
    let vec_end = vectors / 8 * 8;
    let mut bi = [_mm512_setzero_si512(); DIM];
    let mut ai = [_mm512_setzero_si512(); DIM];

    for base_vec in (0..vec_end).step_by(8) {
        let pbase = base_vec * DIM;
        let r = transpose_8x8_pd(
            _token,
            _mm512_loadu_pd(points[pbase..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 8..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 16..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 24..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 32..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 40..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 48..][..8].try_into().unwrap()),
            _mm512_loadu_pd(points[pbase + 56..][..8].try_into().unwrap()),
        );
        dnplus_tile_avx512(_token, DIM, &r, &mut bi, &mut ai);
        let o = transpose_8x8_epi64(
            _token, bi[0], bi[1], bi[2], bi[3], bi[4], bi[5], bi[6], bi[7],
        );
        for (v, reg) in o.iter().enumerate() {
            let obase = (base_vec + v) * DIM;
            _mm512_storeu_epi64::<[i64; 8]>((&mut out[obase..][..8]).try_into().unwrap(), *reg);
        }
    }
    if vec_end < vectors {
        let pbase = vec_end * DIM;
        if let Some(v3) = archmage::X64V3Token::summon() {
            e8_batch_avx2(v3, &points[pbase..], &mut out[pbase..]);
        } else {
            super::decode_dnplus_scalar_slice(DIM, &points[pbase..], &mut out[pbase..]);
        }
    }
}

/// Cross-vector AVX-512 batch decoder for `D_n^+` (even `dim >= 2`).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn dnplus_batch_avx512(_token: X64V4Token, dim: usize, points: &[f64], out: &mut [i64]) {
    if dim == 8 {
        e8_batch_avx512(_token, points, out);
        return;
    }
    if dim > MAX_STACK_DIM {
        super::decode_dnplus_scalar_slice(dim, points, out);
        return;
    }

    let vectors = points.len() / dim;
    let vec_end = vectors / 8 * 8;
    let mut r = [_mm512_setzero_pd(); MAX_STACK_DIM];
    let mut bi = [_mm512_setzero_si512(); MAX_STACK_DIM];
    let mut ai = [_mm512_setzero_si512(); MAX_STACK_DIM];
    let mult8 = dim.is_multiple_of(8);

    for base_vec in (0..vec_end).step_by(8) {
        let pbase = base_vec * dim;
        if mult8 {
            for c in (0..dim).step_by(8) {
                let t = transpose_8x8_pd(
                    _token,
                    _mm512_loadu_pd(points[pbase + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + dim + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + 2 * dim + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + 3 * dim + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + 4 * dim + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + 5 * dim + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + 6 * dim + c..][..8].try_into().unwrap()),
                    _mm512_loadu_pd(points[pbase + 7 * dim + c..][..8].try_into().unwrap()),
                );
                r[c..c + 8].copy_from_slice(&t);
            }
        } else {
            for c in 0..dim {
                r[c] = _mm512_set_pd(
                    points[pbase + 7 * dim + c],
                    points[pbase + 6 * dim + c],
                    points[pbase + 5 * dim + c],
                    points[pbase + 4 * dim + c],
                    points[pbase + 3 * dim + c],
                    points[pbase + 2 * dim + c],
                    points[pbase + dim + c],
                    points[pbase + c],
                );
            }
        }

        dnplus_tile_avx512(_token, dim, &r, &mut bi, &mut ai);

        if mult8 {
            for c in (0..dim).step_by(8) {
                let o = transpose_8x8_epi64(
                    _token,
                    bi[c],
                    bi[c + 1],
                    bi[c + 2],
                    bi[c + 3],
                    bi[c + 4],
                    bi[c + 5],
                    bi[c + 6],
                    bi[c + 7],
                );
                for (v, reg) in o.iter().enumerate() {
                    let obase = (base_vec + v) * dim + c;
                    _mm512_storeu_epi64::<[i64; 8]>(
                        (&mut out[obase..][..8]).try_into().unwrap(),
                        *reg,
                    );
                }
            }
        } else {
            let mut lane = [0i64; 8];
            for c in 0..dim {
                _mm512_storeu_epi64(&mut lane, bi[c]);
                for (v, &val) in lane.iter().enumerate() {
                    out[(base_vec + v) * dim + c] = val;
                }
            }
        }
    }
    if vec_end < vectors {
        let pbase = vec_end * dim;
        if let Some(v3) = archmage::X64V3Token::summon() {
            dnplus_batch_avx2(v3, dim, &points[pbase..], &mut out[pbase..]);
        } else {
            super::decode_dnplus_scalar_slice(dim, &points[pbase..], &mut out[pbase..]);
        }
    }
}

/// Multiplies a flat `f64` plane by an exact power-of-two reciprocal in AVX-512.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn mul_plane_avx512(_token: X64V4Token, x: &[f64], factor_recip: f64, out: &mut [f64]) {
    let s = _mm512_set1_pd(factor_recip);
    let tile_end = x.len() / 8 * 8;
    for (src, dst) in x[..tile_end]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<8>().0.iter_mut())
    {
        _mm512_storeu_pd(dst, _mm512_mul_pd(_mm512_loadu_pd(src), s));
    }
    for (dst, &v) in out[tile_end..].iter_mut().zip(&x[tile_end..]) {
        *dst = v * factor_recip;
    }
}

/// Divides a flat `f64` plane by a positive integer factor in AVX-512.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn div_plane_avx512(_token: X64V4Token, x: &[f64], factor: f64, out: &mut [f64]) {
    let s = _mm512_set1_pd(factor);
    let tile_end = x.len() / 8 * 8;
    for (src, dst) in x[..tile_end]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<8>().0.iter_mut())
    {
        _mm512_storeu_pd(dst, _mm512_div_pd(_mm512_loadu_pd(src), s));
    }
    for (dst, &v) in out[tile_end..].iter_mut().zip(&x[tile_end..]) {
        *dst = v / factor;
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(v4, import_intrinsics)]
fn all_in_range_i64_avx512(_token: X64V4Token, src: &[i64], min_safe: i64, max_safe: i64) -> bool {
    let lo = _mm512_set1_epi64(min_safe);
    let hi = _mm512_set1_epi64(max_safe);
    let mut bad = 0u8;
    let tile_end = src.len() / 8 * 8;
    for chunk in src[..tile_end].as_chunks::<8>().0 {
        let v = _mm512_loadu_epi64(chunk);
        bad |= _mm512_cmpgt_epi64_mask(v, hi);
        bad |= _mm512_cmplt_epi64_mask(v, lo);
    }
    if bad != 0 {
        return false;
    }
    src[tile_end..]
        .iter()
        .all(|&v| v >= min_safe && v <= max_safe)
}

/// Overflow-checked power-of-two `i64` scaling in AVX-512.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn scale_i64_pow2_checked_avx512(
    _token: X64V4Token,
    src: &[i64],
    factor: i64,
    out: &mut [i64],
) -> bool {
    let min_safe = i64::MIN / factor;
    let max_safe = i64::MAX / factor;
    if !all_in_range_i64_avx512(_token, src, min_safe, max_safe) {
        return false;
    }
    let shift = i64::from(factor.trailing_zeros());
    let shift_v = _mm_cvtsi64_si128(shift);
    let tile_end = src.len() / 8 * 8;
    for (s, d) in src[..tile_end]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<8>().0.iter_mut())
    {
        _mm512_storeu_epi64(d, _mm512_sll_epi64(_mm512_loadu_epi64(s), shift_v));
    }
    for (d, &v) in out[tile_end..].iter_mut().zip(&src[tile_end..]) {
        *d = v << shift;
    }
    true
}

/// Overflow-checked `i64` scaling in AVX-512 using native `vpmullq` (`_mm512_mullo_epi64`).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn scale_i64_checked_avx512(
    _token: X64V4Token,
    src: &[i64],
    factor: i64,
    out: &mut [i64],
) -> bool {
    let min_safe = i64::MIN / factor;
    let max_safe = i64::MAX / factor;
    if !all_in_range_i64_avx512(_token, src, min_safe, max_safe) {
        return false;
    }
    let f = _mm512_set1_epi64(factor);
    let tile_end = src.len() / 8 * 8;
    for (s, d) in src[..tile_end]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out[..tile_end].as_chunks_mut::<8>().0.iter_mut())
    {
        _mm512_storeu_epi64(d, _mm512_mullo_epi64(_mm512_loadu_epi64(s), f));
    }
    for (d, &v) in out[tile_end..].iter_mut().zip(&src[tile_end..]) {
        *d = v.wrapping_mul(factor);
    }
    true
}
