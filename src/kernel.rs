//! Runtime-dispatched decode kernels over layouts owned by `lattica-engine`.
//!
//! `lattica-engine` owns the flat batch-decode layout of [`crate::nearest_batch`]:
//! `points` and `out` are contiguous, strided by the lattice dimension. Because
//! the engine owns that layout while `lattica` owns matrix-transform layouts,
//! the batch decode kernels live here. Selection is single-source through
//! `simdispatch`; `archmage` supplies the safe capability token for the tier
//! already selected.
//!
//! # Bit-identity is structural
//!
//! The kernel never changes an operation, only who executes it. Every AVX2 and
//! AVX-512 kernel preserves the exact scalar rounding, parity, lowest-index
//! worst-coordinate tie-breaking, `-COORD_LIMIT` shifted-coset patch, and
//! ascending-order `D_n^+` coset distance accumulation. There is no FMA, no
//! reassociation, and no transcendental anywhere on the path.
//!
//! # The error contract is preserved by construction
//!
//! Callers check batch lengths first via `crate::validate_batch_lengths`.
//! [`crate::nearest_batch`] documents that a failing vector leaves earlier
//! outputs written and the failing one untouched. A flat kernel writes the
//! whole buffer, so it must never start on input that will fail: the batch is
//! pre-validated in full, and any invalid coordinate returns `false` so the
//! caller runs the documented per-vector loop, which reproduces the contract
//! exactly.

#[cfg(feature = "internals")]
use std::cell::Cell;

use crate::{COORD_LIMIT, Quantizer, Scratch};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use simdispatch::{Backend, Selection};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ENGINE_TIERS: &[Backend] = &[
    #[cfg(feature = "simd512")]
    Backend::V4,
    Backend::V3GfniCrypto,
    Backend::V3,
    Backend::Scalar,
];

/// Which engine-owned batch kernel a closed-form decoder maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchFamily {
    /// `Z^n`: coordinatewise rounding, the whole flat batch elementwise.
    Zn,
    /// `D_n`: the rounding pass plus the parity fixup per vector.
    Dn,
    /// `D_n^+` and `E_8`: both cosets, distances, and the coset selection.
    DnPlus,
}

/// Batches below this many vectors stay on the caller's per-vector loop:
/// dispatch and the full-buffer validation scan cost more than they save.
/// Set by the crossover measurement in `BENCHMARKS.md`; re-measure before
/// changing it.
pub(crate) const DISPATCH_MIN_VECTORS: usize = 8;

/// Execution route selected for a [`crate::nearest_batch`] call.
#[cfg(feature = "internals")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchRoute {
    /// Ordered per-vector fallback loop.
    PerVectorFallback,
    /// Flat scalar batch kernel.
    Scalar,
    /// Flat AVX2 batch kernel.
    Avx2,
    /// Flat AVX-512 batch kernel.
    Avx512,
}

#[cfg(feature = "internals")]
std::thread_local! {
    static LAST_ROUTE: Cell<Option<BatchRoute>> = const { Cell::new(None) };
}

#[cfg(feature = "internals")]
fn note_route(route: BatchRoute) {
    LAST_ROUTE.with(|cell| cell.set(Some(route)));
}

/// Records entry into the ordered per-vector batch fallback when route
/// telemetry is enabled.
#[inline]
pub(crate) fn note_per_vector_fallback() {
    #[cfg(feature = "internals")]
    note_route(BatchRoute::PerVectorFallback);
}

/// Returns the batch route recorded on this thread by the most recent
/// [`crate::nearest_batch`] call, or `None` if reset or not yet recorded.
#[cfg(feature = "internals")]
#[must_use]
pub fn last_route() -> Option<BatchRoute> {
    LAST_ROUTE.with(Cell::get)
}

/// Clears the thread-local route recorded by [`crate::nearest_batch`].
#[cfg(feature = "internals")]
pub fn reset_last_route() {
    LAST_ROUTE.with(|cell| cell.set(None));
}

/// Returns the resolved dispatch backend name for batch decoding.
#[cfg(feature = "internals")]
#[must_use]
pub fn resolved_backend_name() -> &'static str {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        backend().name()
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

/// Rounds one flat buffer of validated coordinates, ties away from zero.
pub(crate) fn round_plane_scalar(x: &[f64], out: &mut [i64]) {
    for (dst, &v) in out.iter_mut().zip(x) {
        *dst = crate::round_away(v);
    }
}

/// Are all coordinates finite and within [`COORD_LIMIT`]?
fn all_valid(points: &[f64]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        use archmage::SimdToken;
        match backend() {
            #[cfg(feature = "simd512")]
            Backend::V4 => {
                if let Some(token) = archmage::X64V4Token::summon() {
                    return x86::all_valid_avx512(token, points);
                }
            }
            Backend::V3GfniCrypto | Backend::V3 => {
                if let Some(token) = archmage::X64V3Token::summon() {
                    return x86::all_valid_avx2(token, points);
                }
            }
            _ => {}
        }
    }
    points
        .iter()
        .all(|&v| v.is_finite() && v.abs() <= COORD_LIMIT)
}

/// Attempts the engine-owned kernel for one batch of `points.len() / dim`
/// vectors. Returns `true` when the batch is fully decoded into `out`;
/// `false` when the caller must run its per-vector loop (batch below the
/// dispatch crossover or an invalid coordinate anywhere — the latter so the
/// documented partial-write error contract is preserved bit for bit). Lengths
/// are the caller's contract and must already be checked.
pub(crate) fn decode_batch(
    family: BatchFamily,
    dim: usize,
    points: &[f64],
    out: &mut [i64],
    scratch: &mut Scratch,
) -> bool {
    if dim == 0 || points.len() / dim < DISPATCH_MIN_VECTORS || !all_valid(points) {
        return false;
    }
    debug_assert_eq!(points.len(), out.len());
    debug_assert!(points.len().is_multiple_of(dim));

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        use archmage::SimdToken;
        match backend() {
            #[cfg(feature = "simd512")]
            Backend::V4 => {
                if let Some(token) = archmage::X64V4Token::summon() {
                    dispatch_avx512(token, family, dim, points, out);
                    #[cfg(feature = "internals")]
                    note_route(BatchRoute::Avx512);
                    return true;
                }
            }
            Backend::V3GfniCrypto | Backend::V3 => {
                // Selection remains simdispatch's single source of policy. Summon
                // only materializes archmage's safe capability token for the tier
                // already selected; it never chooses or upgrades a backend.
                if let Some(token) = archmage::X64V3Token::summon() {
                    dispatch_avx2(token, family, dim, points, out);
                    #[cfg(feature = "internals")]
                    note_route(BatchRoute::Avx2);
                    return true;
                }
            }
            _ => {}
        }
    }

    dispatch_scalar(family, dim, points, out, scratch);
    #[cfg(feature = "internals")]
    note_route(BatchRoute::Scalar);
    true
}

/// Attempts the batched path for `Scaled<Q>` (`factor >= 2`).
///
/// Leaves `out` untouched and returns `false` on short batches, invalid
/// inputs, inner decode errors, or `i64` scaling overflow so the caller can
/// run `nearest_batch_per_vector` and preserve exact prefix-write error
/// semantics.
#[allow(clippy::as_conversions, clippy::cast_precision_loss)]
pub(crate) fn decode_scaled_batch<Q: Quantizer + ?Sized>(
    inner: &Q,
    factor: i64,
    dim: usize,
    points: &[f64],
    out: &mut [i64],
    scratch: &mut Scratch,
) -> bool {
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        let _ = (inner, factor, dim, points, out, scratch);
        false
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if backend() == Backend::Scalar
            || dim == 0
            || points.len() / dim < DISPATCH_MIN_VECTORS
            || !all_valid(points)
        {
            return false;
        }
        let len = points.len();
        let mut divided = scratch.take_f64_buf(len);
        let mut staged = scratch.take_i64_buf(len);
        let factor_f = factor as f64;
        let pow2 = factor.unsigned_abs().is_power_of_two();

        let simd_route: Option<u8> = {
            use archmage::SimdToken;
            match backend() {
                #[cfg(feature = "simd512")]
                Backend::V4 => {
                    if let Some(token) = archmage::X64V4Token::summon() {
                        if pow2 {
                            x86::mul_plane_avx512(
                                token,
                                points,
                                1.0 / factor_f,
                                &mut divided[..len],
                            );
                        } else {
                            x86::div_plane_avx512(token, points, factor_f, &mut divided[..len]);
                        }
                        Some(2)
                    } else {
                        None
                    }
                }
                Backend::V3GfniCrypto | Backend::V3 => {
                    if let Some(token) = archmage::X64V3Token::summon() {
                        if pow2 {
                            x86::mul_plane_avx2(token, points, 1.0 / factor_f, &mut divided[..len]);
                        } else {
                            x86::div_plane_avx2(token, points, factor_f, &mut divided[..len]);
                        }
                        Some(1)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        if simd_route.is_none() {
            scratch.return_f64_buf(divided);
            scratch.return_i64_buf(staged);
            return false;
        }

        let inner_res = inner.nearest_batch(&divided[..len], &mut staged[..len], scratch);
        scratch.return_f64_buf(divided);
        if inner_res.is_err() {
            scratch.return_i64_buf(staged);
            return false;
        }

        let ok = scale_up_checked(&staged[..len], factor, pow2, out);
        scratch.return_i64_buf(staged);
        #[cfg(feature = "internals")]
        if ok {
            match simd_route {
                #[cfg(feature = "simd512")]
                Some(2) => note_route(BatchRoute::Avx512),
                Some(1) => note_route(BatchRoute::Avx2),
                _ => {}
            }
        }
        ok
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn scale_up_checked(src: &[i64], factor: i64, pow2: bool, out: &mut [i64]) -> bool {
    use archmage::SimdToken;
    match backend() {
        #[cfg(feature = "simd512")]
        Backend::V4 => {
            if let Some(token) = archmage::X64V4Token::summon() {
                return if pow2 {
                    x86::scale_i64_pow2_checked_avx512(token, src, factor, out)
                } else {
                    x86::scale_i64_checked_avx512(token, src, factor, out)
                };
            }
        }
        Backend::V3GfniCrypto | Backend::V3 => {
            if let Some(token) = archmage::X64V3Token::summon() {
                return if pow2 {
                    x86::scale_i64_pow2_checked_avx2(token, src, factor, out)
                } else {
                    x86::scale_i64_checked_avx2(token, src, factor, out)
                };
            }
        }
        _ => {}
    }
    false
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
fn dispatch_avx512(
    token: archmage::X64V4Token,
    family: BatchFamily,
    dim: usize,
    points: &[f64],
    out: &mut [i64],
) {
    match family {
        BatchFamily::Zn => x86::round_plane_avx512(token, points, out),
        BatchFamily::Dn => x86::dn_batch_avx512(token, dim, points, out),
        BatchFamily::DnPlus => x86::dnplus_batch_avx512(token, dim, points, out),
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn dispatch_avx2(
    token: archmage::X64V3Token,
    family: BatchFamily,
    dim: usize,
    points: &[f64],
    out: &mut [i64],
) {
    match family {
        BatchFamily::Zn => x86::round_plane_avx2(token, points, out),
        BatchFamily::Dn => x86::dn_batch_avx2(token, dim, points, out),
        BatchFamily::DnPlus => x86::dnplus_batch_avx2(token, dim, points, out),
    }
}

fn dispatch_scalar(
    family: BatchFamily,
    dim: usize,
    points: &[f64],
    out: &mut [i64],
    scratch: &mut Scratch,
) {
    match family {
        BatchFamily::Zn => round_plane_scalar(points, out),
        BatchFamily::Dn => {
            round_plane_scalar(points, out);
            fixup_all_dn(dim, points, out);
        }
        BatchFamily::DnPlus => {
            scratch.ensure(dim);
            let Scratch { base, alt, .. } = scratch;
            let (base, alt) = (&mut base[..dim], &mut alt[..dim]);
            for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
                decode_dnplus_vector(x, base, alt, o);
            }
        }
    }
}

/// Applies the `D_n` parity fixup to every rounded vector of the batch.
pub(crate) fn fixup_all_dn(dim: usize, points: &[f64], out: &mut [i64]) {
    for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        crate::closed::fixup_dn_with_offset(x, o, 0.0);
    }
}

/// Decodes a single `D_n^+` vector using caller-provided length-`dim` buffers.
fn decode_dnplus_vector(x: &[f64], base: &mut [i64], alt: &mut [i64], out: &mut [i64]) {
    for (dst, &v) in base.iter_mut().zip(x) {
        *dst = crate::round_away(v);
    }
    crate::closed::fixup_dn_with_offset(x, base, 0.0);

    for (dst, &v) in alt.iter_mut().zip(x) {
        *dst = crate::closed::round_away_shifted(v);
    }
    crate::closed::fixup_dn_with_offset(x, alt, 0.5);

    let plain = crate::closed::distance_sq_with_offset(x, base, 0.0);
    let shifted_distance = crate::closed::distance_sq_with_offset(x, alt, 0.5);

    if shifted_distance < plain {
        for (dst, &v) in out.iter_mut().zip(alt.iter()) {
            *dst = 2 * v + 1;
        }
    } else {
        for (dst, &v) in out.iter_mut().zip(base.iter()) {
            *dst = 2 * v;
        }
    }
}

/// Scalar fallback for a slice of whole `D_n^+` vectors (used only for cold
/// `|v| > FAST_LIMIT` tiles or dimensions beyond the stack-tile cap).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn decode_dnplus_scalar_slice(dim: usize, points: &[f64], out: &mut [i64]) {
    let mut base = [0i64; 32];
    let mut alt = [0i64; 32];
    if dim <= 32 {
        for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            decode_dnplus_vector(x, &mut base[..dim], &mut alt[..dim], o);
        }
    } else {
        let mut base_vec = vec![0i64; dim];
        let mut alt_vec = vec![0i64; dim];
        for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            decode_dnplus_vector(x, &mut base_vec, &mut alt_vec, o);
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn backend() -> Backend {
    use std::sync::LazyLock;
    static BACKEND: LazyLock<Backend> = LazyLock::new(|| {
        Selection::new("SIMD_BACKEND")
            .supports(ENGINE_TIERS)
            .resolve()
    });
    *BACKEND
}

#[cfg(test)]
mod tests {
    use super::{
        BatchFamily, DISPATCH_MIN_VECTORS, decode_batch, dispatch_scalar, round_plane_scalar,
    };
    use crate::closed::{Dn, DnPlus, Zn};
    use crate::{COORD_LIMIT, Quantizer, Scratch, round_away};

    fn test_values(len: usize) -> Vec<f64> {
        let special = [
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
            2_251_799_813_685_246.0,
            -2_251_799_813_685_246.0,
            2_251_799_813_685_246.5,
            -2_251_799_813_685_246.5,
        ];
        (0..len)
            .map(|i| {
                if i < special.len() {
                    special[i]
                } else {
                    (f64::from(u32::try_from(i % 64).unwrap()) - 31.5) / 8.0
                }
            })
            .collect()
    }

    #[test]
    fn round_plane_scalar_matches_round_away_across_boundaries() {
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            let x = test_values(len);
            let mut got = vec![0i64; len];
            round_plane_scalar(&x, &mut got);
            let want: Vec<i64> = x.iter().copied().map(round_away).collect();
            assert_eq!(got, want, "len = {len}");
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn round_plane_avx2_matches_round_plane_scalar_across_tiles() {
        use archmage::SimdToken;
        let Some(token) = archmage::X64V3Token::summon() else {
            return;
        };
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 65] {
            let x = test_values(len);
            let mut want = vec![0i64; len];
            let mut got = vec![0i64; len];
            round_plane_scalar(&x, &mut want);
            super::x86::round_plane_avx2(token, &x, &mut got);
            assert_eq!(got, want, "len = {len}");
        }
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    #[test]
    fn round_plane_avx512_matches_round_plane_scalar_across_tiles() {
        use archmage::SimdToken;
        let Some(token) = archmage::X64V4Token::summon() else {
            return;
        };
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 65] {
            let x = test_values(len);
            let mut want = vec![0i64; len];
            let mut got = vec![0i64; len];
            round_plane_scalar(&x, &mut want);
            super::x86::round_plane_avx512(token, &x, &mut got);
            assert_eq!(got, want, "len = {len}");
        }
    }

    #[test]
    fn decode_batch_returns_false_on_empty_small_and_invalid_inputs() {
        let mut scratch = Scratch::new(4);
        assert!(!decode_batch(
            BatchFamily::Zn,
            0,
            &[],
            &mut [],
            &mut scratch
        ));
        assert!(!decode_batch(
            BatchFamily::Zn,
            4,
            &[],
            &mut [],
            &mut scratch
        ));

        let small_len = 4 * (DISPATCH_MIN_VECTORS - 1);
        let small_points = vec![0.25; small_len];
        let mut small_out = vec![77i64; small_len];
        let ran_small = decode_batch(
            BatchFamily::Zn,
            4,
            &small_points,
            &mut small_out,
            &mut scratch,
        );
        assert!(!ran_small);
        assert!(small_out.iter().all(|&v| v == 77));

        let valid_len = 4 * DISPATCH_MIN_VECTORS;
        for bad_idx in [0, 7, valid_len - 1] {
            for poison in [
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                COORD_LIMIT + 1.0,
                -(COORD_LIMIT + 1.0),
            ] {
                let mut points = vec![0.25; valid_len];
                points[bad_idx] = poison;
                let mut out = vec![99i64; valid_len];
                let ran = decode_batch(BatchFamily::DnPlus, 4, &points, &mut out, &mut scratch);
                assert!(!ran);
                assert!(out.iter().all(|&v| v == 99));
            }
        }
    }

    #[test]
    fn dnplus_and_dn_dispatched_paths_match_per_vector_at_coord_limit() {
        let dim = 4usize;
        let vectors = DISPATCH_MIN_VECTORS + 4;
        let mut points = Vec::with_capacity(dim * vectors);
        points.extend_from_slice(&[-COORD_LIMIT; 4]);
        points.extend_from_slice(&[
            -COORD_LIMIT,
            -COORD_LIMIT + 0.5,
            -COORD_LIMIT + 0.5,
            -COORD_LIMIT + 0.5,
        ]);
        points.extend_from_slice(&[
            COORD_LIMIT,
            COORD_LIMIT - 0.5,
            COORD_LIMIT - 0.5,
            COORD_LIMIT - 0.5,
        ]);
        points.extend_from_slice(&[
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT - 0.5,
            COORD_LIMIT - 0.5,
        ]);
        for v in 4..vectors {
            let base = f64::from(u32::try_from(v).unwrap()) * 0.25 - 1.5;
            points.extend_from_slice(&[base, base + 0.5, -base, -0.5]);
        }

        let mut scratch = Scratch::new(dim);
        let zn = Zn::new(dim).unwrap();
        let dn = Dn::new(dim).unwrap();
        let dnp = DnPlus::new(dim).unwrap();
        let cases: [(BatchFamily, &dyn Quantizer); 3] = [
            (BatchFamily::Zn, &zn),
            (BatchFamily::Dn, &dn),
            (BatchFamily::DnPlus, &dnp),
        ];
        for (family, q) in cases {
            let mut want = vec![0i64; points.len()];
            for (src, dst) in points.chunks_exact(dim).zip(want.chunks_exact_mut(dim)) {
                q.nearest(src, dst, &mut scratch).unwrap();
            }

            let mut scalar_out = vec![0i64; points.len()];
            dispatch_scalar(family, dim, &points, &mut scalar_out, &mut scratch);
            assert_eq!(scalar_out, want, "dispatch_scalar {family:?}");

            let mut batch_out = vec![0i64; points.len()];
            let ran = decode_batch(family, dim, &points, &mut batch_out, &mut scratch);
            assert!(ran, "decode_batch {family:?}");
            assert_eq!(batch_out, want, "decode_batch {family:?}");
        }
    }

    #[cfg(feature = "internals")]
    #[test]
    fn route_telemetry_and_internals_facade_work() {
        use crate::internals::kernel::round_plane_scalar as facade_round_plane_scalar;
        use crate::internals::kernel::{BatchRoute, DISPATCH_MIN_VECTORS as FACADE_MIN_VECTORS};
        use crate::internals::kernel::{last_route, reset_last_route, resolved_backend_name};
        use crate::{An, nearest_batch};

        assert_eq!(FACADE_MIN_VECTORS, DISPATCH_MIN_VECTORS);
        reset_last_route();
        assert_eq!(last_route(), None);

        let zn = Zn::new(4).unwrap();
        let mut scratch = Scratch::new(4);

        let small_points = vec![0.5; 4 * (DISPATCH_MIN_VECTORS - 1)];
        let mut small_out = vec![0i64; small_points.len()];
        nearest_batch(&zn, &small_points, &mut small_out, &mut scratch).unwrap();
        assert_eq!(last_route(), Some(BatchRoute::PerVectorFallback));

        let large_points = vec![0.5; 4 * DISPATCH_MIN_VECTORS];
        let mut large_out = vec![0i64; large_points.len()];
        nearest_batch(&zn, &large_points, &mut large_out, &mut scratch).unwrap();
        let backend_name = resolved_backend_name();
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let expected_route = {
            use archmage::SimdToken as _;
            match backend_name {
                #[cfg(feature = "simd512")]
                "v4" if archmage::X64V4Token::summon().is_some() => BatchRoute::Avx512,
                "v3_gfni_crypto" | "v3" if archmage::X64V3Token::summon().is_some() => {
                    BatchRoute::Avx2
                }
                "scalar" => BatchRoute::Scalar,
                _ => panic!("unexpected resolved backend {backend_name:?}"),
            }
        };
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let expected_route = {
            assert_eq!(backend_name, "scalar");
            BatchRoute::Scalar
        };
        assert_eq!(last_route(), Some(expected_route));

        let mut bad_points = large_points.clone();
        bad_points[5] = f64::NAN;
        let mut bad_out = vec![0i64; bad_points.len()];
        assert!(nearest_batch(&zn, &bad_points, &mut bad_out, &mut scratch).is_err());
        assert_eq!(last_route(), Some(BatchRoute::PerVectorFallback));

        let an = An::new(3).unwrap();
        nearest_batch(&an, &large_points, &mut large_out, &mut scratch).unwrap();
        assert_eq!(last_route(), Some(BatchRoute::PerVectorFallback));

        reset_last_route();
        assert_eq!(last_route(), None);

        let mut scalar_ref = vec![0i64; large_points.len()];
        facade_round_plane_scalar(&large_points, &mut scalar_ref);
        assert!(scalar_ref.iter().all(|&v| v == 1));

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V3Token::summon() {
                let mut avx2_out = vec![0i64; large_points.len()];
                crate::internals::kernel::round_plane_avx2(token, &large_points, &mut avx2_out);
                assert_eq!(avx2_out, scalar_ref);
            }
        }
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V4Token::summon() {
                let mut avx512_out = vec![0i64; large_points.len()];
                crate::internals::kernel::round_plane_avx512(token, &large_points, &mut avx512_out);
                assert_eq!(avx512_out, scalar_ref);
            }
        }
    }
}
