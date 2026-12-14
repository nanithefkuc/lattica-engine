//! Runtime-dispatched decode kernels over layouts owned by `lattice-engine`.
//!
//! `lattice-engine` owns the flat batch-decode layout of [`crate::nearest_batch`]:
//! `points` and `out` are contiguous, strided by the lattice dimension. Because
//! the engine owns that layout while `lattica` owns matrix-transform layouts,
//! the batch decode kernels live here. Selection is single-source through
//! `simdispatch`; `archmage` supplies the safe capability token for the tier
//! already selected.
//!
//! # Bit-identity is structural
//!
//! The kernel never changes an operation, only who executes it. The rounding
//! pass uses truncation toward zero, one exact subtraction, and two exact
//! comparisons — the same four-operation set as `crate::round_away`, so every
//! element computes the identical integer regardless of which lane it lands in.
//! AVX2 has no packed `f64 -> i64` convert, so lane values convert through an
//! exact per-tile scalar cast on integer-valued doubles. For `DnPlus`, the
//! shifted plane evaluates `v - 0.5` and patches `v == -COORD_LIMIT` to match
//! `crate::closed::round_away_shifted` bit-for-bit, while per-vector fixups and
//! coset squared distances reuse the shared `crate::closed` helpers on
//! `points` in ascending coordinate order. There is no FMA, no reassociation,
//! and no transcendental anywhere on the path.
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

use crate::{COORD_LIMIT, Scratch};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use simdispatch::{Backend, Selection};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ENGINE_TIERS: &[Backend] = &[Backend::V3GfniCrypto, Backend::V3, Backend::Scalar];

/// Which engine-owned batch kernel a closed-form decoder maps to.
///
/// The variant names the lattice family, not the kernel implementation: the
/// same family runs on the dispatched SIMD kernel, the flat scalar kernel, or
/// the caller's per-vector loop, with bit-identical results on all three.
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
        if matches!(backend(), Backend::V3GfniCrypto | Backend::V3) {
            use archmage::SimdToken;
            // Selection remains simdispatch's single source of policy. Summon
            // only materializes archmage's safe capability token for the tier
            // already selected; it never chooses or upgrades a backend.
            if let Some(token) = archmage::X64V3Token::summon() {
                dispatch_simd(token, family, dim, points, out, scratch);
                #[cfg(feature = "internals")]
                note_route(BatchRoute::Avx2);
                return true;
            }
        }
    }

    dispatch_scalar(family, dim, points, out, scratch);
    #[cfg(feature = "internals")]
    note_route(BatchRoute::Scalar);
    true
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn dispatch_simd(
    token: archmage::X64V3Token,
    family: BatchFamily,
    dim: usize,
    points: &[f64],
    out: &mut [i64],
    scratch: &mut Scratch,
) {
    match family {
        BatchFamily::Zn => x86::round_plane_avx2(token, points, out),
        BatchFamily::Dn => {
            x86::round_plane_avx2(token, points, out);
            fixup_all_dn(dim, points, out);
        }
        BatchFamily::DnPlus => {
            let (shifted, alt) = batch_planes(points.len(), scratch);
            build_shifted_plane(points, shifted);
            x86::round_plane_avx2(token, points, out);
            x86::round_plane_avx2(token, shifted, alt);
            patch_shifted_neg_limit(points, alt);
            fixup_all_dnplus(dim, points, out, alt);
        }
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
            let (shifted, alt) = batch_planes(points.len(), scratch);
            build_shifted_plane(points, shifted);
            round_plane_scalar(points, out);
            round_plane_scalar(shifted, alt);
            patch_shifted_neg_limit(points, alt);
            fixup_all_dnplus(dim, points, out, alt);
        }
    }
}

/// Grows the batch planes to `len` and returns the `x - ½` input plane and
/// the shifted-coset output plane. The first call allocates; a warm scratch
/// never does.
fn batch_planes(len: usize, scratch: &mut Scratch) -> (&mut [f64], &mut [i64]) {
    scratch.ensure_batch(len);
    let Scratch { shifted, alt, .. } = scratch;
    (&mut shifted[..len], &mut alt[..len])
}

/// Writes `x - ½` elementwise: one exact subtraction per coordinate.
fn build_shifted_plane(points: &[f64], shifted: &mut [f64]) {
    for (dst, &v) in shifted.iter_mut().zip(points) {
        *dst = v - 0.5;
    }
}

/// Fixes the shifted rounding output at `-COORD_LIMIT` (`-2^52`), where
/// `v - 0.5` rounds back to `-2^52` in binary64 whereas `-2^52 - 0.5` rounds
/// away from zero to `-2^52 - 1`.
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
fn patch_shifted_neg_limit(points: &[f64], alt: &mut [i64]) {
    let expected = -(COORD_LIMIT as i64) - 1;
    for (&v, dst) in points.iter().zip(alt.iter_mut()) {
        if v == -COORD_LIMIT {
            *dst = expected;
        }
    }
}

/// Applies the `D_n` parity fixup to every rounded vector of the batch.
fn fixup_all_dn(dim: usize, points: &[f64], out: &mut [i64]) {
    for (x, o) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        crate::closed::fixup_dn_with_offset(x, o, 0.0);
    }
}

/// Applies the `D_n^+` selection to every vector: the `D_n` fixup on both
/// cosets, the two coset distances in coordinate order, and the strict-`<`
/// preference for the `D_n` coset on a tie.
fn fixup_all_dnplus(dim: usize, points: &[f64], base: &mut [i64], alt: &mut [i64]) {
    for ((x, b), a) in points
        .chunks_exact(dim)
        .zip(base.chunks_exact_mut(dim))
        .zip(alt.chunks_exact_mut(dim))
    {
        crate::closed::fixup_dn_with_offset(x, b, 0.0);
        crate::closed::fixup_dn_with_offset(x, a, 0.5);

        let plain = crate::closed::distance_sq_with_offset(x, b, 0.0);
        let shifted_distance = crate::closed::distance_sq_with_offset(x, a, 0.5);

        // Strict `<` prefers the D_n coset on a tie.
        if shifted_distance < plain {
            for (dst, &v) in b.iter_mut().zip(a.iter()) {
                *dst = 2 * v + 1;
            }
        } else {
            for dst in b.iter_mut() {
                *dst *= 2;
            }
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
            assert!(matches!(backend_name, "v3_gfni_crypto" | "v3" | "scalar"));
            if backend_name != "scalar" && archmage::X64V3Token::summon().is_some() {
                BatchRoute::Avx2
            } else {
                BatchRoute::Scalar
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
    }
}
