//! Reduction modulo a lattice, and lattices scaled by an integer.

// The scale and factor conversions are on small positive integers, and the
// coordinate conversions are on values already validated against COORD_LIMIT.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use crate::{DecodeError, Quantizer, Scratch, validate, validate_coords, validate_lengths};
use lattica::error::{LatticeError, Op, RangeError};

/// `x mod Λ = x - Q_Λ(x)`, the quantization error.
///
/// The result is the representative of `x + Λ` inside the fundamental Voronoi
/// region of `Λ`, so `mod Λ` is exactly "throw away the lattice point and keep
/// what is left". It is the shaping operation of a nested lattice code and the
/// error term of a lattice quantizer, which are the same object viewed from two
/// ends.
///
/// # Translation invariance holds up to ties
///
/// `(x + λ) mod Λ == x mod Λ` for `λ ∈ Λ` — *except* when `x` lies on a Voronoi
/// boundary. There the two computations may return different, equidistant
/// nearest points, because the tie rules are index-based and the `D_n^+` coset
/// preference is not symmetric under a glue-vector shift. The invariant that
/// always holds is the weaker and more fundamental one: **the distance to the
/// lattice is translation-invariant**, so the two residuals differ by a lattice
/// vector and have equal norm.
///
/// A codec that assumes exact equality will be wrong on a measure-zero set of
/// inputs — which, with quantized or structured inputs, is not as rare as
/// "measure zero" suggests. Compare energies, not coordinates.
///
/// The same caveat applies to negation; see the crate documentation.
///
/// # Errors
///
/// As [`Quantizer::nearest`], plus [`DecodeError::LengthMismatch`] if `out` is
/// not the lattice's dimension, and [`DecodeError::InvalidScale`] if
/// [`Quantizer::scale`] is not positive. `out` is untouched on failure.
///
/// # Examples
///
/// ```
/// use lattica_engine::{Scratch, Zn, mod_lattice};
///
/// let q = Zn::new(2).unwrap();
/// let mut scratch = Scratch::new(2);
/// let mut out = [0.0f64; 2];
///
/// mod_lattice(&q, &[3.25, -1.75], &mut out, &mut scratch).unwrap();
/// assert_eq!(out, [0.25, 0.25]);
/// ```
pub fn mod_lattice<Q: Quantizer + ?Sized>(
    q: &Q,
    x: &[f64],
    out: &mut [f64],
    scratch: &mut Scratch,
) -> Result<(), DecodeError> {
    let dim = q.dim();
    validate_lengths(x.len(), out.len(), dim)?;
    let scale = q.scale();
    if scale <= 0 {
        return Err(DecodeError::InvalidScale { scale });
    }

    // Borrow a reusable integer buffer from the scratch pool so nested
    // decoders can still take `&mut Scratch` without aliasing or reallocating.
    let mut point = scratch.take_i64_buf(dim);
    let result = q.nearest(x, &mut point[..dim], scratch);
    if result.is_ok() {
        let scale = scale as f64;
        for ((dst, &xi), &vi) in out.iter_mut().zip(x).zip(&point[..dim]) {
            *dst = xi - vi as f64 / scale;
        }
    }
    scratch.return_i64_buf(point);
    result
}

/// Dithered reduction: `((x + dither) mod Λ) - dither = x - Q_Λ(x + dither)`.
///
/// Returns the subtracted quantization error `x - Q_Λ(x + d)`, distinguishing
/// it from `(x + d) mod Λ` (the uniform Voronoi sample used when transmitting a
/// dithered lattice codeword).
///
/// # Errors
///
/// As [`mod_lattice`], plus [`DecodeError::LengthMismatch`] if `dither` is not
/// the lattice's dimension, [`DecodeError::NonFinite`] if any `dither` entry
/// is NaN or infinite, and [`DecodeError::CoordinateOutOfRange`] if
/// `x + dither` exceeds [`crate::COORD_LIMIT`].
pub fn mod_lattice_dithered<Q: Quantizer + ?Sized>(
    q: &Q,
    x: &[f64],
    dither: &[f64],
    out: &mut [f64],
    scratch: &mut Scratch,
) -> Result<(), DecodeError> {
    let dim = q.dim();
    validate_lengths(x.len(), out.len(), dim)?;
    if dither.len() != dim {
        return Err(DecodeError::LengthMismatch {
            expected: dim,
            found: dither.len(),
        });
    }
    validate_coords(x)?;
    for (index, &di) in dither.iter().enumerate() {
        if !di.is_finite() {
            return Err(DecodeError::NonFinite { index });
        }
    }

    let mut shifted = scratch.take_f64_buf(dim);
    for ((dst, &xi), &di) in shifted[..dim].iter_mut().zip(x).zip(dither) {
        *dst = xi + di;
    }
    let result = mod_lattice(q, &shifted[..dim], out, scratch);
    scratch.return_f64_buf(shifted);
    result?;

    for (dst, &di) in out.iter_mut().zip(dither) {
        *dst -= di;
    }
    Ok(())
}

/// The lattice `k·Λ`, for a positive integer `k`.
///
/// `Q_{kΛ}(x) = k · Q_Λ(x/k)`, so a scaled lattice needs no new decoder. This
/// is how the shaping lattice of a self-similar nested code is built: the
/// coding lattice is `Λ` and the shaping lattice is `k·Λ`, giving a codebook of
/// `k^n` points.
///
/// # Exactness
///
/// The division by `k` is the one operation in the decoders that is not exact
/// for every input. When `k` is a power of two it is exact in normal binary64
/// arithmetic; otherwise the quotient is correctly rounded, which is still
/// bit-identical on every platform but is no longer the same as decoding
/// against the true scaled lattice at distances below one ulp. Prefer a power
/// of two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scaled<Q> {
    inner: Q,
    factor: i64,
}

impl<Q: Quantizer> Scaled<Q> {
    /// Builds the decoder for `factor · Λ`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::InvalidScale`] if `factor` is not positive.
    pub fn new(inner: Q, factor: i64) -> Result<Self, LatticeError> {
        if factor <= 0 {
            return Err(LatticeError::InvalidScale);
        }
        Ok(Self { inner, factor })
    }

    /// The scaling factor.
    #[must_use]
    pub const fn factor(&self) -> i64 {
        self.factor
    }

    /// The lattice being scaled.
    #[must_use]
    pub const fn inner(&self) -> &Q {
        &self.inner
    }
}

impl<Q: Quantizer> Quantizer for Scaled<Q> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn scale(&self) -> i64 {
        self.inner.scale()
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let dim = self.dim();
        validate(x, out, dim)?;

        let factor = self.factor as f64;
        let mut divided = scratch.take_f64_buf(dim);
        for (dst, &xi) in divided[..dim].iter_mut().zip(x) {
            *dst = xi / factor;
        }
        let mut staged = scratch.take_i64_buf(dim);
        let result = self
            .inner
            .nearest(&divided[..dim], &mut staged[..dim], scratch);
        scratch.return_f64_buf(divided);
        if let Err(err) = result {
            scratch.return_i64_buf(staged);
            return Err(err);
        }

        for slot in &mut staged[..dim] {
            let Some(scaled) = slot.checked_mul(self.factor) else {
                scratch.return_i64_buf(staged);
                return Err(DecodeError::Range(RangeError::Overflow {
                    op: Op::Mul,
                    width_bits: 64,
                }));
            };
            *slot = scaled;
        }
        out.copy_from_slice(&staged[..dim]);
        scratch.return_i64_buf(staged);
        Ok(())
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let dim = self.dim();
        crate::validate_batch_lengths(dim, points.len(), out.len())?;
        if self.factor == 1 {
            return self.inner.nearest_batch(points, out, scratch);
        }
        if crate::kernel::decode_scaled_batch(&self.inner, self.factor, dim, points, out, scratch) {
            return Ok(());
        }
        crate::nearest_batch_per_vector(self, points, out, scratch)
    }
}

#[cfg(test)]
mod tests {
    // Residuals of dyadic inputs are exact, so `==` is the right assertion.
    #![allow(clippy::float_cmp)]
    use super::{Scaled, mod_lattice, mod_lattice_dithered};
    use crate::{COORD_LIMIT, DecodeError, Dn, Quantizer, Scratch, Zn, e8};
    use lattica::error::{LatticeError, Op, RangeError};

    struct MockQuantizer {
        scale: i64,
        coords: [i64; 2],
    }

    impl Quantizer for MockQuantizer {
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
            crate::validate(x, out, 2)?;
            out.copy_from_slice(&self.coords);
            Ok(())
        }
    }

    #[test]
    fn reduction_lands_in_the_voronoi_region() {
        // The defining property: the residual quantizes to the origin.
        let q = Dn::new(6).unwrap();
        let mut scratch = Scratch::new(6);
        let mut residual = [0.0f64; 6];
        let mut point = [0i64; 6];
        for k in -20..=20 {
            let x: Vec<f64> = (0..6)
                .map(|i| f64::from(k) * 0.37 + f64::from(i) * 1.9)
                .collect();
            mod_lattice(&q, &x, &mut residual, &mut scratch).unwrap();
            q.nearest(&residual, &mut point, &mut scratch).unwrap();
            assert_eq!(point, [0; 6], "residual {residual:?} left the cell");
        }
    }

    #[test]
    fn reduction_is_idempotent_and_shift_invariant() {
        let q = e8();
        let mut scratch = Scratch::new(8);
        let (mut once, mut twice) = ([0.0f64; 8], [0.0f64; 8]);
        for k in -10..=10 {
            let x: Vec<f64> = (0..8)
                .map(|i| f64::from(k) * 0.61 + f64::from(i) * 0.43)
                .collect();
            mod_lattice(&q, &x, &mut once, &mut scratch).unwrap();
            mod_lattice(&q, &once.clone(), &mut twice, &mut scratch).unwrap();
            assert_eq!(once, twice, "mod is not idempotent");

            // Adding a lattice vector -- here the all-halves glue vector of
            // E_8, doubled to (1,...,1) -- must not change the residual.
            let shifted: Vec<f64> = x.iter().map(|v| v + 0.5).collect();
            let mut moved = [0.0f64; 8];
            mod_lattice(&q, &shifted, &mut moved, &mut scratch).unwrap();
            for i in 0..8 {
                assert!(
                    (moved[i] - (once[i] + 0.5)).abs() < 1e-12
                        || (moved[i] - (once[i] - 0.5)).abs() < 1e-12
                        || (moved[i] - once[i]).abs() < 1e-12
                );
            }
        }
    }

    #[test]
    fn mod_lattice_checks_scale_and_supports_scales_above_i32_max() {
        let mut scratch = Scratch::new(2);
        let mut out = [99.0f64; 2];

        let zero_scale = MockQuantizer {
            scale: 0,
            coords: [0, 0],
        };
        assert_eq!(
            mod_lattice(&zero_scale, &[1.0, 2.0], &mut out, &mut scratch),
            Err(DecodeError::InvalidScale { scale: 0 })
        );
        assert_eq!(out, [99.0, 99.0]);

        let neg_scale = MockQuantizer {
            scale: -3,
            coords: [0, 0],
        };
        assert_eq!(
            mod_lattice(&neg_scale, &[1.0, 2.0], &mut out, &mut scratch),
            Err(DecodeError::InvalidScale { scale: -3 })
        );
        assert_eq!(out, [99.0, 99.0]);

        let wide = i64::from(i32::MAX) + 1;
        let wide_scale = MockQuantizer {
            scale: wide,
            coords: [wide, -wide],
        };
        mod_lattice(&wide_scale, &[1.25, -0.75], &mut out, &mut scratch).unwrap();
        assert_eq!(out, [0.25, 0.25]);
    }

    #[test]
    fn dithering_cancels_exactly_when_the_dither_is_zero() {
        let q = Zn::new(3).unwrap();
        let mut scratch = Scratch::new(3);
        let (mut plain, mut dithered) = ([0.0f64; 3], [0.0f64; 3]);
        let x = [1.3, -2.7, 0.1];
        mod_lattice(&q, &x, &mut plain, &mut scratch).unwrap();
        mod_lattice_dithered(&q, &x, &[0.0; 3], &mut dithered, &mut scratch).unwrap();
        assert_eq!(plain, dithered);
    }

    #[test]
    fn dithering_computes_subtracted_error_and_validates_inputs() {
        let q = Zn::new(2).unwrap();
        let mut scratch = Scratch::new(2);
        let mut out = [42.0f64; 2];

        mod_lattice_dithered(&q, &[1.25, -0.75], &[0.5, 0.25], &mut out, &mut scratch).unwrap();
        // `Q([1.75, -0.5]) = [2, -1]`, so `x - Q(x + d) = [-0.75, 0.25]`.
        assert_eq!(out, [-0.75, 0.25]);

        let mut untouched = [42.0f64; 2];
        assert_eq!(
            mod_lattice_dithered(&q, &[1.0, 2.0], &[0.0], &mut untouched, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 2,
                found: 1,
            })
        );
        assert_eq!(untouched, [42.0, 42.0]);

        assert_eq!(
            mod_lattice_dithered(
                &q,
                &[COORD_LIMIT * 2.0, 0.0],
                &[-COORD_LIMIT * 2.0, 0.0],
                &mut untouched,
                &mut scratch,
            ),
            Err(DecodeError::CoordinateOutOfRange { index: 0 })
        );
        assert_eq!(untouched, [42.0, 42.0]);

        assert_eq!(
            mod_lattice_dithered(
                &q,
                &[1.0, f64::NAN],
                &[0.0, 0.0],
                &mut untouched,
                &mut scratch,
            ),
            Err(DecodeError::NonFinite { index: 1 })
        );
        assert_eq!(untouched, [42.0, 42.0]);

        assert_eq!(
            mod_lattice_dithered(
                &q,
                &[1.0, 2.0],
                &[0.0, f64::INFINITY],
                &mut untouched,
                &mut scratch,
            ),
            Err(DecodeError::NonFinite { index: 1 })
        );
        assert_eq!(untouched, [42.0, 42.0]);

        assert_eq!(
            mod_lattice_dithered(
                &q,
                &[COORD_LIMIT, 0.0],
                &[COORD_LIMIT, 0.0],
                &mut untouched,
                &mut scratch,
            ),
            Err(DecodeError::CoordinateOutOfRange { index: 0 })
        );
        assert_eq!(untouched, [42.0, 42.0]);
    }

    #[test]
    fn a_scaled_lattice_decodes_to_multiples() {
        let q = Scaled::new(Zn::new(3).unwrap(), 4).unwrap();
        let mut scratch = Scratch::new(3);
        let mut out = [0i64; 3];
        q.nearest(&[1.9, 6.1, -2.1], &mut out, &mut scratch)
            .unwrap();
        assert_eq!(out, [0, 8, -4]);
        assert!(out.iter().all(|v| v % 4 == 0));
    }

    #[test]
    fn scaling_by_one_changes_nothing() {
        let plain = Dn::new(4).unwrap();
        let scaled = Scaled::new(plain, 1).unwrap();
        let mut scratch = Scratch::new(4);
        let (mut a, mut b) = ([0i64; 4], [0i64; 4]);
        let x = [0.4, -1.3, 2.2, 0.9];
        plain.nearest(&x, &mut a, &mut scratch).unwrap();
        scaled.nearest(&x, &mut b, &mut scratch).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn a_non_positive_factor_is_rejected() {
        assert_eq!(
            Scaled::new(Zn::new(2).unwrap(), 0),
            Err(LatticeError::InvalidScale)
        );
        assert_eq!(
            Scaled::new(Zn::new(2).unwrap(), -3),
            Err(LatticeError::InvalidScale)
        );
    }

    #[test]
    fn scaled_validates_before_division_and_keeps_out_untouched_on_overflow() {
        let q = Scaled::new(Zn::new(2).unwrap(), 4).unwrap();
        let mut scratch = Scratch::new(2);
        let mut out = [55i64; 2];

        assert_eq!(
            q.nearest(&[COORD_LIMIT * 2.0, 0.0], &mut out, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 0 })
        );
        assert_eq!(out, [55, 55]);

        let overflowing = Scaled::new(
            MockQuantizer {
                scale: 1,
                coords: [1, i64::MAX],
            },
            2,
        )
        .unwrap();
        assert_eq!(
            overflowing.nearest(&[1.0, 2.0], &mut out, &mut scratch),
            Err(DecodeError::Range(RangeError::Overflow {
                op: Op::Mul,
                width_bits: 64,
            }))
        );
        assert_eq!(out, [55, 55]);
    }

    #[test]
    fn nested_scaled_and_dithered_mod_lattice_share_scratch_cleanly() {
        let nested = Scaled::new(Scaled::new(Zn::new(2).unwrap(), 2).unwrap(), 3).unwrap();
        let mut scratch = Scratch::default();
        let mut out = [0i64; 2];
        nested
            .nearest(&[5.9, -6.1], &mut out, &mut scratch)
            .unwrap();
        assert_eq!(out, [6, -6]);

        let mut residual = [0.0f64; 2];
        mod_lattice_dithered(
            &nested,
            &[5.75, -6.25],
            &[0.5, -0.25],
            &mut residual,
            &mut scratch,
        )
        .unwrap();
        // `x + d = [6.25, -6.5]`, `Q_{6 Z^2}([6.25, -6.5]) = [6, -6]`.
        assert_eq!(residual, [-0.25, -0.25]);
    }
}
