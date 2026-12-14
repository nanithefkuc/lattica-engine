//! Lattice-point decisions: closest-vector, sphere, and maximum-likelihood
//! decoding over the lattices [`lattica`] represents.
//!
//! # The boundary with `lattica`
//!
//! `lattica` computes facts about a lattice — representation, exact integer
//! linear algebra, orthogonalization, reduction, named constructions,
//! structural enumeration. This crate decides points on it: every entry point
//! receives a real target (or a code seam) and either selects a lattice point
//! — nearest, listed, or provably maximum-likelihood — or reports why it
//! cannot. [`closed`] has the `O(n)` closed-form decoders for the classical
//! families, [`babai`] the bounded-work approximations, [`enumerate`] the
//! budgeted Schnorr–Euchner searches, [`highdim`] the exact `BW_16` and
//! Leech maximum-likelihood decoders, [`modulo`] the quantization-error side,
//! and [`construction`] decodes Construction A lattices through the caller's
//! code.
//!
//! # Floating-point arithmetic and determinism
//!
//! The input is a received vector — a genuinely real quantity — and the
//! output is an exact lattice point, returned as scaled integers. That makes
//! this the crate where `f64` is the right type, and the only place in the
//! lattice family where cross-platform agreement depends on IEEE-754
//! floating-point semantics rather than pure integer arithmetic.
//!
//! Every decision path preserves fixed scalar operation ordering, with no
//! fused multiply-add (`mul_add`), no reassociation, and no transcendental
//! functions on lattice-point decisions:
//!
//! - [`Zn`] and [`Dn`] decisions use only truncation toward zero, exact
//!   subtraction, addition, comparison, and integer parity.
//! - [`An`] projects onto the sum-zero hyperplane via split integer/residual
//!   averaging before ordering residuals.
//! - [`DnPlus`] evaluates both cosets and compares squared Euclidean
//!   distances in ascending coordinate order.
//! - [`Enumerator`] and [`PreparedEnumerator`] run deterministic binary64
//!   Schnorr–Euchner tree search over exact fraction-free GSO factors converted
//!   to `f64` at preparation; [`ConstructionA`] computes per-symbol squared
//!   errors by modular distance reduction.
//!
//! What floating point does *not* buy is exactness of real-number geometry:
//! two lattice points whose distances to `x` differ by less than one ulp are
//! ordered by the deterministic binary64 arithmetic rather than arbitrary
//! precision. For [`Zn`], [`Dn`], [`An`], and [`DnPlus`] at binary64 inputs
//! bounded by [`COORD_LIMIT`], that determinism is cross-platform bit-identical.
//!
//! # Tie rules are format
//!
//! Two peers decoding the same boundary point must return the same lattice
//! point, so the tie rules on the closed-form decoders are specified, not
//! incidental:
//!
//! - **Rounding tie.** `x = k + 0.5` rounds *away from zero*, matching `-f(x)`
//!   for coordinatewise rounding `f(-x)`.
//! - **Worst-coordinate tie.** When several coordinates are equally far from
//!   an integer, the lowest index wins.
//! - **Coset tie.** [`DnPlus`] prefers the `D_n` coset when the two
//!   candidates are equidistant.
//!
//! Changing any of these is a format break, not a refactor.
//!
//! # Example
//!
//! ```
//! use lattice_engine::{Quantizer, Scratch, Zn};
//!
//! let q = Zn::new(4).unwrap();
//! let mut scratch = Scratch::new(4);
//! let mut out = [0i64; 4];
//! q.nearest(&[0.4, -0.6, 1.5, -2.5], &mut out, &mut scratch).unwrap();
//! // Half-way values round away from zero.
//! assert_eq!(out, [0, -1, 2, -3]);
//! # Ok::<(), lattice_engine::DecodeError>(())
//! ```

#![forbid(unsafe_code)]
pub mod babai;
pub mod closed;
pub mod construction;
pub mod enumerate;
pub mod error;
pub mod highdim;
mod kernel;
pub mod modulo;

#[cfg(feature = "internals")]
pub mod internals;

pub use closed::{An, Dn, DnPlus, Zn, e8, round_nearest, round_nearest_flipped};
pub use construction::{CodeMembership, ConstructionA};
pub use enumerate::{
    EnumerationScratch, Enumerator, ListPoint, PreparedEnumerationScratch, PreparedEnumerator,
};
pub use error::{DecodeError, PrepareError};
pub use highdim::{AmbientScratch, BarnesWall16, Leech24};
pub use modulo::{Scaled, mod_lattice, mod_lattice_dithered};

/// Largest coordinate magnitude a decoder will accept.
///
/// Above `2^52` every `f64` is already an integer, and the doubled output of
/// [`DnPlus`] still fits `i64`. Larger finite inputs are rejected with
/// [`DecodeError::CoordinateOutOfRange`] rather than saturated.
pub const COORD_LIMIT: f64 = 4_503_599_627_370_496.0;

/// Reusable working buffers for the decoders.
///
/// Owned by the caller so that steady-state decoding allocates nothing. One
/// `Scratch` serves any decoder and composition depth at least up to its
/// warmed capacity, growing on demand.
#[derive(Debug, Clone, Default)]
pub struct Scratch {
    base: Vec<i64>,
    alt: Vec<i64>,
    delta: Vec<f64>,
    shifted: Vec<f64>,
    order: Vec<u32>,
    /// Reusable `f64` frame stack for nested wrappers (`Scaled`, dithered modulo).
    f64_frames: Vec<Vec<f64>>,
    /// Reusable `i64` frame stack for nested staging (`Scaled`, `mod_lattice`, `ConstructionA`).
    i64_frames: Vec<Vec<i64>>,
    /// Per-symbol costs, for Construction A: `q` entries per coordinate.
    pub(crate) costs: Vec<f64>,
    /// Chosen residues, for Construction A.
    pub(crate) symbols: Vec<u32>,
}

impl Scratch {
    /// Allocates buffers for lattices of dimension up to `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            base: vec![0; dim],
            alt: vec![0; dim],
            delta: vec![0.0; dim],
            shifted: vec![0.0; dim],
            order: vec![0; dim],
            f64_frames: vec![vec![0.0; dim]],
            i64_frames: vec![vec![0; dim]],
            costs: Vec::new(),
            symbols: vec![0; dim],
        }
    }

    /// Current capacity in coordinates.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.base.len()
    }

    /// Grows leaf buffers to at least `dim` if needed. A no-op once warm.
    pub(crate) fn ensure(&mut self, dim: usize) {
        if self.base.len() < dim {
            self.base.resize(dim, 0);
        }
        if self.alt.len() < dim {
            self.alt.resize(dim, 0);
        }
        if self.delta.len() < dim {
            self.delta.resize(dim, 0.0);
        }
        if self.shifted.len() < dim {
            self.shifted.resize(dim, 0.0);
        }
        if self.order.len() < dim {
            self.order.resize(dim, 0);
        }
        if self.symbols.len() < dim {
            self.symbols.resize(dim, 0);
        }
    }

    /// Grows the per-symbol cost table to `dim * symbols` entries.
    pub(crate) fn ensure_costs(&mut self, dim: usize, symbols: usize) -> Result<(), DecodeError> {
        let needed = dim
            .checked_mul(symbols)
            .ok_or(lattica::error::RangeError::Overflow {
                op: lattica::error::Op::Mul,
                width_bits: usize::BITS,
            })?;
        if self.costs.len() < needed {
            self.costs.resize(needed, 0.0);
        }
        Ok(())
    }

    /// Grows the batch planes to `len` for the decode kernels: cold calls grow
    /// once; a warm scratch never allocates.
    pub(crate) fn ensure_batch(&mut self, len: usize) {
        if self.shifted.len() < len {
            self.shifted.resize(len, 0.0);
        }
        if self.alt.len() < len {
            self.alt.resize(len, 0);
        }
    }

    /// Borrows a reusable `f64` buffer of at least `len` elements.
    pub(crate) fn take_f64_buf(&mut self, len: usize) -> Vec<f64> {
        let mut buf = self.f64_frames.pop().unwrap_or_default();
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        buf
    }

    /// Returns a borrowed `f64` buffer to the reusable pool.
    pub(crate) fn return_f64_buf(&mut self, buf: Vec<f64>) {
        self.f64_frames.push(buf);
    }

    /// Borrows a reusable `i64` buffer of at least `len` elements.
    pub(crate) fn take_i64_buf(&mut self, len: usize) -> Vec<i64> {
        let mut buf = self.i64_frames.pop().unwrap_or_default();
        if buf.len() < len {
            buf.resize(len, 0);
        }
        buf
    }

    /// Returns a borrowed `i64` buffer to the reusable pool.
    pub(crate) fn return_i64_buf(&mut self, buf: Vec<i64>) {
        self.i64_frames.push(buf);
    }
}

/// A nearest-point decoder for one lattice.
///
/// Implementors must keep [`dim`](Quantizer::dim) and [`scale`](Quantizer::scale)
/// positive and constant, honor transactional output preservation on single-point
/// rejection, and follow the prefix-preserve contract of [`nearest_batch`].
pub trait Quantizer {
    /// Dimension of the ambient space, which is the length of both the input
    /// and the output.
    fn dim(&self) -> usize;

    /// Denominator of the output coordinates.
    ///
    /// [`nearest`](Quantizer::nearest) writes `scale * v`, where `v` is the
    /// lattice point. It is 1 for lattices inside `Z^n` and 2 for
    /// [`DnPlus`], whose points are half-integers. Returning
    /// scaled integers rather than floats keeps the answer exact: a lattice
    /// point is a discrete object and should not come back as a rounding
    /// question.
    fn scale(&self) -> i64;

    /// Writes `scale * v` for the lattice point `v` nearest to `x`.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::LengthMismatch`] if either slice is not [`dim`](Quantizer::dim) long.
    /// - [`DecodeError::NonFinite`] if any coordinate is NaN or infinite.
    /// - [`DecodeError::CoordinateOutOfRange`] if any coordinate exceeds [`COORD_LIMIT`].
    ///
    /// A rejected call leaves `out` untouched.
    fn nearest(&self, x: &[f64], out: &mut [i64], scratch: &mut Scratch)
    -> Result<(), DecodeError>;

    /// Decodes a contiguous run of received vectors strided by [`dim`](Quantizer::dim).
    ///
    /// The default implementation validates batch lengths and runs the ordered
    /// per-vector loop. Implementations with a flat batch path override this
    /// while preserving bit-identical output and identical prefix-write error
    /// semantics.
    ///
    /// # Errors
    ///
    /// As [`Quantizer::nearest`], plus [`DecodeError::LengthMismatch`] if `dim`
    /// is zero, `points` is not a whole multiple of `dim`, or `points` and `out`
    /// disagree in length.
    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        nearest_batch_per_vector(self, points, out, scratch)
    }
}

/// A shared reference to a decoder is a decoder.
///
/// Lets a caller wrap a borrowed quantizer — `Scaled::new(&q, k)` — without
/// giving up ownership of the inner one.
impl<Q: Quantizer + ?Sized> Quantizer for &Q {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn scale(&self) -> i64 {
        (**self).scale()
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        (**self).nearest(x, out, scratch)
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        (**self).nearest_batch(points, out, scratch)
    }
}

/// Ordered per-vector fallback loop for [`Quantizer::nearest_batch`].
pub(crate) fn nearest_batch_per_vector<Q: Quantizer + ?Sized>(
    q: &Q,
    points: &[f64],
    out: &mut [i64],
    scratch: &mut Scratch,
) -> Result<(), DecodeError> {
    let dim = q.dim();
    validate_batch_lengths(dim, points.len(), out.len())?;
    kernel::note_per_vector_fallback();
    for (src, dst) in points.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        q.nearest(src, dst, scratch)?;
    }
    Ok(())
}

/// Nearest integer with ties away from zero, without `std` libm rounding.
///
/// Truncates toward zero, subtracts to extract the exact residual, and compares
/// against `±0.5`. Every step is exact for inputs bounded by [`COORD_LIMIT`]:
/// `v as i64` truncates exactly below `2^52`, and `v - t` is exact because the
/// result is representable.
///
/// The saturation guard protects callers such as enumeration centers that round
/// derived values before range checking: if a cast saturates at `i64::MIN` or
/// `i64::MAX`, adjusting by `±1` must not wrap.
#[inline]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
pub(crate) fn round_away(v: f64) -> i64 {
    let truncated = v as i64;
    if truncated == i64::MAX || truncated == i64::MIN {
        return truncated;
    }
    let fraction = v - truncated as f64;
    if fraction >= 0.5 {
        truncated + 1
    } else if fraction <= -0.5 {
        truncated - 1
    } else {
        truncated
    }
}

/// Checks that an input and an output slice both match the lattice dimension.
pub(crate) fn validate_lengths(input: usize, output: usize, dim: usize) -> Result<(), DecodeError> {
    if input != dim {
        return Err(DecodeError::LengthMismatch {
            expected: dim,
            found: input,
        });
    }
    if output != dim {
        return Err(DecodeError::LengthMismatch {
            expected: dim,
            found: output,
        });
    }
    Ok(())
}

/// Validates that all coordinates are finite and within [`COORD_LIMIT`].
pub(crate) fn validate_coords(x: &[f64]) -> Result<(), DecodeError> {
    for (index, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(DecodeError::NonFinite { index });
        }
        if v.abs() > COORD_LIMIT {
            return Err(DecodeError::CoordinateOutOfRange { index });
        }
    }
    Ok(())
}

/// Validates lengths and coordinate values before anything is written.
pub(crate) fn validate(x: &[f64], out: &[i64], dim: usize) -> Result<(), DecodeError> {
    validate_lengths(x.len(), out.len(), dim)?;
    validate_coords(x)
}

/// Validates dimension and batch buffer lengths for [`nearest_batch`].
pub(crate) fn validate_batch_lengths(
    dim: usize,
    points_len: usize,
    out_len: usize,
) -> Result<(), DecodeError> {
    if dim == 0 {
        return Err(DecodeError::LengthMismatch {
            expected: 1,
            found: 0,
        });
    }
    if !points_len.is_multiple_of(dim) {
        return Err(DecodeError::LengthMismatch {
            expected: points_len.div_ceil(dim) * dim,
            found: points_len,
        });
    }
    if out_len != points_len {
        return Err(DecodeError::LengthMismatch {
            expected: points_len,
            found: out_len,
        });
    }
    Ok(())
}

/// Decodes a contiguous run of received vectors.
///
/// `points` and `out` are flat and strided by `q.dim()`. A flat buffer is the
/// primitive rather than a slice of slices because it is what a vector kernel
/// can walk without a pointer chase; callers holding scattered symbols can
/// adapt on their side.
///
/// # Errors
///
/// As [`Quantizer::nearest`], plus [`DecodeError::LengthMismatch`] if the
/// buffers are not whole multiples of the dimension or disagree in length. The
/// vectors are decoded in order, so an error leaves earlier outputs written and
/// later ones untouched; the failing vector itself is not written.
pub fn nearest_batch<Q: Quantizer + ?Sized>(
    q: &Q,
    points: &[f64],
    out: &mut [i64],
    scratch: &mut Scratch,
) -> Result<(), DecodeError> {
    q.nearest_batch(points, out, scratch)
}

#[cfg(test)]
mod tests {
    use super::{COORD_LIMIT, DecodeError, Quantizer, Scratch, nearest_batch};
    use crate::closed::{Dn, Zn};

    #[test]
    fn rejected_input_leaves_the_output_untouched() {
        let q = Zn::new(3).unwrap();
        let mut scratch = Scratch::new(3);
        let mut out = [7i64; 3];

        assert_eq!(
            q.nearest(&[1.0, f64::NAN, 3.0], &mut out, &mut scratch),
            Err(DecodeError::NonFinite { index: 1 })
        );
        assert_eq!(out, [7, 7, 7]);

        assert_eq!(
            q.nearest(&[1.0, f64::INFINITY, 3.0], &mut out, &mut scratch),
            Err(DecodeError::NonFinite { index: 1 })
        );
        assert_eq!(out, [7, 7, 7]);

        assert_eq!(
            q.nearest(&[1.0, COORD_LIMIT * 2.0, 3.0], &mut out, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 1 })
        );
        assert_eq!(out, [7, 7, 7]);

        assert_eq!(
            q.nearest(&[1.0, 2.0], &mut out, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 3,
                found: 2
            })
        );
        assert_eq!(out, [7, 7, 7]);
    }

    #[test]
    fn scratch_grows_once_and_then_stays_put() {
        // `Zn` needs no scratch at all; `Dn` does.
        let mut scratch = Scratch::default();
        assert_eq!(scratch.capacity(), 0);
        let q = Dn::new(4).unwrap();
        let mut out = [0i64; 4];
        q.nearest(&[0.1, 0.2, 0.3, 0.4], &mut out, &mut scratch)
            .unwrap();
        assert!(scratch.capacity() >= 4);
        let grown = scratch.capacity();
        q.nearest(&[0.9, 0.8, 0.7, 0.6], &mut out, &mut scratch)
            .unwrap();
        assert_eq!(scratch.capacity(), grown);
    }

    #[test]
    fn batch_matches_the_single_point_path() {
        let q = Zn::new(2).unwrap();
        let mut scratch = Scratch::new(2);
        let points = [0.4, -0.6, 1.5, 2.5, -1.5, -2.5];
        let mut batched = [0i64; 6];
        nearest_batch(&q, &points, &mut batched, &mut scratch).unwrap();

        let mut single = [0i64; 6];
        for (src, dst) in points
            .as_chunks::<2>()
            .0
            .iter()
            .zip(single.as_chunks_mut::<2>().0.iter_mut())
        {
            q.nearest(src, dst, &mut scratch).unwrap();
        }
        assert_eq!(batched, single);
        // Half-way values round away from zero.
        assert_eq!(batched, [0, -1, 2, 3, -2, -3]);
    }

    #[test]
    fn a_ragged_batch_is_rejected_with_exact_lengths() {
        let q = Zn::new(2).unwrap();
        let mut scratch = Scratch::new(2);
        let mut out = [0i64; 3];
        assert_eq!(
            nearest_batch(&q, &[1.0, 2.0, 3.0], &mut out, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 4,
                found: 3
            })
        );
        assert_eq!(
            nearest_batch(&q, &[1.0, 2.0], &mut out, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 2,
                found: 3
            })
        );
    }
}
