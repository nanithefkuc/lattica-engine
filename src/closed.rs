//! Closed-form nearest-point decoders (Conway–Sloane, 1982).
//!
//! Each decoder runs in `O(n)` time (`O(n)` expected for [`An`]) with fixed
//! scalar operation ordering — no fused multiply-add, no reassociation, and no
//! transcendental functions on lattice-point decisions. See the
//! [crate documentation](super) for why that operation set guarantees
//! cross-platform determinism.

// Casts here are `f64 -> i64` on values already validated to lie within
// `COORD_LIMIT`, where every `f64` is an exact integer well inside `i64`, and
// `i64 -> f64` on decoded coordinates of the same magnitude. Neither can lose
// information. `TryFrom` does not exist for this pair, and a fallible
// conversion on the hot path would buy nothing.
// The `&self` receivers mirror the `Quantizer` trait; taking these
// zero-cost types by value in the inherent helpers would only make the two
// shapes disagree.
#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use crate::{COORD_LIMIT, DecodeError, Quantizer, Scratch, round_away, validate};
use lattica::error::{LatticeError, Op, RangeError};

/// Conway–Sloane `f`: coordinatewise nearest integer, ties away from zero.
///
/// The tie rule makes `f(-x) == -f(x)` on coordinatewise rounding.
///
/// # Errors
///
/// [`DecodeError::LengthMismatch`] if the slices differ in length,
/// [`DecodeError::NonFinite`] for NaN or infinity, and
/// [`DecodeError::CoordinateOutOfRange`] beyond [`super::COORD_LIMIT`].
///
/// # Examples
///
/// ```
/// use lattica_engine::round_nearest;
///
/// let mut out = [0i64; 4];
/// round_nearest(&[0.5, -0.5, 1.4, -1.6], &mut out).unwrap();
/// assert_eq!(out, [1, -1, 1, -2]);
/// ```
pub fn round_nearest(x: &[f64], out: &mut [i64]) -> Result<(), DecodeError> {
    validate(x, out, x.len())?;
    for (dst, &v) in out.iter_mut().zip(x) {
        *dst = round_away(v);
    }
    Ok(())
}

/// Conway–Sloane `g`: [`round_nearest`] with the worst coordinate rounded the
/// other way.
///
/// "Worst" means furthest from an integer; ties go to the lowest index. `f` and
/// `g` differ in exactly one coordinate, by exactly one — which is the entire
/// trick behind the [`Dn`] decoder, since their coordinate sums then have
/// opposite parity.
///
/// # Errors
///
/// As [`round_nearest`].
///
/// # Examples
///
/// ```
/// use lattica_engine::{round_nearest, round_nearest_flipped};
///
/// let x = [0.5, 0.5];
/// let (mut f, mut g) = ([0i64; 2], [0i64; 2]);
/// round_nearest(&x, &mut f).unwrap();
/// round_nearest_flipped(&x, &mut g).unwrap();
///
/// // Both coordinates are equally far from an integer, so the tie goes to
/// // index 0; `f` rounded it up, so `g` rounds it down.
/// assert_eq!(f, [1, 1]);
/// assert_eq!(g, [0, 1]);
/// ```
pub fn round_nearest_flipped(x: &[f64], out: &mut [i64]) -> Result<(), DecodeError> {
    validate(x, out, x.len())?;
    if x.is_empty() {
        return Ok(());
    }
    let mut worst = 0usize;
    let mut worst_distance = -1.0f64;
    let mut worst_delta = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        let rounded = round_away(v);
        out[i] = rounded;
        let delta = v - rounded as f64;
        let distance = if delta < 0.0 { -delta } else { delta };
        // Strict `>` keeps the lowest index on a tie.
        if distance > worst_distance {
            worst_distance = distance;
            worst_delta = delta;
            worst = i;
        }
    }
    out[worst] += if worst_delta >= 0.0 { 1 } else { -1 };
    Ok(())
}

/// Nearest integer to `v - 0.5`, ties away from zero.
///
/// At `-COORD_LIMIT` (`-2^52`), `v - 0.5` rounds back to `-2^52` in binary64
/// because the ULP below `-2^52` is `1.0`, whereas the mathematical value
/// `-2^52 - 0.5` rounds away from zero to `-2^52 - 1`.
#[inline]
#[allow(clippy::float_cmp)]
pub(crate) fn round_away_shifted(v: f64) -> i64 {
    if v == -COORD_LIMIT {
        -(COORD_LIMIT as i64) - 1
    } else {
        round_away(v - 0.5)
    }
}

/// Applies the `D_n` parity fixup to an already-rounded vector `out` relative
/// to `x - offset`.
pub(crate) fn fixup_dn_with_offset(x: &[f64], out: &mut [i64], offset: f64) {
    // Parity of a sum is the exclusive-or of the low bits, which cannot
    // overflow the way an accumulating sum could.
    let mut parity = 0i64;
    for &v in out.iter() {
        parity ^= v;
    }
    if parity & 1 == 0 {
        return;
    }
    let mut worst = 0usize;
    let mut worst_distance = -1.0f64;
    let mut worst_delta = 0.0f64;
    for (i, (&xi, &vi)) in x.iter().zip(out.iter()).enumerate() {
        let delta = (xi - vi as f64) - offset;
        let distance = if delta < 0.0 { -delta } else { delta };
        // Strict `>` keeps the lowest index on a tie.
        if distance > worst_distance {
            worst_distance = distance;
            worst_delta = delta;
            worst = i;
        }
    }
    out[worst] += if worst_delta >= 0.0 { 1 } else { -1 };
}

/// The `D_n` decoder proper, over caller-provided buffers.
///
/// Computes `f(x)`, and if its coordinate sum is odd replaces it with `g(x)`.
/// Exactly one of the two has an even sum, because they differ by one in a
/// single coordinate.
fn decode_dn(x: &[f64], out: &mut [i64]) {
    for (dst, &v) in out.iter_mut().zip(x) {
        *dst = round_away(v);
    }
    fixup_dn_with_offset(x, out, 0.0);
}

/// Squared distance from `x` to the integer point `v` shifted by `offset` in
/// every coordinate, accumulated in ascending coordinate order.
pub(crate) fn distance_sq_with_offset(x: &[f64], v: &[i64], offset: f64) -> f64 {
    let mut total = 0.0f64;
    for (&xi, &vi) in x.iter().zip(v) {
        let d = (xi - vi as f64) - offset;
        total += d * d;
    }
    total
}

/// The integer lattice `Z^n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Zn {
    n: usize,
}

impl Zn {
    /// Creates the decoder for `Z^n`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Degenerate`] if `n` is zero.
    pub const fn new(n: usize) -> Result<Self, LatticeError> {
        if n == 0 {
            return Err(LatticeError::Degenerate);
        }
        Ok(Self { n })
    }
}

impl Quantizer for Zn {
    fn dim(&self) -> usize {
        self.n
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
        validate(x, out, self.n)?;
        for (dst, &v) in out.iter_mut().zip(x) {
            *dst = round_away(v);
        }
        Ok(())
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        crate::validate_batch_lengths(self.dim(), points.len(), out.len())?;
        if crate::kernel::decode_batch(
            crate::kernel::BatchFamily::Zn,
            self.dim(),
            points,
            out,
            scratch,
        ) {
            return Ok(());
        }
        crate::nearest_batch_per_vector(self, points, out, scratch)
    }
}

/// The checkerboard lattice `D_n = {x ∈ Z^n : Σ x_i even}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dn {
    n: usize,
}

impl Dn {
    /// Creates the decoder for `D_n`.
    ///
    /// Requires `n >= 2` (at `n = 1`, the even-sum constraint would give `2Z`).
    /// Note that [`lattica::named::d_n`] requires `n >= 3` instead — a different
    /// bound for a different reason, since its Dynkin construction does not
    /// describe `D_2`. The decoder here is correct for every `n >= 2`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Degenerate`] if `n < 2`.
    pub const fn new(n: usize) -> Result<Self, LatticeError> {
        if n < 2 {
            return Err(LatticeError::Degenerate);
        }
        Ok(Self { n })
    }
}

impl Quantizer for Dn {
    fn dim(&self) -> usize {
        self.n
    }

    fn scale(&self) -> i64 {
        1
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        validate(x, out, self.n)?;
        scratch.ensure(self.n);
        decode_dn(x, out);
        Ok(())
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        crate::validate_batch_lengths(self.dim(), points.len(), out.len())?;
        if crate::kernel::decode_batch(
            crate::kernel::BatchFamily::Dn,
            self.dim(),
            points,
            out,
            scratch,
        ) {
            return Ok(());
        }
        crate::nearest_batch_per_vector(self, points, out, scratch)
    }
}

/// Rounds the split value `ti_shifted + adj_f` away from zero on ties and
/// returns `(rounded, residual)`.
fn round_away_split(ti_shifted: i64, adj_f: f64) -> (i64, f64) {
    let k = adj_f as i64;
    let mut rem = adj_f - k as f64;
    let mut w = ti_shifted + k;
    if w > 0 && rem < 0.0 {
        w -= 1;
        rem += 1.0;
    } else if w < 0 && rem > 0.0 {
        w += 1;
        rem -= 1.0;
    }
    if w == 0 {
        let r = round_away(rem);
        (r, rem - r as f64)
    } else if w > 0 {
        if rem >= 0.5 {
            (w + 1, rem - 1.0)
        } else {
            (w, rem)
        }
    } else if rem <= -0.5 {
        (w - 1, rem + 1.0)
    } else {
        (w, rem)
    }
}

/// The root lattice `A_n = {x ∈ Z^(n+1) : Σ x_i = 0}`, of rank `n` in ambient
/// dimension `n+1`.
///
/// The decoder projects onto the sum-zero hyperplane first. That is not an
/// optimisation but a requirement: for `x` off the hyperplane the squared
/// distance splits as `‖x - proj(x)‖² + ‖proj(x) - v‖²`, so the nearest point
/// is determined entirely by the projection, and the coordinate-adjustment step
/// below is only bounded when the coordinate sum is already near zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct An {
    rank: usize,
}

impl An {
    /// Creates the decoder for `A_n`.
    ///
    /// # Errors
    ///
    /// - [`LatticeError::Degenerate`] if `n` is zero.
    /// - [`LatticeError::Range`] with [`RangeError::Dimension`] if `n + 1`
    ///   exceeds `u32::MAX`.
    pub const fn new(n: usize) -> Result<Self, LatticeError> {
        if n == 0 {
            return Err(LatticeError::Degenerate);
        }
        let max_rank = (u32::MAX as usize) - 1;
        if n > max_rank {
            return Err(LatticeError::Range(RangeError::Dimension {
                requested: n,
                max: max_rank,
            }));
        }
        Ok(Self { rank: n })
    }

    /// Decodes using a full sort of the coordinate residuals.
    ///
    /// `O(n log n)`, and the reference implementation: [`Quantizer::nearest`]
    /// uses a linear-time selection instead, and the two are differentially
    /// tested against each other. Both resolve ties by lowest index, so they
    /// agree on every input, not merely on generic ones.
    ///
    /// # Errors
    ///
    /// As [`Quantizer::nearest`].
    #[cfg(any(test, feature = "internals"))]
    pub(crate) fn nearest_sorted(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        self.decode(x, out, scratch, true)
    }

    fn decode(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
        sorted: bool,
    ) -> Result<(), DecodeError> {
        let m = self.rank + 1;
        validate(x, out, m)?;
        scratch.ensure(m);

        let Scratch {
            base,
            delta,
            shifted,
            order,
            ..
        } = scratch;
        let (base, delta, shifted, order) = (
            &mut base[..m],
            &mut delta[..m],
            &mut shifted[..m],
            &mut order[..m],
        );

        // Project onto the sum-zero hyperplane using an exact integer sum for
        // the rounded parts and a float sum for the residuals `|f_i| <= 0.5`.
        let mut sum_int = 0i128;
        let mut sum_frac = 0.0f64;
        for (i, &v) in x.iter().enumerate() {
            let t_i = round_away(v);
            let f_i = v - t_i as f64;
            base[i] = t_i;
            shifted[i] = f_i;
            sum_int += i128::from(t_i);
            sum_frac += f_i;
        }

        let m_i128 = i128::try_from(m).map_err(|_| RangeError::Dimension {
            requested: m,
            max: u32::MAX as usize,
        })?;
        let mean_quot = sum_int / m_i128;
        let mean_rem = sum_int % m_i128;
        let frac_mean = (mean_rem as f64 + sum_frac) / m as f64;

        for i in 0..m {
            let ti_shifted = i64::try_from(i128::from(base[i]) - mean_quot).map_err(|_| {
                RangeError::Overflow {
                    op: Op::Sub,
                    width_bits: 64,
                }
            })?;
            let adj_f = shifted[i] - frac_mean;
            let (rounded, d) = round_away_split(ti_shifted, adj_f);
            base[i] = rounded;
            delta[i] = d;
        }

        let deficiency: i128 = base.iter().map(|&v| i128::from(v)).sum();
        if deficiency != 0 {
            let count =
                usize::try_from(deficiency.unsigned_abs()).map_err(|_| RangeError::Overflow {
                    op: Op::Add,
                    width_bits: usize::BITS,
                })?;
            if count > m {
                // Unreachable after projection, where |Σ round(x'_i)| ≤ m/2.
                return Err(DecodeError::Range(RangeError::Overflow {
                    op: Op::Add,
                    width_bits: 64,
                }));
            }

            for (slot, value) in order.iter_mut().enumerate() {
                *value = u32::try_from(slot).map_err(|_| RangeError::Dimension {
                    requested: m,
                    max: u32::MAX as usize,
                })?;
            }

            // Decrementing coordinate i costs 2·δ_i + 1, so an excess is removed
            // from the smallest residuals; incrementing costs 1 - 2·δ_i, so a
            // deficit is made up from the largest. Ties go to the lowest index in
            // both directions, which is why the comparator carries the index.
            let ascending = deficiency > 0;
            let compare = |a: &u32, b: &u32| {
                let (ia, ib) = (*a as usize, *b as usize);
                let primary = if ascending {
                    delta[ia].total_cmp(&delta[ib])
                } else {
                    delta[ib].total_cmp(&delta[ia])
                };
                primary.then(ia.cmp(&ib))
            };

            if sorted {
                order.sort_unstable_by(compare);
            } else if count < m {
                order.select_nth_unstable_by(count, compare);
            }

            let step = if ascending { -1 } else { 1 };
            for &index in &order[..count] {
                base[index as usize] += step;
            }
        }

        out.copy_from_slice(base);
        Ok(())
    }
}

impl Quantizer for An {
    fn dim(&self) -> usize {
        self.rank + 1
    }

    fn scale(&self) -> i64 {
        1
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        self.decode(x, out, scratch, false)
    }
}

/// The lattice `D_n^+ = D_n ∪ (D_n + ½·1)`, for even `n`.
///
/// At `n = 8` this is `E_8`; see [`e8`]. Its points are half-integers, so
/// [`Quantizer::scale`] is 2 and the decoder writes `2v`.
///
/// `D_n^+` is a lattice for every even `n`, and an *integral* lattice when
/// `4 | n`. At `n = 4` it is isometric to `Z^4`, and at `n = 8` it is the
/// exceptional `E_8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DnPlus {
    n: usize,
}

impl DnPlus {
    /// Creates the decoder for `D_n^+`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Degenerate`] if `n` is odd or below 2.
    pub const fn new(n: usize) -> Result<Self, LatticeError> {
        if n < 2 || !n.is_multiple_of(2) {
            return Err(LatticeError::Degenerate);
        }
        Ok(Self { n })
    }
}

impl Quantizer for DnPlus {
    fn dim(&self) -> usize {
        self.n
    }

    fn scale(&self) -> i64 {
        2
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let n = self.n;
        validate(x, out, n)?;
        scratch.ensure(n);

        let Scratch { base, alt, .. } = scratch;
        let (base, alt) = (&mut base[..n], &mut alt[..n]);

        // The D_n coset.
        decode_dn(x, base);

        // The shifted coset: round x - ½·1 and apply parity fixup relative to offset ½.
        for (dst, &v) in alt.iter_mut().zip(x) {
            *dst = round_away_shifted(v);
        }
        fixup_dn_with_offset(x, alt, 0.5);

        let plain = distance_sq_with_offset(x, base, 0.0);
        let shifted_distance = distance_sq_with_offset(x, alt, 0.5);

        // Strict `<` prefers the D_n coset on a tie.
        if shifted_distance < plain {
            for (dst, &v) in out.iter_mut().zip(alt.iter()) {
                *dst = 2 * v + 1;
            }
        } else {
            for (dst, &v) in out.iter_mut().zip(base.iter()) {
                *dst = 2 * v;
            }
        }
        Ok(())
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        crate::validate_batch_lengths(self.dim(), points.len(), out.len())?;
        if crate::kernel::decode_batch(
            crate::kernel::BatchFamily::DnPlus,
            self.dim(),
            points,
            out,
            scratch,
        ) {
            return Ok(());
        }
        crate::nearest_batch_per_vector(self, points, out, scratch)
    }
}

/// The `E_8` decoder.
///
/// For the *Gram matrix* see [`lattica::named::e8`]; this is the geometric side.
///
/// `E_8` is `D_8^+`, so this is not a second implementation — it is the same
/// code path at `n = 8`. Output coordinates are doubled; see
/// [`Quantizer::scale`].
///
/// # Panics
///
/// Never: 8 is even and at least 2.
#[must_use]
pub fn e8() -> DnPlus {
    match DnPlus::new(8) {
        Ok(q) => q,
        Err(_) => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        An, Dn, DnPlus, Zn, distance_sq_with_offset, e8, round_away_shifted, round_nearest,
        round_nearest_flipped,
    };
    use crate::{COORD_LIMIT, DecodeError, Quantizer, Scratch};
    use lattica::error::{LatticeError, RangeError};

    fn decode<Q: Quantizer>(q: &Q, x: &[f64]) -> Vec<i64> {
        let mut out = vec![0i64; q.dim()];
        let mut scratch = Scratch::new(q.dim());
        q.nearest(x, &mut out, &mut scratch).unwrap();
        out
    }

    #[test]
    fn degenerate_dimensions_are_rejected() {
        assert_eq!(Zn::new(0), Err(LatticeError::Degenerate));
        assert_eq!(An::new(0), Err(LatticeError::Degenerate));
        assert_eq!(Dn::new(1), Err(LatticeError::Degenerate));
        assert_eq!(DnPlus::new(7), Err(LatticeError::Degenerate));
    }

    #[test]
    fn an_rejects_ranks_above_u32_max_minus_one() {
        let max_rank = (u32::MAX as usize) - 1;
        assert_eq!(
            An::new(max_rank + 1),
            Err(LatticeError::Range(RangeError::Dimension {
                requested: max_rank + 1,
                max: max_rank,
            }))
        );
        let max_an = An::new(max_rank).unwrap();
        assert_eq!(max_an.dim(), u32::MAX as usize);
    }

    #[test]
    fn rounding_ties_go_away_from_zero() {
        let mut out = [0i64; 6];
        round_nearest(&[0.5, -0.5, 1.5, -1.5, 2.5, -2.5], &mut out).unwrap();
        assert_eq!(out, [1, -1, 2, -2, 3, -3]);
    }

    #[test]
    fn round_away_shifted_handles_coord_limit_boundaries() {
        let limit = COORD_LIMIT as i64;
        assert_eq!(round_away_shifted(-COORD_LIMIT), -limit - 1);
        assert_eq!(round_away_shifted(-COORD_LIMIT + 0.5), -limit);
        assert_eq!(round_away_shifted(COORD_LIMIT), limit);
        assert_eq!(round_away_shifted(COORD_LIMIT - 0.5), limit - 1);
        assert_eq!(round_away_shifted(0.0), -1);
        assert_eq!(round_away_shifted(1.0), 1);
    }

    #[test]
    fn f_and_g_differ_in_exactly_one_coordinate_by_one() {
        let cases: [&[f64]; 4] = [
            &[0.1, 0.2, 0.3],
            &[0.5, 0.5, 0.5],
            &[-0.4, 0.4, 0.0],
            &[1.0, 2.0, 3.0],
        ];
        for x in cases {
            let (mut f, mut g) = ([0i64; 3], [0i64; 3]);
            round_nearest(x, &mut f).unwrap();
            round_nearest_flipped(x, &mut g).unwrap();
            let differing: Vec<usize> = (0..3).filter(|&i| f[i] != g[i]).collect();
            assert_eq!(differing.len(), 1, "x = {x:?}");
            assert_eq!((f[differing[0]] - g[differing[0]]).abs(), 1);
        }
    }

    #[test]
    fn dn_always_returns_an_even_sum() {
        let q = Dn::new(4).unwrap();
        for a in -3..=3 {
            for b in -3..=3 {
                let x = [f64::from(a) * 0.25, f64::from(b) * 0.25, 0.3, -0.7];
                let v = decode(&q, &x);
                assert_eq!(v.iter().sum::<i64>() % 2, 0, "x = {x:?}");
            }
        }
    }

    #[test]
    fn an_always_returns_a_zero_sum() {
        let q = An::new(4).unwrap();
        for k in -6..=6 {
            let x = [f64::from(k) * 0.3, 0.7, -1.2, 2.4, 0.0];
            let v = decode(&q, &x);
            assert_eq!(v.iter().sum::<i64>(), 0, "x = {x:?}");
        }
    }

    #[test]
    fn an_at_coord_limit_preserves_zero_sum_and_matches_sorted() {
        let c = COORD_LIMIT as i64;
        let mut scratch = Scratch::new(10);

        let q3 = An::new(3).unwrap();
        let x3 = [COORD_LIMIT, COORD_LIMIT, -COORD_LIMIT + 1.0, -COORD_LIMIT];
        let got3 = decode(&q3, &x3);
        let mut sorted3 = [0i64; 4];
        q3.nearest_sorted(&x3, &mut sorted3, &mut scratch).unwrap();
        assert_eq!(got3, [c - 1, c, -c + 1, -c]);
        assert_eq!(got3.iter().sum::<i64>(), 0);
        assert_eq!(got3.as_slice(), &sorted3);

        let q7 = An::new(7).unwrap();
        let x7 = [
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            1.0,
            0.0,
            0.0,
            0.0,
        ];
        let got7 = decode(&q7, &x7);
        let mut sorted7 = [0i64; 8];
        q7.nearest_sorted(&x7, &mut sorted7, &mut scratch).unwrap();
        assert_eq!(
            got7,
            [
                c / 2 - 1,
                c / 2,
                c / 2,
                c / 2,
                -(c / 2) + 1,
                -(c / 2),
                -(c / 2),
                -(c / 2)
            ]
        );
        assert_eq!(got7.iter().sum::<i64>(), 0);
        assert_eq!(got7.as_slice(), &sorted7);

        let q9 = An::new(9).unwrap();
        let x9 = [
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            COORD_LIMIT,
            1.0,
        ];
        let got9 = decode(&q9, &x9);
        let mut sorted9 = [0i64; 10];
        q9.nearest_sorted(&x9, &mut sorted9, &mut scratch).unwrap();
        assert_eq!(got9.iter().map(|&v| i128::from(v)).sum::<i128>(), 0);
        assert_eq!(got9.as_slice(), &sorted9);

        let mut untouched = [99i64; 4];
        assert_eq!(
            q3.nearest(
                &[1.0, COORD_LIMIT * 2.0, 0.0, 0.0],
                &mut untouched,
                &mut scratch
            ),
            Err(DecodeError::CoordinateOutOfRange { index: 1 })
        );
        assert_eq!(untouched, [99; 4]);
    }

    #[test]
    fn dnplus_returns_coordinates_of_uniform_parity() {
        // Every point is either in D_n (all doubled coordinates even) or in the
        // shifted coset (all odd). A mixture would not be a lattice point.
        let q = e8();
        for k in -4..=4 {
            let mut x = [0.0f64; 8];
            for (i, slot) in x.iter_mut().enumerate() {
                *slot = f64::from(k) * 0.2 + i as f64 * 0.11;
            }
            let v = decode(&q, &x);
            let odd = v[0] & 1;
            assert!(v.iter().all(|&c| c & 1 == odd), "mixed parity for {x:?}");
        }
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn dnplus_at_coord_limit_respects_cosets_and_ties() {
        let c = COORD_LIMIT as i64;
        assert_eq!(
            distance_sq_with_offset(&[COORD_LIMIT, COORD_LIMIT], &[c, c], 0.5),
            0.5
        );
        assert_eq!(
            distance_sq_with_offset(&[-COORD_LIMIT, -COORD_LIMIT], &[-c - 1, -c - 1], 0.5),
            0.5
        );

        let q = DnPlus::new(4).unwrap();
        assert_eq!(decode(&q, &[-COORD_LIMIT; 4]), [-2 * c; 4]);
        assert_eq!(
            decode(
                &q,
                &[
                    COORD_LIMIT,
                    COORD_LIMIT,
                    COORD_LIMIT - 0.5,
                    COORD_LIMIT - 0.5
                ]
            ),
            [2 * c; 4]
        );
        assert_eq!(
            decode(
                &q,
                &[
                    -COORD_LIMIT,
                    -COORD_LIMIT,
                    -COORD_LIMIT + 0.5,
                    -COORD_LIMIT + 0.5
                ]
            ),
            [-2 * c; 4]
        );
        assert_eq!(
            decode(
                &q,
                &[
                    -COORD_LIMIT,
                    -COORD_LIMIT + 0.5,
                    -COORD_LIMIT + 0.5,
                    -COORD_LIMIT + 0.5
                ]
            ),
            [-2 * c + 1; 4]
        );
        assert_eq!(
            decode(
                &q,
                &[
                    COORD_LIMIT,
                    COORD_LIMIT - 0.5,
                    COORD_LIMIT - 0.5,
                    COORD_LIMIT - 0.5
                ]
            ),
            [2 * (c - 1) + 1; 4]
        );
    }

    #[test]
    fn closed_form_batches_match_per_vector_and_preserve_prefix_on_error() {
        let zn = Zn::new(4).unwrap();
        let dn = Dn::new(4).unwrap();
        let dnp = DnPlus::new(4).unwrap();
        let mut points = Vec::with_capacity(48);
        for v in 0..12i32 {
            if v == 10 {
                points.extend_from_slice(&[
                    -COORD_LIMIT,
                    -COORD_LIMIT + 0.5,
                    -COORD_LIMIT + 0.5,
                    -COORD_LIMIT + 0.5,
                ]);
            } else if v == 11 {
                points.extend_from_slice(&[
                    COORD_LIMIT,
                    COORD_LIMIT,
                    COORD_LIMIT - 0.5,
                    COORD_LIMIT - 0.5,
                ]);
            } else {
                let base = f64::from(v) * 0.25 - 1.0;
                points.extend_from_slice(&[base, base + 0.5, -base, base - 0.25]);
            }
        }

        let mut scratch = Scratch::new(4);
        let quantizers: [&dyn Quantizer; 3] = [&zn, &dn, &dnp];
        for q in quantizers {
            let mut batch_out = vec![0i64; points.len()];
            let mut single_out = vec![0i64; points.len()];
            q.nearest_batch(&points, &mut batch_out, &mut scratch)
                .unwrap();
            for (src, dst) in points
                .as_chunks::<4>()
                .0
                .iter()
                .zip(single_out.as_chunks_mut::<4>().0.iter_mut())
            {
                q.nearest(src, dst, &mut scratch).unwrap();
            }
            assert_eq!(batch_out, single_out);
        }

        let mut bad = points;
        bad[9] = f64::NAN;
        let mut out = vec![77i64; bad.len()];
        assert_eq!(
            dnp.nearest_batch(&bad, &mut out, &mut scratch),
            Err(DecodeError::NonFinite { index: 1 })
        );
        let mut prefix = vec![0i64; 8];
        for (src, dst) in bad[..8]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(prefix.as_chunks_mut::<4>().0.iter_mut())
        {
            dnp.nearest(src, dst, &mut scratch).unwrap();
        }
        assert_eq!(&out[..8], prefix.as_slice());
        assert!(out[8..].iter().all(|&v| v == 77));
    }

    #[test]
    fn lattice_points_are_their_own_nearest_points() {
        let q = Dn::new(6).unwrap();
        let point = [2.0, -3.0, 1.0, 4.0, 0.0, -4.0];
        assert!(point.iter().sum::<f64>().rem_euclid(2.0) < 1e-12);
        assert_eq!(decode(&q, &point), [2, -3, 1, 4, 0, -4]);

        let q = Zn::new(3).unwrap();
        assert_eq!(decode(&q, &[-7.0, 0.0, 12.0]), [-7, 0, 12]);
    }

    #[test]
    fn e8_is_dn_plus_at_eight() {
        assert_eq!(e8(), DnPlus::new(8).unwrap());
        assert_eq!(e8().dim(), 8);
        assert_eq!(e8().scale(), 2);
    }
}
