//! Construction A decoding: the code↔lattice bridge.
//!
//! # The seam
//!
//! This crate never owns a code. Construction A needs one, so it arrives
//! through [`CodeMembership`]: the caller answers membership and decoding
//! questions about residues, and the engine supplies the lattice decision
//! built around those answers. No field type crosses the boundary, which is
//! why this crate does not depend on `fgf` or `sgraph`.
//!
//! The *generator* construction (`construction_a_basis`) stays in
//! `lattica::construct` as code-free integer arithmetic; this module owns the
//! decodable side: the seam, the [`ConstructionA`] view of a code, and its
//! nearest-point decode.
//!
//! ## Why the seam carries costs, not residues
//!
//! A hard-decision seam — `decode(&self, residues)` — is not enough. The
//! nearest point of `Λ = qZ^n + lift(C)` to a real `x` is
//!
//! ```text
//! min over c in C of  sum_i dist(x_i, lift(c_i) + qZ)^2
//! ```
//!
//! which is a *soft* decoding problem with a per-symbol metric. Handing the
//! code only a rounded residue vector throws away exactly the information
//! that decides the answer, and yields a bounded-distance decoder wearing a
//! maximum-likelihood label — a correctness bug whose only symptom is a
//! slightly worse error rate. So [`CodeMembership::decode_costs`] takes the
//! metric, and [`ConstructionA`] is maximum-likelihood whenever the caller's
//! decoder is.

// Construction A converts between residues, real coordinates, and integer
// lattice points on every symbol. Each cast is on a value bounded by the
// modulus or by an already-validated coordinate.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use core::num::NonZeroU32;

use crate::{DecodeError, Quantizer, Scratch, round_away};
use lattica::error::{LatticeError, Op, RangeError};
use lattica::zq::Zq;

/// A linear code over `Z_q`, supplied by the caller.
///
/// Implementors own the code, its field or ring, and its decoder. The engine
/// only asks questions.
///
/// # Contracts
///
/// - [`modulus`](CodeMembership::modulus), [`length`](CodeMembership::length),
///   and [`cardinality`](CodeMembership::cardinality) must remain constant across
///   calls.
/// - [`decode_costs`](CodeMembership::decode_costs) must write canonical
///   residues strictly less than `modulus`; any out-of-range residue is
///   rejected with [`DecodeError::InvalidCodeword`].
/// - [`ConstructionA`] is maximum-likelihood whenever
///   [`decode_costs`](CodeMembership::decode_costs) minimizes
///   `Σ_i costs[i * q + c_i]`, and bounded-distance otherwise.
/// - [`ConstructionA::nearest`] performs zero steady-state allocations on the
///   engine's side once [`Scratch`] is warmed, provided the callback allocates
///   nothing.
pub trait CodeMembership {
    /// The modulus `q`.
    fn modulus(&self) -> NonZeroU32;

    /// The code length `n`, which is the lattice dimension.
    fn length(&self) -> usize;

    /// The number of codewords, used to compute the lattice covolume.
    fn cardinality(&self) -> u64;

    /// Is this residue vector a codeword?
    fn contains(&self, residues: &[u32]) -> bool;

    /// Writes the codeword minimizing `Σ_i costs[i * q + c_i]`.
    ///
    /// `costs` is row-major with `q` entries per coordinate. An implementation
    /// that minimizes exactly makes [`ConstructionA`] a maximum-likelihood
    /// decoder; one that does not makes it bounded-distance, and should say so.
    ///
    /// # Errors
    ///
    /// Implementation-defined; [`DecodeError::LengthMismatch`] when the buffers
    /// do not match the code's geometry.
    fn decode_costs(&self, costs: &[f64], out: &mut [u32]) -> Result<(), DecodeError>;
}

/// The Construction A lattice `Λ = q·Z^n + lift(C)`.
///
/// Its covolume is `q^n / |C|`, so a `[n, k]` code over `Z_q` gives `q^(n-k)`.
/// The generator matrix of the lattice comes from
/// `lattica::construct::construction_a_basis`; this type is the decodable
/// view of the same lattice.
#[derive(Debug, Clone)]
pub struct ConstructionA<C> {
    code: C,
    zq: Zq,
}

impl<C: CodeMembership> ConstructionA<C> {
    /// Wraps a code as a lattice.
    ///
    /// # Errors
    ///
    /// [`LatticeError::BadModulus`] for `q < 2`, and
    /// [`LatticeError::Degenerate`] for a zero-length code.
    pub fn new(code: C) -> Result<Self, LatticeError> {
        if code.length() == 0 {
            return Err(LatticeError::Degenerate);
        }
        let zq = Zq::new(code.modulus())?;
        Ok(Self { code, zq })
    }

    /// The code this lattice is built from.
    pub const fn code(&self) -> &C {
        &self.code
    }

    /// The covolume `q^n / |C|`, the volume of a fundamental region.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if `q^n / |C|` overflows `u128`, or
    /// [`LatticeError::Degenerate`] if `cardinality` is zero or does not divide
    /// `q^n` — which means the caller's `cardinality` is wrong.
    pub fn covolume(&self) -> Result<u128, LatticeError> {
        let q = u128::from(self.zq.modulus());
        let mut remaining_divisor = u128::from(self.code.cardinality());
        if remaining_divisor == 0 {
            return Err(LatticeError::Degenerate);
        }
        let mut total: u128 = 1;
        for _ in 0..self.code.length() {
            let shared = gcd_u128(q, remaining_divisor);
            remaining_divisor /= shared;
            let factor = q / shared;
            total = total.checked_mul(factor).ok_or(RangeError::Overflow {
                op: Op::Mul,
                width_bits: 128,
            })?;
        }
        if remaining_divisor != 1 {
            return Err(LatticeError::Degenerate);
        }
        Ok(total)
    }

    /// Is the integer point `x` in the lattice?
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] if `x` is not the
    /// code's length.
    pub fn contains(&self, x: &[i64]) -> Result<bool, LatticeError> {
        let expected = self.code.length();
        if x.len() != expected {
            return Err(RangeError::Shape {
                expected,
                found: x.len(),
            }
            .into());
        }
        let mut residues = vec![0u32; x.len()];
        for (dst, &v) in residues.iter_mut().zip(x) {
            *dst = self.zq.reduce_i64(v);
        }
        Ok(self.code.contains(&residues))
    }
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl<C: CodeMembership> Quantizer for ConstructionA<C> {
    fn dim(&self) -> usize {
        self.code.length()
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
        let n = self.code.length();
        crate::validate(x, out, n)?;
        let q = self.zq.modulus();
        let symbols = usize::try_from(q).map_err(|_| RangeError::Overflow {
            op: Op::Mul,
            width_bits: usize::BITS,
        })?;
        scratch.ensure(n);
        scratch.ensure_costs(n, symbols)?;

        // For each coordinate and each residue class, the nearest integer in
        // that class and the squared error it costs.
        let mut costs = core::mem::take(&mut scratch.costs);
        let modulus = f64::from(q);
        for (i, &xi) in x.iter().enumerate() {
            for (s_idx, s) in (0..q).enumerate() {
                let lifted = f64::from(self.zq.lift(s));
                let steps = round_away((xi - lifted) / modulus);
                #[allow(clippy::cast_precision_loss)]
                let candidate = lifted + steps as f64 * modulus;
                let d = xi - candidate;
                costs[i * symbols + s_idx] = d * d;
            }
        }

        let mut chosen = core::mem::take(&mut scratch.symbols);
        if let Err(err) = self
            .code
            .decode_costs(&costs[..n * symbols], &mut chosen[..n])
        {
            scratch.costs = costs;
            scratch.symbols = chosen;
            return Err(err);
        }
        for (i, &sym) in chosen[..n].iter().enumerate() {
            if sym >= q {
                scratch.costs = costs;
                scratch.symbols = chosen;
                return Err(DecodeError::InvalidCodeword { index: i });
            }
        }

        let mut staged = scratch.take_i64_buf(n);
        let result = reconstruct_points(&self.zq, x, &chosen[..n], modulus, &mut staged[..n]);
        if result.is_ok() {
            out.copy_from_slice(&staged[..n]);
        }
        scratch.return_i64_buf(staged);
        scratch.costs = costs;
        scratch.symbols = chosen;
        result
    }
}

fn reconstruct_points(
    zq: &Zq,
    x: &[f64],
    chosen: &[u32],
    modulus: f64,
    out: &mut [i64],
) -> Result<(), DecodeError> {
    let q_i64 = i64::from(zq.modulus());
    for ((&xi, &sym), slot) in x.iter().zip(chosen).zip(out.iter_mut()) {
        let lifted_i32 = zq.lift(sym);
        let lifted = f64::from(lifted_i32);
        let steps = round_away((xi - lifted) / modulus);
        let scaled = steps.checked_mul(q_i64).ok_or(RangeError::Overflow {
            op: Op::Mul,
            width_bits: 64,
        })?;
        *slot = scaled
            .checked_add(i64::from(lifted_i32))
            .ok_or(RangeError::Overflow {
                op: Op::Add,
                width_bits: 64,
            })?;
    }
    Ok(())
}
