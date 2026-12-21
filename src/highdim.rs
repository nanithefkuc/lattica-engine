//! Maximum-likelihood decoders for `BW_16` and the Leech lattice.
//!
//! Both named decoders use the same proved Schnorr–Euchner core as a deliberate
//! correctness choice. Their published generators are separate, but a
//! bounded-distance Barnes–Wall recursion and a hexacode/MOG Leech decoder have
//! different failure regions outside their guaranteed radii. Reusing exhaustive
//! enumeration instead gives the stronger contract: success is the global
//! nearest point; exhaustion is an error, never an approximate answer.

#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use crate::enumerate::{PreparedEnumerationScratch, PreparedEnumerator};
use crate::error::{DecodeError, PrepareError};
use lattica::basis::ScaledBasis;
use lattica::error::{LatticeError, Op, RangeError};
use lattica::int::{Int, IntMatrix, adjugate};
use lattica::named::{bw16_scaled, leech24_scaled};
use lattica::reduce::Delta;

/// Reusable buffers for the `BW_16` and Leech ambient decoders.
#[derive(Debug, Clone, Default)]
pub struct AmbientScratch {
    coefficients: Vec<f64>,
    coordinates: Vec<i64>,
    numerators: Vec<i64>,
    enumeration: PreparedEnumerationScratch,
}

impl AmbientScratch {
    /// Creates empty scratch that grows on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            coefficients: Vec::new(),
            coordinates: Vec::new(),
            numerators: Vec::new(),
            enumeration: PreparedEnumerationScratch::new(),
        }
    }

    /// Reserves buffers for `dimension` coordinates.
    pub fn reserve(&mut self, dimension: usize) {
        if self.coefficients.len() < dimension {
            self.coefficients.resize(dimension, 0.0);
            self.coordinates.resize(dimension, 0);
            self.numerators.resize(dimension, 0);
            self.enumeration.reserve(dimension);
        }
    }
}

#[derive(Debug, Clone)]
struct AmbientCore<const N: usize> {
    enumerator: PreparedEnumerator<i64>,
    /// Column-major transform from ambient coordinates to basis coefficients.
    dual: Vec<f64>,
    numerators: IntMatrix<i64>,
    denominator_sq: i64,
}

impl<const N: usize> AmbientCore<N> {
    #[allow(clippy::needless_pass_by_value)]
    fn from_scaled(scaled: ScaledBasis<i64>) -> Result<Self, PrepareError> {
        if scaled.numerator().count() != N {
            return Err(PrepareError::from(RangeError::Shape {
                expected: N,
                found: scaled.numerator().count(),
            }));
        }
        if scaled.numerator().ambient_dim() != N {
            return Err(PrepareError::from(RangeError::Shape {
                expected: N,
                found: scaled.numerator().ambient_dim(),
            }));
        }
        let gram = scaled.gram()?;
        let determinant = gram.det()?;
        if determinant == 0 {
            return Err(PrepareError::Lattice(LatticeError::Singular));
        }
        let cofactors = adjugate(gram.as_matrix())?;
        let numerators = scaled.numerator().as_matrix();
        let denominator_sq = scaled.denominator_sq();
        let scale = (denominator_sq as f64).sqrt();
        let mut dual = vec![0.0; N * N];
        for j in 0..N {
            for k in 0..N {
                let mut numerator = 0i128;
                for i in 0..N {
                    let product = Int::widen(cofactors.get(i, j))
                        .checked_mul(Int::widen(numerators.get(i, k)))
                        .ok_or_else(|| range_overflow(Op::Mul))?;
                    numerator = numerator
                        .checked_add(product)
                        .ok_or_else(|| range_overflow(Op::Add))?;
                }
                dual[k * N + j] = numerator as f64 / (determinant as f64 * scale);
            }
        }
        let enumerator = PreparedEnumerator::new(&gram, Delta::STRONG)?;
        Ok(Self {
            enumerator,
            dual,
            numerators: numerators.clone(),
            denominator_sq,
        })
    }

    fn nearest(
        &self,
        ambient: &[f64],
        numerator_out: &mut [i64],
        node_budget: u64,
        scratch: &mut AmbientScratch,
    ) -> Result<u64, DecodeError> {
        validate_ambient::<N>(ambient, numerator_out)?;
        scratch.reserve(N);
        lattica::kernel::transform(&self.dual, N, N, ambient, &mut scratch.coefficients[..N])?;
        crate::validate_coords(&scratch.coefficients[..N])?;

        let nodes = self.enumerator.nearest_ml(
            &scratch.coefficients[..N],
            &mut scratch.coordinates[..N],
            node_budget,
            &mut scratch.enumeration,
        )?;
        coordinates_to_numerators::<N>(
            &scratch.coordinates[..N],
            &self.numerators,
            &mut scratch.numerators[..N],
        )?;
        numerator_out.copy_from_slice(&scratch.numerators[..N]);
        Ok(nodes)
    }

    fn nearest_coefficients(
        &self,
        target: &[f64],
        out: &mut [i64],
        node_budget: u64,
        scratch: &mut AmbientScratch,
    ) -> Result<u64, DecodeError> {
        scratch.reserve(N);
        self.enumerator
            .nearest_ml(target, out, node_budget, &mut scratch.enumeration)
    }
}

/// Maximum-likelihood decoder for the 16-dimensional Barnes–Wall lattice.
///
/// Ambient outputs are exact numerators: divide every returned coordinate by
/// 2. The exhaustive search starts at a Babai radius and either proves the
/// global nearest point or reports [`DecodeError::BudgetExhausted`].
#[derive(Debug, Clone)]
pub struct BarnesWall16 {
    core: AmbientCore<16>,
}

impl BarnesWall16 {
    /// Prepares the decoder from the published `BW_16` generator.
    ///
    /// # Errors
    ///
    /// Only if exact construction of the fixed Gram matrix exceeds the selected
    /// width or fails its positive-definiteness check.
    pub fn new() -> Result<Self, PrepareError> {
        Ok(Self {
            core: AmbientCore::from_scaled(bw16_scaled::<i64>()?)?,
        })
    }

    /// Squared denominator of the exact ambient output coordinates.
    #[must_use]
    pub const fn coordinate_denominator_sq(&self) -> i64 {
        self.core.denominator_sq
    }

    /// Writes twice the ambient coordinates of the nearest lattice point.
    ///
    /// # Errors
    ///
    /// [`DecodeError`] for invalid geometry, arithmetic overflow, or budget
    /// exhaustion. The output is unchanged on error.
    pub fn nearest(
        &self,
        ambient: &[f64],
        numerator_out: &mut [i64],
        node_budget: u64,
        scratch: &mut AmbientScratch,
    ) -> Result<u64, DecodeError> {
        self.core
            .nearest(ambient, numerator_out, node_budget, scratch)
    }

    /// Decodes a real basis-coordinate target to integer basis coordinates.
    ///
    /// # Errors
    ///
    /// As [`PreparedEnumerator::nearest_ml`].
    pub fn nearest_coefficients(
        &self,
        target: &[f64],
        out: &mut [i64],
        node_budget: u64,
        scratch: &mut AmbientScratch,
    ) -> Result<u64, DecodeError> {
        self.core
            .nearest_coefficients(target, out, node_budget, scratch)
    }
}

/// Maximum-likelihood decoder for the 24-dimensional Leech lattice.
///
/// Ambient outputs are exact numerators in the published algebraic scaling:
/// divide every returned coordinate by `sqrt(8)`. A successful exhaustive
/// search is maximum-likelihood; the decoder never labels a bounded-distance
/// candidate as ML.
#[derive(Debug, Clone)]
pub struct Leech24 {
    core: AmbientCore<24>,
}

impl Leech24 {
    /// Prepares the decoder from the published Leech generator.
    ///
    /// # Errors
    ///
    /// Only if exact construction of the fixed Gram matrix exceeds the selected
    /// width or fails its positive-definiteness check.
    pub fn new() -> Result<Self, PrepareError> {
        Ok(Self {
            core: AmbientCore::from_scaled(leech24_scaled::<i64>()?)?,
        })
    }

    /// Squared denominator of the exact ambient output coordinates.
    #[must_use]
    pub const fn coordinate_denominator_sq(&self) -> i64 {
        self.core.denominator_sq
    }

    /// Writes `sqrt(8)` times the ambient coordinates of the nearest point.
    ///
    /// # Errors
    ///
    /// [`DecodeError`] for invalid geometry, arithmetic overflow, or budget
    /// exhaustion. The output is unchanged on error.
    pub fn nearest(
        &self,
        ambient: &[f64],
        numerator_out: &mut [i64],
        node_budget: u64,
        scratch: &mut AmbientScratch,
    ) -> Result<u64, DecodeError> {
        self.core
            .nearest(ambient, numerator_out, node_budget, scratch)
    }

    /// Decodes a real basis-coordinate target to integer basis coordinates.
    ///
    /// # Errors
    ///
    /// As [`PreparedEnumerator::nearest_ml`].
    pub fn nearest_coefficients(
        &self,
        target: &[f64],
        out: &mut [i64],
        node_budget: u64,
        scratch: &mut AmbientScratch,
    ) -> Result<u64, DecodeError> {
        self.core
            .nearest_coefficients(target, out, node_budget, scratch)
    }
}

fn validate_ambient<const N: usize>(
    ambient: &[f64],
    numerator_out: &[i64],
) -> Result<(), DecodeError> {
    crate::validate_lengths(ambient.len(), numerator_out.len(), N)?;
    crate::validate_coords(ambient)
}

fn coordinates_to_numerators<const N: usize>(
    coordinates: &[i64],
    generator: &IntMatrix<i64>,
    out: &mut [i64],
) -> Result<(), DecodeError> {
    for (k, slot) in out[..N].iter_mut().enumerate() {
        let mut total = 0i128;
        for (i, &coord) in coordinates[..N].iter().enumerate() {
            let product = i128::from(coord)
                .checked_mul(i128::from(generator.get(i, k)))
                .ok_or_else(|| overflow(Op::Mul))?;
            total = total
                .checked_add(product)
                .ok_or_else(|| overflow(Op::Add))?;
        }
        *slot = i64::try_from(total).map_err(|_| overflow(Op::Add))?;
    }
    Ok(())
}

const fn range_overflow(op: Op) -> RangeError {
    RangeError::Overflow { op, width_bits: 64 }
}

const fn overflow(op: Op) -> DecodeError {
    DecodeError::Range(range_overflow(op))
}
