//! Decoding and decoder-preparation error types.
//!
//! `lattica` owns lattice-construction, reduction, and structural-enumeration
//! errors; this module owns the errors raised while preparing decoders across
//! those boundaries or deciding points from real-valued observations.

use core::fmt;

use lattica::error::{LatticeError, RangeError, ReduceError};

/// Failure while decoding, quantizing, or reducing a real observation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DecodeError {
    /// An input, output, or auxiliary slice did not match the expected length.
    LengthMismatch {
        /// Number of elements required.
        expected: usize,
        /// Number of elements supplied.
        found: usize,
    },
    /// A coordinate was NaN or infinite.
    NonFinite {
        /// Zero-based coordinate index of the offending entry.
        index: usize,
    },
    /// A finite coordinate exceeded [`crate::COORD_LIMIT`].
    CoordinateOutOfRange {
        /// Zero-based coordinate index of the offending entry.
        index: usize,
    },
    /// A search squared radius was negative or non-finite.
    InvalidRadius {
        /// The rejected squared radius.
        radius_sq: f64,
    },
    /// A bounded sphere search found no lattice point inside the requested
    /// squared radius.
    OutsideRadius {
        /// The searched squared radius.
        radius_sq: f64,
    },
    /// A budgeted search reached its node limit before proving the answer.
    BudgetExhausted {
        /// Nodes visited before the budget ran out.
        nodes: u64,
        /// The active squared-radius bound when the search stopped.
        radius_sq: f64,
    },
    /// A caller-supplied Construction A decoder emitted a symbol outside
    /// `[0, q)`.
    InvalidCodeword {
        /// Zero-based coordinate index of the invalid symbol.
        index: usize,
    },
    /// A decoder reported a non-positive coordinate scale.
    InvalidScale {
        /// The rejected scale factor.
        scale: i64,
    },
    /// An integer arithmetic or size operation exceeded its fixed-width budget.
    Range(RangeError),
}

impl From<RangeError> for DecodeError {
    fn from(error: RangeError) -> Self {
        Self::Range(error)
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, found } => {
                write!(f, "expected {expected} elements, found {found}")
            }
            Self::NonFinite { index } => {
                write!(f, "coordinate {index} is not finite")
            }
            Self::CoordinateOutOfRange { index } => {
                write!(f, "coordinate {index} exceeds the supported magnitude")
            }
            Self::InvalidRadius { radius_sq } => {
                write!(f, "invalid squared search radius {radius_sq}")
            }
            Self::OutsideRadius { radius_sq } => {
                write!(f, "no lattice point within squared radius {radius_sq}")
            }
            Self::BudgetExhausted { nodes, radius_sq } => {
                write!(
                    f,
                    "search budget exhausted after {nodes} nodes at squared radius {radius_sq}"
                )
            }
            Self::InvalidCodeword { index } => {
                write!(f, "decoded residue at coordinate {index} is out of range")
            }
            Self::InvalidScale { scale } => {
                write!(f, "invalid decoder scale {scale}")
            }
            Self::Range(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Range(error) => Some(error),
            _ => None,
        }
    }
}

/// Failure while preparing a decoder from a lattice presentation or Gram matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrepareError {
    /// Lower-layer lattice construction or validation failure.
    Lattice(LatticeError),
    /// Lower-layer reduction or orthogonalization failure.
    Reduce(ReduceError),
    /// Integer width or shape overflow while building decoder transforms.
    Range(RangeError),
}

impl From<LatticeError> for PrepareError {
    fn from(error: LatticeError) -> Self {
        Self::Lattice(error)
    }
}

impl From<ReduceError> for PrepareError {
    fn from(error: ReduceError) -> Self {
        Self::Reduce(error)
    }
}

impl From<RangeError> for PrepareError {
    fn from(error: RangeError) -> Self {
        Self::Range(error)
    }
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lattice(error) => write!(f, "{error}"),
            Self::Reduce(error) => write!(f, "{error}"),
            Self::Range(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PrepareError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Lattice(error) => Some(error),
            Self::Reduce(error) => Some(error),
            Self::Range(error) => Some(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodeError, PrepareError};
    use lattica::error::{LatticeError, Op, RangeError, ReduceError};
    use std::error::Error as _;

    #[test]
    fn decode_error_displays_and_sources_preserve_details() {
        let range = RangeError::Overflow {
            op: Op::Mul,
            width_bits: 64,
        };
        let cases: [(DecodeError, &str); 9] = [
            (
                DecodeError::LengthMismatch {
                    expected: 8,
                    found: 4,
                },
                "expected 8 elements, found 4",
            ),
            (
                DecodeError::NonFinite { index: 2 },
                "coordinate 2 is not finite",
            ),
            (
                DecodeError::CoordinateOutOfRange { index: 3 },
                "coordinate 3 exceeds the supported magnitude",
            ),
            (
                DecodeError::InvalidRadius { radius_sq: -1.5 },
                "invalid squared search radius -1.5",
            ),
            (
                DecodeError::OutsideRadius { radius_sq: 2.0 },
                "no lattice point within squared radius 2",
            ),
            (
                DecodeError::BudgetExhausted {
                    nodes: 42,
                    radius_sq: 3.5,
                },
                "search budget exhausted after 42 nodes at squared radius 3.5",
            ),
            (
                DecodeError::InvalidCodeword { index: 5 },
                "decoded residue at coordinate 5 is out of range",
            ),
            (
                DecodeError::InvalidScale { scale: 0 },
                "invalid decoder scale 0",
            ),
            (
                DecodeError::from(range),
                "multiplication overflowed 64-bit integer",
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
        assert!(DecodeError::from(range).source().is_some());
        assert!(DecodeError::NonFinite { index: 0 }.source().is_none());
    }

    #[test]
    fn prepare_error_displays_and_sources_preserve_causes() {
        let range = RangeError::Shape {
            expected: 4,
            found: 3,
        };
        let lattice = PrepareError::from(LatticeError::Singular);
        let reduce = PrepareError::from(ReduceError::Singular);
        let ranged = PrepareError::from(range);

        assert_eq!(lattice.to_string(), "basis is singular");
        assert_eq!(reduce.to_string(), "matrix is singular");
        assert_eq!(ranged.to_string(), "expected 4 elements, found 3");

        assert!(lattice.source().is_some());
        assert!(reduce.source().is_some());
        assert!(ranged.source().is_some());
    }
}
