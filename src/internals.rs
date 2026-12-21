//! Unstable implementation APIs for experimentation, differential testing, and
//! benchmarking.
//!
//! Exempt from this crate's compatibility guarantees; anything here may
//! change or vanish in any release. Production consumers use the supported
//! public API at the crate root and in its public modules.

/// Closed-form decoder reference implementations.
pub mod closed {
    use crate::{An, DecodeError, Scratch};

    /// Decodes an `A_n` target using full sorting of coordinate residuals
    /// instead of linear-time selection.
    ///
    /// # Errors
    ///
    /// As [`crate::Quantizer::nearest`].
    pub fn an_nearest_sorted(
        decoder: &An,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        decoder.nearest_sorted(x, out, scratch)
    }
}

/// Seeded enumeration entry points.
pub mod enumerate {
    use crate::{DecodeError, EnumerationScratch, Enumerator};
    use lattica::Int;

    /// Finds the nearest point using a validated lattice candidate as the
    /// initial proof radius.
    ///
    /// # Errors
    ///
    /// As [`Enumerator::nearest`], plus [`DecodeError::InvalidRadius`] when the
    /// supplied candidate lies outside `radius_sq`.
    pub fn nearest_seeded<T: Int>(
        enumerator: &Enumerator<T>,
        target: &[f64],
        out: &mut [i64],
        candidate: &[i64],
        radius_sq: f64,
        node_budget: u64,
        scratch: &mut EnumerationScratch,
    ) -> Result<u64, DecodeError> {
        enumerator.nearest_seeded(target, out, candidate, radius_sq, node_budget, scratch)
    }
}

/// Dispatched batch-decode kernels, scalar references, and route telemetry.
pub mod kernel {
    pub use crate::kernel::{BatchRoute, last_route, reset_last_route, resolved_backend_name};

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub use crate::kernel::x86::round_plane_avx2;
    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    pub use crate::kernel::x86::round_plane_avx512;

    /// Batches below this many vectors stay on the ordered per-vector
    /// fallback loop instead of entering the flat batch kernel.
    pub const DISPATCH_MIN_VECTORS: usize = crate::kernel::DISPATCH_MIN_VECTORS;

    /// Portable scalar reference for the flat rounding pass.
    #[inline]
    pub fn round_plane_scalar(x: &[f64], out: &mut [i64]) {
        crate::kernel::round_plane_scalar(x, out);
    }
}
