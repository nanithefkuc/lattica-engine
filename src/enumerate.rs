//! Budgeted Schnorr–Euchner enumeration for general integral lattices.
//!
//! Targets and answers are basis-coordinate vectors. The target is real; the
//! answer is integral. Search walks the prepared Gram–Schmidt triangular system
//! from the last coordinate to the first, visits children in zig-zag order,
//! and shrinks the radius whenever it finds a better point.

#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use core::cmp::Ordering;

use crate::COORD_LIMIT;
use crate::error::{DecodeError, PrepareError};
use crate::round_away;
use lattica::basis::{Gram, unimodular_inverse};
use lattica::error::{Op, RangeError, ReduceError};
use lattica::gso::Gso;
use lattica::int::{Int, IntMatrix};
use lattica::reduce::{Delta, lll};

const ITERATIVE_DIMENSION: usize = 24;

/// Compact Schnorr–Euchner zig-zag state for one search level.
#[derive(Debug, Clone, Copy, Default)]
struct LevelState {
    center: f64,
    candidate: i64,
    step: i64,
}

impl LevelState {
    #[inline]
    fn enter(
        center: f64,
        partial: f64,
        radius_sq: f64,
        weight: f64,
        level: usize,
    ) -> Result<Option<(Self, f64)>, DecodeError> {
        if !center.is_finite() {
            return Err(DecodeError::NonFinite { index: level });
        }
        if center.abs() > COORD_LIMIT {
            return Err(DecodeError::CoordinateOutOfRange { index: level });
        }
        if partial > radius_sq || !partial.is_finite() || weight <= 0.0 || !weight.is_finite() {
            return Ok(None);
        }
        let nearest = round_away(center);
        let delta = center - nearest as f64;
        let next = partial + weight * delta * delta;
        if next > radius_sq {
            return Ok(None);
        }
        let step = if center >= nearest as f64 { 1 } else { -1 };
        Ok(Some((
            Self {
                center,
                candidate: nearest,
                step,
            },
            next,
        )))
    }

    #[inline]
    fn advance(&mut self) -> bool {
        let step = self.step;
        if step == 0 {
            return false;
        }
        let Some(next_candidate) = self.candidate.checked_add(step) else {
            self.step = 0;
            return false;
        };
        self.candidate = next_candidate;
        self.step = if step > 0 {
            step.checked_neg()
                .and_then(|s| s.checked_sub(1))
                .unwrap_or(0)
        } else {
            step.checked_neg()
                .and_then(|s| s.checked_add(1))
                .unwrap_or(0)
        };
        true
    }
}

/// Reusable buffers for nearest-point enumeration.
///
/// Keep one per decoding worker. After it has seen the largest dimension used
/// by that worker, [`Enumerator::nearest`] performs no allocation.
#[derive(Debug, Clone, Default)]
pub struct EnumerationScratch {
    point: Vec<i64>,
    best: Vec<i64>,
    diff: Vec<f64>,
    partials: Vec<f64>,
    states: Vec<LevelState>,
}

impl EnumerationScratch {
    /// Creates empty scratch space that grows on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            point: Vec::new(),
            best: Vec::new(),
            diff: Vec::new(),
            partials: Vec::new(),
            states: Vec::new(),
        }
    }

    /// Reserves space for `dimension` coordinates.
    pub fn reserve(&mut self, dimension: usize) {
        self.reserve_core(dimension);
        self.reserve_state(dimension);
    }

    fn reserve_core(&mut self, dimension: usize) {
        if self.point.len() < dimension {
            self.point.resize(dimension, 0);
            self.best.resize(dimension, 0);
            self.diff.resize(dimension, 0.0);
        }
    }

    fn reserve_state(&mut self, dimension: usize) {
        if self.partials.len() < dimension {
            self.partials.resize(dimension, 0.0);
            self.states.resize(dimension, LevelState::default());
        }
    }
}

/// Reusable buffers for reduced-basis prepared enumeration.
#[derive(Debug, Clone, Default)]
pub struct PreparedEnumerationScratch {
    enumeration: EnumerationScratch,
    transformed_target: Vec<f64>,
    reduced_point: Vec<i64>,
    mapped_point: Vec<i64>,
}

impl PreparedEnumerationScratch {
    /// Creates empty scratch space that grows on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enumeration: EnumerationScratch::new(),
            transformed_target: Vec::new(),
            reduced_point: Vec::new(),
            mapped_point: Vec::new(),
        }
    }

    /// Reserves every buffer for `dimension` coordinates.
    pub fn reserve(&mut self, dimension: usize) {
        self.enumeration.reserve(dimension);
        if self.transformed_target.len() < dimension {
            self.transformed_target.resize(dimension, 0.0);
            self.reduced_point.resize(dimension, 0);
            self.mapped_point.resize(dimension, 0);
        }
    }
}

/// One point returned by radius-list enumeration.
#[derive(Debug, Clone, PartialEq)]
pub struct ListPoint {
    point: Vec<i64>,
    distance_sq: f64,
}

impl ListPoint {
    /// Integer basis coordinates of the lattice point.
    #[must_use]
    pub fn point(&self) -> &[i64] {
        &self.point
    }

    /// Squared distance from the target, in the lattice metric.
    #[must_use]
    pub const fn distance_sq(&self) -> f64 {
        self.distance_sq
    }
}

/// Prepared Schnorr–Euchner decoder for one Gram matrix.
///
/// Construction computes the exact fraction-free Gram–Schmidt factorization
/// once and converts its factors to `f64`. Search executes deterministic
/// binary64 Schnorr–Euchner enumeration over those prepared factors, with
/// equal-distance ties ordered lexicographically in the enumerator's basis
/// coordinates. Reuse the result across every target for the same basis.
#[derive(Debug, Clone)]
pub struct Enumerator<T: Int> {
    gso: Gso<T>,
    /// Column-major GSO coefficients: `mu[level * n + j] = mu(j, level)` for `j > level`.
    /// Storing each level's row contiguously turns center evaluation into a unit-stride
    /// dot product in ascending `j` order.
    mu: Vec<f64>,
    weights: Vec<f64>,
}

impl<T: Int> Enumerator<T> {
    /// Prepares enumeration for `gram`.
    ///
    /// # Errors
    ///
    /// As [`Gso::new`]: the Gram matrix must be positive definite and its exact
    /// factorization must fit the selected integer width.
    pub fn new(gram: &Gram<T>) -> Result<Self, ReduceError> {
        let gso = Gso::new(gram)?;
        let n = gso.dim();
        let mut mu = vec![0.0; n * n];
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let (numerator, denominator) = gso.norm_sq(i);
            weights.push(numerator.widen() as f64 / denominator.widen() as f64);
            for j in 0..i {
                mu[j * n + i] = gso.mu(i, j);
            }
        }
        Ok(Self { gso, mu, weights })
    }

    /// Lattice dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.gso.dim()
    }

    /// Finds the nearest lattice point inside `radius_sq`.
    ///
    /// `target` and `out` are basis-coordinate vectors. Search executes
    /// deterministic binary64 Schnorr–Euchner enumeration over exact
    /// fraction-free GSO factors converted to `f64` at preparation;
    /// equal-distance points are resolved by lexicographically smallest integer
    /// coordinates in the enumerator's basis. This total tie rule is
    /// independent of traversal order.
    ///
    /// The output is written only after the search proves its answer. Budget
    /// exhaustion and an empty radius leave it unchanged.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::LengthMismatch`] for the wrong dimension;
    /// - [`DecodeError::NonFinite`] for a non-finite target or derived search
    ///   center;
    /// - [`DecodeError::CoordinateOutOfRange`] for a target coordinate or
    ///   derived search center exceeding [`COORD_LIMIT`];
    /// - [`DecodeError::InvalidRadius`] for a negative or non-finite radius;
    /// - [`DecodeError::OutsideRadius`] when the ball contains no lattice point;
    /// - [`DecodeError::BudgetExhausted`] when `node_budget` is reached before
    ///   the search is complete.
    pub fn nearest(
        &self,
        target: &[f64],
        out: &mut [i64],
        radius_sq: f64,
        node_budget: u64,
        scratch: &mut EnumerationScratch,
    ) -> Result<u64, DecodeError> {
        validate(self.dim(), target, out.len(), radius_sq)?;
        self.nearest_validated(target, out, radius_sq, node_budget, scratch)
    }

    fn nearest_validated(
        &self,
        target: &[f64],
        out: &mut [i64],
        radius_sq: f64,
        node_budget: u64,
        scratch: &mut EnumerationScratch,
    ) -> Result<u64, DecodeError> {
        let n = self.dim();
        scratch.reserve_core(n);
        if n < ITERATIVE_DIMENSION {
            let mut search = RecursiveSearch {
                mu: &self.mu,
                weights: &self.weights,
                target,
                point: &mut scratch.point[..n],
                best: &mut scratch.best[..n],
                diff: &mut scratch.diff[..n],
                radius_sq,
                node_budget,
                nodes: 0,
                found: false,
            };
            search.run(n, 0.0)?;
            if !search.found {
                return Err(DecodeError::OutsideRadius { radius_sq });
            }
            out.copy_from_slice(search.best);
            return Ok(search.nodes);
        }
        scratch.reserve_state(n);

        let mut search = Search {
            mu: &self.mu,
            weights: &self.weights,
            target,
            point: &mut scratch.point[..n],
            best: &mut scratch.best[..n],
            diff: &mut scratch.diff[..n],
            partials: &mut scratch.partials[..n],
            states: &mut scratch.states[..n],
            radius_sq,
            node_budget,
            nodes: 0,
            found: false,
        };
        search.run()?;
        if !search.found {
            return Err(DecodeError::OutsideRadius { radius_sq });
        }
        out.copy_from_slice(search.best);
        Ok(search.nodes)
    }

    /// Finds the nearest point using a validated lattice candidate as the
    /// initial proof radius.
    ///
    /// This unstable entry point is reachable only through `internals`. The
    /// candidate is an integer basis-coordinate vector. Its supplied squared
    /// radius is checked against the prepared triangular metric before search,
    /// so it can only tighten the proof tree, never prune the candidate itself.
    ///
    /// # Errors
    ///
    /// As [`nearest`](Self::nearest), plus [`DecodeError::InvalidRadius`] when
    /// the supplied candidate lies outside `radius_sq`.
    #[cfg(feature = "internals")]
    pub(crate) fn nearest_seeded(
        &self,
        target: &[f64],
        out: &mut [i64],
        candidate: &[i64],
        radius_sq: f64,
        node_budget: u64,
        scratch: &mut EnumerationScratch,
    ) -> Result<u64, DecodeError> {
        let n = self.dim();
        validate(n, target, out.len(), radius_sq)?;
        if candidate.len() != n {
            return Err(DecodeError::LengthMismatch {
                expected: n,
                found: candidate.len(),
            });
        }
        scratch.reserve_core(n);
        let actual_sq = triangular_distance(
            &self.mu,
            &self.weights,
            target,
            candidate,
            &mut scratch.diff[..n],
        )?;
        if actual_sq > radius_sq {
            return Err(DecodeError::InvalidRadius { radius_sq });
        }
        let envelope = f64::EPSILON * radius_sq.abs().max(1.0) * (4 * n) as f64;
        self.nearest_validated(target, out, radius_sq + envelope, node_budget, scratch)
    }

    /// Finds the unrestricted nearest lattice point.
    ///
    /// Babai nearest-plane supplies a finite radius containing a lattice point;
    /// Schnorr–Euchner then proves the maximum-likelihood answer inside that
    /// radius. The Babai point is only a bound and is never returned unless the
    /// exhaustive search proves it.
    ///
    /// # Errors
    ///
    /// As [`nearest`](Self::nearest), except the radius cannot be empty because
    /// it is derived from an actual lattice point.
    pub fn nearest_ml(
        &self,
        target: &[f64],
        out: &mut [i64],
        node_budget: u64,
        scratch: &mut EnumerationScratch,
    ) -> Result<u64, DecodeError> {
        let n = self.dim();
        validate(n, target, out.len(), 0.0)?;
        scratch.reserve_core(n);
        let mut candidate_sq = 0.0;
        for level in (0..n).rev() {
            let value = center_from_diff(&self.mu, target, &scratch.diff[..n], level)?;
            if value.abs() > COORD_LIMIT {
                return Err(DecodeError::CoordinateOutOfRange { index: level });
            }
            let chosen = round_away(value);
            scratch.best[level] = chosen;
            scratch.diff[level] = target[level] - chosen as f64;
            let delta = value - chosen as f64;
            candidate_sq += self.weights[level] * delta * delta;
        }
        if !candidate_sq.is_finite() {
            return Err(DecodeError::InvalidRadius {
                radius_sq: candidate_sq,
            });
        }
        let envelope = f64::EPSILON * candidate_sq.abs().max(1.0) * (4 * n) as f64;
        self.nearest_validated(target, out, candidate_sq + envelope, node_budget, scratch)
    }

    /// Returns every lattice point inside `radius_sq`.
    ///
    /// Results are ordered by increasing squared distance, then by
    /// lexicographic integer coordinates. Unlike nearest-point mode, the radius
    /// is fixed and never shrinks.
    ///
    /// # Errors
    ///
    /// As [`nearest`](Self::nearest), except an empty ball returns an empty
    /// list rather than [`DecodeError::OutsideRadius`].
    pub fn list(
        &self,
        target: &[f64],
        radius_sq: f64,
        node_budget: u64,
        scratch: &mut EnumerationScratch,
    ) -> Result<Vec<ListPoint>, DecodeError> {
        let n = self.dim();
        validate(n, target, n, radius_sq)?;
        scratch.reserve_core(n);
        if n < ITERATIVE_DIMENSION {
            let mut list = Vec::new();
            let mut walk = RecursiveListSearch {
                mu: &self.mu,
                weights: &self.weights,
                target,
                point: &mut scratch.point[..n],
                diff: &mut scratch.diff[..n],
                radius_sq,
                node_budget,
                nodes: 0,
                list: &mut list,
            };
            walk.run(n, 0.0)?;
            list.sort_unstable_by(|a, b| {
                a.distance_sq
                    .total_cmp(&b.distance_sq)
                    .then_with(|| a.point.cmp(&b.point))
            });
            return Ok(list);
        }
        scratch.reserve_state(n);

        let mut list = Vec::new();
        let mut walk = ListSearch {
            mu: &self.mu,
            weights: &self.weights,
            target,
            point: &mut scratch.point[..n],
            diff: &mut scratch.diff[..n],
            partials: &mut scratch.partials[..n],
            states: &mut scratch.states[..n],
            radius_sq,
            node_budget,
            nodes: 0,
            list: &mut list,
        };
        walk.run()?;
        list.sort_unstable_by(|a, b| {
            a.distance_sq
                .total_cmp(&b.distance_sq)
                .then_with(|| a.point.cmp(&b.point))
        });
        Ok(list)
    }
}

/// Prepared nearest-point search over an LLL-reduced basis.
///
/// Targets and answers remain in the caller's original basis coordinates.
/// Construction reduces the Gram matrix, computes the unimodular basis change
/// and its exact inverse, and prepares deterministic binary64 Schnorr–Euchner
/// search over exact fraction-free GSO factors converted to `f64` at
/// preparation. Equal-distance ties are resolved with lexicographic tie
/// ordering in the reduced basis coordinates before mapping back; reported node
/// counts belong to the transformed proof tree.
#[derive(Debug, Clone)]
pub struct PreparedEnumerator<T: Int> {
    enumerator: Enumerator<T>,
    transform: IntMatrix<T>,
    inverse_f64: Vec<f64>,
}

impl<T: Int> PreparedEnumerator<T> {
    /// Reduces `gram` at `delta` and prepares enumeration over the result.
    ///
    /// # Errors
    ///
    /// As [`lll`], [`unimodular_inverse`], and [`Enumerator::new`]:
    /// [`PrepareError::Reduce`] on reduction or factorization failure,
    /// [`PrepareError::Lattice`] if constructing the exact unimodular inverse
    /// fails, or [`PrepareError::Range`] on integer overflow.
    pub fn new(gram: &Gram<T>, delta: Delta) -> Result<Self, PrepareError> {
        let reduced = lll(gram, delta)?;
        let inverse = unimodular_inverse(&reduced.transform)?;
        let n = reduced.gram.dim();
        let mut inverse_f64 = vec![0.0; n * n];
        for column in 0..n {
            for row in 0..n {
                inverse_f64[column * n + row] = inverse.get(row, column).widen() as f64;
            }
        }
        let enumerator = Enumerator::new(&reduced.gram)?;
        Ok(Self {
            enumerator,
            transform: reduced.transform,
            inverse_f64,
        })
    }

    /// Lattice dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.enumerator.dim()
    }

    /// Unimodular map from reduced coordinates to original coordinates.
    #[must_use]
    pub const fn transform(&self) -> &IntMatrix<T> {
        &self.transform
    }

    /// Finds and proves the globally nearest point.
    ///
    /// `target` and `out` use the original basis coordinates. Search runs in
    /// deterministic binary64 arithmetic over the reduced basis's prepared
    /// `f64` GSO factors, with lexicographic tie ordering in the reduced basis
    /// coordinates; the returned node count is for enumeration in the reduced
    /// basis.
    ///
    /// # Errors
    ///
    /// As [`Enumerator::nearest_ml`], plus [`DecodeError::Range`] if mapping
    /// the exact reduced answer back exceeds `i64`.
    pub fn nearest_ml(
        &self,
        target: &[f64],
        out: &mut [i64],
        node_budget: u64,
        scratch: &mut PreparedEnumerationScratch,
    ) -> Result<u64, DecodeError> {
        let n = self.dim();
        validate(n, target, out.len(), 0.0)?;
        scratch.reserve(n);
        for (column, slot) in scratch.transformed_target[..n].iter_mut().enumerate() {
            let mut total = 0.0;
            let col_slice = &self.inverse_f64[column * n..(column + 1) * n];
            for (&value, &coeff) in target.iter().zip(col_slice) {
                total += value * coeff;
            }
            *slot = total;
        }

        let nodes = self.enumerator.nearest_ml(
            &scratch.transformed_target[..n],
            &mut scratch.reduced_point[..n],
            node_budget,
            &mut scratch.enumeration,
        )?;
        for (column, mapped) in scratch.mapped_point[..n].iter_mut().enumerate() {
            let mut total = 0i128;
            for (row, &reduced) in scratch.reduced_point[..n].iter().enumerate() {
                let product = i128::from(reduced)
                    .checked_mul(self.transform.get(row, column).widen())
                    .ok_or(RangeError::Overflow {
                        op: Op::Mul,
                        width_bits: i128::BITS,
                    })?;
                total = total.checked_add(product).ok_or(RangeError::Overflow {
                    op: Op::Add,
                    width_bits: i128::BITS,
                })?;
            }
            *mapped = <i64 as Int>::narrow(total)?;
        }
        out.copy_from_slice(&scratch.mapped_point[..n]);
        Ok(nodes)
    }
}

fn validate(
    dimension: usize,
    target: &[f64],
    output_len: usize,
    radius_sq: f64,
) -> Result<(), DecodeError> {
    crate::validate_lengths(target.len(), output_len, dimension)?;
    crate::validate_coords(target)?;
    if !radius_sq.is_finite() || radius_sq < 0.0 {
        return Err(DecodeError::InvalidRadius { radius_sq });
    }
    Ok(())
}

#[inline]
fn center_from_diff(
    mu: &[f64],
    target: &[f64],
    diff: &[f64],
    level: usize,
) -> Result<f64, DecodeError> {
    let n = target.len();
    let mut value = target[level];
    let start = level + 1;
    if start < n {
        let row = &mu[level * n + start..level * n + n];
        let d = &diff[start..n];
        for (&dj, &mu_jl) in d.iter().zip(row) {
            value += dj * mu_jl;
        }
    }
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DecodeError::NonFinite { index: level })
    }
}

#[cfg(feature = "internals")]
fn triangular_distance(
    mu: &[f64],
    weights: &[f64],
    target: &[f64],
    point: &[i64],
    diff: &mut [f64],
) -> Result<f64, DecodeError> {
    let mut total = 0.0;
    for level in (0..target.len()).rev() {
        let value = center_from_diff(mu, target, diff, level)?;
        let chosen = point[level];
        diff[level] = target[level] - chosen as f64;
        let delta = value - chosen as f64;
        total += weights[level] * delta * delta;
    }
    if total.is_finite() {
        Ok(total)
    } else {
        Err(DecodeError::InvalidRadius { radius_sq: total })
    }
}

struct RecursiveSearch<'a> {
    mu: &'a [f64],
    weights: &'a [f64],
    target: &'a [f64],
    point: &'a mut [i64],
    best: &'a mut [i64],
    diff: &'a mut [f64],
    radius_sq: f64,
    node_budget: u64,
    nodes: u64,
    found: bool,
}

impl RecursiveSearch<'_> {
    #[inline]
    fn consider(&mut self, distance_sq: f64) {
        let replace = !self.found
            || distance_sq < self.radius_sq
            || (distance_sq.total_cmp(&self.radius_sq) == Ordering::Equal
                && self.point < self.best);
        if replace {
            self.best.copy_from_slice(self.point);
            self.radius_sq = distance_sq;
            self.found = true;
        }
    }

    fn run(&mut self, depth: usize, partial: f64) -> Result<(), DecodeError> {
        if depth == 0 {
            self.consider(partial);
            return Ok(());
        }
        let level = depth - 1;
        let value = center_from_diff(self.mu, self.target, self.diff, level)?;
        let weight = self.weights[level];
        let Some((mut state, mut next)) =
            LevelState::enter(value, partial, self.radius_sq, weight, level)?
        else {
            return Ok(());
        };
        let t_level = self.target[level];
        loop {
            if self.nodes >= self.node_budget {
                return Err(DecodeError::BudgetExhausted {
                    nodes: self.nodes,
                    radius_sq: self.radius_sq,
                });
            }
            self.nodes += 1;
            let candidate = state.candidate;
            self.point[level] = candidate;
            if level == 0 {
                self.consider(next);
            } else {
                self.diff[level] = t_level - candidate as f64;
                self.run(level, next)?;
            }
            if !state.advance() {
                break;
            }
            let delta = state.center - state.candidate as f64;
            next = partial + weight * delta * delta;
            if next > self.radius_sq {
                break;
            }
        }
        Ok(())
    }
}

struct RecursiveListSearch<'a> {
    mu: &'a [f64],
    weights: &'a [f64],
    target: &'a [f64],
    point: &'a mut [i64],
    diff: &'a mut [f64],
    radius_sq: f64,
    node_budget: u64,
    nodes: u64,
    list: &'a mut Vec<ListPoint>,
}

impl RecursiveListSearch<'_> {
    fn run(&mut self, depth: usize, partial: f64) -> Result<(), DecodeError> {
        if depth == 0 {
            self.list.push(ListPoint {
                point: self.point.to_vec(),
                distance_sq: if partial == 0.0 { 0.0 } else { partial },
            });
            return Ok(());
        }
        let level = depth - 1;
        let value = center_from_diff(self.mu, self.target, self.diff, level)?;
        let weight = self.weights[level];
        let Some((mut state, mut next)) =
            LevelState::enter(value, partial, self.radius_sq, weight, level)?
        else {
            return Ok(());
        };
        let t_level = self.target[level];
        loop {
            if self.nodes >= self.node_budget {
                return Err(DecodeError::BudgetExhausted {
                    nodes: self.nodes,
                    radius_sq: self.radius_sq,
                });
            }
            self.nodes += 1;
            let candidate = state.candidate;
            self.point[level] = candidate;
            if level == 0 {
                self.list.push(ListPoint {
                    point: self.point.to_vec(),
                    distance_sq: if next == 0.0 { 0.0 } else { next },
                });
            } else {
                self.diff[level] = t_level - candidate as f64;
                self.run(level, next)?;
            }
            if !state.advance() {
                break;
            }
            let delta = state.center - state.candidate as f64;
            next = partial + weight * delta * delta;
            if next > self.radius_sq {
                break;
            }
        }
        Ok(())
    }
}

struct Search<'a> {
    mu: &'a [f64],
    weights: &'a [f64],
    target: &'a [f64],
    point: &'a mut [i64],
    best: &'a mut [i64],
    diff: &'a mut [f64],
    partials: &'a mut [f64],
    states: &'a mut [LevelState],
    radius_sq: f64,
    node_budget: u64,
    nodes: u64,
    found: bool,
}

impl Search<'_> {
    #[inline]
    fn consider(&mut self, distance_sq: f64) {
        let replace = !self.found
            || distance_sq < self.radius_sq
            || (distance_sq.total_cmp(&self.radius_sq) == Ordering::Equal
                && self.point < self.best);
        if replace {
            self.best.copy_from_slice(self.point);
            self.radius_sq = distance_sq;
            self.found = true;
        }
    }

    #[inline]
    fn backtrack(&mut self, mut level: usize) -> Result<Option<(usize, f64)>, DecodeError> {
        let last = self.target.len() - 1;
        loop {
            if level == last {
                return Ok(None);
            }
            level += 1;
            if self.states[level].advance() {
                let c = self.states[level].candidate;
                let delta = self.states[level].center - c as f64;
                let candidate_next = self.partials[level] + self.weights[level] * delta * delta;
                if candidate_next <= self.radius_sq {
                    if self.nodes >= self.node_budget {
                        return Err(DecodeError::BudgetExhausted {
                            nodes: self.nodes,
                            radius_sq: self.radius_sq,
                        });
                    }
                    self.nodes += 1;
                    self.point[level] = c;
                    self.diff[level] = self.target[level] - c as f64;
                    return Ok(Some((level - 1, candidate_next)));
                }
            }
        }
    }

    fn run(&mut self) -> Result<(), DecodeError> {
        let n = self.target.len();
        debug_assert!(n >= 2);
        let mut level = n - 1;
        let mut partial = 0.0;
        loop {
            let value = center_from_diff(self.mu, self.target, self.diff, level)?;
            let weight = self.weights[level];
            let Some((mut state, mut next)) =
                LevelState::enter(value, partial, self.radius_sq, weight, level)?
            else {
                let Some((next_level, next_partial)) = self.backtrack(level)? else {
                    return Ok(());
                };
                level = next_level;
                partial = next_partial;
                continue;
            };
            self.partials[level] = partial;
            if level == 0 {
                // Tight leaf loop avoids reloading state slices for every sibling.
                loop {
                    if self.nodes >= self.node_budget {
                        return Err(DecodeError::BudgetExhausted {
                            nodes: self.nodes,
                            radius_sq: self.radius_sq,
                        });
                    }
                    self.nodes += 1;
                    self.point[0] = state.candidate;
                    self.consider(next);
                    if !state.advance() {
                        break;
                    }
                    let delta = state.center - state.candidate as f64;
                    next = partial + weight * delta * delta;
                    if next > self.radius_sq {
                        break;
                    }
                }
                let Some((next_level, next_partial)) = self.backtrack(0)? else {
                    return Ok(());
                };
                level = next_level;
                partial = next_partial;
                continue;
            }
            if self.nodes >= self.node_budget {
                return Err(DecodeError::BudgetExhausted {
                    nodes: self.nodes,
                    radius_sq: self.radius_sq,
                });
            }
            self.nodes += 1;
            let c = state.candidate;
            self.point[level] = c;
            self.diff[level] = self.target[level] - c as f64;
            self.states[level] = state;
            level -= 1;
            partial = next;
        }
    }
}

struct ListSearch<'a> {
    mu: &'a [f64],
    weights: &'a [f64],
    target: &'a [f64],
    point: &'a mut [i64],
    diff: &'a mut [f64],
    partials: &'a mut [f64],
    states: &'a mut [LevelState],
    radius_sq: f64,
    node_budget: u64,
    nodes: u64,
    list: &'a mut Vec<ListPoint>,
}

impl ListSearch<'_> {
    #[inline]
    fn backtrack(&mut self, mut level: usize) -> Result<Option<(usize, f64)>, DecodeError> {
        let last = self.target.len() - 1;
        loop {
            if level == last {
                return Ok(None);
            }
            level += 1;
            if self.states[level].advance() {
                let c = self.states[level].candidate;
                let delta = self.states[level].center - c as f64;
                let candidate_next = self.partials[level] + self.weights[level] * delta * delta;
                if candidate_next <= self.radius_sq {
                    if self.nodes >= self.node_budget {
                        return Err(DecodeError::BudgetExhausted {
                            nodes: self.nodes,
                            radius_sq: self.radius_sq,
                        });
                    }
                    self.nodes += 1;
                    self.point[level] = c;
                    self.diff[level] = self.target[level] - c as f64;
                    return Ok(Some((level - 1, candidate_next)));
                }
            }
        }
    }

    fn run(&mut self) -> Result<(), DecodeError> {
        let n = self.target.len();
        debug_assert!(n >= 2);
        let mut level = n - 1;
        let mut partial = 0.0;
        loop {
            let value = center_from_diff(self.mu, self.target, self.diff, level)?;
            let weight = self.weights[level];
            let Some((mut state, mut next)) =
                LevelState::enter(value, partial, self.radius_sq, weight, level)?
            else {
                let Some((next_level, next_partial)) = self.backtrack(level)? else {
                    return Ok(());
                };
                level = next_level;
                partial = next_partial;
                continue;
            };
            self.partials[level] = partial;
            if level == 0 {
                loop {
                    if self.nodes >= self.node_budget {
                        return Err(DecodeError::BudgetExhausted {
                            nodes: self.nodes,
                            radius_sq: self.radius_sq,
                        });
                    }
                    self.nodes += 1;
                    self.point[0] = state.candidate;
                    self.list.push(ListPoint {
                        point: self.point.to_vec(),
                        distance_sq: if next == 0.0 { 0.0 } else { next },
                    });
                    if !state.advance() {
                        break;
                    }
                    let delta = state.center - state.candidate as f64;
                    next = partial + weight * delta * delta;
                    if next > self.radius_sq {
                        break;
                    }
                }
                let Some((next_level, next_partial)) = self.backtrack(0)? else {
                    return Ok(());
                };
                level = next_level;
                partial = next_partial;
                continue;
            }
            if self.nodes >= self.node_budget {
                return Err(DecodeError::BudgetExhausted {
                    nodes: self.nodes,
                    radius_sq: self.radius_sq,
                });
            }
            self.nodes += 1;
            let c = state.candidate;
            self.point[level] = c;
            self.diff[level] = self.target[level] - c as f64;
            self.states[level] = state;
            level -= 1;
            partial = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{EnumerationScratch, Enumerator, PreparedEnumerationScratch, PreparedEnumerator};
    use crate::{COORD_LIMIT, DecodeError, PrepareError};
    use lattica::basis::Gram;
    use lattica::reduce::Delta;

    fn coupled_24_gram() -> Gram<i64> {
        let mut data = vec![0i64; 24 * 24];
        for i in 0..24 {
            data[i * 24 + i] = 1;
        }
        data[0] = 9;
        data[23 * 24 + 23] = 2;
        data[23] = 3;
        data[23 * 24] = 3;
        Gram::from_rows(24, &data).unwrap()
    }

    #[test]
    fn validation_checks_lengths_coords_and_radius_without_mutating_output() {
        let gram = Gram::<i64>::from_rows(2, &[1, 0, 0, 1]).unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();
        let mut scratch = EnumerationScratch::new();
        let mut out = [99i64; 2];

        assert_eq!(
            enumerator.nearest(&[0.0], &mut out, 1.0, 100, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 2,
                found: 1,
            })
        );
        assert_eq!(out, [99, 99]);

        let mut short_out = [99i64; 1];
        assert_eq!(
            enumerator.nearest(&[0.0, 0.0], &mut short_out, 1.0, 100, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 2,
                found: 1,
            })
        );
        assert_eq!(short_out, [99]);

        assert_eq!(
            enumerator.nearest(&[0.0, f64::NAN], &mut out, 1.0, 100, &mut scratch),
            Err(DecodeError::NonFinite { index: 1 })
        );
        assert_eq!(out, [99, 99]);

        assert_eq!(
            enumerator.nearest(&[0.0, COORD_LIMIT * 2.0], &mut out, 1.0, 100, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 1 })
        );
        assert_eq!(out, [99, 99]);

        assert_eq!(
            enumerator.nearest(&[0.0, 0.0], &mut out, -0.5, 100, &mut scratch),
            Err(DecodeError::InvalidRadius { radius_sq: -0.5 })
        );
        assert_eq!(
            enumerator.nearest(&[0.0, 0.0], &mut out, f64::INFINITY, 100, &mut scratch),
            Err(DecodeError::InvalidRadius {
                radius_sq: f64::INFINITY,
            })
        );
        assert_eq!(out, [99, 99]);
    }

    #[test]
    fn derived_center_out_of_range_is_rejected() {
        // Basis rows [1, 0] and [1000, 1] -> mu(1, 0) = 1000.0.
        let gram = Gram::<i64>::from_rows(2, &[1, 1000, 1000, 1_000_001]).unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();
        let mut scratch = EnumerationScratch::new();
        let mut out = [7i64; 2];
        let target = [COORD_LIMIT - 100.0, 0.25];

        assert_eq!(
            enumerator.nearest(&target, &mut out, 100.0, 1000, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 0 })
        );
        assert_eq!(out, [7, 7]);

        assert_eq!(
            enumerator.list(&target, 100.0, 1000, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 0 })
        );
    }

    #[test]
    fn iterative_search_matches_direct_center_without_cancellation_drift() {
        let gram = coupled_24_gram();
        let enumerator = Enumerator::new(&gram).unwrap();
        let mut scratch = EnumerationScratch::new();
        let mut target = [0.0f64; 24];
        target[0] = -(0.5 * (1.0 / 3.0));
        target[23] = 1_000_000_000_000.5;

        let mut out = [0i64; 24];
        enumerator
            .nearest(&target, &mut out, 0.25, 10_000, &mut scratch)
            .unwrap();
        let mut expected = [0i64; 24];
        expected[23] = 1_000_000_000_000;
        assert_eq!(out, expected);

        let points = enumerator
            .list(&target, 0.25, 10_000, &mut scratch)
            .unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].point(), &expected);
        assert!((points[0].distance_sq() - 0.25).abs() < 1e-15);

        let mut ml_out = [0i64; 24];
        enumerator
            .nearest_ml(&target, &mut ml_out, 10_000, &mut scratch)
            .unwrap();
        assert_eq!(ml_out, expected);
    }

    #[test]
    fn boundary_pruning_keeps_points_on_conservative_sum() {
        // Recursive (dim 2): partial = 3 * 2^-55 = 1.5 * 2^-54,
        // term = 0.5 - 2^-54, radius_sq = 0.5.
        // `radius_sq - partial` rounds down to `0.5 - 2^-53` < `term`, whereas
        // `partial + term` rounds down to `0.5 <= radius_sq`.
        let radius_sq = 0.5;
        let t0 = 1.0 / f64::from(1u32 << 27);
        let t1 = 1.0 / f64::from(1u32 << 28);
        let gram2 = Gram::<i64>::from_rows(2, &[(1i64 << 53) - 1, 0, 0, 6]).unwrap();
        let enum2 = Enumerator::new(&gram2).unwrap();
        let mut scratch = EnumerationScratch::new();
        let mut out2 = [9i64; 2];
        enum2
            .nearest(&[t0, t1], &mut out2, radius_sq, 1000, &mut scratch)
            .unwrap();
        assert_eq!(out2, [0, 0]);
        let list2 = enum2
            .list(&[t0, t1], radius_sq, 1000, &mut scratch)
            .unwrap();
        assert_eq!(list2.len(), 1);
        assert_eq!(list2[0].point(), &[0, 0]);
        assert!((list2[0].distance_sq() - 0.5).abs() < 1e-16);

        // Iterative (dim 24): exercises Search and ListSearch with the same edge.
        let mut data24 = vec![0i64; 24 * 24];
        for i in 0..24 {
            data24[i * 24 + i] = 1;
        }
        data24[0] = (1i64 << 53) - 1;
        data24[24 + 1] = 6;
        let gram24 = Gram::<i64>::from_rows(24, &data24).unwrap();
        let enum24 = Enumerator::new(&gram24).unwrap();
        let mut target24 = [0.0f64; 24];
        target24[0] = t0;
        target24[1] = t1;
        let mut out24 = [9i64; 24];
        enum24
            .nearest(&target24, &mut out24, radius_sq, 1000, &mut scratch)
            .unwrap();
        assert_eq!(out24, [0; 24]);
        let list24 = enum24
            .list(&target24, radius_sq, 1000, &mut scratch)
            .unwrap();
        assert_eq!(list24.len(), 1);
        assert_eq!(list24[0].point(), &[0; 24]);
        assert!((list24[0].distance_sq() - 0.5).abs() < 1e-16);
    }

    #[test]
    fn prepared_enumerator_validates_maps_and_reports_prepare_errors() {
        let non_pd = Gram::<i64>::from_rows(2, &[1, 2, 2, 1]).unwrap();
        assert!(matches!(
            PreparedEnumerator::new(&non_pd, Delta::STRONG),
            Err(PrepareError::Reduce(_))
        ));

        let gram = Gram::<i64>::from_rows(2, &[1, 10_000, 10_000, 100_000_001]).unwrap();
        let prepared = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
        let mut scratch = PreparedEnumerationScratch::new();
        let mut out = [42i64; 2];

        assert_eq!(
            prepared.nearest_ml(&[0.0, COORD_LIMIT * 2.0], &mut out, 1000, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 1 })
        );
        assert_eq!(out, [42, 42]);

        // Transformed target overflows COORD_LIMIT even though input is valid.
        assert_eq!(
            prepared.nearest_ml(&[0.0, COORD_LIMIT / 100.0], &mut out, 1000, &mut scratch),
            Err(DecodeError::CoordinateOutOfRange { index: 0 })
        );
        assert_eq!(out, [42, 42]);

        prepared
            .nearest_ml(&[1.2, -0.3], &mut out, 1000, &mut scratch)
            .unwrap();
        assert_eq!(out, [-2999, 0]);
    }

    #[test]
    fn zero_dimension_gram_is_handled_cleanly() {
        let gram = Gram::<i64>::from_rows(0, &[]).unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();
        let prepared = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
        let mut scratch = EnumerationScratch::new();
        let mut p_scratch = PreparedEnumerationScratch::new();
        let mut out = [0i64; 0];

        assert_eq!(
            enumerator.nearest(&[], &mut out, 0.0, 10, &mut scratch),
            Ok(0)
        );
        assert_eq!(
            enumerator.nearest_ml(&[], &mut out, 10, &mut scratch),
            Ok(0)
        );
        assert_eq!(
            prepared.nearest_ml(&[], &mut out, 10, &mut p_scratch),
            Ok(0)
        );
        let list = enumerator.list(&[], 0.0, 10, &mut scratch).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].point(), []);
    }

    #[cfg(feature = "internals")]
    #[test]
    fn nearest_seeded_validates_candidate_and_radius() {
        let gram = Gram::<i64>::from_rows(2, &[1, 0, 0, 1]).unwrap();
        let enumerator = Enumerator::new(&gram).unwrap();
        let mut scratch = EnumerationScratch::new();
        let mut out = [5i64; 2];

        assert_eq!(
            enumerator.nearest_seeded(&[0.2, 0.3], &mut out, &[0], 1.0, 100, &mut scratch),
            Err(DecodeError::LengthMismatch {
                expected: 2,
                found: 1,
            })
        );
        assert_eq!(
            enumerator.nearest_seeded(&[0.2, 0.3], &mut out, &[0, 0], 0.05, 100, &mut scratch),
            Err(DecodeError::InvalidRadius { radius_sq: 0.05 })
        );
        assert_eq!(out, [5, 5]);

        enumerator
            .nearest_seeded(&[0.2, 0.3], &mut out, &[0, 0], 0.5, 100, &mut scratch)
            .unwrap();
        assert_eq!(out, [0, 0]);
    }
}
