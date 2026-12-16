# Changelog

All notable changes to `lattica-engine` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## [0.1.0] - 2026-12-14

### Added

- **Decode seam:** `Quantizer` (`dim`, `scale`, `nearest`, `nearest_batch`),
  caller-owned `Scratch`, flat strided `nearest_batch`, strict input validation
  against `COORD_LIMIT`, and crate-owned `error::{DecodeError, PrepareError}`
  re-exported at the crate root.
- **Closed-form Conway–Sloane decoders** (`closed`) for `Z^n`, `A_n`, `D_n`,
  and `D_n^+` (`E_8` at `n = 8`) with specified wire-format tie rules: rounding
  ties away from zero, worst-coordinate ties at the lowest index, and `D_n^+`
  preference for the `D_n` coset, using fixed scalar binary64 operation
  ordering without FMA or reassociation.
- **Babai rounding and nearest-plane** (`babai::{coefficients, round,
  nearest_plane, distance_sq}`) for bounded-work approximations over basis
  coefficients.
- **Budgeted Schnorr–Euchner enumeration** (`enumerate::{Enumerator,
  PreparedEnumerator, EnumerationScratch, PreparedEnumerationScratch,
  ListPoint}`) with hard node budgets for sphere, unrestricted ML, and
  radius-list queries.
- **Exact maximum-likelihood `BW_16` and Leech (`Λ_24`) decoders** (`highdim::
  {BarnesWall16, Leech24, AmbientScratch}`) returning exact scaled numerators
  over `2` and `sqrt(8)`.
- **`mod Λ` shaping and scaling** (`modulo::{mod_lattice,
  mod_lattice_dithered, Scaled}`).
- **Construction A decoding** (`construction::{CodeMembership, ConstructionA}`)
  over a soft-cost code seam so lattice decisions are maximum-likelihood
  whenever the caller's code decoder is.
- **Dispatched SIMD batch kernels** under `simd` (`simdispatch`-selected AVX2
  via safe `archmage` capability tokens) behind `Quantizer::nearest_batch`,
  bit-identical to scalar per-vector execution including ties and
  prefix-preserved error writes.
- **Visibility-only `internals` facade** (`lattica_engine::internals`, `K5`)
  for benchmarks and differential tests, exempt from stability guarantees.
- **Standalone repository tooling:** `justfile`, `scripts/`, `UNSAFE.md`, and
  `CONTRIBUTING.md`.

### Changed

- **Breaking:** Renamed the published crate from `lattice-engine`
  (`lattice_engine`) to `lattica-engine` (`lattica_engine`) for crates.io
  publication; migrate imports from `lattice_engine` to `lattica_engine`.
- **Breaking:** Moved `DecodeError` from `lattica::error::DecodeError` into
  `lattica_engine::error::DecodeError` (re-exported at the crate root) and
  introduced `error::PrepareError` (`Lattice`, `Reduce`, `Range`). Migrate
  imports from `lattica::error::DecodeError` to
  `lattica_engine::{DecodeError, PrepareError}`.
- **Breaking:** Replaced `BatchFamily`, `Quantizer::batch_family`, and the
  public `DISPATCH_MIN_VECTORS` constant with `Quantizer::nearest_batch`,
  keeping dispatch thresholds and backend-internal families out of the stable
  public API.
- **Breaking:** Consolidated unstable helper entry points
  (`an_nearest_sorted`, `nearest_seeded`, and `kernel` references/telemetry)
  behind the single `lattica_engine::internals` facade (`K5`).
- Aligned runtime dependencies to published exact pins `lattica = "=1.2.0"`,
  `simdispatch = "=0.2.1"`, and `archmage = "=0.9.33"`; consumers depending
  directly on `archmage` or `lattica` must match these pins.
- Migrated `BarnesWall16` and `Leech24` preparation onto `lattica::basis::ScaledBasis`
  presentations.
- Moved the LGPL `fplll` comparison harness out of `benches/` into
  `external/bench-fplll/`, outside the crate package `include` list, and
  adopted the `v0` → `main` branch model for `0.x` development.

### Fixed

- Hardened input validation, scratch management, and arithmetic across
  `Scaled`, `mod_lattice_dithered`, `DnPlus`, `An`, `Enumerator`, and
  `ConstructionA`:
  - Distinguished `DecodeError::CoordinateOutOfRange` (finite coordinates
    exceeding `COORD_LIMIT`) from `DecodeError::NonFinite`, added
    `DecodeError::InvalidScale`, and enforced transactional output preservation
    on rejected calls.
  - Fixed `Scaled` and `mod_lattice_dithered` nested `Scratch` frame staging,
    `Scaled::new` error reporting (`LatticeError::InvalidScale`), non-finite
    dither validation, and checked multiplication overflow handling.
  - Fixed `An` split integer/residual hyperplane projection, `DnPlus`
    coset/distance evaluation, `Enumerator` radius and range checks, and
    `ConstructionA` slice-shape (`RangeError::Shape`), covolume cancellation,
    residue-range (`InvalidCodeword`), and cost-table allocation checks.
