# AGENTS.md — `lattica-engine`

Crate-local operating guide for `lattica-engine` (shared ecosystem rules live
in root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`). User-facing scope,
features, and examples live in `README.md`; this file does not repeat them.

- **Public measurements:** `BENCHMARKS.md`
- **Release notes and migration:** `CHANGELOG.md`
- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & release flow:** `CONTRIBUTING.md` (branch → `v0` → `main`)

---

## Scope & Tooling Quick Start

`lattica-engine` owns lattice-point decisions — closest-vector, sphere, list,
maximum-likelihood, `mod Λ` shaping, and Construction A soft-cost decoding —
one layer above `lattica` (`X1`, `X5`). `lattica` owns exact lattice arithmetic,
reduction, named constructions, structural enumeration, and real-vector
transforms; finite fields (`fgf`), graphs (`fgraph`), codecs, and lattice
cryptography are out of scope.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.89`, edition 2024).
- `just test [ARGS]` / `just test tiers` — host tests, or every backend tier.
- `just validate` / `just validate <check>` — full PR gate or a single check
  (`lint`, `doc`, `deps`, `features`, `tiers`, `miri`, `coverage`, `msrv`,
  `cross`, `package`).
- `just bench <mode> [ARGS]` — Criterion, CSV, fplll, and perf modes (run under
  `etale-bench`, pinned to `ETALE_CORE`, per `B2`).

---

## Closed Public Module Surface (`A1`, `A2`)

| Module | Holds |
| --- | --- |
| crate root | Re-exports `Quantizer`, `Scratch`, `COORD_LIMIT`, `nearest_batch`, primary family/decoder types, and `DecodeError` / `PrepareError` |
| `babai` | `coefficients`, `round`, `nearest_plane`, `distance_sq` |
| `closed` | `Zn`, `Dn`, `An`, `DnPlus`, `e8`, `round_nearest`, `round_nearest_flipped` |
| `construction` | `CodeMembership`, `ConstructionA` |
| `enumerate` | `Enumerator`, `PreparedEnumerator`, `EnumerationScratch`, `PreparedEnumerationScratch`, `ListPoint` |
| `error` | `DecodeError`, `PrepareError` (crate-owned errors wrapping `lattica` errors) |
| `highdim` | `BarnesWall16`, `Leech24`, `AmbientScratch` |
| `modulo` | `mod_lattice`, `mod_lattice_dithered`, `Scaled` |
| `internals` | Feature-gated, visibility-only facade (`K5`); no stability promise |

- `kernel` is private (`mod kernel;`). Stable APIs expose no tier lists,
  dispatch thresholds, route enums, or kernel names (`A2`).

---

## Error Classification (`A3`)

Following `lattica`'s `Result`-reporting convention, `lattica-engine` reports
existing slice, length, and geometry mismatches in public decode, prepare, and
construction APIs through `Result` rather than panics, so rejected calls are
observable without unwinding. Changing a row is a breaking change.

| Check | Class |
| --- | --- |
| Invalid family rank, zero code length, zero/non-divisible covolume | `Result`: `LatticeError::Degenerate` |
| Construction A modulus `< 2` | `Result`: `LatticeError::BadModulus` |
| `Scaled::new` factor `≤ 0` | `Result`: `LatticeError::InvalidScale` |
| `ConstructionA::contains` slice length mismatch | `Result`: `LatticeError::Range(RangeError::Shape)` |
| `Enumerator::new` / `babai::coefficients` (GSO, singularity, width overflow) | `Result`: `ReduceError` |
| `PreparedEnumerator::new`, `BarnesWall16::new`, `Leech24::new` across `lattica` | `Result`: `PrepareError::{Lattice, Reduce, Range}` |
| Input, output, dither, auxiliary, or batch length mismatch; zero `Quantizer::dim()` | `Result`: `DecodeError::LengthMismatch` |
| `NaN` or `±∞` coordinate (including transformed targets) | `Result`: `DecodeError::NonFinite` |
| Finite coordinate with `\|x_i\| > COORD_LIMIT` (`2^52`) | `Result`: `DecodeError::CoordinateOutOfRange` |
| Negative/non-finite search radius, or seeded candidate outside `radius_sq` | `Result`: `DecodeError::InvalidRadius` |
| Empty ball in bounded `Enumerator::nearest` | `Result`: `DecodeError::OutsideRadius` |
| Search node budget reached before proving optimality | `Result`: `DecodeError::BudgetExhausted` |
| `CodeMembership::decode_costs` emitted symbol `≥ q` | `Result`: `DecodeError::InvalidCodeword` |
| Custom `Quantizer` reported `scale() ≤ 0` | `Result`: `DecodeError::InvalidScale` |
| Checked integer or size overflow during decode | `Result`: `DecodeError::Range(RangeError)` |
| Internal unreachable / exactness invariant | `debug_assert!` / internal logic bug only |

---

## Dependencies, Numerical Rules & Wire Format

- **Dependencies (`U4`, `U5`):** Runtime dependencies use SemVer caret floors:
  `lattica = "1.2.0"` (`default-features = false`), and optional
  `simdispatch = "0.2.1"` (`default-features = false`, `features = ["std"]`)
  plus `archmage = "0.9.33"` behind default `simd`. `std` is required in every
  configuration. Never depend on `fgf`, `fgraph`, `gfm`, or `rand` at runtime.
- **Tie rules (wire format):**
  - Rounding ties (`k + 0.5`) round *away from zero* (`round_away`).
  - Worst-coordinate ties (`Dn`, `An`, `round_nearest_flipped`) pick the lowest index.
  - `DnPlus` prefers the `D_n` coset over `D_n + ½·1` on equal squared distance.
  - `Enumerator` breaks equal squared distances by lexicographically smallest point.
  - `tests/data/ties.txt` is frozen wire format; assert on squared distances
    under translation and negation rather than point equality on Voronoi boundaries.
- **Deterministic binary64 rules (`K4`):** Decision paths preserve fixed scalar
  operation ordering with no `mul_add` (FMA), no reassociation, no transcendental
  functions, and no `f64::round`:
  - `Zn`, `Dn`: truncation toward zero, exact subtraction, addition, comparison, and integer parity.
  - `An`: split integer/residual averaging onto the sum-zero hyperplane before ordering residuals (`nearest` matches `nearest_sorted`).
  - `DnPlus`: evaluates both cosets and compares squared Euclidean distances in ascending coordinate order.
  - `Enumerator`, `PreparedEnumerator`: deterministic binary64 Schnorr–Euchner search over exact fraction-free `Gso` factors converted to `f64` at preparation.
  - `ConstructionA`: per-symbol squared errors by modular distance reduction (`lattica::zq::Zq`) passed to `CodeMembership::decode_costs`.
- **Hard budgets & transactional outputs:** Node budgets are hard caps; exhaustion
  returns `DecodeError::BudgetExhausted` without mutating `out` and never returns
  an approximate answer or narrows radius silently. Single-point decodes, list
  searches, and constructors leave `out` untouched on error; `Quantizer::nearest_batch`
  validates batch lengths first and preserves ordered per-vector prefix writes on
  coordinate errors.

---

## Backends, Coverage, Unsafe & Release Gate

- **Dispatch:** Resolve once through `Selection::new("SIMD_BACKEND")` over the
  crate's tier list (`K2`); never call unrestricted `simdispatch::backend()`.
  Dispatched `nearest_batch` SIMD execution is bit-identical to the scalar
  per-vector loop on every valid and invalid input.
- **Coverage (`U7`):** ≥95% line coverage across swept backend tiers and the
  portable build; `COV_IGNORE = ""` (every library line counts).
- **Unsafe (`K1`, `A4`):** `src/` enforces `#![forbid(unsafe_code)]`; the sole
  surviving `unsafe` residue is `tests/zero_alloc.rs`'s `Counting` `GlobalAlloc`,
  tracked in `UNSAFE.md`.
- **Oracles & Release gate:** Every decoder has an independent oracle (brute
  force, `lattica::shortvec`, packing radius, published constants, or
  exhaustive mock codes). `cargo run --release --example e8_awgn` (and
  `tests/integration/mod_lattice.rs`) must reproduce the published `0.6539 dB` `E_8`
  shaping gain within five standard errors — never widen the tolerance to pass.
