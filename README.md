> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things can break. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `lattice-engine` makes no constant-time guarantee. Handling of secrets in
> lattice-based cryptography requires a separate audit and is not supported by
> `lattice-engine` natively.

# lattice-engine

`lattice-engine` is the lattice decoding engine of the FEC stack: closest-vector,
sphere, list, and maximum-likelihood decisions that map a received real vector
(or code seam) to an exact lattice point. It sits one layer above
[`lattica`](https://github.com/nanithefkuc/lattica), which owns exact lattice
arithmetic — Gram matrices, integer linear algebra, fraction-free GSO, LLL
reduction, named constructions, structural enumeration, and real-vector
transforms.

The boundary with `lattica` is facts versus decisions: `lattica` computes
structural facts about a lattice (including code-free Construction A/B/D
generators), while `lattice-engine` decides points on it. It is not a codec, a
finite-field or graph library, or a constant-time cryptographic primitive.

## What it provides

| Surface | Contract |
| --- | --- |
| `Quantizer`, `Scratch`, `nearest_batch` | Uniform nearest-point seam (`dim`, `scale`, `nearest`, `nearest_batch`) with caller-owned scratch, steady-state zero allocation, and strict input validation (`COORD_LIMIT`). |
| `closed` (`Zn`, `Dn`, `An`, `DnPlus`, `e8`) | `O(n)` Conway–Sloane closed-form decoders (`O(n)` expected for `An`) with specified wire-format tie rules. |
| `babai` (`coefficients`, `round`, `nearest_plane`, `distance_sq`) | Bounded-work approximations over basis coefficients; exact on orthogonal bases, approximate in general. |
| `enumerate` (`Enumerator`, `PreparedEnumerator`) | Budgeted Schnorr–Euchner CVP, unrestricted ML, and radius-list enumeration over any positive-definite integral `Gram` matrix. |
| `highdim` (`BarnesWall16`, `Leech24`) | Exact maximum-likelihood decoders for `BW_16` and `Λ_24` over their published scaled presentations. |
| `modulo` (`mod_lattice`, `mod_lattice_dithered`, `Scaled`) | Quantization error `x - Q_Λ(x)`, dithered Voronoi folding, and integer-scaled shaping lattices `k·Λ`. |
| `construction` (`CodeMembership`, `ConstructionA`) | Construction A (`q·Z^n + lift(C)`) decoding through a caller-supplied soft-cost code decoder. |

## Outputs, determinism, and approximations

- **Exact discrete integer outputs:** Lattice points are discrete objects, so
  decoders never return rounded floats for lattice coordinates. `Quantizer`
  implementations write scaled integers `scale * v` (for instance `scale = 2`
  on `DnPlus`/`E_8`); `Enumerator` and `PreparedEnumerator` return integer basis
  coordinates; `BarnesWall16` returns exact numerators over `2` and `Leech24`
  returns exact numerators over `sqrt(8)`. Only `mod_lattice` and
  `mod_lattice_dithered` return real `f64` residuals (`x - Q_Λ(x)`).
- **Deterministic binary64 closed-form decoding (`closed`):** Every decision
  path preserves fixed scalar operation order with no FMA (`mul_add`), no
  reassociation, and no transcendental functions. `Zn` and `Dn` use truncation
  toward zero, exact subtraction, addition, comparison, and integer parity; `An`
  projects onto the sum-zero hyperplane via split integer/residual averaging
  before ordering residuals; `DnPlus` evaluates both cosets and compares
  squared Euclidean distances in ascending coordinate order. Rounding ties round
  away from zero (`round_away`), worst-coordinate ties take the lowest index,
  and `DnPlus` prefers the `D_n` coset.
- **Deterministic binary64 Schnorr–Euchner search (`enumerate`, `highdim`):**
  `Enumerator` and `PreparedEnumerator` convert exact fraction-free `Gso`
  factors to `f64` at preparation and run a deterministic Schnorr–Euchner tree
  search under a hard `node_budget`. Exhaustion returns
  `DecodeError::BudgetExhausted` without mutating `out` and never substitutes an
  approximate point. `BarnesWall16` and `Leech24` build on `PreparedEnumerator`
  so every returned answer is globally nearest within the budget.
- **Approximate Babai decoding (`babai`):** `babai::round` and
  `babai::nearest_plane` are bounded-work heuristics (`O(n)` and `O(n²)` given
  the GSO) over real basis coefficients — exact when the basis is orthogonal and
  within `2^(n/2)` of optimal on an LLL-reduced basis, but approximate on
  general lattices. Use `Enumerator` or `PreparedEnumerator` when exactness is
  required.

## Quick start

```rust
use lattice_engine::{Quantizer, Scratch, Zn};

let q = Zn::new(4).unwrap();
let mut scratch = Scratch::new(4);
let mut out = [0i64; 4];
q.nearest(&[0.4, -0.6, 1.5, -2.5], &mut out, &mut scratch).unwrap();
// Half-way values round away from zero.
assert_eq!(out, [0, -1, 2, -3]);
```

The `E_8` shaping release gate reproduces the published `0.6539 dB` shaping
gain of the `E_8` Voronoi region:

```sh
cargo run --release --example e8_awgn
```

## Usage

The minimum supported Rust version is **1.89**, **edition 2024**. The crate
requires `std` in every feature configuration.

`lattice-engine` currently has `publish = false` in `Cargo.toml` because an
unrelated crate occupies the `lattice-engine` name on crates.io, so it is
distributed via Git until a final registry name is chosen:

```toml
[dependencies]
lattice-engine = { git = "https://github.com/nanithefkuc/lattice-engine" }
```

### Features and backends

| Feature | Effect |
| --- | --- |
| default | enables `simd` |
| `simd` | enables `simdispatch` selection and Archmage-backed x86-64 AVX2 batch-decode kernels in `Quantizer::nearest_batch`, plus `lattica`'s dispatched real-vector transforms; bit-identical to the scalar path |
| `internals` | visibility-only facade (`lattice_engine::internals`) of unstable test and benchmark helpers; exempt from compatibility guarantees |

[`simdispatch`](https://github.com/nanithefkuc/simdispatch) owns CPU detection
and the process-startup, downgrade-only `SIMD_BACKEND` override. Disabling
default features leaves the entire decoding surface available via portable
scalar execution.

Library code in `src/` enforces `#![forbid(unsafe_code)]`; `UNSAFE.md`
documents the sole test-only `GlobalAlloc` residue. Decoded points are
decisions over noisy observations, not authenticated data, and safe memory
access does not imply constant-time execution.

## Performance

[BENCHMARKS.md](BENCHMARKS.md) records pre-restructure historical decoder
measurements, `highdim_ml` error sweeps, `fplll` comparison methodology, and
competitor baselines.

## Building

Run repository checks and benchmarks on a compute node per [AGENTS.md](AGENTS.md);
`just --list` lists every recipe:

```sh
just test          # host backend
just test tiers    # swept backend tiers
just validate      # full validation gate
just validate doc  # single check: lint, doc, deps, features, msrv, ...
```

Plain Cargo commands also work for fast inner-loop checks:

```sh
cargo build
cargo build --no-default-features
cargo build --features internals
cargo test --all-features
```

Contributor workflow lives in [CONTRIBUTING.md](CONTRIBUTING.md), crate-local
rules in [AGENTS.md](AGENTS.md), and release history in
[CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/lattice-engine/blob/main/LICENSE).
