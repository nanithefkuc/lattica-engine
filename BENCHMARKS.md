# Benchmarks

Decoder throughput, error-rate sweeps, and external baseline comparisons.

## How to Read These Results

- **Baseline status:** All numerical tables below (`2026-08-12` and
  `2026-08-17`) are **pre-restructure historical baselines** recorded before the
  `0.1.0` stabilization (`lattica` `6178a52`, pre-`0.1.0` `lattice-engine`
  extraction baseline), pending a fresh matched post-`0.1.0` measurement
  campaign (`B1`). Do not cross-compare pre-restructure rows with later
  sessions.
- **Direction:** Lower `ns`, `µs`, and error/exhaustion counts are better.
- **Public-only scope:** Only public API timings and dev/external baseline
  comparisons belong here (`B5`).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Lunar Lake (historical) | Intel Core Ultra 7 258V | `V3GfniCrypto` (AVX2) | Linux | `rustc 1.93.0` | Pre-`0.1.0` extraction baseline (`lattica` `6178a52`) |

- Historical `2026-08-12` and `2026-08-17` sessions pinned CPU 2 directly;
  current reproduction runs under `etale-bench` (exclusive CPU lock +
  `ETALE_CORE` affinity via `taskset`).

## Competitors & Baselines (`B4`)

- **Non-copyleft Rust competitors:** *No direct non-copyleft Rust crate found*
  covering matched arbitrary-real CVP/ML over general integral Gram matrices,
  Conway–Sloane closed-form decoders with pinned tie rules, and soft-cost
  Construction A decoding.
- **Cited non-copyleft / external context (contract mismatches, excluded from ratios):**
  - [`leech-decoding`](https://github.com/avanpo/leech-decoding): algorithmic
    ceiling reference for `Λ_24`, but accepts bounded integer representatives
    and targets a constant-time cryptographic contract rather than arbitrary
    real maximum-likelihood queries.
  - BLAS: throughput ceiling for real-vector transforms only; may reassociate
    or use FMA, whereas this stack promises scalar accumulation order (`K4`) and
    bit-identical dispatched results. Neither receives a headline ratio until an
    adapter verifies identical input, output, distance, and tie behavior.
- **Copyleft external baseline (`U5`):**
  - [`fplll`](https://github.com/fplll/fplll) `5.5.0` (LGPL, commit
    `a8dedce384689047daba154bd50d6215e35bf03b`): lives in the unpublished
    `external/bench-fplll/` harness outside the crate package `include` list and
    is never built or linked as part of `lattice-engine`.

---

## Historical Pre-Restructure Baselines (`2026-08-12` / `2026-08-17`)

The decoder records marked *(moved)* were measured in `lattica` before
extraction (`2026-08-12`/`13`) and carried into `lattice-engine` with the
algorithms.

### Post-extraction re-baseline (`2026-08-17`)

Historical pinned-core run (`2026-08-17`, Intel Core Ultra 7 258V, `rustc 1.93.0`,
`lattica` `6178a52` pinned) verifying the extraction boundary:

- **CVP comparison corpus:** Reproduces the pre-move fingerprints *exactly*
  (target `-356691156`/`13549574`/`-217921229`, point `-364109`/`15984`/
  `-153113`, distance `20641984069`/`42334915811`/`61652689299` at dimensions
  8/16/24) with warm medians of `616.84 ns`, `5.014 µs`, and `25.662 µs`
  against the recorded in-`lattica` `0.635 µs`, `4.795 µs`, and `24.699 µs` —
  performance-neutral across the crate boundary. Cold medians: `1.510 µs`,
  `11.694 µs`, `45.919 µs`.
- **Optimization corpus:** CVP preparation `1.021 µs`/`5.778 µs`/`18.395 µs`
  (recorded post-Bareiss: `1.098`/`6.558`/`21.134`); node counts identical —
  8/12/16, 16/37/88, and 24/133/402 on the easy/median/boundary classes; named
  decoders visit **18 nodes for `BW_16` and 19,202 for `Λ_24`**, with setup
  medians of `55.8 µs` and `164.4 µs`. Closed-form batch decoding in that build
  measured `e8_257` at `10.07 µs`, `dn24_257` at `12.21 µs`, and `an23_257` at
  `25.00 µs`.

Extraction stayed performance-neutral across the crate boundary; matched
post-`0.1.0` measurements are pending a fresh session (`B1`).

### Decode-batch kernel (`2026-08-17`)

Measured `2026-08-17` on the Intel Core Ultra 7 258V, `rustc 1.93.0`, `lattica`
`6178a52` pinned, backend `V3GfniCrypto` (AVX2), using the pre-split
`optimization` harness with `--features internals`. The `kernel` rows compare
the dispatched batch path against the scalar per-vector loop on the
deterministic `(i % 31)/16 - 0.9375` corpus; outputs are asserted bit-identical
by `tests/kernel.rs` across dims 2–24, counts 1–257, the tie set, negations,
and poisoned batches.

| Family | 8 | 16 | 64 | 257 |
| --- | ---: | ---: | ---: | ---: |
| `zn24` scalar / dispatched (`ns`) | 250 / 249 | 491 / 458 | 1931 / 1767 | 7725 / 7164 |
| `dn24` scalar / dispatched (`ns`) | 421 / 367 | 775 / 694 | 3100 / 2681 | 12159 / 10830 |
| `dnplus24` scalar / dispatched (`ns`) | 823 / 804 | 1639 / 1511 | 6458 / 6323 | 26253 / 25483 |
| `e8` (dim 8) scalar / dispatched (`ns`) | 322 / 279 | 731 / 537 | 2430 / 1864 | 9673 / 7476 |

- **Crossover note (`2026-08-17`):** Dispatched execution began at 8 vectors in
  that pre-`0.1.0` measurement (`zn24` is near break-even at 8 vectors; below 8
  it pays the full-batch validation pre-scan without amortizing it). In `0.1.0`,
  the dispatch threshold is kept behind `internals` rather than the stable
  public API (`A2`).
- **Structural limits:** Pre-validating the entire batch (`all_valid`) preserves
  the per-vector partial-write error contract by falling back on invalid inputs,
  adding a scalar scan before SIMD starts. AVX2 also lacks a packed `f64 -> i64`
  convert, so lane values finish through exact per-tile scalar casts; an
  AVX-512 tier (`vcvtpd2qq`) remains future work.

### Barnes–Wall and Leech decoding beyond packing radius *(moved, `2026-08-12`)*

Command:

```sh
cargo run --release --example highdim_ml
```

The recorded `2026-08-12` table below came from the pre-restructure `highdim_ml`
sampler, which normalized uniform `[-1, 1]^N` cube vectors onto the sphere of
each radius (2,000 deterministic directions per radius, zero transmitted point,
node budget `2^24`). `examples/highdim_ml.rs` was updated in `0.1.0` to sample
isotropic directions uniformly on the sphere via Gaussian (Box–Muller)
coordinates before scaling to each radius, so post-`0.1.0` out-of-radius word
error counts must be re-measured rather than compared directly with these
historical rows.

| Lattice | Radius | Word errors | Budget exhausted |
| --- | ---: | ---: | ---: |
| `BW_16` | 0.95 | 0 / 2000 | 0 / 2000 |
| `BW_16` | 1.05 | 0 / 2000 | 0 / 2000 |
| `BW_16` | 1.25 | 738 / 2000 | 0 / 2000 |
| `BW_16` | 1.50 | 2000 / 2000 | 0 / 2000 |
| `Λ_24` | 0.95 | 0 / 2000 | 0 / 2000 |
| `Λ_24` | 1.05 | 0 / 2000 | 0 / 2000 |
| `Λ_24` | 1.25 | 385 / 2000 | 0 / 2000 |
| `Λ_24` | 1.50 | 2000 / 2000 | 0 / 2000 |

Both `BW_16` and `Λ_24` have minimal squared norm `4` (minimal Euclidean
distance `2`, packing radius `1`), so the guaranteed unique decoding radius is
**strictly below 1** (`‖x - v‖ < 1`). Both decoders use maximum-likelihood
Schnorr–Euchner search instead of a bounded-distance recursion or hexacode
shortcut: success is the globally nearest point, and an insufficient node budget
is an error. Ambient outputs retain exact algebraic scaling (`BW_16` returns
numerators over `2`; `Λ_24` returns numerators over `sqrt(8)`).

### Optimization corpus, decode half *(moved, `2026-08-12`)*

Measured `2026-08-12` as above:

- Warm CVP on the comparison corpus improved from `1.512 µs`, `16.540 µs`, and
  `120.107 µs` to `0.635 µs`, `4.795 µs`, and `24.699 µs` at dimensions 8, 16,
  and 24, with unchanged target, point, and distance fingerprints. CVP
  preparation improved a further `12.8%`, `33.6%`, and `32.6%` with the
  symmetric Bareiss factorization pass.
- Strong reduced-basis preconditioning is the selected proof-tree optimization.
  On `[0.31; n]`, `BW_16` visited 18 nodes and `Λ_24` visited 19,202 nodes
  (setup medians `69.6 µs` and `177.7 µs` in the `2026-08-12` run), with zero
  budget exhaustion across the `highdim_ml` sweep. Specialized Barnes–Wall
  recursions, hexacode decoders, and precomputed dual tables were not added.
- Note: the `2026-08-12` corpus predated the `2026-08-17` dispatched batch
  kernel for `Z^n`, `D_n`, and `D_n^+`/`E_8`.

### fplll CVP comparison *(moved, `2026-08-12`)*

The harness pins `fplll` 5.5.0 (LGPL) at commit
`a8dedce384689047daba154bd50d6215e35bf03b` and lives in `external/bench-fplll/`,
strictly outside the crate package build (`U5`).

The CVP corpus uses one exactly `δ = 0.99` LLL-reduced upper-bidiagonal basis
per dimension (diagonal 2, superdiagonal 1) and 128 deterministic targets with
denominator 1009; `fplll` receives the equivalent integer problem scaled by
1009.

Historical pre-extraction measurement (`2026-08-12`, then inside `lattica`):

| Dimension | Cold (`µs`) | Warm (`µs`) | fplll `FAST` (`µs`) | fplll `PROVED` (`µs`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.561 | 0.629 | 21.425 | 49.089 |
| 16 | 11.499 | 4.952 | 57.355 | 103.699 |
| 24 | 44.192 | 25.381 | 131.268 | 210.412 |

Against `fplll` `FAST`, warm decoding was 34.1x, 11.6x, and 5.17x faster at
dimensions 8, 16, and 24; cold was 13.7x, 4.99x, and 2.97x faster. These are
throughput comparisons, not equivalent guarantees: `lattice-engine` retains
exact pruning plus an explicit node budget, while `fplll` `FAST` does not
promise the closest point.

#### fplll `CVPM_PROVED` correctness miss

`FAST` and this stack reported identical target, point, and distance
fingerprints, whereas `fplll` 5.5.0 `CVPM_PROVED` reported a different point and
larger squared distance (`3602525` vs `3053629`). An independently checkable
miss is frozen in `external/bench-fplll/data/fplll_proved_miss.txt`:

```sh
target/fplll-5.5.0/fplll/fplll -a cvp \
  < external/bench-fplll/data/fplll_proved_miss.txt
```

`fplll` returns
`[-26234, -1009, 14126, -2018, 18162, 11099, -13117, -2018]` at squared distance
`3602525`, while `[-26234, -1009, 14126, -2018, 18162, 12108, -14126, -4036]`
has squared distance `3053629` to the same target. Consequently, `PROVED`
timings are diagnostic only and are not used for a speedup claim.

#### fplll Babai cycle

The minimal non-terminating `fplll` CVP prepass input is retained in
`external/bench-fplll/data/fplll_babai_cycle.txt`:

```sh
timeout 1 target/fplll-5.5.0/fplll/fplll -a cvp \
  < external/bench-fplll/data/fplll_babai_cycle.txt
```

`fplll` emits `warning: possible infinite loop in Babai's algorithm` and loops
because rounded Babai coefficients alternate between
`[1, 0, 1, -1, 1, -1, 1, 0]` and `[-1, 1, -1, 0, -1, 0, -1, 0]` without
reaching the stop condition, and the loop
[only warns at power-of-two iterations without a hard limit](https://github.com/fplll/fplll/blob/5.5.0/fplll/svpcvp.cpp#L571-L595).

---

## Unstable Cells

- All recorded `2026-08-12` and `2026-08-17` measurements predate the `0.1.0`
  restructure (`ScaledBasis` migration, `error::{DecodeError, PrepareError}`,
  `Quantizer::nearest_batch`, `highdim_ml` Box–Muller spherical sampling) and
  require matched re-measurement in a single session (`B1`).
- Short batch counts (`≤ 8` vectors) are sensitive to timer resolution and the
  batch pre-validation overhead.

## Caveats & Measurement Details

Run benchmarks from the crate root on a compute node under `etale-bench`, which
acquires the target CPU lock and pins execution to `ETALE_CORE`:

```sh
just bench save kernel
just bench compare kernel
just bench run optimization
just bench fplll
```

- `just bench fplll` runs the Rust comparison side in `external/bench-fplll/`.
  Build and run the C++ `fplll` 5.5.0 side separately (outside the crate build)
  for interleaved comparison rounds:

```sh
git clone --depth 1 --branch 5.5.0 \
  https://github.com/fplll/fplll.git target/fplll-5.5.0
(cd target/fplll-5.5.0 && ./autogen.sh && \
 ./configure --disable-shared CXXFLAGS="-O3 -march=native -DNDEBUG" && make -j)
c++ -O3 -march=native -DNDEBUG -std=c++17 \
  -Itarget/fplll-5.5.0 external/bench-fplll/fplll_compare.cpp \
  target/fplll-5.5.0/fplll/.libs/libfplll.a \
  -lmpfr -lgmp -lpthread -o target/fplll-compare
taskset -c "$ETALE_CORE" target/fplll-compare
```

- Custom `optimization` and `fplll` measurements take the median of 11
  in-process samples after warming reusable scratch buffers and enumerators;
  input construction stays outside timing.
- Never compare historical pre-restructure numbers against post-`0.1.0` runs;
  always collect paired before/after runs interleaved in one locked session (`B1`).
