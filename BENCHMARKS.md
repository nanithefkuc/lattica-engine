# Benchmarks

Decoder throughput, error-rate sweeps, and external baseline comparisons.

## How to Read These Results

- **Host order:** `Willow Cove / Golden Cove` (`-` means not measured).
- **Direction:** Lower `ns` and error/exhaustion counts are better.
- **Session status:** Post-`0.1.0` paired tables (`2026-12-21`) interleave
  unmodified `v0` (`lattica` `1.2.0`) and candidate `#3` (`lattica` `1.3.0`)
  across 5 rounds (each sample taking the median of 11 in-process calls) inside
  one exclusive `etale-bench` session per host (`setarch -R`,
  `RAYON_NUM_THREADS=1`). The `2026-08-12` and `2026-08-17` sections below are
  retained strictly as **pre-restructure historical baselines** and must not be
  cross-compared with the post-`0.1.0` tables.
- **Public-only scope:** Only public API timings and dev/external baseline
  comparisons belong here (`B5`).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Willow Cove | 11th Gen Intel(R) Core(TM) i5-1135G7 | `V4` (AVX-512) | Linux 7.2.7-arch1-1 x86_64 | `rustc 1.100.1` | Post-`0.1.0` (`#3`, `lattica` `1.3.0`) |
| Golden Cove | 12th Gen Intel(R) Core(TM) i7-12700K | `V3GfniCrypto` (AVX2) | Linux 7.2.6-1-cachyos x86_64 | `rustc 1.100.1` | Post-`0.1.0` (`#3`, `lattica` `1.3.0`) |
| Lunar Lake (historical) | Intel Core Ultra 7 258V | `V3GfniCrypto` (AVX2) | Linux | `rustc 1.93.0` | Pre-`0.1.0` extraction baseline (`lattica` `6178a52`) |

- Post-`0.1.0` sessions ran under `etale-bench` (exclusive CPU lock,
  `ETALE_CORE` pinning via `taskset`, `setarch -R`, `RAYON_NUM_THREADS=1`).
- Historical `2026-08-12` and `2026-08-17` sessions pinned CPU 2 directly.

## Post-`0.1.0` Paired Native Benchmarks (`2026-12-21`)

Medians of 5 interleaved before/after rounds in the same locked session per
host. On Willow Cove, the native arm compares candidate `V4` (opt-in `simd512`)
against baseline `V3GfniCrypto`; on Golden Cove, both arms run `V3GfniCrypto`.
All output fingerprints matched identically across baseline, candidate, and
tiers; the sole node-count change is dim-24 `boundary` CVP (`402` → `400`
from live-radius pruning).

### Closed-form & `Scaled` batch decoding (`Native Best Tier`, `ns`)

`kernel_dispatched` measurements come from `benches/optimization.rs`; `Scaled`
rows use a matched `nearest_batch` harness linked against baseline and
candidate. `an23` is the unchanged control family.

| Workload | Vectors | Baseline (`Willow Cove / Golden Cove`, `ns`) | Candidate (`Willow Cove / Golden Cove`, `ns`) |
| --- | ---: | ---: | ---: |
| `zn24` (`kernel_dispatched`) | 8 | 499 / 284 | 98 / 82 |
| `zn24` (`kernel_dispatched`) | 64 | 3746 / 2140 | 499 / 539 |
| `zn24` (`kernel_dispatched`) | 257 | 14942 / 8523 | 2225 / 2133 |
| `dn24` (`kernel_dispatched`) | 8 | 733 / 397 | 209 / 158 |
| `dn24` (`kernel_dispatched`) | 64 | 5536 / 3133 | 1516 / 1142 |
| `dn24` (`kernel_dispatched`) | 257 | 21984 / 12434 | 6181 / 4355 |
| `dnplus24` (`kernel_dispatched`) | 8 | 1695 / 938 | 472 / 508 |
| `dnplus24` (`kernel_dispatched`) | 64 | 14159 / 7416 | 3131 / 3815 |
| `dnplus24` (`kernel_dispatched`) | 257 | 53505 / 28983 | 13781 / 15653 |
| `e8` (`kernel_dispatched`) | 8 | 580 / 300 | 174 / 185 |
| `e8` (`kernel_dispatched`) | 64 | 4520 / 2283 | 1112 / 1355 |
| `e8` (`kernel_dispatched`) | 257 | 16925 / 8964 | 4411 / 5246 |
| `an23` (control, `quantizer_batch_ns`) | 8 | 3815 / 1885 | 3823 / 1908 |
| `an23` (control, `quantizer_batch_ns`) | 64 | 27006 / 13334 | 26843 / 13485 |
| `an23` (control, `quantizer_batch_ns`) | 257 | 103485 / 53497 | 102834 / 53404 |
| `round_plane_avx2` (`24 * 257`) | 257 | 8673 / 4498 | 3087 / 1731 |
| `round_plane_scalar` (`24 * 257`) | 257 | 12197 / 7386 | 12181 / 7392 |
| `Scaled(Zn(24), 4)` | 8 | 1112 / 640 | 549* / 162 |
| `Scaled(Zn(24), 4)` | 64 | 8528 / 4990 | 1391 / 1158 |
| `Scaled(Zn(24), 4)` | 257 | 35075 / 20041 | 6221 / 4778 |
| `Scaled(Zn(24), 3)` | 8 | 1082 / 646 | 302 / 234 |
| `Scaled(Zn(24), 3)` | 64 | 8713 / 4998 | 2117 / 1714 |
| `Scaled(Zn(24), 3)` | 257 | 34290 / 20023 | 9134 / 6958 |
| `Scaled(Dn(24), 4)` | 8 | 1180 / 673 | 291 / 225 |
| `Scaled(Dn(24), 4)` | 64 | 9266 / 5209 | 2654 / 1765 |
| `Scaled(Dn(24), 4)` | 257 | 36585 / 20909 | 10056 / 7374 |
| `Scaled(DnPlus(24), 4)` | 8 | 2465 / 1302 | 603 / 588 |
| `Scaled(DnPlus(24), 4)` | 64 | 18757 / 10294 | 4326 / 4484 |
| `Scaled(DnPlus(24), 4)` | 257 | 76348 / 41400 | 17555 / 18155 |
| `Scaled(e8(), 4)` | 8 | 852 / 468 | 223 / 216 |
| `Scaled(e8(), 4)` | 64 | 6770 / 3848 | 1297 / 1475 |
| `Scaled(e8(), 4)` | 257 | 27376 / 15208 | 5576 / 6095 |
| `Scaled(e8(), 3)` | 8 | 851 / 469 | 251 / 232 |
| `Scaled(e8(), 3)` | 64 | 6772 / 3795 | 1601 / 1696 |
| `Scaled(e8(), 3)` | 257 | 27328 / 15199 | 6500 / 6775 |

`*` See **Unstable Cells** below for Willow Cove AVX-512 transition spread.

- **Willow Cove `quantizer_batch_ns` `V4` notes:** Sustained `257`-vector rows
  matched `kernel_dispatched` (`zn24`: `2214`, `dn24`: `6058`, `dnplus24`:
  `13781`, `e8`: `4402`); three early rows (`zn24_8`: `299`, `zn24_64`: `2007`,
  `dnplus24_8`: `1787`) showed AVX-512 warm-up variance and are listed under
  **Unstable Cells**.
- **Crossover check (`Willow Cove V4`, `8` vectors, candidate scalar loop vs dispatched `ns`):**
  `zn24`: `620` vs `98`; `dn24`: `917` vs `209`; `dnplus24`: `2169` vs `472`;
  `e8`: `627` vs `174`.

### General CVP & named high-dimensional decoders (`Native Best Tier`, `ns`)

| Workload | Shape | Baseline (`Willow Cove / Golden Cove`, `ns`) | Candidate (`Willow Cove / Golden Cove`, `ns`) |
| --- | --- | ---: | ---: |
| `cvp_prepare_ns` | dim 8 | 2338 / 1041 | 1198 / 622 |
| `cvp_prepare_ns` | dim 16 | 15683 / 6708 | 6365 / 3682 |
| `cvp_prepare_ns` | dim 24 | 50652 / 21417 | 20260 / 11328 |
| `cvp_warm_ns` | dim 8, `easy` | 634 / 313 | 308 / 158 |
| `cvp_warm_ns` | dim 8, `median` | 730 / 358 | 375 / 189 |
| `cvp_warm_ns` | dim 8, `boundary` | 817 / 403 | 450 / 231 |
| `cvp_warm_ns` | dim 16, `easy` | 1870 / 867 | 769 / 354 |
| `cvp_warm_ns` | dim 16, `median` | 2343 / 1103 | 1139 / 540 |
| `cvp_warm_ns` | dim 16, `boundary` | 3724 / 1749 | 2254 / 1070 |
| `cvp_warm_ns` | dim 24, `easy` | 3728 / 1788 | 1380 / 619 |
| `cvp_warm_ns` | dim 24, `median` | 6967 / 3294 | 3791 / 1736 |
| `cvp_warm_ns` | dim 24, `boundary` | 16213 / 7597 | 10915 / 4896 |
| `BW_16` setup | dim 16 | 156796 / 72506 | 84619 / 47334 |
| `Λ_24` setup | dim 24 | 462649 / 212342 | 214695 / 112793 |
| `BW_16` total (18 nodes) | dim 16 | 2262 / 1098 | 3044* / 764 |
| `Λ_24` total (19,202 nodes) | dim 24 | 969612 / 516877 | 787155 / 400461 |

`*` See **Unstable Cells** below (`BW_16` on Willow Cove ran `1629 ns` on `v3`
and `1680 ns` on `scalar` in the same session).

### Matched `V3` (`SIMD_BACKEND=v3`) on Willow Cove (`ns`)

| Workload | Vectors | Baseline (`ns`) | Candidate (`ns`) |
| --- | ---: | ---: | ---: |
| `zn24` (`kernel_dispatched`) | 8 / 64 / 257 | 499 / 3748 / 14929 | 151 / 968 / 4697 |
| `dn24` (`kernel_dispatched`) | 8 / 64 / 257 | 742 / 5533 / 22018 | 322 / 2296 / 8964 |
| `dnplus24` (`kernel_dispatched`) | 8 / 64 / 257 | 1728 / 14239 / 53416 | 936 / 7114 / 29246 |
| `e8` (`kernel_dispatched`) | 8 / 64 / 257 | 583 / 4534 / 16926 | 332 / 2377 / 9346 |
| `Scaled(Zn(24), 4)` | 8 / 64 / 257 | 1096 / 8510 / 34886 | 284 / 2197 / 8951 |
| `Scaled(Zn(24), 3)` | 8 / 64 / 257 | 1093 / 8589 / 34303 | 402 / 2991 / 12269 |
| `Scaled(Dn(24), 4)` | 8 / 64 / 257 | 1166 / 9255 / 36612 | 452 / 3469 / 13195 |
| `Scaled(DnPlus(24), 4)` | 8 / 64 / 257 | 2423 / 18697 / 75886 | 1043 / 7892 / 31740 |
| `Scaled(e8(), 4)` | 8 / 64 / 257 | 842 / 6754 / 27081 | 402 / 2677 / 10740 |
| `Scaled(e8(), 3)` | 8 / 64 / 257 | 835 / 6742 / 27011 | 430 / 3010 / 11888 |
| `BW_16` total (18 nodes) | dim 16 | 2259 | 1629 |
| `Λ_24` total (19,202 nodes) | dim 24 | 968225 | 788409 |

### Scalar control (`SIMD_BACKEND=scalar`, `ns`)

| Workload | Shape | Baseline (`Willow Cove / Golden Cove`, `ns`) | Candidate (`Willow Cove / Golden Cove`, `ns`) |
| --- | --- | ---: | ---: |
| `zn24` (`quantizer_batch_ns`) | 257 | 18422 / 11309 | 20057 / 11409 |
| `dn24` (`quantizer_batch_ns`) | 257 | 29417 / 15240 | 30815 / 15147 |
| `dnplus24` (`quantizer_batch_ns`) | 257 | 64267 / 35436 | 60900 / 32326 |
| `e8` (`quantizer_batch_ns`) | 257 | 19657 / 11052 | 18914 / 10094 |
| `Scaled(Zn(24), 4)` | 257 | 34752 / 20009 | 34687 / 19999 |
| `Scaled(Zn(24), 3)` | 257 | 34193 / 20038 | 34643 / 19990 |
| `Scaled(Dn(24), 4)` | 257 | 36755 / 20912 | 38029 / 20886 |
| `Scaled(DnPlus(24), 4)` | 257 | 75240 / 41570 | 74608 / 41322 |
| `Scaled(e8(), 4)` | 257 | 27052 / 15204 | 26846 / 15194 |
| `Scaled(e8(), 3)` | 257 | 27106 / 15186 | 27071 / 15146 |
| `BW_16` total (18 nodes) | dim 16 | 2258 / 1102 | 1680 / 808 |
| `Λ_24` total (19,202 nodes) | dim 24 | 969156 / - | 787554 / - |

*(On Willow Cove under `SIMD_BACKEND=scalar`, `zn24` and `dn24` ran slower
due to `all_valid`'s extra backend-branch layout before the scalar loop;
`round_plane_scalar` itself remained unchanged.)*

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
    is never built or linked as part of `lattica-engine`.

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
throughput comparisons, not equivalent guarantees: `lattica-engine` retains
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

- **Willow Cove AVX-512 (`V4`) transition variance (`2026-12-21`):** On the
  low-power Willow Cove CPU, the first transition into 512-bit execution
  produced bimodal per-round spreads across five rounds:
  - `BW_16` total (`named_total_ns`, `V4`): median `3044 ns`, range
    `[1951..3063]`, versus tight `1629 ns` (`v3`) and `1680 ns` (`scalar`)
    in the same session.
  - `quantizer_batch_ns` `zn24_64` (`V4`): median `2007 ns`, range
    `[502..2013]` (subsequent `kernel_dispatched` `zn24_64`: `499 ns`,
    range `[498..503]`).
  - `quantizer_batch_ns` `dnplus24_8` (`V4`): median `1787 ns`, range
    `[507..1868]` (subsequent `kernel_dispatched` `dnplus24_8`: `472 ns`,
    range `[460..483]`).
  - `quantizer_batch_ns` `zn24_8` (`V4`): median `299 ns`, range `[294..302]`
    (subsequent `kernel_dispatched` `zn24_8`: `98 ns`, range `[95..99]`).
  - `Scaled(Zn(24), 4)` at `8` vectors (`V4`): median `549 ns`, range
    `[543..588]` (matched `v3`: `284 ns`, range `[277..305]`).
- Historical `2026-08-12` and `2026-08-17` measurements predate the `0.1.0`
  restructure (`ScaledBasis` migration, `error::{DecodeError, PrepareError}`,
  `Quantizer::nearest_batch`, `highdim_ml` Box–Muller spherical sampling) and
  must not be cross-compared with the `2026-12-21` tables.
- Short batch counts (`≤ 8` vectors) remain sensitive to timer resolution and
  the batch pre-validation scan.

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
