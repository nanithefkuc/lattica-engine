# `lattice-engine` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root
(`src/lib.rs`) and owns zero `unsafe`: engine-owned batch-decode SIMD kernels
use `archmage` safe capability tokens under `simdispatch` selection, and
real-vector transforms live upstream in `lattica`. `Cargo.toml` sets
`unsafe_code = "deny"` at the package level so integration tests may opt in per
item only where `GlobalAlloc` requires it. `benches/`, `examples/`, and library
unit tests contain no `unsafe`.

The sole surviving `unsafe` residue in the repository is the trait-mandated
`GlobalAlloc` surface of the test-only counting allocator in
`tests/zero_alloc.rs`, used to prove steady-state zero-allocation guarantees
(`A4`). Each method carries a per-item `#[allow(unsafe_code)]` and an adjacent
`SINCE–THUS` safety proof, forwarding unchanged pointers and layouts to
`std::alloc::System` with a `const`-initialized `thread_local!` `Cell` and
fallible `try_with` so counting cannot recurse into the allocator. Any new
`unsafe` requires a per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS`
safety proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `Counting` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation for warmed quantizer, batch, and enumeration paths. Forwards unchanged pointers and layouts to `std::alloc::System` via `alloc`, `dealloc`, `alloc_zeroed`, and `realloc`. |

`MIRI` is empty: the library owns no `unsafe`, so `just validate miri` reports
and skips. Focused scalar Miri checks can still be run directly on
`tests/integration` with `--no-default-features`.
