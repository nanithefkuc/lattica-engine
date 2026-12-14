//! Steady-state decoding allocates nothing once scratch buffers are warmed.
//!
//! A decoder that allocates per received vector is not a decoder for a
//! real-time codec, and the cost is invisible in a throughput benchmark on an
//! unloaded machine. This measures it directly.
//!
//! The counter is thread-local rather than global: the test harness allocates
//! on its own threads, and a global count would measure that noise instead of
//! the decoder. `Cell` with a `const` initializer keeps the counting path
//! itself allocation-free, so it cannot recurse into the allocator.

use core::num::NonZeroU32;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use lattica::named::{d_n, zn};
use lattica::reduce::Delta;
use lattica_engine::{
    AmbientScratch, An, BarnesWall16, COORD_LIMIT, CodeMembership, ConstructionA, DecodeError, Dn,
    DnPlus, EnumerationScratch, Enumerator, Leech24, PreparedEnumerationScratch,
    PreparedEnumerator, Quantizer, Scaled, Scratch, Zn, e8, mod_lattice, mod_lattice_dithered,
    nearest_batch,
};

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY:
// MEMORY VALIDITY
// SINCE: `Counting` delegates every `GlobalAlloc` operation unchanged to
// `std::alloc::System`, and `bump()` only updates a `const`-initialized
// `thread_local!` `Cell<usize>` via `try_with` without allocating or panicking.
// THUS: `Counting` satisfies `GlobalAlloc`'s contract with no recursive
// allocation and delegates block validity/disjointness to `System`.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::alloc` guarantees `layout.size() > 0`, `bump()`
        // performs no allocation, and `layout` is forwarded unchanged to
        // `std::alloc::System`.
        // THUS: `System.alloc(layout)` is called with a valid non-zero layout
        // and no re-entrant allocator state.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::dealloc` guarantees `ptr` was allocated by this
        // global allocator (`System`) with `layout` and is no longer accessed,
        // and `ptr` and `layout` are forwarded unchanged to `std::alloc::System`.
        // THUS: `System.dealloc(ptr, layout)` frees a live `System` allocation
        // matching `layout` with no aliasing or double-free.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::alloc_zeroed` guarantees `layout.size() > 0`,
        // `bump()` performs no allocation, and `layout` is forwarded unchanged
        // to `std::alloc::System`.
        // THUS: `System.alloc_zeroed(layout)` is called with a valid non-zero
        // layout and no re-entrant allocator state.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::realloc` guarantees `ptr` was allocated by this
        // global allocator (`System`) with `layout` and `new_size > 0` within
        // `isize::MAX`, `bump()` performs no allocation, and all arguments are
        // forwarded unchanged to `std::alloc::System`.
        // THUS: `System.realloc(ptr, layout, new_size)` satisfies all pointer,
        // layout, and size preconditions without re-entering the allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn bump() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get().saturating_add(1)));
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `body` and returns how many allocations it made on this thread.
fn allocations_during<F: FnOnce()>(body: F) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    body();
    ALLOCATIONS.with(Cell::get).saturating_sub(before)
}

/// Deterministic dyadic coordinates, so the measurement is reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (f64::from(u32::try_from(self.0 % 8192).unwrap()) - 4096.0) / 1024.0
    }
}

fn check_batch(name: &str, q: &dyn Quantizer, vectors: usize) {
    let dim = q.dim();
    let mut rng = Rng(0xC0FF_EE00_1234_5678);
    let points: Vec<f64> = (0..dim * vectors).map(|_| rng.next()).collect();
    let mut out = vec![0i64; dim * vectors];
    let mut scratch = Scratch::new(dim);

    // Warm every buffer to its high-water mark before measuring, including
    // the batch kernel planes, which grow to the full batch length once.
    nearest_batch(q, &points, &mut out, &mut scratch).unwrap();

    let allocations = allocations_during(|| {
        nearest_batch(q, &points, &mut out, &mut scratch).unwrap();
    });
    assert_eq!(
        allocations, 0,
        "{name} allocated {allocations} times over {vectors} vectors"
    );
}

#[test]
fn steady_state_batch_decoding_allocates_nothing() {
    check_batch("Z^24", &Zn::new(24).unwrap(), 40_000);
    check_batch("D_24", &Dn::new(24).unwrap(), 40_000);
    check_batch("A_23", &An::new(23).unwrap(), 40_000);
    check_batch("D_24^+", &DnPlus::new(24).unwrap(), 40_000);
    check_batch("E_8", &e8(), 125_000);
}

#[test]
fn a_cold_scratch_grows_once_and_never_again() {
    let q = Dn::new(16).unwrap();
    let mut scratch = Scratch::default();
    let mut out = [0i64; 16];
    let x = [0.3f64; 16];

    // The first call is allowed to allocate; it is the only one that may.
    let cold = allocations_during(|| {
        q.nearest(&x, &mut out, &mut scratch).unwrap();
    });
    assert!(cold > 0, "expected the cold path to allocate its buffers");

    let warm = allocations_during(|| {
        for _ in 0..10_000 {
            q.nearest(&x, &mut out, &mut scratch).unwrap();
        }
    });
    assert_eq!(warm, 0, "warm decoding allocated {warm} times");
}

#[test]
fn steady_state_nested_scaled_and_dithered_modulo_allocate_nothing() {
    let nested = Scaled::new(Scaled::new(Dn::new(8).unwrap(), 2).unwrap(), 3).unwrap();
    let mut scratch = Scratch::default();
    let x = [1.25, -2.5, 0.75, -0.25, 3.5, -4.0, 0.125, -1.75];
    let mut out = [0i64; 8];

    nested.nearest(&x, &mut out, &mut scratch).unwrap();
    let nested_allocs = allocations_during(|| {
        for _ in 0..1_000 {
            nested.nearest(&x, &mut out, &mut scratch).unwrap();
        }
    });
    assert_eq!(
        nested_allocs, 0,
        "warm nested Scaled allocated {nested_allocs} times"
    );

    let batch_points = [0.75f64; 8 * 16];
    let mut batch_out = [0i64; 8 * 16];
    nearest_batch(&nested, &batch_points, &mut batch_out, &mut scratch).unwrap();
    let nested_batch_allocs = allocations_during(|| {
        for _ in 0..100 {
            nearest_batch(&nested, &batch_points, &mut batch_out, &mut scratch).unwrap();
        }
    });
    assert_eq!(
        nested_batch_allocs, 0,
        "warm nested Scaled batch allocated {nested_batch_allocs} times"
    );

    let shaping = Scaled::new(e8(), 4).unwrap();
    let dither = [0.5, 0.25, -0.5, 0.75, 1.5, -1.25, 0.5, -0.75];
    let mut residual = [0.0f64; 8];
    let mut mod_scratch = Scratch::default();

    mod_lattice_dithered(&shaping, &x, &dither, &mut residual, &mut mod_scratch).unwrap();
    let dither_allocs = allocations_during(|| {
        for _ in 0..1_000 {
            mod_lattice_dithered(&shaping, &x, &dither, &mut residual, &mut mod_scratch).unwrap();
        }
    });
    assert_eq!(
        dither_allocs, 0,
        "warm mod_lattice_dithered(&Scaled(e8, 4)) allocated {dither_allocs} times"
    );
}

struct ParityCheck;

impl CodeMembership for ParityCheck {
    fn modulus(&self) -> NonZeroU32 {
        NonZeroU32::new(2).unwrap()
    }

    fn length(&self) -> usize {
        4
    }

    fn cardinality(&self) -> u64 {
        8
    }

    fn contains(&self, residues: &[u32]) -> bool {
        residues.iter().sum::<u32>().is_multiple_of(2)
    }

    fn decode_costs(&self, costs: &[f64], out: &mut [u32]) -> Result<(), DecodeError> {
        if costs.len() != 8 || out.len() != 4 {
            return Err(DecodeError::LengthMismatch {
                expected: 4,
                found: out.len(),
            });
        }
        let mut best = f64::INFINITY;
        let mut best_word = 0usize;
        for word in 0..16usize {
            if !word.count_ones().is_multiple_of(2) {
                continue;
            }
            let total: f64 = (0..4).map(|i| costs[i * 2 + ((word >> i) & 1)]).sum();
            if total < best {
                best = total;
                best_word = word;
            }
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u32::try_from((best_word >> i) & 1).unwrap();
        }
        Ok(())
    }
}

#[test]
fn steady_state_construction_a_allocates_nothing() {
    let lattice = ConstructionA::new(ParityCheck).unwrap();
    let mut scratch = Scratch::default();
    let mut out = [0i64; 4];
    let x = [0.25, -0.75, 1.5, -0.125];

    lattice.nearest(&x, &mut out, &mut scratch).unwrap();
    let allocations = allocations_during(|| {
        for _ in 0..1_000 {
            lattice.nearest(&x, &mut out, &mut scratch).unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "warm ConstructionA::nearest allocated {allocations} times"
    );
}

#[test]
fn steady_state_enumeration_allocates_nothing() {
    let gram = d_n::<i64>(8).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let mut scratch = EnumerationScratch::new();
    let mut out = [0i64; 8];
    let target = [0.17, -0.31, 0.43, -0.59, 0.71, -0.83, 0.97, -1.09];

    enumerator
        .nearest(&target, &mut out, 100.0, 1 << 20, &mut scratch)
        .unwrap();
    let allocations = allocations_during(|| {
        for _ in 0..1_000 {
            enumerator
                .nearest(&target, &mut out, 100.0, 1 << 20, &mut scratch)
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "warm recursive enumeration allocated {allocations} times"
    );

    // Dimension 24 exercises the iterative search state machine.
    let gram24 = zn::<i64>(24).unwrap();
    let enumerator24 = Enumerator::new(&gram24).unwrap();
    let mut scratch24 = EnumerationScratch::new();
    let mut out24 = [0i64; 24];
    let target24 = [0.125; 24];

    enumerator24
        .nearest(&target24, &mut out24, 1.0, 1 << 20, &mut scratch24)
        .unwrap();
    let iter_allocations = allocations_during(|| {
        for _ in 0..200 {
            enumerator24
                .nearest(&target24, &mut out24, 1.0, 1 << 20, &mut scratch24)
                .unwrap();
        }
    });
    assert_eq!(
        iter_allocations, 0,
        "warm iterative enumeration allocated {iter_allocations} times"
    );
}

#[test]
fn steady_state_prepared_enumeration_allocates_nothing() {
    let gram = d_n::<i64>(8).unwrap();
    let enumerator = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
    let mut scratch = PreparedEnumerationScratch::new();
    let mut out = [0i64; 8];
    let target = [0.17, -0.31, 0.43, -0.59, 0.71, -0.83, 0.97, -1.09];

    enumerator
        .nearest_ml(&target, &mut out, 1 << 20, &mut scratch)
        .unwrap();
    let allocations = allocations_during(|| {
        for _ in 0..1_000 {
            enumerator
                .nearest_ml(&target, &mut out, 1 << 20, &mut scratch)
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "warm prepared enumeration allocated {allocations} times"
    );
}

#[test]
fn steady_state_highdim_ml_allocates_nothing() {
    let bw = BarnesWall16::new().unwrap();
    let mut bw_scratch = AmbientScratch::new();
    let mut bw_out = [0i64; 16];
    let bw_target: [f64; 16] =
        core::array::from_fn(|i| (f64::from(u32::try_from(i).unwrap()) - 7.5) / 512.0);

    bw.nearest(&bw_target, &mut bw_out, 1 << 20, &mut bw_scratch)
        .unwrap();
    let bw_allocs = allocations_during(|| {
        for _ in 0..100 {
            bw.nearest(&bw_target, &mut bw_out, 1 << 20, &mut bw_scratch)
                .unwrap();
        }
    });
    assert_eq!(
        bw_allocs, 0,
        "warm BW_16 ML decode allocated {bw_allocs} times"
    );

    let leech = Leech24::new().unwrap();
    let mut leech_scratch = AmbientScratch::new();
    let mut leech_out = [0i64; 24];
    let leech_target: [f64; 24] =
        core::array::from_fn(|i| (f64::from(u32::try_from(i).unwrap()) - 11.5) / 1024.0);

    leech
        .nearest(&leech_target, &mut leech_out, 1 << 20, &mut leech_scratch)
        .unwrap();
    let leech_allocs = allocations_during(|| {
        for _ in 0..100 {
            leech
                .nearest(&leech_target, &mut leech_out, 1 << 20, &mut leech_scratch)
                .unwrap();
        }
    });
    assert_eq!(
        leech_allocs, 0,
        "warm Leech_24 ML decode allocated {leech_allocs} times"
    );
}

#[test]
fn repeated_materialized_workload_allocations_are_counted() {
    let gram = d_n::<i64>(4).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let mut scratch = EnumerationScratch::new();
    let target = [0.17, -0.31, 0.43, -0.59];

    let list_allocations = allocations_during(|| {
        let points = enumerator
            .list(&target, 4.0, 1 << 20, &mut scratch)
            .unwrap();
        assert_ne!(points.len(), 0);
    });
    assert!(
        list_allocations > 0,
        "list output was not allocation-proportional"
    );

    let construction = ConstructionA::new(ParityCheck).unwrap();
    let membership_allocations = allocations_during(|| {
        for _ in 0..100 {
            assert!(construction.contains(&[1, 1, 0, 0]).unwrap());
        }
    });
    assert_eq!(
        membership_allocations, 100,
        "Construction A membership allocation count changed"
    );
}

#[test]
fn closed_form_and_modulo_error_paths_allocate_nothing() {
    let q = Dn::new(8).unwrap();
    let shaping = Scaled::new(e8(), 4).unwrap();
    let mut scratch = Scratch::new(8);
    let mut out = [0i64; 8];
    let mut residual = [0.0f64; 8];
    let ok = [0.5f64; 8];
    let nan = [f64::NAN; 8];
    let out_of_range = [COORD_LIMIT * 2.0; 8];
    let short = [0.0f64; 4];

    // Warm up both point and modulo scratch buffers.
    q.nearest(&ok, &mut out, &mut scratch).unwrap();
    mod_lattice_dithered(&shaping, &ok, &ok, &mut residual, &mut scratch).unwrap();
    let batch_ok = [0.5f64; 8 * 10];
    let mut batch_out = [0i64; 8 * 10];
    nearest_batch(&q, &batch_ok, &mut batch_out, &mut scratch).unwrap();

    let mut batch_nan = batch_ok;
    batch_nan[17] = f64::NAN;
    let mut batch_range = batch_ok;
    batch_range[19] = COORD_LIMIT + 1.0;

    let allocations = allocations_during(|| {
        for _ in 0..200 {
            assert!(matches!(
                q.nearest(&nan, &mut out, &mut scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                q.nearest(&out_of_range, &mut out, &mut scratch),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                q.nearest(&short, &mut out, &mut scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));
            assert!(matches!(
                nearest_batch(&q, &batch_nan, &mut batch_out, &mut scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                nearest_batch(&q, &batch_range, &mut batch_out, &mut scratch),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                nearest_batch(&q, &batch_ok[..15], &mut batch_out, &mut scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));
            assert!(matches!(
                mod_lattice(&shaping, &nan, &mut residual, &mut scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                mod_lattice_dithered(&shaping, &ok, &nan, &mut residual, &mut scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                mod_lattice_dithered(&shaping, &out_of_range, &ok, &mut residual, &mut scratch),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                mod_lattice_dithered(&shaping, &ok, &short, &mut residual, &mut scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));
        }
    });
    assert_eq!(
        allocations, 0,
        "closed-form/modulo error paths allocated {allocations} times"
    );
}

#[test]
fn construction_and_enumeration_error_paths_allocate_nothing() {
    let construction = ConstructionA::new(ParityCheck).unwrap();
    let mut c_scratch = Scratch::default();
    let mut c_out = [0i64; 4];
    construction
        .nearest(&[0.25; 4], &mut c_out, &mut c_scratch)
        .unwrap();

    let gram = d_n::<i64>(8).unwrap();
    let enumerator = Enumerator::new(&gram).unwrap();
    let prepared = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
    let mut e_scratch = EnumerationScratch::new();
    let mut p_scratch = PreparedEnumerationScratch::new();
    let mut out8 = [0i64; 8];
    enumerator
        .nearest(&[0.1; 8], &mut out8, 10.0, 1 << 20, &mut e_scratch)
        .unwrap();
    prepared
        .nearest_ml(&[0.1; 8], &mut out8, 1 << 20, &mut p_scratch)
        .unwrap();

    let allocations = allocations_during(|| {
        for _ in 0..100 {
            assert!(matches!(
                construction.nearest(&[f64::NAN; 4], &mut c_out, &mut c_scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                construction.nearest(&[COORD_LIMIT * 2.0; 4], &mut c_out, &mut c_scratch),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                construction.nearest(&[0.0; 3], &mut c_out, &mut c_scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));

            assert!(matches!(
                enumerator.nearest(
                    &[f64::INFINITY; 8],
                    &mut out8,
                    10.0,
                    1 << 20,
                    &mut e_scratch
                ),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                enumerator.nearest(
                    &[COORD_LIMIT + 1.0; 8],
                    &mut out8,
                    10.0,
                    1 << 20,
                    &mut e_scratch
                ),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                enumerator.nearest(&[0.0; 7], &mut out8, 10.0, 1 << 20, &mut e_scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));

            assert!(matches!(
                prepared.nearest_ml(&[f64::NAN; 8], &mut out8, 1 << 20, &mut p_scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                prepared.nearest_ml(&[COORD_LIMIT + 1.0; 8], &mut out8, 1 << 20, &mut p_scratch),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                prepared.nearest_ml(&[0.0; 7], &mut out8, 1 << 20, &mut p_scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));
        }
    });
    assert_eq!(
        allocations, 0,
        "construction/enumeration error paths allocated {allocations} times"
    );
}

#[test]
fn highdim_error_paths_allocate_nothing() {
    let bw = BarnesWall16::new().unwrap();
    let leech = Leech24::new().unwrap();
    let mut bw_scratch = AmbientScratch::new();
    let mut leech_scratch = AmbientScratch::new();
    let mut out16 = [0i64; 16];
    let mut out24 = [0i64; 24];
    bw.nearest(&[0.01; 16], &mut out16, 1 << 20, &mut bw_scratch)
        .unwrap();
    leech
        .nearest(&[0.01; 24], &mut out24, 1 << 20, &mut leech_scratch)
        .unwrap();

    let allocations = allocations_during(|| {
        for _ in 0..100 {
            assert!(matches!(
                bw.nearest(&[f64::NAN; 16], &mut out16, 1 << 20, &mut bw_scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                bw.nearest(
                    &[COORD_LIMIT + 1.0; 16],
                    &mut out16,
                    1 << 20,
                    &mut bw_scratch
                ),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                bw.nearest(&[0.0; 15], &mut out16, 1 << 20, &mut bw_scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));

            assert!(matches!(
                leech.nearest(&[f64::NAN; 24], &mut out24, 1 << 20, &mut leech_scratch),
                Err(DecodeError::NonFinite { .. })
            ));
            assert!(matches!(
                leech.nearest(
                    &[COORD_LIMIT + 1.0; 24],
                    &mut out24,
                    1 << 20,
                    &mut leech_scratch
                ),
                Err(DecodeError::CoordinateOutOfRange { .. })
            ));
            assert!(matches!(
                leech.nearest(&[0.0; 23], &mut out24, 1 << 20, &mut leech_scratch),
                Err(DecodeError::LengthMismatch { .. })
            ));
        }
    });
    assert_eq!(
        allocations, 0,
        "highdim error paths allocated {allocations} times"
    );
}
