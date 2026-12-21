#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

pin_command() {
    local core
    core=$(resolve_bench_core || true)
    if [[ -n "${core}" ]]; then
        PIN=(taskset -c "${core}")
        echo "pinned to core ${core}"
    else
        PIN=()
        echo "warning: ETALE_CORE unset; the run is not core-pinned" >&2
    fi
}

run_criterion() {
    local name="$1"
    shift
    local select=()
    pin_command
    [[ -n "${name}" ]] && select=(--bench "${name}")
    "${PIN[@]}" cargo bench --all-features "${select[@]}" -- "$@"
}

mode="${1:-help}"
shift || true

case "${mode}" in
    help|-h|--help)
        cat <<'EOF'
Usage: just bench <mode> [args...]

Modes:
  save [name] [args...]           Save Criterion baseline (`before`)
  compare [name] [args...]        Compare against Criterion baseline (`before`)
  run [name] [args...]            Run a target with raw arguments (`optimization` emits CSV)
  fplll                           Rust side of the fplll comparison (external/bench-fplll)
  profile [args...]               Build profiling profile with frame pointers
  perf <name> [seconds] [args...] Record perf profile for one bench target
EOF
        ;;
    save)
        name="${1:-}"
        [[ $# -gt 0 ]] && shift
        run_criterion "${name}" --save-baseline before "$@"
        ;;
    compare)
        name="${1:-}"
        [[ $# -gt 0 ]] && shift
        run_criterion "${name}" --baseline before "$@"
        ;;
    run)
        name="${1:-}"
        [[ $# -gt 0 ]] && shift
        run_criterion "${name}" "$@"
        ;;
    fplll)
        # Prints the CSV shape of the separately built C++ binary in
        # external/bench-fplll/; BENCHMARKS.md documents that build.
        pin_command
        "${PIN[@]}" cargo run --release --manifest-path external/bench-fplll/Cargo.toml "$@"
        ;;
    profile)
        RUSTFLAGS="-C force-frame-pointers=yes" cargo build --profile profiling --all-features --all-targets "$@"
        ;;
    perf)
        name="${1:?usage: bench.sh perf <bench-name> [seconds] [args...]}"
        shift
        seconds="${1:-5}"
        [[ $# -gt 0 ]] && shift
        bin=$(RUSTFLAGS="-C force-frame-pointers=yes" cargo build --profile profiling \
            --all-features --bench "${name}" --message-format=json-render-diagnostics \
            | jq -r 'select(.executable != null) | .executable' | tail -1)
        [[ -n "${bin}" ]] || { echo "no bench binary for ${name}" >&2; exit 1; }
        pin_command
        "${PIN[@]}" perf record -g --call-graph fp -o perf.data -- \
            "${bin}" --bench --profile-time "${seconds}" "$@"
        echo "perf report -i perf.data"
        ;;
    *)
        printf 'bench.sh: unknown mode "%s" (run `just bench help`)\n' "${mode}" >&2
        exit 2
        ;;
esac
