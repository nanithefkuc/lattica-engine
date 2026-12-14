#!/usr/bin/env bash
# Shared configuration constants for lattica-engine tooling scripts.

CRATE="lattica-engine"
MSRV="1.89"
# Swept backend tiers, strongest first. V3GfniCrypto shares the V3 dispatch
# arm and is covered by direct kernel tests, so it stays out of the sweep.
TIERS="v3 scalar"
COV_MIN="95"
COV_IGNORE=""

# Runtime dependency allowlist (U5).
ALLOWED_RUNTIME="lattica archmage simdispatch"

# Resolve pinned benchmark core: prefer ETALE_CORE, fall back to legacy FEC_GOLDEN_CORE.
resolve_bench_core() {
    local core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
    if [[ -n "${core}" ]]; then
        export ETALE_CORE="${core}"
        printf '%s\n' "${core}"
    fi
}
