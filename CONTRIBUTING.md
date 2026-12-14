# Contributing

Contributions start with an Issue and resolve through a linked Pull Request.
`CHANGELOG.md` is a concise user-facing release index following
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), not a decision
or implementation log.

## Branch model

`main` is the stable release line and the default branch. It is a release
pointer only: it takes no direct commits and only merges or fast-forwards onto
a released commit.

`v0` is the active `0.x` development and integration line. Target `0.x` changes
at `v0`. A release bumps the version in `Cargo.toml` and dates its
`CHANGELOG.md` section on `v0`, lands on `main` via a release PR, and is tagged
`vX.Y.Z` on `main`. When a future major line (`v1`, etc.) opens, it stays
current with the prior line through forward-merges.

Registry publication is currently disabled (`publish = false` in `Cargo.toml`
because an unrelated crate occupies the `lattice-engine` name on crates.io),
while `just validate package` still verifies the packaged archive and MSRV
build.

## Issues, pull requests, and release notes

Every substantive change starts with an Issue matching the shared ecosystem
templates (Bug Report or Change Proposal) describing the problem or proposal,
constraints, alternatives, rationale, dependencies, and blockers. Keep the Issue
current when scope or decisions change.

The PR targets `v0` (except release PRs into `main`) and records the
implemented summary, deviations from the Issue, tradeoffs, verification
actually run (naming microarchitecture/tier and any unverified targets), and
the user-facing `CHANGELOG.md` entry. Partial work uses `Refs #N`; a PR closes
an Issue (`Closes #N`) only when resolved completely.

Prefix breaking changes in `CHANGELOG.md` with `**Breaking:**` and include a
migration pointer.

## Running checks

Run all builds, tests, and benchmarks on a remote compute node (`U1`); run
`just --list` for the full recipe surface:

```sh
just doctor
just test
just test tiers
just validate
```

Individual validation checks:

```sh
just validate lint
just validate doc
just validate deps
just validate features
just validate tiers
just validate miri
just validate coverage
just validate msrv
just validate cross
just validate package
```

Before releasing, also run the `E_8` shaping release gate:

```sh
cargo run --release --example e8_awgn
```
