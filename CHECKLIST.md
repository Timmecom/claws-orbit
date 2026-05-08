# Swept-Pair CCD Checklist

Status markers: `[ ]` not started | `[~]` in progress | `[x]` complete | `[!]` blocked/fallback

## Progress

- [x] Re-audit missed-shot paths after user report. Remark: Found engine ordering drift, stale `t - 1` lead targeting in Rust/package decoders, old inbound snapshot checks, and v2 package-cache invalidation missing template sources.
- [x] Read PLAN.md and inspect affected files. Remark: Found the old two-phase collision code in Python, Rust, and rule-agent prediction; `rg` is access-blocked, so using `Select-String`.
- [x] Update Python interpreter collision logic in `python_version/orbit_wars.py`. Remark: Added swept-pair helper, precomputed regular/comet paths before fleet movement, and apply positions before combat.
- [x] Add Python tunneling regression test in `python_version/test_orbit_wars.py`. Remark: Added focused rotating-planet tunneling case from updated source.
- [x] Update Rust backend in `src/env.rs`. Remark: Added swept-pair helper and matched Python precompute/apply ordering; `cargo build` passes with PyO3 ABI-forward env for Python 3.13.
- [x] Add Rust/Python parity coverage under `tests/`. Remark: Added swept-pair tunneling parity to `tests/test_dynamics.py`.
- [x] Update rule-agent physics predictor in `rule-agents/lib/physics.py`. Remark: Added `_swept_pair_hit` and unified moving/static planet predictions as `hit_kind="planet"`.
- [x] Audit `planet_sweep` callers. Remark: Updated `rule-agents/lib/threat.py`; no remaining active `planet_sweep` handling needed.
- [x] Run verification commands. Remark: Passed `python_version/test_orbit_wars.py`, `tests/test_dynamics.py`, `tests/test_rule_agent_physics.py`, `cargo build`, `maturin develop`, v1/v2 random smoke tests, and one-game v1/v2 random-vs-starter tournaments. Full `tests/` has 258 passed, 2 skipped, 6 unrelated tournament/self-play expectation failures noted in final.
