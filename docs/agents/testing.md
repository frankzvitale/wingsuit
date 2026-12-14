# Testing guide

Wingsuit relies on tight,
deterministic tests so agents can iterate rapidly without touching a live
desktop or spending cloud API credits.

## What to test and where

| Layer | Location | Strategy |
| --- | --- | --- |
| Pure domain (`Session`, `SafetyGate`, `ViewportPoint`, frame diffing) | Unit tests in `crates/wingsuit-core` | Test behavior and invariants exhaustively with TDD. Zero I/O, zero sleeps, sub-millisecond runtime. |
| Orchestration & adapter seams | Integration tests in `crates/wingsuit/tests/` | Drive the session loop through in-memory fake adapters implementing `wingsuit-core` port traits. Verify end-to-end flows: voice/text instruction -> frame -> model action + annotation -> safety gate -> dry-run or armed actuation -> takeover pause. |
| Wire protocol & serialization | Unit tests beside each provider/protocol adapter | Parse recorded JSON/SSE/WebSocket fixtures (Gemini Computer Use 0-999 coordinates, `safety_decision`, OpenAI `store: false`, `wlr` pixel swizzle). |
| Live desktop & live API smoke tests | Explicit `#[ignore]` tests or CLI subcommand | Opt-in only; never run in `rust-test` or `devenv test`. |

## Testing principles

- **Test across seams, not internals**: assert observable state transitions,
  emitted `Overlay` annotations,
  and `InputActuator` calls through port traits
  so internal refactors do not break tests.
- **Keep tests deterministic**:
  inject clocks or monotonic timestamps rather than sleeping on wall-clock
  timers.
- **Never touch the live desktop in default tests**:
  automated test runs must never connect to `$WAYLAND_DISPLAY`
  for input injection, open a real microphone, or call external cloud endpoints.
- **Fast inner loop**: run `rust-test`
  (`cargo nextest run --workspace`)
  continuously while developing,
  then run `devenv test` as the Gate before committing or pushing.
