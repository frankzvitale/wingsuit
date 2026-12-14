# 0001: Two-crate Cargo workspace

We structure Wingsuit as a two-crate Cargo workspace
(`crates/wingsuit-core` for pure domain logic and port traits;
`crates/wingsuit` for the binary and concrete Wayland, voice,
and inference adapters) instead of either a single flat crate
or an upfront five-crate split.

## Considered options

- **Single crate (`src/` modules)**: lowest initial ceremony,
  but gives no compile-time guard preventing OS, Wayland,
  or network dependencies from leaking into the session state machine
  and safety gate.
- **Five-crate workspace upfront (`core`, `wayland`, `voice`, `inference`,
  `cli`)**: preemptive scaffolding before protocol seams stabilize, creating
  cross-crate visibility churn and shallow pass-through types.
- **Two-crate workspace (chosen)**: compiler-enforced purity for `wingsuit-core`
  (zero OS/FFI/network/ML dependencies, sub-second test compilation)
  while keeping adapters as deep internal modules inside `wingsuit`
  until a heavy adapter earns its own crate.

## Consequences

- Every safety-critical rule
  (`SafetyGate`, `ArmingMode`, `Takeover`, `Session` transitions)
  lives in `wingsuit-core` and is 100% testable without a Wayland compositor,
  GPU, or network.
- Workspace lints and dependency inheritance are established from commit 1,
  so extracting a third crate later requires no workspace migration.
