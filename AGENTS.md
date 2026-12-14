# AGENTS.md

## Hard boundaries

- **No live desktop actuation in automated tests**:
  run unit and integration tests strictly against fake ports
  and headless fixtures.
  Reserve live Wayland input injection, microphone capture,
  and live cloud API calls for explicit opt-in smoke commands.
- **Zero disk persistence of user media**:
  keep captured frames and raw audio in bounded RAM buffers only,
  and discard them after use.
  Never write raw screenshots, audio clips, or provider API keys to disk, logs,
  Git, or chat.
- **Stateless cloud requests**: send `store: false` where supported,
  avoid server-side file upload APIs for captures,
  and manage turn history locally in memory.
- **No research notes on `master`**:
  commit raw research only on dedicated `research/*` branches;
  keep distilled decisions in `docs/adr/` and terms in `GLOSSARY.md`.
- **Keep `wingsuit-core` pure**: `crates/wingsuit-core` owns domain types,
  the session state machine, safety policy, and port traits with zero OS,
  Wayland, PipeWire, ML, or network dependencies.

## Read before acting

Load every matching guide before planning or editing.

| When touching or doing | Read |
| --- | --- |
| Rust crates, traits, `Cargo.toml`, or `ort`/CUDA features | [docs/agents/rust.md](docs/agents/rust.md) |
| Writing or organizing tests, fakes, or benchmarks | [docs/agents/testing.md](docs/agents/testing.md) |
| `docs/`, `*.md`, `AGENTS.md`, `CODING_STANDARDS.md`, or comments | [docs/agents/writing.md](docs/agents/writing.md) (plus `writing-for-agents` skill for agent instructions) |
| Domain terminology, `GLOSSARY.md`, or ADRs | [docs/agents/domain.md](docs/agents/domain.md) |
| Gate checks, `devenv.nix`, `flake.nix`, or CI | [docs/gate.md](docs/gate.md) |

## Standing decisions

- **Two-crate Cargo workspace**: `crates/wingsuit-core`
  (pure domain and ports) plus `crates/wingsuit` (binary and concrete adapters).
  Split out a new crate only when an adapter earns compile-time isolation.
- **Vanilla Nix flake**: no `flake-parts` or `snowfall`.
  `packages.<system>.default` stays 100% free and CPU-only so CI
  and the Gate remain fast;
  GPU support lives in `packages.<system>.wingsuit-cuda`.
- **Deep modules**: hide protocol
  and vendor complexity behind narrow port traits
  (`ScreenCapture`, `InputActuator`, `OverlaySurface`, `VoiceInput`,
  `InferenceBackend`).
- **Safety by default**: default to dry-run/preview actuation until armed,
  yield immediately on human takeover,
  and gate risky actions with explicit confirmation.

## Verifying changes

`devenv.nix` owns formatting and static checks;
`devenv test` is the [Gate](docs/gate.md) and runs the same pinned tools locally
and in CI.

| Change type | Required checks |
| --- | --- |
| Rust code or `Cargo.toml` / `Cargo.lock` | `rust-test`, `rust-lint`, and `devenv test` |
| Nix files, `flake.lock`, or `.github/` | `devenv test` and `nix flake check` |
| Documentation only | `devenv test` (or `git diff --check` + `rumdl` for quick edits before committing) |
| Mixed changes | Union of the applicable rows above |

- Use `rust-test` and `rust-lint` for the fast inner loop;
  run `devenv test` before finishing or pushing.
- Nix commands that fetch inputs need network access outside a network-isolated
  sandbox.

## Working conventions and Git

- Resolve routine engineering details from context and ask only
  when missing information materially changes product behavior
  or security boundaries.
- **Git**: atomic conventional commits
  (`type(scope): imperative summary`,
  e.g. `feat(core): add takeover pause transition`,
  `fix(wayland): clamp overlay damage rect`).
  Enforced by `convco`.
- **Default branch**: `master`.
