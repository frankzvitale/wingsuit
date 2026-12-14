# Coding standards

Judgement-call rules for code review.
Mechanical formatting, Clippy, license checks,
and static lints live in `devenv.nix`.

## Domain standards

Load only the guides that match files changed in the diff:

- Rust code and Cargo layout: [docs/agents/rust.md](docs/agents/rust.md)
- Tests and fakes: [docs/agents/testing.md](docs/agents/testing.md)
- Markdown, comments, and agent instructions:
  [docs/agents/writing.md](docs/agents/writing.md)
- Glossary vocabulary and ADR alignment:
  [docs/agents/domain.md](docs/agents/domain.md)

## Cross-cutting review rules

- **Deep modules over pass-through wrappers**:
  reject shallow layers that only forward parameters or mirror a vendor SDK 1:1.
  Push protocol quirks inside the adapter so callers see a small,
  stable interface.
- **Two adapters earn a seam**:
  do not introduce speculative traits for things
  that have only one implementation and no test-isolation need.
- **Hot-path latency discipline**: keep frame diffing, cursor-drift checks,
  and overlay damage submission free of unnecessary allocations, blocking I/O,
  or full-frame copies.
- **Define errors out of existence**: prefer typed states
  (e.g., `SessionState`, normalized `ViewportPoint`)
  over boolean flags or unchecked numeric pairs.
- **Privacy invariants**: verify that new adapters never log raw pixels,
  transcripts, or secrets,
  and pass `store: false` on cloud endpoints that support stateless requests.
- **Safety gate integrity**:
  confirm that every OS input actuation path flows through the safety gate
  and honors dry-run mode and human takeover.
- **Domain vocabulary**: use terms from [GLOSSARY.md](GLOSSARY.md) consistently
  across types, modules, tests, and PR descriptions.
