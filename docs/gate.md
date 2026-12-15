# The Gate

Run the [Gate](../GLOSSARY.md) locally with `devenv test`.
It formats and lints the source tree and builds every flake check,
including the default CPU package and its workspace test suite.
GitHub Actions runs the same command on every pull request and push to `master`.

The [Inner loop](../GLOSSARY.md) trades full hermeticity for speed
while iterating: `rust-test` (`cargo nextest run --workspace`) and `rust-lint`
(`cargo clippy --workspace --all-targets -- -D warnings`)
use incremental local Cargo caches and see untracked files.
Nix builds see only tracked files and pinned inputs,
so `devenv test` gives the same verdict on every machine.

## How it is built

```text
crane artifacts      buildDepsOnly caches workspace dependencies once
flake checks         wingsuit, wingsuit-clippy, wingsuit-nextest, wingsuit-doctest, wingsuit-deny
lib.gate             linkFarm of every check: one installable
nix-checks           nix build lib.gate (working tree, or a given commit)
```

## Gate checks in the Inner loop

Enter `devenv shell` once to install the pre-commit and pre-push hooks:

- At commit, hooks check staged changes
  (`treefmt`, `clippy`, `cargo-deny`, `rumdl`, `deadnix`, `statix`,
  `actionlint`, `zizmor`, `shellcheck`, `yamllint`, `tombi`, `gitleaks`,
  and `convco` commit messages).
- In `devenv test`, `git-hooks` runs tree-level linters
  and `nix:checks` runs every Rust check once via `crane`.
  This avoids compiling workspace dependencies twice.
- At push, `nix-checks` builds `lib.gate` from the pushed commit
  (`PRE_COMMIT_TO_REF`), ensuring untracked files cannot hide broken builds.

## Rules

- Keep every check under `checks.<system>` 100% free, CPU-only,
  and fast so `devenv test` and CI never download or compile CUDA toolkits.
- Build and verify GPU acceleration explicitly with `nix build .#wingsuit-cuda`.
- Keep live-desktop Wayland tests and live cloud API smoke tests opt-in
  and outside `devenv test`.
