# Rust workspace guide

## Workspace layout and dependency hygiene

- `crates/wingsuit-core`: pure domain types, `Session` state machine,
  `SafetyGate`, and port traits
  (`ScreenCapture`, `InputActuator`, `OverlaySurface`, `VoiceInput`,
  `InferenceBackend`).
  Keep this crate free of OS, Wayland, PipeWire, ML runtime, async runtime,
  or network dependencies.
- `crates/wingsuit`: binary entrypoint and concrete adapters organized
  as deep internal modules (`desktop/`, `voice/`, `inference/`, `cli/`).
  Extract a new workspace crate only
  when an adapter grows heavy enough to justify separate compilation.
- Declare shared versions
  and strict lints in the root `Cargo.toml` under `[workspace.dependencies]`
  and `[workspace.lints]` and inherit them in every member crate
  (`lints.workspace = true`).

## Deep-module seams and error design

- Design interfaces before implementations:
  keep port traits small and focused on caller needs rather than mirroring
  upstream Wayland, PipeWire, or vendor SDK structs.
- Use `thiserror` for typed library errors in `wingsuit-core`
  and adapter boundaries;
  reserve `anyhow` or top-level error formatting for `cli/`.
- Avoid `unwrap()` and `expect()` in production code
  (enforced by workspace Clippy lints); allow them only in tests.

## Local ML (`ort`) and Nix CUDA purity traps

When adding local ONNX Runtime VAD/ASR (Silero VAD + Parakeet via `ort` 2.0):

- Disable default `ort` features
  (`download-binaries` fails inside Nix's network-isolated build sandbox).
- Enable `load-dynamic` and pin the `api-XX` feature to match Nixpkgs'
  `pkgs.onnxruntime` version (`api-27` for ONNX Runtime 1.27.x).
- Unify a single `ort` version across VAD and ASR:
  `ort-sys` declares `links = "onnxruntime"`,
  so Cargo rejects duplicate `ort-sys` versions.
- Gate GPU execution providers behind the `cuda` Cargo feature
  and fall back to CPU if CUDA initialization is unavailable at runtime.
- Keep the default package CPU-only in `flake.nix`;
  wire `pkgs.onnxruntime.override { cudaSupport = true; }`,
  `autoAddDriverRunpath`,
  and `wrapProgram` (`ORT_DYLIB_PATH`) only in
  `packages.<system>.wingsuit-cuda`.
