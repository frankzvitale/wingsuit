# Wingsuit

Low-latency, privacy-focused open-source desktop control and overlay daemon
for Wayland Linux, inspired by OpenAI Skydive.

Targets **Niri** first, **Hyprland** second,
and **KDE Plasma / GNOME** behind compositor-agnostic traits.

## Quick start

```bash
# Enter the pinned development shell and install git hooks
devenv shell

# Run fast inner-loop Rust tests and lints
rust-test
rust-lint

# Run the full local and CI Gate (formatting, lints, Nix package + checks)
devenv test

# Build the CPU-only default package or the CUDA-enabled variant
nix build .#default
nix build .#wingsuit-cuda
```

## Niri overlay and privacy rule

Add this layer rule to `~/.config/niri/config.kdl`
so Wingsuit's click-through overlay stays visible to you without feeding back
into PipeWire screen capture:

```kdl
layer-rule {
    match namespace="^wingsuit-overlay$"
    block-out-from "screencast" kind="hide"
}
```

## License

MIT — see [LICENSE](LICENSE).
