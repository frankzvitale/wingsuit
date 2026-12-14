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

## Niri configuration (overlay, privacy, and kill-switch)

Add these rules to `~/.config/niri/config.kdl`
so Wingsuit's click-through overlay stays visible to you without feeding back
into PipeWire capture, sensitive windows are blacked out before capture, and
`Super+Escape` halts actuation immediately:

```kdl
layer-rule {
    match namespace="^wingsuit-overlay$"
    block-out-from "screencast" kind="hide"
}

window-rule {
    match app-id=r#"^org\.keepassxc\.KeePassXC$"#
    block-out-from "screencast"
}

binds {
    Super+Escape { spawn "wingsuit" "abort"; }
}
```

## Live Niri smoke-test checklist

Automated tests run strictly against fake ports and recorded fixtures.
To verify live on your Niri desktop:

1. **Store your Gemini API key** (never commit or paste keys into logs/chat):

   ```bash
   secretspec set GEMINI_API_KEY
   ```

   *(Alternatively, set `GEMINI_API_KEY_FILE=/run/secrets/...` on NixOS with
   `sops-nix`.)*

2. **Start in dry-run preview mode** (no virtual pointer/keyboard bound):

   ```bash
   secretspec run --profile live -- nix run .#default -- run \
     --instruction "Highlight the active window title bar and click it"
   ```

   - Approve the `xdg-desktop-portal` ScreenCast dialog for your monitor.
   - Confirm the click-through overlay renders annotations
     and `[dry-run]` callouts without moving the cursor or stealing focus.
   - Send additional instructions via stdin or `wingsuit instruct "..."`.

3. **Verify instant Takeover and recovery**:
   - Press `Super+Escape` (or run `wingsuit abort`)
     and confirm the overlay banner switches to `Paused: kill switch`.
   - Run `wingsuit status` to verify `paused_by_takeover`,
     then `wingsuit resume` to return to `idle`.

4. **Test armed actuation** (explicit opt-in):

   ```bash
   secretspec run --profile live -- nix run .#default -- run --armed
   ```

   - Send a safe instruction
     (`wingsuit instruct "..."`) and verify virtual pointer/keyboard execution.
   - Move your physical mouse mid-session
     and confirm cursor-drift Takeover pauses actuation immediately.
   - When a high-risk action shows a `QuestionPrompt` banner,
     test `wingsuit confirm` and `wingsuit deny`.

## License

MIT — see [LICENSE](LICENSE).
