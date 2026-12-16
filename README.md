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

1. **Check compositor protocols, ScreenCast portal, and Niri config**:

   ```bash
   nix run .#default -- doctor
   ```

   Verify `wayland`, `overlay` (`zwlr_layer_shell_v1`), `virtual-input`,
   `screencast-portal`, and `niri-overlay-rule` report `[ok]`.

2. **Test capture, overlay, confirmations, and Takeover offline with `--demo`**
   (no API key):

   ```bash
   nix run .#default -- run --demo \
     --instruction "Highlight the center of the screen"
   ```

   - Approve the `xdg-desktop-portal` ScreenCast dialog for one monitor.
   - Confirm the click-through overlay renders `TextBanner`, `HighlightBox`,
     and `PointerCallout` annotations without moving the cursor
     or stealing focus.
   - Send `"confirm demo action"` via stdin
     or `wingsuit instruct "confirm demo"` to preview a `QuestionPrompt`
     confirmation banner, then test `wingsuit confirm` and `wingsuit deny`.
   - Press `Super+Escape` (or run `wingsuit abort`)
     and confirm the overlay banner switches to `Paused: kill switch`,
     `wingsuit status` reports `paused_by_takeover`,
     and `wingsuit resume` returns to `idle`.

3. **Store your Gemini API key** (never commit or paste keys into logs/chat):

   ```bash
   secretspec set GEMINI_API_KEY --profile live
   ```

   *(Alternatively, set `GEMINI_API_KEY_FILE=/run/secrets/...` on NixOS with
   `sops-nix`.)*

4. **Start in dry-run preview mode with live Gemini** (no virtual input bound):

   ```bash
   secretspec run --profile live -- nix run .#default -- run \
     --instruction "Highlight the center of the active terminal window"
   ```

   - Confirm the click-through overlay renders live Gemini annotations
     and `[dry-run]` callouts without moving the cursor or stealing focus.
   - Send additional instructions via stdin or `wingsuit instruct "..."`.

5. **Test armed actuation** (explicit opt-in):

   ```bash
   secretspec run --profile live -- nix run .#default -- run --armed
   ```

   - Send a safe instruction
     (`wingsuit instruct "..."`) and verify virtual pointer/keyboard execution.
   - Move your physical mouse mid-session
     and confirm cursor-drift Takeover pauses actuation immediately.
   - When a high-risk action shows a `QuestionPrompt` banner,
     test `wingsuit confirm` and `wingsuit deny`.

## Additional modes and providers

- **Guide mode** (visual annotations only, hard-refuses all OS input):
  `wingsuit run --guide`
- **Providers**:
  - `--provider gemini` (default: `gemini-3-flash-preview` fast direct tools)
  - `--provider gemini-live` (`gemini-4-live` warm WebSocket session)
  - `--provider openai-compat --base-url http://127.0.0.1:11434/v1`
    (stateless local VLMs via Ollama/llama.cpp/vLLM, `store: false`)
  - `--decision-monitor` adds parallel `gemini-decision-2` visual safety
    and prompt-injection gating
- **Local RAM-only voice pipeline**:
  `wingsuit run --voice --asr-model-dir /path/to/parakeet-onnx`
  (PipeWire 16 kHz mic -> Silero/RMS speculative VAD -> Parakeet TDT v3 via
  `ort`, hands-free `"confirm"` / `"deny"` / `"stop"` / `"resume"`; use
  `.#wingsuit-cuda` for GPU execution providers)
- **Multi-monitor targeting**:
  auto-correlates the ScreenCast stream to Niri's `wl_output`
  for aligned overlay and virtual pointer binding,
  or override with `--output DP-1`
- **Optional MCP server**
  (stdio JSON-RPC 2.0 routed through `Session` and `SafetyGate`):
  `wingsuit mcp` (defaults to `--dry-run`; pass `--armed` or `--guide`)

## License

MIT — see [LICENSE](LICENSE).
