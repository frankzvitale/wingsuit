# 0002: Niri-first Wayland capture, input, and overlay protocols

Wingsuit targets Niri first and Hyprland second,
while designing port traits to support KDE Plasma and GNOME later.
For Phase 1 we use `xdg-desktop-portal` `ScreenCast` + PipeWire
(dual-negotiating `SPA_DATA_DmaBuf` via `libglvnd` EGL/GLES2 with automatic
`SPA_DATA_MemFd` fallback), native Wayland virtual input
(`zwlr_virtual_pointer_v1` and `zwp_virtual_keyboard_v1`), and a
`wlr-layer-shell` click-through overlay rendered with `tiny-skia` on `wl_shm`.

## Considered options

- **`RemoteDesktop` portal + `libei` (`reis`) for Phase 1**:
  the right cross-desktop standard for Plasma and GNOME,
  but `RemoteDesktop`/EIS support is not yet merged in Niri or Hyprland.
  We will add a `reis` adapter behind `InputActuator` for Phase 2
  and prefer it automatically once supported.
- **`/dev/uinput` kernel injection**: works on all compositors,
  but requires elevated privileges
  (`input` group or udev rules)
  and injects at the kernel `evdev` layer
  where synthetic events collide with physical takeover detection.
  Rejected as a default.
- **`wgpu` / GPU overlay rendering**:
  adds EGL/Vulkan initialization overhead and driver fragility
  for simple 2D annotations and boxes
  that `tiny-skia` renders on CPU in under 2 ms
  and tests cleanly on headless compositors.
- **`SPA_DATA_MemFd`-only capture**:
  Niri `v26.04` advertises only `SPA_DATA_DmaBuf` with mandatory GPU modifiers
  (NVIDIA tiled VRAM, AMD/Intel modifiers).
  Dual-negotiating `SPA_DATA_DmaBuf`
  (detiled via an isolated headless `libglvnd` EGL/GLES2 importer)
  alongside `SPA_DATA_MemFd` fallback works across Niri `v26.04`, Niri `main`,
  Hyprland, Plasma, GNOME,
  and headless VMs while keeping `packages.<system>.default` 100% free
  and `wingsuit-core` `#![forbid(unsafe_code)]`.

## Consequences

- Niri users must exclude the overlay surface from capture with
  `block-out-from "screencast" kind="hide"` (not default black-box blocking) on
  namespace `^wingsuit-overlay$` to prevent overlay feedback loops.
- GNOME lacks `wlr-layer-shell`;
  the `OverlaySurface` adapter must degrade gracefully to no-op
  when `zwlr_layer_shell_v1` is absent.
- Using compositor-level virtual input keeps physical `/dev/input/event*`
  streams clean for optional hardware takeover detection alongside PipeWire
  cursor-drift detection and kill-switch keybinds.
