# Wingsuit

Low-latency desktop control and overlay daemon for Wayland Linux.

## Language

**Session**: A bounded period during which Wingsuit observes the desktop
and accepts user instructions to plan or execute actions.
_Avoid_: Thread, conversation, run

**Instruction**: A user goal expressed by voice or text
that drives planning during a Session.
_Avoid_: Prompt, request, command

**Frame**: A single captured desktop image with its dimensions,
monotonic timestamp, and optional damage and cursor metadata.
_Avoid_: Screenshot, image, buffer

**ViewportPoint**: A screen coordinate expressed on a normalized 0..=999 grid
independent of physical output resolution.
_Avoid_: Pixel, raw coordinate, point

**DesktopAction**: A concrete input operation targeting the desktop,
such as clicking, typing, scrolling, dragging, or pressing a key combination.
_Avoid_: Tool call, step, event

**Annotation**: A model-driven visual primitive rendered on the Overlay,
such as a highlight box, pointer callout, status banner,
or confirmation question.
_Avoid_: Drawing, widget, graphic

**Overlay**: A click-through desktop layer surface that displays Session status
and Annotations above normal windows without stealing focus.
_Avoid_: HUD, window, popup

**SafetyGate**: The policy check between a proposed DesktopAction
and OS actuation that classifies actions as allowed,
requiring explicit confirmation, or blocked.
_Avoid_: Guardrail, filter, validator

**ArmingMode**: Whether Wingsuit previews proposed DesktopActions on the Overlay
(`DryRun`), explains and annotates without ever permitting OS input (`Guide`),
or dispatches actions to the OS (`Armed`).
_Avoid_: Live mode, safe mode, flag

**LocalCommand**: A deterministic Instruction intercepted
and translated locally inside `wingsuit-core` before invoking cloud
or local model inference, still routed through `SafetyGate` and `ArmingMode`.
_Avoid_: Macro, hotkey hack, bypass

**Takeover**: Immediate suspension of autonomous actuation triggered by physical
user input or a kill-switch hotkey.
_Avoid_: Interrupt, abort, cancel

**Gate**: The single reproducible verification command
(`devenv test`)
that runs formatting, linting, tests, and Nix flake checks locally and in CI.
_Avoid_: Pipeline, check suite

**Inner loop**: Fast local iteration commands
(`rust-test`, `rust-lint`)
using incremental Cargo caches before running the Gate.
_Avoid_: Quick check, dev test
