//! Native Wayland virtual input adapter (`zwlr_virtual_pointer_v1` + `zwp_virtual_keyboard_v1`).
//!
//! Targets Niri and Hyprland with zero root/udev privileges and keeps `/dev/input/event*` clean.

use std::os::fd::AsFd;
use std::time::{Duration, Instant};

use rustix::fs::{MemfdFlags, memfd_create};
use rustix::io::write as rustix_write;
use tokio::runtime::Handle;
use tracing::instrument;
use wayland_client::{
    Connection, Dispatch, EventQueue, QueueHandle,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{wl_keyboard::KeymapFormat, wl_pointer, wl_registry, wl_seat},
};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
    zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
};
use wingsuit_core::{
    DesktopAction, InputActuator, MouseButton, PortError, ScrollDelta, ViewportPoint,
};

use crate::desktop::keymap::{
    KEY_ENTER, char_to_keystroke, compile_us_xkb_keymap, mouse_button_code, resolve_key_combination,
};

const NORMALIZED_EXTENT: u32 = 1000;
const KEY_STATE_RELEASED: u32 = 0;
const KEY_STATE_PRESSED: u32 = 1;
const MAX_WAIT_MILLIS: u32 = 10_000;

/// Native Wayland virtual pointer + keyboard actuator.
pub struct WaylandVirtualInput {
    event_queue: EventQueue<InputState>,
    state: InputState,
    pointer: ZwlrVirtualPointerV1,
    keyboard: ZwpVirtualKeyboardV1,
    started_at: Instant,
    runtime: Handle,
}

impl std::fmt::Debug for WaylandVirtualInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaylandVirtualInput")
            .finish_non_exhaustive()
    }
}

struct InputState;

impl Drop for WaylandVirtualInput {
    fn drop(&mut self) {
        // Always release all modifiers before closing so a panic or disconnect never sticks keys.
        self.keyboard.modifiers(0, 0, 0, 0);
        self.pointer.frame();
        let _ = self.event_queue.flush();
    }
}

impl WaylandVirtualInput {
    /// Connects to the active Wayland compositor and binds virtual pointer and keyboard protocols.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the Wayland connection fails or the compositor lacks
    /// `zwlr_virtual_pointer_manager_v1` or `zwp_virtual_keyboard_manager_v1`.
    #[instrument(skip_all)]
    pub fn connect(runtime: Handle) -> Result<Self, PortError> {
        let conn = Connection::connect_to_env()
            .map_err(|err| PortError::new("input", format!("wayland connect failed: {err}")))?;
        let (globals, mut event_queue) = registry_queue_init::<InputState>(&conn)
            .map_err(|err| PortError::new("input", format!("registry init failed: {err}")))?;
        let qh = event_queue.handle();

        let seat: wl_seat::WlSeat = globals
            .bind(&qh, 1..=9, ())
            .map_err(|err| PortError::new("input", format!("wl_seat unavailable: {err}")))?;
        let pointer_mgr: ZwlrVirtualPointerManagerV1 =
            globals.bind(&qh, 1..=2, ()).map_err(|err| {
                PortError::new(
                    "input",
                    format!("zwlr_virtual_pointer_manager_v1 unavailable: {err}"),
                )
            })?;
        let keyboard_mgr: ZwpVirtualKeyboardManagerV1 =
            globals.bind(&qh, 1..=1, ()).map_err(|err| {
                PortError::new(
                    "input",
                    format!("zwp_virtual_keyboard_manager_v1 unavailable: {err}"),
                )
            })?;

        let pointer = pointer_mgr.create_virtual_pointer(Some(&seat), &qh, ());
        let keyboard = keyboard_mgr.create_virtual_keyboard(&seat, &qh, ());
        upload_xkb_keymap(&keyboard)?;

        let mut state = InputState;
        event_queue
            .roundtrip(&mut state)
            .map_err(|err| PortError::new("input", format!("initial roundtrip failed: {err}")))?;

        Ok(Self {
            event_queue,
            state,
            pointer,
            keyboard,
            started_at: Instant::now(),
            runtime,
        })
    }

    fn timestamp_ms(&self) -> u32 {
        u32::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u32::MAX)
    }

    fn move_absolute(&self, point: ViewportPoint) {
        self.pointer.motion_absolute(
            self.timestamp_ms(),
            u32::from(point.x()),
            u32::from(point.y()),
            NORMALIZED_EXTENT,
            NORMALIZED_EXTENT,
        );
        self.pointer.frame();
    }

    fn click_once(&self, at: ViewportPoint, button: MouseButton) {
        let code = mouse_button_code(button);
        self.move_absolute(at);
        self.pointer
            .button(self.timestamp_ms(), code, wl_pointer::ButtonState::Pressed);
        self.pointer.frame();
        self.pointer
            .button(self.timestamp_ms(), code, wl_pointer::ButtonState::Released);
        self.pointer.frame();
    }

    fn drag(&self, from: ViewportPoint, to: ViewportPoint, button: MouseButton) {
        let code = mouse_button_code(button);
        self.move_absolute(from);
        self.pointer
            .button(self.timestamp_ms(), code, wl_pointer::ButtonState::Pressed);
        self.pointer.frame();
        self.move_absolute(to);
        self.pointer
            .button(self.timestamp_ms(), code, wl_pointer::ButtonState::Released);
        self.pointer.frame();
    }

    fn scroll(&self, at: ViewportPoint, delta: ScrollDelta) {
        self.move_absolute(at);
        let ts = self.timestamp_ms();
        if delta.dy != 0 {
            self.pointer.axis_discrete(
                ts,
                wl_pointer::Axis::VerticalScroll,
                f64::from(delta.dy) * 15.0,
                delta.dy,
            );
        }
        if delta.dx != 0 {
            self.pointer.axis_discrete(
                ts,
                wl_pointer::Axis::HorizontalScroll,
                f64::from(delta.dx) * 15.0,
                delta.dx,
            );
        }
        self.pointer.frame();
    }

    fn type_text(&self, text: &str, press_enter: bool) {
        for ch in text.chars() {
            let Some(stroke) = char_to_keystroke(ch) else {
                continue;
            };
            self.tap_key(stroke.keycode, stroke.modifiers);
        }
        if press_enter {
            self.tap_key(KEY_ENTER, 0);
        }
    }

    fn press_combination(&self, keys: &[String]) -> Result<(), PortError> {
        let (modifiers, triggers) = resolve_key_combination(keys)?;
        self.keyboard.modifiers(modifiers, 0, 0, 0);
        for code in triggers {
            self.keyboard
                .key(self.timestamp_ms(), code, KEY_STATE_PRESSED);
            self.keyboard
                .key(self.timestamp_ms(), code, KEY_STATE_RELEASED);
        }
        self.keyboard.modifiers(0, 0, 0, 0);
        Ok(())
    }

    fn tap_key(&self, keycode: u32, modifiers: u32) {
        if modifiers != 0 {
            self.keyboard.modifiers(modifiers, 0, 0, 0);
        }
        self.keyboard
            .key(self.timestamp_ms(), keycode, KEY_STATE_PRESSED);
        self.keyboard
            .key(self.timestamp_ms(), keycode, KEY_STATE_RELEASED);
        if modifiers != 0 {
            self.keyboard.modifiers(0, 0, 0, 0);
        }
    }

    fn flush_roundtrip(&mut self) -> Result<(), PortError> {
        self.event_queue
            .roundtrip(&mut self.state)
            .map_err(|err| PortError::new("input", format!("wayland roundtrip failed: {err}")))?;
        Ok(())
    }
}

impl InputActuator for WaylandVirtualInput {
    #[instrument(skip_all)]
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        match action {
            DesktopAction::Move { to } => self.move_absolute(*to),
            DesktopAction::Click { at, button } => self.click_once(*at, *button),
            DesktopAction::DoubleClick { at, button } => {
                self.click_once(*at, *button);
                self.click_once(*at, *button);
            }
            DesktopAction::Drag { from, to, button } => self.drag(*from, *to, *button),
            DesktopAction::Scroll { at, delta } => self.scroll(*at, *delta),
            DesktopAction::TypeText { text, press_enter } => self.type_text(text, *press_enter),
            DesktopAction::KeyCombination { keys } => self.press_combination(keys)?,
            DesktopAction::Wait { millis } => {
                let clamped = (*millis).min(MAX_WAIT_MILLIS);
                self.runtime
                    .block_on(tokio::time::sleep(Duration::from_millis(u64::from(
                        clamped,
                    ))));
                return Ok(());
            }
        }
        self.flush_roundtrip()
    }
}

fn upload_xkb_keymap(keyboard: &ZwpVirtualKeyboardV1) -> Result<(), PortError> {
    let keymap = compile_us_xkb_keymap()?;
    let fd = memfd_create("wingsuit-xkb-keymap", MemfdFlags::CLOEXEC)
        .map_err(|err| PortError::new("input", format!("memfd_create failed: {err}")))?;

    let mut written = 0usize;
    while written < keymap.len() {
        let Some(remaining) = keymap.get(written..) else {
            break;
        };
        let n = rustix_write(&fd, remaining)
            .map_err(|err| PortError::new("input", format!("keymap memfd write failed: {err}")))?;
        written = written.saturating_add(n);
    }

    let size = u32::try_from(keymap.len())
        .map_err(|_| PortError::new("input", "XKB keymap exceeded u32 length"))?;
    keyboard.keymap(u32::from(KeymapFormat::XkbV1), fd.as_fd(), size);
    Ok(())
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        _event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_seat::WlSeat,
        _event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrVirtualPointerManagerV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwlrVirtualPointerManagerV1,
        _event: wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrVirtualPointerV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwlrVirtualPointerV1,
        _event: wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardManagerV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpVirtualKeyboardManagerV1,
        _event: wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpVirtualKeyboardV1,
        _event: wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}
