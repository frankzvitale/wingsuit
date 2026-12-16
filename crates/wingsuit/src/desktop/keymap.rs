//! Pure XKB keymap compilation and Linux evdev keycode/modifier mapping for virtual keyboard input.

use wingsuit_core::{MouseButton, PortError};
use xkbcommon::xkb;

/// Standard XKB modifier bitmasks matching the default US PC105 keymap.
pub const MOD_SHIFT: u32 = 1 << 0;
pub const MOD_CTRL: u32 = 1 << 2;
pub const MOD_ALT: u32 = 1 << 3;
pub const MOD_SUPER: u32 = 1 << 6;

/// Linux `evdev` keycode for Enter/Return (`KEY_ENTER`).
pub const KEY_ENTER: u32 = 28;

/// Linux `evdev` button codes (`BTN_LEFT`, `BTN_RIGHT`, `BTN_MIDDLE`).
pub const fn mouse_button_code(button: MouseButton) -> u32 {
    match button {
        MouseButton::Left => 0x110,
        MouseButton::Right => 0x111,
        MouseButton::Middle => 0x112,
    }
}

/// One resolved keystroke (Linux `evdev` scancode + XKB depressed modifier mask).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyStroke {
    pub keycode: u32,
    pub modifiers: u32,
}

/// Compiles the default US XKB keymap into a NUL-terminated text buffer for `zwp_virtual_keyboard_v1`.
///
/// # Errors
///
/// Returns [`PortError`] if `libxkbcommon` cannot construct the default keymap.
pub fn compile_us_xkb_keymap() -> Result<Vec<u8>, PortError> {
    let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_names(
        &context,
        "",
        "",
        "us",
        "",
        None,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .ok_or_else(|| PortError::new("keymap", "failed to compile US XKB keymap"))?;

    let mut bytes = keymap
        .get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1)
        .into_bytes();
    if bytes.last() != Some(&0) {
        bytes.push(0);
    }
    Ok(bytes)
}

/// Maps a single printable ASCII or control character to a US QWERTY `evdev` [`KeyStroke`].
pub fn char_to_keystroke(ch: char) -> Option<KeyStroke> {
    if let Some(stroke) = letter_keystroke(ch) {
        return Some(stroke);
    }
    if let Some(stroke) = digit_or_symbol_keystroke(ch) {
        return Some(stroke);
    }
    punctuation_keystroke(ch)
}

/// Resolves a named key combination (e.g., `["ctrl", "c"]` or `["Super", "Escape"]`) into
/// an aggregated modifier bitmask and ordered trigger keycodes.
///
/// # Errors
///
/// Returns [`PortError`] if any key name is unknown or no key was provided.
pub fn resolve_key_combination(keys: &[String]) -> Result<(u32, Vec<u32>), PortError> {
    if keys.is_empty() {
        return Err(PortError::new("keymap", "empty key combination"));
    }

    let mut modifiers = 0u32;
    let mut trigger_keys = Vec::new();

    for raw in keys {
        let lower = raw.trim().to_ascii_lowercase();
        if let Some(mask) = modifier_mask(&lower) {
            modifiers |= mask;
            continue;
        }
        let code = named_key_code(&lower)
            .ok_or_else(|| PortError::new("keymap", format!("unsupported key name: {raw}")))?;
        trigger_keys.push(code);
    }

    Ok((modifiers, trigger_keys))
}

fn modifier_mask(name: &str) -> Option<u32> {
    match name {
        "shift" | "lshift" | "rshift" => Some(MOD_SHIFT),
        "ctrl" | "control" | "lctrl" | "rctrl" => Some(MOD_CTRL),
        "alt" | "lalt" | "ralt" | "option" => Some(MOD_ALT),
        "super" | "meta" | "logo" | "win" | "cmd" | "command" => Some(MOD_SUPER),
        _ => None,
    }
}

fn named_key_code(name: &str) -> Option<u32> {
    if name.chars().count() == 1
        && let Some(ch) = name.chars().next()
        && let Some(stroke) = char_to_keystroke(ch)
    {
        return Some(stroke.keycode);
    }
    special_key_code(name).or_else(|| function_key_code(name))
}

fn special_key_code(name: &str) -> Option<u32> {
    match name {
        "esc" | "escape" => Some(1),
        "minus" => Some(12),
        "plus" | "equal" => Some(13),
        "backspace" => Some(14),
        "tab" => Some(15),
        "enter" | "return" => Some(KEY_ENTER),
        "space" => Some(57),
        "home" => Some(102),
        "up" | "arrowup" => Some(103),
        "pageup" | "page_up" => Some(104),
        "left" | "arrowleft" => Some(105),
        "right" | "arrowright" => Some(106),
        "end" => Some(107),
        "down" | "arrowdown" => Some(108),
        "pagedown" | "page_down" => Some(109),
        "insert" => Some(110),
        "delete" | "del" => Some(111),
        _ => None,
    }
}

fn function_key_code(name: &str) -> Option<u32> {
    match name {
        "f1" => Some(59),
        "f2" => Some(60),
        "f3" => Some(61),
        "f4" => Some(62),
        "f5" => Some(63),
        "f6" => Some(64),
        "f7" => Some(65),
        "f8" => Some(66),
        "f9" => Some(67),
        "f10" => Some(68),
        "f11" => Some(87),
        "f12" => Some(88),
        _ => None,
    }
}

fn letter_keystroke(ch: char) -> Option<KeyStroke> {
    let modifiers = if ch.is_ascii_uppercase() {
        MOD_SHIFT
    } else {
        0
    };
    let code = match ch.to_ascii_lowercase() {
        'q' => 16,
        'w' => 17,
        'e' => 18,
        'r' => 19,
        't' => 20,
        'y' => 21,
        'u' => 22,
        'i' => 23,
        'o' => 24,
        'p' => 25,
        'a' => 30,
        's' => 31,
        'd' => 32,
        'f' => 33,
        'g' => 34,
        'h' => 35,
        'j' => 36,
        'k' => 37,
        'l' => 38,
        'z' => 44,
        'x' => 45,
        'c' => 46,
        'v' => 47,
        'b' => 48,
        'n' => 49,
        'm' => 50,
        _ => return None,
    };
    Some(KeyStroke {
        keycode: code,
        modifiers,
    })
}

fn digit_or_symbol_keystroke(ch: char) -> Option<KeyStroke> {
    let (code, shifted) = match ch {
        '1' => (2, false),
        '!' => (2, true),
        '2' => (3, false),
        '@' => (3, true),
        '3' => (4, false),
        '#' => (4, true),
        '4' => (5, false),
        '$' => (5, true),
        '5' => (6, false),
        '%' => (6, true),
        '6' => (7, false),
        '^' => (7, true),
        '7' => (8, false),
        '&' => (8, true),
        '8' => (9, false),
        '*' => (9, true),
        '9' => (10, false),
        '(' => (10, true),
        '0' => (11, false),
        ')' => (11, true),
        _ => return None,
    };
    Some(KeyStroke {
        keycode: code,
        modifiers: if shifted { MOD_SHIFT } else { 0 },
    })
}

fn punctuation_keystroke(ch: char) -> Option<KeyStroke> {
    let (code, shifted) = match ch {
        '-' => (12, false),
        '_' => (12, true),
        '=' => (13, false),
        '+' => (13, true),
        '\t' => (15, false),
        '[' => (26, false),
        '{' => (26, true),
        ']' => (27, false),
        '}' => (27, true),
        '\n' => (KEY_ENTER, false),
        ';' => (39, false),
        ':' => (39, true),
        '\'' => (40, false),
        '"' => (40, true),
        '`' => (41, false),
        '~' => (41, true),
        '\\' => (43, false),
        '|' => (43, true),
        ',' => (51, false),
        '<' => (51, true),
        '.' => (52, false),
        '>' => (52, true),
        '/' => (53, false),
        '?' => (53, true),
        ' ' => (57, false),
        _ => return None,
    };
    Some(KeyStroke {
        keycode: code,
        modifiers: if shifted { MOD_SHIFT } else { 0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_us_xkb_keymap_with_nul_terminator() {
        let bytes = compile_us_xkb_keymap().expect("xkb keymap");
        assert!(bytes.len() > 100);
        assert_eq!(bytes.last(), Some(&0));
    }

    #[test]
    fn maps_ascii_and_shifted_symbols() {
        assert_eq!(
            char_to_keystroke('a'),
            Some(KeyStroke {
                keycode: 30,
                modifiers: 0,
            })
        );
        assert_eq!(
            char_to_keystroke('A'),
            Some(KeyStroke {
                keycode: 30,
                modifiers: MOD_SHIFT,
            })
        );
        assert_eq!(
            char_to_keystroke(':'),
            Some(KeyStroke {
                keycode: 39,
                modifiers: MOD_SHIFT,
            })
        );
    }

    #[test]
    fn resolves_modifier_and_trigger_key_combinations() {
        let keys = vec!["Ctrl".into(), "Shift".into(), "c".into()];
        let (mods, triggers) = resolve_key_combination(&keys).expect("valid combo");
        assert_eq!(mods, MOD_CTRL | MOD_SHIFT);
        assert_eq!(triggers, vec![46]);
    }

    #[test]
    fn resolves_every_local_command_shortcut() {
        let mut parser = wingsuit_core::LocalCommandParser::default();
        for phrase in [
            "next tab",
            "previous tab",
            "new tab",
            "close tab",
            "reopen tab",
            "go back",
            "go forward",
            "zoom in",
            "zoom out",
            "reset zoom",
            "copy",
            "paste",
            "undo",
            "redo",
        ] {
            let plan = parser.parse(phrase, None, 100).expect("shortcut plan");
            let wingsuit_core::DesktopAction::KeyCombination { keys } = &plan.steps[0].action
            else {
                panic!("expected key combination for {phrase}");
            };
            assert!(
                resolve_key_combination(keys).is_ok(),
                "keymap failed for {phrase}: {keys:?}"
            );
        }
    }
}
