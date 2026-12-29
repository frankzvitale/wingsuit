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
/// Linux `evdev` keycode for Left Ctrl (`KEY_LEFTCTRL`).
pub const KEY_LEFTCTRL: u32 = 29;
/// Linux `evdev` keycode for Left Shift (`KEY_LEFTSHIFT`).
pub const KEY_LEFTSHIFT: u32 = 42;
/// Linux `evdev` keycode for Left Alt (`KEY_LEFTALT`).
pub const KEY_LEFTALT: u32 = 56;
/// Linux `evdev` keycode for Left Meta/Super (`KEY_LEFTMETA`).
pub const KEY_LEFTMETA: u32 = 125;

const XKB_KEYCODE_OFFSET: u32 = 8;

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

/// Converts an XKB modifier bitmask (`MOD_SHIFT`, `MOD_CTRL`, `MOD_ALT`, `MOD_SUPER`)
/// into ordered Linux `evdev` modifier keycodes.
pub fn modifier_mask_to_evdev_codes(modifiers: u32) -> Vec<u32> {
    const MODIFIER_EVDEV: [(u32, u32); 4] = [
        (MOD_SHIFT, KEY_LEFTSHIFT),
        (MOD_CTRL, KEY_LEFTCTRL),
        (MOD_ALT, KEY_LEFTALT),
        (MOD_SUPER, KEY_LEFTMETA),
    ];
    MODIFIER_EVDEV
        .iter()
        .filter_map(|&(mask, code)| (modifiers & mask != 0).then_some(code))
        .collect()
}

/// Looks up `ch` in an XKB [`xkb::Keymap`] across shift levels `0..=1`, returning
/// `(evdev_keycode, needs_shift)`.
///
/// Guards against `KEY_NoSymbol` and subtracts the XKB `+8` keycode offset safely so
/// XKB keycodes `< 8` or `8` (`KEY_RESERVED`) are never emitted.
pub fn xkb_keymap_char_to_keystroke(keymap: &xkb::Keymap, ch: char) -> Option<(u32, bool)> {
    let target = xkb::utf32_to_keysym(u32::from(ch));
    if target.raw() == xkb::keysyms::KEY_NoSymbol {
        return None;
    }
    let min_raw = keymap.min_keycode().raw();
    let max_raw = keymap.max_keycode().raw();
    (0..=1).find_map(|level| {
        find_evdev_in_level(keymap, min_raw, max_raw, level, target)
            .map(|evdev| (evdev, level == 1))
    })
}

fn find_evdev_in_level(
    keymap: &xkb::Keymap,
    min_raw: u32,
    max_raw: u32,
    level: xkb::LevelIndex,
    target: xkb::Keysym,
) -> Option<u32> {
    (min_raw..=max_raw).find_map(|raw| xkb_keycode_matches_at_level(keymap, raw, level, target))
}

fn xkb_keycode_matches_at_level(
    keymap: &xkb::Keymap,
    raw_keycode: u32,
    level: xkb::LevelIndex,
    target: xkb::Keysym,
) -> Option<u32> {
    let evdev = raw_keycode.checked_sub(XKB_KEYCODE_OFFSET)?;
    if evdev == 0 {
        return None;
    }
    let keycode = xkb::Keycode::new(raw_keycode);
    if keymap.num_layouts_for_key(keycode) == 0 || keymap.num_levels_for_key(keycode, 0) <= level {
        return None;
    }
    let syms = keymap.key_get_syms_by_level(keycode, 0, level);
    syms.contains(&target).then_some(evdev)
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

    #[test]
    fn maps_modifier_mask_to_evdev_codes() {
        assert_eq!(modifier_mask_to_evdev_codes(0), Vec::<u32>::new());
        assert_eq!(modifier_mask_to_evdev_codes(MOD_SHIFT), vec![42]);
        assert_eq!(modifier_mask_to_evdev_codes(MOD_CTRL), vec![29]);
        assert_eq!(modifier_mask_to_evdev_codes(MOD_ALT), vec![56]);
        assert_eq!(modifier_mask_to_evdev_codes(MOD_SUPER), vec![125]);
        assert_eq!(
            modifier_mask_to_evdev_codes(MOD_SHIFT | MOD_CTRL | MOD_ALT | MOD_SUPER),
            vec![42, 29, 56, 125]
        );
    }

    fn compile_test_us_keymap() -> xkb::Keymap {
        let raw_keymap = compile_us_xkb_keymap().expect("us keymap");
        let text = std::str::from_utf8(&raw_keymap)
            .expect("utf8 keymap")
            .trim_end_matches('\0');
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        xkb::Keymap::new_from_string(
            &context,
            text.to_owned(),
            xkb::KEYMAP_FORMAT_TEXT_V1,
            xkb::KEYMAP_COMPILE_NO_FLAGS,
        )
        .expect("parse US keymap")
    }

    #[test]
    fn xkb_keymap_char_lookup_maps_us_characters() {
        let keymap = compile_test_us_keymap();
        assert_eq!(
            xkb_keymap_char_to_keystroke(&keymap, 'a'),
            Some((30, false))
        );
        assert_eq!(xkb_keymap_char_to_keystroke(&keymap, 'A'), Some((30, true)));
        assert_eq!(xkb_keymap_char_to_keystroke(&keymap, ':'), Some((39, true)));
        assert_eq!(
            xkb_keymap_char_to_keystroke(&keymap, ' '),
            Some((57, false))
        );
    }

    #[test]
    fn xkb_keymap_char_lookup_guards_unmapped_and_reserved_keycodes() {
        let keymap = compile_test_us_keymap();

        // Non-ASCII / unmapped characters in US layout return None.
        assert_eq!(xkb_keymap_char_to_keystroke(&keymap, 'é'), None);
        assert_eq!(xkb_keymap_char_to_keystroke(&keymap, '🚀'), None);

        // NUL (where utf32_to_keysym yields KEY_NoSymbol) returns None.
        assert_eq!(
            xkb::utf32_to_keysym(u32::from('\0')).raw(),
            xkb::keysyms::KEY_NoSymbol
        );
        assert_eq!(xkb_keymap_char_to_keystroke(&keymap, '\0'), None);

        // Verify XKB keycode < 8 or == 8 guard against KEY_RESERVED (0).
        let keysym_a = xkb::utf32_to_keysym(u32::from('a'));
        assert_eq!(xkb_keycode_matches_at_level(&keymap, 7, 0, keysym_a), None);
        assert_eq!(xkb_keycode_matches_at_level(&keymap, 8, 0, keysym_a), None);
    }
}
