//! Pure JSON wire parser translating Gemini Computer Use and annotation tool calls into `wingsuit-core` types.

use serde::Deserialize;
use serde_json::Value;
use wingsuit_core::{
    Annotation, DesktopAction, MouseButton, PortError, ProposedStep, ProviderSafetyHint,
    ScrollDelta, TurnResponse, ViewportPoint, ViewportRect,
};

#[derive(Debug, Deserialize)]
struct GenerateContentResponse {
    #[serde(default)]
    candidates: Vec<Candidate>,
}

#[derive(Debug, Deserialize)]
struct Candidate {
    content: Option<CandidateContent>,
}

#[derive(Debug, Deserialize)]
struct CandidateContent {
    #[serde(default)]
    parts: Vec<ResponsePart>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ResponsePart {
    text: Option<String>,
    function_call: Option<FunctionCall>,
}

#[derive(Debug, Deserialize)]
struct FunctionCall {
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Value,
}

/// Parses a raw Gemini `generateContent` JSON response into a structured [`TurnResponse`].
///
/// # Errors
///
/// Returns [`PortError`] if the JSON payload is malformed or contains out-of-range coordinates.
pub fn parse_gemini_response(raw_json: &str) -> Result<TurnResponse, PortError> {
    let parsed: GenerateContentResponse = serde_json::from_str(raw_json)
        .map_err(|err| PortError::new("gemini", format!("invalid response JSON: {err}")))?;

    let mut response = TurnResponse::default();
    let mut text_fragments = Vec::new();

    for candidate in parsed.candidates {
        let Some(content) = candidate.content else {
            continue;
        };
        for part in content.parts {
            if let Some(text) = part.text
                && !text.trim().is_empty()
            {
                text_fragments.push(text.trim().to_owned());
            }
            if let Some(call) = part.function_call {
                dispatch_function_call(&call, &mut response)?;
            }
        }
    }

    if !text_fragments.is_empty() {
        response.message = Some(text_fragments.join(" "));
    }

    Ok(response)
}

fn dispatch_function_call(call: &FunctionCall, out: &mut TurnResponse) -> Result<(), PortError> {
    if call.name == "annotate_screen" {
        out.annotations.push(parse_annotation(&call.args)?);
        return Ok(());
    }

    let safety = parse_safety_hint(&call.args);
    let intent = string_arg(&call.args, "intent").unwrap_or_else(|| call.name.replace('_', " "));
    let actions = parse_actions(&call.name, &call.args)?;

    for action in actions {
        out.steps.push(ProposedStep {
            call_id: call.id.clone(),
            tool_name: Some(call.name.clone()),
            action,
            intent: intent.clone(),
            provider_safety: safety.clone(),
        });
    }
    Ok(())
}

fn parse_safety_hint(args: &Value) -> ProviderSafetyHint {
    let Some(decision_obj) = args.get("safety_decision") else {
        return ProviderSafetyHint::Regular;
    };
    let decision = decision_obj
        .get("decision")
        .and_then(Value::as_str)
        .unwrap_or("regular");
    let explanation = decision_obj
        .get("explanation")
        .and_then(Value::as_str)
        .unwrap_or("Action flagged by provider safety layer")
        .to_owned();

    match decision {
        "require_confirmation" => ProviderSafetyHint::RequireConfirmation { explanation },
        "blocked" | "block" => ProviderSafetyHint::Blocked { explanation },
        _ => ProviderSafetyHint::Regular,
    }
}

fn parse_actions(name: &str, args: &Value) -> Result<Vec<DesktopAction>, PortError> {
    match name {
        "click_at" | "click" | "left_click" => Ok(vec![DesktopAction::Click {
            at: point_from_args(args, "x", "y")?,
            button: parse_button(args),
        }]),
        "right_click" => Ok(vec![DesktopAction::Click {
            at: point_from_args(args, "x", "y")?,
            button: MouseButton::Right,
        }]),
        "middle_click" => Ok(vec![DesktopAction::Click {
            at: point_from_args(args, "x", "y")?,
            button: MouseButton::Middle,
        }]),
        "double_click_at" | "double_click" => Ok(vec![DesktopAction::DoubleClick {
            at: point_from_args(args, "x", "y")?,
            button: parse_button(args),
        }]),
        "hover_at" | "mouse_move" | "move" | "move_mouse" => Ok(vec![DesktopAction::Move {
            to: point_from_args(args, "x", "y")?,
        }]),
        "drag_and_drop" | "left_click_drag" | "drag" => Ok(vec![DesktopAction::Drag {
            from: point_from_args(args, "x", "y")?,
            to: point_from_args(args, "destination_x", "destination_y")?,
            button: parse_button(args),
        }]),
        "scroll_at" | "scroll_document" | "scroll" => Ok(vec![parse_scroll(args)?]),
        "type_text_at" | "type_text" | "type" => parse_type_text(args),
        "key_combination" | "key" | "press_key" | "hotkey" => {
            Ok(vec![parse_key_combination(args)?])
        }
        "wait_5_seconds" => Ok(vec![DesktopAction::Wait { millis: 5_000 }]),
        "wait" => Ok(vec![DesktopAction::Wait {
            millis: u32_arg(args, "millis").unwrap_or(1_000),
        }]),
        other => Err(PortError::new(
            "gemini",
            format!("unsupported computer_use action: {other}"),
        )),
    }
}

fn parse_type_text(args: &Value) -> Result<Vec<DesktopAction>, PortError> {
    let text = string_arg(args, "text")
        .ok_or_else(|| PortError::new("gemini", "type_text_at missing text"))?;
    let press_enter = args
        .get("press_enter")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut actions = Vec::new();
    if args.get("x").is_some() && args.get("y").is_some() {
        actions.push(DesktopAction::Click {
            at: point_from_args(args, "x", "y")?,
            button: MouseButton::Left,
        });
    }
    actions.push(DesktopAction::TypeText { text, press_enter });
    Ok(actions)
}

fn parse_scroll(args: &Value) -> Result<DesktopAction, PortError> {
    let at = if args.get("x").is_some() && args.get("y").is_some() {
        point_from_args(args, "x", "y")?
    } else {
        ViewportPoint::new(500, 500).map_err(|err| PortError::new("gemini", err.to_string()))?
    };
    let mag = i32::try_from(u32_arg(args, "magnitude").unwrap_or(3)).unwrap_or(3);
    let direction = string_arg(args, "direction").unwrap_or_else(|| "down".into());
    let delta = match direction.as_str() {
        "up" => ScrollDelta { dx: 0, dy: -mag },
        "left" => ScrollDelta { dx: -mag, dy: 0 },
        "right" => ScrollDelta { dx: mag, dy: 0 },
        _ => ScrollDelta { dx: 0, dy: mag },
    };
    Ok(DesktopAction::Scroll { at, delta })
}

fn parse_key_combination(args: &Value) -> Result<DesktopAction, PortError> {
    let raw = string_arg(args, "keys")
        .or_else(|| string_arg(args, "key"))
        .ok_or_else(|| PortError::new("gemini", "key_combination missing keys"))?;
    let keys: Vec<String> = raw
        .split('+')
        .map(|part| part.trim().to_owned())
        .filter(|part| !part.is_empty())
        .collect();
    if keys.is_empty() {
        return Err(PortError::new("gemini", "key_combination keys was empty"));
    }
    Ok(DesktopAction::KeyCombination { keys })
}

fn parse_annotation(args: &Value) -> Result<Annotation, PortError> {
    let kind = string_arg(args, "kind")
        .ok_or_else(|| PortError::new("gemini", "annotate_screen missing kind"))?;
    match kind.as_str() {
        "highlight_box" => Ok(Annotation::HighlightBox {
            region: ViewportRect::new(
                u16_arg(args, "left")?,
                u16_arg(args, "top")?,
                u16_arg(args, "right")?,
                u16_arg(args, "bottom")?,
            )
            .map_err(|err| PortError::new("gemini", err.to_string()))?,
            label: string_arg(args, "label"),
        }),
        "pointer_callout" => Ok(Annotation::PointerCallout {
            at: point_from_args(args, "x", "y")?,
            label: string_arg(args, "label").unwrap_or_default(),
        }),
        "text_banner" => Ok(Annotation::TextBanner {
            text: string_arg(args, "text").unwrap_or_default(),
        }),
        "question_prompt" => {
            let anchor = if args.get("x").is_some() && args.get("y").is_some() {
                Some(point_from_args(args, "x", "y")?)
            } else {
                None
            };
            Ok(Annotation::QuestionPrompt {
                anchor,
                question: string_arg(args, "question")
                    .or_else(|| string_arg(args, "text"))
                    .unwrap_or_default(),
            })
        }
        other => Err(PortError::new(
            "gemini",
            format!("unsupported annotation kind: {other}"),
        )),
    }
}

fn parse_button(args: &Value) -> MouseButton {
    match string_arg(args, "button").as_deref() {
        Some("right") => MouseButton::Right,
        Some("middle") => MouseButton::Middle,
        _ => MouseButton::Left,
    }
}

fn point_from_args(args: &Value, x_key: &str, y_key: &str) -> Result<ViewportPoint, PortError> {
    let x = u16_arg(args, x_key)?;
    let y = u16_arg(args, y_key)?;
    ViewportPoint::new(x, y).map_err(|err| PortError::new("gemini", err.to_string()))
}

fn u16_arg(args: &Value, key: &str) -> Result<u16, PortError> {
    let raw = args
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| PortError::new("gemini", format!("missing integer field `{key}`")))?;
    u16::try_from(raw)
        .map_err(|_| PortError::new("gemini", format!("field `{key}` out of u16 range")))
}

fn u32_arg(args: &Value, key: &str) -> Option<u32> {
    args.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

fn string_arg(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(ToOwned::to_owned)
}
