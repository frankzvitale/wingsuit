//! Redacted API credential loader supporting environment variables and secret files (`sops-nix` / `secretspec`).

use std::env;
use std::fmt;
use std::fs;

use wingsuit_core::PortError;

/// Redacted API key wrapper that never prints its underlying value via [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct SecretKey(String);

impl SecretKey {
    /// Wraps a non-empty secret string after trimming surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the key is empty or whitespace-only.
    pub fn new(raw: impl Into<String>) -> Result<Self, PortError> {
        let trimmed = raw.into().trim().to_owned();
        if trimmed.is_empty() {
            return Err(PortError::new("secret", "API key must not be empty"));
        }
        Ok(Self(trimmed))
    }

    /// Loads a secret from `file_env_var` (e.g., `GEMINI_API_KEY_FILE` for `sops-nix`)
    /// or falls back to `env_var` (e.g., `GEMINI_API_KEY` from `secretspec run`).
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if neither source is configured, the file cannot be read,
    /// or the resulting key is empty.
    pub fn from_env_or_file(env_var: &str, file_env_var: &str) -> Result<Self, PortError> {
        if let Ok(path) = env::var(file_env_var)
            && !path.trim().is_empty()
        {
            let content = fs::read_to_string(&path).map_err(|err| {
                PortError::new(
                    "secret",
                    format!("failed to read {file_env_var} ({path}): {err}"),
                )
            })?;
            return Self::new(content);
        }

        let raw = env::var(env_var).map_err(|_| {
            PortError::new(
                "secret",
                format!(
                    "missing credentials: set {env_var} (e.g. via `secretspec run --profile live`) or {file_env_var}"
                ),
            )
        })?;
        Self::new(raw)
    }

    /// Exposes the raw credential strictly at the outbound HTTP header boundary.
    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretKey(\"[REDACTED]\")")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_never_leaks_secret_value() {
        let key = SecretKey::new("AIzaSySuperSecretToken12345").expect("valid key");
        let rendered = format!("{key:?}");
        assert_eq!(rendered, "SecretKey(\"[REDACTED]\")");
        assert!(!rendered.contains("SuperSecret"));
    }

    #[test]
    fn rejects_blank_key() {
        assert!(SecretKey::new("   \n\t ").is_err());
    }
}
