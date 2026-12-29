//! Persistence for opaque `xdg-desktop-portal` `ScreenCast` `restore_token` identifiers.
//!
//! Stores only the single-line opaque portal token in `$XDG_STATE_HOME/wingsuit/screencast_restore_token`
//! with `0o700` directory and `0o600` file permissions (zero user media), defending against
//! symlink attacks via `symlink_metadata`, `O_NOFOLLOW`, and atomic `create_new` + `rename`.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{ErrorKind, Read as _, Write as _};
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::fs::{Mode, OFlags};
use wingsuit_core::PortError;

const MAX_RESTORE_TOKEN_LEN: usize = 256;
const MAX_TOKEN_FILE_BYTES: u64 = 1024;
const APP_STATE_SUBDIR: &str = "wingsuit";
const RESTORE_TOKEN_FILE_NAME: &str = "screencast_restore_token";
const REMOTE_DESKTOP_RESTORE_TOKEN_FILE_NAME: &str = "remote_desktop_restore_token";

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolves the default `ScreenCast` restore-token file path:
/// `$XDG_STATE_HOME/wingsuit/screencast_restore_token`, falling back to
/// `$HOME/.local/state/wingsuit/screencast_restore_token`.
#[must_use]
pub fn default_restore_token_path() -> Option<PathBuf> {
    default_state_token_path(RESTORE_TOKEN_FILE_NAME)
}

/// Resolves the default `RemoteDesktop` restore-token file path:
/// `$XDG_STATE_HOME/wingsuit/remote_desktop_restore_token`, falling back to
/// `$HOME/.local/state/wingsuit/remote_desktop_restore_token`.
#[must_use]
pub fn default_remote_desktop_restore_token_path() -> Option<PathBuf> {
    default_state_token_path(REMOTE_DESKTOP_RESTORE_TOKEN_FILE_NAME)
}

fn default_state_token_path(file_name: &str) -> Option<PathBuf> {
    let xdg_state = env::var_os("XDG_STATE_HOME");
    let home = env::var_os("HOME");
    resolve_restore_token_path(xdg_state.as_deref(), home.as_deref(), file_name)
}

fn resolve_restore_token_path(
    xdg_state_home: Option<&OsStr>,
    home: Option<&OsStr>,
    file_name: &str,
) -> Option<PathBuf> {
    let base = xdg_state_home
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            home.filter(|value| !value.is_empty())
                .map(|value| PathBuf::from(value).join(".local").join("state"))
        })?;
    Some(base.join(APP_STATE_SUBDIR).join(file_name))
}

fn is_valid_restore_token(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= MAX_RESTORE_TOKEN_LEN
        && !token.chars().any(char::is_control)
}

/// Loads and validates a persisted `ScreenCast` restore token from `path`.
///
/// Refuses symlink parents/targets via `symlink_metadata` and `O_NOFOLLOW`, trims trailing `\n`
/// and `\r`, and returns `None` if the file is missing, unreadable, empty, multiline, contains
/// control characters, or exceeds 256 bytes.
#[must_use]
pub fn load_restore_token(path: &Path) -> Option<String> {
    if has_symlink_parent(path) {
        return None;
    }
    let lmeta = fs::symlink_metadata(path).ok()?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return None;
    }
    let contents = read_nofollow_bounded(path)?;
    let trimmed = contents.trim_end_matches(['\r', '\n']);
    is_valid_restore_token(trimmed).then(|| trimmed.to_owned())
}

fn has_symlink_parent(path: &Path) -> bool {
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return false;
    };
    fs::symlink_metadata(parent)
        .is_ok_and(|meta| meta.file_type().is_symlink() || !meta.file_type().is_dir())
}

fn read_nofollow_bounded(path: &Path) -> Option<String> {
    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let file = fs::File::from(fd);
    let fmeta = file.metadata().ok()?;
    if !fmeta.file_type().is_file() || fmeta.len() > MAX_TOKEN_FILE_BYTES {
        return None;
    }
    let mut contents = String::new();
    file.take(MAX_TOKEN_FILE_BYTES + 1)
        .read_to_string(&mut contents)
        .ok()?;
    Some(contents)
}

/// Validates and atomically persists an opaque `ScreenCast` restore token to `path` with `0o600` permissions.
///
/// Rejects symlinks on `path` and its parent directory before writing via a `0o600` `create_new`
/// temporary file + `rename`.
///
/// # Errors
///
/// Returns [`PortError`] if `token` is invalid (empty, `> 256` bytes, or contains control
/// characters/newlines), if `path` or its parent directory is a symlink, or if directory/file
/// creation fails.
pub fn save_restore_token(path: &Path, token: &str) -> Result<(), PortError> {
    if !is_valid_restore_token(token) {
        return Err(PortError::new(
            "restore_token",
            "invalid ScreenCast restore token format",
        ));
    }
    ensure_safe_parent_dir(path)?;
    ensure_target_not_symlink(path)?;
    write_token_file_atomic(path, token)
}

fn ensure_safe_parent_dir(path: &Path) -> Result<(), PortError> {
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    match fs::symlink_metadata(parent) {
        Ok(meta) => return validate_existing_parent_dir(&meta),
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(PortError::new(
                "restore_token",
                format!("inspect restore token directory failed: {err}"),
            ));
        }
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    builder.create(parent).map_err(|err| {
        PortError::new(
            "restore_token",
            format!("create restore token directory failed: {err}"),
        )
    })?;
    let created_meta = fs::symlink_metadata(parent).map_err(|err| {
        PortError::new(
            "restore_token",
            format!("verify restore token directory failed: {err}"),
        )
    })?;
    validate_existing_parent_dir(&created_meta)
}

fn validate_existing_parent_dir(meta: &fs::Metadata) -> Result<(), PortError> {
    if meta.file_type().is_symlink() {
        return Err(PortError::new(
            "restore_token",
            "restore token parent directory must not be a symlink",
        ));
    }
    if !meta.file_type().is_dir() {
        return Err(PortError::new(
            "restore_token",
            "restore token parent path is not a directory",
        ));
    }
    Ok(())
}

fn ensure_target_not_symlink(path: &Path) -> Result<(), PortError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(PortError::new(
            "restore_token",
            "restore token path must not be a symlink",
        )),
        Ok(meta) if !meta.file_type().is_file() => Err(PortError::new(
            "restore_token",
            "restore token path is not a regular file",
        )),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(PortError::new(
            "restore_token",
            format!("inspect restore token path failed: {err}"),
        )),
    }
}

fn temp_token_path(path: &Path) -> PathBuf {
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{RESTORE_TOKEN_FILE_NAME}.tmp.{}.{seq}",
        std::process::id()
    );
    match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "persists only opaque ScreenCast portal restore_token UUID atomically in XDG_STATE_HOME; zero user media"
)]
fn write_new_mode_0600(tmp_path: &Path, token: &str) -> Result<(), PortError> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(tmp_path)
        .map_err(|err| PortError::new("restore_token", format!("create temp token file: {err}")))?;
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|err| PortError::new("restore_token", format!("chmod temp token file: {err}")))?;
    file.write_all(token.as_bytes())
        .map_err(|err| PortError::new("restore_token", format!("write temp token file: {err}")))?;
    file.flush()
        .map_err(|err| PortError::new("restore_token", format!("flush temp token file: {err}")))?;
    file.sync_all()
        .map_err(|err| PortError::new("restore_token", format!("sync temp token file: {err}")))?;
    Ok(())
}

fn write_token_file_atomic(path: &Path, token: &str) -> Result<(), PortError> {
    let tmp_path = temp_token_path(path);
    if let Err(err) = write_new_mode_0600(&tmp_path, token) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(PortError::new(
            "restore_token",
            format!("rename token file: {err}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "wingsuit-restore-token-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn roundtrip_save_and_load_sets_0600_permissions() {
        let dir = TestDir::new("roundtrip");
        let token_path = dir
            .path
            .join("state")
            .join("wingsuit")
            .join("screencast_restore_token");
        let token = "00000000-0000-0000-0000-000000000001";

        save_restore_token(&token_path, token).expect("save valid token");
        let loaded = load_restore_token(&token_path);
        assert_eq!(loaded.as_deref(), Some(token));

        let file_mode = fs::metadata(&token_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);

        let updated = "11111111-2222-3333-4444-555555555555";
        save_restore_token(&token_path, updated).expect("overwrite existing token atomically");
        assert_eq!(load_restore_token(&token_path).as_deref(), Some(updated));
    }

    #[test]
    fn missing_file_returns_none() {
        let dir = TestDir::new("missing");
        let token_path = dir.path.join("does_not_exist");
        assert_eq!(load_restore_token(&token_path), None);
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test fixture writes synthetic invalid token bytes into temp dir"
    )]
    fn write_raw_fixture(path: &Path, raw: &str) {
        fs::write(path, raw).expect("write test fixture");
    }

    #[test]
    fn load_trims_trailing_newlines_and_rejects_invalid_tokens() {
        let dir = TestDir::new("invalid-load");
        let token_path = dir.path.join("token");

        write_raw_fixture(&token_path, "valid-token-123\r\n");
        assert_eq!(
            load_restore_token(&token_path).as_deref(),
            Some("valid-token-123")
        );

        let oversized = "x".repeat(MAX_RESTORE_TOKEN_LEN + 1);
        let invalid_cases = [
            "",
            "\n\r\n",
            "line1\nline2",
            "line1\rline2",
            "has\ttab",
            "has\x00nul",
            "has\x1besc",
            oversized.as_str(),
        ];

        for raw in invalid_cases {
            write_raw_fixture(&token_path, raw);
            assert_eq!(load_restore_token(&token_path), None, "raw={raw:?}");
        }
    }

    #[test]
    fn save_rejects_empty_multiline_control_and_oversized_tokens_without_leaking_token() {
        let dir = TestDir::new("invalid-save");
        let token_path = dir.path.join("token");
        let oversized = "a".repeat(MAX_RESTORE_TOKEN_LEN + 1);
        let secret_multiline = "super-secret-token-part1\nsuper-secret-token-part2";

        for bad in ["", "a\rb", "a\tb", "a\x00b", oversized.as_str()] {
            let err = save_restore_token(&token_path, bad).expect_err("must reject invalid token");
            assert_eq!(err.context, "restore_token");
        }

        let err = save_restore_token(&token_path, secret_multiline)
            .expect_err("must reject multiline token");
        assert!(!err.to_string().contains("super-secret-token"));
        assert!(!token_path.exists());
    }

    #[test]
    fn load_and_save_reject_symlink_target_and_symlink_parent() {
        let dir = TestDir::new("symlink");
        let victim = dir.path.join("victim");
        write_raw_fixture(&victim, "untouched-token");

        let symlink_file = dir.path.join("token_link");
        symlink(&victim, &symlink_file).expect("create symlink target");

        assert_eq!(load_restore_token(&symlink_file), None);

        let err =
            save_restore_token(&symlink_file, "new-token-value").expect_err("reject symlink file");
        assert_eq!(err.context, "restore_token");
        assert_eq!(
            fs::read_to_string(&victim).expect("read victim"),
            "untouched-token"
        );

        let real_subdir = dir.path.join("real_subdir");
        fs::create_dir_all(&real_subdir).expect("create real subdir");
        write_raw_fixture(&real_subdir.join("token"), "valid-token");

        let symlink_dir = dir.path.join("dir_link");
        symlink(&real_subdir, &symlink_dir).expect("create symlink dir");
        let through_symlink_dir = symlink_dir.join("token");

        assert_eq!(load_restore_token(&through_symlink_dir), None);
        let dir_err = save_restore_token(&through_symlink_dir, "new-token-value")
            .expect_err("reject symlink parent");
        assert_eq!(dir_err.context, "restore_token");
        assert_eq!(
            fs::read_to_string(real_subdir.join("token")).expect("read real subdir token"),
            "valid-token"
        );
    }

    #[test]
    fn resolves_xdg_state_home_with_home_fallback() {
        let xdg = resolve_restore_token_path(
            Some(OsStr::new("/custom/state")),
            Some(OsStr::new("/home/alice")),
            RESTORE_TOKEN_FILE_NAME,
        );
        assert_eq!(
            xdg,
            Some(PathBuf::from(
                "/custom/state/wingsuit/screencast_restore_token"
            ))
        );

        let fallback = resolve_restore_token_path(
            Some(OsStr::new("")),
            Some(OsStr::new("/home/alice")),
            RESTORE_TOKEN_FILE_NAME,
        );
        assert_eq!(
            fallback,
            Some(PathBuf::from(
                "/home/alice/.local/state/wingsuit/screencast_restore_token"
            ))
        );

        assert_eq!(
            resolve_restore_token_path(None, None, RESTORE_TOKEN_FILE_NAME),
            None
        );
    }

    #[test]
    fn resolves_remote_desktop_restore_token_path() {
        let xdg = resolve_restore_token_path(
            Some(OsStr::new("/custom/state")),
            Some(OsStr::new("/home/alice")),
            REMOTE_DESKTOP_RESTORE_TOKEN_FILE_NAME,
        );
        assert_eq!(
            xdg,
            Some(PathBuf::from(
                "/custom/state/wingsuit/remote_desktop_restore_token"
            ))
        );

        let fallback = resolve_restore_token_path(
            None,
            Some(OsStr::new("/home/alice")),
            REMOTE_DESKTOP_RESTORE_TOKEN_FILE_NAME,
        );
        assert_eq!(
            fallback,
            Some(PathBuf::from(
                "/home/alice/.local/state/wingsuit/remote_desktop_restore_token"
            ))
        );

        if let Some(resolved) = default_remote_desktop_restore_token_path() {
            assert!(resolved.ends_with("wingsuit/remote_desktop_restore_token"));
        }
    }
}
