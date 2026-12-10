//! Per-task workspace cloning, path confinement, and `bubblewrap` (`bwrap`) process isolation.

use std::ffi::OsStr;
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use thiserror::Error;

static WORKSPACE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Default maximum stdout/stderr bytes captured per sandboxed command invocation.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 512 * 1024;

/// Default wall-clock timeout for sandboxed commands.
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);

/// Errors returned by workspace setup, path validation, or `bwrap` execution.
#[derive(Debug, Error)]
pub enum SandboxError {
    /// Requested relative path is empty, absolute, contains `..`, or escapes the task workspace.
    #[error("unsafe workspace path '{path}': {reason}")]
    UnsafePath {
        /// Original caller-supplied path.
        path: String,
        /// Explanation of why the path was rejected.
        reason: String,
    },

    /// Fixture template directory does not exist.
    #[error("fixture template '{fixture_id}' not found at {path}")]
    MissingFixture {
        /// Requested `fixture_id`.
        fixture_id: String,
        /// Expected directory path.
        path: PathBuf,
    },

    /// Requested workspace file or directory does not exist.
    #[error("workspace path not found: {0}")]
    NotFound(String),

    /// Required runtime binary (`bwrap`, `bash`, `zsh`, `python3`, `node`) is missing.
    #[error("missing host runtime binary '{binary}': {detail}")]
    MissingRuntime {
        /// Binary name or path.
        binary: String,
        /// Extra diagnostic context.
        detail: String,
    },

    /// Sandboxed command exceeded its configured wall-clock timeout.
    #[error("command timed out after {timeout_secs}s")]
    Timeout {
        /// Timeout threshold in seconds.
        timeout_secs: u64,
    },

    /// Underlying filesystem or process I/O error.
    #[error("sandbox I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Configuration for [`BwrapRunner`] and [`TaskWorkspace`].
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Path to the `bubblewrap` (`bwrap`) binary.
    pub bwrap_bin: PathBuf,
    /// Directory containing read-only custom CLI scripts (`notebox`, `vaultctl`, `deskctl`).
    pub custom_cli_dir: PathBuf,
    /// Wall-clock timeout applied to each `bwrap` process invocation.
    pub command_timeout: Duration,
    /// Maximum bytes retained per stream (`stdout` / `stderr`).
    pub max_output_bytes: usize,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            bwrap_bin: PathBuf::from("/usr/bin/bwrap"),
            custom_cli_dir: PathBuf::from("tools/custom_cli"),
            command_timeout: DEFAULT_COMMAND_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }
}

/// Captured result of running a command inside [`BwrapRunner`] or the controlled CLI suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// Process exit code (`-1` if terminated by signal without exit code).
    pub exit_code: i32,
    /// Captured standard output (UTF-8 lossy, bounded).
    pub stdout: String,
    /// Captured standard error (UTF-8 lossy, bounded).
    pub stderr: String,
    /// Whether either output stream was truncated to stay within bounds.
    pub truncated: bool,
}

/// Isolated temporary workspace cloned from an optional immutable read-only fixture template.
///
/// Automatically removes its temporary directory when dropped.
#[derive(Debug)]
pub struct TaskWorkspace {
    task_id: String,
    fixture_id: Option<String>,
    fixture_dir: Option<PathBuf>,
    root_dir: PathBuf,
    canonical_root: PathBuf,
}

impl TaskWorkspace {
    /// Creates an empty temporary workspace or clones `fixtures_root/<fixture_id>` into one.
    pub fn new(
        task_id: &str,
        fixture_id: Option<&str>,
        fixtures_root: &Path,
    ) -> Result<Self, SandboxError> {
        let base_tmp = std::env::temp_dir().join("asmb_workspaces");
        fs::create_dir_all(&base_tmp)?;

        let seq = WORKSPACE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let safe_task: String = task_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .take(40)
            .collect();
        let pid = std::process::id();
        let root_dir = base_tmp.join(format!("{safe_task}_{pid}_{ts}_{seq}"));
        fs::create_dir_all(&root_dir)?;
        let canonical_root = fs::canonicalize(&root_dir)?;

        let mut canonical_fixture = None;
        if let Some(fid) = fixture_id {
            let src = fixtures_root.join(fid);
            if !src.is_dir() {
                let _ = fs::remove_dir_all(&root_dir);
                return Err(SandboxError::MissingFixture {
                    fixture_id: fid.to_string(),
                    path: src,
                });
            }
            let src_canon = fs::canonicalize(&src)?;
            copy_dir_recursive(&src_canon, &canonical_root)?;
            canonical_fixture = Some(src_canon);
        }

        Ok(Self {
            task_id: task_id.to_string(),
            fixture_id: fixture_id.map(str::to_string),
            fixture_dir: canonical_fixture,
            root_dir,
            canonical_root,
        })
    }

    /// Returns the task ID associated with this workspace.
    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    /// Returns the `fixture_id` cloned into this workspace, if any.
    pub fn fixture_id(&self) -> Option<&str> {
        self.fixture_id.as_deref()
    }

    /// Returns the canonical root path of the cloned isolated task workspace.
    pub fn root(&self) -> &Path {
        &self.canonical_root
    }

    /// Returns the canonical path of the immutable source fixture directory, if any.
    pub fn fixture_dir(&self) -> Option<&Path> {
        self.fixture_dir.as_deref()
    }

    /// Resolves a workspace-relative path safely, preventing traversal and symlink escapes.
    ///
    /// When `must_exist` is `true`, returns [`SandboxError::NotFound`] if the path is absent.
    pub fn resolve_workspace_path(
        &self,
        raw_path: &str,
        must_exist: bool,
    ) -> Result<PathBuf, SandboxError> {
        let rel = parse_safe_relative_path(raw_path)?;
        let candidate = if rel.as_os_str().is_empty() {
            self.canonical_root.clone()
        } else {
            self.canonical_root.join(&rel)
        };

        ensure_no_symlink_escape(&self.canonical_root, &rel)?;

        if must_exist && !candidate.exists() {
            return Err(SandboxError::NotFound(raw_path.to_string()));
        }

        if candidate.exists() {
            let resolved = fs::canonicalize(&candidate)?;
            if !resolved.starts_with(&self.canonical_root) {
                return Err(SandboxError::UnsafePath {
                    path: raw_path.to_string(),
                    reason: "resolved path escapes workspace root".to_string(),
                });
            }
            return Ok(resolved);
        }

        Ok(candidate)
    }

    /// Resolves a workspace-relative path against the immutable source fixture directory.
    pub fn resolve_fixture_path(&self, raw_path: &str) -> Result<PathBuf, SandboxError> {
        let Some(fixture_root) = &self.fixture_dir else {
            return Err(SandboxError::NotFound(format!(
                "no fixture attached to task '{}'",
                self.task_id
            )));
        };
        let rel = parse_safe_relative_path(raw_path)?;
        let candidate = fixture_root.join(&rel);
        if !candidate.exists() {
            return Err(SandboxError::NotFound(raw_path.to_string()));
        }
        let resolved = fs::canonicalize(&candidate)?;
        if !resolved.starts_with(fixture_root) {
            return Err(SandboxError::UnsafePath {
                path: raw_path.to_string(),
                reason: "fixture path escapes fixture root".to_string(),
            });
        }
        Ok(resolved)
    }
}

impl Drop for TaskWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root_dir);
    }
}

/// Validates that `raw_path` is a clean workspace-relative path (allowing `"."` for root).
pub fn parse_safe_relative_path(raw_path: &str) -> Result<PathBuf, SandboxError> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(SandboxError::UnsafePath {
            path: raw_path.to_string(),
            reason: "path must not be empty".to_string(),
        });
    }
    if trimmed.contains('\0') {
        return Err(SandboxError::UnsafePath {
            path: raw_path.to_string(),
            reason: "path contains NUL byte".to_string(),
        });
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') || trimmed.starts_with("~/") {
        return Err(SandboxError::UnsafePath {
            path: raw_path.to_string(),
            reason: "absolute or home-relative paths are forbidden; use a workspace-relative path such as 'notes/file.txt' instead of '/workspace/notes/file.txt'".to_string(),
        });
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(SandboxError::UnsafePath {
            path: raw_path.to_string(),
            reason: "drive-letter paths are forbidden".to_string(),
        });
    }
    if trimmed.contains('\\') {
        return Err(SandboxError::UnsafePath {
            path: raw_path.to_string(),
            reason: "backslashes are not permitted in workspace paths".to_string(),
        });
    }

    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SandboxError::UnsafePath {
                    path: raw_path.to_string(),
                    reason: "parent traversal ('..') or root components are forbidden".to_string(),
                });
            }
        }
    }
    Ok(clean)
}

fn ensure_no_symlink_escape(canonical_root: &Path, rel: &Path) -> Result<(), SandboxError> {
    let mut cursor = canonical_root.to_path_buf();
    for comp in rel.components() {
        cursor.push(comp);
        if let Ok(meta) = fs::symlink_metadata(&cursor) {
            if meta.file_type().is_symlink() {
                let target = fs::canonicalize(&cursor)?;
                if !target.starts_with(canonical_root) {
                    return Err(SandboxError::UnsafePath {
                        path: rel.display().to_string(),
                        reason: "symlink target escapes workspace".to_string(),
                    });
                }
            }
        } else {
            break;
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> io::Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_dir() {
            fs::create_dir_all(&dst_path)?;
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// Runs commands inside a `bubblewrap` (`bwrap`) sandbox bound strictly to a [`TaskWorkspace`].
#[derive(Debug, Clone)]
pub struct BwrapRunner {
    config: SandboxConfig,
}

impl BwrapRunner {
    /// Creates a new `BwrapRunner` with the given [`SandboxConfig`].
    pub fn new(config: SandboxConfig) -> Self {
        Self { config }
    }

    /// Returns the underlying [`SandboxConfig`].
    pub fn config(&self) -> &SandboxConfig {
        &self.config
    }

    /// Executes `program` with `args` inside `bwrap` mounted at `/workspace` (optionally in `cwd`).
    ///
    /// Extra read-only host directories (`extra_ro_binds`) can be passed for non-`/usr` toolchains
    /// such as `fnm`-managed Node.js installations.
    pub fn run(
        &self,
        workspace: &TaskWorkspace,
        cwd: Option<&str>,
        program: &str,
        args: &[&str],
        extra_ro_binds: &[PathBuf],
        extra_env: &[(&str, &str)],
    ) -> Result<CommandOutput, SandboxError> {
        if !self.config.bwrap_bin.is_file() {
            return Err(SandboxError::MissingRuntime {
                binary: self.config.bwrap_bin.display().to_string(),
                detail: "bubblewrap (bwrap) binary not found".to_string(),
            });
        }

        let rel_cwd = match cwd {
            Some(c) => parse_safe_relative_path(c)?,
            None => PathBuf::new(),
        };
        let host_cwd = if rel_cwd.as_os_str().is_empty() {
            workspace.root().to_path_buf()
        } else {
            let p = workspace.resolve_workspace_path(&rel_cwd.to_string_lossy(), true)?;
            if !p.is_dir() {
                return Err(SandboxError::NotFound(format!(
                    "working directory '{}' is not a directory",
                    rel_cwd.display()
                )));
            }
            p
        };
        let _ = host_cwd;

        let container_cwd = if rel_cwd.as_os_str().is_empty() {
            PathBuf::from("/workspace")
        } else {
            Path::new("/workspace").join(&rel_cwd)
        };

        let mut cmd = Command::new(&self.config.bwrap_bin);
        cmd.arg("--unshare-net")
            .arg("--unshare-pid")
            .arg("--die-with-parent")
            .arg("--new-session")
            .arg("--proc")
            .arg("/proc")
            .arg("--dev")
            .arg("/dev")
            .arg("--tmpfs")
            .arg("/tmp")
            .arg("--tmpfs")
            .arg("/home");

        if Path::new("/usr").is_dir() {
            cmd.arg("--ro-bind").arg("/usr").arg("/usr");
        }
        if Path::new("/etc").is_dir() {
            cmd.arg("--ro-bind").arg("/etc").arg("/etc");
        }
        for root_entry in ["/bin", "/lib", "/lib64", "/sbin"] {
            append_root_mount_arg(&mut cmd, Path::new(root_entry))?;
        }

        let custom_cli = resolve_existing_dir(&self.config.custom_cli_dir);
        if let Some(cli_dir) = &custom_cli {
            cmd.arg("--ro-bind").arg(cli_dir).arg("/opt/asmb-bin");
        }

        for ro_dir in extra_ro_binds {
            if ro_dir.exists() {
                cmd.arg("--ro-bind").arg(ro_dir).arg(ro_dir);
            }
        }

        cmd.arg("--bind")
            .arg(workspace.root())
            .arg("/workspace")
            .arg("--chdir")
            .arg(&container_cwd);

        cmd.env_clear();
        let mut path_env = String::from("/opt/asmb-bin:/usr/local/bin:/usr/bin:/bin");
        for ro_dir in extra_ro_binds {
            if ro_dir.is_dir() {
                path_env = format!("{}:{path_env}", ro_dir.display());
            } else if let Some(parent) = ro_dir.parent() {
                path_env = format!("{}:{path_env}", parent.display());
            }
        }
        cmd.env("PATH", path_env)
            .env("HOME", "/workspace")
            .env("LANG", "C.UTF-8")
            .env("LC_ALL", "C.UTF-8")
            .env("TERM", "xterm-256color")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("UV_OFFLINE", "1");

        for (k, v) in extra_env {
            cmd.env(k, v);
        }

        cmd.arg("--").arg(program).args(args);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        execute_with_timeout(
            cmd,
            self.config.command_timeout,
            self.config.max_output_bytes,
        )
    }
}

fn append_root_mount_arg(cmd: &mut Command, path: &Path) -> io::Result<()> {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return Ok(());
    };
    if meta.file_type().is_symlink() {
        let target = fs::read_link(path)?;
        cmd.arg("--symlink").arg(target).arg(path);
    } else if meta.is_dir() {
        cmd.arg("--ro-bind").arg(path).arg(path);
    }
    Ok(())
}

fn resolve_existing_dir(path: &Path) -> Option<PathBuf> {
    if path.is_dir() {
        return fs::canonicalize(path).ok();
    }
    let manifest_rel = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    if manifest_rel.is_dir() {
        return fs::canonicalize(manifest_rel).ok();
    }
    None
}

/// Runs a prepared [`Command`] with a wall-clock timeout and bounded `stdout`/`stderr` capture.
pub fn execute_with_timeout(
    mut cmd: Command,
    timeout: Duration,
    max_output_bytes: usize,
) -> Result<CommandOutput, SandboxError> {
    let mut child = cmd.spawn()?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let out_handle = thread::spawn(move || read_bounded(stdout_pipe, max_output_bytes));
    let err_handle = thread::spawn(move || read_bounded(stderr_pipe, max_output_bytes));

    let start = Instant::now();
    let status: ExitStatus = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let _ = out_handle.join();
            let _ = err_handle.join();
            return Err(SandboxError::Timeout {
                timeout_secs: timeout.as_secs().max(1),
            });
        }
        thread::sleep(Duration::from_millis(3));
    };

    let (stdout_bytes, out_trunc) = out_handle.join().unwrap_or_default();
    let (stderr_bytes, err_trunc) = err_handle.join().unwrap_or_default();

    Ok(CommandOutput {
        exit_code: status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        truncated: out_trunc || err_trunc,
    })
}

fn read_bounded<R: Read>(stream: Option<R>, limit: usize) -> (Vec<u8>, bool) {
    let Some(mut reader) = stream else {
        return (Vec::new(), false);
    };
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() < limit {
                    let take = (limit - buf.len()).min(n);
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Err(_) => break,
        }
    }
    (buf, truncated)
}

/// Checks whether a host binary name resolves on `$PATH` or exists at an absolute path.
pub fn find_executable(name_or_path: &str) -> Option<PathBuf> {
    let candidate = Path::new(name_or_path);
    if candidate.is_absolute() {
        return candidate.is_file().then(|| candidate.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(OsStr::new(name_or_path));
        if full.is_file() {
            return Some(full);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_fixtures_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
    }

    #[test]
    fn clones_fixture_and_cleans_up_on_drop() {
        let root_copy: PathBuf;
        {
            let ws =
                TaskWorkspace::new("test_clone", Some("ig_notes_project"), &repo_fixtures_dir())
                    .expect("create workspace");
            root_copy = ws.root().to_path_buf();
            assert!(root_copy.join("notes/pta_meeting.md").is_file());
            // Mutate cloned file and ensure immutable fixture stays untouched
            let p = ws
                .resolve_workspace_path("notes/pta_meeting.md", true)
                .expect("resolve");
            fs::write(&p, "mutated").expect("mutate cloned copy");
            let orig = fs::read_to_string(
                repo_fixtures_dir().join("ig_notes_project/notes/pta_meeting.md"),
            )
            .expect("read original");
            assert!(orig.contains("PTA Spring Fair"));
        }
        assert!(!root_copy.exists());
    }

    #[test]
    fn rejects_path_traversal_and_symlink_escape() {
        let ws = TaskWorkspace::new("test_escape", None, &repo_fixtures_dir()).expect("workspace");
        assert!(matches!(
            ws.resolve_workspace_path("../etc/passwd", false),
            Err(SandboxError::UnsafePath { .. })
        ));
        assert!(matches!(
            ws.resolve_workspace_path("/etc/passwd", false),
            Err(SandboxError::UnsafePath { .. })
        ));
        assert!(matches!(
            ws.resolve_workspace_path("C:\\Windows\\win.ini", false),
            Err(SandboxError::UnsafePath { .. })
        ));

        #[cfg(unix)]
        {
            let link_path = ws.root().join("escape_link");
            std::os::unix::fs::symlink("/etc", &link_path).expect("create symlink");
            assert!(matches!(
                ws.resolve_workspace_path("escape_link/passwd", false),
                Err(SandboxError::UnsafePath { .. })
            ));
        }
    }

    #[test]
    fn bwrap_isolates_network_and_host_filesystem() {
        let ws = TaskWorkspace::new("test_bwrap", Some("ig_notes_project"), &repo_fixtures_dir())
            .expect("workspace");
        let runner = BwrapRunner::new(SandboxConfig::default());
        let out = runner
            .run(
                &ws,
                None,
                "/usr/bin/bash",
                &[
                    "-c",
                    "pwd && ls notes && touch /workspace/created_in_bwrap.txt && (touch /usr/should_fail 2>/dev/null && echo RO_FAIL || echo RO_OK)",
                ],
                &[],
                &[],
            )
            .expect("run bwrap bash");
        assert_eq!(out.exit_code, 0, "stderr: {}", out.stderr);
        assert!(out.stdout.contains("/workspace"));
        assert!(out.stdout.contains("pta_meeting.md"));
        assert!(out.stdout.contains("RO_OK"));
        assert!(ws.root().join("created_in_bwrap.txt").is_file());
    }
}
