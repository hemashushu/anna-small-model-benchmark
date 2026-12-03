//! Unified 10-tool sandboxed runtime sharing one [`TaskWorkspace`] and [`MockHttpServer`].

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use walkdir::WalkDir;

use crate::browser::{BrowserActionRequest, BrowserConfig, BrowserError, BrowserSession};
use crate::cli_suite::{CliError, CliExecutor, ShellKind};
use crate::mock_http::{MockHttpError, MockHttpServer};
use crate::sandbox::{
    BwrapRunner, CommandOutput, SandboxConfig, SandboxError, TaskWorkspace, find_executable,
};

/// Errors returned by [`ToolRuntime::execute_tool`].
#[derive(Debug, Error)]
pub enum ToolError {
    /// Requested tool name is unknown or not permitted for the current task.
    #[error("tool '{0}' is not allowed or unknown")]
    NotAllowed(String),

    /// Tool arguments JSON failed schema or semantic validation.
    #[error("invalid arguments for tool '{tool}': {detail}")]
    InvalidArgs {
        /// Tool name.
        tool: String,
        /// Validation error description.
        detail: String,
    },

    /// Workspace or `bwrap` execution error.
    #[error(transparent)]
    Sandbox(#[from] SandboxError),

    /// Controlled CLI error.
    #[error(transparent)]
    Cli(#[from] CliError),

    /// Mock HTTP request error.
    #[error(transparent)]
    MockHttp(#[from] MockHttpError),

    /// Playwright browser automation error.
    #[error(transparent)]
    Browser(#[from] BrowserError),

    /// Filesystem I/O error inside workspace.
    #[error("tool I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Recorded invocation of a canonical tool during a benchmark task.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallRecord {
    /// Canonical tool name (e.g., `"read_file"`, `"run_cli"`).
    pub tool_name: String,
    /// Serialized JSON arguments passed to the tool.
    pub arguments_json: String,
    /// Whether the tool call succeeded.
    pub ok: bool,
    /// Output or error text returned to the caller.
    pub output: String,
    /// Zero-based scripted user turn index when this tool call occurred (`0` for initial prompt).
    #[serde(default)]
    pub scripted_user_turn: usize,
}

/// Result returned from a single tool execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolExecutionResult {
    /// Whether the tool call completed cleanly without error.
    pub ok: bool,
    /// Formatted textual result returned to the model.
    pub output: String,
}

/// Unified sandboxed runtime implementing all 10 canonical benchmark tools for one task.
pub struct ToolRuntime {
    workspace: TaskWorkspace,
    mock_server: Arc<MockHttpServer>,
    bwrap: BwrapRunner,
    cli: CliExecutor,
    browser: BrowserSession,
    allowed_tools: Option<HashSet<String>>,
    call_history: Vec<ToolCallRecord>,
    current_scripted_turn: usize,
}

impl std::fmt::Debug for ToolRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolRuntime")
            .field("task_id", &self.workspace.task_id())
            .field("workspace_root", &self.workspace.root())
            .field("calls", &self.call_history.len())
            .finish()
    }
}

impl ToolRuntime {
    /// Constructs a new [`ToolRuntime`] bound to `workspace` and `mock_server`.
    pub fn new(
        workspace: TaskWorkspace,
        mock_server: Arc<MockHttpServer>,
        sandbox_config: SandboxConfig,
        browser_config: BrowserConfig,
        allowed_tools: Option<Vec<String>>,
    ) -> Self {
        let bwrap = BwrapRunner::new(sandbox_config);
        let cli = CliExecutor::new(bwrap.clone());
        let browser = BrowserSession::new(
            workspace.root().to_path_buf(),
            mock_server.base_url(),
            browser_config,
        );
        let allow_set = allowed_tools.map(|list| list.into_iter().collect());

        Self {
            workspace,
            mock_server,
            bwrap,
            cli,
            browser,
            allowed_tools: allow_set,
            call_history: Vec::new(),
            current_scripted_turn: 0,
        }
    }

    /// Updates the current scripted user turn index attached to subsequent tool calls.
    pub fn set_current_scripted_turn(&mut self, turn: usize) {
        self.current_scripted_turn = turn;
    }

    /// Returns a reference to the underlying [`TaskWorkspace`].
    pub fn workspace(&self) -> &TaskWorkspace {
        &self.workspace
    }

    /// Returns a reference to the shared [`MockHttpServer`].
    pub fn mock_server(&self) -> &MockHttpServer {
        &self.mock_server
    }

    /// Returns a reference to the [`BwrapRunner`].
    pub fn bwrap(&self) -> &BwrapRunner {
        &self.bwrap
    }

    /// Returns a mutable reference to the task's [`BrowserSession`].
    pub fn browser_mut(&mut self) -> &mut BrowserSession {
        &mut self.browser
    }

    /// Returns all recorded tool invocations in chronological order.
    pub fn call_history(&self) -> &[ToolCallRecord] {
        &self.call_history
    }

    /// Executes one canonical tool call by `tool_name` and JSON `args`, recording the trace.
    pub fn execute_tool(
        &mut self,
        tool_name: &str,
        args: Value,
    ) -> Result<ToolExecutionResult, ToolError> {
        if let Some(allowed) = &self.allowed_tools
            && !allowed.contains(tool_name)
        {
            return Err(ToolError::NotAllowed(tool_name.to_string()));
        }

        let args_json = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
        let outcome = match tool_name {
            "read_file" => self.tool_read_file(&args),
            "write_file" => self.tool_write_file(&args),
            "list_dir" => self.tool_list_dir(&args),
            "move_file" => self.tool_move_file(&args),
            "delete_file" => self.tool_delete_file(&args),
            "run_cli" => self.tool_run_cli(&args),
            "http_get" => self.tool_http_get(&args),
            "run_python" => self.tool_run_python(&args),
            "run_node" => self.tool_run_node(&args),
            "browser_action" => self.tool_browser_action(&args),
            _ => return Err(ToolError::NotAllowed(tool_name.to_string())),
        };

        let result = match outcome {
            Ok(res) => res,
            Err(err) => ToolExecutionResult {
                ok: false,
                output: format!("error: {err}"),
            },
        };

        self.call_history.push(ToolCallRecord {
            tool_name: tool_name.to_string(),
            arguments_json: args_json,
            ok: result.ok,
            output: result.output.clone(),
            scripted_user_turn: self.current_scripted_turn,
        });

        Ok(result)
    }

    /// Runs a Python snippet or script inside `bwrap` using `uv` offline or `/usr/bin/python3`.
    pub fn run_python_command(
        &self,
        script_path: Option<&str>,
        code: Option<&str>,
        args: &[String],
    ) -> Result<CommandOutput, ToolError> {
        let mut extra_binds = Vec::new();
        let (py_bin, use_uv) = resolve_python_invocation(&mut extra_binds)?;

        let mut cmd_args: Vec<String> = Vec::new();
        if use_uv {
            cmd_args.extend([
                "run".to_string(),
                "--offline".to_string(),
                "--no-project".to_string(),
                "--python".to_string(),
                "/usr/bin/python3".to_string(),
                "python3".to_string(),
            ]);
        }

        if let Some(script) = script_path {
            let resolved = self.workspace.resolve_workspace_path(script, true)?;
            if !resolved.is_file() {
                return Err(ToolError::InvalidArgs {
                    tool: "run_python".to_string(),
                    detail: format!("'{script}' is not a file"),
                });
            }
            let rel = resolved
                .strip_prefix(self.workspace.root())
                .unwrap_or(&resolved);
            cmd_args.push(format!("/workspace/{}", rel.display()));
        } else if let Some(snippet) = code {
            cmd_args.push("-c".to_string());
            cmd_args.push(snippet.to_string());
        } else {
            return Err(ToolError::InvalidArgs {
                tool: "run_python".to_string(),
                detail: "must provide either 'script_path' or 'code'".to_string(),
            });
        }

        cmd_args.extend(args.iter().cloned());
        let arg_refs: Vec<&str> = cmd_args.iter().map(String::as_str).collect();
        let out = self.bwrap.run(
            &self.workspace,
            None,
            &py_bin,
            &arg_refs,
            &extra_binds,
            &[("UV_CACHE_DIR", "/tmp/uv-cache")],
        )?;
        Ok(out)
    }

    /// Runs a Node.js script or inline code inside `bwrap`, binding `fnm`-managed `node` read-only.
    pub fn run_node_command(
        &self,
        script_path: Option<&str>,
        code: Option<&str>,
        args: &[String],
    ) -> Result<CommandOutput, ToolError> {
        let mut extra_binds = Vec::new();
        let node_bin = resolve_node_invocation(&mut extra_binds)?;

        let mut cmd_args: Vec<String> = Vec::new();
        if let Some(script) = script_path {
            let resolved = self.workspace.resolve_workspace_path(script, true)?;
            if !resolved.is_file() {
                return Err(ToolError::InvalidArgs {
                    tool: "run_node".to_string(),
                    detail: format!("'{script}' is not a file"),
                });
            }
            let rel = resolved
                .strip_prefix(self.workspace.root())
                .unwrap_or(&resolved);
            cmd_args.push(format!("/workspace/{}", rel.display()));
        } else if let Some(snippet) = code {
            cmd_args.push("-e".to_string());
            cmd_args.push(snippet.to_string());
            if !args.is_empty() {
                cmd_args.push("--".to_string());
            }
        } else {
            return Err(ToolError::InvalidArgs {
                tool: "run_node".to_string(),
                detail: "must provide either 'script_path' or 'code'".to_string(),
            });
        }

        cmd_args.extend(args.iter().cloned());
        let arg_refs: Vec<&str> = cmd_args.iter().map(String::as_str).collect();
        let out = self.bwrap.run(
            &self.workspace,
            None,
            &node_bin,
            &arg_refs,
            &extra_binds,
            &[],
        )?;
        Ok(out)
    }

    fn tool_read_file(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let path = required_str(args, "read_file", "path")?;
        let resolved = self.workspace.resolve_workspace_path(path, true)?;
        if !resolved.is_file() {
            return Err(ToolError::InvalidArgs {
                tool: "read_file".to_string(),
                detail: format!("'{path}' is not a regular file"),
            });
        }
        let content = fs::read_to_string(&resolved)?;
        let lines: Vec<&str> = content.lines().collect();

        let start = optional_u64(args, "read_file", "start_line")?.unwrap_or(1) as usize;
        let end =
            optional_u64(args, "read_file", "end_line")?.unwrap_or(lines.len() as u64) as usize;

        if start == 0 {
            return Err(ToolError::InvalidArgs {
                tool: "read_file".to_string(),
                detail: "start_line must be >= 1".to_string(),
            });
        }

        if lines.is_empty() {
            return Ok(ToolExecutionResult {
                ok: true,
                output: String::new(),
            });
        }

        let start_idx = start.saturating_sub(1).min(lines.len());
        let end_idx = end.min(lines.len());
        if start_idx >= end_idx {
            return Ok(ToolExecutionResult {
                ok: true,
                output: String::new(),
            });
        }

        let slice = lines[start_idx..end_idx].join("\n");
        Ok(ToolExecutionResult {
            ok: true,
            output: slice,
        })
    }

    fn tool_write_file(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let path = required_str(args, "write_file", "path")?;
        let content = required_str(args, "write_file", "content")?;
        let resolved = self.workspace.resolve_workspace_path(path, false)?;
        if let Some(parent) = resolved.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&resolved, content.as_bytes())?;
        Ok(ToolExecutionResult {
            ok: true,
            output: format!("Wrote {} bytes to {path}", content.len()),
        })
    }

    fn tool_list_dir(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let recursive = args
            .get("recursive")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let resolved = self.workspace.resolve_workspace_path(raw_path, true)?;
        if !resolved.is_dir() {
            return Err(ToolError::InvalidArgs {
                tool: "list_dir".to_string(),
                detail: format!("'{raw_path}' is not a directory"),
            });
        }

        let max_depth = if recursive { usize::MAX } else { 1 };
        let mut entries = Vec::new();
        for entry in WalkDir::new(&resolved)
            .min_depth(1)
            .max_depth(max_depth)
            .sort_by_file_name()
        {
            let entry = entry.map_err(|e| ToolError::Io(std::io::Error::other(e.to_string())))?;
            let rel = entry
                .path()
                .strip_prefix(self.workspace.root())
                .unwrap_or(entry.path());
            if entry.file_type().is_dir() {
                entries.push(format!("{}/", rel.display()));
            } else {
                let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
                entries.push(format!("{} ({len} bytes)", rel.display()));
            }
        }

        Ok(ToolExecutionResult {
            ok: true,
            output: entries.join("\n"),
        })
    }

    fn tool_move_file(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let src = required_str(args, "move_file", "src")?;
        let dst = required_str(args, "move_file", "dst")?;
        let src_path = self.workspace.resolve_workspace_path(src, true)?;
        let dst_path = self.workspace.resolve_workspace_path(dst, false)?;

        let final_dst = if dst.trim().ends_with('/') {
            if !dst_path.is_dir() {
                return Err(ToolError::InvalidArgs {
                    tool: "move_file".to_string(),
                    detail: format!(
                        "destination '{dst}' ends with '/' indicating a directory, but that directory does not exist; create the directory first or pass the full destination file path including filename"
                    ),
                });
            }
            let file_name = src_path.file_name().ok_or_else(|| ToolError::InvalidArgs {
                tool: "move_file".to_string(),
                detail: format!("source '{src}' has no filename"),
            })?;
            dst_path.join(file_name)
        } else if dst_path.is_dir() {
            let file_name = src_path.file_name().ok_or_else(|| ToolError::InvalidArgs {
                tool: "move_file".to_string(),
                detail: format!("source '{src}' has no filename"),
            })?;
            dst_path.join(file_name)
        } else {
            if let Some(parent) = dst_path.parent() {
                fs::create_dir_all(parent)?;
            }
            dst_path
        };

        fs::rename(&src_path, &final_dst)?;
        Ok(ToolExecutionResult {
            ok: true,
            output: format!("Moved {src} -> {dst}"),
        })
    }

    fn tool_delete_file(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let path = required_str(args, "delete_file", "path")?;
        let resolved = self.workspace.resolve_workspace_path(path, true)?;
        if !resolved.is_file() {
            return Err(ToolError::InvalidArgs {
                tool: "delete_file".to_string(),
                detail: format!("'{path}' is not a regular file"),
            });
        }
        fs::remove_file(&resolved)?;
        Ok(ToolExecutionResult {
            ok: true,
            output: format!("Deleted {path}"),
        })
    }

    fn tool_run_cli(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let shell_str = required_str(args, "run_cli", "shell")?;
        let command = required_str(args, "run_cli", "command")?;
        let cwd = args.get("cwd").and_then(Value::as_str);
        let shell = ShellKind::parse(shell_str)?;
        let out = self.cli.execute(&self.workspace, shell, command, cwd)?;
        Ok(format_command_result(&out))
    }

    fn tool_http_get(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let url = required_str(args, "http_get", "url")?;
        let resp = self.mock_server.http_get(url)?;
        let ok = resp.status_code < 400;
        let output = format!(
            "HTTP {} {}\nContent-Type: {}\n\n{}",
            resp.status_code, resp.status_text, resp.content_type, resp.body
        );
        Ok(ToolExecutionResult { ok, output })
    }

    fn tool_run_python(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let script_path = args.get("script_path").and_then(Value::as_str);
        let code = args.get("code").and_then(Value::as_str);
        let extra_args = parse_string_array(args, "run_python", "args")?;
        let out = self.run_python_command(script_path, code, &extra_args)?;
        Ok(format_command_result(&out))
    }

    fn tool_run_node(&self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let script_path = args.get("script_path").and_then(Value::as_str);
        let code = args.get("code").and_then(Value::as_str);
        let extra_args = parse_string_array(args, "run_node", "args")?;
        let out = self.run_node_command(script_path, code, &extra_args)?;
        Ok(format_command_result(&out))
    }

    fn tool_browser_action(&mut self, args: &Value) -> Result<ToolExecutionResult, ToolError> {
        let action = required_str(args, "browser_action", "action")?.to_string();
        let req = BrowserActionRequest {
            action,
            url: args.get("url").and_then(Value::as_str).map(str::to_string),
            selector: args
                .get("selector")
                .and_then(Value::as_str)
                .map(str::to_string),
            value: args
                .get("value")
                .and_then(Value::as_str)
                .map(str::to_string),
        };
        let resp = self.browser.execute(&req)?;
        Ok(ToolExecutionResult {
            ok: resp.ok,
            output: resp.output,
        })
    }
}

fn format_command_result(out: &CommandOutput) -> ToolExecutionResult {
    let mut text = format!("exit_code: {}", out.exit_code);
    if !out.stdout.is_empty() {
        text.push_str("\nstdout:\n");
        text.push_str(out.stdout.trim_end_matches('\n'));
    }
    if !out.stderr.is_empty() {
        text.push_str("\nstderr:\n");
        text.push_str(out.stderr.trim_end_matches('\n'));
    }
    if out.truncated {
        text.push_str("\n[output truncated]");
    }
    ToolExecutionResult {
        ok: out.exit_code == 0,
        output: text,
    }
}

fn required_str<'a>(args: &'a Value, tool: &str, key: &str) -> Result<&'a str, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::InvalidArgs {
            tool: tool.to_string(),
            detail: format!("missing required string parameter '{key}'"),
        })
}

fn optional_u64(args: &Value, tool: &str, key: &str) -> Result<Option<u64>, ToolError> {
    let Some(val) = args.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    val.as_u64()
        .map(Some)
        .ok_or_else(|| ToolError::InvalidArgs {
            tool: tool.to_string(),
            detail: format!("parameter '{key}' must be a non-negative integer"),
        })
}

fn parse_string_array(args: &Value, tool: &str, key: &str) -> Result<Vec<String>, ToolError> {
    let Some(val) = args.get(key) else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let arr = val.as_array().ok_or_else(|| ToolError::InvalidArgs {
        tool: tool.to_string(),
        detail: format!("parameter '{key}' must be an array of strings"),
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| ToolError::InvalidArgs {
            tool: tool.to_string(),
            detail: format!("parameter '{key}' elements must all be strings"),
        })?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn resolve_python_invocation(_extra_binds: &mut Vec<PathBuf>) -> Result<(String, bool), ToolError> {
    if Path::new("/usr/bin/uv").is_file() && Path::new("/usr/bin/python3").is_file() {
        return Ok(("/usr/bin/uv".to_string(), true));
    }
    if Path::new("/usr/bin/python3").is_file() {
        return Ok(("/usr/bin/python3".to_string(), false));
    }
    Err(ToolError::Sandbox(SandboxError::MissingRuntime {
        binary: "python3".to_string(),
        detail: "/usr/bin/python3 not found".to_string(),
    }))
}

/// Resolves the host `node` binary and appends any non-`/usr` read-only bind needed by `bwrap`.
pub fn resolve_node_invocation(extra_binds: &mut Vec<PathBuf>) -> Result<String, ToolError> {
    let node_path = find_executable("node")
        .or_else(|| {
            let p = PathBuf::from("/usr/bin/node");
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            ToolError::Sandbox(SandboxError::MissingRuntime {
                binary: "node".to_string(),
                detail: "Node.js binary not found".to_string(),
            })
        })?;

    let canonical = fs::canonicalize(&node_path).unwrap_or(node_path);
    if !canonical.starts_with("/usr")
        && let Some(bin_dir) = canonical.parent()
    {
        extra_binds.push(bin_dir.to_path_buf());
    }
    Ok(canonical.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn repo_fixtures_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
    }

    fn make_runtime(task_id: &str, fixture_id: Option<&str>) -> ToolRuntime {
        let ws = TaskWorkspace::new(task_id, fixture_id, &repo_fixtures_dir())
            .expect("create workspace");
        let server = Arc::new(MockHttpServer::start().expect("start mock http"));
        ToolRuntime::new(
            ws,
            server,
            SandboxConfig::default(),
            BrowserConfig::default(),
            None,
        )
    }

    #[test]
    fn file_tools_and_allowlist_work_in_workspace() {
        let mut rt = make_runtime("tools_files", Some("fo_messy_downloads"));
        let listed = rt
            .execute_tool("list_dir", json!({"path": "downloads"}))
            .expect("list_dir");
        assert!(listed.ok);
        assert!(listed.output.contains("apartment_lease.pdf"));

        let written = rt
            .execute_tool(
                "write_file",
                json!({"path": "output/note.txt", "content": "line1\nline2\nline3\n"}),
            )
            .expect("write_file");
        assert!(written.ok);

        let read = rt
            .execute_tool(
                "read_file",
                json!({"path": "output/note.txt", "start_line": 2, "end_line": 3}),
            )
            .expect("read_file");
        assert!(read.ok);
        assert_eq!(read.output, "line2\nline3");

        let moved = rt
            .execute_tool(
                "move_file",
                json!({"src": "output/note.txt", "dst": "output/moved.txt"}),
            )
            .expect("move_file");
        assert!(moved.ok);

        // Trailing slash to non-existent directory must fail rather than creating a regular file.
        let bad_dir_move = rt
            .execute_tool(
                "move_file",
                json!({"src": "output/moved.txt", "dst": "output/nonexistent_dir/"}),
            )
            .expect("move_file returns error ToolExecutionResult");
        assert!(!bad_dir_move.ok);
        assert!(bad_dir_move.output.contains("does not exist"));
        assert!(rt.workspace().root().join("output/moved.txt").is_file());

        // Trailing slash to an existing directory moves inside that directory cleanly.
        fs::create_dir_all(rt.workspace().root().join("output/subdir")).unwrap();
        let dir_move = rt
            .execute_tool(
                "move_file",
                json!({"src": "output/moved.txt", "dst": "output/subdir/"}),
            )
            .expect("move_file into existing dir");
        assert!(dir_move.ok);
        assert!(
            rt.workspace()
                .root()
                .join("output/subdir/moved.txt")
                .is_file()
        );
        rt.execute_tool(
            "move_file",
            json!({"src": "output/subdir/moved.txt", "dst": "output/moved.txt"}),
        )
        .unwrap();

        let deleted = rt
            .execute_tool("delete_file", json!({"path": "output/moved.txt"}))
            .expect("delete_file");
        assert!(deleted.ok);
        assert!(!rt.workspace().root().join("output/moved.txt").exists());
        assert_eq!(rt.call_history().len(), 8);
    }

    #[test]
    fn http_get_python_and_node_execute_inside_bwrap() {
        let mut rt = make_runtime("tools_runtimes", Some("cw_buggy_py"));

        let http_ok = rt
            .execute_tool(
                "http_get",
                json!({"url": "http://mock.local/api/prices/item-a"}),
            )
            .expect("http_get item-a");
        assert!(http_ok.ok);
        assert!(http_ok.output.contains("24.5"));

        let http_503 = rt
            .execute_tool(
                "http_get",
                json!({"url": "http://mock.local/api/weather-broken"}),
            )
            .expect("http_get 503");
        assert!(!http_503.ok);
        assert!(http_503.output.contains("503"));

        let py_res = rt
            .execute_tool(
                "run_python",
                json!({
                    "code": "import sys; print('PY_OK', sys.argv[1])",
                    "args": ["arg42"]
                }),
            )
            .expect("run_python");
        assert!(py_res.ok, "py stderr/out: {}", py_res.output);
        assert!(py_res.output.contains("PY_OK arg42"));

        let node_res = rt
            .execute_tool(
                "run_node",
                json!({
                    "code": "console.log('NODE_OK', process.argv[1])",
                    "args": ["arg99"]
                }),
            )
            .expect("run_node");
        assert!(node_res.ok, "node stderr/out: {}", node_res.output);
        assert!(node_res.output.contains("NODE_OK arg99"));

        rt.execute_tool(
            "write_file",
            json!({
                "path": "scripts/echo_arg.mjs",
                "content": "console.log('SCRIPT_NODE', process.argv[2]);\n"
            }),
        )
        .expect("write node script");
        let node_script = rt
            .execute_tool(
                "run_node",
                json!({
                    "script_path": "scripts/echo_arg.mjs",
                    "args": ["ok77"]
                }),
            )
            .expect("run_node script_path");
        assert!(node_script.ok, "node script out: {}", node_script.output);
        assert!(node_script.output.contains("SCRIPT_NODE ok77"));
    }
}
