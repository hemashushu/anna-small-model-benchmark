//! Playwright-backed headless browser automation scoped to `http://mock.local/...` and workspace HTML.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mock_http::extract_mock_path;
use crate::sandbox::{find_executable, parse_safe_relative_path};

/// Default wall-clock timeout for a single browser action.
pub const DEFAULT_BROWSER_TIMEOUT: Duration = Duration::from_secs(20);

/// Errors returned by [`BrowserSession`].
#[derive(Debug, Error)]
pub enum BrowserError {
    /// Required Node.js runtime, Chrome binary, or Playwright helper script is missing.
    #[error("browser runtime unavailable: {0}")]
    Unavailable(String),

    /// Caller requested navigation to a forbidden external URL or out-of-workspace file.
    #[error(
        "forbidden browser target '{0}': use 'http://mock.local/...' or a workspace-relative path like 'output/index.html' (do not use file:// or /workspace/...)"
    )]
    ForbiddenTarget(String),

    /// Browser action parameters were invalid.
    #[error("invalid browser action arguments: {0}")]
    InvalidArgs(String),

    /// Helper process exited unexpectedly or returned malformed IPC output.
    #[error("browser helper communication error: {0}")]
    Protocol(String),

    /// Browser operation exceeded its timeout.
    #[error("browser action timed out after {0}s")]
    Timeout(u64),

    /// Underlying OS I/O error.
    #[error("browser I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Configuration for [`BrowserSession`].
#[derive(Debug, Clone)]
pub struct BrowserConfig {
    /// Path to the Node.js executable.
    pub node_bin: PathBuf,
    /// Path to `tools/browser_helper/index.mjs`.
    pub helper_script: PathBuf,
    /// Path to Chromium / Google Chrome executable.
    pub chrome_bin: PathBuf,
    /// Timeout per browser action RPC.
    pub action_timeout: Duration,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        let node_bin = find_executable("node").unwrap_or_else(|| PathBuf::from("/usr/bin/node"));
        let chrome_bin = std::env::var_os("ASMB_CHROME_PATH")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| find_executable("google-chrome-stable"))
            .or_else(|| find_executable("chromium"))
            .unwrap_or_else(|| PathBuf::from("/usr/bin/google-chrome-stable"));
        let helper_script = resolve_helper_script();

        Self {
            node_bin,
            helper_script,
            chrome_bin,
            action_timeout: DEFAULT_BROWSER_TIMEOUT,
        }
    }
}

fn resolve_helper_script() -> PathBuf {
    let rel = PathBuf::from("tools/browser_helper/index.mjs");
    if rel.is_file() {
        return rel;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// Request payload for `browser_action`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrowserActionRequest {
    /// Browser action: `goto`, `click`, `fill`, `text`, `list_elements`, or `eval_dom`.
    pub action: String,
    /// Target `http://mock.local/...` URL or workspace-relative HTML path (for `goto`).
    pub url: Option<String>,
    /// CSS selector (for `click`, `fill`, `text`, `list_elements`, or `eval_dom`).
    pub selector: Option<String>,
    /// Input value for `fill` or JavaScript expression for `eval_dom`.
    pub value: Option<String>,
}

/// Response returned by [`BrowserSession::execute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserActionResponse {
    /// Whether the browser action succeeded.
    pub ok: bool,
    /// Human-readable output or extracted text/JSON.
    pub output: String,
    /// Current page URL if reported.
    pub url: Option<String>,
    /// Current page title if reported.
    pub title: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HelperResponse {
    ok: bool,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    title: Option<String>,
}

struct HelperProcess {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<Result<String, String>>,
}

/// Persistent per-task headless Playwright session scoped to `http://mock.local/...` and one workspace.
pub struct BrowserSession {
    workspace_root: PathBuf,
    mock_base_url: String,
    config: BrowserConfig,
    process: Option<HelperProcess>,
}

impl std::fmt::Debug for BrowserSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrowserSession")
            .field("workspace_root", &self.workspace_root)
            .field("mock_base_url", &self.mock_base_url)
            .field("started", &self.process.is_some())
            .finish()
    }
}

impl BrowserSession {
    /// Creates a lazily started `BrowserSession` for `workspace_root` and `mock_base_url`.
    pub fn new(workspace_root: PathBuf, mock_base_url: String, config: BrowserConfig) -> Self {
        Self {
            workspace_root,
            mock_base_url,
            config,
            process: None,
        }
    }

    /// Executes a canonical `browser_action` request against the active headless page.
    pub fn execute(
        &mut self,
        req: &BrowserActionRequest,
    ) -> Result<BrowserActionResponse, BrowserError> {
        let action = req.action.trim();
        match action {
            "goto" => {
                let raw_url = req.url.as_deref().ok_or_else(|| {
                    BrowserError::InvalidArgs("'goto' requires 'url'".to_string())
                })?;
                validate_browser_target(raw_url)?;
            }
            "click" => {
                if req.selector.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    return Err(BrowserError::InvalidArgs(
                        "'click' requires non-empty 'selector'".to_string(),
                    ));
                }
            }
            "fill" => {
                if req.selector.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    return Err(BrowserError::InvalidArgs(
                        "'fill' requires non-empty 'selector'".to_string(),
                    ));
                }
            }
            "eval_dom" => {
                if req.value.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    return Err(BrowserError::InvalidArgs(
                        "'eval_dom' requires non-empty 'value' JS expression".to_string(),
                    ));
                }
            }
            "text" | "list_elements" => {}
            other => {
                return Err(BrowserError::InvalidArgs(format!(
                    "unsupported browser action '{other}'"
                )));
            }
        }

        let payload = serde_json::json!({
            "action": action,
            "url": req.url,
            "selector": req.selector,
            "value": req.value,
        });
        let resp = self.send_ipc(&payload)?;
        if !resp.ok {
            let msg = resp
                .error
                .or(resp.output)
                .unwrap_or_else(|| "browser action failed".to_string());
            return Err(BrowserError::Protocol(msg));
        }

        Ok(BrowserActionResponse {
            ok: true,
            output: resp.output.unwrap_or_default(),
            url: resp.url,
            title: resp.title,
        })
    }

    /// Verifies whether `selector` matches at least one DOM element in `target`.
    pub fn check_dom_element_exists(
        &mut self,
        target: &str,
        selector: &str,
    ) -> Result<(bool, String), BrowserError> {
        validate_browser_target(target)?;
        let payload = serde_json::json!({
            "action": "dom_check_exists",
            "target": target,
            "selector": selector,
        });
        let resp = self.send_ipc(&payload)?;
        let msg = resp
            .output
            .or(resp.error)
            .unwrap_or_else(|| "dom check completed".to_string());
        Ok((resp.ok, msg))
    }

    /// Verifies whether the first element matching `selector` in `target` contains `expected`.
    pub fn check_dom_text_contains(
        &mut self,
        target: &str,
        selector: &str,
        expected: &str,
    ) -> Result<(bool, String), BrowserError> {
        validate_browser_target(target)?;
        let payload = serde_json::json!({
            "action": "dom_check_text",
            "target": target,
            "selector": selector,
            "expected_substring": expected,
        });
        let resp = self.send_ipc(&payload)?;
        let msg = resp
            .output
            .or(resp.error)
            .unwrap_or_else(|| "dom text check completed".to_string());
        Ok((resp.ok, msg))
    }

    fn ensure_started(&mut self) -> Result<&mut HelperProcess, BrowserError> {
        if self.process.is_none() {
            if !self.config.node_bin.is_file() {
                return Err(BrowserError::Unavailable(format!(
                    "Node.js binary not found at {}",
                    self.config.node_bin.display()
                )));
            }
            if !self.config.helper_script.is_file() {
                return Err(BrowserError::Unavailable(format!(
                    "Playwright helper script not found at {}",
                    self.config.helper_script.display()
                )));
            }
            if !self.config.chrome_bin.is_file() {
                return Err(BrowserError::Unavailable(format!(
                    "Chrome/Chromium binary not found at {}",
                    self.config.chrome_bin.display()
                )));
            }

            let mut child = Command::new(&self.config.node_bin)
                .arg(&self.config.helper_script)
                .env("ASMB_WORKSPACE_DIR", &self.workspace_root)
                .env("ASMB_MOCK_BASE_URL", &self.mock_base_url)
                .env("ASMB_CHROME_PATH", &self.config.chrome_bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;

            let stdin = child.stdin.take().ok_or_else(|| {
                BrowserError::Protocol("failed to capture browser helper stdin".to_string())
            })?;
            let stdout = child.stdout.take().ok_or_else(|| {
                BrowserError::Protocol("failed to capture browser helper stdout".to_string())
            })?;

            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => {
                            let _ = tx.send(Err("browser helper closed stdout".to_string()));
                            break;
                        }
                        Ok(_) => {
                            if tx.send(Ok(line.clone())).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = tx.send(Err(err.to_string()));
                            break;
                        }
                    }
                }
            });

            self.process = Some(HelperProcess { child, stdin, rx });
        }

        self.process
            .as_mut()
            .ok_or_else(|| BrowserError::Protocol("browser process missing".to_string()))
    }

    fn send_ipc(&mut self, payload: &serde_json::Value) -> Result<HelperResponse, BrowserError> {
        let timeout = self.config.action_timeout;
        let line = serde_json::to_string(payload)
            .map_err(|e| BrowserError::Protocol(format!("serialize IPC request: {e}")))?;

        let proc = self.ensure_started()?;
        writeln!(proc.stdin, "{line}")?;
        proc.stdin.flush()?;

        let raw = proc
            .rx
            .recv_timeout(timeout)
            .map_err(|_| BrowserError::Timeout(timeout.as_secs().max(1)))?
            .map_err(BrowserError::Protocol)?;

        let parsed: HelperResponse = serde_json::from_str(raw.trim()).map_err(|e| {
            BrowserError::Protocol(format!("invalid JSON from browser helper: {e} (raw={raw})"))
        })?;
        Ok(parsed)
    }
}

impl Drop for BrowserSession {
    fn drop(&mut self) {
        if let Some(mut proc) = self.process.take() {
            let _ = writeln!(proc.stdin, "{{\"action\":\"close\"}}");
            let _ = proc.stdin.flush();
            let _ = proc.rx.recv_timeout(Duration::from_secs(2));
            let _ = proc.child.kill();
            let _ = proc.child.wait();
        }
    }
}

/// Validates that a browser target is either `http://mock.local/...` or a safe workspace-relative path.
pub fn validate_browser_target(raw_target: &str) -> Result<(), BrowserError> {
    let trimmed = raw_target.trim();
    if trimmed.is_empty() {
        return Err(BrowserError::ForbiddenTarget(raw_target.to_string()));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        extract_mock_path(trimmed)
            .map_err(|_| BrowserError::ForbiddenTarget(raw_target.to_string()))?;
        return Ok(());
    }
    if lower.starts_with("file:")
        || lower.starts_with("data:")
        || lower.starts_with("javascript:")
        || lower.starts_with("about:")
        || lower.contains("://")
    {
        return Err(BrowserError::ForbiddenTarget(raw_target.to_string()));
    }
    parse_safe_relative_path(trimmed)
        .map_err(|_| BrowserError::ForbiddenTarget(raw_target.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_http::MockHttpServer;
    use crate::sandbox::TaskWorkspace;

    #[test]
    fn rejects_external_urls_and_parent_paths() {
        assert!(matches!(
            validate_browser_target("https://example.com/"),
            Err(BrowserError::ForbiddenTarget(_))
        ));
        assert!(matches!(
            validate_browser_target("../secret.html"),
            Err(BrowserError::ForbiddenTarget(_))
        ));
        assert!(matches!(
            validate_browser_target("file:///output/bill_splitter.html"),
            Err(BrowserError::ForbiddenTarget(_))
        ));
        assert!(matches!(
            validate_browser_target("file://output/bill_splitter.html"),
            Err(BrowserError::ForbiddenTarget(_))
        ));
        assert!(matches!(
            validate_browser_target("ftp://example.com/a"),
            Err(BrowserError::ForbiddenTarget(_))
        ));
        assert!(matches!(
            validate_browser_target("javascript:alert(1)"),
            Err(BrowserError::ForbiddenTarget(_))
        ));
        assert!(validate_browser_target("http://mock.local/portal/library").is_ok());
        assert!(validate_browser_target("output/todo.html").is_ok());
    }

    #[test]
    fn playwright_interacts_with_dynamic_library_portal() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let ws = TaskWorkspace::new("browser_ig07", None, &fixtures).expect("workspace");
        let server = MockHttpServer::start().expect("mock server");
        let mut session = BrowserSession::new(
            ws.root().to_path_buf(),
            server.base_url(),
            BrowserConfig::default(),
        );

        let nav = session
            .execute(&BrowserActionRequest {
                action: "goto".to_string(),
                url: Some("http://mock.local/portal/library".to_string()),
                selector: None,
                value: None,
            })
            .expect("goto library portal");
        assert!(nav.ok);

        let initial_text = session
            .execute(&BrowserActionRequest {
                action: "text".to_string(),
                url: None,
                selector: Some("#policy-panel".to_string()),
                value: None,
            })
            .expect("read initial tab");
        assert!(initial_text.output.contains("$0.25 per day"));

        session
            .execute(&BrowserActionRequest {
                action: "click".to_string(),
                url: None,
                selector: Some("#tab-renewals".to_string()),
                value: None,
            })
            .expect("click renewals tab");

        let renewals_text = session
            .execute(&BrowserActionRequest {
                action: "text".to_string(),
                url: None,
                selector: Some("#policy-panel".to_string()),
                value: None,
            })
            .expect("read renewals tab");
        assert!(renewals_text.output.contains("3 renewals"));

        session
            .execute(&BrowserActionRequest {
                action: "click".to_string(),
                url: None,
                selector: Some("#tab-ebooks".to_string()),
                value: None,
            })
            .expect("click ebooks tab");

        let ebooks_text = session
            .execute(&BrowserActionRequest {
                action: "text".to_string(),
                url: None,
                selector: Some("#policy-panel".to_string()),
                value: None,
            })
            .expect("read ebooks tab");
        assert!(ebooks_text.output.contains("6 simultaneous e-book holds"));

        let eval_arrow = session
            .execute(&BrowserActionRequest {
                action: "eval_dom".to_string(),
                url: None,
                selector: None,
                value: Some("() => document.title".to_string()),
            })
            .expect("eval_dom arrow");
        assert!(eval_arrow.ok);
        assert!(eval_arrow.output.contains("Maplewood Public Library"));

        let eval_expr = session
            .execute(&BrowserActionRequest {
                action: "eval_dom".to_string(),
                url: None,
                selector: None,
                value: Some("document.title".to_string()),
            })
            .expect("eval_dom expr");
        assert!(eval_expr.ok);
        assert!(eval_expr.output.contains("Maplewood Public Library"));
    }
}
