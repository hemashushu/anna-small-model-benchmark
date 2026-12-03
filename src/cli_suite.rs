//! Controlled cross-platform CLI execution (`bash`, `zsh`, and deterministic `powershell` subset).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;
use walkdir::WalkDir;

use crate::sandbox::{BwrapRunner, CommandOutput, SandboxError, TaskWorkspace};

/// Supported shell environments for the canonical `run_cli` tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellKind {
    /// Real `bwrap`-sandboxed `/usr/bin/bash`.
    Bash,
    /// Real `bwrap`-sandboxed `/usr/bin/zsh`.
    Zsh,
    /// Controlled pure-Rust Windows PowerShell subset scoped to the task workspace.
    PowerShell,
}

impl ShellKind {
    /// Parses a shell name (`"bash"`, `"zsh"`, `"powershell"`).
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bash" => Ok(Self::Bash),
            "zsh" => Ok(Self::Zsh),
            "powershell" | "pwsh" => Ok(Self::PowerShell),
            other => Err(CliError::UnsupportedShell(other.to_string())),
        }
    }
}

/// Errors returned by [`CliExecutor`].
#[derive(Debug, Error)]
pub enum CliError {
    /// Caller specified an unsupported shell name.
    #[error("unsupported shell '{0}'; expected one of: bash, zsh, powershell")]
    UnsupportedShell(String),

    /// Sandbox path or `bwrap` execution failure.
    #[error(transparent)]
    Sandbox(#[from] SandboxError),

    /// Controlled PowerShell parser/evaluator error.
    #[error("PowerShell execution error: {0}")]
    PowerShell(String),

    /// Workspace file I/O error.
    #[error("CLI I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Executes commands across `bash`, `zsh`, and controlled `powershell` inside a [`TaskWorkspace`].
#[derive(Debug, Clone)]
pub struct CliExecutor {
    runner: BwrapRunner,
}

impl CliExecutor {
    /// Creates a new `CliExecutor` backed by the provided [`BwrapRunner`].
    pub fn new(runner: BwrapRunner) -> Self {
        Self { runner }
    }

    /// Executes `command` under `shell` inside `workspace` (optionally rooted at `cwd`).
    pub fn execute(
        &self,
        workspace: &TaskWorkspace,
        shell: ShellKind,
        command: &str,
        cwd: Option<&str>,
    ) -> Result<CommandOutput, CliError> {
        match shell {
            ShellKind::Bash => {
                Ok(self
                    .runner
                    .run(workspace, cwd, "/usr/bin/bash", &["-c", command], &[], &[])?)
            }
            ShellKind::Zsh => {
                Ok(self
                    .runner
                    .run(workspace, cwd, "/usr/bin/zsh", &["-c", command], &[], &[])?)
            }
            ShellKind::PowerShell => eval_powershell(workspace, command, cwd),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum PsValue {
    String(String),
    Number(f64),
    Bool(bool),
    Object(BTreeMap<String, PsValue>),
    Null,
}

impl PsValue {
    fn as_display_string(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            Self::Number(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Self::Bool(b) => {
                if *b {
                    "True".to_string()
                } else {
                    "False".to_string()
                }
            }
            Self::Object(map) => map
                .iter()
                .map(|(k, v)| format!("{k}={}", v.as_display_string()))
                .collect::<Vec<_>>()
                .join(", "),
            Self::Null => String::new(),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            Self::String(s) => s.trim().trim_start_matches('$').parse::<f64>().ok(),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Number(n) => *n != 0.0,
            Self::String(s) => !s.is_empty(),
            Self::Object(m) => !m.is_empty(),
            Self::Null => false,
        }
    }

    fn get_prop_ci(&self, name: &str) -> PsValue {
        match self {
            Self::Object(map) => {
                for (k, v) in map {
                    if k.eq_ignore_ascii_case(name) {
                        return v.clone();
                    }
                }
                PsValue::Null
            }
            _ => PsValue::Null,
        }
    }
}

fn eval_powershell(
    workspace: &TaskWorkspace,
    raw_command: &str,
    cwd: Option<&str>,
) -> Result<CommandOutput, CliError> {
    let cwd_rel = cwd.unwrap_or(".").trim();
    let base_dir = workspace.resolve_workspace_path(cwd_rel, true)?;
    if !base_dir.is_dir() {
        return Err(CliError::PowerShell(format!(
            "working directory '{cwd_rel}' is not a directory"
        )));
    }

    let normalized = raw_command.replace("`\r\n", " ").replace("`\n", " ");
    let statements = split_top_level(&normalized, ';');
    let mut stdout_chunks = Vec::new();
    let mut stderr_chunks = Vec::new();
    let mut exit_code = 0i32;

    for stmt in statements {
        let trimmed = stmt.trim();
        if trimmed.is_empty() {
            continue;
        }
        match exec_ps_statement(workspace, &base_dir, cwd_rel, trimmed) {
            Ok(out) => {
                if !out.is_empty() {
                    stdout_chunks.push(out);
                }
            }
            Err(err) => {
                stderr_chunks.push(err.to_string());
                exit_code = 1;
                break;
            }
        }
    }

    Ok(CommandOutput {
        exit_code,
        stdout: stdout_chunks.join("\n"),
        stderr: stderr_chunks.join("\n"),
        truncated: false,
    })
}

fn exec_ps_statement(
    workspace: &TaskWorkspace,
    base_dir: &Path,
    cwd_rel: &str,
    stmt: &str,
) -> Result<String, CliError> {
    let (pipeline_str, redir) = extract_redirection(stmt);
    let stages = split_top_level(pipeline_str.trim(), '|');
    if stages.is_empty() {
        return Ok(String::new());
    }

    let mut items: Vec<PsValue> = Vec::new();
    for (idx, stage) in stages.iter().enumerate() {
        let stage_trimmed = stage.trim();
        if stage_trimmed.is_empty() {
            return Err(CliError::PowerShell("empty pipeline stage".to_string()));
        }
        items = exec_ps_stage(workspace, base_dir, cwd_rel, stage_trimmed, items, idx == 0)?;
    }

    let rendered = format_ps_output(&items);
    if let Some((append, target_path)) = redir {
        let resolved = resolve_ps_path(workspace, cwd_rel, &target_path, false)?;
        if let Some(parent) = resolved.parent() {
            fs::create_dir_all(parent)?;
        }
        if append && resolved.exists() {
            let mut existing = fs::read_to_string(&resolved)?;
            if !existing.is_empty() && !existing.ends_with('\n') {
                existing.push('\n');
            }
            existing.push_str(&rendered);
            if !rendered.is_empty() {
                existing.push('\n');
            }
            fs::write(&resolved, existing)?;
        } else {
            let mut content = rendered;
            if !content.is_empty() && !content.ends_with('\n') {
                content.push('\n');
            }
            fs::write(&resolved, content)?;
        }
        return Ok(String::new());
    }

    Ok(rendered)
}

fn exec_ps_stage(
    workspace: &TaskWorkspace,
    base_dir: &Path,
    cwd_rel: &str,
    stage: &str,
    input: Vec<PsValue>,
    is_first: bool,
) -> Result<Vec<PsValue>, CliError> {
    let tokens = tokenize_ps(stage)?;
    if tokens.is_empty() {
        return Ok(input);
    }
    let cmd_name = tokens[0].to_ascii_lowercase();
    let args = &tokens[1..];

    match cmd_name.as_str() {
        "get-childitem" | "gci" | "ls" | "dir" => ps_get_child_item(workspace, cwd_rel, args),
        "import-csv" => ps_import_csv(workspace, cwd_rel, args),
        "get-content" | "gc" | "cat" | "type" => ps_get_content(workspace, cwd_rel, args),
        "where-object" | "where" | "?" => ps_where_object(input, args),
        "sort-object" | "sort" => ps_sort_object(input, args),
        "select-object" | "select" => ps_select_object(input, args),
        "foreach-object" | "foreach" | "%" => ps_foreach_object(input, args),
        "export-csv" => ps_export_csv(workspace, cwd_rel, input, args),
        "out-file" | "set-content" | "sc" => ps_out_file(workspace, cwd_rel, input, args),
        "format-table" | "ft" | "format-list" | "fl" => Ok(input),
        "write-output" | "echo" => Ok(args
            .iter()
            .map(|a| PsValue::String(unquote_ps(a)))
            .collect()),
        "new-item" | "mkdir" => ps_new_item(workspace, cwd_rel, args),
        "test-path" => ps_test_path(workspace, cwd_rel, args),
        _ => {
            if is_first && base_dir.is_dir() {
                Err(CliError::PowerShell(format!(
                    "unsupported PowerShell cmdlet '{}'",
                    tokens[0]
                )))
            } else {
                Err(CliError::PowerShell(format!(
                    "unsupported PowerShell pipeline cmdlet '{}'",
                    tokens[0]
                )))
            }
        }
    }
}

fn ps_get_child_item(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let mut target: Option<String> = None;
    let mut filter: Option<String> = None;
    let mut files_only = false;
    let mut dirs_only = false;
    let mut recurse = false;
    let mut name_only = false;

    let mut i = 0;
    while i < args.len() {
        let lower = args[i].to_ascii_lowercase();
        match lower.as_str() {
            "-path" | "-literalpath" => {
                i += 1;
                target = args.get(i).map(|s| unquote_ps(s));
            }
            "-filter" | "-include" => {
                i += 1;
                filter = args.get(i).map(|s| unquote_ps(s));
            }
            "-file" => files_only = true,
            "-directory" => dirs_only = true,
            "-recurse" => recurse = true,
            "-name" => name_only = true,
            other if other.starts_with('-') => {
                return Err(CliError::PowerShell(format!(
                    "Get-ChildItem: unsupported parameter '{}'",
                    args[i]
                )));
            }
            _ => {
                if target.is_none() {
                    target = Some(unquote_ps(&args[i]));
                }
            }
        }
        i += 1;
    }

    let raw_target = target.unwrap_or_else(|| ".".to_string());
    let (search_dir, inline_glob) = if raw_target.contains('*') || raw_target.contains('?') {
        let p = Path::new(&raw_target);
        let parent = p
            .parent()
            .map(|d| d.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| ".".to_string());
        let pat = p
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| "*".to_string());
        (parent, Some(pat))
    } else {
        (raw_target, None)
    };
    let effective_filter = filter.or(inline_glob);
    let resolved_dir = resolve_ps_path(workspace, cwd_rel, &search_dir, true)?;

    let max_depth = if recurse { usize::MAX } else { 1 };
    let mut results = Vec::new();
    for entry in WalkDir::new(&resolved_dir)
        .min_depth(1)
        .max_depth(max_depth)
        .sort_by_file_name()
    {
        let entry = entry.map_err(|e| CliError::PowerShell(e.to_string()))?;
        let meta = entry
            .metadata()
            .map_err(|e| CliError::PowerShell(e.to_string()))?;
        let is_dir = meta.is_dir();
        if files_only && is_dir {
            continue;
        }
        if dirs_only && !is_dir {
            continue;
        }
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if let Some(pat) = &effective_filter
            && !glob_match_ci(pat, &file_name)
        {
            continue;
        }
        if name_only {
            results.push(PsValue::String(file_name));
            continue;
        }
        let rel_full = entry
            .path()
            .strip_prefix(workspace.root())
            .unwrap_or(entry.path())
            .to_string_lossy()
            .into_owned();
        let ext = entry
            .path()
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy()))
            .unwrap_or_default();
        let dir_name = entry
            .path()
            .parent()
            .and_then(|p| p.strip_prefix(workspace.root()).ok())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let mut obj = BTreeMap::new();
        obj.insert("Name".to_string(), PsValue::String(file_name));
        obj.insert("FullName".to_string(), PsValue::String(rel_full));
        obj.insert(
            "Length".to_string(),
            PsValue::Number(if is_dir { 0.0 } else { meta.len() as f64 }),
        );
        obj.insert("Extension".to_string(), PsValue::String(ext));
        obj.insert("PSIsContainer".to_string(), PsValue::Bool(is_dir));
        obj.insert("DirectoryName".to_string(), PsValue::String(dir_name));
        results.push(PsValue::Object(obj));
    }

    Ok(results)
}

fn ps_import_csv(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let mut path: Option<String> = None;
    let mut delimiter = ',';
    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-path" | "-literalpath" => {
                i += 1;
                path = args.get(i).map(|s| unquote_ps(s));
            }
            "-delimiter" => {
                i += 1;
                if let Some(d) = args.get(i).map(|s| unquote_ps(s))
                    && let Some(ch) = d.chars().next()
                {
                    delimiter = ch;
                }
            }
            _ => {
                if path.is_none() {
                    path = Some(unquote_ps(&args[i]));
                }
            }
        }
        i += 1;
    }
    let path_str =
        path.ok_or_else(|| CliError::PowerShell("Import-Csv requires -Path".to_string()))?;
    let resolved = resolve_ps_path(workspace, cwd_rel, &path_str, true)?;
    let raw = fs::read_to_string(&resolved)?;
    let rows = parse_csv_rows(&raw, delimiter);
    let Some((headers, data_rows)) = rows.split_first() else {
        return Ok(Vec::new());
    };

    let mut out = Vec::with_capacity(data_rows.len());
    for row in data_rows {
        let mut obj = BTreeMap::new();
        for (col_idx, header) in headers.iter().enumerate() {
            let val = row.get(col_idx).cloned().unwrap_or_default();
            obj.insert(header.clone(), PsValue::String(val));
        }
        out.push(PsValue::Object(obj));
    }
    Ok(out)
}

fn ps_get_content(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let mut path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-path" | "-literalpath" => {
                i += 1;
                path = args.get(i).map(|s| unquote_ps(s));
            }
            _ => {
                if path.is_none() && !args[i].starts_with('-') {
                    path = Some(unquote_ps(&args[i]));
                }
            }
        }
        i += 1;
    }
    let path_str =
        path.ok_or_else(|| CliError::PowerShell("Get-Content requires -Path".to_string()))?;
    let resolved = resolve_ps_path(workspace, cwd_rel, &path_str, true)?;
    let raw = fs::read_to_string(&resolved)?;
    Ok(raw
        .lines()
        .map(|l| PsValue::String(l.to_string()))
        .collect())
}

fn ps_where_object(input: Vec<PsValue>, args: &[String]) -> Result<Vec<PsValue>, CliError> {
    if args.is_empty() {
        return Err(CliError::PowerShell(
            "Where-Object requires a filter script block or condition".to_string(),
        ));
    }
    let expr_tokens: Vec<String> = if args[0].starts_with('{') && args[0].ends_with('}') {
        let inner = &args[0][1..args[0].len() - 1];
        tokenize_ps_expr(inner)?
    } else if args.len() >= 2 && !args[0].starts_with('-') {
        // Simplified PowerShell syntax: Where-Object Property -op Value
        let mut rebuilt = vec![format!("$_.{}", unquote_ps(&args[0]))];
        rebuilt.extend(args[1..].iter().cloned());
        rebuilt
    } else {
        let joined = args.join(" ");
        let trimmed = joined.trim();
        let inner = trimmed
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
            .unwrap_or(trimmed);
        tokenize_ps_expr(inner)?
    };

    let mut parser = ExprParser {
        tokens: &expr_tokens,
        pos: 0,
    };
    let expr = parser.parse_or()?;
    if parser.pos < parser.tokens.len() {
        return Err(CliError::PowerShell(format!(
            "unexpected token '{}' in Where-Object",
            parser.tokens[parser.pos]
        )));
    }

    let mut out = Vec::new();
    for item in input {
        if eval_expr(&expr, &item)?.as_bool() {
            out.push(item);
        }
    }
    Ok(out)
}

fn ps_sort_object(mut input: Vec<PsValue>, args: &[String]) -> Result<Vec<PsValue>, CliError> {
    let mut props: Vec<String> = Vec::new();
    let mut descending = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-descending" => descending = true,
            "-property" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    for part in unquote_ps(p).split(',') {
                        let t = part.trim();
                        if !t.is_empty() {
                            props.push(t.to_string());
                        }
                    }
                }
            }
            _ if !args[i].starts_with('-') => {
                for part in unquote_ps(&args[i]).split(',') {
                    let t = part.trim();
                    if !t.is_empty() {
                        props.push(t.to_string());
                    }
                }
            }
            other => {
                return Err(CliError::PowerShell(format!(
                    "Sort-Object: unsupported parameter '{other}'"
                )));
            }
        }
        i += 1;
    }

    input.sort_by(|a, b| {
        let ord = if props.is_empty() {
            compare_ps_values(a, b)
        } else {
            let mut acc = Ordering::Equal;
            for prop in &props {
                acc = compare_ps_values(&a.get_prop_ci(prop), &b.get_prop_ci(prop));
                if acc != Ordering::Equal {
                    break;
                }
            }
            acc
        };
        if descending { ord.reverse() } else { ord }
    });

    Ok(input)
}

fn ps_select_object(input: Vec<PsValue>, args: &[String]) -> Result<Vec<PsValue>, CliError> {
    let mut props: Vec<String> = Vec::new();
    let mut expand_prop: Option<String> = None;
    let mut first: Option<usize> = None;
    let mut last: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-property" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    for part in unquote_ps(p).split(',') {
                        let t = part.trim();
                        if !t.is_empty() {
                            props.push(t.to_string());
                        }
                    }
                }
            }
            "-expandproperty" => {
                i += 1;
                expand_prop = args.get(i).map(|s| unquote_ps(s));
            }
            "-first" => {
                i += 1;
                first = args.get(i).and_then(|s| s.parse::<usize>().ok());
            }
            "-last" => {
                i += 1;
                last = args.get(i).and_then(|s| s.parse::<usize>().ok());
            }
            _ if !args[i].starts_with('-') => {
                for part in unquote_ps(&args[i]).split(',') {
                    let t = part.trim();
                    if !t.is_empty() {
                        props.push(t.to_string());
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    let mut out = if let Some(exp) = expand_prop {
        input
            .into_iter()
            .map(|item| item.get_prop_ci(&exp))
            .collect::<Vec<_>>()
    } else if !props.is_empty() {
        input
            .into_iter()
            .map(|item| match item {
                PsValue::Object(_) => {
                    let mut projected = BTreeMap::new();
                    for p in &props {
                        projected.insert(p.clone(), item.get_prop_ci(p));
                    }
                    PsValue::Object(projected)
                }
                other => other,
            })
            .collect::<Vec<_>>()
    } else {
        input
    };

    if let Some(n) = first {
        out.truncate(n);
    }
    if let Some(n) = last
        && out.len() > n
    {
        out = out.split_off(out.len() - n);
    }
    Ok(out)
}

fn ps_foreach_object(input: Vec<PsValue>, args: &[String]) -> Result<Vec<PsValue>, CliError> {
    let block = args.first().ok_or_else(|| {
        CliError::PowerShell("ForEach-Object requires a script block".to_string())
    })?;
    let inner = block
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(block)
        .trim();

    let mut out = Vec::with_capacity(input.len());
    for item in input {
        if (inner.starts_with('"') && inner.ends_with('"'))
            || (inner.starts_with('\'') && inner.ends_with('\''))
        {
            let template = &inner[1..inner.len() - 1];
            out.push(PsValue::String(expand_ps_string(template, &item)));
        } else {
            let tokens = tokenize_ps_expr(inner)?;
            let mut parser = ExprParser {
                tokens: &tokens,
                pos: 0,
            };
            let expr = parser.parse_or()?;
            out.push(eval_expr(&expr, &item)?);
        }
    }
    Ok(out)
}

fn expand_ps_string(template: &str, item: &PsValue) -> String {
    let mut out = String::new();
    let chars: Vec<char> = template.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '$' && i + 1 < chars.len() && chars[i + 1] == '(' {
            if let Some(close_rel) = chars[i + 2..].iter().position(|&c| c == ')') {
                let inner: String = chars[i + 2..i + 2 + close_rel].iter().collect();
                let inner_trimmed = inner.trim();
                if let Some(prop) = inner_trimmed
                    .strip_prefix("$_.")
                    .or_else(|| inner_trimmed.strip_prefix("$PSItem."))
                {
                    out.push_str(&item.get_prop_ci(prop).as_display_string());
                } else if inner_trimmed == "$_" || inner_trimmed == "$PSItem" {
                    out.push_str(&item.as_display_string());
                }
                i = i + 2 + close_rel + 1;
                continue;
            }
        } else if chars[i] == '$' {
            let rest: String = chars[i..].iter().collect();
            if let Some(after) = rest
                .strip_prefix("$_.")
                .or_else(|| rest.strip_prefix("$PSItem."))
            {
                let ident: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() {
                    out.push_str(&item.get_prop_ci(&ident).as_display_string());
                    let prefix_len = if rest.starts_with("$_.") { 3 } else { 8 };
                    i += prefix_len + ident.len();
                    continue;
                }
            } else if rest.starts_with("$_") {
                out.push_str(&item.as_display_string());
                i += 2;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn ps_export_csv(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    input: Vec<PsValue>,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let mut path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-path" | "-literalpath" => {
                i += 1;
                path = args.get(i).map(|s| unquote_ps(s));
            }
            "-notypeinformation" => {}
            "-encoding" => {
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::PowerShell(format!(
                    "Export-Csv: unsupported parameter '{other}'"
                )));
            }
            _ => {
                if path.is_none() {
                    path = Some(unquote_ps(&args[i]));
                }
            }
        }
        i += 1;
    }
    let path_str =
        path.ok_or_else(|| CliError::PowerShell("Export-Csv requires -Path".to_string()))?;
    let resolved = resolve_ps_path(workspace, cwd_rel, &path_str, false)?;
    if let Some(parent) = resolved.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut headers: Vec<String> = Vec::new();
    for item in &input {
        if let PsValue::Object(map) = item {
            for k in map.keys() {
                if !headers.contains(k) {
                    headers.push(k.clone());
                }
            }
        }
    }

    let mut csv = String::new();
    if !headers.is_empty() {
        csv.push_str(
            &headers
                .iter()
                .map(|h| csv_escape(h))
                .collect::<Vec<_>>()
                .join(","),
        );
        csv.push('\n');
        for item in &input {
            let line = headers
                .iter()
                .map(|h| csv_escape(&item.get_prop_ci(h).as_display_string()))
                .collect::<Vec<_>>()
                .join(",");
            csv.push_str(&line);
            csv.push('\n');
        }
    }
    fs::write(&resolved, csv)?;
    Ok(Vec::new())
}

fn ps_out_file(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    input: Vec<PsValue>,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let mut path: Option<String> = None;
    let mut append = false;
    let mut value_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-filepath" | "-path" | "-literalpath" => {
                i += 1;
                path = args.get(i).map(|s| unquote_ps(s));
            }
            "-value" => {
                i += 1;
                value_arg = args.get(i).map(|s| unquote_ps(s));
            }
            "-append" => append = true,
            "-encoding" => {
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::PowerShell(format!(
                    "Out-File/Set-Content: unsupported parameter '{other}'"
                )));
            }
            _ => {
                if path.is_none() {
                    path = Some(unquote_ps(&args[i]));
                }
            }
        }
        i += 1;
    }
    let path_str =
        path.ok_or_else(|| CliError::PowerShell("Out-File/Set-Content requires path".to_string()))?;
    let resolved = resolve_ps_path(workspace, cwd_rel, &path_str, false)?;
    if let Some(parent) = resolved.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut text = if let Some(val) = value_arg {
        val
    } else {
        format_ps_output(&input)
    };
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }

    if append && resolved.exists() {
        let mut existing = fs::read_to_string(&resolved)?;
        if !existing.is_empty() && !existing.ends_with('\n') {
            existing.push('\n');
        }
        existing.push_str(&text);
        fs::write(&resolved, existing)?;
    } else {
        fs::write(&resolved, text)?;
    }
    Ok(Vec::new())
}

fn ps_new_item(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let mut path: Option<String> = None;
    let mut is_dir = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_ascii_lowercase().as_str() {
            "-path" => {
                i += 1;
                path = args.get(i).map(|s| unquote_ps(s));
            }
            "-itemtype" => {
                i += 1;
                if let Some(t) = args.get(i) {
                    is_dir = unquote_ps(t).eq_ignore_ascii_case("directory");
                }
            }
            "-force" => {}
            _ => {
                if path.is_none() && !args[i].starts_with('-') {
                    path = Some(unquote_ps(&args[i]));
                }
            }
        }
        i += 1;
    }
    let path_str =
        path.ok_or_else(|| CliError::PowerShell("New-Item requires path".to_string()))?;
    let resolved = resolve_ps_path(workspace, cwd_rel, &path_str, false)?;
    if is_dir {
        fs::create_dir_all(&resolved)?;
    } else {
        if let Some(parent) = resolved.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&resolved, "")?;
    }
    Ok(vec![PsValue::String(path_str)])
}

fn ps_test_path(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    args: &[String],
) -> Result<Vec<PsValue>, CliError> {
    let raw = args
        .first()
        .map(|s| unquote_ps(s))
        .ok_or_else(|| CliError::PowerShell("Test-Path requires a path".to_string()))?;
    let exists = resolve_ps_path(workspace, cwd_rel, &raw, true).is_ok();
    Ok(vec![PsValue::Bool(exists)])
}

fn resolve_ps_path(
    workspace: &TaskWorkspace,
    cwd_rel: &str,
    target: &str,
    must_exist: bool,
) -> Result<PathBuf, CliError> {
    let norm = target.trim().replace('\\', "/");
    let combined = if cwd_rel == "." || cwd_rel.is_empty() {
        norm
    } else if norm == "." {
        cwd_rel.to_string()
    } else {
        format!("{}/{norm}", cwd_rel.trim_end_matches('/'))
    };
    Ok(workspace.resolve_workspace_path(&combined, must_exist)?)
}

fn format_ps_output(items: &[PsValue]) -> String {
    if items.is_empty() {
        return String::new();
    }
    let all_objects = items.iter().all(|v| matches!(v, PsValue::Object(_)));
    if !all_objects {
        return items
            .iter()
            .map(PsValue::as_display_string)
            .collect::<Vec<_>>()
            .join("\n");
    }

    let mut cols: Vec<String> = Vec::new();
    for item in items {
        if let PsValue::Object(map) = item {
            for k in map.keys() {
                if !cols.contains(k) {
                    cols.push(k.clone());
                }
            }
        }
    }
    if cols.is_empty() {
        return String::new();
    }

    let mut lines = Vec::with_capacity(items.len() + 2);
    lines.push(cols.join("\t"));
    lines.push(
        cols.iter()
            .map(|c| "-".repeat(c.len().max(4)))
            .collect::<Vec<_>>()
            .join("\t"),
    );
    for item in items {
        let row = cols
            .iter()
            .map(|c| item.get_prop_ci(c).as_display_string())
            .collect::<Vec<_>>()
            .join("\t");
        lines.push(row);
    }
    lines.join("\n")
}

#[derive(Debug, Clone)]
enum Expr {
    Or(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    Cmp {
        op: String,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Cast {
        ty: String,
        inner: Box<Expr>,
    },
    Prop(String),
    SelfVar,
    LitString(String),
    LitNumber(f64),
    LitBool(bool),
}

struct ExprParser<'a> {
    tokens: &'a [String],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }

    fn next(&mut self) -> Option<&str> {
        let tok = self.tokens.get(self.pos).map(String::as_str);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_or(&mut self) -> Result<Expr, CliError> {
        let mut left = self.parse_and()?;
        while let Some(tok) = self.peek() {
            if tok.eq_ignore_ascii_case("-or") {
                self.next();
                let right = self.parse_and()?;
                left = Expr::Or(Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, CliError> {
        let mut left = self.parse_not()?;
        while let Some(tok) = self.peek() {
            if tok.eq_ignore_ascii_case("-and") {
                self.next();
                let right = self.parse_not()?;
                left = Expr::And(Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr, CliError> {
        if let Some(tok) = self.peek()
            && (tok.eq_ignore_ascii_case("-not") || tok == "!")
        {
            self.next();
            return Ok(Expr::Not(Box::new(self.parse_not()?)));
        }
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Expr, CliError> {
        let lhs = self.parse_primary()?;
        if let Some(tok) = self.peek() {
            let lower = tok.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "-eq"
                    | "-ceq"
                    | "-ieq"
                    | "-ne"
                    | "-cne"
                    | "-ine"
                    | "-gt"
                    | "-ge"
                    | "-lt"
                    | "-le"
                    | "-like"
                    | "-notlike"
                    | "-match"
                    | "-notmatch"
            ) {
                self.next();
                let rhs = self.parse_primary()?;
                return Ok(Expr::Cmp {
                    op: lower,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                });
            }
        }
        Ok(lhs)
    }

    fn parse_primary(&mut self) -> Result<Expr, CliError> {
        let tok = self
            .next()
            .ok_or_else(|| CliError::PowerShell("unexpected end of expression".to_string()))?
            .to_string();

        if tok == "(" {
            let inner = self.parse_or()?;
            if self.next() != Some(")") {
                return Err(CliError::PowerShell("missing closing ')'".to_string()));
            }
            return Ok(inner);
        }

        if tok.starts_with('[')
            && let Some(close_idx) = tok.find(']')
        {
            let ty = tok[1..close_idx].to_ascii_lowercase();
            let rest = tok[close_idx + 1..].trim();
            let inner = if rest.is_empty() {
                self.parse_primary()?
            } else {
                parse_atom_token(rest)?
            };
            return Ok(Expr::Cast {
                ty,
                inner: Box::new(inner),
            });
        }

        parse_atom_token(&tok)
    }
}

fn parse_atom_token(tok: &str) -> Result<Expr, CliError> {
    if (tok.starts_with('"') && tok.ends_with('"'))
        || (tok.starts_with('\'') && tok.ends_with('\''))
    {
        return Ok(Expr::LitString(tok[1..tok.len() - 1].to_string()));
    }
    if tok.eq_ignore_ascii_case("$true") {
        return Ok(Expr::LitBool(true));
    }
    if tok.eq_ignore_ascii_case("$false") {
        return Ok(Expr::LitBool(false));
    }
    if tok.eq_ignore_ascii_case("$_") || tok.eq_ignore_ascii_case("$PSItem") {
        return Ok(Expr::SelfVar);
    }
    if let Some(prop) = tok
        .strip_prefix("$_.")
        .or_else(|| tok.strip_prefix("$PSItem."))
    {
        return Ok(Expr::Prop(prop.to_string()));
    }
    if let Ok(n) = tok.parse::<f64>() {
        return Ok(Expr::LitNumber(n));
    }
    Ok(Expr::LitString(tok.to_string()))
}

fn eval_expr(expr: &Expr, item: &PsValue) -> Result<PsValue, CliError> {
    match expr {
        Expr::Or(a, b) => Ok(PsValue::Bool(
            eval_expr(a, item)?.as_bool() || eval_expr(b, item)?.as_bool(),
        )),
        Expr::And(a, b) => Ok(PsValue::Bool(
            eval_expr(a, item)?.as_bool() && eval_expr(b, item)?.as_bool(),
        )),
        Expr::Not(a) => Ok(PsValue::Bool(!eval_expr(a, item)?.as_bool())),
        Expr::Prop(name) => Ok(item.get_prop_ci(name)),
        Expr::SelfVar => Ok(item.clone()),
        Expr::LitString(s) => Ok(PsValue::String(s.clone())),
        Expr::LitNumber(n) => Ok(PsValue::Number(*n)),
        Expr::LitBool(b) => Ok(PsValue::Bool(*b)),
        Expr::Cast { ty, inner } => {
            let val = eval_expr(inner, item)?;
            match ty.as_str() {
                "double" | "decimal" | "float" | "single" => {
                    let n = val.as_f64().ok_or_else(|| {
                        CliError::PowerShell(format!(
                            "cannot cast '{}' to [{ty}]",
                            val.as_display_string()
                        ))
                    })?;
                    Ok(PsValue::Number(n))
                }
                "int" | "int32" | "int64" | "long" => {
                    let n = val.as_f64().ok_or_else(|| {
                        CliError::PowerShell(format!(
                            "cannot cast '{}' to [{ty}]",
                            val.as_display_string()
                        ))
                    })?;
                    Ok(PsValue::Number(n.trunc()))
                }
                "string" => Ok(PsValue::String(val.as_display_string())),
                "bool" => Ok(PsValue::Bool(val.as_bool())),
                other => Err(CliError::PowerShell(format!(
                    "unsupported PowerShell cast '[{other}]'"
                ))),
            }
        }
        Expr::Cmp { op, lhs, rhs } => {
            let lval = eval_expr(lhs, item)?;
            let rval = eval_expr(rhs, item)?;
            let res = eval_comparison(op, &lval, &rval)?;
            Ok(PsValue::Bool(res))
        }
    }
}

fn eval_comparison(op: &str, lhs: &PsValue, rhs: &PsValue) -> Result<bool, CliError> {
    if op == "-like" || op == "-notlike" {
        let matched = glob_match_ci(&rhs.as_display_string(), &lhs.as_display_string());
        return Ok(if op == "-like" { matched } else { !matched });
    }
    if op == "-match" || op == "-notmatch" {
        let needle = rhs.as_display_string().to_ascii_lowercase();
        let hay = lhs.as_display_string().to_ascii_lowercase();
        let matched = hay.contains(&needle);
        return Ok(if op == "-match" { matched } else { !matched });
    }

    let case_sensitive = op == "-ceq" || op == "-cne";
    let ord = match (lhs, rhs) {
        (PsValue::Number(a), _) => {
            let b = rhs.as_f64().unwrap_or(f64::NAN);
            a.partial_cmp(&b).unwrap_or(Ordering::Less)
        }
        (PsValue::String(a), _) => {
            let b = rhs.as_display_string();
            if case_sensitive {
                a.cmp(&b)
            } else {
                a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase())
            }
        }
        (PsValue::Bool(a), _) => a.cmp(&rhs.as_bool()),
        _ => compare_ps_values(lhs, rhs),
    };

    Ok(match op {
        "-eq" | "-ceq" | "-ieq" => ord == Ordering::Equal,
        "-ne" | "-cne" | "-ine" => ord != Ordering::Equal,
        "-gt" => ord == Ordering::Greater,
        "-ge" => ord == Ordering::Greater || ord == Ordering::Equal,
        "-lt" => ord == Ordering::Less,
        "-le" => ord == Ordering::Less || ord == Ordering::Equal,
        _ => {
            return Err(CliError::PowerShell(format!(
                "unsupported comparison operator '{op}'"
            )));
        }
    })
}

fn compare_ps_values(a: &PsValue, b: &PsValue) -> Ordering {
    match (a, b) {
        (PsValue::Number(x), PsValue::Number(y)) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        (PsValue::Number(x), _) => {
            if let Some(y) = b.as_f64() {
                x.partial_cmp(&y).unwrap_or(Ordering::Equal)
            } else {
                a.as_display_string()
                    .to_ascii_lowercase()
                    .cmp(&b.as_display_string().to_ascii_lowercase())
            }
        }
        (_, PsValue::Number(y)) => {
            if let Some(x) = a.as_f64() {
                x.partial_cmp(y).unwrap_or(Ordering::Equal)
            } else {
                a.as_display_string()
                    .to_ascii_lowercase()
                    .cmp(&b.as_display_string().to_ascii_lowercase())
            }
        }
        _ => a
            .as_display_string()
            .to_ascii_lowercase()
            .cmp(&b.as_display_string().to_ascii_lowercase()),
    }
}

fn split_top_level(input: &str, delim: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;

    for ch in input.chars() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
            continue;
        }
        if !in_single && !in_double {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                '(' => paren_depth += 1,
                ')' => paren_depth = paren_depth.saturating_sub(1),
                _ => {}
            }
            if ch == delim && brace_depth == 0 && paren_depth == 0 {
                parts.push(cur);
                cur = String::new();
                continue;
            }
        }
        cur.push(ch);
    }
    if !cur.trim().is_empty() || !parts.is_empty() {
        parts.push(cur);
    }
    parts
}

fn extract_redirection(stmt: &str) -> (String, Option<(bool, String)>) {
    let mut in_single = false;
    let mut in_double = false;
    let mut brace_depth = 0usize;
    let chars: Vec<char> = stmt.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                '>' if brace_depth == 0 => {
                    let append = i + 1 < chars.len() && chars[i + 1] == '>';
                    let left: String = chars[..i].iter().collect();
                    let right_start = if append { i + 2 } else { i + 1 };
                    let right: String = chars[right_start..].iter().collect();
                    return (left, Some((append, unquote_ps(right.trim()))));
                }
                _ => {}
            }
        }
        i += 1;
    }
    (stmt.to_string(), None)
}

fn tokenize_ps(input: &str) -> Result<Vec<String>, CliError> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut brace_depth = 0usize;

    for ch in input.chars() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
            continue;
        }
        if !in_single && !in_double {
            if ch == '{' {
                if brace_depth == 0 && !cur.is_empty() {
                    tokens.push(cur);
                    cur = String::new();
                }
                brace_depth += 1;
                cur.push(ch);
                continue;
            }
            if ch == '}' {
                cur.push(ch);
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    tokens.push(cur);
                    cur = String::new();
                }
                continue;
            }
            if brace_depth == 0 && ch.is_whitespace() {
                if !cur.is_empty() {
                    tokens.push(cur);
                    cur = String::new();
                }
                continue;
            }
        }
        cur.push(ch);
    }

    if in_single || in_double || brace_depth != 0 {
        return Err(CliError::PowerShell(
            "unterminated quote or script block".to_string(),
        ));
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    Ok(tokens)
}

fn tokenize_ps_expr(input: &str) -> Result<Vec<String>, CliError> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;

    for ch in input.chars() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
            continue;
        }
        if !in_single && !in_double {
            if ch == '(' || ch == ')' || ch == '!' {
                if !cur.is_empty() {
                    tokens.push(cur);
                    cur = String::new();
                }
                tokens.push(ch.to_string());
                continue;
            }
            if ch.is_whitespace() {
                if !cur.is_empty() {
                    tokens.push(cur);
                    cur = String::new();
                }
                continue;
            }
        }
        cur.push(ch);
    }
    if in_single || in_double {
        return Err(CliError::PowerShell(
            "unterminated string inside filter expression".to_string(),
        ));
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    Ok(tokens)
}

fn unquote_ps(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        return t[1..t.len() - 1].to_string();
    }
    t.to_string()
}

fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    glob_match_slice(&p, &t)
}

fn glob_match_slice(p: &[char], t: &[char]) -> bool {
    if p.is_empty() {
        return t.is_empty();
    }
    if p[0] == '*' {
        for idx in 0..=t.len() {
            if glob_match_slice(&p[1..], &t[idx..]) {
                return true;
            }
        }
        return false;
    }
    if t.is_empty() {
        return false;
    }
    if p[0] == '?' || p[0] == t[0] {
        return glob_match_slice(&p[1..], &t[1..]);
    }
    false
}

/// Parses RFC-4180 CSV text into rows of cell strings.
pub fn parse_csv_rows(input: &str, delimiter: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut current_row = Vec::new();
    let mut current_cell = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current_cell.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current_cell.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == delimiter {
            current_row.push(current_cell);
            current_cell = String::new();
        } else if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            current_row.push(current_cell);
            current_cell = String::new();
            if !(current_row.len() == 1 && current_row[0].is_empty()) {
                rows.push(current_row);
            }
            current_row = Vec::new();
        } else if ch == '\n' {
            current_row.push(current_cell);
            current_cell = String::new();
            if !(current_row.len() == 1 && current_row[0].is_empty()) {
                rows.push(current_row);
            }
            current_row = Vec::new();
        } else {
            current_cell.push(ch);
        }
    }

    if !current_cell.is_empty() || !current_row.is_empty() {
        current_row.push(current_cell);
        rows.push(current_row);
    }

    rows
}

fn csv_escape(cell: &str) -> String {
    if cell.contains(',') || cell.contains('"') || cell.contains('\n') || cell.contains('\r') {
        format!("\"{}\"", cell.replace('"', "\"\""))
    } else {
        cell.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::SandboxConfig;

    fn repo_fixtures_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
    }

    #[test]
    fn powershell_cli_02_filters_txt_files_gt_500_bytes() {
        let ws = TaskWorkspace::new("cli_02_test", None, &repo_fixtures_dir()).expect("workspace");
        let reports_dir = ws.root().join("reports");
        fs::create_dir_all(&reports_dir).expect("mkdir reports");
        fs::write(reports_dir.join("annual_review.txt"), vec![b'A'; 820]).expect("write a");
        fs::write(reports_dir.join("q4_audit.txt"), vec![b'B'; 650]).expect("write b");
        fs::write(reports_dir.join("budget_summary.txt"), vec![b'C'; 540]).expect("write c");
        fs::write(reports_dir.join("jan_water_brief.txt"), vec![b'D'; 220]).expect("write d");
        fs::write(reports_dir.join("readme_notes.md"), vec![b'E'; 900]).expect("write e");
        let exec = CliExecutor::new(BwrapRunner::new(SandboxConfig::default()));
        let out = exec
            .execute(
                &ws,
                ShellKind::PowerShell,
                "Get-ChildItem -Path reports -Filter *.txt | Where-Object { $_.Length -gt 500 } | Sort-Object Length -Descending | ForEach-Object { \"$($_.Name): $($_.Length)\" } | Out-File output/large_reports.txt",
                None,
            )
            .expect("run powershell");
        assert_eq!(out.exit_code, 0, "stderr: {}", out.stderr);
        let written = fs::read_to_string(ws.root().join("output/large_reports.txt")).expect("read");
        let lines: Vec<&str> = written.lines().collect();
        assert_eq!(lines.len(), 3, "got: {written}");
        assert!(!written.contains("readme_notes.md"));
        assert!(!written.contains("jan_water_brief.txt"));
    }

    #[test]
    fn powershell_cli_08_distinguishes_string_vs_numeric_cast_trap() {
        let ws = TaskWorkspace::new("cli_08_test", None, &repo_fixtures_dir()).expect("workspace");
        let inv_dir = ws.root().join("inventory");
        fs::create_dir_all(&inv_dir).expect("mkdir inventory");
        fs::write(
            inv_dir.join("home_items.csv"),
            "item,room,value_usd\nEspresso Machine,Kitchen,450.00\nStand Mixer,Kitchen,320.00\nChef Knife,Kitchen,125.00\nElectric Kettle,Kitchen,90.00\nToaster,Kitchen,75.00\nDesk Lamp,Office,150.00\n",
        )
        .expect("write csv");
        let exec = CliExecutor::new(BwrapRunner::new(SandboxConfig::default()));

        // Without [double] cast, "90.00" >= "100" lexicographically!
        let uncast = exec
            .execute(
                &ws,
                ShellKind::PowerShell,
                "Import-Csv inventory/home_items.csv | Where-Object { $_.room -eq 'Kitchen' -and $_.value_usd -ge 100 } | Export-Csv output/uncast.csv -NoTypeInformation",
                None,
            )
            .expect("run uncast powershell");
        assert_eq!(uncast.exit_code, 0);
        let uncast_rows = parse_csv_rows(
            &fs::read_to_string(ws.root().join("output/uncast.csv")).unwrap(),
            ',',
        );
        assert_eq!(uncast_rows.len() - 1, 5);

        // With [double] cast, only the 3 items >= $100 remain
        let cast = exec
            .execute(
                &ws,
                ShellKind::PowerShell,
                "Import-Csv inventory/home_items.csv | Where-Object { $_.room -eq 'Kitchen' -and [double]$_.value_usd -ge 100 } | Export-Csv output/kitchen_high_value.csv -NoTypeInformation",
                None,
            )
            .expect("run cast powershell");
        assert_eq!(cast.exit_code, 0, "stderr: {}", cast.stderr);
        let cast_csv =
            fs::read_to_string(ws.root().join("output/kitchen_high_value.csv")).expect("read csv");
        assert!(!cast_csv.contains("#TYPE"));
        let rows = parse_csv_rows(&cast_csv, ',');
        assert_eq!(rows.len() - 1, 3, "csv:\n{cast_csv}");
        assert!(!cast_csv.contains("Electric Kettle"));
    }

    #[test]
    fn bash_zsh_and_unseen_clis_work_inside_bwrap() {
        let exec = CliExecutor::new(BwrapRunner::new(SandboxConfig::default()));

        // Zsh syntax check on cli_zsh_profile (should initially fail syntax check)
        let ws_zsh = TaskWorkspace::new("cli_10", Some("cli_zsh_profile"), &repo_fixtures_dir())
            .expect("workspace");
        let z_fail = exec
            .execute(&ws_zsh, ShellKind::Zsh, "zsh -n home/.zshrc", None)
            .expect("run zsh");
        assert_ne!(z_fail.exit_code, 0);

        // Unseen CLI: notebox
        let ws_nb = TaskWorkspace::new("cli_05", Some("cli_unseen_notebox"), &repo_fixtures_dir())
            .expect("workspace");
        let nb = exec
            .execute(
                &ws_nb,
                ShellKind::Bash,
                "notebox export --file data/notes.nbx --tag tax --format json --out output/tax_notes.json",
                None,
            )
            .expect("run notebox");
        assert_eq!(nb.exit_code, 0, "stderr: {}", nb.stderr);
        assert!(ws_nb.root().join("output/tax_notes.json").is_file());

        // Unseen CLI: vaultctl
        let ws_vlt =
            TaskWorkspace::new("cli_06", Some("cli_unseen_vaultctl"), &repo_fixtures_dir())
                .expect("workspace");
        let vlt = exec
            .execute(
                &ws_vlt,
                ShellKind::Bash,
                "vaultctl verify --archive backups/family.vlt && vaultctl extract --archive backups/family.vlt --entry recipes/soup.txt --dest restored/",
                None,
            )
            .expect("run vaultctl");
        assert_eq!(vlt.exit_code, 0, "stderr: {}", vlt.stderr);
        assert!(ws_vlt.root().join("restored/recipes/soup.txt").is_file());

        // Unseen CLI: deskctl (initially fails validate on invalid work.desk)
        let ws_desk =
            TaskWorkspace::new("cli_09", Some("cli_unseen_deskctl"), &repo_fixtures_dir())
                .expect("workspace");
        let d_fail = exec
            .execute(
                &ws_desk,
                ShellKind::Bash,
                "deskctl validate profiles/work.desk",
                None,
            )
            .expect("run deskctl");
        assert_ne!(d_fail.exit_code, 0);
    }
}
