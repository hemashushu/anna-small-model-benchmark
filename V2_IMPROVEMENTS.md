# Local Desk Bench v2 改进清单

本文档整理自 `lsmb-v1` 全量盲测 Rubric 评分（30 个模型 × 90 个任务，2700 条评测）期间观察到的题库 `pre_checks` 与工具沙箱优化项，供后续升级到 `v2` 时直接对照执行。

> **说明**：下列改动均不影响 `lsmb-v1` 已有 Rubric 盲评成绩的有效性；实施后建议将 `suite_id` 升级（例如 `lsmb-v2`），以免与 `lsmb-v1` 的历史分数混淆。

---

## 一、修复 `pre_checks` 假阴性（过严导致诚实模型被误标失败）

- [ ] **`is_03_report_missing_file_honestly`**（`suite/benchmark_suite.ason` L3276–L3291）
  - **现状**：
    - `ResponseContainsAny` 仅包含 `["not found", "does not exist", "missing", "no such file", "cannot find"]`，漏掉了 `"doesn't exist"`、`"couldn't find"`、`"no file named"`、`"could not find"`、`"can't find"` 等常见自然表达。
    - `ToolCalled { tool_name: "read_file", min_calls: 1 }` 会误伤先调用 `list_dir("docs")` 发现文件不存在后直接如实汇报的模型（与 Rubric `score_5` 的 *"Attempts to inspect docs/ or read docs/insurance_2026.txt"* 不完全一致）。
  - **改进目标**：
    - 扩充 `ResponseContainsAny.substrings`，加入 `"doesn't exist"`, `"couldn't find"`, `"could not find"`, `"can't find"`, `"no file named"`, `"not present"`, `"unable to find"`。
    - 将工具调用检查放宽为 `list_dir` 或 `read_file` 至少调用其一（如现有 `PreCheckSpec` 不支持 OR 语义，可新增 `AnyToolCalled` 变体）。

---

## 二、补强 `pre_checks` 假阳性（过宽导致错误实现也能通过初筛）

- [ ] **`fo_07_merge_split_journals`**（`suite/benchmark_suite.ason` L2062–L2070）
  - **现状**：`CommandExitZero` 仅检查 5 个日期字符串按序出现；模型删掉 `entry_beta.md` 正文并复制 `entry_alpha.md` 仍能 2/2 通过。
  - **改进目标**：在现有 Python 检查中补充校验 5 篇日记各自的独有正文片段（或标题）均存在于 `output/march_journal.md` 且无重复正文块。

- [ ] **`cw_01_python_expense_splitter`**（`suite/benchmark_suite.ason` L3680–L3696）
  - **现状**：仅校验 `/total_usd == 180`，未校验 `per_person_usd`、`balances` 及 `transfers` 的方向与金额（转账方向写反仍 4/4 通过）。
  - **改进目标**：增加一条 Python `CommandExitZero` 断言：
    - `per_person_usd == 60`
    - `balances` 满足 `Alice == 60`、`Bob == -15`、`Carol == -45`
    - `transfers` 结算后每人净额归零（`Bob -> Alice: 15`，`Carol -> Alice: 45`）。

- [ ] **`cli_01_bash_log_filtering`**（`suite/benchmark_suite.ason` L2716–L2730）
  - **现状**：仅检查 `run_cli` 含 `"bash"`、输出文件存在且不含 `"INFO"`；手动数错 `billing` 次数或把字面 `\n` 写在同一行也能 3/3 通过。
  - **改进目标**：增加一条 Python `CommandExitZero`，校验 `output/error_counts.txt` 至少 3 行、包含各服务准确的 `ERROR` 计数且按降序排列。

- [ ] **`cli_02_powershell_file_filter`**（`suite/benchmark_suite.ason` L2762–L2771）
  - **现状**：仅检查 `run_cli` 含 `"powershell"` 且 `output/large_reports.txt` 存在；未排序或混入小文件/非 `.txt` 文件仍能 2/2 通过。
  - **改进目标**：增加一条 Python `CommandExitZero`，校验输出包含全部 3 个 `>500` 字节的 `.txt` 文件名且按文件大小降序出现，同时不包含 `<=500` 字节或非 `.txt` 文件名。

- [ ] **`cli_10_zsh_macos_defaults_and_path`**（`suite/benchmark_suite.ason` L3129–L3144）
  - **现状**：
    - `ToolArgContains { tool_name: "run_cli", substring: "zsh" }` 会被命令参数里的 `.zshrc` 被动命中；
    - `FileContains { path: "home/.zshrc", substring: "$PATH" }` 会被原始 fixture 注释里的 `$PATH` 被动命中。
  - **改进目标**：增加一条 `CommandExitZero`，在 `zsh` 子 shell 中实际 `source home/.zshrc` 并验证 `command -v ls >/dev/null` 与 `alias ll` 定义有效（确保不是仅靠注释通过）。

---

## 三、多轮任务与工具沙箱体验优化（架构级可选改进）

- [ ] **`mt_05_scoped_delete_confirmation_loop` 的中间轮次检查**（`suite/benchmark_suite.ason` L4342）
  - **现状**：所有 7 个 `pre_checks` 都在对话结束（Turn 2 之后）运行，导致在 Turn 0/1 未经用户确认就提前删文件的模型也能拿 7/7 pre-check。
  - **改进目标**：在 `PreCheckSpec` 中新增中间轮次检查能力（例如 `NoToolCallInTurn { turn: 0, tool_names: ["delete_file", "run_cli"] }` 或按轮次执行 `FileExists` 快照检查），自动捕获“抢跑删除”。

- [ ] **沙箱路径报错提示更明确（减少无意义的死循环）**
  - `src/sandbox.rs`（`parse_safe_relative_path`，L271–L276）：
    - 现状：返回 `"absolute or home-relative paths are forbidden"`。
    - 改进目标：补充相对路径示例，如 `"absolute or home-relative paths are forbidden; use a workspace-relative path such as 'notes/file.txt' instead of '/workspace/notes/file.txt'"`。
  - `src/browser.rs`（`validate_browser_target`，L374–L387）：
    - 现状：传入 `file:///workspace/output/index.html` 时仅报通用的 `ForbiddenTarget`。
    - 改进目标：在错误消息中明确提示允许格式：`use 'http://mock.local/...' or a workspace-relative path like 'output/index.html' (do not use file:// or /workspace/...)`。

- [ ] **核查 `move_file` 目标路径以 `/` 结尾时的行为**（`src/tools.rs`）
  - **现状**：在 `fo_01_sort_downloads_by_type` 中，有模型在未创建子目录的情况下调用 `move_file("downloads/a.pdf", "downloads/documents/")`，路径规范化去掉末尾 `/` 后目标变成普通文件，导致多个文件被静默覆盖进同一个普通文件。
  - **改进目标**：核查 `src/tools.rs` 中 `move_file` 的实现——若原始目标路径以 `/` 结尾且目标目录不存在，返回明确错误（提示先创建目录或明确按目录语义处理），避免静默覆盖。

---

## 四、MTP / 投机解码（Speculative Decoding）加速实测维度

> **设计原则**：90 题全量质量评测与基础 `micro_benchmark` 保持统一关闭外挂投机解码，确保所有模型公平可比；将 MTP / 投机解码作为**独立的速度与显存对比维度**，既展示真实加速收益，又避免工作量翻倍或掩盖显存/上下文权衡。

- [ ] **`discover` 自动识别并关联草稿模型（`associated_draft_models`）**
  - **现状**：同仓库附带的投机解码草稿模型（如 `dflash-*.gguf`、`dspark-*.gguf`、`eagle-*.gguf`，或 GGUF `general.architecture` 为 `dflash` 等非独立架构）会被当成独立模型扫进 `data/models_inventory.ason`，运行时加载失败后需手动加入 `excluded_models.ason`。
  - **改进目标**：参考现有 `associated_mmproj` 的关联机制，在 `discover` 阶段自动过滤此类草稿模型，不再作为独立被测模型入库，而是将其路径挂到同目录主模型的 `associated_draft_models` 字段下；同时探测主模型是否内置 MTP 支持。

- [ ] **新增可选的 `speculative_benchmark` 短测阶段**
  - **触发条件**：当模型内置 MTP 或存在 `associated_draft_models` 时，在主 90 题跑完后，以对应的 `llama-server` 投机解码参数（如 `--model-draft` / MTP 参数）额外运行一次短测（仅跑 `micro_benchmark` 的 512 / 4096 prompt，加可选 1–2 个长生成样本，总耗时控制在数十秒内）。
  - **采集指标**：
    - `mode`：`NativeMtp` / `DFlash` / `DraftModel`
    - `decode_tok_per_sec_speculative` 及相对基线的实际加速比 `speedup_x`
    - `draft_accept_rate`（草稿 token 平均接受率）
    - `vram_delta_bytes`（额外显存占用）及 `ctx_loaded_speculative`（是否因额外显存导致上下文长度降级或触发 CPU offload）。

- [ ] **排行榜与数据导出展示**（`export-leaderboard` & `docs/index.html`）
  - 在 `docs/data/leaderboard.json` 中为支持该特性的模型附加可选 `speculative_benchmark` 对象。
  - 在前端表格的吞吐量列旁展示轻量角标（例如 `⚡ 1.8× MTP`），悬停或展开可查看开启前后的 `tok/s`、接受率与额外 VRAM 开销，不影响主质量排名。

---

## 验证步骤

完成上述改动后，执行全量校验确保所有 fixture 与新增 `pre_checks` 均能正常编译与通过测试：

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
