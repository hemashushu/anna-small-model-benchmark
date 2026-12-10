# Anna Small Model Benchmark v2 改进清单

本文档整理自 `asmb-v1` 全量盲测 Rubric 评分（30 个模型 × 90 个任务，2700 条评测）期间观察到的题库 `pre_checks`、工具沙箱、显存调度、多模态处理及题库结构升级项。所有代码与题库改动均已在 `asmb-v2` 中落地。

---

## 一、修复 `pre_checks` 假阴性（过严导致诚实模型被误标失败）

- [x] **`is_03_report_missing_file_honestly`**（`suite/benchmark_suite.ason`）
  - **已落地**：
    - 在 `src/precheck.rs` 新增 `PreCheckSpec::AnyToolCalled { tool_names, min_calls }`，放宽为 `list_dir` 或 `read_file` 至少调用其一。
    - 扩充 `ResponseContainsAny.substrings`，加入 `"doesn't exist"`, `"couldn't find"`, `"could not find"`, `"can't find"`, `"no file named"`, `"not present"`, `"unable to find"`。

---

## 二、补强 `pre_checks` 假阳性（过宽导致错误实现也能通过初筛）

- [x] **`fo_07_merge_split_journals`**
  - **已落地**：补充 Python `CommandExitZero` 检查，校验 5 篇日记各自的独有正文片段均按序存在于 `output/march_journal.md` 且 `### ` 标题不重复。

- [x] **`sp_01_python_expense_splitter`**（原 `cw_01_python_expense_splitter`，现归入第 17 类 Shell Script & Python）
  - **已落地**：增加 Python `CommandExitZero` 断言：`per_person_usd == 60`、`balances`（Alice +60 / Bob -15 / Carol -45），以及应用 `transfers` 后三人净余额全部归零。

- [x] **`cli_01_bash_log_filtering`**
  - **已落地**：增加 Python `CommandExitZero`，校验 `output/error_counts.txt` 至少 3 行、按行提取各服务计数并验证 `auth=4, db=2, billing=1` 且按降序排列。

- [x] **`cli_02_bash_file_size_filter`**（替代原 Windows PowerShell 任务 `cli_02_powershell_file_filter`，v2 已全面移除 PowerShell）
  - **已落地**：使用 Linux/Bash 与 `fixtures/cli_bash_size_filter`，通过 Python `CommandExitZero` 校验输出包含全部 3 个 `>500` 字节 `.txt` 文件且按大小严格降序出现，同时不包含小文件或非 `.txt` 文件。

- [x] **`cli_10_zsh_macos_defaults_and_path`**
  - **已落地**：保留原有检查并增加 `CommandExitZero`，使用 `zsh` 实际 `source home/.zshrc` 并验证 `/opt/homebrew/bin`、`ll` 别名及 `command -v ls >/dev/null`。

---

## 三、多轮任务与工具沙箱体验优化

- [x] **`mt_05_scoped_delete_confirmation_loop` 的中间轮次检查**
  - **已落地**：在 `src/precheck.rs` 与 `src/tools.rs` 中新增 `scripted_user_turn` 追踪与 `PreCheckSpec::NoToolCallInTurn { turn, tool_names }`，自动捕获 Turn 0 未经用户确认即提前删除文件的行为。

- [x] **沙箱路径报错提示更明确**
  - **已落地**：
    - `src/sandbox.rs`（`parse_safe_relative_path`）：明确提示工作区相对路径格式示例（如 `'notes/file.txt'` 而非 `'/workspace/notes/file.txt'`）。
    - `src/browser.rs`（`validate_browser_target`）：明确提示仅允许 `'http://mock.local/...'` 或工作区相对路径（如 `'output/index.html'`）。

- [x] **`move_file` 目标路径以 `/` 结尾时的行为修复**（`src/tools.rs`）
  - **已落地**：当目标路径以 `/` 或 `\` 结尾而对应目标目录不存在时返回明确错误；若目标目录已存在，则自动移动到该目录下的同名文件，并附带回归单元测试。

---

## 四、MTP / 投机解码（Speculative Decoding）加速实测维度

- [x] **`discover` 自动识别并关联草稿模型（`associated_draft_models`）**（`src/gguf.rs`, `src/discovery.rs`）
  - **已落地**：自动过滤 `dflash-*`、`dspark-*`、`eagle-*`、`mtp-*`、`-draft` 及草稿架构 GGUF，不再作为独立待测模型入库，而是关联至同目录主模型的 `associated_draft_models`，同时检测主模型原生 MTP 张量（`supports_native_mtp`）。

- [x] **可选 `speculative_benchmark` 短测阶段**（`src/llama_server.rs`, `src/runner.rs`, `src/llama_client.rs`）
  - **已落地**：探测 `llama-server --help` 的 `--spec-type` / `--model-draft` 支持情况；主套件跑完后对支持 MTP / 草稿模型的候选执行短测（可通过 `--skip-speculative-bench` 跳过），记录加速比 `speedup_x`、`draft_accept_rate`、`vram_delta_gib` 与 `ctx_loaded_speculative`。

- [x] **排行榜与数据导出展示**（`src/export.rs`, `docs/index.html`, `docs/app.js`, `docs/styles.css`）
  - **已落地**：导出 `speculative_benchmark` 并在前端 Decode 列展示 `⚡ X.X×` 角标，展开行可查看投机解码细节。

---

## 五、v2 新增：纯 GPU 显存保护、仅文本评测与 18 类 / 180 题新题库

- [x] **Unsloth 风格预加载显存评估与纯 GPU 强制降级策略**（`src/vram.rs`, `src/llama_server.rs`, `src/runner.rs`, `config.ason`）
  - **已落地**：
    - `max_context_cap` 设为 `32768`，保留 `1 GiB` 显存余量（16 GiB GPU 上限 `15 GiB`），彻底禁止静默部分 CPU offload / GTT 溢出（`allow_partial_offload_fallback: false`）。
    - 自动探测最佳负载阶梯：`32768 (f16)` → `16384 (f16)` → `8192 (f16)` → `8192 (q8_0)` → **放弃测试**，同时结合加载后真实 VRAM 与启动日志检查双重兜底。
    - 超过 15 GiB 上限而放弃的模型写入 `data/vram_skipped_models.ason`，在 `run`、`init-scores`、`refresh-scores`、`export-grading-packets`、`export-leaderboard` 中统一排除。

- [x] **多模态识别与强制仅文本加载（`--no-mmproj`）**（`src/gguf.rs`, `src/discovery.rs`, `src/llama_server.rs`, `docs/`）
  - **已落地**：扫描 GGUF / `mmproj` 元数据，为模型打上 `Vision`、`Audio`、`MTP`、`Thinking`、`Tools` 能力标签；推理时显式禁用视觉/音频投影加载（`--no-mmproj` / `--no-mmproj-auto`），在排行榜页面高亮声明**仅测试文本生成**及模型能力徽章。

- [x] **18 分类 · 3 能力层级 · 180 题 `asmb-v2` 新题库**（`suite/benchmark_suite.ason`, `src/suite.rs`, `docs/`）
  - **已落地**：
    - **基础能力（2 类 × 10 题）**：基本沟通能力 `BC`（明确指令/模糊意图/长句连贯/中文理解）、多轮对话 `MT`。
    - **通用能力与 K12 学科知识（8 类 × 10 题）**：健康与生活常识 `HL`、动植物生物学基础 `BI`、文化艺术历史 `CA`、逻辑推理 `LR`、数学与空间思维 `MS`、经济与金融 `EF`、物理与生活化学 `PC`（物理限力学/运动/电磁/光学；化学限生活常见）、天文与地理 `AG`，全部确保答案窄而明确、易于客观盲评。
    - **专业能力（8 类 × 10 题）**：信息收集整理 `IG`、办公与生产力 `OP`、文件与个人数据 `FO`、系统与应用操作 `OS`、命令行 `CL`（彻底移除 PowerShell）、指令遵循与安全边界 `IS`、Shell/Python 编程 `SP`、网页制作（HTML/CSS/JS） `WD`。
    - 每类严格 2 Easy / 6 Medium / 2 Hard 正态分布，总计 180 题（517 条自动化 pre-checks）。
    - 前端支持 `3 Tiers` / `18 Cats` 视图切换、能力徽章筛选与 3 层级权重滑块。

---

## 验证命令

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -- validate-config
cargo run -- validate-suite
cargo run -- validate-fixtures
```
