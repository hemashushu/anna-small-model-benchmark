(() => {
  "use strict";

  const DATA_URL = "./data/leaderboard.json";

  const TIER_DEFS = [
    {
      id: "basic",
      code: "BASIC",
      shortLabel: "Basic",
      displayName: "Basic Capabilities",
      color: "#2563eb",
    },
    {
      id: "general_knowledge",
      code: "GEN",
      shortLabel: "General",
      displayName: "General & K12 Knowledge",
      color: "#059669",
    },
    {
      id: "professional",
      code: "PROF",
      shortLabel: "Professional",
      displayName: "Professional & Desktop",
      color: "#7c3aed",
    },
  ];

  const state = {
    data: null,
    sortKey: "score",
    sortDir: "desc",
    filterMode: "all",
    capFilters: new Set(),
    search: "",
    speedPrompt: "512",
    viewMode: "table",
    colMode: "tiers",
    lastTileCols: 4,
    weights: {},
    defaultWeights: {},
    expanded: new Set(),
  };

  const els = {
    themeToggle: document.getElementById("theme-toggle"),
    themeIcon: document.getElementById("theme-icon"),
    metaStrip: document.getElementById("meta-strip"),
    textOnlyNotice: document.getElementById("text-only-notice"),
    resultCount: document.getElementById("result-count"),
    leaderboardHint: document.getElementById("leaderboard-hint"),
    searchInput: document.getElementById("search-input"),
    filterButtons: Array.from(document.querySelectorAll("[data-filter]")),
    capFilterButtons: Array.from(document.querySelectorAll("[data-cap-filter]")),
    colModeButtons: Array.from(document.querySelectorAll("[data-col-mode]")),
    viewButtons: Array.from(document.querySelectorAll("[data-view-mode]")),
    speedButtons: Array.from(document.querySelectorAll("[data-speed-prompt]")),
    weightsToggle: document.getElementById("weights-toggle"),
    weightsDrawer: document.getElementById("weights-drawer"),
    weightsGrid: document.getElementById("weights-grid"),
    weightsReset: document.getElementById("weights-reset"),
    customWeightsBadge: document.getElementById("custom-weights-badge"),
    categoryLegend: document.getElementById("category-legend"),
    tableView: document.getElementById("table-view"),
    tilesView: document.getElementById("tiles-view"),
    tableGroupRow: document.getElementById("table-group-row"),
    tableHeaders: document.getElementById("table-headers"),
    leaderboardBody: document.getElementById("leaderboard-body"),
    notesGrid: document.getElementById("notes-grid"),
    hostSummaryCopy: document.getElementById("host-summary-copy"),
    catSpecBody: document.getElementById("cat-spec-body"),
    takeawaysGrid: document.getElementById("takeaways-grid"),
    footerGenerated: document.getElementById("footer-generated"),
  };

  function initTheme() {
    const saved = localStorage.getItem("localdesk_theme");
    const prefersDark =
      window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches;
    const theme = saved || (prefersDark ? "dark" : "light");
    applyTheme(theme);

    els.themeToggle.addEventListener("click", () => {
      const next =
        document.documentElement.getAttribute("data-theme") === "dark"
          ? "light"
          : "dark";
      applyTheme(next);
      localStorage.setItem("localdesk_theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    els.themeIcon.textContent = theme === "dark" ? "☀" : "☾";
  }

  function initViewMode() {
    let savedView = null;
    let savedCols = null;
    try {
      savedView = localStorage.getItem("localdesk_view_mode");
      savedCols = localStorage.getItem("localdesk_col_mode");
    } catch {
      savedView = null;
      savedCols = null;
    }
    applyViewMode(savedView === "tiles" ? "tiles" : "table");
    applyColMode(savedCols === "cats" ? "cats" : "tiers");
  }

  function hasTierGroups() {
    return Boolean(state.data?.categories?.some((c) => Boolean(c.group)));
  }

  function effectiveColMode() {
    if (!hasTierGroups()) return "cats";
    return state.colMode === "cats" ? "cats" : "tiers";
  }

  function applyColMode(mode) {
    state.colMode = mode === "cats" ? "cats" : "tiers";
    els.colModeButtons.forEach((btn) => {
      const active = btn.getAttribute("data-col-mode") === state.colMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function applyViewMode(mode) {
    state.viewMode = mode === "tiles" ? "tiles" : "table";
    els.capFilterButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const cap = btn.getAttribute("data-cap-filter");
        if (state.capFilters.has(cap)) {
          state.capFilters.delete(cap);
          btn.classList.remove("is-active");
          btn.setAttribute("aria-pressed", "false");
        } else {
          state.capFilters.add(cap);
          btn.classList.add("is-active");
          btn.setAttribute("aria-pressed", "true");
        }
        renderTable();
      });
    });

    els.colModeButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-col-mode");
        applyColMode(mode);
        try {
          localStorage.setItem("localdesk_col_mode", state.colMode);
        } catch {
          // ignore storage unavailability
        }
        if (state.colMode === "tiers" && state.sortKey.startsWith("cat:")) {
          state.sortKey = "score";
          state.sortDir = "desc";
        } else if (state.colMode === "cats" && state.sortKey.startsWith("tier:")) {
          state.sortKey = "score";
          state.sortDir = "desc";
        }
        renderCategoryLegend();
        renderTable();
      });
    });

    els.viewButtons.forEach((btn) => {
      const active = btn.getAttribute("data-view-mode") === state.viewMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    if (els.tableView) els.tableView.hidden = state.viewMode !== "table";
    if (els.tilesView) els.tilesView.hidden = state.viewMode !== "tiles";
    if (els.leaderboardHint) {
      els.leaderboardHint.textContent =
        state.viewMode === "tiles"
          ? "Click Score or any category badge to sort · Click any tile to expand VRAM, CPU RAM, context recall & stability"
          : "Click any column header to sort · Click any row to expand VRAM, CPU RAM, context recall & stability";
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatNumber(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    return Number(val).toFixed(digits);
  }

  function formatInt(val) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    return Math.round(Number(val)).toLocaleString("en-US");
  }

  function formatCtx(tokens) {
    if (!tokens) return "—";
    if (tokens >= 1024 && tokens % 1024 === 0) {
      const k = tokens / 1024;
      return k >= 1024 && k % 1024 === 0 ? `${k / 1024}M` : `${k}K`;
    }
    return Number(tokens).toLocaleString("en-US");
  }

  function formatUnixDate(unixSecs) {
    if (!unixSecs) return "";
    const d = new Date(unixSecs * 1000);
    return d.toISOString().slice(0, 10);
  }

  function getSpeed(model, promptLen = state.speedPrompt) {
    return promptLen === "4096" ? model.speed_4096 : model.speed_512;
  }

  function hasCustomWeights() {
    if (!state.data) return false;
    return state.data.categories.some(
      (cat) => Math.abs((state.weights[cat.id] ?? cat.weight) - state.defaultWeights[cat.id]) > 1e-6
    );
  }

  function computeModelWeightedScore(model) {
    const maxPerTask = state.data.max_score_per_task || 5.0;
    let totalWeight = 0;
    let weightedSum = 0;
    for (const cat of state.data.categories) {
      const w = Number(state.weights[cat.id] ?? cat.weight);
      totalWeight += w;
      const cs = model.category_scores[cat.id];
      const mean = cs ? cs.mean_score : 0;
      weightedSum += mean * w;
    }
    const maxWeighted = maxPerTask * totalWeight;
    const avg = totalWeight > 0 ? weightedSum / totalWeight : 0;
    const pct = maxWeighted > 0 ? (weightedSum / maxWeighted) * 100 : 0;
    return { weightedSum, maxWeighted, avg, pct };
  }

  function computeModelGroupScores(model) {
    const out = {};
    for (const tier of TIER_DEFS) {
      let totalW = 0;
      let weightedSum = 0;
      let count = 0;
      for (const cat of state.data.categories) {
        if (cat.group !== tier.id) continue;
        count += 1;
        const w = Number(state.weights[cat.id] ?? cat.weight);
        totalW += w;
        const cs = model.category_scores?.[cat.id];
        const mean = cs ? cs.mean_score : 0;
        weightedSum += mean * w;
      }
      const mean = totalW > 0
        ? weightedSum / totalW
        : (model.group_scores?.[tier.id]?.weighted_average_score ?? 0);
      out[tier.id] = {
        mean_score: mean,
        normalized_pct: (mean / (state.data.max_score_per_task || 5.0)) * 100,
        category_count: count,
      };
    }
    return out;
  }

  function buildComputedModels() {
    const computed = state.data.models.map((m) => {
      const live = computeModelWeightedScore(m);
      const liveGroups = computeModelGroupScores(m);
      return {
        ...m,
        liveScore: live.weightedSum,
        liveMax: live.maxWeighted,
        liveAvg: live.avg,
        livePct: live.pct,
        liveGroups,
      };
    });

    computed.sort((a, b) => {
      if (b.liveScore !== a.liveScore) return b.liveScore - a.liveScore;
      return a.model_id.localeCompare(b.model_id);
    });
    computed.forEach((m, idx) => {
      m.liveRank = idx + 1;
    });
    return computed;
  }

  function hasMtpCapability(model) {
    const c = model.capabilities || {};
    return Boolean(c.supports_native_mtp || c.has_draft_model);
  }

  function hasReasoningCapability(model) {
    const c = model.capabilities || {};
    return Boolean(c.supports_reasoning || model.thinking_enabled);
  }

  function hasToolCapability(model) {
    const c = model.capabilities || {};
    return Boolean(c.supports_tool_calling);
  }

  function passesFilter(model) {
    if (state.filterMode === "vram4") {
      if (model.vram_peak_gib === null || model.vram_peak_gib > 4.0) return false;
    } else if (state.filterMode === "vram8") {
      if (model.vram_peak_gib === null || model.vram_peak_gib > 8.0) return false;
    } else if (state.filterMode === "vram12") {
      if (model.vram_peak_gib === null || model.vram_peak_gib > 12.0) return false;
    } else if (state.filterMode === "moe") {
      if (!model.is_moe) return false;
    } else if (state.filterMode === "dense") {
      if (model.is_moe) return false;
    }

    const caps = model.capabilities || {};
    if (state.capFilters.has("vision") && !caps.has_vision) return false;
    if (state.capFilters.has("mtp") && !hasMtpCapability(model)) return false;
    if (state.capFilters.has("thinking") && !hasReasoningCapability(model)) return false;
    if (state.capFilters.has("tools") && !hasToolCapability(model)) return false;

    const q = state.search.trim().toLowerCase();
    if (!q) return true;
    const hay = `${model.model_id} ${model.display_name} ${model.quantization} ${model.publisher} ${model.architecture || ""}`.toLowerCase();
    return hay.includes(q);
  }

  function getSortValue(model, key) {
    if (key === "rank") return model.liveRank;
    if (key === "model") return model.display_name.toLowerCase();
    if (key === "score") return model.liveScore;
    if (key === "params") return model.params_b;
    if (key === "prefill") return getSpeed(model)?.prefill_tok_per_sec ?? null;
    if (key === "decode") return getSpeed(model)?.decode_tok_per_sec ?? null;
    if (key === "ttft") return getSpeed(model)?.ttft_ms ?? null;
    if (key === "load_time") return model.load_time_ms ?? null;
    if (key === "fail_timeout") return model.stability?.timeout_count ?? null;
    if (key === "fail_loop") return model.stability?.loop_interruption_count ?? null;
    if (key === "fail_max_turns") return model.stability?.max_turns_reached_count ?? null;
    if (key.startsWith("tier:")) {
      const tierId = key.slice(5);
      return model.liveGroups?.[tierId]?.mean_score ?? null;
    }
    if (key.startsWith("cat:")) {
      const catId = key.slice(4);
      return model.category_scores[catId]?.mean_score ?? null;
    }
    return model.liveScore;
  }

  function sortModels(list) {
    const dir = state.sortDir === "asc" ? 1 : -1;
    return list.slice().sort((a, b) => {
      const va = getSortValue(a, state.sortKey);
      const vb = getSortValue(b, state.sortKey);

      const aNull = va === null || va === undefined;
      const bNull = vb === null || vb === undefined;
      if (aNull && bNull) return a.liveRank - b.liveRank;
      if (aNull) return 1;
      if (bNull) return -1;

      if (typeof va === "string" && typeof vb === "string") {
        const cmp = va.localeCompare(vb);
        return cmp !== 0 ? cmp * dir : a.liveRank - b.liveRank;
      }
      if (va !== vb) return (va - vb) * dir;
      return a.liveRank - b.liveRank;
    });
  }

  function defaultDirForKey(key) {
    if (
      key === "rank" ||
      key === "model" ||
      key === "ttft" ||
      key === "load_time" ||
      key === "fail_timeout" ||
      key === "fail_loop" ||
      key === "fail_max_turns"
    ) {
      return "asc";
    }
    return "desc";
  }

  function handleSort(key) {
    if (state.sortKey === key) {
      state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
    } else {
      state.sortKey = key;
      state.sortDir = defaultDirForKey(key);
    }
    renderTable();
    renderCategoryLegend();
  }

  function scoreTileClass(score) {
    if (score >= 4.5) return "tier-5";
    if (score >= 4.0) return "tier-4";
    if (score >= 3.2) return "tier-3";
    if (score >= 2.5) return "tier-2";
    return "tier-1";
  }

  function overallTileTierClass(pct) {
    if (pct >= 85) return "tile-tier-5";
    if (pct >= 75) return "tile-tier-4";
    if (pct >= 65) return "tile-tier-3";
    if (pct >= 50) return "tile-tier-2";
    return "tile-tier-1";
  }

  function renderMetaStrip() {
    const d = state.data;
    const hp = d.host_profile || {};
    const vramHost = hp.vram_total_gib
      ? `${hp.vram_total_gib.toFixed(0)} GiB VRAM`
      : "16 GiB VRAM";
    const ramHost = hp.ram_total_gib
      ? `${hp.ram_total_gib.toFixed(1)} GiB RAM`
      : "32 GiB RAM";
    const reviewed =
      (d.grading_summary.rubric_reviewed || 0) + (d.grading_summary.manual || 0);
    const totalEntries = d.grading_summary.total_entries || 0;
    const vramSkipped = hp.vram_skipped_count || 0;
    const reserveGib = hp.vram_reserve_gib !== undefined ? hp.vram_reserve_gib : 1.0;

    const pills = [
      `<strong>${d.models.length}</strong> Evaluated Models`,
      `<strong>${d.total_tasks}</strong> Sandboxed Tasks`,
      `<strong>${d.categories.length}</strong> Categories (<strong>3</strong> Tiers)`,
      `Text-Only Evaluation (<strong>--no-mmproj</strong>)`,
      `Blind Rubric-Reviewed (<strong>${reviewed.toLocaleString()}/${totalEntries.toLocaleString()}</strong>)`,
      `Ref Host: <strong>AMD RX 6800 (${vramHost}, ${reserveGib.toFixed(0)} GiB reserve)</strong>`,
    ];
    if (vramSkipped > 0) {
      pills.push(`<strong>${vramSkipped}</strong> Excluded (&gt; ${(hp.vram_total_gib || 16) - reserveGib} GiB VRAM)`);
    }

    els.metaStrip.innerHTML = pills
      .map((html) => `<span class="meta-pill">${html}</span>`)
      .join("");

    if (els.hostSummaryCopy && d.host_profile) {
      const kvFallback = hp.kv_cache_fallback_type_k || "q8_0";
      els.hostSummaryCopy.textContent =
        `Speed micro-benchmarks (512p / 4Kp), optional MTP/draft speculative speedup, VRAM & CPU RAM peaks, ` +
        `and 8K/16K/32K long-context recall probes were measured on a ${vramHost} / ${ramHost} Linux host ` +
        `(KV cache ${hp.kv_cache_type_k || "f16"}, fallback ${kvFallback}, max context ${formatCtx(hp.max_context_cap)}, ` +
        `${reserveGib.toFixed(1)} GiB VRAM reserve, strict pure-GPU).`;
    }
    if (els.footerGenerated) {
      els.footerGenerated.textContent = `Suite ${d.suite_id} · Exported ${formatUnixDate(d.generated_at_unix_secs)}`;
    }
  }

  function renderWeightsDrawer() {
    const hasGroups = hasTierGroups();
    if (!hasGroups) {
      els.weightsGrid.className = "weights-grid";
      els.weightsGrid.innerHTML = state.data.categories
        .map((cat) => renderWeightItemHtml(cat))
        .join("");
    } else {
      els.weightsGrid.className = "weights-groups";
      els.weightsGrid.innerHTML = TIER_DEFS.map((tier) => {
        const tierCats = state.data.categories.filter((c) => c.group === tier.id);
        if (tierCats.length === 0) return "";
        const totalTierW = tierCats.reduce(
          (acc, c) => acc + Number(state.weights[c.id] ?? c.weight),
          0
        );
        return `
          <div class="weights-group">
            <div class="weights-group-head">
              <span>${escapeHtml(tier.displayName)} (${tierCats.length} categories)</span>
              <span data-tier-weight="${escapeHtml(tier.id)}">Sum ${totalTierW.toFixed(1)}×</span>
            </div>
            <div class="weights-grid">
              ${tierCats.map((cat) => renderWeightItemHtml(cat)).join("")}
            </div>
          </div>
        `;
      }).join("");
    }

    els.weightsGrid.querySelectorAll("[data-weight-slider]").forEach((slider) => {
      slider.addEventListener("input", (e) => {
        const id = e.target.getAttribute("data-weight-slider");
        const val = parseFloat(e.target.value);
        state.weights[id] = val;
        const valEl = els.weightsGrid.querySelector(`[data-weight-val="${id}"]`);
        if (valEl) valEl.textContent = `${val.toFixed(1)}×`;
        for (const tier of TIER_DEFS) {
          const sumEl = els.weightsGrid.querySelector(`[data-tier-weight="${tier.id}"]`);
          if (sumEl) {
            const sum = state.data.categories
              .filter((c) => c.group === tier.id)
              .reduce((acc, c) => acc + Number(state.weights[c.id] ?? c.weight), 0);
            sumEl.textContent = `Sum ${sum.toFixed(1)}×`;
          }
        }
        els.customWeightsBadge.hidden = !hasCustomWeights();
        renderTable();
        renderCategoryLegend();
      });
    });
  }

  function renderWeightItemHtml(cat) {
    const w = Number(state.weights[cat.id] ?? cat.weight);
    return `
      <label class="weight-item">
        <span class="weight-item-top">
          <span class="weight-item-label">
            <span class="cat-swatch" style="background:${escapeHtml(cat.color)}"></span>
            <span>${escapeHtml(cat.code)} · ${escapeHtml(cat.display_name)}</span>
          </span>
          <span class="weight-item-val" data-weight-val="${escapeHtml(cat.id)}">${w.toFixed(1)}×</span>
        </span>
        <input
          type="range"
          min="0"
          max="3"
          step="0.1"
          value="${w.toFixed(1)}"
          data-weight-slider="${escapeHtml(cat.id)}"
        />
      </label>
    `;
  }

  function renderCategoryLegend() {
    const scoreChip =
      state.viewMode === "tiles"
        ? `
          <button
            type="button"
            class="legend-item ${state.sortKey === "score" || state.sortKey === "rank" ? "is-sorted" : ""}"
            data-legend-sort="score"
            title="Sort by overall weighted score (0–100)"
          >
            <span class="legend-code">SCORE</span>
            <span>Overall</span>
          </button>
        `
        : "";

    if (state.viewMode === "table" && effectiveColMode() === "tiers") {
      els.categoryLegend.innerHTML =
        TIER_DEFS.map((tier) => {
          const key = `tier:${tier.id}`;
          const active = state.sortKey === key;
          const catCount = state.data.categories.filter((c) => c.group === tier.id).length;
          return `
            <button
              type="button"
              class="legend-item ${active ? "is-sorted" : ""}"
              data-legend-sort="${escapeHtml(key)}"
              title="Sort by ${escapeHtml(tier.displayName)} weighted mean (${catCount} categories)"
            >
              <span class="cat-swatch" style="background:${escapeHtml(tier.color)}"></span>
              <span class="legend-code">${escapeHtml(tier.code)}</span>
              <span>${escapeHtml(tier.displayName)}</span>
              <span class="legend-weight">(${catCount} cats)</span>
            </button>
          `;
        }).join("") +
        `<span class="legend-item" style="cursor:default;opacity:0.85;">Switch Cols → 18 Cats or expand any row to inspect all ${state.data.categories.length} categories</span>`;
    } else {
      els.categoryLegend.innerHTML =
        scoreChip +
        state.data.categories
          .map((cat) => {
            const key = `cat:${cat.id}`;
            const active = state.sortKey === key;
            const w = Number(state.weights[cat.id] ?? cat.weight);
            return `
              <button
                type="button"
                class="legend-item ${active ? "is-sorted" : ""}"
                data-legend-sort="${escapeHtml(key)}"
                title="${escapeHtml(cat.description)}"
              >
                <span class="cat-swatch" style="background:${escapeHtml(cat.color)}"></span>
                <span class="legend-code">${escapeHtml(cat.code)}</span>
                <span>${escapeHtml(cat.display_name)}</span>
                <span class="legend-weight">(${w.toFixed(1)}×)</span>
              </button>
            `;
          })
          .join("");
    }

    els.categoryLegend.querySelectorAll("[data-legend-sort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        handleSort(btn.getAttribute("data-legend-sort"));
      });
    });
  }

  function totalTableCols() {
    const middleCols =
      effectiveColMode() === "tiers" ? TIER_DEFS.length : state.data.categories.length;
    return 3 + middleCols + 5 + 3;
  }

  function buildHeaders() {
    const speedLabel = state.speedPrompt === "4096" ? "4Kp" : "512p";
    const colMode = effectiveColMode();

    const middleHeaders =
      colMode === "tiers"
        ? TIER_DEFS.map((tier) => ({
            key: `tier:${tier.id}`,
            code: tier.code,
            color: tier.color,
            cls: "th-cat",
            title: `${tier.displayName} weighted mean score (0–5)`,
          }))
        : state.data.categories.map((cat) => ({
            key: `cat:${cat.id}`,
            code: cat.code,
            color: cat.color,
            cls: "th-cat",
            title: `${cat.display_name} (weight ${(state.weights[cat.id] ?? cat.weight).toFixed(1)}×)`,
          }));

    if (els.tableGroupRow) {
      els.tableGroupRow.innerHTML = `
        <th colspan="3" class="group-cap">Model &amp; Weighted Capability</th>
        <th colspan="${middleHeaders.length}" class="group-cats">
          ${colMode === "tiers" ? "Capability Tiers (0–5)" : `Category Mean Scores (${state.data.categories.length} Categories, 0–5)`}
        </th>
        <th colspan="5" class="group-runtime group-divider">
          Specs &amp; Speed <span class="unweighted-tag">(Unweighted)</span>
        </th>
        <th colspan="3" class="group-failures group-divider">
          Task Failures
        </th>
      `;
    }

    const cols = [
      { key: "rank", label: "#", cls: "th-rank", title: "Rank under current category weights" },
      { key: "model", label: "Model", cls: "th-model", title: "Model display name, quantization & capabilities" },
      { key: "score", label: "Score", cls: "th-num", title: "Weighted capability score (0–100 scale; default ranking)" },
      ...middleHeaders,
      {
        key: "params",
        label: "Params",
        cls: "th-num col-divider",
        title: "Parameter count (billions) & GGUF disk size",
      },
      {
        key: "prefill",
        label: "Prefill",
        cls: "th-num",
        title: `Prompt processing throughput (${speedLabel} micro-benchmark, tok/s)`,
      },
      {
        key: "decode",
        label: "Decode",
        cls: "th-num",
        title: `Token generation speed (${speedLabel} micro-benchmark, tok/s;⚡ shows speculative speedup if tested)`,
      },
      {
        key: "ttft",
        label: "TTFT",
        cls: "th-num",
        title: `Time To First Token (${speedLabel} micro-benchmark, ms)`,
      },
      {
        key: "load_time",
        label: "Load",
        cls: "th-num",
        title: "Model cold load time into VRAM (seconds)",
      },
      {
        key: "fail_timeout",
        label: "Timeout",
        cls: "th-num th-fail col-divider",
        title: "Tasks aborted by per-turn or per-task timeout (lower is better)",
      },
      {
        key: "fail_loop",
        label: "Loop",
        cls: "th-num th-fail",
        title: "Tasks interrupted by repetition or tool-call loop guard (lower is better)",
      },
      {
        key: "fail_max_turns",
        label: "MaxTurns",
        cls: "th-num th-fail",
        title: "Tasks reaching max_turns_per_task without a final response (lower is better)",
      },
    ];

    els.tableHeaders.innerHTML = cols
      .map((col) => {
        const sorted = state.sortKey === col.key;
        const arrow = sorted ? (state.sortDir === "desc" ? "▼" : "▲") : "";
        if (col.code) {
          return `
            <th class="${col.cls} ${sorted ? "is-sorted" : ""}" title="${escapeHtml(col.title)}">
              <button type="button" class="sort-btn" data-sort="${escapeHtml(col.key)}">
                <span class="cat-head-badge">
                  <span class="cat-swatch" style="background:${escapeHtml(col.color)}"></span>
                  <span>${escapeHtml(col.code)}</span>
                </span>
                <span class="sort-arrow">${arrow}</span>
              </button>
            </th>
          `;
        }
        return `
          <th class="${col.cls} ${sorted ? "is-sorted" : ""}" title="${escapeHtml(col.title)}">
            <button type="button" class="sort-btn" data-sort="${escapeHtml(col.key)}">
              <span>${escapeHtml(col.label)}</span>
              ${arrow ? `<span class="sort-arrow">${arrow}</span>` : ""}
            </button>
          </th>
        `;
      })
      .join("");

    els.tableHeaders.querySelectorAll("[data-sort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        handleSort(btn.getAttribute("data-sort"));
      });
    });
  }

  function renderCapabilityBadgesHtml(model) {
    const caps = model.capabilities || {};
    const badges = [];
    if (caps.has_vision) {
      badges.push(
        `<span class="cap-pill cap-vision" title="Vision encoder detected (mmproj intentionally skipped via --no-mmproj; benchmark evaluates text-only)">Vision</span>`
      );
    }
    if (caps.has_audio) {
      badges.push(
        `<span class="cap-pill cap-audio" title="Audio modality detected (mmproj intentionally skipped; benchmark evaluates text-only)">Audio</span>`
      );
    }
    if (hasMtpCapability(model)) {
      const tip = caps.supports_native_mtp
        ? "Native MTP speculative decoding supported"
        : "Paired draft / DFlash speculative model detected";
      badges.push(`<span class="cap-pill cap-mtp" title="${tip}">MTP</span>`);
    }
    if (hasReasoningCapability(model)) {
      badges.push(
        `<span class="cap-pill cap-thinking" title="Reasoning / thinking traces supported${model.thinking_enabled ? " (enabled)" : ""}">Thinking</span>`
      );
    }
    if (hasToolCapability(model)) {
      badges.push(
        `<span class="cap-pill cap-tools" title="Native tool-calling / function-calling template supported">Tools</span>`
      );
    }
    if (model.ctx_downgraded || model.kv_cache_downgraded) {
      const parts = [];
      if (model.ctx_downgraded && model.ctx_loaded) parts.push(formatCtx(model.ctx_loaded));
      if (model.kv_cache_downgraded) parts.push(model.kv_cache || "q8_0");
      badges.push(
        `<span class="ctx-warn-pill" title="Downgraded by VRAM guard to fit pure GPU with 1 GiB reserve">${escapeHtml(parts.join(" ") || "VRAM-Adj")}</span>`
      );
    }
    return badges.length > 0 ? `<span class="cap-badges">${badges.join("")}</span>` : "";
  }

  function renderDetailCardsHtml(model) {
    const notesMap = new Map(
      (state.data.special_notes || []).map((n) => [n.id, n])
    );
    const vramHost = state.data.host_profile?.vram_total_gib || 16.0;
    const vramPct =
      model.vram_peak_gib !== null
        ? Math.min(100, (model.vram_peak_gib / vramHost) * 100)
        : 0;
    const vramFillCls =
      vramPct >= 95 ? "is-danger" : vramPct >= 80 ? "is-warn" : "";

    const recalls = [
      { label: "8K Context", val: model.context_recall?.recall_8k },
      { label: "16K Context", val: model.context_recall?.recall_16k },
      { label: "32K Context", val: model.context_recall?.recall_32k },
    ];

    const s512 = model.speed_512;
    const s4k = model.speed_4096;
    const st = model.stability;
    const spec = model.speculative_benchmark;
    const caps = model.capabilities || {};

    const matchingNotes = (model.note_ids || [])
      .map((id) => notesMap.get(id))
      .filter(Boolean);

    const modalitiesList = [];
    if (caps.has_vision) modalitiesList.push("Vision (mmproj disabled)");
    if (caps.has_audio) modalitiesList.push("Audio (disabled)");
    for (const om of caps.other_modalities || []) {
      modalitiesList.push(`${om} (disabled)`);
    }
    const modalitySummary =
      modalitiesList.length > 0 ? modalitiesList.join(", ") : "Text-only";

    const specLine = spec
      ? spec.skipped_reason
        ? `Skipped (${spec.skipped_reason})`
        : `${spec.decode_tok_per_sec?.toFixed(1) ?? "—"} t/s (${spec.speedup_x ? `${spec.speedup_x.toFixed(2)}×` : "—"}, ${spec.mode}${spec.draft_accept_rate !== null && spec.draft_accept_rate !== undefined ? `, accept ${(spec.draft_accept_rate * 100).toFixed(0)}%` : ""})`
      : null;

    const categoryBreakdownHtml = hasTierGroups()
      ? `
          <div class="detail-cat-breakdown">
            <h4>Category Breakdown (${state.data.categories.length} Categories · Mean 0–5)</h4>
            <div class="detail-cat-groups">
              ${TIER_DEFS.map((tier) => {
                const cats = state.data.categories.filter((c) => c.group === tier.id);
                if (cats.length === 0) return "";
                const tierScore = model.liveGroups?.[tier.id]?.mean_score ?? 0;
                return `
                  <div class="detail-cat-group">
                    <div class="detail-cat-group-title">
                      <span class="cat-swatch" style="background:${escapeHtml(tier.color)}"></span>
                      ${escapeHtml(tier.displayName)} · <strong>${tierScore.toFixed(2)}/5</strong>
                    </div>
                    <div class="detail-cat-chips">
                      ${cats
                        .map((cat) => {
                          const val = model.category_scores?.[cat.id]?.mean_score ?? 0;
                          return `
                            <span class="tile-detail-cat" title="${escapeHtml(cat.display_name)}: ${val.toFixed(2)}/5 (weight ${(state.weights[cat.id] ?? cat.weight).toFixed(1)}×)">
                              <span class="tile-detail-cat-code">${escapeHtml(cat.code)}</span>
                              <span class="cat-box ${scoreTileClass(val)}">${val.toFixed(1)}</span>
                            </span>
                          `;
                        })
                        .join("")}
                    </div>
                  </div>
                `;
              }).join("")}
            </div>
          </div>
        `
      : "";

    return `
          <div class="detail-grid">
            <div class="detail-card">
              <h4>Memory &amp; Context</h4>
              <div class="bar-block">
                <div class="bar-top">
                  <span class="kv-label">Peak VRAM (Host ${vramHost.toFixed(0)} GiB)</span>
                  <span class="kv-val">${model.vram_peak_gib !== null ? `${model.vram_peak_gib.toFixed(1)} GiB` : "—"}</span>
                </div>
                <div class="bar-track">
                  <div class="bar-fill ${vramFillCls}" style="width:${vramPct.toFixed(1)}%"></div>
                </div>
              </div>
              <div class="kv-list">
                <div class="kv-row">
                  <span class="kv-label">Idle Loaded VRAM</span>
                  <span class="kv-val">${model.vram_idle_gib !== null ? `${model.vram_idle_gib.toFixed(1)} GiB` : "—"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Peak Server RSS (CPU RAM)</span>
                  <span class="kv-val">${model.server_rss_peak_gib !== null ? `${model.server_rss_peak_gib.toFixed(1)} GiB` : "—"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Loaded / Declared Ctx</span>
                  <span class="kv-val">${formatCtx(model.ctx_loaded)} / ${formatCtx(model.ctx_declared)}${model.ctx_downgraded ? " (VRAM-adj)" : ""}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Offload · KV Cache</span>
                  <span class="kv-val">${escapeHtml(model.offload_mode || "—")} · ${escapeHtml(model.kv_cache)}${model.kv_cache_downgraded ? " (Q8 fallback)" : ""}</span>
                </div>
              </div>
            </div>

            <div class="detail-card">
              <h4>Long-Context Effective Recall</h4>
              ${recalls
                .map((r) => {
                  const pct = r.val !== null && r.val !== undefined ? r.val * 100 : null;
                  const fillCls =
                    pct === null ? "" : pct >= 85 ? "is-good" : pct >= 60 ? "is-warn" : "is-danger";
                  return `
                    <div class="bar-block">
                      <div class="bar-top">
                        <span class="kv-label">${r.label}</span>
                        <span class="kv-val">${pct !== null ? `${pct.toFixed(0)}%` : "—"}</span>
                      </div>
                      <div class="bar-track">
                        <div class="bar-fill ${fillCls}" style="width:${pct !== null ? pct.toFixed(1) : 0}%"></div>
                      </div>
                    </div>
                  `;
                })
                .join("")}
              <div class="kv-list">
                <div class="kv-row">
                  <span class="kv-label">Mean Recall (8K–32K)</span>
                  <span class="kv-val">${model.context_recall?.mean_recall !== null && model.context_recall?.mean_recall !== undefined ? `${(model.context_recall.mean_recall * 100).toFixed(1)}%` : "—"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Architecture</span>
                  <span class="kv-val">${escapeHtml(model.architecture || "—")}${model.is_moe ? ` (${model.expert_used_count || "?"}/${model.expert_count || "?"} MoE)` : ""}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Modalities (Text-Only Run)</span>
                  <span class="kv-val">${escapeHtml(modalitySummary)}</span>
                </div>
              </div>
            </div>

            <div class="detail-card">
              <h4>Speed, MTP &amp; Tool Runtime</h4>
              <div class="kv-list">
                <div class="kv-row">
                  <span class="kv-label">512p Prefill / Decode</span>
                  <span class="kv-val">${s512 ? `${formatInt(s512.prefill_tok_per_sec)} / ${formatNumber(s512.decode_tok_per_sec, 1)} t/s` : "—"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">512p TTFT</span>
                  <span class="kv-val">${s512?.ttft_ms ? `${formatInt(s512.ttft_ms)} ms` : "—"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">4Kp Prefill / Decode</span>
                  <span class="kv-val">${s4k ? `${formatInt(s4k.prefill_tok_per_sec)} / ${formatNumber(s4k.decode_tok_per_sec, 1)} t/s` : "—"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">4Kp TTFT</span>
                  <span class="kv-val">${s4k?.ttft_ms ? `${formatInt(s4k.ttft_ms)} ms` : "—"}</span>
                </div>
                ${specLine ? `
                <div class="kv-row">
                  <span class="kv-label">Speculative (MTP / Draft)</span>
                  <span class="kv-val">${escapeHtml(specLine)}</span>
                </div>
                ` : ""}
                <div class="kv-row">
                  <span class="kv-label">Tool Calling · Thinking</span>
                  <span class="kv-val">${escapeHtml(model.tool_calling_mode || "—")} · ${hasReasoningCapability(model) ? (model.thinking_enabled ? "On" : "Supported") : "Off"}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">llama.cpp Build</span>
                  <span class="kv-val" title="${escapeHtml(model.llama_server_version || "")}">${escapeHtml(shortEngineVersion(model.llama_server_version))}</span>
                </div>
              </div>
            </div>

            <div class="detail-card">
              <h4>Stability &amp; Model Notes</h4>
              <div class="kv-list">
                <div class="kv-row">
                  <span class="kv-label">Tasks Completed</span>
                  <span class="kv-val">${st.tasks_completed} / ${st.tasks_attempted}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Timeouts · Server Errors</span>
                  <span class="kv-val">${st.timeout_count} · ${st.server_error_count}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Loop Guards · Max Turns</span>
                  <span class="kv-val">${st.loop_interruption_count} · ${st.max_turns_reached_count}</span>
                </div>
                <div class="kv-row">
                  <span class="kv-label">Malformed Tool Calls</span>
                  <span class="kv-val">${st.malformed_tool_call_count}</span>
                </div>
              </div>
              ${matchingNotes
                .map(
                  (n) => `
                    <div class="detail-note-box ${n.severity === "warning" ? "" : "is-info"}">
                      <strong>${escapeHtml(n.title)}:</strong> ${escapeHtml(n.summary)}
                    </div>
                  `
                )
                .join("")}
            </div>
          </div>
          ${categoryBreakdownHtml}
    `;
  }

  function renderDetailPanel(model) {
    return `
      <tr class="detail-row">
        <td colspan="${totalTableCols()}">
          ${renderDetailCardsHtml(model)}
        </td>
      </tr>
    `;
  }

  function shortEngineVersion(raw) {
    if (!raw) return "—";
    const buildMatch = raw.match(/build\s+(\d+)|\bb(\d{4,}[a-z0-9-]*)/i);
    if (buildMatch) return buildMatch[1] ? `b${buildMatch[1]}` : `b${buildMatch[2]}`;
    const verMatch = raw.match(/version:\s*([^\s(]+)/i);
    if (verMatch) return verMatch[1];
    return raw.length > 26 ? `${raw.slice(0, 26)}…` : raw;
  }

  function getTileColumns() {
    const w = window.innerWidth || 1280;
    if (w <= 540) return 1;
    if (w <= 860) return 2;
    if (w <= 1180) return 3;
    return 4;
  }

  function renderTiles(sorted) {
    if (!els.tilesView) return;
    if (sorted.length === 0) {
      els.tilesView.innerHTML = `
        <div class="tiles-empty">No models match the active search or hardware filter.</div>
      `;
      return;
    }

    const cols = getTileColumns();
    state.lastTileCols = cols;
    const activeCat = state.sortKey.startsWith("cat:")
      ? state.data.categories.find((c) => `cat:${c.id}` === state.sortKey)
      : null;

    const html = [];
    for (let start = 0; start < sorted.length; start += cols) {
      const rowSlice = sorted.slice(start, start + cols);
      const expandedInRow = [];

      for (const m of rowSlice) {
        const expanded = state.expanded.has(m.model_id);
        if (expanded) expandedInRow.push(m);
        const hasNote = (m.note_ids || []).length > 0;
        const topCls = m.liveRank <= 3 ? `is-top-${m.liveRank}` : "";
        const rankCls = m.liveRank <= 3 ? `rank-${m.liveRank}` : "";
        const tierCls = overallTileTierClass(m.livePct);
        const pctWidth = Math.min(100, Math.max(0, m.livePct)).toFixed(1);
        const catVal = activeCat ? (m.category_scores[activeCat.id]?.mean_score ?? 0) : null;

        html.push(`
          <article
            class="model-tile ${tierCls} ${expanded ? "is-expanded" : ""} ${topCls}"
            data-model-id="${escapeHtml(m.model_id)}"
            role="button"
            tabindex="0"
            aria-expanded="${expanded}"
            title="${escapeHtml(m.model_id)} — Click to expand details"
          >
            <div class="tile-rank">
              <span class="tile-rank-num ${rankCls}">${m.liveRank}</span>
            </div>
            <div class="tile-info">
              <div class="tile-subtop">
                <span>${escapeHtml(m.publisher)}/</span>
                ${hasNote ? `<span class="note-indicator" title="See Special Model Notes below">i</span>` : ""}
              </div>
              <div class="tile-name">${escapeHtml(m.display_name)}</div>
              <div class="tile-meta">
                <span class="quant-pill">${escapeHtml(m.quantization)}</span>
                <span class="arch-tag">${m.is_moe ? "MoE" : "Dense"}</span>
                ${renderCapabilityBadgesHtml(m)}
              </div>
            </div>
            <div class="tile-score">
              <div class="score-main">${m.livePct.toFixed(1)}</div>
              <div class="tile-score-bar" aria-hidden="true">
                <div class="tile-score-fill" style="width:${pctWidth}%"></div>
              </div>
              ${activeCat ? `<div class="tile-sort-sub">${escapeHtml(activeCat.code)} ${catVal.toFixed(1)}</div>` : ""}
            </div>
          </article>
        `);
      }

      for (const m of expandedInRow) {
        const catPills = state.data.categories
          .map((cat) => {
            const val = m.category_scores[cat.id]?.mean_score ?? 0;
            return `
              <span class="tile-detail-cat" title="${escapeHtml(cat.display_name)}: ${val.toFixed(2)}/5">
                <span class="tile-detail-cat-code">${escapeHtml(cat.code)}</span>
                <span class="cat-box ${scoreTileClass(val)}">${val.toFixed(1)}</span>
              </span>
            `;
          })
          .join("");

        html.push(`
          <div class="tile-detail-panel" data-detail-for="${escapeHtml(m.model_id)}">
            <div class="tile-detail-head">
              <div class="tile-detail-title">
                <span class="rank-num ${m.liveRank <= 3 ? `rank-${m.liveRank}` : ""}">#${m.liveRank}</span>
                <strong>${escapeHtml(m.publisher)}/${escapeHtml(m.display_name)}</strong>
                <span class="quant-pill">${escapeHtml(m.quantization)}</span>
                <span class="score-sub">${m.livePct.toFixed(1)}/100 · ${m.liveScore.toFixed(2)}/${m.liveMax.toFixed(1)} (${m.liveAvg.toFixed(2)}/5)</span>
              </div>
              <div class="tile-detail-cats">${catPills}</div>
              <button
                type="button"
                class="btn btn-ghost btn-sm tile-close-btn"
                data-close-tile="${escapeHtml(m.model_id)}"
                aria-label="Close details"
              >✕</button>
            </div>
            ${renderDetailCardsHtml(m)}
          </div>
        `);
      }
    }

    els.tilesView.innerHTML = html.join("");

    els.tilesView.querySelectorAll(".model-tile").forEach((tile) => {
      const toggle = () => {
        const id = tile.getAttribute("data-model-id");
        if (state.expanded.has(id)) state.expanded.delete(id);
        else state.expanded.add(id);
        renderTable();
      };
      tile.addEventListener("click", toggle);
      tile.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggle();
        }
      });
    });

    els.tilesView.querySelectorAll("[data-close-tile]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = btn.getAttribute("data-close-tile");
        state.expanded.delete(id);
        renderTable();
      });
    });
  }

  function renderFailCellHtml(count, sortKey, label, attempted, isFirst) {
    const cls = `cell-num cell-fail ${isFirst ? "col-divider" : ""} ${state.sortKey === sortKey ? "is-sorted" : ""}`;
    if (count === null || count === undefined) {
      return `<td class="${cls}"><span class="metric-missing">—</span></td>`;
    }
    const sevCls = count === 0 ? "fail-zero" : count < 5 ? "fail-warn" : "fail-danger";
    const tip = `${label}: ${count}${attempted ? ` / ${attempted} tasks` : ""}`;
    return `<td class="${cls}" title="${escapeHtml(tip)}"><span class="fail-count ${sevCls}">${count}</span></td>`;
  }

  function renderTable() {
    buildHeaders();
    const computed = buildComputedModels();
    const filtered = computed.filter(passesFilter);
    const sorted = sortModels(filtered);

    els.resultCount.textContent =
      filtered.length === computed.length
        ? `Showing all ${computed.length} models`
        : `Showing ${filtered.length} of ${computed.length} models`;

    if (state.viewMode === "tiles") {
      renderTiles(sorted);
      return;
    }

    if (sorted.length === 0) {
      els.leaderboardBody.innerHTML = `
        <tr>
          <td colspan="${totalTableCols()}" class="empty-cell">No models match the active search or hardware filter.</td>
        </tr>
      `;
      return;
    }

    const sortCol = state.sortKey;
    const colMode = effectiveColMode();
    const html = [];

    for (const m of sorted) {
      const expanded = state.expanded.has(m.model_id);
      const speed = getSpeed(m);
      const ttftMs = speed?.ttft_ms ?? null;
      const slowTtft = ttftMs !== null && ttftMs >= 10000;
      const hasNote = (m.note_ids || []).length > 0;
      const spec = m.speculative_benchmark;
      const specPill =
        spec && !spec.skipped_reason && spec.speedup_x
          ? `<div class="spec-pill" title="Speculative decoding (${escapeHtml(spec.mode)}): ${spec.decode_tok_per_sec?.toFixed(1) ?? "—"} tok/s (${spec.speedup_x.toFixed(2)}×)">⚡ ${spec.speedup_x.toFixed(2)}×</div>`
          : "";

      const middleCells =
        colMode === "tiers"
          ? TIER_DEFS.map((tier) => {
              const val = m.liveGroups?.[tier.id]?.mean_score ?? 0;
              const isSorted = sortCol === `tier:${tier.id}`;
              return `
                <td class="cell-cat ${isSorted ? "is-sorted" : ""}" title="${escapeHtml(tier.displayName)}: ${val.toFixed(2)}/5">
                  <span class="cat-box cat-box-tier ${scoreTileClass(val)}">${val.toFixed(2)}</span>
                </td>
              `;
            }).join("")
          : state.data.categories
              .map((cat) => {
                const val = m.category_scores[cat.id]?.mean_score ?? 0;
                const isSorted = sortCol === `cat:${cat.id}`;
                return `
                  <td class="cell-cat ${isSorted ? "is-sorted" : ""}" title="${escapeHtml(cat.display_name)}: ${val.toFixed(2)}/5">
                    <span class="cat-box ${scoreTileClass(val)}">${val.toFixed(1)}</span>
                  </td>
                `;
              })
              .join("");

      html.push(`
        <tr
          class="model-row ${expanded ? "is-expanded" : ""}"
          data-model-id="${escapeHtml(m.model_id)}"
          tabindex="0"
          aria-expanded="${expanded}"
        >
          <td class="cell-rank ${sortCol === "rank" ? "is-sorted" : ""}">
            <span class="rank-wrap">
              <img class="chev" src="./assets/triangle-right.svg" width="12" height="12" alt="" aria-hidden="true" />
              <span class="rank-num ${m.liveRank <= 3 ? `rank-${m.liveRank}` : ""}">${m.liveRank}</span>
            </span>
          </td>

          <td class="cell-model ${sortCol === "model" ? "is-sorted" : ""}">
            <div class="model-cell-inner">
              <div class="model-subtop">
                <span>${escapeHtml(m.publisher)}/</span>
                ${hasNote ? `<span class="note-indicator" title="See Special Model Notes below">i</span>` : ""}
              </div>
              <div class="model-mainline">
                <span class="model-name">${escapeHtml(m.display_name)}</span>
                <span class="quant-pill">${escapeHtml(m.quantization)}</span>
                <span class="arch-tag">${m.is_moe ? "MoE" : "Dense"}</span>
                ${renderCapabilityBadgesHtml(m)}
              </div>
            </div>
          </td>

          <td class="cell-score ${sortCol === "score" ? "is-sorted" : ""}">
            <div class="score-main">${m.livePct.toFixed(1)}</div>
            <div class="score-sub">${m.liveScore.toFixed(2)}/${m.liveMax.toFixed(1)} · ${m.liveAvg.toFixed(2)}/5</div>
          </td>

          ${middleCells}

          <td class="cell-num col-divider ${sortCol === "params" ? "is-sorted" : ""}">
            <div class="metric-primary">${m.params_b.toFixed(1)}B</div>
            <div class="metric-secondary">${m.size_gib.toFixed(1)} GiB</div>
          </td>

          <td class="cell-num ${sortCol === "prefill" ? "is-sorted" : ""}">
            ${speed?.prefill_tok_per_sec
              ? `<div class="metric-primary">${formatInt(speed.prefill_tok_per_sec)}</div><div class="metric-secondary">tok/s</div>`
              : `<span class="metric-missing">—</span>`}
          </td>

          <td class="cell-num ${sortCol === "decode" ? "is-sorted" : ""}">
            ${speed?.decode_tok_per_sec
              ? `<div class="metric-primary">${formatNumber(speed.decode_tok_per_sec, 1)}</div><div class="metric-secondary">tok/s</div>${specPill}`
              : `<span class="metric-missing">—</span>`}
          </td>

          <td class="cell-num ${sortCol === "ttft" ? "is-sorted" : ""}">
            ${ttftMs !== null
              ? `<div class="metric-primary ${slowTtft ? "metric-slow" : ""}">${formatInt(ttftMs)}</div><div class="metric-secondary">ms</div>`
              : `<span class="metric-missing">—</span>`}
          </td>

          <td class="cell-num ${sortCol === "load_time" ? "is-sorted" : ""}">
            ${m.load_time_ms !== null && m.load_time_ms !== undefined
              ? `<div class="metric-primary">${(m.load_time_ms / 1000).toFixed(1)}</div><div class="metric-secondary">sec</div>`
              : `<span class="metric-missing">—</span>`}
          </td>

          ${renderFailCellHtml(m.stability?.timeout_count, "fail_timeout", "Timeouts", m.stability?.tasks_attempted, true)}
          ${renderFailCellHtml(m.stability?.loop_interruption_count, "fail_loop", "Loop interruptions", m.stability?.tasks_attempted, false)}
          ${renderFailCellHtml(m.stability?.max_turns_reached_count, "fail_max_turns", "Max turns reached", m.stability?.tasks_attempted, false)}
        </tr>
      `);

      if (expanded) {
        html.push(renderDetailPanel(m));
      }
    }

    els.leaderboardBody.innerHTML = html.join("");

    els.leaderboardBody.querySelectorAll("tr.model-row").forEach((row) => {
      const toggle = () => {
        const id = row.getAttribute("data-model-id");
        if (state.expanded.has(id)) state.expanded.delete(id);
        else state.expanded.add(id);
        renderTable();
      };
      row.addEventListener("click", toggle);
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggle();
        }
      });
    });
  }

  function renderSpecialNotes() {
    const notes = state.data.special_notes || [];
    els.notesGrid.innerHTML = notes
      .map(
        (n) => `
          <article class="note-card ${n.severity === "warning" ? "is-warning" : ""}">
            <div class="note-card-head">
              <h3>${escapeHtml(n.title)}</h3>
              <span class="note-severity">${n.severity === "warning" ? "Hardware Note" : "Observation"}</span>
            </div>
            <p>${escapeHtml(n.summary)}</p>
            <div class="affected-list">
              ${(n.affected_models || [])
                .map((id) => `<span class="affected-pill">${escapeHtml(id)}</span>`)
                .join("")}
            </div>
          </article>
        `
      )
      .join("");
  }

  function renderCategorySpecTable() {
    const tierShort = new Map(TIER_DEFS.map((t) => [t.id, t.shortLabel]));
    els.catSpecBody.innerHTML = state.data.categories
      .map(
        (cat) => `
          <tr>
            <td>
              <span class="cat-badge-cell">
                <span class="cat-swatch" style="background:${escapeHtml(cat.color)}"></span>
                <span>${escapeHtml(cat.code)}</span>
              </span>
            </td>
            <td><span class="tier-pill">${escapeHtml(cat.group_display_name || tierShort.get(cat.group) || "General")}</span></td>
            <td><strong>${escapeHtml(cat.display_name)}</strong></td>
            <td class="num">${cat.task_count}</td>
            <td class="num">${cat.weight.toFixed(1)}×</td>
            <td>${escapeHtml(cat.description)}</td>
          </tr>
        `
      )
      .join("");
  }

  function renderTakeaways() {
    const models = state.data.models;
    const top1 = models[0];
    const fastestTop5 = models
      .slice(0, 6)
      .filter((m) => m.speed_512?.decode_tok_per_sec)
      .sort((a, b) => b.speed_512.decode_tok_per_sec - a.speed_512.decode_tok_per_sec)[0];
    const best8g = models.find((m) => m.vram_peak_gib !== null && m.vram_peak_gib <= 8.0);
    const best4b = models.find((m) => m.params_b <= 5.0);
    const vramSkipped = state.data.host_profile?.vram_skipped_count || 0;

    const cards = [
      {
        kicker: "Best Overall (16 GB VRAM Desktop)",
        title: top1 ? `${top1.display_name} (${top1.quantization})` : "Top Ranked Model",
        body: top1
          ? `Leads the full benchmark at ${top1.weighted_pct.toFixed(1)}% (${top1.weighted_average_score.toFixed(2)}/5) while sustaining ${formatNumber(top1.speed_512?.decode_tok_per_sec, 1)} tok/s decode, ${top1.vram_peak_gib !== null ? `${top1.vram_peak_gib.toFixed(1)} GiB` : "—"} peak VRAM, and strong 8K–32K long-context recall.`
          : "Run the v2 benchmark to populate standings.",
      },
      {
        kicker: "Fastest High-Accuracy MoE",
        title: fastestTop5
          ? `${fastestTop5.display_name} (${fastestTop5.quantization})`
          : "Sparse MoE Tier",
        body: fastestTop5
          ? `Delivers ${formatNumber(fastestTop5.speed_512?.decode_tok_per_sec, 1)} tok/s decode and ${fastestTop5.weighted_pct.toFixed(1)}% capability score. Sparse MoE architectures remain strong in 16 GB VRAM by activating fewer parameters per token.`
          : "Compare decode throughput across 512p and 4Kp prompts.",
      },
      {
        kicker: "Best Laptop / ≤ 8 GB VRAM Pick",
        title: best8g ? `${best8g.display_name} (${best8g.quantization})` : "Compact Tier",
        body: best8g
          ? `Achieves ${best8g.weighted_pct.toFixed(1)}% (${best8g.weighted_average_score.toFixed(2)}/5) within ${formatNumber(best8g.vram_peak_gib, 1)} GiB peak VRAM at ${formatNumber(best8g.speed_512?.decode_tok_per_sec, 1)} tok/s${best4b && best4b.model_id !== best8g.model_id ? `, closely followed by ${best4b.display_name} (${best4b.quantization}) at ${best4b.weighted_pct.toFixed(1)}%` : ""}.`
          : "Filter by ≤ 8 GB VRAM to evaluate laptop-friendly candidates.",
      },
      {
        kicker: "Strict Pure-GPU VRAM Policy",
        title: "Fit Weights + KV Cache Inside 15 GiB",
        body: `All candidates must fit purely on GPU with a 1 GiB headroom reserve (max 32K context, stepping down via 16K → 8K → Q8 KV cache). Silent CPU/GTT spillover is disallowed${vramSkipped > 0 ? ` (${vramSkipped} oversized quant(s) skipped)` : ""}, and multimodal projectors remain unloaded.`,
      },
    ];

    els.takeawaysGrid.innerHTML = cards
      .map(
        (c) => `
          <article class="takeaway-card">
            <div class="takeaway-kicker">${escapeHtml(c.kicker)}</div>
            <h3>${escapeHtml(c.title)}</h3>
            <p>${escapeHtml(c.body)}</p>
          </article>
        `
      )
      .join("");
  }

  function wireControls() {
    els.searchInput.addEventListener("input", (e) => {
      state.search = e.target.value;
      renderTable();
    });

    els.filterButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        els.filterButtons.forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.filterMode = btn.getAttribute("data-filter");
        renderTable();
      });
    });

    els.capFilterButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const cap = btn.getAttribute("data-cap-filter");
        if (state.capFilters.has(cap)) {
          state.capFilters.delete(cap);
          btn.classList.remove("is-active");
          btn.setAttribute("aria-pressed", "false");
        } else {
          state.capFilters.add(cap);
          btn.classList.add("is-active");
          btn.setAttribute("aria-pressed", "true");
        }
        renderTable();
      });
    });

    els.colModeButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-col-mode");
        applyColMode(mode);
        try {
          localStorage.setItem("localdesk_col_mode", state.colMode);
        } catch {
          // ignore storage unavailability
        }
        if (state.colMode === "tiers" && state.sortKey.startsWith("cat:")) {
          state.sortKey = "score";
          state.sortDir = "desc";
        } else if (state.colMode === "cats" && state.sortKey.startsWith("tier:")) {
          state.sortKey = "score";
          state.sortDir = "desc";
        }
        renderCategoryLegend();
        renderTable();
      });
    });

    els.viewButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-view-mode");
        applyViewMode(mode);
        try {
          localStorage.setItem("localdesk_view_mode", state.viewMode);
        } catch {
          // ignore storage unavailability
        }
        renderCategoryLegend();
        renderTable();
      });
    });

    els.speedButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        els.speedButtons.forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.speedPrompt = btn.getAttribute("data-speed-prompt");
        renderTable();
      });
    });

    window.addEventListener("resize", () => {
      if (state.viewMode === "tiles" && state.expanded.size > 0) {
        if (getTileColumns() !== state.lastTileCols) {
          renderTable();
        }
      }
    });

    els.weightsToggle.addEventListener("click", () => {
      const open = els.weightsDrawer.hidden;
      els.weightsDrawer.hidden = !open;
      els.weightsToggle.setAttribute("aria-expanded", String(open));
      els.weightsToggle.classList.toggle("is-active", open);
    });

    els.weightsReset.addEventListener("click", () => {
      state.weights = { ...state.defaultWeights };
      els.customWeightsBadge.hidden = true;
      renderWeightsDrawer();
      renderCategoryLegend();
      renderTable();
    });
  }

  async function boot() {
    initTheme();
    initViewMode();
    wireControls();

    try {
      const resp = await fetch(DATA_URL, { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} while loading ${DATA_URL}`);
      }
      const data = await resp.json();
      state.data = data;

      for (const cat of data.categories) {
        state.defaultWeights[cat.id] = cat.weight;
        state.weights[cat.id] = cat.weight;
      }

      renderMetaStrip();
      renderWeightsDrawer();
      renderCategoryLegend();
      renderTable();
      renderSpecialNotes();
      renderCategorySpecTable();
      renderTakeaways();
    } catch (err) {
      const errHtml = `Failed to load leaderboard data (${escapeHtml(err.message)}). Run <code>./target/release/asmb export-leaderboard</code> first.`;
      els.leaderboardBody.innerHTML = `
        <tr>
          <td colspan="14" class="empty-cell">${errHtml}</td>
        </tr>
      `;
      if (els.tilesView) {
        els.tilesView.innerHTML = `<div class="tiles-empty">${errHtml}</div>`;
      }
    }
  }

  boot();
})();
