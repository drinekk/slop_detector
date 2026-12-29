const PRESETS = {
  ru_ai:
    "В современном мире искусственный интеллект играет всё более значимую роль в развитии технологий и бизнеса. Во-первых, он позволяет автоматизировать рутинные операции и существенно сократить издержки; во-вторых, открывает принципиально новые возможности для анализа больших объёмов данных. Таким образом, продуманная интеграция ИИ-инструментов становится ключевым фактором устойчивого роста и конкурентоспособности компаний.",
  ru_human:
    "Короче, попробовал вчера этот новый сервис — сначала вообще не понял, куда тыкать, кнопка экспорта спрятана где-то в самом подвале меню. Но когда разобрался, оказалось вполне удобно, хотя на больших файлах иногда подтормаживает. В целом сойдёт, если не ждать чудес.",
  en_ai:
    "Artificial intelligence is transforming modern industries in unprecedented ways. Moreover, organizations that thoughtfully adopt automated workflows can significantly enhance productivity while maintaining high standards of quality and consistency. Ultimately, balancing technological innovation with human oversight remains essential for long-term success.",
  en_human:
    "Honestly I spent half the afternoon debugging a dumb typo in my config file. Felt pretty ridiculous when I finally spotted it. One missing comma broke the whole thing, so I grabbed a coffee, pushed the fix, and called it a day.",
};

const MODEL_LABELS = {
  qlora_qwen3b: "QLoRA Qwen2.5-3B (4-bit)",
  lgbm_lr: "LightGBM + LR",
  lgbm_both: "LightGBM + LR + SGD",
  lgbm_sgd: "LightGBM + SGD",
  lr: "LogisticRegression",
  sgd: "SGDClassifier",
  lgbm_stylo: "LightGBM (stylo only)",
};

const $ = (id) => document.getElementById(id);

const els = {
  tabDetector: $("tab-detector"),
  tabAnalytics: $("tab-analytics"),
  pageDetector: $("page-detector"),
  pageAnalytics: $("page-analytics"),
  themeToggle: $("themeToggle"),
  themeLabel: $("themeLabel"),
  statusPill: $("statusPill"),
  statusText: $("statusText"),
  kpiOverall: $("kpiOverall"),
  kpiRu: $("kpiRu"),
  kpiEng: $("kpiEng"),
  langRuAuc: $("langRuAuc"),
  langEngAuc: $("langEngAuc"),
  synergyGain: $("synergyGain"),
  footerModelHint: $("footerModelHint"),
  textInput: $("textInput"),
  inputCounts: $("inputCounts"),
  modeFastBtn: $("modeFastBtn"),
  modeBinoBtn: $("modeBinoBtn"),
  clearBtn: $("clearBtn"),
  analyzeBtn: $("analyzeBtn"),
  errorBanner: $("errorBanner"),
  verdictBadge: $("verdictBadge"),
  verdictPercent: $("verdictPercent"),
  verdictCaption: $("verdictCaption"),
  meterFill: $("meterFill"),
  scoreHuman: $("scoreHuman"),
  scoreLang: $("scoreLang"),
  scoreTime: $("scoreTime"),
  telWordsSents: $("telWordsSents"),
  telAvgSent: $("telAvgSent"),
  telBurst: $("telBurst"),
  telTtr: $("telTtr"),
  telEntropy: $("telEntropy"),
  telPunct: $("telPunct"),
  modelsTableBody: $("modelsTableBody"),
  domainBars: $("domainBars"),
  topFeaturesList: $("topFeaturesList"),
  footerRuntime: $("footerRuntime"),
  copyCurlBtn: $("copyCurlBtn"),
  curlSnippet: $("curlSnippet"),
  lightbox: $("lightbox"),
  lightboxImg: $("lightboxImg"),
  lightboxCaption: $("lightboxCaption"),
  lightboxClose: $("lightboxClose"),
  lightboxCloseBtn: $("lightboxCloseBtn"),
};

let maxTextChars = 30000;
let currentMode = "fast";
let binocularsEnabled = false;
let cachedTestMap = {};
let activeDomainModel = "qlora_qwen3b";

function fmtFitTime(sec) {
  if (sec == null) return "—";
  if (sec >= 3600) return `${(sec / 3600).toFixed(1)} ч`;
  return `${sec.toFixed(1)} s`;
}

function renderDomainBars(modelKey) {
  const info = cachedTestMap[modelKey];
  if (!info || !info.per_domain) return;
  activeDomainModel = modelKey;

  document.querySelectorAll("[data-domain-model]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.domainModel === modelKey);
  });

  if (info.roc_auc_ru != null) els.langRuAuc.textContent = info.roc_auc_ru.toFixed(4);
  if (info.roc_auc_eng != null) els.langEngAuc.textContent = info.roc_auc_eng.toFixed(4);

  if (modelKey === "qlora_qwen3b" && cachedTestMap.lgbm_lr) {
    const diff = info.roc_auc - cachedTestMap.lgbm_lr.roc_auc;
    els.synergyGain.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`;
    const meta = els.synergyGain.nextElementSibling;
    if (meta) meta.textContent = "QLORA VS LGBM_LR";
  } else if (cachedTestMap.lr) {
    const diff = info.roc_auc - cachedTestMap.lr.roc_auc;
    els.synergyGain.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`;
    const meta = els.synergyGain.nextElementSibling;
    if (meta) meta.textContent = "LGBM_LR VS LR ONLY";
  }

  const ruMeta = els.langRuAuc.nextElementSibling;
  const engMeta = els.langEngAuc.nextElementSibling;
  if (ruMeta) ruMeta.textContent = modelKey === "qlora_qwen3b" ? "5 775 TEST SAMPLES" : "52 521 TEST SAMPLES";
  if (engMeta) engMeta.textContent = modelKey === "qlora_qwen3b" ? "4 225 TEST SAMPLES" : "38 429 TEST SAMPLES";

  const domainList = Object.entries(info.per_domain)
    .map(([name, d]) => ({ name, n: d.n, auc: d.roc_auc }))
    .sort((a, b) => b.auc - a.auc);

  els.domainBars.innerHTML = domainList
    .map((d, i) => {
      const width = Math.max(4, Math.min(100, ((d.auc - 0.96) / 0.04) * 100));
      return `
        <div class="domain-row ${i === 0 ? "is-top" : ""}">
          <div>
            <span class="domain-name mono">${d.name}</span>
            <span class="domain-count mono">${fmtInt(d.n)} samples</span>
          </div>
          <div class="domain-track">
            <div class="domain-fill" style="width: ${width.toFixed(1)}%;"></div>
          </div>
          <div class="domain-auc mono">${d.auc.toFixed(4)}</div>
        </div>
      `;
    })
    .join("");
}

function setMode(mode) {
  if (mode === "binoculars" && !binocularsEnabled) return;
  currentMode = mode === "binoculars" ? "binoculars" : "fast";
  if (els.modeFastBtn) els.modeFastBtn.classList.toggle("active", currentMode === "fast");
  if (els.modeBinoBtn) els.modeBinoBtn.classList.toggle("active", currentMode === "binoculars");
}

function fmtPct(p) {
  return `${(p * 100).toFixed(1)}%`;
}

function fmtInt(n) {
  return Number(n).toLocaleString("ru-RU");
}

function fmtGain(g) {
  if (g >= 1_000_000) return `${(g / 1_000_000).toFixed(2)}M`;
  if (g >= 1_000) return `${(g / 1_000).toFixed(1)}k`;
  return g.toFixed(0);
}

function switchPage(page, updateHash = true) {
  const isDetector = page !== "analytics";
  els.pageDetector.hidden = !isDetector;
  els.pageAnalytics.hidden = isDetector;
  els.tabDetector.classList.toggle("active", isDetector);
  els.tabDetector.setAttribute("aria-selected", String(isDetector));
  els.tabAnalytics.classList.toggle("active", !isDetector);
  els.tabAnalytics.setAttribute("aria-selected", String(!isDetector));

  if (updateHash) {
    history.replaceState(null, "", isDetector ? "#detector" : "#analytics");
  }
  window.scrollTo({ top: 0, behavior: "instant" });
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  if (els.themeLabel) {
    els.themeLabel.textContent = next === "dark" ? "СВЕТЛАЯ" : "ТЁМНАЯ";
  }
  try {
    localStorage.setItem("slop_detect_theme", next);
  } catch {}
}

function updateCounts() {
  const txt = els.textInput.value;
  const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  els.inputCounts.textContent = `${words} слов · ${fmtInt(txt.length)} / ${fmtInt(maxTextChars)} симв.`;
  els.inputCounts.classList.toggle("is-near-limit", txt.length >= maxTextChars * 0.95);
}

function showError(msg) {
  els.errorBanner.textContent = msg;
  els.errorBanner.hidden = false;
}

function clearError() {
  els.errorBanner.hidden = true;
  els.errorBanner.textContent = "";
}

function renderPrediction(data) {
  const isAi = data.label === "ai";
  const pct = fmtPct(data.ai_probability);

  els.verdictPercent.textContent = pct;
  els.verdictPercent.className = `verdict-percent mono ${isAi ? "is-ai" : "is-human"}`;

  els.verdictBadge.textContent = isAi ? "AI GENERATED" : "HUMAN WRITTEN";
  els.verdictBadge.className = `badge mono ${isAi ? "badge-ai" : "badge-human"}`;

  if (data.mode === "binoculars" && data.bino_score != null) {
    els.verdictCaption.textContent = isAi
      ? `Binoculars: ${data.bino_score.toFixed(4)} ≤ ${data.bino_threshold} (ближе к AI)`
      : `Binoculars: ${data.bino_score.toFixed(4)} > ${data.bino_threshold} (ближе к человеку)`;
  } else {
    els.verdictCaption.textContent = isAi
      ? `Высокая вероятность генерации ИИ (модель: ${data.model})`
      : `Текст похож на написанный человеком (human: ${fmtPct(data.human_probability)})`;
  }

  els.meterFill.style.width = `${Math.max(1, Math.min(100, data.ai_probability * 100))}%`;
  els.meterFill.className = `meter-fill ${isAi ? "is-ai" : "is-human"}`;

  els.scoreHuman.textContent = fmtPct(data.human_probability);
  els.scoreLang.textContent = data.detected_lang;
  els.scoreTime.textContent = `${data.inference_ms} ms`;

  const s = data.stats;
  els.telWordsSents.textContent = `${s.word_count} / ${s.sent_count}`;
  els.telAvgSent.textContent = `${s.avg_sent_len_words} слов`;
  els.telBurst.textContent = s.cv_sent_len.toFixed(3);
  els.telTtr.textContent = s.ttr.toFixed(3);
  els.telEntropy.textContent = s.char_entropy.toFixed(3);
  els.telPunct.textContent = `${(s.em_dash_ratio * 100).toFixed(2)}% / ${(s.comma_ratio * 100).toFixed(2)}%`;
}

async function analyzeText() {
  clearError();
  const text = els.textInput.value.trim();
  if (!text) {
    showError("Введите или вставьте текст для проверки.");
    els.textInput.focus();
    return;
  }
  if (text.length > maxTextChars) {
    showError(`Превышен лимит: максимум ${fmtInt(maxTextChars)} символов (сейчас ${fmtInt(text.length)}).`);
    return;
  }

  els.analyzeBtn.disabled = true;
  const label = els.analyzeBtn.textContent;
  els.analyzeBtn.textContent = currentMode === "binoculars" ? "АНАЛИЗ QWEN 3B…" : "АНАЛИЗ…";

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode: currentMode }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `Ошибка сервера (${resp.status})`);
    renderPrediction(data);
  } catch (err) {
    showError(err.message || "Не удалось выполнить запрос к модели.");
  } finally {
    els.analyzeBtn.disabled = false;
    els.analyzeBtn.textContent = label;
  }
}

function renderTopFeatures(features) {
  if (!features || !features.length) {
    els.topFeaturesList.innerHTML = `<div class="mono muted" style="padding: 20px;">Рейтинг признаков недоступен.</div>`;
    return;
  }
  const maxShare = Math.max(...features.map((f) => f.share_pct), 1);

  els.topFeaturesList.innerHTML = features
    .map((f) => {
      const rank = String(f.rank).padStart(2, "0");
      const bar = Math.max(2, (f.share_pct / maxShare) * 100);
      return `
        <div class="feature-row ${f.rank === 1 ? "is-primary" : ""}">
          <div class="feature-rank mono">#${rank}</div>
          <div class="feature-body">
            <div class="feature-title-line">
              <span class="feature-title">${f.title}</span>
              <span class="feature-code mono">${f.feature}</span>
            </div>
            <div class="feature-desc">${f.description}</div>
          </div>
          <div class="feature-gain mono">${fmtGain(f.gain)}</div>
          <div class="feature-share">
            <span class="feature-share-val mono">${f.share_pct.toFixed(2)}%</span>
            <div class="feature-share-track">
              <div class="feature-share-fill" style="width: ${bar.toFixed(1)}%;"></div>
            </div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderMetrics(payload) {
  const {
    config,
    metrics,
    top_features: topFeatures,
    max_text_chars: srvMax,
    binoculars_enabled: binoOn,
    binoculars_source: binoSource,
    binoculars_model: binoModel,
  } = payload;
  if (srvMax) {
    maxTextChars = Number(srvMax);
    els.textInput.maxLength = maxTextChars;
    updateCounts();
  }
  binocularsEnabled = Boolean(binoOn);
  if (els.modeBinoBtn) {
    els.modeBinoBtn.disabled = !binocularsEnabled;
    els.modeBinoBtn.title = binocularsEnabled
      ? `QLoRA Qwen2.5-3B (${binoSource === "remote" ? "GPU" : "локально"})`
      : "Подключите GPU-бэкенд (BINO_REMOTE_URL) или ENABLE_BINOCULARS=1";
  }
  if (!binocularsEnabled && currentMode === "binoculars") {
    setMode("fast");
  }

  const winner = metrics.best_model || config.best_model || "lgbm_lr";
  const testMap = metrics.test || {};
  const validMap = metrics.valid || {};
  cachedTestMap = testMap;

  els.statusPill.classList.add("ready");
  els.statusText.textContent = `ONLINE · ${winner.toUpperCase()}`;
  els.footerModelHint.textContent = `МОДЕЛЬ: ${winner.toUpperCase()} · THRESHOLD ${config.threshold ?? 0.5}`;

  if (testMap[winner]) {
    els.kpiOverall.textContent = testMap[winner].roc_auc.toFixed(4);
    els.kpiRu.textContent = testMap[winner].roc_auc_ru.toFixed(4);
    els.kpiEng.textContent = testMap[winner].roc_auc_eng.toFixed(4);
  }

  if (metrics.total_runtime_s) {
    els.footerRuntime.textContent = `KAGGLE TRAIN TIME: ${(metrics.total_runtime_s / 60).toFixed(1)} MIN`;
  }

  const rows = Object.keys(testMap)
    .map((name) => ({ name, valid: validMap[name], test: testMap[name] }))
    .sort((a, b) => (b.test?.roc_auc || 0) - (a.test?.roc_auc || 0));
  const topModelName = rows[0]?.name;

  els.modelsTableBody.innerHTML = rows
    .map((r) => {
      const isTop = r.name === topModelName;
      const isFast = r.name === winner;
      const fitTime = fmtFitTime(r.valid?.fit_time_s);
      const label = MODEL_LABELS[r.name] || r.name;
      let tag = "";
      if (isTop && r.name === "qlora_qwen3b") tag = '<span class="model-tag mono">BEST · DEEP</span>';
      else if (isFast) tag = '<span class="model-tag mono">FAST</span>';
      return `
        <tr class="${isTop ? "winner-row" : ""}">
          <td>
            <span class="mono">${r.name}</span>
            <span class="muted"> · ${label}</span>
            ${tag}
          </td>
          <td class="mono num">${r.valid ? r.valid.roc_auc.toFixed(4) : "—"}</td>
          <td class="mono num">${r.test ? r.test.roc_auc.toFixed(4) : "—"}</td>
          <td class="mono num">${r.test ? r.test.roc_auc_ru.toFixed(4) : "—"}</td>
          <td class="mono num">${r.test ? r.test.roc_auc_eng.toFixed(4) : "—"}</td>
          <td class="mono num">${r.test ? r.test.f1_05.toFixed(4) : "—"}</td>
          <td class="mono num">${fitTime}</td>
        </tr>
      `;
    })
    .join("");

  renderDomainBars(testMap.qlora_qwen3b ? "qlora_qwen3b" : winner);
  renderTopFeatures(topFeatures);
}

async function loadMetrics() {
  try {
    const resp = await fetch("/api/metrics");
    if (!resp.ok) throw new Error("Failed to load metrics");
    renderMetrics(await resp.json());
  } catch (err) {
    els.statusText.textContent = "OFFLINE";
    els.modelsTableBody.innerHTML = `<tr><td colspan="7" class="mono muted">Ошибка загрузки метрик: ${err.message}</td></tr>`;
  }
}

function setupSubnavSpy() {
  const sections = document.querySelectorAll("#page-analytics .section");
  const links = document.querySelectorAll(".subnav-link");
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const id = entry.target.getAttribute("id");
        links.forEach((link) => link.classList.toggle("active", link.dataset.subsec === id));
      });
    },
    { rootMargin: "-25% 0px -65% 0px" }
  );
  sections.forEach((s) => observer.observe(s));
}

function openLightbox(src, caption) {
  els.lightboxImg.src = src;
  els.lightboxCaption.textContent = caption;
  els.lightbox.hidden = false;
  document.body.style.overflow = "hidden";
}

function closeLightbox() {
  els.lightbox.hidden = true;
  els.lightboxImg.src = "";
  document.body.style.overflow = "";
}

function setupCursorGradient() {
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const root = document.documentElement;
  root.dataset.cursorFx = "on";

  let targetX = 0.5;
  let targetY = 0.35;
  let curX = 0.5;
  let curY = 0.35;
  let hasPointer = false;

  window.addEventListener(
    "pointermove",
    (e) => {
      hasPointer = true;
      targetX = Math.max(0, Math.min(1, e.clientX / (window.innerWidth || 1)));
      targetY = Math.max(0, Math.min(1, e.clientY / (window.innerHeight || 1)));
    },
    { passive: true }
  );

  document.querySelectorAll(".btn-primary, .swatch-accent").forEach((el) => {
    el.addEventListener(
      "pointermove",
      (e) => {
        const rect = el.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const px = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const py = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        // invert so the bright core follows the pointer
        el.style.setProperty("--local-x", `${((1 - px) * 100).toFixed(1)}%`);
        el.style.setProperty("--local-y", `${((1 - py) * 100).toFixed(1)}%`);
      },
      { passive: true }
    );
    el.addEventListener("pointerleave", () => {
      el.style.removeProperty("--local-x");
      el.style.removeProperty("--local-y");
    });
  });

  function tick(ts) {
    const driftX = 0.5 + Math.sin(ts * 0.0006) * (hasPointer ? 0.12 : 0.38);
    const driftY = 0.5 + Math.cos(ts * 0.0005) * (hasPointer ? 0.1 : 0.32);

    const goalX = hasPointer ? (1 - targetX) * 0.78 + driftX * 0.22 : driftX;
    const goalY = hasPointer ? (1 - targetY) * 0.78 + driftY * 0.22 : driftY;

    curX += (goalX - curX) * 0.08;
    curY += (goalY - curY) * 0.08;

    root.style.setProperty("--g-pos-x", `${(curX * 100).toFixed(2)}%`);
    root.style.setProperty("--g-pos-y", `${(curY * 100).toFixed(2)}%`);
    root.style.setProperty("--g-bar-x", `${(curX * 100).toFixed(2)}%`);

    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

document.querySelectorAll("[data-page]").forEach((btn) => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});

document.querySelectorAll("[data-page-link]").forEach((el) => {
  el.addEventListener("click", (e) => {
    e.preventDefault();
    switchPage(el.dataset.pageLink);
  });
});

els.textInput.addEventListener("input", () => {
  updateCounts();
  clearError();
});

els.textInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    analyzeText();
  }
});

els.analyzeBtn.addEventListener("click", analyzeText);

els.clearBtn.addEventListener("click", () => {
  els.textInput.value = "";
  updateCounts();
  clearError();
  els.verdictPercent.textContent = "—";
  els.verdictPercent.className = "verdict-percent mono";
  els.verdictBadge.textContent = "ОЖИДАНИЕ";
  els.verdictBadge.className = "badge mono badge-idle";
  els.verdictCaption.textContent = "Вставьте текст слева и нажмите «Проверить текст»";
  els.meterFill.style.width = "0%";
  els.meterFill.className = "meter-fill";
  els.scoreHuman.textContent = "—";
  els.scoreLang.textContent = "—";
  els.scoreTime.textContent = "—";
  els.telWordsSents.textContent = "—";
  els.telAvgSent.textContent = "—";
  els.telBurst.textContent = "—";
  els.telTtr.textContent = "—";
  els.telEntropy.textContent = "—";
  els.telPunct.textContent = "—";
  els.textInput.focus();
});

document.querySelectorAll(".mode-btn[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

document.querySelectorAll("[data-domain-model]").forEach((btn) => {
  btn.addEventListener("click", () => renderDomainBars(btn.dataset.domainModel));
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const text = PRESETS[btn.dataset.preset];
    if (!text) return;
    els.textInput.value = text;
    updateCounts();
    analyzeText();
  });
});

document.querySelectorAll(".zoomable").forEach((img) => {
  img.addEventListener("click", () => openLightbox(img.src, img.dataset.caption || img.alt));
});
els.lightboxClose.addEventListener("click", closeLightbox);
els.lightboxCloseBtn.addEventListener("click", closeLightbox);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !els.lightbox.hidden) closeLightbox();
});

els.copyCurlBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.curlSnippet.textContent);
    const orig = els.copyCurlBtn.textContent;
    els.copyCurlBtn.textContent = "СКОПИРОВАНО";
    setTimeout(() => {
      els.copyCurlBtn.textContent = orig;
    }, 1500);
  } catch {
    els.copyCurlBtn.textContent = "ОШИБКА";
  }
});

if (els.themeToggle) {
  els.themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  });
}

applyTheme(document.documentElement.dataset.theme || "light");
switchPage(window.location.hash === "#analytics" ? "analytics" : "detector", false);
updateCounts();
setupSubnavSpy();
setupCursorGradient();
loadMetrics();
