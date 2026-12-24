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
  lgbm_lr: "LightGBM + LR",
  lgbm_both: "LightGBM + LR + SGD",
  lgbm_sgd: "LightGBM + SGD",
  lr: "LogisticRegression",
  sgd: "SGDClassifier",
  lgbm_stylo: "LightGBM (stylo only)",
};

const els = {
  tabDetector: document.getElementById("tab-detector"),
  tabAnalytics: document.getElementById("tab-analytics"),
  pageDetector: document.getElementById("page-detector"),
  pageAnalytics: document.getElementById("page-analytics"),
  themeToggle: document.getElementById("themeToggle"),
  themeLabel: document.getElementById("themeLabel"),
  statusPill: document.getElementById("statusPill"),
  statusText: document.getElementById("statusText"),
  kpiOverall: document.getElementById("kpiOverall"),
  kpiRu: document.getElementById("kpiRu"),
  kpiEng: document.getElementById("kpiEng"),
  langRuAuc: document.getElementById("langRuAuc"),
  langEngAuc: document.getElementById("langEngAuc"),
  synergyGain: document.getElementById("synergyGain"),
  footerModelHint: document.getElementById("footerModelHint"),
  textInput: document.getElementById("textInput"),
  inputCounts: document.getElementById("inputCounts"),
  clearBtn: document.getElementById("clearBtn"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  errorBanner: document.getElementById("errorBanner"),
  verdictBadge: document.getElementById("verdictBadge"),
  verdictPercent: document.getElementById("verdictPercent"),
  verdictCaption: document.getElementById("verdictCaption"),
  meterFill: document.getElementById("meterFill"),
  scoreHuman: document.getElementById("scoreHuman"),
  scoreLang: document.getElementById("scoreLang"),
  scoreTime: document.getElementById("scoreTime"),
  telWordsSents: document.getElementById("telWordsSents"),
  telAvgSent: document.getElementById("telAvgSent"),
  telBurst: document.getElementById("telBurst"),
  telTtr: document.getElementById("telTtr"),
  telEntropy: document.getElementById("telEntropy"),
  telPunct: document.getElementById("telPunct"),
  modelsTableBody: document.getElementById("modelsTableBody"),
  domainBars: document.getElementById("domainBars"),
  topFeaturesList: document.getElementById("topFeaturesList"),
  footerRuntime: document.getElementById("footerRuntime"),
  copyCurlBtn: document.getElementById("copyCurlBtn"),
  curlSnippet: document.getElementById("curlSnippet"),
  lightbox: document.getElementById("lightbox"),
  lightboxImg: document.getElementById("lightboxImg"),
  lightboxCaption: document.getElementById("lightboxCaption"),
  lightboxClose: document.getElementById("lightboxClose"),
  lightboxCloseBtn: document.getElementById("lightboxCloseBtn"),
};

function fmtPct(p) {
  return `${(p * 100).toFixed(1)}%`;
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
    window.history.replaceState(null, "", isDetector ? "#detector" : "#analytics");
  }
  window.scrollTo({ top: 0, behavior: "instant" });
}

let maxTextChars = 30000;

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  if (els.themeLabel) {
    els.themeLabel.textContent = next === "dark" ? "СВЕТЛАЯ" : "ТЁМНАЯ";
  }
  try {
    localStorage.setItem("slop_detect_theme", next);
  } catch {
    // ignore storage errors
  }
}

function fmtInt(n) {
  return Number(n).toLocaleString("ru-RU");
}

function updateCounts() {
  const txt = els.textInput.value;
  const chars = txt.length;
  const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  els.inputCounts.textContent = `${words} слов · ${fmtInt(chars)} / ${fmtInt(maxTextChars)} симв.`;
  els.inputCounts.classList.toggle("is-near-limit", chars >= maxTextChars * 0.95);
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
  const displayPct = fmtPct(data.ai_probability);

  els.verdictPercent.textContent = displayPct;
  els.verdictPercent.className = `verdict-percent mono ${isAi ? "is-ai" : "is-human"}`;

  els.verdictBadge.textContent = isAi ? "AI GENERATED" : "HUMAN WRITTEN";
  els.verdictBadge.className = `badge mono ${isAi ? "badge-ai" : "badge-human"}`;

  els.verdictCaption.textContent = isAi
    ? `Высокая вероятность генерации ИИ (модель: ${data.model})`
    : `Текст похож на написанный человеком (human: ${fmtPct(data.human_probability)})`;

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
  const origLabel = els.analyzeBtn.textContent;
  els.analyzeBtn.textContent = "АНАЛИЗ…";

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `Ошибка сервера (${resp.status})`);
    }
    renderPrediction(data);
  } catch (err) {
    showError(err.message || "Не удалось выполнить запрос к модели.");
  } finally {
    els.analyzeBtn.disabled = false;
    els.analyzeBtn.textContent = origLabel;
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
      const rankStr = String(f.rank).padStart(2, "0");
      const barPct = Math.max(2, (f.share_pct / maxShare) * 100);
      return `
        <div class="feature-row ${f.rank === 1 ? "is-primary" : ""}">
          <div class="feature-rank mono">#${rankStr}</div>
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
              <div class="feature-share-fill" style="width: ${barPct.toFixed(1)}%;"></div>
            </div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderMetrics(payload) {
  const { config, metrics, top_features: topFeatures, max_text_chars: srvMaxChars } = payload;
  if (srvMaxChars) {
    maxTextChars = Number(srvMaxChars);
    els.textInput.maxLength = maxTextChars;
    updateCounts();
  }
  const winner = metrics.best_model || config.best_model || "lgbm_lr";
  const testMap = metrics.test || {};
  const validMap = metrics.valid || {};

  els.statusPill.classList.add("ready");
  els.statusText.textContent = `ONLINE · ${winner.toUpperCase()}`;
  els.footerModelHint.textContent = `МОДЕЛЬ: ${winner.toUpperCase()} · THRESHOLD ${config.threshold ?? 0.5}`;

  if (testMap[winner]) {
    els.kpiOverall.textContent = testMap[winner].roc_auc.toFixed(4);
    els.kpiRu.textContent = testMap[winner].roc_auc_ru.toFixed(4);
    els.kpiEng.textContent = testMap[winner].roc_auc_eng.toFixed(4);
    els.langRuAuc.textContent = testMap[winner].roc_auc_ru.toFixed(4);
    els.langEngAuc.textContent = testMap[winner].roc_auc_eng.toFixed(4);

    if (testMap.lr) {
      const diff = testMap[winner].roc_auc - testMap.lr.roc_auc;
      els.synergyGain.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`;
    }
  }

  if (metrics.total_runtime_s) {
    const mins = (metrics.total_runtime_s / 60).toFixed(1);
    els.footerRuntime.textContent = `KAGGLE TRAIN TIME: ${mins} MIN`;
  }

  // Models table
  const rows = Object.keys(testMap)
    .map((name) => ({ name, valid: validMap[name], test: testMap[name] }))
    .sort((a, b) => (b.test?.roc_auc || 0) - (a.test?.roc_auc || 0));

  els.modelsTableBody.innerHTML = rows
    .map((r) => {
      const isWinner = r.name === winner;
      const fitTime = r.valid?.fit_time_s != null ? `${r.valid.fit_time_s.toFixed(1)} s` : "—";
      const label = MODEL_LABELS[r.name] || r.name;
      return `
        <tr class="${isWinner ? "winner-row" : ""}">
          <td>
            <span class="mono">${r.name}</span>
            <span class="muted"> · ${label}</span>
            ${isWinner ? '<span class="model-tag mono">BEST</span>' : ""}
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

  // Domain bars
  const domains = testMap[winner]?.per_domain || {};
  const domainList = Object.entries(domains)
    .map(([name, info]) => ({ name, n: info.n, auc: info.roc_auc }))
    .sort((a, b) => b.auc - a.auc);

  const minScale = 0.96;
  const maxScale = 1.0;

  els.domainBars.innerHTML = domainList
    .map((d, idx) => {
      const widthPct = Math.max(4, Math.min(100, ((d.auc - minScale) / (maxScale - minScale)) * 100));
      return `
        <div class="domain-row ${idx === 0 ? "is-top" : ""}">
          <div>
            <span class="domain-name mono">${d.name}</span>
            <span class="domain-count mono">${d.n.toLocaleString("ru-RU")} samples</span>
          </div>
          <div class="domain-track">
            <div class="domain-fill" style="width: ${widthPct.toFixed(1)}%;"></div>
          </div>
          <div class="domain-auc mono">${d.auc.toFixed(4)}</div>
        </div>
      `;
    })
    .join("");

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
        if (entry.isIntersecting) {
          const id = entry.target.getAttribute("id");
          links.forEach((link) => {
            link.classList.toggle("active", link.dataset.subsec === id);
          });
        }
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

// Tab & page link events
document.querySelectorAll("[data-page]").forEach((btn) => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});

document.querySelectorAll("[data-page-link]").forEach((el) => {
  el.addEventListener("click", (e) => {
    e.preventDefault();
    switchPage(el.dataset.pageLink);
  });
});

// Detector events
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

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.preset;
    if (PRESETS[key]) {
      els.textInput.value = PRESETS[key];
      updateCounts();
      analyzeText();
    }
  });
});

// Lightbox events
document.querySelectorAll(".zoomable").forEach((img) => {
  img.addEventListener("click", () => {
    openLightbox(img.src, img.dataset.caption || img.alt);
  });
});
els.lightboxClose.addEventListener("click", closeLightbox);
els.lightboxCloseBtn.addEventListener("click", closeLightbox);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !els.lightbox.hidden) closeLightbox();
});

// Copy curl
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

// Theme toggle
if (els.themeToggle) {
  els.themeToggle.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

function setupCursorGradient() {
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return;
  }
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
      const w = window.innerWidth || 1;
      const h = window.innerHeight || 1;
      targetX = Math.max(0, Math.min(1, e.clientX / w));
      targetY = Math.max(0, Math.min(1, e.clientY / h));
    },
    { passive: true }
  );

  // Element-local specular highlight tracking on primary button & gradient swatch
  document.querySelectorAll(".btn-primary, .swatch-accent").forEach((el) => {
    el.addEventListener(
      "pointermove",
      (e) => {
        const rect = el.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const px = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const py = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        // Invert background-position so the bright core of the radial gradient tracks the cursor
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
    // Gentle organic ambient shimmer blended with cursor position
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

// Init
applyTheme(document.documentElement.dataset.theme || "light");
const initialPage = window.location.hash === "#analytics" ? "analytics" : "detector";
switchPage(initialPage, false);
updateCounts();
setupSubnavSpy();
setupCursorGradient();
loadMetrics();
