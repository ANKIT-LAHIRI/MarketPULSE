// Dashboard: chart, prediction, watchlist, alerts, news.
(() => {
  const $ = (id) => document.getElementById(id);
  let ticker = null;
  let period = "6mo";
  let watchlist = [];
  let priceChart = null;
  let rsiChart = null;

  function cell(text, cls) {
    const td = document.createElement("td");
    td.textContent = text;
    if (cls) td.className = cls;
    return td;
  }

  function emptyRow(tbody, cols, text) {
    tbody.replaceChildren();
    const tr = document.createElement("tr");
    const td = cell(text, "muted");
    td.colSpan = cols;
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  // ------------------------------------------------------------- charts
  function drawCharts(h) {
    if (typeof Chart === "undefined") return;
    const line = (label, data, color, extra = {}) => ({
      label, data, borderColor: color, borderWidth: 1.6, pointRadius: 0, tension: 0.15, spanGaps: true, ...extra,
    });
    const opts = {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "index", intersect: false },
      scales: { x: { ticks: { maxTicksLimit: 8 } } },
    };
    priceChart?.destroy();
    priceChart = new Chart($("price-chart"), {
      type: "line",
      data: { labels: h.dates, datasets: [
        line("Close", h.close, "#00a866", { fill: false, borderWidth: 2 }),
        line("SMA 20", h.sma20, "#3b82f6"),
        line("SMA 50", h.sma50, "#f59e0b"),
      ] },
      options: opts,
    });
    rsiChart?.destroy();
    rsiChart = new Chart($("rsi-chart"), {
      type: "line",
      data: { labels: h.dates, datasets: [line("RSI (14)", h.rsi, "#8b5cf6")] },
      options: { ...opts, scales: { ...opts.scales, y: { min: 0, max: 100, ticks: { stepSize: 30 } } } },
    });
  }

  // ------------------------------------------------------------ loading
  async function loadHistory() {
    if (!ticker) return;
    try { drawCharts(await MP.api(`/api/history/${encodeURIComponent(ticker)}?period=${period}`)); }
    catch (err) { $("error").textContent = err.message; }
  }

  async function loadPredictionHistory() {
    const body = $("history-body");
    try {
      const rows = await MP.api(`/api/predictions/${encodeURIComponent(ticker)}`);
      if (!rows.length) return emptyRow(body, 5, "No predictions yet.");
      body.replaceChildren(...rows.slice(0, 10).map((r) => {
        const tr = document.createElement("tr");
        tr.append(
          cell((r.predicted_at || "").replace("T", " ").slice(0, 16)),
          cell(MP.pct(r.probability)),
          cell(r.direction, r.direction === "UP" ? "up" : "down"),
          cell(r.recommendation),
          cell(r.model || ""),
        );
        return tr;
      }));
    } catch (_) { emptyRow(body, 5, "Could not load history."); }
  }

  async function select(t) {
    ticker = MP.cleanTicker(t);
    $("error").textContent = "";
    $("title").textContent = `${ticker} · loading…`;
    try {
      const p = await MP.api(`/api/predict/${encodeURIComponent(ticker)}`);
      const q = p.quote;
      $("title").textContent = `${p.ticker} · as of ${p.as_of}`;
      $("s-price").textContent = MP.money(q.price);
      const ch = $("s-change");
      ch.textContent = `${q.change >= 0 ? "+" : ""}${MP.money(q.change)} (${q.change_pct.toFixed(2)}%)`;
      ch.className = `value ${q.change >= 0 ? "up" : "down"}`;
      $("s-prob").textContent = MP.pct(p.probability_up);
      const sig = $("s-signal");
      MP.setSignal(sig, p.recommendation);
      sig.classList.add("value");
      $("model-note").textContent = `Model: ${p.model}. ${p.disclaimer}`;
      updateStar();
      loadPredictionHistory();
      loadHistory();
      loadNews();
    } catch (err) {
      $("title").textContent = ticker;
      $("error").textContent = err.message;
    }
  }

  function updateStar() {
    const star = $("star-btn");
    if (!ticker) { star.disabled = true; return; }
    const saved = watchlist.includes(ticker);
    star.disabled = false;
    star.textContent = saved ? `★ Remove ${ticker} from watchlist` : `☆ Add ${ticker} to watchlist`;
  }

  async function loadWatchlist() {
    const body = $("watchlist-body");
    try {
      const rows = await MP.api("/api/favourites");
      watchlist = rows.map((r) => r.ticker);
      updateStar();
      if (!rows.length) return emptyRow(body, 4, "Empty. Search a ticker and add it.");
      body.replaceChildren(...rows.map((r) => {
        const tr = document.createElement("tr");
        const name = cell(r.ticker, "clickable");
        name.addEventListener("click", () => select(r.ticker));
        const signal = cell(r.error ? "n/a" : r.recommendation);
        if (!r.error) MP.setSignal(signal, r.recommendation);
        const del = document.createElement("td");
        const btn = document.createElement("button");
        btn.textContent = "✕";
        btn.title = `Remove ${r.ticker}`;
        btn.addEventListener("click", () => removeFavourite(r.ticker));
        del.appendChild(btn);
        tr.append(name, cell(r.quote ? MP.money(r.quote.price) : "—"), signal, del);
        return tr;
      }));
      if (!ticker && rows.length) select(rows[0].ticker);
    } catch (err) { emptyRow(body, 4, err.message); }
  }

  async function removeFavourite(t) {
    try {
      await MP.api(`/api/favourites/${encodeURIComponent(t)}`, { method: "DELETE" });
      await Promise.all([loadWatchlist(), loadAlerts()]);
    } catch (err) { $("error").textContent = err.message; }
  }

  async function loadAlerts() {
    const list = $("alert-list");
    try {
      const alerts = await MP.api("/api/alerts");
      if (!alerts.length) {
        const li = document.createElement("li");
        li.className = "muted";
        li.textContent = "No alerts on your watchlist today.";
        return list.replaceChildren(li);
      }
      list.replaceChildren(...alerts.map((a) => {
        const li = document.createElement("li");
        li.className = a.severity;
        li.textContent = a.message;
        return li;
      }));
    } catch (_) { list.replaceChildren(); }
  }

  async function loadNews() {
    const list = $("news-list");
    try {
      const qs = ticker ? `?ticker=${encodeURIComponent(ticker)}` : "";
      const news = await MP.api(`/api/news${qs}`);
      if (!news.length) {
        const li = document.createElement("li");
        li.className = "muted";
        li.textContent = "No headlines available right now.";
        return list.replaceChildren(li);
      }
      list.replaceChildren(...news.slice(0, 8).map((n) => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = MP.safeUrl(n.url);
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = n.title;
        const src = document.createElement("div");
        src.className = "muted";
        src.textContent = n.publisher || "";
        li.append(a, src);
        return li;
      }));
    } catch (_) { list.replaceChildren(); }
  }

  async function loadModelReport() {
    try {
      const m = await MP.api("/api/model");
      const r = m.report;
      if (!r) {
        $("model-summary").textContent =
          `Active model: ${m.active_model}. No trained LSTM yet; run "python train.py" to create one.`;
        return;
      }
      $("model-summary").textContent =
        `Active model: ${m.active_model}. Trained on ${r.ticker} (${r.start} to ${r.end}); ` +
        `test window starts ${r.test_start || "—"}.`;
      $("m-acc").textContent = MP.pct(r.test_accuracy, 2);
      $("m-base").textContent = MP.pct(r.majority_baseline, 2);
      $("m-f1").textContent = r.test_macro_f1 != null ? r.test_macro_f1.toFixed(3) : "—";
      $("m-days").textContent = r.test_days;
      $("model-stats").hidden = false;
      if (r.backtest && typeof Chart !== "undefined") {
        $("backtest-wrap").hidden = false;
        $("backtest-note").hidden = false;
        const pctData = (xs) => xs.map((v) => +(v * 100).toFixed(2));
        new Chart($("backtest-chart"), {
          type: "line",
          data: {
            labels: r.backtest.dates,
            datasets: [
              { label: "LSTM long-or-cash (%)", data: pctData(r.backtest.strategy), borderColor: "#00a866",
                borderWidth: 2, pointRadius: 0 },
              { label: "Buy and hold (%)", data: pctData(r.backtest.buy_and_hold), borderColor: "#64748b",
                borderWidth: 1.6, pointRadius: 0 },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false, animation: false,
                     interaction: { mode: "index", intersect: false },
                     scales: { x: { ticks: { maxTicksLimit: 8 } } } },
        });
      }
    } catch (_) {
      $("model-summary").textContent = "Model report unavailable.";
    }
  }

  // ------------------------------------------------------------- events
  $("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const t = MP.cleanTicker($("ticker-input").value);
    if (t) select(t);
  });

  $("periods").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-p]");
    if (!btn) return;
    period = btn.dataset.p;
    document.querySelectorAll("#periods button").forEach((b) => b.classList.toggle("active", b === btn));
    loadHistory();
  });

  $("star-btn").addEventListener("click", async () => {
    if (!ticker) return;
    try {
      if (watchlist.includes(ticker)) {
        await MP.api(`/api/favourites/${encodeURIComponent(ticker)}`, { method: "DELETE" });
      } else {
        await MP.api("/api/favourites", { method: "POST", body: { ticker } });
      }
      await Promise.all([loadWatchlist(), loadAlerts()]);
    } catch (err) { $("error").textContent = err.message; }
  });

  loadWatchlist();
  loadAlerts();
  loadNews();
  loadModelReport();
})();
