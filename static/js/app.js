// Shared helpers for MarketPULSE pages.
const MP = (() => {
  const csrf = document.querySelector('meta[name="csrf-token"]')?.content || "";

  async function api(path, options = {}) {
    const opts = { credentials: "same-origin", ...options };
    opts.headers = { Accept: "application/json", ...(options.headers || {}) };
    if (opts.method && opts.method !== "GET") {
      opts.headers["X-CSRF-Token"] = csrf;
      if (opts.body && typeof opts.body !== "string") {
        opts.headers["Content-Type"] = "application/json";
        opts.body = JSON.stringify(opts.body);
      }
    }
    const res = await fetch(path, opts);
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON body */ }
    if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
    return data;
  }

  const money = (v) => (v == null ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: 2 }));
  const pct = (v, digits = 1) => (v == null ? "—" : `${(v * 100).toFixed(digits)}%`);
  const cleanTicker = (v) => (v || "").trim().toUpperCase();

  function setSignal(el, signal) {
    el.textContent = signal || "—";
    el.className = signal === "BUY" ? "up" : signal === "SELL" ? "down" : signal ? "hold" : "";
  }

  function setDirection(el, direction) {
    el.textContent = direction === "UP" ? "▲ Bullish" : direction === "DOWN" ? "▼ Bearish" : "—";
    el.className = direction === "UP" ? "up" : direction === "DOWN" ? "down" : "";
  }

  function safeUrl(url) {
    try {
      const u = new URL(url, window.location.origin);
      return ["http:", "https:"].includes(u.protocol) ? u.href : "#";
    } catch (_) { return "#"; }
  }

  return { api, money, pct, cleanTicker, setSignal, setDirection, safeUrl };
})();
