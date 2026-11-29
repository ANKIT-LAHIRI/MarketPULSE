// Landing page: live forecast box.
(() => {
  const $ = (id) => document.getElementById(id);
  const form = $("predict-form");
  const star = $("star-btn");
  let current = null;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const ticker = MP.cleanTicker($("ticker-input").value);
    if (!ticker) return;
    $("f-error").textContent = "";
    $("f-ticker").textContent = `${ticker} …`;
    try {
      const p = await MP.api(`/api/predict/${encodeURIComponent(ticker)}`);
      current = p.ticker;
      $("f-ticker").textContent = p.ticker;
      $("f-asof").textContent = `as of ${p.as_of}`;
      $("f-price").textContent = MP.money(p.quote.price);
      MP.setDirection($("f-direction"), p.direction);
      $("f-prob").textContent = MP.pct(p.probability_up);
      MP.setSignal($("f-signal"), p.recommendation);
      $("f-model").textContent = `Model: ${p.model}`;
      if (star) { star.disabled = false; star.textContent = `☆ Add ${p.ticker} to watchlist`; }
    } catch (err) {
      $("f-ticker").textContent = ticker;
      $("f-error").textContent = err.message;
    }
  });

  if (star) {
    star.addEventListener("click", async () => {
      if (!current) return;
      try {
        await MP.api("/api/favourites", { method: "POST", body: { ticker: current } });
        star.textContent = `★ ${current} is in your watchlist`;
        star.disabled = true;
      } catch (err) { $("f-error").textContent = err.message; }
    });
  }
})();
