"""Step 7.1 - Build the interactive stock calculator (docs/index.html).
It uses only the chain-level trade-off curve from step 5.1 (outputs/stock_tradeoff.csv): averages per store-week,
no store-level sales, so no competition data is re-shared. Margin and holding cost can be changed in the page
because the cost is recalculated from average excess stock and lost sales."""
import json
import numpy as np
import pandas as pd

N_STORES = 1115
curve = pd.read_csv("outputs/stock_tradeoff.csv").sort_values(["method", "target"])

data, ranges = {}, []
for m, c in curve.groupby("method"):
    c = c.assign(achieved=np.maximum.accumulate(c["achieved"].values))  # service level only rises with the target
    data[m] = c[["achieved", "buffer_pct", "excess", "lost"]].round(3).to_dict("records")
    ranges.append((c["achieved"].min(), c["achieved"].max()))
lo = max(85.0, max(r[0] for r in ranges))   # service levels both methods actually reach
hi = min(r[1] for r in ranges)
payload = {"curves": data, "min": round(float(np.ceil(lo * 10) / 10), 1), "max": round(float(np.floor(hi * 10) / 10), 1),
           "stores": N_STORES}

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stock Calculator</title>
<style>
  :root { --bg:#f7f7f5; --card:#ffffff; --ink:#191919; --muted:#666666; --line:#e6e6e6;
          --blue:#257de0; --grey:#a3a3a3; --good:#0a7d24; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#141414; --card:#1e1e1e; --ink:#efefef; --muted:#9c9c9c; --line:#333333;
            --blue:#338ced; --grey:#8a8a8a; --good:#3fbf5f; } }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width:980px; margin:0 auto; padding:28px 16px 48px; }
  h1 { font-size:26px; margin:0 0 6px; }
  .sub { color:var(--muted); margin:0 0 22px; max-width:760px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:16px; }
  .controls { display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:18px; }
  label { display:block; font-weight:600; }
  .val { float:right; font-variant-numeric:tabular-nums; color:var(--blue); }
  .hint { color:var(--muted); font-size:13px; margin-top:2px; }
  input[type=range] { width:100%; margin-top:8px; accent-color:var(--blue); }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:12px; }
  .kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
  .kpi .k { color:var(--muted); font-size:13px; }
  .kpi .v { font-size:26px; font-weight:700; font-variant-numeric:tabular-nums; margin-top:2px; }
  .kpi .d { color:var(--muted); font-size:13px; }
  table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
  th, td { text-align:right; padding:8px 6px; border-bottom:1px solid var(--line); }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; font-size:13px; }
  .better { color:var(--good); font-weight:600; }
  .chartbox { position:relative; height:320px; }
  .note { color:var(--muted); font-size:13px; }
  .note p { margin:6px 0; }
  a { color:var(--blue); }
</style>
</head>
<body>
<main>
  <h1>Rossmann stock calculator</h1>
  <p class="sub">How much safety stock does a store need, and what does a better forecast save? Pick a service level and
  business assumptions. Results come from the 6 holdout weeks (20 Jun – 31 Jul 2015) across 1,115 stores, comparing
  LightGBM with the best simple baseline (B3) at the <b>same</b> service level.</p>

  <section class="card controls" aria-label="Inputs">
    <div>
      <label for="svc">Service level <span class="val" id="svcV"></span></label>
      <input type="range" id="svc" step="0.1">
      <div class="hint">Share of store-weeks where stock covers demand</div>
    </div>
    <div>
      <label for="mgn">Gross margin <span class="val" id="mgnV"></span></label>
      <input type="range" id="mgn" min="10" max="60" step="1" value="30">
      <div class="hint">Profit lost on each € of missed sales</div>
    </div>
    <div>
      <label for="hld">Holding cost per year <span class="val" id="hldV"></span></label>
      <input type="range" id="hld" min="5" max="50" step="1" value="25">
      <div class="hint">Cost of keeping stock, as a share of its cost value</div>
    </div>
  </section>

  <section class="kpis" aria-label="Headline results">
    <div class="kpi"><div class="k" id="kFreedK">Stock freed across the chain</div><div class="v" id="kFreed"></div>
      <div class="d">at cost value, LightGBM vs B3</div></div>
    <div class="kpi"><div class="k">Yearly cost saving</div><div class="v" id="kSave"></div>
      <div class="d">holding cost + lost profit</div></div>
    <div class="kpi"><div class="k">Safety buffer above forecast</div><div class="v" id="kBuf"></div>
      <div class="d" id="kBufD"></div></div>
    <div class="kpi"><div class="k">Lowest-cost service level</div><div class="v" id="kOpt"></div>
      <div class="d" id="kOptD"></div></div>
  </section>

  <section class="card" style="margin-top:16px" aria-label="Comparison table">
    <table>
      <thead><tr><th>Per store, per week</th><th>Best baseline (B3)</th><th>LightGBM</th><th>Difference</th></tr></thead>
      <tbody id="tbl"></tbody>
    </table>
  </section>

  <section class="card" aria-label="Cost by service level chart">
    <div style="font-weight:600;margin-bottom:8px">Cost per store-week by service level</div>
    <div class="chartbox"><canvas id="chart" role="img" aria-label="Line chart of cost per store-week against service level for B3 and LightGBM"></canvas></div>
  </section>

  <section class="note">
    <p><b>How it works.</b> Each store's weekly stock = forecast × a buffer sized from that store's own forecast errors in
    the backtest (Feb – Jun 2015), then tested on the unseen holdout weeks. Cost = excess stock × (1 − margin) × holding
    cost ÷ 52 + lost sales × margin.</p>
    <p><b>Limits.</b> Stock is in € of sales value (the data has no units). Yearly figures scale up 6 summer weeks.
    Assumptions are illustrative. Full method and code:
    <a href="https://github.com/namanrajyagor/rossmann-sales-forecasting">GitHub repository</a>.</p>
  </section>
</main>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const eur = (v, d = 0) => (v < 0 ? "−€" : "€") + Math.abs(v).toLocaleString("en-GB", {minimumFractionDigits: d, maximumFractionDigits: d});
const big = v => Math.abs(v) >= 1e6 ? (v < 0 ? "−€" : "€") + (Math.abs(v) / 1e6).toFixed(2) + "M" : eur(v);

function at(m, level, key) {           // value on a method's curve at an achieved service level
  const c = D.curves[m];
  for (let i = 1; i < c.length; i++) {
    if (c[i].achieved >= level) {
      const a = c[i - 1], b = c[i], span = b.achieved - a.achieved;
      return span <= 0 ? b[key] : a[key] + (b[key] - a[key]) * (level - a.achieved) / span;
    }
  }
  return c[c.length - 1][key];
}
const cost = (excess, lost, mg, hd) => excess * (1 - mg) * hd / 52 + lost * mg;

const svc = $("svc"), mgn = $("mgn"), hld = $("hld");
svc.min = D.min; svc.max = D.max; svc.value = Math.min(Math.max(95, D.min), D.max);

const css = getComputedStyle(document.documentElement);
const BLUE = css.getPropertyValue("--blue").trim(), GREY = css.getPropertyValue("--grey").trim(),
      MUTED = css.getPropertyValue("--muted").trim(), LINE = css.getPropertyValue("--line").trim();
let chart = null;

function update() {
  const s = +svc.value, mg = mgn.value / 100, hd = hld.value / 100;
  $("svcV").textContent = s.toFixed(1) + "%"; $("mgnV").textContent = mgn.value + "%"; $("hldV").textContent = hld.value + "%";

  const r = {};
  for (const m of ["B3", "LGBM"]) {
    const ex = at(m, s, "excess"), lo = at(m, s, "lost");
    r[m] = {excess: ex, lost: lo, buf: at(m, s, "buffer_pct"), cost: cost(ex, lo, mg, hd)};
  }
  const freed = (r.B3.excess - r.LGBM.excess) * D.stores * (1 - mg);
  const save = (r.B3.cost - r.LGBM.cost) * D.stores * 52;
  $("kFreedK").textContent = freed >= 0 ? "Stock freed across the chain" : "Extra stock needed across the chain";
  $("kFreed").textContent = big(Math.abs(freed));
  $("kSave").textContent = big(save);
  $("kBuf").textContent = r.LGBM.buf.toFixed(1) + "%";
  $("kBufD").textContent = "LightGBM, vs " + r.B3.buf.toFixed(1) + "% for B3";

  const curveCost = m => D.curves[m].filter(p => p.achieved >= 85).map(p => ({x: p.achieved, y: cost(p.excess, p.lost, mg, hd)}));
  const cl = curveCost("LGBM"), cb = curveCost("B3");
  const best = cl.reduce((a, b) => b.y < a.y ? b : a);
  const co = (1 - mg) * hd / 52;
  $("kOpt").textContent = best.x.toFixed(1) + "%";
  $("kOptD").textContent = "LightGBM on holdout · theory: " + (100 * mg / (mg + co)).toFixed(1) + "%";

  const rows = [["Excess stock (€)", "excess", 0], ["Lost sales (€)", "lost", 0], ["Cost (€)", "cost", 2]];
  $("tbl").innerHTML = rows.map(([name, k, d]) => {
    const diff = r.B3[k] - r.LGBM[k];
    return `<tr><td>${name}</td><td>${eur(r.B3[k], d)}</td><td>${eur(r.LGBM[k], d)}</td>` +
           `<td class="${diff > 0 ? "better" : ""}">${diff > 0 ? eur(diff, d) + " less" : eur(-diff, d) + " more"}</td></tr>`;
  }).join("");

  const ys = cl.concat(cb).map(p => p.y), yMin = Math.min(...ys), yMax = Math.max(...ys);
  const marker = [{x: s, y: yMin}, {x: s, y: yMax}];
  if (!window.Chart) return;
  if (!chart) {
    chart = new Chart($("chart"), {
      type: "line",
      data: {datasets: [
        {label: "Best baseline (B3)", data: cb, borderColor: GREY, backgroundColor: GREY, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4},
        {label: "LightGBM", data: cl, borderColor: BLUE, backgroundColor: BLUE, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4},
        {label: "Selected", data: marker, borderColor: MUTED, borderDash: [4, 4], borderWidth: 1, pointRadius: 0}]},
      options: {maintainAspectRatio: false, animation: false, interaction: {mode: "nearest", intersect: false},
        scales: {x: {type: "linear", min: Math.floor(D.min), max: 100, title: {display: true, text: "Service level achieved (%)", color: MUTED},
                     ticks: {color: MUTED}, grid: {color: LINE}},
                 y: {title: {display: true, text: "€ per store-week", color: MUTED},
                     ticks: {color: MUTED, callback: v => "€" + v}, grid: {color: LINE}}},
        plugins: {legend: {labels: {color: MUTED, filter: i => i.text !== "Selected"}},
                  tooltip: {filter: i => i.dataset.label !== "Selected",
                            callbacks: {title: i => i[0].parsed.x.toFixed(1) + "% service",
                                        label: i => i.dataset.label + ": " + eur(i.parsed.y, 2)}}}}
    });
  } else {
    chart.data.datasets[0].data = cb; chart.data.datasets[1].data = cl; chart.data.datasets[2].data = marker;
    chart.update();
  }
}
[svc, mgn, hld].forEach(el => el.addEventListener("input", update));
update();
</script>
</body>
</html>
"""

with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(HTML.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
print(f"Service level range both methods reach: {payload['min']}% to {payload['max']}%")
print(f"Points per curve: {len(data['B3'])} (B3), {len(data['LGBM'])} (LightGBM)")
print("Saved docs/index.html - double-click it to open in your browser")