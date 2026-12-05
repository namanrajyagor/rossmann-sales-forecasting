"""Step 4.2 - Error analysis: where LightGBM beats the best baseline (B3) and where it still struggles.
Uses the backtest windows W1-W3 only, so the W4 holdout stays untouched by any decision.
Saves outputs/error_analysis.csv and three charts in images/."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from common import BACKTEST, wape, bias

BLUE, GREY, INK, MUTED = "#257de0", "#a3a3a3", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})

fc = pd.read_pickle("data/processed/model_forecasts.pkl")
bt = fc[fc["window"].isin(BACKTEST)].copy()

# ---------- 1. error by segment
bt["segment_store_type"] = "type " + bt["store_type"].map({0: "a", 1: "b", 2: "c", 3: "d"})
bt["segment_assortment"] = "assortment " + bt["assortment"].map({0: "a (basic)", 1: "b (extra)", 2: "c (extended)"})
bt["segment_promo"] = np.where(bt["Promo"] == 1, "promo day", "no promo")
bt["segment_school"] = np.where(bt["SchoolHoliday"] == 1, "school holiday", "no school holiday")
bt["segment_gap"] = np.where(bt["is_gap_store"] == 1, "gap stores", "other stores")
# the day before a closure that is NOT a normal Sunday (holidays such as Easter, 1 May)
pre = (bt["days_until_closed"] == 1) & (bt["dow"] != 6)
bt["segment_closure"] = np.where(pre, "day before a holiday closure", "other days")
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
bt["segment_weekday"] = pd.Categorical(bt["dow"].map(dict(enumerate(days, 1))), categories=days, ordered=True)
# how far into the 6-week window the day is
starts = bt.groupby("window")["Date"].transform("min")
bt["segment_week"] = "week " + ((bt["Date"] - starts).dt.days // 7 + 1).astype(str)

rows = []
for col in [c for c in bt.columns if c.startswith("segment_")]:
    for val, p in bt.groupby(col, observed=True):
        b3, lg = wape(p["Sales"], p["B3"]), wape(p["Sales"], p["LGBM"])
        rows.append({"dimension": col.replace("segment_", ""), "segment": val, "rows": len(p),
                     "B3_WAPE": b3, "LGBM_WAPE": lg, "improvement_pct": (1 - lg / b3) * 100,
                     "LGBM_bias": bias(p["Sales"], p["LGBM"])})
seg = pd.DataFrame(rows)
seg.round(2).to_csv("outputs/error_analysis.csv", index=False)

pd.set_option("display.width", 200)
print("=== WAPE % BY SEGMENT (backtest W1-W3) ===")
for dim, p in seg.groupby("dimension", sort=False):
    print(f"\n[{dim}]")
    print(p.drop(columns="dimension").set_index("segment").round(2).to_string())

# ---------- 2. store level: how many stores improve, and the hardest stores
bt["ae_B3"], bt["ae_LGBM"] = (bt["Sales"] - bt["B3"]).abs(), (bt["Sales"] - bt["LGBM"]).abs()
st = bt.groupby("Store").agg(sales=("Sales", "sum"), ae_B3=("ae_B3", "sum"), ae_LGBM=("ae_LGBM", "sum"),
                             avg_daily_sales=("Sales", "mean"), store_type=("segment_store_type", "first"),
                             gap=("is_gap_store", "first"))
st["B3"], st["LGBM"] = st["ae_B3"] / st["sales"] * 100, st["ae_LGBM"] / st["sales"] * 100
st = st.drop(columns=["sales", "ae_B3", "ae_LGBM"])
st["gain"] = st["B3"] - st["LGBM"]
print(f"\n=== STORES ===\nLightGBM beats B3 in {(st['gain'] > 0).mean() * 100:.1f}% of stores "
      f"({(st['gain'] > 0).sum()} of {len(st)})")
print(f"Store WAPE, LightGBM: median {st['LGBM'].median():.2f}% | 90th percentile {st['LGBM'].quantile(0.9):.2f}% | "
      f"worst {st['LGBM'].max():.2f}%")
print("\nHardest 10 stores for LightGBM:")
print(st.sort_values("LGBM", ascending=False).head(10).round(2).to_string())

# ---------- 3. charts
win = pd.DataFrame({m: {w: wape(p["Sales"], p[m]) for w, p in fc.groupby("window")} for m in ["B3", "LGBM"]})
labels = ["W1\nFeb-Mar", "W2\nMar-May (Easter)", "W3\nMay-Jun", "W4 holdout\nJun-Jul"]
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(win))
for i, (m, color, name) in enumerate([("B3", GREY, "Best baseline (B3)"), ("LGBM", BLUE, "LightGBM")]):
    bars = ax.bar(x + (i - 0.5) * 0.36, win[m], 0.34, color=color, label=name)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, color=INK, fontsize=9)
ax.set_xticks(x, labels)
ax.set_ylabel("WAPE % (lower is better)")
ax.set_ylim(0, win.values.max() * 1.2)
ax.yaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
ax.set_title("Forecast error by walk-forward window", loc="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig("images/01_error_by_window.png", dpi=200)

show = seg[seg["dimension"].isin(["store_type", "promo", "school", "closure", "gap"])].iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5.6))
y = np.arange(len(show))
ax.barh(y + 0.19, show["B3_WAPE"], 0.36, color=GREY, label="Best baseline (B3)")
bars = ax.barh(y - 0.19, show["LGBM_WAPE"], 0.36, color=BLUE, label="LightGBM")
ax.bar_label(bars, fmt="%.1f%%", padding=3, color=INK, fontsize=9)
ax.set_yticks(y, [f"{s}  (n={n:,})" for s, n in zip(show["segment"], show["rows"])])
ax.set_xlabel("WAPE % (lower is better), backtest W1-W3")
ax.xaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
fig.suptitle("Where the model gains most", x=0.02, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig("images/02_error_by_segment.png", dpi=200)

# one typical store through the Easter window: actual vs both forecasts
mid = st[st["gap"] == 0]["avg_daily_sales"]
store_id = (mid - mid.median()).abs().idxmin()
s = fc[(fc["Store"] == store_id) & (fc["window"] == "W2")].sort_values("Date")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(s["Date"], s["Sales"], color=INK, lw=2, marker="o", ms=4, label="Actual")
ax.plot(s["Date"], s["LGBM"], color=BLUE, lw=2, label=f"LightGBM (WAPE {wape(s['Sales'], s['LGBM']):.1f}%)")
ax.plot(s["Date"], s["B3"], color=GREY, lw=2, ls="--", label=f"Best baseline B3 (WAPE {wape(s['Sales'], s['B3']):.1f}%)")
ax.set_ylabel("Daily sales (€)")
ax.yaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
ax.set_ylim(0, s[["Sales", "LGBM", "B3"]].values.max() * 1.25)
ax.set_title(f"Store {store_id} (a typical store) through the Easter window, forecast 6 weeks ahead",
             loc="left", color=INK, fontsize=12)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout()
fig.savefig("images/03_example_store_easter.png", dpi=200)
print(f"\nExample store for chart 3: {store_id}")
print("Saved outputs/error_analysis.csv and images/01_error_by_window.png, 02_error_by_segment.png, "
      "03_example_store_easter.png")