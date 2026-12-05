"""Step 3.2 - Walk-forward backtest of three simple baselines.
For each window, every baseline only sees data up to the day before the window starts, then forecasts all 42 days.
Saves outputs/baseline_scores.csv and data/processed/baseline_forecasts.pkl."""
import pandas as pd
from common import WINDOWS, BACKTEST, scored, wape, rmspe, bias

df = pd.read_pickle("data/processed/features.pkl")
df["Sales"] = df["Sales"].astype("float64")  # full precision for the error sums
cols = ["Store", "Date", "dow", "Promo", "Sales", "is_gap_store"]
hist_all = df[scored(df)][cols]  # open days with sales > 0

forecasts = []
for w in WINDOWS.itertuples():
    hist = hist_all[hist_all["Date"] <= w.cutoff]
    target = df[scored(df) & df["Date"].between(w.start, w.end)][cols].copy()
    target["window"] = w.window

    # B1 last week: the most recent sale on the same weekday before the cutoff
    b1 = hist.sort_values("Date").groupby(["Store", "dow"])["Sales"].last().rename("B1")
    # B2: median of the same weekday over the last 8 weeks
    b2 = (hist[hist["Date"] > w.cutoff - pd.Timedelta(weeks=8)]
          .groupby(["Store", "dow"])["Sales"].median().rename("B2"))
    # B3: median of the same weekday and promo status over the last 13 weeks (~3 months)
    b3 = (hist[hist["Date"] > w.cutoff - pd.Timedelta(weeks=13)]
          .groupby(["Store", "dow", "Promo"])["Sales"].median().rename("B3"))
    store_med = (hist[hist["Date"] > w.cutoff - pd.Timedelta(weeks=8)]
                 .groupby("Store")["Sales"].median().rename("store_med"))

    target = (target.join(b1, on=["Store", "dow"]).join(b2, on=["Store", "dow"])
              .join(b3, on=["Store", "dow", "Promo"]).join(store_med, on="Store"))
    # fallbacks when a combination has no history (e.g. a rare Sunday opening): B3 -> B2 -> store median
    target["fallback"] = target[["B1", "B2", "B3"]].isna().any(axis=1).astype(int)
    target["B3"] = target["B3"].fillna(target["B2"])
    for b in ["B1", "B2", "B3"]:
        target[b] = target[b].fillna(target["store_med"])
    forecasts.append(target.drop(columns="store_med"))

fc = pd.concat(forecasts, ignore_index=True)
fc.to_pickle("data/processed/baseline_forecasts.pkl")

# ---------- scores per window and baseline
rows = []
for win in WINDOWS["window"]:
    part = fc[fc["window"] == win]
    for b in ["B1", "B2", "B3"]:
        rows.append({"window": win, "baseline": b, "WAPE": wape(part["Sales"], part[b]),
                     "RMSPE": rmspe(part["Sales"], part[b]), "bias": bias(part["Sales"], part[b]), "rows": len(part)})
scores = pd.DataFrame(rows)
scores.round(2).to_csv("outputs/baseline_scores.csv", index=False)

pd.set_option("display.width", 200)
print("=== WINDOWS ===")
print(WINDOWS.assign(**{c: WINDOWS[c].dt.strftime("%d %b %Y") for c in ["start", "end", "cutoff"]}).to_string(index=False))
print(f"\nRows forecast: {len(fc):,} | rows that needed a fallback: {fc['fallback'].sum():,}")

print("\n=== WAPE % by window (lower is better) ===")
print(scores.pivot(index="baseline", columns="window", values="WAPE").round(2).to_string())

bt = fc[fc["window"].isin(BACKTEST)]
summary = pd.DataFrame({b: {"WAPE": wape(bt["Sales"], bt[b]), "RMSPE": rmspe(bt["Sales"], bt[b]),
                            "bias": bias(bt["Sales"], bt[b])} for b in ["B1", "B2", "B3"]}).T
print("\n=== BACKTEST W1-W3 combined (used to pick the best baseline) ===")
print(summary.round(2).to_string())
best = summary["WAPE"].idxmin()
print(f"\nBest baseline on the backtest: {best} (WAPE {summary.loc[best, 'WAPE']:.2f}%)")

print("\n=== WAPE % for gap stores vs other stores (backtest) ===")
gap = pd.DataFrame({name: {b: wape(p["Sales"], p[b]) for b in ["B1", "B2", "B3"]}
                    for name, p in [("other stores", bt[bt["is_gap_store"] == 0]), ("gap stores", bt[bt["is_gap_store"] == 1])]}).T
print(gap.round(2).to_string())
print("\nSaved outputs/baseline_scores.csv and data/processed/baseline_forecasts.pkl")