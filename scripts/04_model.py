"""Step 4.1 - LightGBM walk-forward backtest.
For each window: train only on days up to the cutoff, forecast the 42 days after it, score on the same rows as the baselines.
Settings are fixed in advance (not tuned on any test window), so the scores are honest.
Saves outputs/model_scores.csv, outputs/feature_importance.csv and data/processed/model_forecasts.pkl."""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import WINDOWS, BACKTEST, scored, wape, rmspe, bias

FEATURES = [
    # store
    "Store", "store_type", "assortment", "CompetitionDistance", "comp_dist_missing", "comp_open_months", "Promo2",
    # calendar and plans known in advance
    "dow", "day", "month", "week_of_year", "day_of_year", "Promo", "promo2_active", "state_holiday", "SchoolHoliday",
    "days_since_closed", "days_until_closed",
    # past sales, all at least 42 days old
    "lag_42", "lag_49", "dow_mean_8w", "lag_364", "roll_mean_28", "roll_mean_91", "roll_std_91", "promo_ratio_91",
]
PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 42, "verbose": -1}
ROUNDS = 1000

df = pd.read_pickle("data/processed/features.pkl")
df["Sales"] = df["Sales"].astype("float64")
df = df[scored(df)].copy()
base = pd.read_pickle("data/processed/baseline_forecasts.pkl")[["Store", "Date", "B3"]]
keep = ["Store", "Date", "Sales", "Promo", "dow", "state_holiday", "SchoolHoliday", "store_type", "assortment",
        "is_gap_store", "days_until_closed"]

forecasts, importance = [], []
for w in WINDOWS.itertuples():
    t0 = time.time()
    tr = df[df["Date"] <= w.cutoff]
    te = df[df["Date"].between(w.start, w.end)]
    assert tr["Date"].max() <= w.cutoff  # no training row from inside or after the window

    data = lgb.Dataset(tr[FEATURES], tr["log_sales"], categorical_feature=["Store"])
    model = lgb.train(PARAMS, data, num_boost_round=ROUNDS)

    out = te[keep].copy()
    out["window"] = w.window
    out["LGBM"] = np.expm1(model.predict(te[FEATURES]))
    forecasts.append(out)
    importance.append(pd.Series(model.feature_importance("gain"), index=FEATURES, name=w.window))
    print(f"{w.window}: trained on {len(tr):,} rows up to {w.cutoff:%d %b %Y}, "
          f"forecast {len(te):,} rows, WAPE {wape(out['Sales'], out['LGBM']):.2f}% ({time.time() - t0:.0f}s)")

fc = pd.concat(forecasts, ignore_index=True).merge(base, on=["Store", "Date"], how="left")
assert fc["B3"].notna().all()  # same rows as the baselines
fc.to_pickle("data/processed/model_forecasts.pkl")

# ---------- scores: model vs best baseline, per window
rows = []
for win in WINDOWS["window"]:
    p = fc[fc["window"] == win]
    for m in ["B3", "LGBM"]:
        rows.append({"window": win, "method": m, "WAPE": wape(p["Sales"], p[m]), "RMSPE": rmspe(p["Sales"], p[m]),
                     "bias": bias(p["Sales"], p[m]), "rows": len(p)})
scores = pd.DataFrame(rows)
scores.round(2).to_csv("outputs/model_scores.csv", index=False)

imp = pd.concat(importance, axis=1)
imp = (imp / imp.sum() * 100).mean(axis=1).sort_values(ascending=False).rename("gain_share_pct")
imp.round(2).to_csv("outputs/feature_importance.csv")

pd.set_option("display.width", 200)
print("\n=== WAPE % by window (lower is better) ===")
print(scores.pivot(index="method", columns="window", values="WAPE").round(2).to_string())

for label, wins in [("BACKTEST W1-W3", BACKTEST), ("HOLDOUT W4", ["W4"])]:
    p = fc[fc["window"].isin(wins)]
    s = pd.DataFrame({m: {"WAPE": wape(p["Sales"], p[m]), "RMSPE": rmspe(p["Sales"], p[m]), "bias": bias(p["Sales"], p[m])}
                      for m in ["B3", "LGBM"]}).T
    gain = (1 - s.loc["LGBM", "WAPE"] / s.loc["B3", "WAPE"]) * 100
    print(f"\n=== {label} ===")
    print(s.round(2).to_string())
    print(f"-> LightGBM error is {gain:.1f}% lower than the best baseline (B3)")

print("\n=== Top 10 features (share of total gain, average over windows) ===")
print(imp.head(10).round(1).to_string())
print("\nSaved outputs/model_scores.csv, outputs/feature_importance.csv, data/processed/model_forecasts.pkl")