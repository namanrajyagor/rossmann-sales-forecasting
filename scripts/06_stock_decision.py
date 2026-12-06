"""Step 5.1 - Turn forecast errors into a stock decision.
Each store gets a weekly stock level = forecast x a safety buffer. The buffer is sized from how wrong that store's
forecasts were in the backtest (W1-W3), then tested on the unseen holdout weeks (W4). Done for B3 and LightGBM,
so the value of the better forecast is measured in euros of stock and lost sales, at the same service level.
Stock is in euros of sales value (the data has no units). Business assumptions are set at the top and can be changed.
Saves 4 tables in outputs/ (stock_tradeoff, stock_by_service_level, stock_value, stock_plan_W4) and 2 charts."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import BACKTEST

# ---------- business assumptions (adjustable)
MARGIN = 0.30              # gross margin: a lost € of sales loses €0.30 of profit
HOLDING_RATE_YEAR = 0.25   # yearly cost of holding stock (capital, space, handling, shrink) as a share of its cost value
POLICY_LEVELS = [0.90, 0.95, 0.98]  # service levels to report: share of store-weeks where stock covers demand
N_STORES = 1115
METHODS = {"B3": "Best baseline (B3)", "LGBM": "LightGBM"}

# ---------- 1. weekly store totals (a store is restocked once a week; the order is planned 6 weeks ahead)
fc = pd.read_pickle("data/processed/model_forecasts.pkl")
fc["week"] = (fc["Date"] - fc.groupby("window")["Date"].transform("min")).dt.days // 7 + 1
wk = fc.groupby(["window", "Store", "week"], as_index=False).agg(
    actual=("Sales", "sum"), B3=("B3", "sum"), LGBM=("LGBM", "sum"), store_type=("store_type", "first"))
wk = wk[(wk["actual"] > 0) & (wk["B3"] > 0) & (wk["LGBM"] > 0)]
cal, test = wk[wk["window"].isin(BACKTEST)].copy(), wk[wk["window"] == "W4"].copy()
print(f"Store-weeks: {len(cal):,} to size the buffers (W1-W3), {len(test):,} to test them (W4 holdout)")


# ---------- 2. size the buffer per store from its own backtest errors
def fit_buffers(cal, m):
    """Per store: average log error (bias) and its spread. Stores with < 6 weeks borrow their store type's values.
    Returns the store table and the pooled standardised errors, whose quantiles set the multiplier for any
    service level (so fat tails in real errors are included, instead of assuming a normal curve)."""
    e = np.log(cal["actual"] / cal[m])
    g = e.groupby(cal["Store"])
    s = pd.DataFrame({"mu": g.mean(), "sigma": g.std(ddof=1), "n": g.size()})
    s["store_type"] = cal.groupby("Store")["store_type"].first()
    by_type = e.groupby(cal["store_type"]).agg(["mean", "std"])
    few = s["n"] < 6
    s.loc[few, "mu"] = s.loc[few, "store_type"].map(by_type["mean"])
    s.loc[few, "sigma"] = s.loc[few, "store_type"].map(by_type["std"])
    s["sigma"] = s["sigma"].clip(lower=0.01)
    z = (e - cal["Store"].map(s["mu"])) / cal["Store"].map(s["sigma"])
    return s, z


def apply_policy(test, m, s, z, target):
    """Stock for each holdout store-week at a target service level, and what happened against actual sales."""
    t = test[test["Store"].isin(s.index)].copy()
    t["stock"] = t[m] * np.exp(t["Store"].map(s["mu"]) + z.quantile(target) * t["Store"].map(s["sigma"]))
    t["excess"] = (t["stock"] - t["actual"]).clip(lower=0)   # stock left over above demand (sales value)
    t["lost"] = (t["actual"] - t["stock"]).clip(lower=0)     # demand not covered = lost sales
    t["cost"] = (t["excess"] * (1 - MARGIN) * HOLDING_RATE_YEAR / 52   # holding the extra stock one more week
                 + t["lost"] * MARGIN)                                  # profit lost on missed sales
    return t


def summarise(t, m, target):
    return {"method": m, "target": target * 100, "achieved": (t["actual"] <= t["stock"]).mean() * 100,
            "fill_rate": (1 - t["lost"].sum() / t["actual"].sum()) * 100,
            "buffer_pct": (t["stock"].sum() / t[m].sum() - 1) * 100, "excess": t["excess"].mean(),
            "lost": t["lost"].mean(), "cost": t["cost"].mean()}


fits = {m: fit_buffers(cal, m) for m in METHODS}

# full trade-off curve: many target levels, scored on the holdout weeks
curve = pd.DataFrame([summarise(apply_policy(test, m, *fits[m], a), m, a)
                      for m in METHODS for a in np.arange(0.30, 0.9951, 0.005)])
curve.round(3).to_csv("outputs/stock_tradeoff.csv", index=False)

pd.set_option("display.width", 200)
print(f"Assumptions: gross margin {MARGIN:.0%}, holding cost {HOLDING_RATE_YEAR:.0%} a year of stock cost value")
print("\n=== POLICY RESULTS ON HOLDOUT W4 (per store per week, € of sales value) ===")
pol = curve[curve["target"].round(1).isin([a * 100 for a in POLICY_LEVELS])]
pol.round(2).to_csv("outputs/stock_by_service_level.csv", index=False)
print(pol.rename(columns={"target": "target %", "achieved": "achieved %", "fill_rate": "fill rate %",
                          "buffer_pct": "buffer %", "excess": "avg excess stock €", "lost": "avg lost sales €",
                          "cost": "avg cost €"}).round(1).to_string(index=False))


# ---------- 3. the business case: compare at the SAME achieved service level
def at_service(m, level, col):
    """Value of col where the method's curve reaches this achieved service level (blank if the curve never gets there)."""
    c = curve[curve["method"] == m].sort_values("target")
    x = np.maximum.accumulate(c["achieved"].values)
    return np.interp(level, x, c[col].values) if x.min() <= level <= x.max() else np.nan


print("\n=== VALUE OF THE BETTER FORECAST at the same achieved service level (holdout W4, 1,115 stores) ===")
value = []
for lvl in [90, 95, 98]:
    d = {col: at_service("B3", lvl, col) - at_service("LGBM", lvl, col) for col in ["excess", "lost", "cost"]}
    if np.isnan(d["excess"]):
        print(f"{lvl}%: not compared, one of the methods never reaches exactly this level")
        continue
    freed = d["excess"] * N_STORES * (1 - MARGIN)          # stock tied up, at cost value
    value.append({"service": lvl, "excess_less_per_store_week": d["excess"], "lost_sales_less_per_store_week": d["lost"],
                  "stock_freed_at_cost": freed, "yearly_cost_saving": d["cost"] * N_STORES * 52})
    print(f"{lvl}% of store-weeks covered: LightGBM holds €{d['excess']:,.0f} less excess stock "
          f"and loses €{d['lost']:,.0f} less in sales per store-week -> €{freed / 1e6:,.2f}M of stock (at cost) freed "
          f"across the chain, total cost €{d['cost'] * N_STORES * 52 / 1e6:,.2f}M a year lower")
pd.DataFrame(value).round(0).to_csv("outputs/stock_value.csv", index=False)

cu, co = MARGIN, (1 - MARGIN) * HOLDING_RATE_YEAR / 52
print(f"\nNewsvendor rule: cost-minimising service level = cu / (cu + co) = {cu:.2f} / ({cu:.2f} + {co:.4f}) "
      f"= {cu / (cu + co):.1%}")
print("Lowest-cost level found on the holdout:",
      {m: f"{curve.loc[curve[curve['method'] == m]['cost'].idxmin(), 'achieved']:.1f}% covered" for m in METHODS})

# ---------- 4. the plan a store manager would get (LightGBM, 95% target)
plan = apply_policy(test, "LGBM", *fits["LGBM"], 0.95)[["Store", "week", "LGBM", "stock", "actual"]].rename(
    columns={"LGBM": "forecast", "stock": "stock_95"})
plan["buffer_pct"] = (plan["stock_95"] / plan["forecast"] - 1) * 100
plan["covered"] = plan["actual"] <= plan["stock_95"]
plan["review"] = plan["buffer_pct"] > 40   # unusually large buffer: a planner should check this store by hand
# actual sales stay out of the saved file (competition data is not re-shared); "covered" keeps the result
plan.drop(columns="actual").round(1).to_csv("outputs/stock_plan_W4.csv", index=False)
buf = plan.groupby("Store")["buffer_pct"].mean()
print(f"\n=== STOCK PLAN (LightGBM, 95% target) ===\nBuffer above forecast per store: median {buf.median():.1f}% | "
      f"lowest {buf.min():.1f}% | 90th percentile {buf.quantile(0.9):.1f}% | highest {buf.max():.1f}%")
ex = buf.sort_values().index[len(buf) // 2]
print(f"Example, store {ex} (median buffer), 6 holdout weeks:")
print(plan[plan["Store"] == ex].round(0).to_string(index=False))
flag = buf[buf > 40].sort_values(ascending=False)
print(f"\nStores flagged for manual review (buffer > 40%): {len(flag)}")
if len(flag):
    info = fits["LGBM"][0].loc[flag.index, ["n", "mu", "sigma"]].assign(buffer_pct=flag)
    info["avg_backtest_error_pct"] = (np.exp(info["mu"]) - 1) * 100   # + = forecasts were too low
    print(info.drop(columns="mu").head(10).round(2).to_string())

# ---------- 5. charts
BLUE, GREY, INK, MUTED = "#257de0", "#a3a3a3", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
for col, ylabel, title, fname in [
        ("excess", "Average excess stock per store-week (€)", "Stock needed to reach each service level",
         "images/04_stock_vs_service.png"),
        ("cost", "Average cost per store-week (€)", "Cost of holding stock + lost profit, by service level",
         "images/05_cost_vs_service.png")]:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m, color in [("B3", GREY), ("LGBM", BLUE)]:
        c = curve[(curve["method"] == m) & (curve["achieved"] >= 85)]
        ax.plot(c["achieved"], c[col], color=color, lw=2, label=METHODS[m])
    for lvl in [90, 95, 98]:
        ax.axvline(lvl, color="#eeeeee", lw=1, zorder=0)
    ax.set_xlabel("Service level achieved on holdout: % of store-weeks where stock covered demand")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("€{x:,.0f}"))
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
print("\nSaved outputs/stock_tradeoff.csv, stock_by_service_level.csv, stock_value.csv, stock_plan_W4.csv "
      "and images/04_stock_vs_service.png, 05_cost_vs_service.png")