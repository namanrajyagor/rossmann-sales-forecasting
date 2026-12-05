"""Step 3.1 - Clean the data and build leakage-safe features.
Every past-sales feature looks back at least 42 days (the forecast horizon), so it is known on the day the forecast is made.
Saves data/processed/features.pkl (git-ignored)."""
import numpy as np
import pandas as pd

HORIZON = 42  # days ahead we forecast; also the minimum lookback for any past-sales feature

train = pd.read_csv("data/raw/train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
store = pd.read_csv("data/raw/store.csv")

# ---------- 1. tag the gap stores and clean (decisions from docs/data_checks.md)
# gap stores = stores with fewer than 184 recorded days in Jul-Dec 2014. Tagged on the raw data, before cleaning,
# so the dropped rows below can't add stores to the list. Used to split the error analysis, never as a model input.
h2_days = train[train["Date"].between("2014-07-01", "2014-12-31")].groupby("Store")["Date"].nunique()
gap_ids = store.loc[~store["Store"].isin(h2_days[h2_days == 184].index), "Store"].values

bad = (train["Open"] == 1) & (train["Sales"] == 0)
print(f"Dropped open days with zero sales: {bad.sum()}")
train = train[~bad]

# ---------- 2. full calendar grid: one row per store per day, so "42 rows back" always means "42 days back"
all_days = pd.date_range(train["Date"].min(), train["Date"].max())
grid = pd.MultiIndex.from_product([store["Store"], all_days], names=["Store", "Date"]).to_frame(index=False)
df = grid.merge(train, on=["Store", "Date"], how="left").sort_values(["Store", "Date"]).reset_index(drop=True)
df["in_data"] = df["Open"].notna().astype(int)  # 0 = the 2014 gap, the dropped rows

df["is_gap_store"] = df["Store"].isin(gap_ids).astype(int)

# ---------- 3. calendar and known-in-advance features
df["dow"] = df["Date"].dt.day_of_week + 1
df["day"] = df["Date"].dt.day
df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year
df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
df["day_of_year"] = df["Date"].dt.day_of_year
df["state_holiday"] = df["StateHoliday"].map({"0": 0, "a": 1, "b": 2, "c": 3})

# days since the last closed day / until the next one (the opening calendar is planned, so it is known ahead)
closed_date = df["Date"].where(df["Open"] == 0)
last_closed = closed_date.groupby(df["Store"]).ffill()
next_closed = closed_date.groupby(df["Store"]).bfill()
df["days_since_closed"] = (df["Date"] - last_closed).dt.days.clip(upper=14).fillna(14)
df["days_until_closed"] = (next_closed - df["Date"]).dt.days.clip(upper=14).fillna(14)

# ---------- 4. store features
store["comp_dist_missing"] = store["CompetitionDistance"].isna().astype(int)
store["comp_open_unknown"] = store["CompetitionOpenSinceYear"].isna().astype(int)
p2 = store["Promo2"] == 1
store["promo2_start"] = pd.NaT
store.loc[p2, "promo2_start"] = pd.to_datetime(
    store.loc[p2, "Promo2SinceYear"].astype(int).astype(str) + "-W"
    + store.loc[p2, "Promo2SinceWeek"].astype(int).astype(str).str.zfill(2) + "-1", format="%G-W%V-%u")
store["promo2_start"] = pd.to_datetime(store["promo2_start"])
df = df.merge(store, on="Store", how="left")
df["store_type"] = df["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3})
df["assortment"] = df["Assortment"].map({"a": 0, "b": 1, "c": 2})

# months since the nearest competitor opened (negative = not open yet; blank = unknown)
df["comp_open_months"] = ((df["year"] - df["CompetitionOpenSinceYear"]) * 12
                          + (df["month"] - df["CompetitionOpenSinceMonth"])).clip(-12, 120)

# Promo2 running this month (the continuing promotion has a fixed published calendar)
months_of = {"Jan,Apr,Jul,Oct": [1, 4, 7, 10], "Feb,May,Aug,Nov": [2, 5, 8, 11], "Mar,Jun,Sept,Dec": [3, 6, 9, 12]}
in_month = pd.Series(False, index=df.index)
for interval, months in months_of.items():
    in_month |= (df["PromoInterval"] == interval) & df["month"].isin(months)
df["promo2_active"] = (in_month & (df["Date"] >= df["promo2_start"])).astype(int)

# ---------- 5. past-sales features (all shifted by at least 42 days)
df["sales_open"] = df["Sales"].where(df["Open"] == 1)  # closed days don't drag averages down
g = df.groupby("Store")["sales_open"]

# same weekday 6, 7, 8 ... 13 weeks earlier (42 = 6 x 7, so every lag lands on the same weekday)
same_dow = [g.shift(k) for k in range(HORIZON, HORIZON + 56, 7)]
df["lag_42"], df["lag_49"] = same_dow[0], same_dow[1]
df["dow_mean_8w"] = pd.concat(same_dow, axis=1).mean(axis=1)
df["lag_364"] = g.shift(364)  # same weekday one year earlier

# rolling level and volatility, ending 42 days back
df["_s"] = g.shift(HORIZON)
r = df.groupby("Store")["_s"]
df["roll_mean_28"] = r.transform(lambda x: x.rolling(28, min_periods=7).mean())
df["roll_mean_91"] = r.transform(lambda x: x.rolling(91, min_periods=20).mean())
df["roll_std_91"] = r.transform(lambda x: x.rolling(91, min_periods=20).std())

# how strongly this store usually reacts to promotions (promo vs non-promo average, last 91 days, ending 42 days back)
for flag, name in [(1, "_p"), (0, "_np")]:
    df[name] = df["sales_open"].where(df["Promo"] == flag).groupby(df["Store"]).shift(HORIZON)
    df[name] = df.groupby("Store")[name].transform(lambda x: x.rolling(91, min_periods=5).mean())
df["promo_ratio_91"] = df["_p"] / df["_np"]

# ---------- 6. target and save
df["log_sales"] = np.log1p(df["Sales"].where((df["Open"] == 1) & (df["Sales"] > 0)))
df = df.drop(columns=["_s", "_p", "_np", "StoreType", "Assortment", "PromoInterval", "Customers"])
floats = df.select_dtypes("float64").columns
df[floats] = df[floats].astype("float32")
df.to_pickle("data/processed/features.pkl")

# ---------- 7. checks
usable = (df["in_data"] == 1) & (df["Open"] == 1) & (df["Sales"] > 0)
print(f"Grid rows: {len(df):,} (stores x days = {df['Store'].nunique():,} x {df['Date'].nunique():,})")
print(f"Rows usable for training and scoring (open, sales > 0): {usable.sum():,}")
print(f"Gap stores tagged: {len(gap_ids)}")
print(f"Columns: {df.shape[1]}")
feat = ["lag_42", "dow_mean_8w", "lag_364", "roll_mean_28", "roll_mean_91", "promo_ratio_91", "comp_open_months"]
print("Share blank on usable rows:", (df.loc[usable, feat].isna().mean() * 100).round(1).to_dict())
print(f"Promo2 active on {df.loc[usable, 'promo2_active'].mean() * 100:.1f}% of usable rows")
s = df[df["Store"] == df["Store"].iloc[0]].set_index("Date")
d = s.index[200]
ok = np.isclose(s.loc[d, "lag_42"], s.loc[d - pd.Timedelta(days=42), "sales_open"], equal_nan=True)
print(f"Leakage check (lag_42 equals sales exactly 42 days earlier): {'OK' if ok else 'FAILED'}")
print("Saved data/processed/features.pkl")