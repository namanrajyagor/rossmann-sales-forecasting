"""Step 2.1 - Data checks for Rossmann: structure, date coverage, gaps, closures, promotions,
store details and the leakage audit. Nothing is changed or saved."""
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 60)

train = pd.read_csv("data/raw/train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
store = pd.read_csv("data/raw/store.csv")

# ---------- 1. structure
print("=== 1. STRUCTURE ===")
print(f"train: {len(train):,} rows x {train.shape[1]} columns | store: {len(store):,} rows x {store.shape[1]} columns")
print(f"Stores in train: {train['Store'].nunique():,} | in store.csv: {store['Store'].nunique():,}")
print(f"Date range: {train['Date'].min():%d %b %Y} to {train['Date'].max():%d %b %Y} "
      f"({train['Date'].nunique():,} distinct days)")
print(f"Duplicate store-days: {train.duplicated(['Store', 'Date']).sum():,}")
print(f"DayOfWeek matches the date: {(train['DayOfWeek'] == train['Date'].dt.day_of_week + 1).mean() * 100:.1f}%")
print("Missing values in train:", train.isna().sum()[train.isna().sum() > 0].to_dict() or "none")

# ---------- 2. date coverage per store
print("\n=== 2. DATE COVERAGE PER STORE ===")
days_per_store = train.groupby("Store")["Date"].nunique()
full = train["Date"].nunique()
print(days_per_store.value_counts().sort_index(ascending=False).rename("stores").to_string())
gap_stores = days_per_store[days_per_store < full].index
print(f"Stores with missing days: {len(gap_stores)}")
if len(gap_stores):
    all_days = pd.date_range(train["Date"].min(), train["Date"].max())
    sample = gap_stores[0]
    missing = all_days.difference(train.loc[train["Store"] == sample, "Date"])
    print(f"Example store {sample}: {len(missing)} missing days, {missing.min():%d %b %Y} to {missing.max():%d %b %Y}")
    starts = (train[train["Store"].isin(gap_stores)].groupby("Store")["Date"]
              .apply(lambda d: all_days.difference(d).min()))
    print("First missing day across gap stores:", starts.value_counts().head(3).to_dict())

# ---------- 3. closures and zero sales
print("\n=== 3. OPEN / CLOSED DAYS ===")
print(f"Closed store-days: {(train['Open'] == 0).sum():,} ({(train['Open'] == 0).mean() * 100:.1f}%)")
print(f"Closed days with sales > 0: {((train['Open'] == 0) & (train['Sales'] > 0)).sum():,}")
print(f"Open days with sales = 0: {((train['Open'] == 1) & (train['Sales'] == 0)).sum():,}")
print("Stores ever open on a Sunday:",
      f"{train[(train['DayOfWeek'] == 7) & (train['Open'] == 1)]['Store'].nunique()}")

# ---------- 4. sales patterns (open days)
o = train[(train["Open"] == 1) & (train["Sales"] > 0)].copy()
print("\n=== 4. SALES PATTERNS (open days, sales > 0) ===")
print(f"Daily sales per store: median {o['Sales'].median():,.0f} | mean {o['Sales'].mean():,.0f} | "
      f"min {o['Sales'].min():,} | max {o['Sales'].max():,}")
print("Mean sales by weekday:", o.groupby("DayOfWeek")["Sales"].mean().round(0).to_dict())
promo = o.groupby("Promo")["Sales"].mean()
print(f"Promo uplift (mean sales, promo vs not): {promo.get(1, float('nan')):,.0f} vs {promo.get(0, float('nan')):,.0f} "
      f"= {(promo.get(1) / promo.get(0) - 1) * 100:+.1f}%")
print("StateHoliday values (all rows):", train["StateHoliday"].value_counts().to_dict())
print("Mean sales by month:", o.groupby(o["Date"].dt.month)["Sales"].mean().round(0).to_dict())

# ---------- 5. store details
print("\n=== 5. STORE DETAILS ===")
print(store.isna().sum()[store.isna().sum() > 0].rename("missing").to_string())
print("StoreType:", store["StoreType"].value_counts().to_dict(), "| Assortment:", store["Assortment"].value_counts().to_dict())
print("Promo2 stores:", int(store["Promo2"].sum()), "| PromoInterval:", store["PromoInterval"].value_counts().to_dict())
print(f"Promo2 = 0 but Promo2SinceYear filled: {((store['Promo2'] == 0) & store['Promo2SinceYear'].notna()).sum()}")

# ---------- 6. leakage audit
print("\n=== 6. LEAKAGE AUDIT ===")
corr = o[["Sales", "Customers"]].corr().iloc[0, 1]
print(f"Correlation of Sales with Customers (same day): {corr:.3f}")
print("-> Customers is only known on the day itself, so it can NOT be used to forecast six weeks ahead.")