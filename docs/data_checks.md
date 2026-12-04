# Data checks: findings and decisions

Script: `scripts/01_data_checks.py` (it only reads the data and changes nothing).
Data: Rossmann Store Sales (Kaggle), `train.csv` and `store.csv`, downloaded 4 Dec 2026.

## Summary

The data is clean in structure: no duplicates, no missing values in the daily sales table, and weekdays match the dates.
There are four issues that affect the forecast, and each one has a decision below:

1. **180 stores are missing six months of data** (1 Jul – 31 Dec 2014).
2. **54 rows look like recording errors** (store open, zero sales).
3. **Only 33 stores ever open on Sundays**, so Sunday figures describe a small special group.
4. **Customers is leakage**: it tracks sales closely (correlation 0.824) but is only known after the day ends.

## 1. Structure

| Check | Result |
|---|---|
| Rows in `train.csv` | 1,017,209 store-days, 9 columns |
| Stores | 1,115 in `train.csv`, 1,115 in `store.csv` (all match) |
| Date range | 1 Jan 2013 to 31 Jul 2015 (942 days) |
| Duplicate store-days | 0 |
| `DayOfWeek` matches the date | 100% |
| Missing values in `train.csv` | None |

**Note:** `StateHoliday` mixes the number `0` and the text `"0"` in the raw file. It is read as text so both count as one category.
Values: `0` = none (986,159), `a` = public holiday (20,260), `b` = Easter (6,690), `c` = Christmas (4,100).

## 2. Date coverage: the gap stores

| Days of data | Stores |
|---|---|
| 942 (complete) | 934 |
| 941 | 1 (missing only 1 Jan 2013) |
| 758 | 180 (each missing the same 184 days, 1 Jul – 31 Dec 2014) |

The 180 stores share exactly the same missing period, so this is a gap in what was recorded, not 180 separate closures.
The data doesn't say why, so we don't guess a reason.

**Decisions:**
- **No filling in.** Making up six months of sales would add invented data to training.
- **The backtest isn't affected.** The four 42-day test windows run from 14 Feb to 31 Jul 2015, all after the gap.
- **Features that look far back** (for example, the same week last year) will be blank for these stores in some periods.
  LightGBM handles blanks natively, so they stay blank instead of being filled with a guess.
- **Baselines still work.** Every gap store has data from 1 Jan 2015 onwards, enough for the 8-week (B2) and ~3-month (B3) medians,
  although B3 sees fewer weeks for these stores in the first test window.
- **They are reported as their own group** in the error analysis, to check whether the forecast is worse for them.

## 3. Open and closed days

| Check | Result |
|---|---|
| Closed store-days | 172,817 (17.0%) |
| Closed days with sales > 0 | 0 |
| Open days with sales = 0 | 54 |
| Stores ever open on a Sunday | 33 |

**Decisions:**
- **Closed days are not forecast and not scored.** The planned opening calendar is treated as known, so a closed day's forecast is simply 0.
  Including them would make every method look better than it is.
- **The 54 open days with zero sales are dropped** from training and scoring. A store that is open and sells nothing all day
  is almost certainly a recording error, and keeping these rows would also break RMSPE (it divides by actual sales).
- **Sundays are treated as special.** Only 33 stores open on Sundays, so the high Sunday average describes those stores, not Sundays in general.

## 4. Sales patterns (open days with sales > 0)

| Measure | Value |
|---|---|
| Daily sales per store | median €6,369, mean €6,956, range €46 to €41,551 |
| By weekday (mean) | Mon 8,216, Tue 7,088, Wed 6,729, Thu 6,768, Fri 7,073, Sat 5,875, Sun 8,225 (33 stores only) |
| Promo days vs non-promo days | 8,229 vs 5,930 (+38.8%) |
| By month (mean) | lowest Sep 6,547, highest Dec 8,609 (about 23% above the average month) |

**What this means:**
- **Promotions are the strongest known driver.** The +38.8% is a raw comparison, not the true effect of a promo,
  because promo days can also differ in weekday and season. The model learns the effect alongside those factors.
  Planned promotions are known in advance, so they are a valid input.
- **The weekly pattern is strong** (Monday high, Saturday low). This is why the baselines are built per store and weekday.
- **December needs the most stock.** Higher sales usually come with bigger forecast errors, which feeds into the safety stock decision later.

## 5. Store details (`store.csv`)

| Field | Missing | Why, and the decision |
|---|---|---|
| `Promo2SinceWeek`, `Promo2SinceYear`, `PromoInterval` | 544 each | Exactly the 544 stores **not** in Promo2 (1,115 − 571). The field doesn't apply to them. It's not truly missing, so it's left blank. |
| `CompetitionOpenSinceMonth` / `Year` | 354 each | The competitor's opening date is unknown. We **add a flag** "competitor open date unknown" instead of guessing a date. |
| `CompetitionDistance` | 3 | Unknown distance. Same approach: **flag it and leave the value blank**. |

Consistency check: no store has Promo2 = 0 but a Promo2 start year filled in (0 cases).

Store mix: StoreType a 602, d 348, c 148, b 17; Assortment a 593, c 513, b 9.
StoreType b and Assortment b are small groups, so their error figures will be less reliable and are reported with that caveat.

## 6. Leakage audit

| Check | Result |
|---|---|
| Correlation of Sales with Customers (same day) | 0.824 |

**Decision: `Customers` is never used as an input.** It is known only after the day is over, so it isn't available
when forecasting six weeks ahead. A model that uses it would look highly accurate in testing and then fail in real use.

This adds to the leakage rules in `project_design.md`: every past-sales feature looks back at least 42 days, and store statistics
use only data from before each forecast window.

## Cleaning rules carried into the next steps

1. Read `StateHoliday` as text.
2. Keep closed days out of training and scoring. Their forecast is 0.
3. Drop the 54 rows that are open with zero sales.
4. Don't fill in the 2014 gap. Long-lookback features stay blank where there is no data.
5. Add flags for unknown competitor distance and open date. Leave non-Promo2 fields blank.
6. Never use `Customers` as an input.