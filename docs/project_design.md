# Project 6 — Rossmann Sales Forecasting and Stock Decision

## 1. Objective
Forecast daily sales for each of Rossmann's 1,115 stores **six weeks ahead**, prove the forecast beats simple methods
on honest walk-forward tests, and turn the forecast and its error into a **stock-holding decision**: how much stock each
store should hold and what it costs at each service level.

## 2. Stakeholders
| Stakeholder | Needs | Decisions supported |
|---|---|---|
| Store managers | A 6-week daily sales forecast for their store | Stock orders, staffing |
| Supply chain / replenishment | Stock levels per store with a known stock-out risk | Order quantities, safety stock |
| Finance | Money tied up in stock vs lost sales | Service-level target, working capital |

## 3. Data
- **Source:** Rossmann Store Sales (Kaggle competition, 2015). Files: `train.csv` (daily sales per store) and
  `store.csv` (store details). Downloaded 4 Dec 2026. Not committed (competition rules do not allow re-sharing).
- `test.csv` / `sample_submission.csv` are Kaggle's scoring files with no sales; they are **not** used for evaluation.
- Grain: one row per store per day. Expected range 1 Jan 2013 – 31 Jul 2015 (confirmed in Phase 2).

## 4. Business questions
1. How well can daily sales be forecast six weeks ahead, and how much better than simple methods?
2. Where does the forecast fail (store types, promotions, holidays, reopenings)?
3. What drives sales (promotions, weekday, holidays, competition)?
4. How much stock should each store hold for a target service level, and what does it cost?
5. How much stock (in €) does a better forecast free up compared with the best simple method?

## 5. Forecast setup and leakage rules
- **Forecast date:** the last day of known data. **Horizon:** the next 42 days (6 weeks).
- **Allowed features (known in advance):** store attributes (type, assortment, competition distance and opening date,
  Promo2 participation and interval); calendar (weekday, day of month, month, week of year, state and school holidays);
  **planned** promotions and opening days; store-level history statistics computed **only from data before the
  forecast date**; lags of **42 days or more**.
- **Not allowed:** `Customers` (only known on the day); any sales after the forecast date; lags shorter than 42 days;
  statistics that include the test period.
- Assumption: promotion calendars and opening schedules are planned at least six weeks ahead (as in the Kaggle test set).

## 6. Baselines
| Baseline | Forecast for a future day |
|---|---|
| B1 Last week | Sales on the same weekday in the last known week |
| B2 Weekday median | Store's median sales for that weekday over the last 8 weeks (open days) |
| B3 Weekday × promo median | Store's median for that weekday and promo status over the last ~3 months |
The model must beat the **best** baseline to be worth using.

## 7. Evaluation
- **Walk-forward backtest:** 4 windows of 42 days, stepping back from 31 Jul 2015; each trained only on earlier data.
- **Final holdout:** the last window; all tuning on the earlier windows only.
- **Metrics on open days with sales > 0:** WAPE = Σ|actual − forecast| ÷ Σ actual (main); RMSPE (competition metric).
- Closed days are forecast as 0 and excluded from metrics.
- Error analysis by store type, assortment, promo vs non-promo, holidays, weekday, and stores with data gaps.

## 8. Model
LightGBM (one global model for all stores) on the allowed features, trained on log(sales) of open days.

## 9. Stock decision
- Per store and week: **stock = forecast + safety buffer**, where the buffer is the chosen percentile of that store's
  backtest forecast errors (e.g. 90%, 95%, 98% service level).
- **Costs (assumptions, adjustable):** stock-out cost = lost gross margin on unmet sales; holding cost = cost of capital
  and storage on excess stock. Optimal service level = stock-out cost ÷ (stock-out cost + holding cost).
- **Impact:** safety stock needed with the model vs the best baseline at the same service level, in €.
- Stock is measured in **sales value (€)**, because the data has no unit quantities.
- Stretch: an interactive calculator (store + service level → stock and cost).

## 10. Deliverables
Scripts per step, backtest results table, error-analysis charts, stock table per store, README, study guide (private).

## 11. Known limitations
- Sales value, not units; margin and holding-cost rates are assumptions.
- Historical data from 2013–2015; patterns may differ today.
- Planned promotions are assumed known in advance.