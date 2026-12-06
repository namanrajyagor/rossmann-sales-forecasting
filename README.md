# Rossmann Sales Forecasting → Stock Decisions

Forecast daily sales **6 weeks ahead** for **1,115 Rossmann drugstores**, prove the model beats strong simple methods under an **honest walk-forward backtest**, and turn the remaining forecast error into **how much stock each store should hold, and what it costs**.

> **Result:** LightGBM cuts forecast error by **30%** on the backtest and **18%** on an untouched holdout compared with the best simple method. At a 95% service level, that lets the chain hold **about €0.64M less stock** and lowers stock-related costs (holding + lost profit) by **about €0.7M a year**, under the stated assumptions.

**[▶ Try the interactive stock calculator](https://namanrajyagor.github.io/rossmann-sales-forecasting/)**: change the service level, margin and holding cost and see the savings update.

![Store 414 through the Easter window](images/03_example_store_easter.png)

---

## What makes this project different

Rossmann is a well-known Kaggle dataset, and most notebooks stop at a leaderboard score. This project focuses on what a business would actually need:

- **Honest baselines.** The model has to beat simple rules a planner could use in a spreadsheet. The best of them (a median by store, weekday and promo) is already a tough benchmark.
- **Walk-forward backtesting.** 4 consecutive 6-week windows. Each forecast uses only data available on the day it would have been made. The last window is a **holdout** that is never used to choose anything.
- **No leakage.** Every past-sales input is at least 42 days old, and the `Customers` column is banned (it's only known after the day ends).
- **A business decision at the end.** Forecast errors become a weekly stock level per store, with its cost at each service level, compared against the baseline in euros, plus an interactive calculator to test the assumptions.

## The business question

Stores order stock weeks in advance. Too little means empty shelves and lost sales; too much ties up money in inventory.

1. How accurately can we forecast sales 6 weeks ahead?
2. Does machine learning beat simple rules a planner could use?
3. Where does the forecast still fail?
4. How much stock should each store hold, and what does a better forecast save?

## Data

[Rossmann Store Sales (Kaggle)](https://www.kaggle.com/competitions/rossmann-store-sales): `train.csv` (1,017,209 store-days, 1 Jan 2013 – 31 Jul 2015) and `store.csv` (store type, assortment, competition, promotions). The data is **not included** in this repo (competition rules). See [How to run](#how-to-run).

Key findings from the data checks ([full write-up](docs/data_checks.md)):

| Finding | Decision |
|---|---|
| 180 stores are missing the same 6 months (Jul – Dec 2014) | Not filled in. These stores are tracked as their own group in the error analysis. |
| 54 store-days were open with zero sales | Dropped as recording errors |
| 17% of store-days are closed | Not forecast or scored. Planned closures are known in advance. |
| `Customers` correlates 0.82 with sales | Banned: it's only known after the day |

## Method

### Forecast setup and leakage rules ([design doc](docs/project_design.md))

- **Horizon: 42 days.** Every past-sales feature is at least 42 days old, so it is known when the forecast is made. (42 = 6 × 7, so every lag lands on the same weekday.)
- **Known in advance:** promotion calendar, public and school holidays, planned closures, and the recurring Promo2 calendar.
- **Store-level statistics** use only data from before each forecast date.

### Walk-forward backtest

| Window | Forecast made on | Forecasts | Role |
|---|---|---|---|
| W1 | 13 Feb 2015 | 14 Feb – 27 Mar | backtest |
| W2 | 27 Mar 2015 | 28 Mar – 8 May (Easter) | backtest |
| W3 | 8 May 2015 | 9 May – 19 Jun | backtest |
| W4 | 19 Jun 2015 | 20 Jun – 31 Jul | **holdout** |

**Metrics:** WAPE (main: total absolute error ÷ total sales), RMSPE (the competition metric) and bias, scored on open days only.

### Baselines

| Baseline | Rule | Backtest WAPE |
|---|---|---|
| B1 | Same weekday last week | 21.2% |
| B2 | Median of the same weekday, last 8 weeks | 17.3% |
| **B3** | **Median of the same weekday and promo status, last 13 weeks** | **10.9%** |

Adding promo status to the median nearly halves the error, because Rossmann promotions run roughly every other week.

### Model

One **LightGBM** model across all stores, trained on log(sales) with 26 features (store details, calendar, promotions, holidays, closures, and past sales at least 42 days old). One model per window, trained only on data up to that window's cutoff. Settings were fixed in advance and **never tuned on test windows**.

## Results

### Forecast accuracy

![Forecast error by window](images/01_error_by_window.png)

| | B3 WAPE | **LightGBM WAPE** | B3 RMSPE | **LightGBM RMSPE** | Improvement |
|---|---|---|---|---|---|
| Backtest W1–W3 | 10.85% | **7.60%** | 17.55% | **12.76%** | **30% lower error** |
| Holdout W4 | 9.86% | **8.09%** | 13.81% | **11.63%** | **18% lower error** |

- LightGBM wins in **all 4 windows** and in **98% of stores** (1,093 of 1,115).
- The biggest gain is in the Easter window (13.1% → 7.8%). A median can't anticipate a moving holiday, but the model knows the holiday and closure calendar.
- The holdout gain is smaller than the backtest gain, and both are reported. W4 is a calm summer period where the baseline already does well.
- The most important feature (47% of gain) is the store's average for the same weekday over 8 weeks. Put simply, the model starts from "this store's usual Monday" and adjusts for promotions, holidays, closures and season.

### Where the model gains, and where it still struggles

![Error by segment](images/02_error_by_segment.png)

| Segment (backtest) | B3 | LightGBM | Change |
|---|---|---|---|
| Day before a holiday closure | 26.0% | 9.8% | −62% |
| School holidays | 16.7% | 9.4% | −44% |
| Promo days | 10.6% | 7.3% | −31% |
| Gap stores (missing 2014 data) | 10.1% | 8.2% | −19% |

- **Pre-holiday days** are the biggest win, but the model still under-forecasts them (bias −5.8%). This is where stock-outs happen, and the stock buffers account for it.
- **Gap stores improve less** because their long-memory features (such as last year's sales) are blank.
- Error **does not grow** further into the 6-week window (week 6: 6.9%), because all inputs are known in advance.

### From forecast to stock decision

Each store is restocked weekly. **Stock = forecast × a store-specific buffer**, sized from that store's own forecast errors in the backtest (W1–W3) and **tested on the unseen holdout weeks (W4)**. The same procedure is applied to B3, and the two are compared **at the same achieved service level** (the share of store-weeks where stock covered demand).

Assumptions (adjustable in the script and in the calculator): **30% gross margin** and **25% a year holding cost**. Stock is measured in € of sales value.

![Stock needed by service level](images/04_stock_vs_service.png)

| Policy on holdout | Target → achieved | Buffer above forecast | Avg excess stock per store-week |
|---|---|---|---|
| B3, 95% target | 95% → 99.6% | 23.5% | €10,333 |
| **LightGBM, 95% target** | **95% → 96.0%** | **11.7%** | **€4,763** |

LightGBM's buffers are **well calibrated** (targets of 90 / 95 / 98% achieve 92.6 / 96.0 / 97.9%). B3's are not: its backtest errors were inflated by Easter, so it overstocks calm weeks. **A weak forecast doesn't just make errors, it makes stock hard to size.**

**Value of the better forecast, at the same service level (1,115 stores):**

| Service level | Excess stock saved per store-week | Stock freed across the chain (at cost) | Yearly cost saving |
|---|---|---|---|
| 90% | €721 | €0.56M | €1.20M |
| **95%** | **€824** | **€0.64M** | **€0.69M** |
| 98% | €1,069 | €0.83M | €0.37M |

![Cost by service level](images/05_cost_vs_service.png)

- **Theory matches the data.** The newsvendor rule gives a cost-minimising service level of cu / (cu + co) = 0.30 / (0.30 + 0.0034) = **98.9%**, and the holdout's lowest-cost points are at **98.3–98.8%**. Drugstore goods don't spoil, so missing a sale costs far more than holding stock for another week.
- **The stock plan** (`outputs/stock_plan_W4.csv`) gives every store and week a forecast, recommended stock, buffer and whether the stock covered demand. The median buffer is **10.8%** above forecast.
- **7 stores are flagged for manual review** (buffer above 40%). They are the same stores the error analysis identified as hardest. Some have highly erratic sales; others have been consistently under-forecast by 10–16%, which suggests something changed locally. A planner should check these by hand.

### Interactive calculator

**[Open the calculator](https://namanrajyagor.github.io/rossmann-sales-forecasting/)**

[![Stock calculator](images/06_calculator.png)](https://namanrajyagor.github.io/rossmann-sales-forecasting/)

Pick a service level, gross margin and holding cost to see how much stock the better forecast frees, the yearly saving, and the lowest-cost service level. It is built from the chain-level trade-off curve only (`outputs/stock_tradeoff.csv`), so no store-level sales are published. The calculator compares both methods at the **same achieved** service level, which is why its buffers (10.8% vs 11.3% at 95%) differ from the same-*target* table above.

## Limitations

- Stock is measured in **€ of sales value**, not units, because the data has no product or unit information.
- The € results depend on the **margin and holding cost assumptions**. Each week is treated on its own (no multi-week inventory simulation).
- Yearly figures are scaled up from **one 6-week summer holdout**. Busier periods such as December would likely differ.
- Promotions and opening days are assumed to be **planned and known** 6 weeks ahead.
- Forecasts are single numbers, with buffers taken from past errors. A model that directly predicts a range (quantile regression) is a natural next step.

## Next steps

- Quantile LightGBM to predict the stock level for each service level directly
- Unit-level forecasts with product data and supplier lead times
- Monitoring and a retraining schedule

## Repository structure

```
├── docs/
│   ├── project_design.md        # objective, leakage rules, backtest plan, stock decision design
│   ├── data_checks.md           # data findings and the decisions taken
│   └── index.html               # interactive stock calculator (GitHub Pages)
├── scripts/
│   ├── common.py                # shared windows and metrics (WAPE, RMSPE, bias)
│   ├── 01_data_checks.py        # structure, gaps, closures, leakage audit
│   ├── 02_prepare_features.py   # cleaning + leakage-safe features
│   ├── 03_baselines.py          # B1/B2/B3 walk-forward backtest
│   ├── 04_model.py              # LightGBM walk-forward backtest
│   ├── 05_error_analysis.py     # errors by segment and store + charts
│   ├── 06_stock_decision.py     # safety stock, service levels, € value + charts
│   └── 07_build_calculator.py   # builds docs/index.html from the trade-off curve
├── outputs/                     # result tables (CSV)
├── images/                      # charts and calculator screenshot
└── requirements.txt
```

## How to run

1. Download `train.csv` and `store.csv` from the [Kaggle competition](https://www.kaggle.com/competitions/rossmann-store-sales/data) into `data/raw/`
2. Install the requirements (Python 3.12):
   ```
   python -m pip install -r requirements.txt
   ```
3. Run the scripts in order from the project root:
   ```
   python scripts/01_data_checks.py
   python scripts/02_prepare_features.py
   python scripts/03_baselines.py
   python scripts/04_model.py          # about 5 minutes: trains 4 models
   python scripts/05_error_analysis.py
   python scripts/06_stock_decision.py
   python scripts/07_build_calculator.py
   ```

## Tools

Python · pandas · NumPy · LightGBM · matplotlib · Chart.js (calculator)

---

**Naman Rajyagor** · [LinkedIn](https://www.linkedin.com/in/naman-rajyagor-51828228b) · [GitHub](https://github.com/namanrajyagor)