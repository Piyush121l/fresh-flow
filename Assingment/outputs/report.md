# FreshFlow Juice Company - Final Analyst Report

## 1. Executive summary

**Findings**

1. **Outlet A** is the top outlet by net revenue (INR 794,633) and by gross profit (INR 404,760); the spread between outlets is 32.7% (lowest: Outlet C).
2. **Mango Juice** contributes the most gross profit while **Orange Juice** sells the most units; **Mixed Fruit Smoothie** has the lowest margin (43.7%). Volume is not profit.
3. Overall gross margin is **50.8%** with a weighted discount of **10.5%**. Discount vs quantity correlation is only r = +0.00, while discount vs margin is r = -0.62: discounts cut margin without a visible volume gain.

**Recommendations**

1. Review the discount policy: pilot a lower, capped discount (e.g. 5-10%) at one outlet and compare volume vs a control outlet (a real test is needed - this data cannot prove cause).
2. Protect and promote the high-profit products (Mango Juice); review price/cost on Mixed Fruit Smoothie.
3. Fix data capture: 20 rows (0.40%) were unusable and 50 transactions are on the exception register; add input validation at the till.

## 2. Dataset profile

Source `freshflow_sales.csv`; grain = one row per transaction; 5000 rows x 12 columns; days 1-30; 3 outlets, 8 products. Loaded with `np.genfromtxt` (NaN for blanks).

## 3. Data quality

| Rule | Rows flagged | Disposition |
|---|---:|---|
| duplicate_id | 10 | FLAG only - the copies differ in day/outlet/product/price, so they are different sales that share an ID (ID collision), not exact copies. Both kept. |
| invalid_id | 0 | EXCLUDE |
| invalid_day | 0 | EXCLUDE (cannot place in trend) |
| unknown_outlet | 2 | EXCLUDE (cannot attribute revenue to an outlet) |
| unknown_product | 0 | EXCLUDE |
| unknown_payment | 0 | FLAG only (payment not used in money metrics) |
| category_mismatch | 4 | FLAG; product code trusted, corrected category stored in a separate array |
| bad_quantity | 4 | EXCLUDE (refund semantics unknown - not assumed) |
| missing_price | 4 | EXCLUDE from revenue & profit (no defensible imputation) |
| bad_price | 2 | EXCLUDE |
| missing_cost | 4 | EXCLUDE from the analytic set (profit unavailable; keeps one policy for all metrics) |
| bad_cost | 2 | EXCLUDE |
| bad_discount | 2 | EXCLUDE (discount >100% impossible) |
| negative_stock | 0 | FLAG only |
| missing_rating | 20 | KEEP; ratings use only valid values (never zero) |
| bad_rating | 3 | KEEP row; rating ignored in rating statistics |
| high_discount | 5 | FLAG & investigate - valid, kept |
| zero_stock_sale | 5 | FLAG & investigate - kept |
| high_price | 3 | FLAG & investigate - valid, kept |

Total violations: 70; unique flagged rows: 70; excluded: 20; retained for analysis: 4980. 5 IDs are shared by two different transactions.

## 4. Metric definitions

gross = qty x price; discount = gross x rate; net = gross - discount; COGS = qty x cost; GP = net - COGS; margin % = sum(GP)/sum(net) x 100 (never the mean of row margins); avg transaction value = sum(net)/valid transactions.

## 5. Sales performance

| Outlet | Net revenue | Gross profit | Units |
|---|---:|---:|---:|
| Outlet A | 794,633 | 404,760 | 8,309 |
| Outlet B | 766,648 | 389,214 | 7,744 |
| Outlet C | 598,631 | 303,462 | 6,403 |

| Product | Net revenue | Gross profit | Units | Margin % |
|---|---:|---:|---:|---:|
| Mango Juice | 379,489 | 193,385 | 3,505 | 51.0 |
| Banana Smoothie | 358,109 | 167,343 | 2,636 | 46.7 |
| Mixed Fruit Smoothie | 379,689 | 165,941 | 2,355 | 43.7 |
| Orange Juice | 307,512 | 162,141 | 3,835 | 52.7 |
| Apple Juice | 268,947 | 140,030 | 2,711 | 52.1 |
| Watermelon Juice | 209,119 | 116,141 | 2,739 | 55.5 |
| Lemonade | 136,546 | 83,250 | 2,746 | 61.0 |
| Iced Tea | 120,501 | 69,205 | 1,929 | 57.4 |

## 6. Trend analysis

Best day 4 (INR 85,046); worst day 3 (INR 55,242); days flagged: [3, 4]. Only 30 days are available, so no annual seasonality is claimed. See `daily_trend.csv`.

## 7. Discount and profitability

| Band | Txns | Avg qty | Margin % |
|---|---:|---:|---:|
| 0% | 858 | 4.46 | 56.2 |
| 5% | 907 | 4.63 | 53.3 |
| 10% | 1267 | 4.48 | 51.2 |
| 15% | 999 | 4.47 | 48.1 |
| 20% | 704 | 4.48 | 45.1 |
| 25% | 240 | 4.60 | 41.7 |
| 30%+ (high) | 5 | 5.60 | 8.4 |

Limitations: observational, not randomised; product/outlet/day confounding; selection bias; the high-discount band has only 5 transactions.

## 8. Anomaly register

50 unique transactions flagged (see `exception_register.csv`). Reason-code counts: R01=10, R02=2, R03=4, R04=4, R05=4, R06=2, R07=4, R08=2, R09=2, R10=3, R11=3, R12=5, R13=5, R14=1, R15=1. Outliers were investigated, not deleted. Financial impact is shown only where price, quantity and discount are valid.

## 9. Scenario analysis (scenario, not forecast)

| Flat discount | k=0.0 GP chg% | k=0.5 GP chg% | k=1.0 GP chg% | k=2.0 GP chg% |
|---|---:|---:|---:|---:|
| 0% | +23.2 | +16.7 | +10.2 | -2.8 |
| 5% | +12.2 | +9.1 | +6.0 | -0.2 |
| 10% | +1.2 | +0.9 | +0.6 | +0.1 |
| 15% | -9.8 | -7.8 | -5.8 | -1.8 |
| 20% | -20.8 | -17.1 | -13.3 | -5.9 |

k = assumed % change in quantity per 1 percentage-point change in discount. Same records in every scenario; price and cost held constant.

## 10. Limitations

Missing price/cost rows excluded; 30-day window; gross profit excludes rent, payroll and other operating expenses; no causal inference; no inventory/waste conclusions (needs `freshflow_daily_operations.csv`).

## 11. Recommendations

| Action | Owner | Metric to monitor | Follow-up question |
|---|---|---|---|
| Pilot capped discounts | Pricing manager | Units, GP margin by band | Does volume really change? |
| Focus on Mango Juice, fix Mixed Fruit Smoothie margin | Category manager | GP per unit | Is cost or price the issue? |
| Till-level validation + review register | Ops / IT | Rows flagged per week | Which outlet creates most errors? |

## 12. Appendix

Code: `freshflow_analysis.py`. Tests: Task K section of `quality_report.txt`. Code dictionaries: Section D1.
