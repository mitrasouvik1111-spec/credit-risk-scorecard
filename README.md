# Credit Risk Scorecard: From Raw Card Data to an Approve/Decline Rule

A full application-style scorecard built the way retail lenders build them, on 30,000 credit-card customers
(22.1% defaulted the following month):

1. **Characteristic design:** delinquency history, utilisation, payment behaviour, limit
2. **Weight of evidence (WoE) binning**, written from scratch, with bins merged until default rates are monotonic
3. **Information value (IV)** screening and correlation checks
4. **Logistic regression scorecard** scaled to points (600 points at 50:1 good:bad odds, 20 points to double the odds)
5. **A LightGBM challenger**, to show what the transparency costs in accuracy
6. **A cut-off strategy**, a **fairness check** and a **stability check**

**Data:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(Taiwan, 2005). 70/30 stratified train/test split.
**Stack:** Python · pandas · scikit-learn · LightGBM · matplotlib

---

## Results on 9,000 hold-out customers

| Model | Gini | KS | Explainable bin by bin? |
|---|---:|---:|---|
| **Scorecard (7 characteristics)** | **0.516** | **0.403** | Yes: a points table anyone can audit |
| LightGBM challenger | 0.556 | 0.433 | Needs SHAP or similar |

![ROC](reports/figures/roc_comparison.png)

- **The scorecard gives up 0.04 Gini to the gradient-boosted model.** For a regulated lending decision that has to be
  explained to a customer who is declined, that is usually a price worth paying. The challenger is still useful as a
  benchmark that shows how much signal is left on the table.
- **Train Gini 0.544 vs test 0.516:** little over-fitting. Population stability index between train and test is
  **0.0006** (anything under 0.1 is stable).

![Score distribution](reports/figures/score_distribution.png)

---

## What drives default

![IV](reports/figures/information_value.png)

- **Payment history dominates.** Being behind on the latest bill (IV 0.88), the worst status over 6 months (0.78) and the
  number of months late (0.70) are far stronger than anything else. An IV above 0.5 is often treated as "too good to be
  true" and a sign of leakage, but here these are genuine pre-outcome behaviours, so I kept them.
- **Credit limit and payment size come next** (IV ≈ 0.19). Higher limits signal a lender already judged the customer safer.
- **Age and marital status carry almost no signal** (IV < 0.01).

![WoE](reports/figures/woe_status_latest.png)

### Characteristic selection
| Step | Removed | Why |
|---|---|---|
| IV below 0.02 | age, marital status | too weak to help |
| Policy exclusion | **education, marital status** (sex never loaded) | a lender would struggle to justify them; dropping education cost only 0.003 Gini |
| Correlation above 0.8 on WoE scale | latest utilisation | duplicates 6-month average utilisation |
| Wrong-signed coefficient | share of last bill paid | its points would run against its own default rate once the delinquency variables are in |

Final scorecard: **7 characteristics, 37 bins.** The full points table is in [`reports/scorecard.csv`](reports/scorecard.csv).
For example, latest payment status alone ranges from **85 points** (paid on time) to **39 points** (2+ months behind).

---

## Choosing a cut-off

Using illustrative economics where an approved good customer earns 1 unit and an approved defaulter costs 5:

![Cut-off](reports/figures/cutoff_tradeoff.png)

| Approve | Cut-off score | Default rate of approved | Profit (units) |
|---:|---:|---:|---:|
| 50% | 540 | 10.0% | **1,800** |
| 70% | 525 | 12.4% | 1,620 |
| 80% | 509 | 14.3% | 1,044 |
| 90% | 479 | 17.1% | −186 |
| 100% | 445 | 22.1% | −2,946 |

- **The profit-maximising rule approves 50% (score ≥ 540)** and halves the default rate, from 22.1% to 9.9%.
- **Approving everyone loses money** under these economics. The curve is flat between 50% and 75% approval, which
  gives the business room to trade a little profit for growth.
- The 1:5 ratio is an assumption. In practice it comes from margin, exposure at default and loss given default, and
  the cut-off should be re-optimised when they change.

---

## Fairness check
Sex is never used by the model. Checking outcomes by sex at the chosen cut-off anyway:

| | Customers | Actual default rate | Approval rate | Default rate if approved |
|---|---:|---:|---:|---:|
| Female | 5,437 | 21.0% | 51.3% | 9.4% |
| Male | 3,563 | 23.9% | 47.5% | 10.8% |

The ratio of approval rates is **0.93**, well above the common 0.8 "four-fifths" warning line, and the gap follows the
actual difference in default rates.

---

## Method notes
- **Binning:** 10 quantile pre-bins per numeric characteristic; adjacent bins merged until the default rate moves in
  one direction and every bin holds at least 5% of customers. WoE = ln(% of goods / % of bads), with a 0.5
  smoothing count.
- **Scaling:** score = offset + factor × ln(odds), with factor = 20 / ln 2 and offset = 600 − factor × ln 50.
  Points per bin = (β × WoE + intercept / n) × factor + offset / n.
- **Limitations:** a single 2005 snapshot from one Taiwanese lender, and default is measured over one month.
  A real build would use a 12-month outcome window, an out-of-time test sample and reject inference.

## Run it
```bash
pip install -r requirements.txt
python run.py --data "default of credit card clients.xls"
```
