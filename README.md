# Profit-based credit limit engine (prototype)

Prototype for the Mercado Pago case, ADM 3355 FinTech, Telfer School of Management, Fall 2026.

The app implements the core of the proposed solution: a gradient-boosted model that scores card behaviour, a limit engine that starts every new card small and raises the limit one step at a time toward the limit that maximizes expected profit, and a cohort model that compares provisions and profit under the current policy (large limit on day one) and the proposed one, with allowances built the CECL way.

## Run it locally

Requires Python 3.10 or later.

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The model trains on first load (a few seconds) and is then cached.

## Deploy it (public link, free)

1. Create a GitHub repository and upload every file in this folder, including `data/`.
2. Go to share.streamlit.io, sign in with GitHub, click "Create app", pick the repository, branch `main`, file `app.py`.
3. Click "Deploy". The public URL is the prototype link for the report.

## What each tab does

1. Limit decision. One cardholder at a time: 12-month default probability, expected profit per dollar of limit, profit-optimal limit, this month's decision (raise, hold, or flag for human review), reason codes, the customer-facing progress card, and the limit path over the six observed months.
2. Cohort economics (CECL). 6,000 new cards over 12 to 36 months under both policies: provisions, balances, revenue, cumulative profit, break-even month, and profit per customer by risk decile.
3. Scale to Mercado Pago. Applies the simulated provision cut and the simulated profit trade-off to Mercado Pago's reported figures, with every input editable and the formula shown.
4. Model and fairness. Test-set AUC against a logistic-regression baseline, feature importance, and a bias test by sex and age band (four-fifths rule).

## Method

Data. UCI "Default of Credit Card Clients" (Yeh and Lien, 2009): card clients in Taiwan, April to September 2005, with credit limit, six months of payment status, bills and repayments. The file used is the 24,000-row copy distributed by PyCaret (`data/uci_credit_card_24k.csv`); the original has 30,000 rows. Licence: CC BY 4.0 (UCI Machine Learning Repository).

Model. LightGBM, 400 trees, trained on 18,000 customers and tested on 6,000. Thirteen behavioural features (payment status, months late, months paid in full, utilization and its trend, share of each bill repaid, typical balance, months without use). Monotone constraints so that late payments can only raise risk and repayment can only lower it. Sex, age, marital status and education are excluded from the model and used only for bias testing. Reason codes are TreeSHAP contributions.

Limit engine. Ladder of $250, $500, $1,000, $2,000, $4,000. Every new card starts at $250. At each monthly review, a customer who paid on time moves up one step if the profit-optimal limit is higher. The profit-optimal limit is the highest step within the customer's spending capacity (1.5 times the largest observed bill) if each extra dollar of limit earns money: yield minus cost of funds on the drawn balance, plus interchange on spend, minus expected loss (12-month default probability x loss given default x exposure at default, where defaulters draw part of their unused limit). Otherwise the limit stays at $250. A late payment sends the account to human review and never cuts the limit automatically.

Cohort model. Expected values, month by month. Defaults follow a constant monthly hazard derived from each customer's 12-month default probability. Balances ramp to utilization x limit over three months after each change. The allowance is the lifetime expected loss on the drawn balance only: under CECL, no allowance is held on unused card lines that the issuer can cancel unconditionally (ASC 326-20-30-11). Provision expense = change in allowance + charge-offs. The current policy grants each card its capacity-based limit on day one, so both policies share the same ceiling and differ only in timing and in the profit test.

Calibration. The model ranks customers; it does not tell how often Mercado Pago's customers default. By default, the portfolio default rate is set so that the current policy reproduces Mercado Pago's reported card NIMAL (-2.5% in Q2 2026) over the first 12 months. With the default assumptions this gives a 15.2% 12-month default rate.

## Results with the default assumptions

Model: AUC 0.780 on the test set, against 0.761 for logistic regression.

With one on-time month per limit step: year-1 provisions down 43% on the cohort, year-1 revenue down 32%, cumulative profit over 24 months about the same as the current policy (+$13K on 6,000 cards). The proposed policy cuts the loss on the riskiest decile sharply and earns somewhat less on the safest deciles during the ramp.

With three on-time months per step: year-1 provisions down 66%, but revenue down 71% and cumulative 24-month profit $538K lower than the current policy.

Scaled to Mercado Pago (Q2 2026 provisions of $1,276M, 47% card share as a proxy, two thirds upfront effect): provisions in scope of about $402M per quarter, a reduction of about $171M, and a net pre-tax effect of about +$6M after revenue foregone. The provision saving is mostly a timing effect; the net effect depends above all on the pace of limit increases.

## Limitations

Taiwan 2005 card data, not Latin American wallet or marketplace data. The level of default comes from the calibration assumption, not from the data. No seasoning curve (losses do not peak by months on book). Raises in the cohort model apply to surviving accounts on average. Mercado Pago's actual limit rule is not public, so the current policy is a stylized version. Region and income band cannot be tested for bias on this dataset.

## References

Canals-Cerdá, J. J. (2019). From incurred loss to current expected credit loss (CECL): A forensic analysis of the allowance for loan losses in unconditionally cancelable credit card portfolios (Working Paper 19-08). Federal Reserve Bank of Philadelphia.

Financial Accounting Standards Board. ASC 326-20, Financial Instruments, Credit Losses, Measured at Amortized Cost.

Yeh, I.-C., and Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473-2480.

## AI use disclosure

The code of this prototype was written with the assistance of Claude (Anthropic), from the team's case proposal and specifications. The team reviewed the method, assumptions and results.
