"""
Profit-based credit limit engine: core logic.

Three layers:
1. Risk model: gradient-boosted trees (LightGBM) predicting serious delinquency
   from card behaviour, with per-decision reason codes (feature contributions).
2. Limit engine: a starter limit for every new card, then monthly reviews that
   move a customer up one rung at a time toward the limit that maximizes expected
   profit (revenue - expected loss - funding cost). Delinquency triggers a flag
   for human review, never an automatic cut.
3. Cohort economics: expected provisions, revenue and margin of a cohort of new
   cards under the current policy (large limit on day one) versus the proposed
   policy, with an allowance built the CECL way: lifetime expected loss on the
   drawn balance only (unused card lines are unconditionally cancellable, so no
   reserve is held on them, ASC 326-20-30-11).

All economic parameters are illustrative and editable. They are not Mercado Pago data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "uci_credit_card_24k.csv"
TWD_PER_USD = 32.0  # approx. 2005 average rate; the dataset is in NT dollars
RUNGS = [250, 500, 1000, 2000, 4000]  # limit ladder, USD
PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]  # PAY_1 = most recent month
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

FEATURE_LABELS = {
    "pay_status_1": "Payment status, last month",
    "pay_status_2": "Payment status, 2 months ago",
    "pay_status_3": "Payment status, 3 months ago",
    "max_delay_6m": "Worst delay in 6 months",
    "n_late_6m": "Months late in last 6",
    "n_full_6m": "Months paid in full in last 6",
    "util_last": "Utilization of limit, last month",
    "util_avg_6m": "Average utilization, 6 months",
    "util_trend": "Utilization trend (last vs 6 months ago)",
    "pay_ratio_last": "Share of last bill repaid",
    "pay_ratio_avg": "Average share of bill repaid",
    "log_avg_bill": "Typical balance size",
    "months_no_use": "Months with no card use",
}
FEATURES = list(FEATURE_LABELS)
# +1: higher value means higher risk; -1: lower risk; 0: free
MONOTONE = {
    "pay_status_1": 1, "pay_status_2": 1, "pay_status_3": 1,
    "max_delay_6m": 1, "n_late_6m": 1, "n_full_6m": -1,
    "pay_ratio_last": -1, "pay_ratio_avg": -1,
}


# ---------------------------------------------------------------- data

def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.insert(0, "customer_id", np.arange(1, len(df) + 1))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Behavioural features only. Sex, age, marital status and education are
    excluded from the model on purpose; they are kept for bias testing."""
    f = pd.DataFrame(index=df.index)
    pay = df[PAY_COLS].to_numpy()
    bill = df[BILL_COLS].to_numpy(dtype=float)
    pamt = df[PAYAMT_COLS].to_numpy(dtype=float)
    limit = df["LIMIT_BAL"].to_numpy(dtype=float)

    f["pay_status_1"] = pay[:, 0]
    f["pay_status_2"] = pay[:, 1]
    f["pay_status_3"] = pay[:, 2]
    f["max_delay_6m"] = pay.max(axis=1)
    f["n_late_6m"] = (pay > 0).sum(axis=1)
    f["n_full_6m"] = (pay <= -1).sum(axis=1)
    util = np.clip(bill / limit[:, None], -0.5, 2.0)
    f["util_last"] = util[:, 0]
    f["util_avg_6m"] = util.mean(axis=1)
    f["util_trend"] = util[:, 0] - util[:, 5]
    # payment made in month k settles the bill of month k+1
    prev_bill = bill[:, 1:]
    paid = pamt[:, :5]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prev_bill > 0, paid / prev_bill, 1.0)
    ratio = np.clip(ratio, 0, 1.5)
    f["pay_ratio_last"] = ratio[:, 0]
    f["pay_ratio_avg"] = ratio.mean(axis=1)
    f["log_avg_bill"] = np.log1p(np.clip(bill, 0, None).mean(axis=1))
    f["months_no_use"] = (pay == -2).sum(axis=1)
    return f[FEATURES]


# ---------------------------------------------------------------- model

@dataclass
class TrainedModel:
    model: lgb.LGBMClassifier
    auc_test: float
    auc_logit: float
    test_index: np.ndarray
    base_rate: float
    importances: pd.Series = field(default_factory=pd.Series)


def train_model(df: pd.DataFrame, seed: int = 42) -> TrainedModel:
    X = build_features(df)
    y = df["default"].to_numpy()
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.25, random_state=seed, stratify=y)
    mono = [MONOTONE.get(c, 0) for c in FEATURES]
    model = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        monotone_constraints=mono, random_state=seed, verbose=-1,
    )
    model.fit(X.iloc[tr], y[tr])
    auc = roc_auc_score(y[te], model.predict_proba(X.iloc[te])[:, 1])
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    logit.fit(X.iloc[tr], y[tr])
    auc_l = roc_auc_score(y[te], logit.predict_proba(X.iloc[te])[:, 1])
    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    return TrainedModel(model, auc, auc_l, te, float(y.mean()), imp)


def score(tm: TrainedModel, df: pd.DataFrame) -> np.ndarray:
    return tm.model.predict_proba(build_features(df))[:, 1]


def reason_codes(tm: TrainedModel, row: pd.DataFrame, top: int = 4) -> pd.DataFrame:
    """Per-decision contributions in log-odds (TreeSHAP values from LightGBM)."""
    X = build_features(row)
    contrib = tm.model.predict_proba(X, pred_contrib=True)[0][:-1]
    out = pd.DataFrame({
        "factor": [FEATURE_LABELS[c] for c in FEATURES],
        "value": X.iloc[0].to_numpy(),
        "effect": contrib,
    })
    out["direction"] = np.where(out["effect"] > 0, "raises risk", "lowers risk")
    return out.reindex(out["effect"].abs().sort_values(ascending=False).index).head(top)


# ---------------------------------------------------------------- economics

@dataclass
class Economics:
    portfolio_pd12: float = 0.10     # average 12-month default rate of a new cohort
    lgd: float = 0.85                # loss given default
    ccf: float = 0.50                # share of unused limit drawn before default
    yield_on_balance: float = 0.45   # net annual interest + fees on balances
    funding_cost: float = 0.12       # annual cost of funds
    interchange: float = 0.015       # on card spend
    spend_to_limit: float = 0.30     # monthly spend as share of limit
    opex_per_card_month: float = 1.0 # USD
    utilization_cap: float = 0.95


def pd12(p_raw: np.ndarray, base_rate: float, econ: Economics) -> np.ndarray:
    """Rescale model scores (probability of delinquency next month, Taiwan 2005)
    to a 12-month default probability with the chosen portfolio average.
    The model ranks customers; the level comes from the stated assumption."""
    return np.clip(p_raw * econ.portfolio_pd12 / base_rate, 0.0, 0.95)


def utilization(df: pd.DataFrame, econ: Economics) -> np.ndarray:
    u = (df[BILL_COLS].clip(lower=0).mean(axis=1) / df["LIMIT_BAL"]).to_numpy()
    return np.clip(u, 0.05, econ.utilization_cap)


def capacity_usd(df: pd.DataFrame) -> np.ndarray:
    """Spending capacity proxy: 1.5 x the largest observed monthly bill."""
    return 1.5 * df[BILL_COLS].clip(lower=0).max(axis=1).to_numpy() / TWD_PER_USD


def unit_margin(pd_12: np.ndarray, u: np.ndarray, econ: Economics) -> np.ndarray:
    """Expected annual profit per USD of limit (before opex)."""
    revenue = u * (econ.yield_on_balance - econ.funding_cost) + 12 * econ.spend_to_limit * econ.interchange
    loss = pd_12 * econ.lgd * (u + econ.ccf * (1 - u))
    return revenue - loss


def target_rung(pd_12, u, cap, econ: Economics) -> np.ndarray:
    """Highest rung within capacity if each extra dollar of limit earns money,
    else the starter rung."""
    m = unit_margin(pd_12, u, econ)
    rungs = np.array(RUNGS)
    within = (rungs[None, :] <= np.maximum(cap, RUNGS[0])[:, None]).sum(axis=1) - 1
    within = np.clip(within, 0, len(RUNGS) - 1)
    return np.where(m > 0, within, 0)


def decide(row_pd12: float, u: float, cap: float, current_rung: int,
           months_on_time: int, delinquent_now: bool, econ: Economics,
           months_per_step: int = 1) -> dict:
    """Monthly review for one customer."""
    tgt = int(target_rung(np.array([row_pd12]), np.array([u]), np.array([cap]), econ)[0])
    margin = float(unit_margin(np.array([row_pd12]), np.array([u]), econ)[0])
    if delinquent_now:
        action, new = "Flag for human review (no automatic cut)", current_rung
    elif tgt > current_rung and months_on_time >= months_per_step:
        action, new = "Raise one step", current_rung + 1
    elif tgt > current_rung:
        action, new = f"Hold: {months_per_step - months_on_time} more on-time month(s) needed", current_rung
    elif tgt < current_rung:
        action, new = "Hold and monitor (above profit-optimal limit)", current_rung
    else:
        action, new = "Hold (at profit-optimal limit)", current_rung
    return {"action": action, "new_rung": new, "target_rung": tgt, "unit_margin": margin}


def replay_history(row: pd.Series, target: int = len(RUNGS) - 1, months_per_step: int = 1) -> list[dict]:
    """Walk the 6 observed months oldest to newest with the progression rule:
    start at the starter limit, +1 rung after `months_per_step` consecutive
    on-time months, never above the profit-optimal rung `target`, flag (no cut)
    on any late month. Payment status <= 0 is on time."""
    rung, streak, path = 0, 0, []
    for k in range(6, 0, -1):
        s = int(row[f"PAY_{k}"])
        late = s > 0
        if late:
            streak, event = 0, "late: flagged for review"
        else:
            streak += 1
            event = {-2: "no use", -1: "paid in full"}.get(s, "paid minimum or more")
            if streak >= months_per_step and rung < target:
                rung, streak, event = rung + 1, 0, event + ", limit raised"
        path.append({"month": 7 - k, "status": s, "event": event, "limit": RUNGS[rung]})
    return path


# ---------------------------------------------------------------- cohort simulation

def simulate_cohort(pd_12: np.ndarray, u: np.ndarray, cap: np.ndarray, econ: Economics,
                    policy: str, day_one_limit: float | None = None, months: int = 24,
                    ramp_months: int = 3, review_every: int = 1) -> pd.DataFrame:
    """Expected-value monthly P&L of a cohort of new cards.

    policy = "current": every card gets its capacity-based limit at approval
                        (or a flat `day_one_limit` if given), with no profit test.
    policy = "proposed": starter rung, then +1 rung every `review_every` months
                         for survivors, up to the profit-optimal rung.

    Defaults: constant monthly hazard from the 12-month PD.
    Balance ramps to utilization x limit over `ramp_months` after each limit change.
    Allowance (CECL): lifetime expected loss rate x drawn balance, for surviving
    accounts. Provision = change in allowance + charge-offs.
    """
    n = len(pd_12)
    h = 1 - (1 - pd_12) ** (1 / 12)
    surv = np.ones(n)
    if policy == "current":
        if day_one_limit is None:
            # same capacity ceiling as the proposed policy, granted on day one,
            # with no profit test (behaviour is not yet observed)
            rungs = np.array(RUNGS)
            within = np.clip((rungs[None, :] <= np.maximum(cap, RUNGS[0])[:, None]).sum(axis=1) - 1, 0, len(RUNGS) - 1)
            limit = rungs[within].astype(float)
        else:
            limit = np.full(n, float(day_one_limit))
        tgt_limit = limit.copy()
    else:
        limit = np.full(n, float(RUNGS[0]))
        tgt_limit = np.array(RUNGS)[target_rung(pd_12, u, cap, econ)].astype(float)
    bal = np.zeros(n)
    allowance_prev = 0.0
    elr = pd_12 * econ.lgd  # lifetime expected loss rate on a drawn balance
    rows = []
    for t in range(1, months + 1):
        if policy == "proposed" and t > 1 and (t - 1) % review_every == 0:
            # raise survivors one rung toward their target
            idx = np.searchsorted(RUNGS, limit)
            nxt = np.array(RUNGS)[np.minimum(idx + 1, len(RUNGS) - 1)]
            limit = np.where(limit < tgt_limit, nxt, limit)
        target_bal = u * limit
        bal = bal + (target_bal - bal) / ramp_months
        ead = bal + econ.ccf * (limit - bal)
        defaults = surv * h
        chargeoff = float((defaults * econ.lgd * ead).sum())
        surv = surv * (1 - h)
        allowance = float((surv * bal * elr).sum())
        provision = allowance - allowance_prev + chargeoff
        allowance_prev = allowance
        avg_bal = float((surv * bal).sum())
        interest = avg_bal * econ.yield_on_balance / 12
        funding = avg_bal * econ.funding_cost / 12
        interchange = float((surv * limit * econ.spend_to_limit).sum()) * econ.interchange
        opex = float(surv.sum()) * econ.opex_per_card_month
        revenue = interest + interchange
        profit = revenue - funding - provision - opex
        rows.append({
            "month": t, "policy": policy, "active_cards": float(surv.sum()),
            "interest": interest,
            "balances": avg_bal, "open_limit": float((surv * limit).sum()),
            "revenue": revenue, "interchange": interchange, "funding": funding,
            "chargeoffs": chargeoff, "allowance": allowance, "provision": provision,
            "opex": opex, "profit": profit,
        })
    out = pd.DataFrame(rows)
    out["cum_profit"] = out["profit"].cumsum()
    # NIMAL: net interest margin after losses = (interest - funding - provisions) / balances
    out["nimal_annualized"] = 12 * (out["interest"] - out["funding"] - out["provision"]) / out["balances"].replace(0, np.nan)
    return out


def nimal(sim: pd.DataFrame, policy: str, horizon: int = 12) -> float:
    g = sim[(sim["policy"] == policy) & (sim["month"] <= horizon)]
    return float((g["interest"] - g["funding"] - g["provision"]).sum() / g["balances"].mean() * 12 / horizon)


def calibrate_pd(p_raw, base_rate, u, cap, econ: Economics, target_nimal: float,
                 horizon: int = 12, lo: float = 0.01, hi: float = 0.60) -> float:
    """Find the portfolio 12-month PD at which the CURRENT policy reproduces a
    target NIMAL over the first `horizon` months (bisection)."""
    from dataclasses import replace
    for _ in range(40):
        mid = (lo + hi) / 2
        e = replace(econ, portfolio_pd12=mid)
        sim = simulate_cohort(pd12(p_raw, base_rate, e), u, cap, e, "current", months=horizon)
        if nimal(sim, "current", horizon) > target_nimal:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def compare(pd_12, u, cap, econ, day_one_limit=None, months=24, **kw) -> pd.DataFrame:
    a = simulate_cohort(pd_12, u, cap, econ, "current", day_one_limit, months, **kw)
    b = simulate_cohort(pd_12, u, cap, econ, "proposed", day_one_limit, months, **kw)
    return pd.concat([a, b], ignore_index=True)


def summarize(sim: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    s = sim[sim["month"] <= horizon].groupby("policy")[
        ["revenue", "interest", "interchange", "provision", "chargeoffs", "funding", "opex", "profit"]].sum()
    be = sim.groupby("policy").apply(
        lambda g: int(g.loc[g["cum_profit"] > 0, "month"].min()) if (g["cum_profit"] > 0).any() else None,
        include_groups=False)
    s["breakeven_month"] = be
    return s.T[["current", "proposed"]]


def bias_table(df: pd.DataFrame, target_rungs: np.ndarray) -> pd.DataFrame:
    """Share of customers whose profit-optimal limit is above the starter rung,
    by sex and age band. Ratio vs the most favoured group (4/5ths rule)."""
    d = pd.DataFrame({
        "sex": df["SEX"].map({1: "Male", 2: "Female"}).to_numpy(),
        "age_band": pd.cut(df["AGE"], [0, 29, 39, 49, 120], labels=["21-29", "30-39", "40-49", "50+"]).astype(str).to_numpy(),
        "grows": (target_rungs > 0).astype(float),
    })
    tables = []
    for col in ["sex", "age_band"]:
        t = d.groupby(col)["grows"].agg(["mean", "size"]).rename(columns={"mean": "share_eligible_to_grow", "size": "customers"})
        t["ratio_vs_best"] = t["share_eligible_to_grow"] / t["share_eligible_to_grow"].max()
        t.insert(0, "dimension", col)
        tables.append(t.reset_index(names="group"))
    return pd.concat(tables, ignore_index=True)
