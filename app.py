"""
Streamlit app: Profit-based credit limit engine (Mercado Pago case prototype).
Run:  streamlit run app.py
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import engine as E

st.set_page_config(page_title="Limit Engine prototype", layout="wide")

CUR_COLOR, PROP_COLOR = "#8a8f98", "#00a650"


@st.cache_resource(show_spinner="Training the gradient-boosted model...")
def get_model():
    df = E.load_raw()
    tm = E.train_model(df)
    test = df.iloc[tm.test_index].reset_index(drop=True)
    return df, tm, test, E.score(tm, test)


df, tm, test, p_raw = get_model()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Assumptions")
st.sidebar.caption("Illustrative, editable. Not Mercado Pago data.")
calibrate = st.sidebar.checkbox("Calibrate risk to reported card NIMAL", value=True,
                                help="Sets the portfolio default rate so that the CURRENT policy reproduces the NIMAL below over 12 months.")
target_nimal = st.sidebar.number_input("Target card NIMAL, current policy (%)", value=-2.5, step=0.5,
                                       help="Q2 2026 card NIMAL as reported by MercadoLibre (team's source: Q2 2026 shareholder letter).") / 100
yield_b = st.sidebar.slider("Net yield on balances (annual %)", 10, 100, 45) / 100
fund = st.sidebar.slider("Cost of funds (annual %)", 2, 30, 12) / 100
lgd = st.sidebar.slider("Loss given default (%)", 50, 100, 85) / 100
ccf = st.sidebar.slider("Share of unused limit drawn before default (%)", 0, 100, 50) / 100
inter = st.sidebar.slider("Interchange on spend (%)", 0.0, 3.0, 1.5, 0.1) / 100
spend = st.sidebar.slider("Monthly spend / limit (%)", 5, 80, 30) / 100
manual_pd = st.sidebar.slider("Portfolio 12-month default rate (%) if not calibrated", 1, 40, 10) / 100
st.sidebar.header("Policy")
cadence = st.sidebar.select_slider("Proposed: on-time months per limit step", options=[1, 2, 3], value=1)
ramp = st.sidebar.select_slider("Months for a balance to reach its new limit", options=[1, 2, 3, 4, 6], value=3)

base = E.Economics(lgd=lgd, ccf=ccf, yield_on_balance=yield_b, funding_cost=fund,
                   interchange=inter, spend_to_limit=spend)
u_all = E.utilization(test, base)
cap_all = E.capacity_usd(test)


@st.cache_data(show_spinner="Calibrating...")
def calibrated_pd(target, yb, fc, lg, cc, it, sp, ramp_m):
    e = E.Economics(lgd=lg, ccf=cc, yield_on_balance=yb, funding_cost=fc, interchange=it, spend_to_limit=sp)
    return E.calibrate_pd(p_raw, tm.base_rate, u_all, cap_all, e, target)


portfolio_pd = calibrated_pd(target_nimal, yield_b, fund, lgd, ccf, inter, spend, ramp) if calibrate else manual_pd
econ = replace(base, portfolio_pd12=portfolio_pd)
pd12_all = E.pd12(p_raw, tm.base_rate, econ)
tgt_all = E.target_rung(pd12_all, u_all, cap_all, econ)
st.sidebar.metric("Portfolio 12-month default rate used", f"{portfolio_pd:.1%}")

st.title("Profit-based credit limit engine")
st.caption("Prototype for the Mercado Pago case, ADM 3355 FinTech, Fall 2026. Model trained on public card data "
           "(UCI Default of Credit Card Clients, Taiwan 2005). It demonstrates the mechanism, not Mercado Pago's portfolio.")

tab1, tab2, tab3, tab4 = st.tabs(["1. Limit decision", "2. Cohort economics (CECL)", "3. Scale to Mercado Pago", "4. Model and fairness"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Monthly review for one cardholder")
    examples = {
        "Steady full payer": int(np.argmin(np.where((test["PAY_1"] <= -1) & (tgt_all == len(E.RUNGS) - 1), pd12_all, 9))),
        "Revolver, on time": int(np.argmin(np.abs(np.where((test[E.PAY_COLS] == 0).all(axis=1), pd12_all, 9) - np.median(pd12_all)))),
        "Recent late payment": int(np.argmax(np.where(test["PAY_1"] == 2, -np.abs(pd12_all - 0.3), -9))),
        "High risk": int(np.argmax(pd12_all)),
    }
    c1, c2 = st.columns([1, 2])
    with c1:
        pick = st.radio("Example customer", list(examples) + ["Choose by ID"])
        if pick == "Choose by ID":
            i = st.number_input("Row in test set (0 to %d)" % (len(test) - 1), 0, len(test) - 1, 0)
        else:
            i = examples[pick]
    row = test.iloc[[i]]
    r = row.iloc[0]
    hist = E.replay_history(r, target=int(tgt_all[i]), months_per_step=cadence)
    current_limit = hist[-1]["limit"]
    current_rung = E.RUNGS.index(current_limit)
    streak = 0
    for h in reversed(hist):
        if h["status"] > 0 or "raised" in h["event"]:
            break
        streak += 1
    dec = E.decide(pd12_all[i], u_all[i], cap_all[i], current_rung, streak, bool(r["PAY_1"] > 0), econ, cadence)
    nxt = E.RUNGS[min(current_rung + 1, len(E.RUNGS) - 1)]

    with c1:
        st.markdown("**What the customer sees**")
        on_time = r["PAY_1"] <= 0
        at_max = current_rung >= dec["target_rung"]
        prog = 0.0 if not on_time else (1.0 if at_max else min(streak / cadence, 1.0))
        bar_color = PROP_COLOR if on_time else "#e0a100"
        st.markdown(f"""
<div style="border:1px solid #ddd;border-radius:18px;padding:18px;max-width:300px;font-family:sans-serif">
<div style="font-size:13px;color:#666">My credit card</div>
<div style="font-size:13px;color:#666;margin-top:8px">Current limit</div>
<div style="font-size:30px;font-weight:600">${current_limit:,}</div>
<div style="font-size:13px;color:#444;margin-top:6px">{'Your limit is on hold while we review your account.' if not on_time else ('You are at your current maximum.' if at_max else f'Next limit: ${nxt:,}')}</div>
<div style="background:#eee;border-radius:6px;height:10px;margin:10px 0"><div style="background:{bar_color};width:{prog*100:.0f}%;height:10px;border-radius:6px"></div></div>
<div style="font-size:13px">{'&#10003; Paid on time last month' if on_time else '&#9888; Last payment was late: we will review your account with you'}</div>
<div style="font-size:13px">{'&#10003; Paid in full' if r['PAY_1'] <= -1 else '&#8226; Paying in full speeds up the next step'}</div>
</div>""", unsafe_allow_html=True)

    with c2:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("12-month default probability", f"{pd12_all[i]:.1%}")
        m2.metric("Profit per $ of limit / year", f"{dec['unit_margin']:.2f}")
        m3.metric("Profit-optimal limit", f"${E.RUNGS[dec['target_rung']]:,}")
        m4.metric("Limit now", f"${current_limit:,}")
        st.info(f"Decision this month: **{dec['action']}**")
        rc = E.reason_codes(tm, row)
        fig = go.Figure(go.Bar(x=rc["effect"], y=rc["factor"], orientation="h",
                               marker_color=["#d9534f" if v > 0 else PROP_COLOR for v in rc["effect"]]))
        fig.update_layout(title="Reason codes: main drivers of this customer's risk score (log-odds)",
                          height=260, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Red bars raise the risk score, green bars lower it. These are the reasons given to the customer and the reviewer.")
        h = pd.DataFrame(hist)
        h["status"] = h["status"].map(lambda s: {-2: "no use", -1: "paid in full", 0: "paid minimum+"}.get(s, f"{s} month(s) late"))
        st.markdown("**Limit path over the six observed months under the proposed rule**")
        st.dataframe(h.rename(columns={"month": "Month", "status": "Payment", "event": "Engine", "limit": "Limit ($)"}),
                     hide_index=True, width="stretch")
    st.caption("Payment status coding (UCI): -2 no use, -1 paid in full, 0 revolving with minimum paid, 1+ months late. "
               "A late month never cuts the limit automatically; it sends the account to human review.")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader(f"A cohort of {len(test):,} new cards: big limit on day one vs limits earned over time")
    st.caption("Current: each card receives its capacity-based limit at approval. Proposed: $250 starter, then one step "
               f"per {cadence} on-time month(s), up to the profit-optimal limit. Allowance on the drawn balance only (CECL, "
               "unused card lines are unconditionally cancellable). Provision = change in allowance + charge-offs.")
    months = st.slider("Horizon (months)", 12, 36, 24)
    sim = E.compare(pd12_all, u_all, cap_all, econ, months=months, ramp_months=ramp, review_every=cadence)
    sim["Policy"] = sim["policy"].map({"current": "Current", "proposed": "Proposed"})
    cmap = {"Current": CUR_COLOR, "Proposed": PROP_COLOR}
    lab = {"month": "Month on book", "provision": "US$", "cum_profit": "US$", "balances": "US$", "revenue": "US$"}
    s12 = E.summarize(sim, 12)
    sh = E.summarize(sim, months)
    k1, k2, k3, k4 = st.columns(4)
    dprov = s12.loc["provision", "proposed"] / s12.loc["provision", "current"] - 1
    k1.metric("Year-1 provisions", f"${s12.loc['provision','proposed']/1e6:.2f}M", f"{dprov:+.0%} vs current", delta_color="inverse")
    drev = s12.loc["revenue", "proposed"] / s12.loc["revenue", "current"] - 1
    k2.metric("Year-1 revenue", f"${s12.loc['revenue','proposed']/1e6:.2f}M", f"{drev:+.0%} vs current")
    dp = sh.loc["profit", "proposed"] - sh.loc["profit", "current"]
    k3.metric(f"Cumulative profit, {months} months", f"${sh.loc['profit','proposed']/1e6:.2f}M", f"{dp/1e3:+,.0f}K vs current")
    def _m(v):
        return "not reached" if pd.isna(v) else f"{int(v)}"
    k4.metric("Break-even month (current / proposed)", f"{_m(sh.loc['breakeven_month','current'])} / {_m(sh.loc['breakeven_month','proposed'])}")

    a, b = st.columns(2)
    a.plotly_chart(px.line(sim, x="month", y="provision", color="Policy", color_discrete_map=cmap, labels=lab,
                           title="Monthly provision expense ($)").update_layout(height=320), width="stretch")
    b.plotly_chart(px.line(sim, x="month", y="cum_profit", color="Policy", color_discrete_map=cmap, labels=lab,
                           title="Cumulative pre-tax profit ($)").update_layout(height=320), width="stretch")
    a.plotly_chart(px.line(sim, x="month", y="balances", color="Policy", color_discrete_map=cmap, labels=lab,
                           title="Card balances outstanding ($)").update_layout(height=320), width="stretch")
    b.plotly_chart(px.line(sim, x="month", y="revenue", color="Policy", color_discrete_map=cmap, labels=lab,
                           title="Monthly revenue: interest + interchange ($)").update_layout(height=320), width="stretch")

    st.markdown("**Who gains and who loses: profit per customer by risk decile**")
    dec_ = pd.qcut(pd12_all, 10, labels=False)
    rows = []
    for d in range(10):
        msk = dec_ == d
        for pol in ("current", "proposed"):
            s = E.simulate_cohort(pd12_all[msk], u_all[msk], cap_all[msk], econ, pol, months=months,
                                  ramp_months=ramp, review_every=cadence)
            rows.append({"Risk decile (1 = safest)": d + 1, "Policy": pol.capitalize(), "Profit per customer ($)": s["profit"].sum() / msk.sum()})
    st.plotly_chart(px.bar(pd.DataFrame(rows), x="Risk decile (1 = safest)", y="Profit per customer ($)", color="Policy",
                           barmode="group", color_discrete_map=cmap).update_layout(height=340), width="stretch")
    st.caption("Safer customers earn less at first under the proposed policy (slower ramp, less interchange). "
               "The riskiest deciles are where large day-one limits destroy value.")
    tbl = pd.concat({"First 12 months": s12, f"First {months} months": sh}, axis=1)
    st.dataframe(tbl.drop(index="breakeven_month").map(lambda v: f"${v:,.0f}"), width="stretch")
    st.download_button("Download monthly simulation (CSV)", sim.drop(columns="Policy").to_csv(index=False), "cohort_simulation.csv")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader("From the simulated cohort to Mercado Pago's income statement")
    st.caption("Every input is editable. Defaults come from the team's sources; replace them with the product split "
               "from the 10-K if available.")
    sim12 = E.compare(pd12_all, u_all, cap_all, econ, months=12, ramp_months=ramp, review_every=cadence)
    s = E.summarize(sim12, 12)
    prov_cut = 1 - s.loc["provision", "proposed"] / s.loc["provision", "current"]
    profit_per_prov = (s.loc["profit", "proposed"] - s.loc["profit", "current"]) / (s.loc["provision", "current"] - s.loc["provision", "proposed"])
    c1, c2 = st.columns(2)
    with c1:
        total_prov = st.number_input("Total provisions per quarter, US$M (Q2 2026)", value=1276.0)
        card_share = st.slider("Share of provisions from the credit card (%)", 20, 90, 47,
                               help="Default = card share of the loan book (47%, Q2 2026 letter). A proxy: replace with card provisions if disclosed.") / 100
        new_share = st.slider("Share of card provisions from new-limit, upfront effect (%)", 10, 100, 67,
                              help="CFO, Q1 2026 call: about two thirds of the provision impact came from upfront provisioning on a fast-growing book.") / 100
        reach = st.slider("Share of new cards covered by the new policy (%)", 10, 100, 100) / 100
        op_inc = st.number_input("Operating income per quarter, US$M (Q2 2026)", value=683.0)
    in_scope = total_prov * card_share * new_share * reach
    saved = in_scope * prov_cut
    net = saved * profit_per_prov
    with c2:
        st.metric("Provisions in scope per quarter", f"${in_scope:,.0f}M")
        st.metric("Simulated year-1 provision cut on a new cohort", f"{prov_cut:.0%}")
        st.metric("Quarterly provision reduction", f"${saved:,.0f}M", f"{saved/op_inc:.0%} of operating income")
        st.metric("Net pre-tax effect after revenue foregone (year 1)", f"${net:,.0f}M", f"{net/op_inc:+.0%} of operating income")
    st.markdown(
        f"Formula: provisions in scope = {total_prov:,.0f} × {card_share:.0%} × {new_share:.0%} × {reach:.0%} = **${in_scope:,.0f}M**. "
        f"Reduction = in scope × {prov_cut:.0%} = **${saved:,.0f}M**. Net effect = reduction × {profit_per_prov:+.2f} "
        f"(simulated change in profit per dollar of provisions avoided, first 12 months) = **${net:,.0f}M**.")
    st.warning("Reading the result: the provision cut is mostly a timing effect in year 1. Lower provisions come with "
               "lower balances, interest and interchange. Whether the net effect is positive depends above all on the "
               "pace of limit increases (sidebar). Test 1 vs 3 months per step before quoting a number.")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Model")
    a, b, c = st.columns(3)
    a.metric("AUC, gradient-boosted trees (test set)", f"{tm.auc_test:.3f}")
    b.metric("AUC, logistic regression baseline", f"{tm.auc_logit:.3f}")
    c.metric("Training / test customers", f"{len(df) - len(test):,} / {len(test):,}")
    imp = tm.importances.rename(index=E.FEATURE_LABELS).reset_index()
    imp.columns = ["Feature", "Share of gain"]
    st.plotly_chart(px.bar(imp, x="Share of gain", y="Feature", orientation="h").update_layout(
        height=380, yaxis=dict(autorange="reversed"), title="Feature importance"), width="stretch")
    st.markdown(
        "LightGBM, 400 trees, monotone constraints so that more late payments can only raise risk and higher repayment "
        "can only lower it (keeps reason codes coherent for regulators). Sex, age, marital status and education are "
        "excluded from the model and used only for the bias test below. Reason codes are TreeSHAP contributions.")
    st.subheader("Bias test")
    bt = E.bias_table(test, tgt_all)
    st.dataframe(bt.style.format({"share_eligible_to_grow": "{:.1%}", "ratio_vs_best": "{:.2f}"}), hide_index=True, width="stretch")
    worst = bt["ratio_vs_best"].min()
    (st.success if worst >= 0.8 else st.error)(
        f"Lowest ratio vs most favoured group: {worst:.2f} (four-fifths rule threshold: 0.80). "
        "Region and income band cannot be tested on this dataset; they would be in production.")
    st.subheader("Limitations")
    st.markdown(
        "Taiwan 2005 card data, not Latin American wallet or marketplace data. The model ranks risk; the level of "
        "default comes from the calibration assumption. Expected-value simulation with a constant monthly default "
        "hazard and no seasoning curve. Raises in the cohort model apply to surviving accounts on average. "
        "The current policy is modelled as a capacity-based limit at approval; Mercado Pago's actual rule is not public.")
