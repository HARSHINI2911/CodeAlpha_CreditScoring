
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="CreditPulse", page_icon="💳", layout="centered")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #FFFFFF 0%, #F5F3FF 50%, #ECFEFF 100%); }
h1 { background: linear-gradient(90deg, #7C3AED, #EC4899, #F59E0B);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; }
.stButton>button { background: linear-gradient(90deg, #7C3AED, #EC4899); color: white;
     border: none; border-radius: 12px; padding: 0.6rem 1.5rem; font-weight: 700; }
.card { background: white; padding: 1rem 1.2rem; border-radius: 16px;
     box-shadow: 0 4px 20px rgba(124,58,237,0.12); margin-bottom: 0.8rem; }
</style>
""", unsafe_allow_html=True)

st.title("💳 CreditPulse")
st.caption("A CIBIL-style credit score (300-900) powered by machine learning. For learning only, not financial advice.")

b = joblib.load("credit_model.joblib")
model, cols = b["model"], b["columns"]
raw_cols, cats, nums = b["raw_columns"], b["cat_options"], b["num_ranges"]

st.subheader("Applicant details")
c1, c2 = st.columns(2)
inp = {}
for i, f in enumerate(raw_cols):
    with (c1 if i % 2 == 0 else c2):
        if f in cats:
            inp[f] = st.selectbox(f.replace("_", " ").title(), cats[f])
        else:
            lo, hi, med = nums[f]
            inp[f] = st.slider(f.replace("_", " ").title(), float(lo), float(hi), float(med))

def build_row(d):
    r = pd.DataFrame([d])
    r["monthly_payment"] = r["credit_amount"] / r["duration"]
    r["amount_per_age"] = r["credit_amount"] / r["age"]
    r["is_young"] = (r["age"] < 25).astype(int)
    r["long_loan"] = (r["duration"] > 24).astype(int)
    r = pd.get_dummies(r).astype(float)
    return r.reindex(columns=cols, fill_value=0.0)

def score_of(d):
    p = model.predict_proba(build_row(d))[0][1]
    return int(round(900 - p * 600)), p

if st.button("Check my credit score"):
    s, p = score_of(inp)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=s,
        title={"text": "Your CreditPulse Score"},
        gauge={"axis": {"range": [300, 900]}, "bar": {"color": "#7C3AED"},
               "steps": [{"range": [300, 500], "color": "#FCA5A5"},
                         {"range": [500, 650], "color": "#FCD34D"},
                         {"range": [650, 750], "color": "#BEF264"},
                         {"range": [750, 900], "color": "#6EE7B7"}]}))
    fig.update_layout(height=320, margin=dict(t=60, b=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    label = ("Excellent 🌟" if s >= 750 else "Good 👍" if s >= 650 else "Fair ⚠️" if s >= 500 else "Poor ❌")
    st.markdown(f"<div class='card'><b>Rating:</b> {label} &nbsp;|&nbsp; <b>Default risk:</b> {p*100:.1f}%</div>", unsafe_allow_html=True)

    st.subheader("What-if simulator")
    rows = []
    for name, change in [("Shorter loan (-12 months)", {"duration": max(nums["duration"][0], inp["duration"] - 12)}),
                         ("Smaller loan (-30%)", {"credit_amount": max(nums["credit_amount"][0], inp["credit_amount"] * 0.7)}),
                         ("Bigger loan (+30%)", {"credit_amount": min(nums["credit_amount"][1], inp["credit_amount"] * 1.3)})]:
        d2 = {**inp, **change}
        s2, _ = score_of(d2)
        rows.append((name, s2, s2 - s))
    for name, s2, diff in rows:
        arrow = "🟢 +" if diff > 0 else "🔴 " if diff < 0 else "⚪ "
        st.markdown(f"<div class='card'>{name}: <b>{s2}</b> ({arrow}{diff})</div>", unsafe_allow_html=True)
