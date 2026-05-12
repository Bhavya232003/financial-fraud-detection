import os
import json
import warnings
from datetime import datetime, date, time

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

warnings.filterwarnings("ignore")

LOCATIONS = ["New York", "London", "Sydney", "Tokyo", "Paris", "Berlin", "Toronto", "Dubai"]
DEVICE_TYPES = ["Mobile", "Laptop", "Tablet", "Desktop"]
TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_PATH = os.path.join(PROJECT_ROOT, "backend", "model_metrics.json")

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide", page_icon="🔍")

st.markdown("""
    <style>
        .main { background-color: #0f1117; }
        div[data-testid="metric-container"] {
            background: #1e2130;
            border-radius: 10px;
            padding: 12px 20px;
            border-left: 4px solid #4f8bf9;
        }
        .fraud-card { color: #ff4b4b; font-size: 2rem; font-weight: 800; }
        .legit-card { color: #00cc88; font-size: 2rem; font-weight: 800; }
        h2, h3 { color: #e0e0e0; }
        section[data-testid="stSidebar"] { background-color: #161a25; }
    </style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 Fraud Detector")
    st.divider()
    api_url = st.text_input("API Base URL", value="http://localhost:8000")
    threshold = st.slider("🎚️ Detection Threshold", 0.10, 0.90, 0.30, 0.05,
        help="Fraud declared when fraud_probability > threshold.")
    st.caption(f"Current threshold: **{threshold:.2f}**")
    st.divider()
    if st.button("🩺 Check API Health"):
        try:
            resp = requests.get(f"{api_url}/", timeout=5)
            st.success("✅ API online") if resp.status_code == 200 else st.error(f"❌ Status {resp.status_code}")
        except Exception:
            st.error("❌ Cannot reach API.")
    st.divider()
    st.caption("Run order:\n1. `python backend/model.py`\n2. `uvicorn backend.main:app --reload`\n3. `streamlit run frontend/app.py`")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("💳 Financial Fraud Detection Dashboard")
st.markdown("Submit a transaction to get an instant fraud risk assessment.")
st.divider()

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

col_input, col_results = st.columns([1, 1], gap="large")

# ── LEFT: Input Form ──────────────────────────────────────────────────────────
with col_input:
    st.subheader("📝 Transaction Details")
    with st.form("transaction_form"):
        amount = st.number_input("Transaction Amount (USD)", min_value=0.01, max_value=1_000_000.0,
                                  value=250.00, step=0.01, format="%.2f")

        col_date, col_time = st.columns(2)
        with col_date:
            transaction_date = st.date_input("Date", value=date.today())
        with col_time:
            transaction_time = st.time_input("Time", value=time(14, 30))

        col_a, col_b = st.columns(2)
        with col_a:
            transaction_type = st.selectbox("Transaction Type", TRANSACTION_TYPES)
            location = st.selectbox("Location", LOCATIONS)
        with col_b:
            device_type = st.selectbox("Device Type", DEVICE_TYPES)

        st.markdown("**Sender Balance**")
        col_c, col_d = st.columns(2)
        with col_c:
            old_balance_orig = st.number_input("Balance Before (Sender)", min_value=0.0, value=5000.0, step=100.0)
        with col_d:
            new_balance_orig = st.number_input("Balance After (Sender)", min_value=0.0, value=4750.0, step=100.0)

        st.markdown("**Recipient Balance**")
        col_e, col_f = st.columns(2)
        with col_e:
            old_balance_dest = st.number_input("Balance Before (Recipient)", min_value=0.0, value=1000.0, step=100.0)
        with col_f:
            new_balance_dest = st.number_input("Balance After (Recipient)", min_value=0.0, value=1250.0, step=100.0)

        submitted = st.form_submit_button("🔍 Check Transaction", use_container_width=True)

    if submitted:
        ts = datetime.combine(transaction_date, transaction_time)
        payload = {
            "Amount": amount,
            "Transaction_Type": transaction_type,
            "Location": location,
            "Device_Type": device_type,
            "Old_Balance_Orig": old_balance_orig,
            "New_Balance_Orig": new_balance_orig,
            "Old_Balance_Dest": old_balance_dest,
            "New_Balance_Dest": new_balance_dest,
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with st.spinner("Analysing transaction …"):
            try:
                response = requests.post(f"{api_url}/predict", json=payload,
                                          params={"threshold": threshold}, timeout=10)
                if response.status_code == 200:
                    st.session_state["prediction_result"] = response.json()
                else:
                    st.error(f"API error {response.status_code}: {response.text}")
                    st.session_state["prediction_result"] = None
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Run: `uvicorn backend.main:app --reload --port 8000`")
                st.session_state["prediction_result"] = None
            except requests.exceptions.Timeout:
                st.error("❌ Request timed out.")
                st.session_state["prediction_result"] = None

# ── RIGHT: Results ────────────────────────────────────────────────────────────
with col_results:
    st.subheader("📊 Prediction Results")
    result = st.session_state.get("prediction_result")

    if result is None:
        st.info("Submit a transaction on the left to see the fraud assessment here.")
        st.markdown(
            "<div style='text-align:center;padding:40px;color:#666;'>"
            "<div style='font-size:4rem;'>🛡️</div>"
            "<p style='margin-top:16px;'>Your risk assessment will appear here.</p>"
            "</div>", unsafe_allow_html=True)
    else:
        is_fraud = result["prediction"] == "Fraud"
        fraud_prob = result["fraud_probability"]
        conf = result["confidence_score"]
        risk = result["risk_level"]
        thr_used = result.get("threshold_used", threshold)

        if is_fraud:
            st.markdown("<div class='fraud-card'>🚨 FRAUD DETECTED</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='legit-card'>✅ LEGITIMATE TRANSACTION</div>", unsafe_allow_html=True)

        st.caption(f"Threshold applied: **{thr_used}**")
        st.markdown("---")

        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", f"{conf:.2%}")
        m2.metric("Fraud Probability", f"{fraud_prob:.2%}")
        risk_icon = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(risk, "⚪")
        m3.metric("Risk Level", f"{risk_icon} {risk}")

        st.markdown("---")
        st.markdown("**Probability Breakdown**")

        fig, ax = plt.subplots(figsize=(5, 1.4))
        fig.patch.set_facecolor("#1e2130")
        ax.set_facecolor("#1e2130")
        not_fraud_prob = 1.0 - fraud_prob
        bars = ax.barh(["Not Fraud", "Fraud"], [not_fraud_prob, fraud_prob],
                        color=["#00cc88", "#ff4b4b"], height=0.5, edgecolor="none")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability", color="#aaaaaa", fontsize=9)
        ax.tick_params(colors="#cccccc", labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for bar, val in zip(bars, [not_fraud_prob, fraud_prob]):
            ax.text(min(val + 0.02, 0.92), bar.get_y() + bar.get_height() / 2,
                    f"{val:.1%}", va="center", color="white", fontsize=9)
        ax.axvline(x=thr_used, color="#f0a500", linestyle="--", linewidth=1.2,
                   label=f"Threshold ({thr_used})")
        ax.legend(facecolor="#2a2d3e", labelcolor="#cccccc", fontsize=7, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        with st.expander("🔎 Raw API Response"):
            st.json(result)

# ── Model Comparison ──────────────────────────────────────────────────────────
st.divider()
st.subheader("🏆 Model Comparison")

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    model_names = list(metrics.keys())
    f1_scores  = [metrics[m]["f1"]  for m in model_names]
    f2_scores  = [metrics[m].get("f2", 0) for m in model_names]
    auc_scores = [metrics[m]["auc"] for m in model_names]

    fig_cmp, (ax_f2, ax_auc) = plt.subplots(1, 2, figsize=(10, 3))
    fig_cmp.patch.set_facecolor("#1e2130")

    for ax, scores, title, color in [
        (ax_f2,  f2_scores,  "F2 Score",  "#f0a500"),
        (ax_auc, auc_scores, "ROC-AUC",   "#00cc88"),
    ]:
        ax.set_facecolor("#1e2130")
        bars = ax.bar(model_names, scores, color=color, edgecolor="none", width=0.5)
        ax.set_title(title, color="#e0e0e0", fontsize=12)
        ax.set_ylim(0, 1)
        ax.tick_params(colors="#cccccc", labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for bar, val in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.4f}",
                    ha="center", color="white", fontsize=9)

    plt.tight_layout()
    st.pyplot(fig_cmp, use_container_width=True)
    plt.close(fig_cmp)

    st.markdown("**Detailed Metrics**")
    rows = [{"Model": n, "F1": v["f1"], "F2": v.get("f2", "-"), "ROC-AUC": v["auc"]}
            for n, v in metrics.items()]
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
else:
    st.info("Run `python backend/model.py` to generate model comparison metrics.")
