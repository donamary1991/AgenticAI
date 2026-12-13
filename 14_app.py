"""NetGuard AI - Streamlit dashboard.   Run:  streamlit run app.py

Put app.py and netguard_utils.py in the SAME folder as netguard_ai.db,
netguard_selected_features.csv, final_model_comparison.csv and saved_models/
(the folder your notebooks run in).
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from netguard_utils import predict_with_alerts, save_records

BASE = Path(__file__).resolve().parent
DB = BASE / "netguard_ai.db"
MODEL_NAME = "HistGradientBoosting"          # model selected in Notebook 10

st.set_page_config(page_title="NetGuard AI", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model():
    d = BASE / "saved_models"
    path = d / "final_model.pkl"             # written by Notebook 14, if you made it
    if not path.exists():
        path = d / "hist_gradient_boosting.pkl"   # saved by Notebook 06
    return joblib.load(path), joblib.load(d / "feature_names.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "netguard_selected_features.csv")


@st.cache_resource
def load_lime_explainer():
    from lime.lime_tabular import LimeTabularExplainer
    data = load_data()
    sub = data.sample(5000, random_state=42)
    return LimeTabularExplainer(sub[features].to_numpy(), feature_names=features,
                                class_names=["BENIGN", "DDoS"], mode="classification",
                                random_state=42)


def load_history():
    if not DB.exists():
        return pd.DataFrame()
    try:
        with closing(sqlite3.connect(DB)) as c:
            return pd.read_sql_query("SELECT * FROM detection_history ORDER BY id DESC", c)
    except Exception:
        return pd.DataFrame()


model, features = load_model()

st.title("🛡️ NetGuard AI")
st.caption("Intelligent DDoS detection with explainable security alerts")
with st.sidebar:
    st.subheader("About")
    st.write(f"Model: **{MODEL_NAME}** on 20 selected network-flow features.")
    with st.expander("Limitations"):
        st.write("- Trained and tested on one day of CIC-IDS2017 traffic (random 80/20 split), "
                 "so real-world accuracy is likely lower.\n"
                 "- The attacks in this capture target port 80, and the model uses "
                 "`Destination Port` heavily.\n"
                 "- Alert levels reflect model confidence, which is not a calibrated probability.\n"
                 "- LIME explains one prediction; it shows association, not cause.")

tab_overview, tab_predict, tab_models, tab_lime, tab_history = st.tabs(
    ["📊 Traffic overview", "🔍 Predict", "🏆 Model comparison",
     "💡 Explain (LIME)", "🗄️ Alert history"])

# ---------------- Overview ----------------
with tab_overview:
    data = load_data()
    c1, c2, c3 = st.columns(3)
    c1.metric("Flow records", f"{len(data):,}")
    c2.metric("BENIGN", f"{(data['Label'] == 'BENIGN').sum():,}")
    c3.metric("DDoS", f"{(data['Label'] == 'DDoS').sum():,}")
    st.bar_chart(data["Label"].value_counts())
    feat = st.selectbox("Compare a feature by class (median)", features)
    st.bar_chart(data.groupby("Label")[feat].median())

# ---------------- Predict ----------------
with tab_predict:
    st.write("Upload a CSV containing the 20 selected features, or classify random dataset rows.")
    up = st.file_uploader("CSV file", type="csv")
    n = st.slider("…or random rows from the dataset", 1, 200, 20)
    if st.button("Run detection"):
        X = actual = None
        if up is not None:
            raw = pd.read_csv(up)
            raw.columns = raw.columns.str.strip()
            missing = [f for f in features if f not in raw.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                X = raw[features]
        else:
            d = load_data().sample(n)
            X, actual = d[features], (d["Label"] == "DDoS").astype(int)
        if X is not None:
            st.session_state["last_result"] = predict_with_alerts(model, X, MODEL_NAME, actual)
            st.session_state["saved"] = False
    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Flows", len(res))
        k2.metric("DDoS predicted", int((res.prediction == "DDoS").sum()))
        k3.metric("High priority", int((res.alert_status == "High Priority").sum()))
        k4.metric("Needs review", int((res.alert_status == "Suspicious - Review").sum()))
        first = ["sample_id", "prediction", "p_ddos", "confidence", "alert_status", "actual_label"]
        st.dataframe(res[[c for c in first if c in res] + [c for c in res if c not in first]],
                     use_container_width=True, hide_index=True)
        if st.session_state.get("saved"):
            st.success("Saved to alert history.")
        elif st.button("💾 Save to alert history"):
            save_records(res)
            st.session_state["saved"] = True
            st.rerun()

# ---------------- Model comparison ----------------
with tab_models:
    f = BASE / "final_model_comparison.csv"
    if f.exists():
        cmp = pd.read_csv(f)
        st.dataframe(cmp.round(5), use_container_width=True, hide_index=True)
        nums = cmp.select_dtypes("number").columns.tolist()
        if nums:
            default = nums.index("Total Errors") if "Total Errors" in nums else 0
            metric = st.selectbox("Metric", nums, index=default)
            st.bar_chart(cmp.set_index("Model")[metric])
        st.info("All scores are on one held-out 20% split of a single day's capture, "
                "so they are very high. Models are ranked by missed attacks, then false alarms.")
    else:
        st.warning("Run Notebook 10 to create final_model_comparison.csv")

# ---------------- LIME ----------------
with tab_lime:
    try:
        data = load_data()
        idx = st.number_input("Row index of the dataset to explain", 0, len(data) - 1, 0)
        st.caption("Rows come from the full dataset (training and test flows).")
        if st.button("Explain this flow"):
            expl = load_lime_explainer()
            row = data.iloc[int(idx)][features]
            fn = lambda a: model.predict_proba(pd.DataFrame(a, columns=features))
            p = fn(row.to_numpy().reshape(1, -1))[0]
            label = int(p.argmax())
            st.write(f"Prediction: **{['BENIGN', 'DDoS'][label]}** (confidence {p[label]:.2%}); "
                     f"actual: **{data.iloc[int(idx)]['Label']}**")
            exp = expl.explain_instance(row.to_numpy(), fn, labels=[label],
                                        num_features=10, num_samples=3000)
            st.pyplot(exp.as_pyplot_figure(label=label))
    except ImportError:
        st.error("Install LIME: pip install lime")

# ---------------- History ----------------
with tab_history:
    h = load_history()
    if h.empty:
        st.info("No saved alerts yet. Run Notebook 13 or save results from the Predict tab.")
    else:
        a, b = st.columns(2)
        pred = a.selectbox("Prediction", ["All"] + sorted(h.prediction.dropna().unique().tolist()))
        stat = b.selectbox("Alert status", ["All"] + sorted(h.alert_status.dropna().unique().tolist()))
        if pred != "All":
            h = h[h.prediction == pred]
        if stat != "All":
            h = h[h.alert_status == stat]
        st.metric("Records", len(h))
        st.bar_chart(h.alert_status.value_counts())
        st.dataframe(h, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", h.to_csv(index=False).encode(), "netguard_history.csv")
