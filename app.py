import json, joblib, pandas as pd, streamlit as st
from pathlib import Path
from utils import clean

st.set_page_config(page_title="Churn Predictor", page_icon="📡", layout="wide")
if not Path("outputs/best_model.joblib").exists():
    st.error("Run `python train.py` first."); st.stop()

@st.cache_resource
def load_model(): return joblib.load("outputs/best_model.joblib")
@st.cache_data
def load_data(): return pd.read_csv("data/churn.csv")

art, raw = load_model(), load_data()
model, th, cols = art["model"], art["threshold"], art["columns"]
metrics = json.load(open("outputs/metrics.json"))
data = clean(raw)

st.title("📡 Telco Customer Churn")
st.caption(f"Best model: {metrics['model']} · decision threshold {th:.2f}")
tabs = st.tabs(["🔮 Predict", "📁 Batch", "📊 EDA", "🏆 Models"])

with tabs[0]:
    with st.form("predict"):
        boxes, values = st.columns(3), {}
        for i, c in enumerate(cols):
            box = boxes[i % 3]
            if c == "tenure": values[c] = box.number_input("Tenure (months)", 0, 100, 12)
            elif c == "MonthlyCharges": values[c] = box.number_input(c, 0.0, 200.0, 70.0)
            elif c == "TotalCharges": values[c] = box.number_input(c, 0.0, 15000.0, 840.0)
            else: values[c] = box.selectbox(c, sorted(data[c].unique()))
        go = st.form_submit_button("Predict", type="primary", use_container_width=True)
    if go:
        net = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
        bad = (values["InternetService"] == "No") != all(values[c] == "No internet service" for c in net)
        bad |= values["InternetService"] != "No" and any(values[c] == "No internet service" for c in net)
        bad |= (values["PhoneService"] == "No") != (values["MultipleLines"] == "No phone service")
        if bad:
            st.warning("Inconsistent inputs: check the internet/phone service fields.")
        else:
            p = model.predict_proba(pd.DataFrame([values])[cols])[0, 1]
            st.metric("Churn probability", f"{p:.1%}")
            st.progress(float(p))
            if p >= th: st.error("⚠️ High risk: likely to churn. Consider a retention offer.")
            else: st.success("✅ Likely to stay.")

with tabs[1]:
    file = st.file_uploader("Upload a CSV with the same columns", type="csv")
    if file:
        new = pd.read_csv(file)
        try:
            out = new.assign(churn_probability=model.predict_proba(clean(new)[cols])[:, 1])
        except (KeyError, ValueError) as e:
            st.error(f"Invalid file: {e}")
        else:
            out["prediction"] = (out.churn_probability >= th).map({True: "Churn", False: "Stay"})
            out = out.sort_values("churn_probability", ascending=False)
            st.dataframe(out, use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False), "predictions.csv")

with tabs[2]:
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(data):,}")
    b.metric("Churn rate", f"{(data.Churn == 'Yes').mean():.1%}")
    c.metric("Avg monthly charges", f"{data.MonthlyCharges.mean():.2f}")
    col = st.selectbox("Churn rate by", [x for x in cols if data[x].nunique() < 10])
    st.bar_chart(data.Churn.eq("Yes").groupby(data[col]).mean())
    for img in sorted(Path("outputs/eda").glob("0[1-5]*.png")): st.image(str(img))
    st.dataframe(raw.head(100))

with tabs[3]:
    st.subheader("Held-out test performance")
    for box, k in zip(st.columns(5), ["roc_auc","accuracy","precision","recall","f1"]):
        box.metric(k.upper(), f"{metrics[k]:.3f}")
    st.subheader("Cross-validation comparison (threshold 0.5)")
    st.dataframe(pd.read_csv("outputs/model_comparison.csv"), use_container_width=True, hide_index=True)
    for img in sorted(Path("outputs/eda").glob("0[6-8]*.png")): st.image(str(img), width=650)
