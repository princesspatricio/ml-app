"""
LAB 6 - Turn the Lab 5 ML models into a Streamlit web app.
Every title, label and message comes from the dataset the models were trained on.

Run (inside the lab6 folder):   streamlit run app.py
Then open http://localhost:8501

Requires the files created by Lab 5 (already copied into models/ and outputs/):
  models/regression_model.pkl      models/regression_schema.json
  models/classification_model.pkl  models/classification_schema.json
"""
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODELS = BASE / "models"

st.set_page_config(page_title="ML Prediction Studio", page_icon="🤖", layout="centered")

# ------------------------------------------------------------------ styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, label { font-family: 'Poppins', sans-serif; }
#MainMenu, footer { visibility: hidden; }

.hero {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 55%, #f093fb 100%);
  padding: 2.2rem 1.5rem; border-radius: 24px; text-align: center; color: #fff;
  box-shadow: 0 12px 32px rgba(118, 75, 162, .35); margin-bottom: 1.6rem;
}
.hero .emoji { font-size: 3rem; line-height: 1; }
.hero .title { font-size: 2.1rem; font-weight: 700; margin: .4rem 0 .2rem; }
.hero .sub { opacity: .92; font-size: 1rem; }
.pills { margin-top: .9rem; }
.pill { display: inline-block; background: rgba(255,255,255,.22); border-radius: 999px;
        padding: .25rem .9rem; margin: .15rem; font-size: .8rem; font-weight: 500; }

.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
  background: #fff; border-radius: 14px 14px 0 0; padding: .6rem 1.1rem; font-weight: 600;
  box-shadow: 0 2px 8px rgba(0,0,0,.05);
}
.stTabs [aria-selected="true"] { background: linear-gradient(135deg,#667eea,#764ba2); color: #fff !important; }

.section-title { font-weight: 600; font-size: 1.15rem; margin: .2rem 0 .8rem; color: #4b3a9e; }

div.stButton > button {
  width: 100%; background: linear-gradient(135deg, #667eea, #764ba2); color: #fff; border: 0;
  border-radius: 14px; padding: .7rem 1.2rem; font-weight: 600; font-size: 1.05rem;
  box-shadow: 0 6px 16px rgba(118, 75, 162, .35); transition: all .2s ease;
}
div.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(118,75,162,.45); color:#fff; }

.result {
  border-radius: 22px; padding: 1.6rem; text-align: center; color: #fff; margin: 1rem 0;
  box-shadow: 0 10px 28px rgba(0,0,0,.15); animation: pop .35s ease;
}
.result .label { font-size: .85rem; letter-spacing: .12em; text-transform: uppercase; opacity: .9; }
.result .value { font-size: 2.6rem; font-weight: 700; line-height: 1.2; }
.result.reg { background: linear-gradient(135deg, #00c6ff, #0072ff); }
.result.good { background: linear-gradient(135deg, #11998e, #38ef7d); }
.result.warn { background: linear-gradient(135deg, #f7971e, #ffd200); color: #3b2a00; }
@keyframes pop { from { transform: scale(.92); opacity: 0; } to { transform: scale(1); opacity: 1; } }

.bar-row { margin: .45rem 0; }
.bar-label { display: flex; justify-content: space-between; font-size: .85rem; font-weight: 500; }
.bar-track { background: #e9e5fb; border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 999px; background: linear-gradient(90deg,#667eea,#764ba2); }

.metric-card { background: #fff; border-radius: 18px; padding: 1rem; text-align: center;
               box-shadow: 0 4px 14px rgba(102,126,234,.18); border-top: 5px solid #764ba2; }
.metric-card .k { font-size: .75rem; color: #7a6fb0; text-transform: uppercase; letter-spacing: .08em; }
.metric-card .v { font-size: 1.6rem; font-weight: 700; color: #4b3a9e; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------- helpers
@st.cache_resource
def load_model(name: str):
    """Load a saved model + its schema once and keep it in memory."""
    model = joblib.load(MODELS / f"{name}_model.pkl")
    with open(MODELS / f"{name}_schema.json") as f:
        schema = json.load(f)
    return model, schema


def pretty(name: str) -> str:
    """'MonthlyCharges' / 'monthly_charges' -> 'Monthly Charges'."""
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ")
    special = {"bmi": "BMI", "id": "ID", "tv": "TV"}
    return " ".join(special.get(w.lower(), w if w[:1].isupper() else w.capitalize())
                    for w in t.split())


def build_form(schema: dict, prefix: str) -> dict:
    """One input per feature (two per row). Hints and labels come from the dataset."""
    hints = schema.get("topic", {}).get("hints", {})
    values = {}
    items = ([("num", c, i) for c, i in schema["numeric"].items()]
             + [("cat", c, i) for c, i in schema["categorical"].items()])
    cols = st.columns(2)
    for n, (kind, col, info) in enumerate(items):
        label, hint, key = pretty(col), hints.get(col), f"{prefix}_{col}"
        with cols[n % 2]:
            if kind == "cat":
                values[col] = st.selectbox(label, info, help=hint, key=key)
                continue
            lo, hi, med = info["min"], info["max"], info["median"]
            is_int = info.get("is_int", float(lo).is_integer() and float(hi).is_integer())
            if is_int and lo == 0 and hi == 1:           # a yes/no feature stored as 0/1
                choice = st.selectbox(label, ["No", "Yes"], help=hint, key=key)
                values[col] = 1 if choice == "Yes" else 0
            elif is_int:
                values[col] = st.number_input(label, min_value=int(lo), max_value=int(hi),
                                              value=int(round(med)), step=1, help=hint, key=key)
            else:
                values[col] = st.number_input(label, min_value=float(lo), max_value=float(hi),
                                              value=float(med), help=hint, key=key)
    return values


def metric_cards(pairs):
    cols = st.columns(len(pairs))
    for col, (k, v) in zip(cols, pairs):
        col.markdown(f'<div class="metric-card"><div class="k">{k}</div>'
                     f'<div class="v">{v}</div></div>', unsafe_allow_html=True)


def prob_bars(classes, probs):
    html = ""
    for c, p in zip(classes, probs):
        html += (f'<div class="bar-row"><div class="bar-label"><span>{c}</span>'
                 f'<span>{p:.0%}</span></div><div class="bar-track">'
                 f'<div class="bar-fill" style="width:{p * 100:.1f}%"></div></div></div>')
    st.markdown(html, unsafe_allow_html=True)


# ------------------------------------------------------- load both models
def try_load(name):
    try:
        return load_model(name)
    except FileNotFoundError:
        return None, None


reg_model, reg_schema = try_load("regression")
clf_model, clf_schema = try_load("classification")
reg_topic = (reg_schema or {}).get("topic", {})
clf_topic = (clf_schema or {}).get("topic", {})

# ------------------------------------------------------------------- hero
topic_names = [t["short"] for t in (reg_topic, clf_topic) if t]
pills = "".join(
    f'<span class="pill">{t["emoji"]} {t["short"]}</span>' for t in (reg_topic, clf_topic) if t)
for sch in (reg_schema, clf_schema):
    if sch and sch.get("model_name"):
        pills += f'<span class="pill">🌲 {sch["model_name"]}</span>'
sources = " · ".join(t["dataset"] for t in (reg_topic, clf_topic) if t)
st.markdown(
    f"""
<div class="hero">
  <div class="emoji">{" ".join(t["emoji"] for t in (reg_topic, clf_topic) if t) or "🤖"}</div>
  <div class="title">{" + ".join(topic_names) or "ML Prediction Studio"}</div>
  <div class="sub">Machine-learning predictions trained on real data.</div>
  <div class="pills">{pills}</div>
  <div class="sub" style="font-size:.78rem;margin-top:.6rem;opacity:.8">Data: {sources}</div>
</div>
""",
    unsafe_allow_html=True,
)


def performance(schema, rows, image_name, caption):
    with st.expander("📊 How accurate is this model? (test set)"):
        st.caption(f"Model used: **{schema['model_name']}** (picked automatically by "
                   f"cross-validation from {len(schema['cv_results'])} candidates)")
        metric_cards(rows)
        img = BASE / "outputs" / image_name
        if img.exists():
            st.image(str(img), caption=caption)
        st.markdown("**Candidate comparison (cross-validation score on training data)**")
        st.dataframe(pd.DataFrame({"Model": list(schema["cv_results"]),
                                   "Score": [round(v, 4) for v in schema["cv_results"].values()]}),
                     hide_index=True)


tab_reg, tab_clf = st.tabs([f"{reg_topic.get('emoji', '📈')} {reg_topic.get('short', 'Regression')}",
                            f"{clf_topic.get('emoji', '🧩')} {clf_topic.get('short', 'Classification')}"])

# ---- Regression tab ----
with tab_reg:
    if reg_model is None:
        st.error("Model files not found. Run `python regression.py` in lab5, "
                 "then copy lab5/models and lab5/outputs into lab6.")
    else:
        st.markdown(f'<div class="section-title">{reg_topic["title"]}</div>', unsafe_allow_html=True)
        st.caption(reg_topic["subtitle"])
        inputs = build_form(reg_schema, "reg")
        if st.button("🔮 Predict", key="reg_btn"):
            prediction = reg_model.predict(pd.DataFrame([inputs]))[0]
            st.markdown(
                f'<div class="result reg"><div class="label">{reg_topic["result_label"]}</div>'
                f'<div class="value">{reg_topic.get("prefix", "")}{prediction:,.2f}</div></div>',
                unsafe_allow_html=True)
        m = reg_schema["metrics"]
        performance(reg_schema,
                    [("R²", f"{m['R2']:.3f}"), ("RMSE", f"{m['RMSE']:,.0f}"), ("MAE", f"{m['MAE']:,.0f}")],
                    "regression_actual_vs_predicted.png", "Closer to the dashed line = better predictions")

# ---- Classification tab ----
with tab_clf:
    if clf_model is None:
        st.error("Model files not found. Run `python classification.py` in lab5, "
                 "then copy lab5/models and lab5/outputs into lab6.")
    else:
        st.markdown(f'<div class="section-title">{clf_topic["title"]}</div>', unsafe_allow_html=True)
        st.caption(clf_topic["subtitle"])
        inputs = build_form(clf_schema, "clf")
        if st.button("🔮 Predict", key="clf_btn"):
            row = pd.DataFrame([inputs])
            label = str(clf_model.predict(row)[0])
            proba = clf_model.predict_proba(row)[0]
            is_positive = label == clf_schema["positive_label"]
            good = is_positive == clf_topic.get("positive_is_good", True)
            text = clf_topic.get("yes_text", "Yes") if is_positive else clf_topic.get("no_text", label)
            st.markdown(
                f'<div class="result {"good" if good else "warn"}">'
                f'<div class="label">{clf_topic["short"]}</div>'
                f'<div class="value">{"✅" if good else "⚠️"} {text}</div></div>',
                unsafe_allow_html=True)
            st.markdown("**Confidence**")
            prob_bars([str(c) for c in clf_model.classes_], proba)
        m = clf_schema["metrics"]
        performance(clf_schema,
                    [("Accuracy", f"{m['Accuracy']:.0%}"), ("Precision", f"{m['Precision']:.0%}"),
                     ("Recall", f"{m['Recall']:.0%}"), ("F1", f"{m['F1']:.0%}")],
                    "classification_confusion_matrix.png", "Confusion matrix")

st.markdown('<p style="text-align:center;opacity:.6;font-size:.8rem;margin-top:2rem">'
            'Made with Streamlit · scikit-learn</p>', unsafe_allow_html=True)
