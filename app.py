import streamlit as st
import pandas as pd
import joblib, shap
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bankruptcy Risk Predictor", page_icon="🏦", layout="wide")

# ============ STYLE ============
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(180deg, #EAF0F9 0%, #F8FAFD 100%); }
#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero { background: linear-gradient(120deg, #0B1F3A 0%, #12315F 55%, #1E5BD8 100%);
        border-radius: 18px; padding: 30px 36px; color: #fff; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(11,31,58,.25); }
.hero h1 { color:#fff; margin:0; font-size:2.1rem; font-weight:800; letter-spacing:-.5px; padding:0; }
.hero p { color:#C9D8F0; margin:6px 0 0 0; font-size:1rem; }

.kpis { display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-bottom:22px; }
.kpi { background:#fff; border-radius:14px; padding:16px 18px; border-top:4px solid #1E5BD8;
       box-shadow: 0 4px 14px rgba(15,31,61,.08); }
.kpi .v { font-size:1.6rem; font-weight:800; color:#0B1F3A; line-height:1.2; }
.kpi .l { font-size:.75rem; color:#5B6B85; text-transform:uppercase; letter-spacing:.7px; }

div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:16px;
        box-shadow: 0 4px 14px rgba(15,31,61,.08); border:1px solid #E3EAF5; }

.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:#fff; border-radius:10px 10px 0 0; padding:10px 22px; }
.stTabs [data-baseweb="tab"] p { font-weight:600; }
.stTabs [aria-selected="true"] { background:#1E5BD8; }
.stTabs [aria-selected="true"] p { color:#fff; }

.card-title { font-size:1.1rem; font-weight:700; color:#0B1F3A; margin-bottom:4px; }
.card-sub { font-size:.85rem; color:#5B6B85; margin-bottom:10px; }

.stButton > button { background: linear-gradient(120deg, #12315F, #1E5BD8); color:#fff; border:none;
        border-radius:10px; padding:10px 34px; font-weight:700; }
.stButton > button:hover { filter: brightness(1.12); color:#fff; }

.res { border-radius:16px; padding:22px 24px; color:#fff; display:flex;
       justify-content:space-between; align-items:center; box-shadow:0 8px 22px rgba(0,0,0,.15); }
.res.high { background: linear-gradient(120deg, #B3261E, #E5484D); }
.res.mid  { background: linear-gradient(120deg, #B7791F, #F5A524); }
.res.low  { background: linear-gradient(120deg, #0F7B4D, #2FBF71); }
.res-title { font-size:1.5rem; font-weight:800; }
.res-sub { font-size:.85rem; opacity:.92; }
.res-prob { font-size:2.4rem; font-weight:800; text-align:right; line-height:1; }
.res-prob span { display:block; font-size:.7rem; font-weight:500; opacity:.9; margin-top:4px; }

.gauge { position:relative; height:12px; border-radius:8px; margin:22px 0 6px 0;
         background: linear-gradient(90deg, #2FBF71, #F5A524, #E5484D); }
.gauge .marker { position:absolute; top:-6px; width:6px; height:24px; background:#0B1F3A;
                 border-radius:3px; border:2px solid #fff; }
.gauge .tick { position:absolute; top:-3px; width:2px; height:18px; background:#0B1F3A; opacity:.45; }
.gauge-labels { display:flex; justify-content:space-between; font-size:.72rem; color:#5B6B85; }

.drivers { font-size:.9rem; color:#0F1F3D; margin-top:14px; }
.drivers b { color:#0B1F3A; }
.up { color:#C0392B; font-weight:600; }
.down { color:#1E8E5A; font-weight:600; }

[data-testid="stSidebar"] { background:#0B1F3A; }
[data-testid="stSidebar"] * { color:#DCE6F7; }
[data-testid="stSidebar"] h3 { color:#fff; }
.foot { text-align:center; color:#7A8AA6; font-size:.8rem; margin-top:30px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ============ LOAD ============
@st.cache_resource
def load():
    model = XGBClassifier()
    model.load_model("final_xgb.json")
    cfg = joblib.load("final_config.pkl")
    scaler = joblib.load("scaler.pkl")
    low, high = joblib.load("clip_bounds.pkl")
    return model, cfg["threshold"], cfg["features"], scaler, low, high

model, THR, FEATURES, scaler, low, high = load()
ALL_COLS = list(scaler.feature_names_in_)
explainer = shap.TreeExplainer(model)

TOP = [
    "Total debt/Total net worth",
    "Persistent EPS in the Last Four Seasons",
    "Borrowing dependency",
    "Current Liability to Assets",
    "Allocation rate per person",
    "ROA(C) before interest and depreciation before interest",
    "Equity to Liability",
    "Retained Earnings to Total Assets",
]

def preprocess(raw):
    """raw company data -> clip -> scale -> keep the 30 selected features"""
    raw = raw[ALL_COLS].clip(low, high, axis=1)
    scaled = pd.DataFrame(scaler.transform(raw), columns=ALL_COLS)
    return scaled[FEATURES]

def result_card(p):
    if p >= THR:
        cls, icon, title, sub = "high", "⚠️", "HIGH RISK", "Above the decision threshold: likely distress"
    elif p >= THR / 2:
        cls, icon, title, sub = "mid", "🟠", "ELEVATED RISK", "Below the threshold but worth monitoring"
    else:
        cls, icon, title, sub = "low", "✅", "LOW RISK", "Financial profile looks healthy"
    pos = min(max(p * 100, 1), 99)
    html = (
        f'<div class="res {cls}"><div style="display:flex;gap:14px;align-items:center;">'
        f'<div style="font-size:2.2rem">{icon}</div><div><div class="res-title">{title}</div>'
        f'<div class="res-sub">{sub}</div></div></div>'
        f'<div class="res-prob">{p:.1%}<span>bankruptcy probability</span></div></div>'
        f'<div class="gauge"><div class="tick" style="left:{THR*100:.0f}%"></div>'
        f'<div class="marker" style="left:{pos:.1f}%"></div></div>'
        f'<div class="gauge-labels"><span>0% safe</span><span>threshold {THR:.0%}</span><span>100% risky</span></div>'
    )
    st.markdown(html, unsafe_allow_html=True)

# ============ SIDEBAR ============
with st.sidebar:
    st.markdown("### 🏦 About")
    st.markdown("An early-warning tool that estimates how likely a company is to go bankrupt, "
                "from its financial ratios.")
    st.markdown("### ⚙️ How it works")
    st.markdown("1. Ratios are **clipped** and **scaled**\n"
                "2. **30 key features** are selected\n"
                "3. **XGBoost** predicts the probability\n"
                "4. **SHAP** explains the decision")
    st.markdown("### 🎯 Decision threshold")
    st.markdown(f"**{THR:.0%}** (probability above this is flagged as risk)")
    st.markdown("---")
    st.caption("Educational project. Not financial advice.")

# ============ HEADER ============
HERO = (
    '<div class="hero"><h1>🏦 Company Bankruptcy Risk Predictor</h1>'
    '<p>AI-powered early warning system &nbsp;|&nbsp; XGBoost + SMOTE &nbsp;|&nbsp; Explainable with SHAP</p></div>'
    '<div class="kpis">'
    '<div class="kpi"><div class="v">XGBoost</div><div class="l">Final model</div></div>'
    '<div class="kpi"><div class="v">61%</div><div class="l">Bankruptcies caught (recall)</div></div>'
    '<div class="kpi"><div class="v">0.51</div><div class="l">F1 score (test)</div></div>'
    '<div class="kpi"><div class="v">0.94</div><div class="l">ROC-AUC (test)</div></div>'
    '</div>'
)
st.markdown(HERO, unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔍  Single company", "📂  Batch CSV"])

# ============ TAB 1 ============
with tab1:
    with st.container(border=True):
        st.markdown('<div class="card-title">Financial ratios</div>'
                    '<div class="card-sub">Set the 8 most important ratios. All other ratios are set to the typical (median) company.</div>',
                    unsafe_allow_html=True)
        row = dict(zip(ALL_COLS, scaler.center_))
        c = st.columns(2)
        for i, f in enumerate(TOP):
            lo, hi = float(low[f]), float(high[f])
            with c[i % 2]:
                row[f] = st.slider(f, lo, hi, float(row[f]),
                                   step=max((hi - lo) / 200, 1e-4), format="%.4f")
        go = st.button("Predict risk", type="primary")

    if go:
        X = preprocess(pd.DataFrame([row]))
        p = float(model.predict_proba(X)[:, 1][0])
        sv = explainer(X)

        left, right = st.columns([1, 1.15])
        with left:
            with st.container(border=True):
                st.markdown('<div class="card-title">Risk assessment</div>', unsafe_allow_html=True)
                result_card(p)
                vals = pd.Series(sv.values[0], index=FEATURES).sort_values()
                ups = vals[vals > 0].tail(3).iloc[::-1].index.tolist()
                downs = vals[vals < 0].head(2).index.tolist()
                txt = ""
                if ups:
                    txt += '<div class="drivers"><b>Pushing toward bankruptcy:</b><br>' + \
                           "<br>".join(f'<span class="up">▲ {n}</span>' for n in ups) + "</div>"
                if downs:
                    txt += '<div class="drivers"><b>Pushing toward safe:</b><br>' + \
                           "<br>".join(f'<span class="down">▼ {n}</span>' for n in downs) + "</div>"
                st.markdown(txt, unsafe_allow_html=True)
        with right:
            with st.container(border=True):
                st.markdown('<div class="card-title">Why? (SHAP explanation)</div>'
                            '<div class="card-sub">Red bars push toward bankruptcy, blue bars push toward safe.</div>',
                            unsafe_allow_html=True)
                shap.plots.waterfall(sv[0], max_display=10, show=False)
                st.pyplot(plt.gcf())
                plt.close("all")

# ============ TAB 2 ============
with tab2:
    with st.container(border=True):
        st.markdown('<div class="card-title">Batch prediction</div>'
                    '<div class="card-sub">Upload a CSV with many companies. Tip: try test_clean.csv with "Already scaled".</div>',
                    unsafe_allow_html=True)
        mode = st.radio("CSV type", ["Raw values (original columns)", "Already scaled (like test_clean.csv)"],
                        horizontal=True)
        up = st.file_uploader("Upload CSV", type="csv")

    if up is not None:
        df = pd.read_csv(up)
        df.columns = df.columns.str.strip()
        df = df.drop(columns=["Bankrupt?"], errors="ignore")
        try:
            X = preprocess(df) if mode.startswith("Raw") else df[FEATURES]
            out = df.copy()
            out["bankruptcy_probability"] = model.predict_proba(X)[:, 1]
            out["prediction"] = (out["bankruptcy_probability"] >= THR).map({True: "Risk", False: "Safe"})

            n, r = len(out), int((out["prediction"] == "Risk").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Companies analysed", f"{n:,}")
            m2.metric("Flagged as risk", f"{r:,}")
            m3.metric("Share flagged", f"{r / n:.1%}")

            with st.container(border=True):
                st.markdown('<div class="card-title">Results (riskiest first)</div>', unsafe_allow_html=True)
                show = out[["bankruptcy_probability", "prediction"]].sort_values(
                    "bankruptcy_probability", ascending=False)
                st.dataframe(show, column_config={
                    "bankruptcy_probability": st.column_config.ProgressColumn(
                        "Bankruptcy probability", min_value=0.0, max_value=1.0, format="%.2f")})
                st.download_button("⬇️ Download results", out.to_csv(index=False), "predictions.csv")
        except KeyError as e:
            st.error(f"Missing columns in your CSV: {e}")

st.markdown('<div class="foot">Built with Streamlit, XGBoost and SHAP</div>', unsafe_allow_html=True)
