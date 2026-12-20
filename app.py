import os, json, joblib, io, datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import tensorflow as tf
from pathlib import Path

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="LendingClub | Credit Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# MODEL LOADING (CACHED FOR STREAMLIT)
# ============================================================
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "./models/final_multitask_ecl"))
REQUIRED_FILES = [
    "multitask_pd_lgd_model.keras",
    "preprocessor.joblib",
    "pd_isotonic_calibrator.joblib",
    "selected_lgd_regressor.joblib",
    "config.json",
]

@st.cache_resource
def load_artifacts():
    missing = [n for n in REQUIRED_FILES if not (MODEL_DIR / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files in {MODEL_DIR}: {missing}. "
            "Make sure the models/final_multitask_ecl folder is uploaded to GitHub."
        )
    with open(MODEL_DIR / "config.json") as f:
        cfg = json.load(f)
    pd_m = tf.keras.models.load_model(MODEL_DIR / "multitask_pd_lgd_model.keras", compile=False)
    prep = joblib.load(MODEL_DIR / "preprocessor.joblib")
    cal = joblib.load(MODEL_DIR / "pd_isotonic_calibrator.joblib")
    lgd_m = joblib.load(MODEL_DIR / "selected_lgd_regressor.joblib")
    return cfg, pd_m, prep, cal, lgd_m

try:
    CONFIG, pd_model, preprocessor, pd_calibrator, lgd_model = load_artifacts()
except Exception as e:
    st.error(f"**Model Loading Error:** {e}")
    st.stop()

NUMERIC_FEATURES = [
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "mort_acc", "pub_rec_bankruptcies", "tax_liens", "term_months", "emp_length_years",
    "credit_history_months", "fico_average"
]
CATEGORICAL_FEATURES = [
    "sub_grade", "home_ownership", "verification_status", "purpose",
    "addr_state", "initial_list_status", "application_type"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def find_threshold(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "threshold" in str(k).lower() and isinstance(v, (int, float)):
                return float(v)
        for v in obj.values():
            r = find_threshold(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_threshold(v)
            if r is not None:
                return r
    return None

THRESHOLD_FROM_CONFIG = find_threshold(CONFIG) is not None
PD_THRESHOLD = find_threshold(CONFIG) or 0.168945
HIGH_CUT = max(PD_THRESHOLD * 1.5, 0.25)

CAVEAT = (
    "Research prototype only. EAD is supplied by the user, not inferred as a verified balance. "
    "LGD is based on the project's recovery-derived proxy. Not a lending decision or regulatory/accounting ECL."
)

# ============================================================
# BACKEND INFERENCE LOGIC (UNCHANGED)
# ============================================================
def extract_outputs(prediction):
    if isinstance(prediction, dict):
        pv, lv = prediction.get("pd_output"), prediction.get("lgd_output")
        if pv is None or lv is None:
            keys = list(prediction.keys())
            pk = next((k for k in keys if "pd" in k.lower()), keys[0])
            lk = next((k for k in keys if "lgd" in k.lower()), keys[-1])
            pv, lv = prediction[pk], prediction[lk]
    elif isinstance(prediction, (list, tuple)):
        names = list(getattr(pd_model, "output_names", []))
        pi = next((i for i, n in enumerate(names) if "pd" in n.lower()), 0)
        li = next((i for i, n in enumerate(names) if "lgd" in n.lower()), 1)
        pv, lv = prediction[pi], prediction[li]
    else:
        raise ValueError("The loaded neural network did not return both PD and LGD outputs.")
    return float(np.asarray(pv).reshape(-1)[0]), float(np.asarray(lv).reshape(-1)[0])

def risk_band(p):
    if p >= HIGH_CUT:
        return "HIGH RISK", "#f04438", "high", "Elevated predicted probability of default. Review the application carefully."
    if p >= PD_THRESHOLD:
        return "WATCHLIST", "#f79009", "watch", "The predicted probability is above the validation-selected decision threshold."
    return "LOWER RISK", "#12b76a", "low", "The predicted probability is below the validation-selected decision threshold."

def money(v):
    return f"${v:,.2f}"

def score_application(raw_dict, ead):
    raw = dict(raw_dict)
    ead = float(ead)
    for k in NUMERIC_FEATURES:
        raw[k] = float(raw[k])
    if ead < 0:
        raise ValueError("EAD cannot be negative.")
    if raw["loan_amnt"] <= 0 or raw["annual_inc"] < 0:
        raise ValueError("Loan amount must be positive and annual income cannot be negative.")
    X = preprocessor.transform(pd.DataFrame([raw], columns=FEATURES))
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    raw_pd, nn_lgd = extract_outputs(pd_model.predict(X, verbose=0))
    cal_pd = float(np.clip(float(pd_calibrator.predict(np.array([raw_pd]))[0]), 0, 1))
    lgd = float(np.clip(float(np.asarray(lgd_model.predict(X)).reshape(-1)[0]), 0, 1))
    band, color, key, why = risk_band(cal_pd)
    return dict(
        raw=raw, ead=ead, raw_pd=raw_pd, nn_lgd=nn_lgd, pd=cal_pd, lgd=lgd,
        ecl=cal_pd * lgd * ead, band=band, color=color, key=key, why=why
    )

# ============================================================
# CSS & ANIMATIONS
# ============================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Figtree:wght@400;500;600;700&display=swap');
:root{--navy:#0b1b3a;--blue:#3867f5;--cyan:#31c6c2;--ink:#14264a;--muted:#64748b}
.stApp{font-family:Figtree,sans-serif!important;background:linear-gradient(180deg,#f4f7ff,#f8fbff 40%)!important}
.block-container{max-width:1280px!important;padding-top:1.5rem!important;padding-bottom:2.5rem!important}

/* --- Hero Banner --- */
#hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:20px;padding:28px 34px;border-radius:26px;color:#fff;margin-bottom:18px;background:linear-gradient(115deg,#0b1b3a,#1b3b86 60%,#1f7f95)}
.hero-glow{position:absolute;width:320px;height:320px;border-radius:50%;background:radial-gradient(circle,rgba(49,198,194,.28),transparent 70%);right:-60px;top:-90px;pointer-events:none}
.hero-title{font-family:Sora,sans-serif;font-size:clamp(24px,3.2vw,38px)!important;margin:10px 0 6px!important;line-height:1.12!important;background:linear-gradient(90deg,#ffffff 0%,#dbeafe 55%,#7fe4df 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.hero-title span{-webkit-text-fill-color:#31c6c2;font-weight:400;margin:0 4px}
.tagline{color:#d7e5f4;font-size:15px;margin:0}
.status{display:inline-flex;align-items:center;gap:8px;font-size:12px;font-weight:600;color:#ecfeff!important;background:rgba(255,255,255,.16);backdrop-filter:blur(8px);border:1px solid rgba(255,255,255,.28);padding:6px 14px;border-radius:999px}
.dot{width:8px;height:8px;border-radius:50%;background:#4ade80;animation:pulse 2s infinite}
.hero-meta{margin-top:14px;display:flex;gap:10px;flex-wrap:wrap}
.hero-meta span{color:#f8fafc!important;background:rgba(255,255,255,.14);backdrop-filter:blur(8px);border:1px solid rgba(127,228,223,.45);padding:6px 13px;border-radius:999px;font-size:12px;font-weight:600}
.bot{width:130px;flex:none;animation:float 4s ease-in-out infinite}
.eye{animation:blink 5s infinite;transform-origin:center;transform-box:fill-box}
.coins i{position:absolute;font-style:normal;font-weight:700;width:30px;height:30px;border-radius:50%;background:rgba(255,255,255,.12);display:grid;place-items:center;color:#7fe4df;animation:float 5s ease-in-out infinite}
.coins i:nth-child(1){right:26%;top:14%}.coins i:nth-child(2){right:9%;top:62%;animation-delay:-1s}.coins i:nth-child(3){right:34%;top:68%;animation-delay:-2s}.coins i:nth-child(4){right:3%;top:12%;animation-delay:-3s}

/* --- Overview Light Blue Single Theme & Thinking Man --- */
.ov-banner{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;background:linear-gradient(120deg,#f0f7ff,#e0f2fe);border:1.5px solid #bae6fd;border-radius:22px;padding:22px 26px;margin-bottom:16px;animation:ovFadeUp .55s ease both}
.ov-banner h2{font-family:Sora,sans-serif;font-size:22px;margin:6px 0;color:#0b1b3a}
.ov-banner p{margin:0;font-size:13px;color:#475569;max-width:620px}
.ov-eyebrow{display:inline-flex;align-items:center;font-size:11px;font-weight:700;background:#dbeafe;color:#1d4ed8;padding:4px 10px;border-radius:999px}
.think-man{width:150px;height:auto;flex:none;cursor:pointer;transition:transform .25s ease}
.think-man:hover{transform:scale(1.06)}
.tm-head{transform-origin:82px 86px;animation:headThink 3.8s ease-in-out infinite}
.tb{transform-origin:center;animation:bubblePop 3.2s ease-in-out infinite}
.tb2{animation-delay:.35s}.tb3{animation-delay:.7s}

.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.ov-blue-card{background:#f0f7ff;border:1.5px solid #bfdbfe;border-radius:20px;padding:18px;transition:transform .25s,box-shadow .25s;animation:ovFadeUp .55s ease both}
.ov-blue-card:hover{background:#e0f2fe;border-color:#60a5fa;transform:translateY(-4px);box-shadow:0 12px 24px rgba(56,103,245,.12)}
.mtag{font-size:11px;color:#1e40af;background:#dbeafe;display:inline-block;padding:2px 9px;border-radius:20px;font-weight:600}
.mval{font-family:Sora,sans-serif;font-size:26px;font-weight:700;color:#0b1b3a;margin:10px 0 2px}
.mlabel{color:#475569;font-size:13px;font-weight:500}
.section-head{font-family:Sora,sans-serif;font-size:17px;font-weight:700;color:#0b1b3a;margin:20px 0 8px}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.node{background:#fff;border:1px solid #bfdbfe;border-radius:14px;padding:9px 14px;font-weight:600;font-size:13px;color:#0b1b3a;animation:ovWave 4.2s ease-in-out infinite}
.ov-arrow{color:#3867f5;font-size:20px;opacity:.6}
.ov-split{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:14px}
.ov-info-card{background:#f8fbff;border:1.5px solid #dbeafe;border-radius:18px;padding:16px 18px}
.ov-info-title{font-family:Sora,sans-serif;font-size:14px;font-weight:700;color:#0b1b3a;margin-bottom:6px;display:flex;align-items:center}
.ov-info-card p{margin:0;font-size:13px;color:#475569;line-height:1.5}
.bands{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
.band{border-radius:16px;padding:14px;display:flex;flex-direction:column;gap:2px;border:1px solid}
.band.low{background:#e8faf1;border-color:#a6e9c6}.band.watch{background:#fff4e0;border-color:#f7d79a}.band.high{background:#feeceb;border-color:#f8b9b3}
.formulabox{margin-top:14px;font-family:Sora,sans-serif;font-size:21px;text-align:center;padding:16px;border-radius:18px;background:linear-gradient(135deg,#e0f2fe,#eff6ff);border:1.5px solid #93c5fd;color:#0b1b3a}
.flips{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.flip{perspective:900px;height:125px}.flip-in{position:relative;height:100%;transition:transform .6s;transform-style:preserve-3d}
.flip:hover .flip-in{transform:rotateY(180deg)}
.face{position:absolute;inset:0;backface-visibility:hidden;border-radius:18px;padding:14px;display:flex;flex-direction:column;justify-content:center;font-size:13px}
.front{background:#fff;border:1px solid #d8e0f5;color:#0b1b3a}.front b{font-family:Sora,sans-serif;font-size:20px}.front span{color:#64748b}
.back{background:linear-gradient(135deg,#3867f5,#6a5cf0);color:#fff;transform:rotateY(180deg)}

/* --- Wizard Stepper --- */
.wiz-wrap{position:relative;background:#fff;border:1px solid #e0e6f5;border-radius:20px;padding:16px 20px;margin-bottom:16px;box-shadow:0 8px 24px rgba(15,35,75,.05)}
.wiz-track{position:relative;height:5px;background:#e8eef8;border-radius:10px;margin:0 36px -22px;z-index:0;top:16px}
.wiz-fill{height:100%;background:linear-gradient(90deg,#3867f5,#31c6c2);border-radius:10px;transition:width .45s ease}
.wiz-steps{position:relative;z-index:1;display:grid;grid-template-columns:repeat(5,1fr);gap:8px;text-align:center}
.wiz-step{display:flex;flex-direction:column;align-items:center;gap:6px}
.wiz-circle{width:36px;height:36px;border-radius:50%;display:grid;place-items:center;font-size:15px;font-weight:700;background:#f1f5f9;color:#64748b;border:2px solid #cbd5e1}
.wiz-step.active .wiz-circle{background:linear-gradient(135deg,#3867f5,#6a5cf0);color:#fff;border-color:#3867f5;transform:scale(1.1);box-shadow:0 0 0 6px rgba(56,103,245,.15)}
.wiz-step.done .wiz-circle{background:#12b76a;color:#fff;border-color:#12b76a}
.wiz-meta span{display:block;font-size:10px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em}
.wiz-meta b{font-family:Sora,sans-serif;font-size:12px;color:#0b1b3a}

/* --- Pastel Light FICO Card --- */
.fico-card{border-radius:22px;padding:18px;box-shadow:0 10px 26px rgba(15,35,75,.07);transition:all .4s ease;margin-bottom:12px}
.fico-top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.fico-chip{font-size:11px;letter-spacing:.06em;font-weight:700;opacity:.82}
.fico-badge{font-size:10px;padding:4px 10px;border-radius:999px;font-weight:800}
.fico-score{font-family:Sora,sans-serif;font-size:40px;font-weight:800;margin:8px 0 2px;line-height:1}
.fico-score span{font-size:13px;font-weight:700;opacity:.7;margin-left:6px}
.fico-tier{font-size:13px;font-weight:600;opacity:.85;margin-bottom:12px}
.fico-bar{position:relative;height:8px;border-radius:999px;background:linear-gradient(90deg,#fca5a5,#fde68a,#93c5fd,#6ee7b7)}
.fico-bar i{position:absolute;top:-5px;width:18px;height:18px;border-radius:50%;background:#fff;border:3px solid #1e3a8a;transform:translateX(-50%)}
.fico-scale{display:flex;justify-content:space-between;font-size:10px;font-weight:600;opacity:.72;margin-top:6px}

/* --- Animated Meters --- */
.meter-card{background:#f8faff;border:1px solid #e2e8f6;border-radius:14px;padding:10px 14px;margin:8px 0}
.meter-head{display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px;color:#0b1b3a}
.meter-track{height:9px;border-radius:999px;background:#e5ebf5;overflow:hidden}
.meter-fill{height:100%;border-radius:999px;transition:width .4s ease}
.pulse-bar{animation:barPulse 1.3s infinite}

/* --- Vertical Result Card & Isotype Chart --- */
.result-shell{background:#fff;border:1.5px solid #e0e6f5;border-radius:22px;padding:20px;box-shadow:0 12px 35px rgba(22,43,77,.07);margin-top:12px}
.result-shell.high{border-color:#f04438}.result-shell.watch{border-color:#f7b955}.result-shell.low{border-color:#8fdcb4}
.mood{display:flex;flex-direction:column;align-items:center;text-align:center;gap:8px;margin-bottom:14px}
.mascot{width:92px}
.mood-title{font-family:Sora,sans-serif;font-weight:700;color:#0b1b3a;font-size:16px}
.score-note{color:#64748b;font-size:12px}
.risk-pill{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--risk);color:var(--risk);background:#fff;border-radius:30px;padding:5px 12px;font-weight:700;font-size:12px}
.metric-grid{display:flex;flex-direction:column;gap:10px}
.metric-card{background:#f7f9fc;border:1px solid #edf1f6;border-radius:16px;padding:12px 14px}
.metric-card.featured{background:linear-gradient(145deg,#e9efff,#e6fbfa)}
.metric-label{font-size:12px;color:#64748b}.metric-value{font-family:Sora,sans-serif;font-size:24px;font-weight:700;color:#0b1b3a;margin:4px 0}
.bar{height:6px;background:#e5ebf5;border-radius:6px;overflow:hidden;margin-bottom:4px}.bar i{display:block;height:100%;border-radius:6px}
.iso-wrap{background:#f8faff;border:1px solid #e2e8f6;border-radius:16px;padding:12px;margin:12px 0}
.iso-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.iso-title{font-family:Sora,sans-serif;font-size:13px;font-weight:700;color:#0b1b3a}
.iso-badge{font-size:11px;font-weight:700;color:#b42318;background:#feeceb;border:1px solid #f8b9b3;padding:4px 10px;border-radius:999px}
.iso-grid{display:grid;grid-template-columns:repeat(10,1fr);gap:4px;margin:8px 0}
.iso-icon{display:grid;place-items:center;padding:2px;opacity:0;animation:isoPop .35s ease forwards;animation-delay:var(--d)}
.iso-icon svg{width:100%;max-width:19px;height:auto;display:block}
.iso-icon.ok svg{fill:#cbd5e1}
.iso-icon.bad svg{fill:#f04438;filter:drop-shadow(0 0 4px rgba(240,68,56,.5));animation:isoPulse 1.8s ease-in-out infinite}
.iso-legend{display:flex;gap:14px;font-size:11px;color:#475569;margin-top:6px}
.iso-legend b{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:middle}
.dot-bad{background:#f04438}.dot-ok{background:#cbd5e1}
.why{margin-top:10px;font-size:12px;color:#475569;line-height:1.5}
.formula{margin-top:8px;padding:9px 12px;border-radius:12px;background:#f1f4fb;color:#475569;font-size:12px}
.empty{padding:24px;text-align:center;color:#64748b;background:#fff;border-radius:18px;border:1px dashed #cbd5e1;margin-top:10px}
.note-box{background:#fffaf0;border:1px solid #f7e6bd;color:#795b20;border-radius:12px;padding:9px 12px;font-size:12px;margin-top:8px}

@keyframes float{50%{transform:translateY(-8px)}}
@keyframes pulse{70%{box-shadow:0 0 0 8px transparent}}
@keyframes blink{0%,94%,100%{transform:scaleY(1)}97%{transform:scaleY(.1)}}
@keyframes headThink{0%,100%{transform:rotate(0deg)}40%{transform:rotate(-4deg)}70%{transform:rotate(2deg)}}
@keyframes bubblePop{0%,100%{opacity:.55;transform:translateY(0)}50%{opacity:1;transform:translateY(-4px)}}
@keyframes ovFadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes ovWave{0%,15%,100%{background:#fff;border-color:#bfdbfe}7%{background:#eff6ff;border-color:#60a5fa;transform:translateY(-2px)}}
@keyframes barPulse{50%{opacity:.65}}
@keyframes isoPop{from{opacity:0;transform:scale(.3)}to{opacity:1;transform:scale(1)}}
@keyframes isoPulse{0%,100%{transform:scale(1)}50%{transform:scale(1.1)}}

/* === Mobile Responsive Fixes === */
@media (max-width: 768px) {
  #hero, .ov-banner {flex-direction:column!important;text-align:center!important;padding:20px 16px!important;gap:12px!important}
  .hero-meta {justify-content:center!important}
  .bot, .think-man {width:105px!important}
  .wiz-meta span {display:none!important}
  .wiz-meta b {font-size:10px!important}
  .wiz-circle {width:30px!important;height:30px!important;font-size:13px!important}
  .iso-grid {gap:2px!important}
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ============================================================
# HTML HELPER FUNCTIONS
# ============================================================
HERO = """<div id='hero'>
<div class='hero-glow'></div>
<div class='coins'><i>$</i><i>%</i><i>↗</i><i>$</i></div>
<div>
  <div class='status'><span class='dot'></span><span>Dashboard live · Inference only</span></div>
  <h1 class='hero-title'>LendingClub <span>|</span> Credit Risk Intelligence</h1>
  <p class='tagline'>Smarter Lending. Deeper Insights. Better Risk Decisions.</p>
  <div class='hero-meta'>
    <span>⚡ Calibrated Neural PD</span>
    <span>📊 Ridge LGD</span>
    <span>🛡️ Exposure-Aware ECL</span>
  </div>
</div>
<svg class='bot' viewBox='0 0 160 170' aria-label='AI assistant'>
<line x1='80' y1='12' x2='80' y2='30' stroke='#7fe4df' stroke-width='3'/><circle cx='80' cy='10' r='6' fill='#31c6c2'/>
<rect x='34' y='30' width='92' height='70' rx='24' fill='#eef2ff'/><rect x='46' y='44' width='68' height='40' rx='16' fill='#101f3c'/>
<circle class='eye' cx='64' cy='64' r='7' fill='#7fe4df'/><circle class='eye' cx='96' cy='64' r='7' fill='#7fe4df'/>
<path d='M70 76q10 7 20 0' stroke='#7fe4df' stroke-width='3' fill='none' stroke-linecap='round'/>
<rect x='44' y='108' width='72' height='46' rx='16' fill='#c9d6ff'/><rect x='56' y='120' width='8' height='22' rx='3' fill='#3867f5'/>
<rect x='70' y='112' width='8' height='30' rx='3' fill='#31c6c2'/><rect x='84' y='126' width='8' height='16' rx='3' fill='#8b7cf6'/>
<rect x='98' y='118' width='8' height='24' rx='3' fill='#3867f5'/></svg></div>"""

def overview_html():
    icon_spark = "<svg viewBox='0 0 24 24' width='13' height='13' fill='none' stroke='currentColor' stroke-width='2' style='margin-right:5px'><path d='M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2z'/></svg>"
    icon_network = "<svg viewBox='0 0 24 24' width='16' height='16' fill='none' stroke='#1d4ed8' stroke-width='2' style='margin-right:6px'><circle cx='12' cy='5' r='2.5'/><circle cx='5' cy='19' r='2.5'/><circle cx='19' cy='19' r='2.5'/><path d='M12 7.5v4.5M12 12l-5.5 5M12 12l5.5 5'/></svg>"
    icon_ruler = "<svg viewBox='0 0 24 24' width='16' height='16' fill='none' stroke='#1d4ed8' stroke-width='2' style='margin-right:6px'><path d='M3 3v18h18'/><path d='M7 15l4-4 3 3 5-6'/></svg>"

    cards = "".join([
        f"<div class='ov-blue-card'><div class='mtag'>{tag}</div><div class='mval'>{val}</div><div class='mlabel'>{lbl}</div></div>"
        for lbl, val, tag in [
            ("Saved model artifacts", len(REQUIRED_FILES), "Model metadata"),
            ("Input features", len(FEATURES), "Model metadata"),
            ("PD decision threshold", f"{PD_THRESHOLD:.3%}", "From config.json" if THRESHOLD_FROM_CONFIG else "Fallback"),
            ("Network parameters", f"{pd_model.count_params():,}", "Loaded model"),
        ]
    ])
    steps = ["Borrower input", "Preprocessing", "Multi-task network", "PD calibration", "Ridge LGD", "ECL", "Risk report"]
    flow = "<div class='flow'>" + "<span class='ov-arrow'>›</span>".join(
        f"<div class='node' style='animation-delay:{i*400}ms'>{s}</div>" for i, s in enumerate(steps)
    ) + "</div>"
    flips = "".join([
        f"<div class='flip'><div class='flip-in'><div class='face front'><b>{t}</b><span>{s}</span></div><div class='face back'>{d}</div></div></div>"
        for t, s, d in [
            ("PD", "Probability of Default", "Estimated likelihood a borrower defaults over the prediction horizon."),
            ("LGD", "Loss Given Default", "Share of exposure expected to be lost if default happens (0–100%)."),
            ("EAD", "Exposure at Default", "Dollar balance outstanding at default, entered by you."),
            ("ECL", "Expected Credit Loss", "PD × LGD × EAD: probability-weighted dollar loss."),
            ("Calibration", "Isotonic regression", "Aligns raw network scores with observed default rates."),
        ]
    ])
    thinking_man = """
    <svg class='think-man' viewBox='0 0 180 150'>
      <circle class='tb tb1' cx='122' cy='58' r='4' fill='#93c5fd'/>
      <circle class='tb tb2' cx='132' cy='46' r='6.5' fill='#60a5fa'/>
      <g class='tb tb3'>
        <rect x='124' y='12' width='48' height='28' rx='14' fill='#dbeafe' stroke='#60a5fa' stroke-width='2'/>
        <text x='148' y='31' text-anchor='middle' font-size='15' font-weight='700' fill='#1e3a8a'>PD?</text>
      </g>
      <path d='M36 142c0-26 20-42 46-42s46 16 46 42z' fill='#3b82f6'/>
      <path d='M70 100l12 22 12-22z' fill='#e0f2fe'/>
      <g class='tm-head'>
        <circle cx='82' cy='68' r='26' fill='#fde6d2'/>
        <path d='M56 64c0-18 12-28 28-28 15 0 24 9 25 22-8-6-20-9-34-8-9 1-14 7-19 14z' fill='#1e3a8a'/>
        <circle cx='74' cy='69' r='3' fill='#0f172a'/><circle cx='91' cy='69' r='3' fill='#0f172a'/>
        <path d='M76 82q6-3 12 0' stroke='#0f172a' stroke-width='2.5' fill='none' stroke-linecap='round'/>
      </g>
      <path d='M50 138q10-26 28-46' stroke='#2563eb' stroke-width='14' stroke-linecap='round' fill='none'/>
      <circle cx='80' cy='90' r='8' fill='#fde6d2'/>
    </svg>"""
    return f"""
    <div class='ov-banner'>
      <div>
        <div class='ov-eyebrow'>{icon_spark}Interactive Model Overview</div>
        <h2>How LendingClub Risk Scoring Works</h2>
        <p>From 26 borrower inputs to calibrated Probability of Default (PD), Ridge LGD, and Expected Credit Loss.</p>
      </div>
      {thinking_man}
    </div>
    <div class='grid4'>{cards}</div>
    <div class='section-head'>Animated Model Pipeline</div>{flow}
    <div class='ov-split'>
      <div class='ov-info-card'><div class='ov-info-title'>{icon_network}PD Model Details</div>
        <p>Multi-task neural network with a dedicated PD head, followed by <b>isotonic calibration</b>.</p></div>
      <div class='ov-info-card'><div class='ov-info-title'>{icon_ruler}LGD Model Details</div>
        <p><b>Ridge regression</b> selected on validation MAE; reads the same preprocessed feature matrix.</p></div>
    </div>
    <div class='section-head'>Risk Categories</div>
    <div class='bands'>
      <div class='band low'><b>Lower risk</b><span>PD below {PD_THRESHOLD:.2%}</span></div>
      <div class='band watch'><b>Watchlist</b><span>{PD_THRESHOLD:.2%} to {HIGH_CUT:.2%}</span></div>
      <div class='band high'><b>High risk</b><span>{HIGH_CUT:.2%} and above</span></div>
    </div>
    <div class='formulabox'>ECL = PD × LGD × EAD</div>
    <div class='section-head'>Key Terms (hover to flip)</div><div class='flips'>{flips}</div>"""

def render_stepper(active_step):
    steps = [(1, "Loan", "💵"), (2, "Income", "💼"), (3, "Credit", "🛡️"), (4, "Utilization", "📊"), (5, "Profile", "👤")]
    items = []
    for idx, title, icon in steps:
        cls = "done" if idx < active_step else ("active" if idx == active_step else "todo")
        mark = "✓" if idx < active_step else icon
        items.append(f"<div class='wiz-step {cls}'><div class='wiz-circle'>{mark}</div><div class='wiz-meta'><span>Step {idx}</span><b>{title}</b></div></div>")
    pct = (active_step - 1) / (len(steps) - 1) * 100
    return f"<div class='wiz-wrap'><div class='wiz-track'><div class='wiz-fill' style='width:{pct:.0f}%'></div></div><div class='wiz-steps'>{''.join(items)}</div></div>"

def render_fico_card(fico, grade):
    fico = float(fico or 690)
    if fico >= 740:
        tier, bg, border, ink, badge_bg, badge = "Exceptional / Very Good", "linear-gradient(135deg,#ecfdf5,#d1fae5)", "#a7f3d0", "#065f46", "#bbf7d0", "LOW RISK SIGNAL"
    elif fico >= 670:
        tier, bg, border, ink, badge_bg, badge = "Good Credit Profile", "linear-gradient(135deg,#eff6ff,#e0e7ff)", "#c7d2fe", "#1e3a8a", "#dbeafe", "PRIME BAND"
    elif fico >= 580:
        tier, bg, border, ink, badge_bg, badge = "Fair Credit Profile", "linear-gradient(135deg,#fffbeb,#fef3c7)", "#fde68a", "#92400e", "#fde68a", "WATCH BAND"
    else:
        tier, bg, border, ink, badge_bg, badge = "Subprime / High Risk", "linear-gradient(135deg,#fef2f2,#ffe4e6)", "#fecaca", "#991b1b", "#fecdd3", "ALERT BAND"
    pos = max(0, min(100, (fico - 600) / 250 * 100))
    return f"""<div class='fico-card' style='background:{bg};border:1.5px solid {border};color:{ink}'>
        <div class='fico-top'><span class='fico-chip'>LIVE BORROWER CARD · GRADE {grade}</span>
        <span class='fico-badge' style='background:{badge_bg};border:1px solid {border}'>{badge}</span></div>
        <div class='fico-score'>{int(fico)}<span>FICO</span></div>
        <div class='fico-tier'>{tier}</div>
        <div class='fico-bar'><i style='left:{pos:.1f}%;border-color:{ink}'></i></div>
        <div class='fico-scale'><span>600</span><span>700</span><span>775</span><span>850</span></div></div>"""

def render_meter(label, val, max_val, warn_at=30, danger_at=50):
    v = float(val or 0)
    pct = max(0, min(100, v / max_val * 100))
    if v >= danger_at:
        color, state, cls = "#f04438", "High", "pulse-bar"
    elif v >= warn_at:
        color, state, cls = "#f79009", "Moderate", ""
    else:
        color, state, cls = "#12b76a", "Healthy", ""
    return f"<div class='meter-card'><div class='meter-head'><b>{label}</b><span style='color:{color}'>{v:.1f}% · {state}</span></div><div class='meter-track'><div class='meter-fill {cls}' style='width:{pct:.1f}%;background:{color}'></div></div></div>"

def render_isotype(p):
    n = int(round(p * 100))
    person_svg = "<svg viewBox='0 0 24 24'><circle cx='12' cy='6' r='4'/><path d='M5 20c0-4 3-7 7-7s7 3 7 7z'/></svg>"
    icons = "".join(f"<i class='iso-icon {'bad' if i < n else 'ok'}' style='--d:{i*12}ms'>{person_svg}</i>" for i in range(100))
    return f"""<div class='iso-wrap'>
      <div class='iso-head'><span class='iso-title'>100-Borrower Isotype View</span>
      <span class='iso-badge'>{n} / 100 expected to default</span></div>
      <div class='iso-grid'>{icons}</div>
      <div class='iso-legend'><span><b class='dot-bad'></b>Default risk ({n})</span><span><b class='dot-ok'></b>Expected repaid ({100-n})</span></div></div>"""

def render_mascot(key):
    col = {"low": "#12b76a", "watch": "#f79009", "high": "#f04438"}[key]
    eyes = "<circle cx='47' cy='56' r='5' fill='#14264a'/><circle cx='73' cy='56' r='5' fill='#14264a'/>"
    if key == "low":
        mouth = "<path d='M42 72q18 16 36 0' stroke='#14264a' stroke-width='4' fill='none' stroke-linecap='round'/>"
    elif key == "watch":
        mouth = "<path d='M44 76q8-6 16 0t16 0' stroke='#14264a' stroke-width='4' fill='none' stroke-linecap='round'/>"
        eyes += "<path d='M38 44l16 4M82 44l-16 4' stroke='#14264a' stroke-width='3' stroke-linecap='round'/>"
    else:
        mouth = "<path d='M46 80q14-14 28 0z' fill='#14264a'/>"
        eyes += "<path d='M34 42l20 8M86 42l-20 8' stroke='#14264a' stroke-width='4' stroke-linecap='round'/>"
    return f"<svg class='mascot' viewBox='0 0 120 110'><circle cx='60' cy='62' r='42' fill='{col}'/>{eyes}{mouth}</svg>"

def render_result_card(r):
    mood = {
        "low": ("All clear", "Comfortable against the model's threshold."),
        "watch": ("Keep an eye on this one", "Over the decision threshold; review closely."),
        "high": ("Alert: review carefully", "Well above the threshold. High default risk."),
    }[r["key"]]
    pct = min(r["pd"] / max(HIGH_CUT * 1.6, 0.01), 1) * 100
    return f"""<div class='result-shell {r["key"]}'>
      <div class='mood'>{render_mascot(r["key"])}
        <div class='risk-pill' style='--risk:{r["color"]}'>{r["band"]}</div>
        <div class='mood-title'>{mood[0]}</div><div class='score-note'>{mood[1]}</div>
      </div>
      <div class='metric-grid'>
        <div class='metric-card'><div class='metric-label'>Probability of default (Calibrated PD)</div>
          <div class='metric-value'>{r["pd"]:.2%}</div><div class='bar'><i style='width:{pct:.1f}%;background:{r["color"]}'></i></div></div>
        <div class='metric-card'><div class='metric-label'>Loss given default (Ridge LGD)</div>
          <div class='metric-value'>{r["lgd"]:.2%}</div><div class='bar'><i style='width:{r["lgd"]*100:.1f}%;background:#3867f5'></i></div></div>
        <div class='metric-card featured'><div class='metric-label'>Expected credit loss (ECL)</div>
          <div class='metric-value'>{money(r["ecl"])}</div><div class='metric-label'>EAD: {money(r["ead"])}</div></div>
      </div>
      {render_isotype(r["pd"])}
      <div class='why'><b>Why?</b> {r["why"]} (Threshold: {PD_THRESHOLD:.2%}, High-risk: {HIGH_CUT:.2%})</div>
      <div class='formula'>ECL = {r["pd"]:.4f} × {r["lgd"]:.4f} × {r["ead"]:,.2f} = <b>{money(r["ecl"])}</b></div>
    </div>"""

# ============================================================
# PLOTLY CHARTS
# ============================================================
def base_layout(fig, h=300, title=None):
    fig.update_layout(height=h, margin=dict(l=20, r=20, t=48 if title else 20, b=20),
                      title=title, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def pd_gauge(p):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number=dict(suffix="%", valueformat=".2f"),
        title=dict(text="Calibrated PD"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#101f3c"),
                   steps=[dict(range=[0, PD_THRESHOLD*100], color="#c9f2dc"),
                          dict(range=[PD_THRESHOLD*100, HIGH_CUT*100], color="#fde1ad"),
                          dict(range=[HIGH_CUT*100, 100], color="#fbc9c4")],
                   threshold=dict(line=dict(color="#101f3c", width=4), value=PD_THRESHOLD*100))
    ))
    return base_layout(fig, 280)

def lgd_gauge(l):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=l * 100, number=dict(suffix="%", valueformat=".2f"),
        title=dict(text="Loss Given Default (LGD)"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#101f3c"),
                   steps=[dict(range=[0, 33], color="#dbe6ff"), dict(range=[33, 66], color="#bfd0ff"), dict(range=[66, 100], color="#a2b8ff")])
    ))
    return base_layout(fig, 280)

def ecl_breakdown(p, l, e):
    fig = go.Figure(go.Bar(
        y=["Exposure (EAD)", "× PD (Defaulted Exp.)", "× LGD (ECL)"],
        x=[e, e * p, e * p * l], orientation="h",
        marker_color=["#c7d2fe", "#60a5fa", "#3867f5"],
        text=[money(v) for v in (e, e * p, e * p * l)], textposition="outside"
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(e, 1) * 1.35])
    return base_layout(fig, 290, "ECL Breakdown: EAD × PD × LGD")

def make_csv_bytes(r):
    rows = [("prediction", "Calibrated PD", f"{r['pd']:.6f}"),
            ("prediction", "LGD (Ridge)", f"{r['lgd']:.6f}"),
            ("prediction", "EAD", f"{r['ead']:.2f}"),
            ("prediction", "ECL", f"{r['ecl']:.2f}"),
            ("prediction", "Risk category", r["band"])]
    rows += [("input", k, str(v)) for k, v in r["raw"].items()]
    return pd.DataFrame(rows, columns=["section", "name", "value"]).to_csv(index=False).encode("utf-8")

# ============================================================
# SESSION STATE DEFAULTS
# ============================================================
if "step" not in st.session_state:
    st.session_state.step = 1
if "last_result" not in st.session_state:
    st.session_state.last_result = None

STATES = ["CA","NY","TX","FL","NJ","IL","PA","OH","GA","VA","NC","MI","MA","AZ","WA","CO","MD","MN","MO","CT","OR","WI","SC","AL","LA","KY","OK","UT","NV","AR","KS","MS","NM","NE","WV","HI","NH","RI","ME","ID","MT","DE","SD","AK","VT","WY","DC","TN","IN","IA"]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "small_business", "car", "medical", "moving", "vacation", "house", "wedding", "renewable_energy", "educational", "other"]
SUB_GRADES = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]

# ============================================================
# RENDER UI
# ============================================================
st.markdown(HERO, unsafe_allow_html=True)

tab_ov, tab_assess, tab_analytics, tab_ecl, tab_insights = st.tabs([
    "Overview", "Borrower Assessment", "Risk Analytics", "Expected Credit Loss", "Model Insights"
])

with tab_ov:
    st.markdown(overview_html(), unsafe_allow_html=True)

with tab_assess:
    st.markdown(render_stepper(st.session_state.step), unsafe_allow_html=True)
    col_left, col_right = st.columns([7, 5], gap="large")

    with col_left:
        # Persistent borrower inputs inside wizard steps
        s1, s2, s3, s4, s5 = (st.session_state.step == i for i in range(1, 6))

        if s1:
            st.markdown("#### 💵 Step 1 · Loan Information")
            c1, c2 = st.columns(2)
            st.session_state.loan_amnt = c1.slider("Loan amount ($)", 500, 40000, st.session_state.get("loan_amnt", 15000), 100)
            st.session_state.int_rate = c2.slider("Interest rate (%)", 5.0, 31.0, st.session_state.get("int_rate", 13.5), 0.1)
            c3, c4, c5 = st.columns(3)
            st.session_state.term_months = c3.selectbox("Term (months)", [36, 60], index=[36, 60].index(st.session_state.get("term_months", 36)))
            st.session_state.installment = c4.number_input("Monthly installment ($)", 0.0, value=float(st.session_state.get("installment", 510.0)))
            st.session_state.sub_grade = c5.selectbox("Sub-grade", SUB_GRADES, index=SUB_GRADES.index(st.session_state.get("sub_grade", "B3")))
            st.session_state.purpose = st.radio("Loan purpose", PURPOSES, index=PURPOSES.index(st.session_state.get("purpose", "debt_consolidation")), horizontal=True)

        elif s2:
            st.markdown("#### 💼 Step 2 · Employment & Income")
            c1, c2, c3 = st.columns(3)
            st.session_state.annual_inc = c1.number_input("Annual income ($)", 0.0, value=float(st.session_state.get("annual_inc", 65000.0)))
            st.session_state.emp_length_years = c2.selectbox("Employment length (yrs)", list(range(0, 11)), index=st.session_state.get("emp_length_years", 5))
            ver_opts = ["Verified", "Source Verified", "Not Verified"]
            st.session_state.verification_status = c3.selectbox("Income verification", ver_opts, index=ver_opts.index(st.session_state.get("verification_status", "Source Verified")))
            st.session_state.dti = st.slider("Debt-to-income ratio (%)", 0.0, 60.0, float(st.session_state.get("dti", 18.5)), 0.1)
            st.markdown(render_meter("DTI Load Meter", st.session_state.dti, 60, 25, 40), unsafe_allow_html=True)

        elif s3:
            st.markdown("#### 🛡️ Step 3 · Credit History")
            c1, c2 = st.columns(2)
            st.session_state.fico_average = c1.slider("Average FICO score", 600, 850, int(st.session_state.get("fico_average", 690)), 1)
            st.session_state.credit_history_months = c2.slider("Credit history (months)", 0, 720, int(st.session_state.get("credit_history_months", 180)), 1)
            c3, c4, c5 = st.columns(3)
            st.session_state.delinq_2yrs = c3.number_input("Delinquencies (2 yrs)", 0, value=int(st.session_state.get("delinq_2yrs", 0)))
            st.session_state.inq_last_6mths = c4.number_input("Inquiries (6 mos)", 0, value=int(st.session_state.get("inq_last_6mths", 1)))
            st.session_state.pub_rec = c5.number_input("Public records", 0, value=int(st.session_state.get("pub_rec", 0)))
            c6, c7 = st.columns(2)
            st.session_state.pub_rec_bankruptcies = c6.number_input("Bankruptcies", 0, value=int(st.session_state.get("pub_rec_bankruptcies", 0)))
            st.session_state.tax_liens = c7.number_input("Tax liens", 0, value=int(st.session_state.get("tax_liens", 0)))

        elif s4:
            st.markdown("#### 📊 Step 4 · Credit Utilization")
            c1, c2 = st.columns(2)
            st.session_state.revol_bal = c1.number_input("Revolving balance ($)", 0.0, value=float(st.session_state.get("revol_bal", 8500.0)))
            st.session_state.revol_util = c2.slider("Revolving utilization (%)", 0.0, 150.0, float(st.session_state.get("revol_util", 42.0)), 0.1)
            st.markdown(render_meter("Revolving Utilization Meter", st.session_state.revol_util, 150, 30, 75), unsafe_allow_html=True)
            c3, c4, c5 = st.columns(3)
            st.session_state.open_acc = c3.number_input("Open accounts", 0, value=int(st.session_state.get("open_acc", 8)))
            st.session_state.total_acc = c4.number_input("Total accounts", 0, value=int(st.session_state.get("total_acc", 18)))
            st.session_state.mort_acc = c5.number_input("Mortgage accounts", 0, value=int(st.session_state.get("mort_acc", 1)))

        elif s5:
            st.markdown("#### 👤 Step 5 · Borrower Profile")
            home_opts = ["MORTGAGE", "RENT", "OWN", "OTHER", "NONE", "ANY"]
            st.session_state.home_ownership = st.radio("Home ownership", home_opts, index=home_opts.index(st.session_state.get("home_ownership", "RENT")), horizontal=True)
            c1, c2, c3 = st.columns(3)
            st.session_state.addr_state = c1.selectbox("Borrower state", STATES, index=STATES.index(st.session_state.get("addr_state", "CA")))
            st.session_state.initial_list_status = c2.selectbox("Initial listing status", ["f", "w"], index=["f", "w"].index(st.session_state.get("initial_list_status", "f")))
            st.session_state.application_type = c3.selectbox("Application type", ["Individual", "Joint App"], index=["Individual", "Joint App"].index(st.session_state.get("application_type", "Individual")))

        st.markdown("---")
        b1, b2 = st.columns(2)
        if b1.button("← Previous Step", disabled=(st.session_state.step == 1), use_container_width=True):
            st.session_state.step -= 1
            st.rerun()
        if b2.button("Next Step →", disabled=(st.session_state.step == 5), use_container_width=True):
            st.session_state.step += 1
            st.rerun()

    with col_right:
        fico_val = st.session_state.get("fico_average", 690)
        grade_val = st.session_state.get("sub_grade", "B3")
        st.markdown(render_fico_card(fico_val, grade_val), unsafe_allow_html=True)

        ead = st.number_input("Exposure at Default, EAD ($)", min_value=0.0, value=float(st.session_state.get("ead", 12000.0)))
        st.session_state.ead = ead

        if st.button("Analyze Borrower Risk", type="primary", use_container_width=True):
            raw_inputs = {
                "loan_amnt": st.session_state.get("loan_amnt", 15000),
                "term_months": st.session_state.get("term_months", 36),
                "int_rate": st.session_state.get("int_rate", 13.5),
                "installment": st.session_state.get("installment", 510),
                "annual_inc": st.session_state.get("annual_inc", 65000),
                "dti": st.session_state.get("dti", 18.5),
                "emp_length_years": st.session_state.get("emp_length_years", 5),
                "credit_history_months": st.session_state.get("credit_history_months", 180),
                "fico_average": st.session_state.get("fico_average", 690),
                "delinq_2yrs": st.session_state.get("delinq_2yrs", 0),
                "inq_last_6mths": st.session_state.get("inq_last_6mths", 1),
                "open_acc": st.session_state.get("open_acc", 8),
                "pub_rec": st.session_state.get("pub_rec", 0),
                "revol_bal": st.session_state.get("revol_bal", 8500),
                "revol_util": st.session_state.get("revol_util", 42),
                "total_acc": st.session_state.get("total_acc", 18),
                "mort_acc": st.session_state.get("mort_acc", 1),
                "pub_rec_bankruptcies": st.session_state.get("pub_rec_bankruptcies", 0),
                "tax_liens": st.session_state.get("tax_liens", 0),
                "sub_grade": st.session_state.get("sub_grade", "B3"),
                "home_ownership": st.session_state.get("home_ownership", "RENT"),
                "verification_status": st.session_state.get("verification_status", "Source Verified"),
                "purpose": st.session_state.get("purpose", "debt_consolidation"),
                "addr_state": st.session_state.get("addr_state", "CA"),
                "initial_list_status": st.session_state.get("initial_list_status", "f"),
                "application_type": st.session_state.get("application_type", "Individual"),
            }
            with st.spinner("Scoring borrower application..."):
                st.session_state.last_result = score_application(raw_inputs, ead)

        st.markdown(f"<div class='note-box'>PD threshold {PD_THRESHOLD:.3%} · {len(FEATURES)} features · inference only.</div>", unsafe_allow_html=True)

        if st.session_state.last_result:
            st.markdown(render_result_card(st.session_state.last_result), unsafe_allow_html=True)
        else:
            st.markdown("<div class='empty'>Complete the wizard steps and click <b>Analyze Borrower Risk</b>.</div>", unsafe_allow_html=True)

    st.caption(CAVEAT)

with tab_analytics:
    if st.session_state.last_result:
        r = st.session_state.last_result
        c1, c2 = st.columns(2)
        c1.plotly_chart(pd_gauge(r["pd"]), use_container_width=True)
        c2.plotly_chart(lgd_gauge(r["lgd"]), use_container_width=True)
        st.dataframe(pd.DataFrame({
            "Output": ["Calibrated PD", "LGD (Ridge)", "EAD", "ECL", "Risk Category", "Raw NN PD", "NN LGD (Ref)"],
            "Value": [f"{r['pd']:.6f}", f"{r['lgd']:.6f}", f"{r['ead']:.2f}", f"{r['ecl']:.2f}", r["band"], f"{r['raw_pd']:.6f}", f"{r['nn_lgd']:.6f}"]
        }), use_container_width=True)
    else:
        st.info("Run a **Borrower Assessment** first to view risk gauges and analytics.")

with tab_ecl:
    if st.session_state.last_result:
        r = st.session_state.last_result
        st.plotly_chart(ecl_breakdown(r["pd"], r["lgd"], r["ead"]), use_container_width=True)
        st.markdown("### What-If Analysis")
        w1, w2, w3 = st.columns(3)
        wp = w1.slider("PD (%)", 0.0, 100.0, round(r["pd"] * 100, 1))
        wl = w2.slider("LGD (%)", 0.0, 100.0, round(r["lgd"] * 100, 1))
        we = w3.slider("EAD ($)", 0, 100000, int(r["ead"]), 100)
        h_ecl = (wp / 100) * (wl / 100) * we
        st.success(f"**Hypothetical ECL = {money(h_ecl)}** (Change vs. model: {money(h_ecl - r['ecl'])})")
        st.download_button(
            "Download CSV Report",
            data=make_csv_bytes(r),
            file_name=f"credit_risk_report_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv",
            mime="text/csv",
        )
    else:
        st.info("Run a **Borrower Assessment** first to view ECL breakdown and download reports.")

with tab_insights:
    rows = []
    for ly in pd_model.layers:
        try:
            shp = str(ly.output.shape)
        except Exception:
            shp = "n/a"
        rows.append([ly.name, ly.__class__.__name__, shp, ly.count_params()])
    st.dataframe(pd.DataFrame(rows, columns=["Layer", "Type", "Output shape", "Parameters"]), use_container_width=True)
    st.json(CONFIG)