"""Streamlit app: predict a student's final Portuguese grade (G3) with the Week 3 SVR model."""
import joblib
import pandas as pd
import streamlit as st

import features  # noqa: F401  (model.joblib refers to features.prepare_features)

st.set_page_config(page_title="Student Grade Predictor", page_icon=":material/school:",
                   layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

# Default values = median (numbers) or most frequent value (categories) in the dataset
DEFAULTS = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
    "Pstatus": "T", "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
    "Walc": 2, "health": 4, "absences": 2,
}

EXAMPLES = {
    "strong": {
        "failures": 0, "studytime": 3, "absences": 2, "higher": "yes",
        "Medu": 4, "Fedu": 4, "school": "GP", "Dalc": 1, "age": 16},
    "at_risk": {
        "failures": 2, "studytime": 1, "absences": 16, "higher": "no",
        "Medu": 1, "Fedu": 1, "school": "MS", "Dalc": 3, "age": 18},
}

CLASS_AVERAGE = 11.9  # mean G3 in the dataset
MAE = 2.1             # test MAE of the model

EDUCATION = {0: "None", 1: "Primary (4th grade)", 2: "5th to 9th grade",
             3: "Secondary", 4: "Higher education"}
STUDYTIME = {1: "Less than 2 hours", 2: "2 to 5 hours",
             3: "5 to 10 hours", 4: "More than 10 hours"}
TRAVELTIME = {1: "Under 15 min", 2: "15 to 30 min", 3: "30 min to 1 hour", 4: "Over 1 hour"}
FAILURES = {0: "None", 1: "1", 2: "2", 3: "3 or more"}
JOBS = {"teacher": "Teacher", "health": "Health care", "services": "Civil services",
        "at_home": "At home", "other": "Other"}
YES_NO = ["yes", "no"]
yes_no = {"yes": "Yes", "no": "No"}.get

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(name=None):
    st.session_state.update(DEFAULTS)
    if name:
        st.session_state.update(EXAMPLES[name])


def grade_band(grade):
    """Portuguese 0-20 grading scale."""
    if grade < 9.5:
        return "Below passing", "danger"
    if grade < 13.5:
        return "Sufficient", "neutral"
    if grade < 15.5:
        return "Good", "good"
    if grade < 17.5:
        return "Very good", "good"
    return "Excellent", "good"


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,400..600,0..1,0&display=block');
:root {
  --ink: #0B1B33; --muted: #5B6B82; --line: #E3E8F0; --surface: #FFFFFF;
  --primary: #1F4FD8; --primary-dark: #163A9E; --primary-soft: #EAF0FE;
  --good: #0E7C5A; --good-soft: #E6F5EF; --danger: #B42318; --danger-soft: #FDECEA;
  --neutral: #1F4FD8; --neutral-soft: #EAF0FE;
}
.stApp *:not([data-testid*="Icon"]):not(.ms) { font-family: 'Inter', sans-serif; }
.ms { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal;
  line-height: 1; display: inline-block; vertical-align: middle; font-size: 20px;
  font-variation-settings: 'FILL' 0, 'wght' 500; -webkit-font-feature-settings: 'liga'; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], #MainMenu, footer { display: none; }
.block-container { max-width: 880px; padding-top: 2.2rem; padding-bottom: 3rem; }

/* Hero */
.hero { background: linear-gradient(135deg, #0B1B33 0%, #163A9E 60%, #1F4FD8 100%);
  color: #fff; border-radius: 22px; padding: 34px 34px 28px; position: relative; overflow: hidden;
  box-shadow: 0 18px 40px -18px rgba(22, 58, 158, .55); }
.hero::after { content: ""; position: absolute; right: -80px; top: -80px; width: 260px; height: 260px;
  border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,.16), transparent 70%); }
.hero .eyebrow { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600;
  letter-spacing: .02em; color: #C9D6FF; background: rgba(255,255,255,.08);
  border: 1px solid rgba(255,255,255,.16); padding: 6px 12px; border-radius: 999px; }
.hero .eyebrow .ms { font-size: 18px; }
.hero .title { font-size: clamp(30px, 5vw, 42px); font-weight: 800; letter-spacing: -.02em;
  line-height: 1.1; margin: 0 0 10px; color: #fff; }
.hero .lead { font-size: 16.5px; line-height: 1.6; color: #DCE4FA; max-width: 640px; margin: 0; }
.trust { display: flex; flex-wrap: wrap; gap: 10px 22px; margin-top: 22px; }
.trust span { display: inline-flex; align-items: center; gap: 7px; font-size: 13.5px; color: #E8EEFF; }
.trust .ms { font-size: 19px; color: #8FE3C1; }

/* Stats */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0 6px; }
.stat { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 16px 16px 14px; }
.stat .ms { color: var(--primary); background: var(--primary-soft); border-radius: 10px; padding: 7px; font-size: 20px; }
.stat .value { font-size: 22px; font-weight: 700; color: var(--ink); margin-top: 12px; letter-spacing: -.01em; }
.stat .label { font-size: 12.5px; color: var(--muted); margin-top: 2px; line-height: 1.4; }

/* Section headings */
.section { display: flex; align-items: center; gap: 12px; margin: 28px 0 12px; }
.section .ms { color: var(--primary); background: var(--primary-soft); border-radius: 12px; padding: 9px; font-size: 22px; }
.section .h { font-size: 19px; font-weight: 700; color: var(--ink); line-height: 1.2; }
.section .s { font-size: 13.5px; color: var(--muted); margin-top: 2px; }

/* Cards (keyed containers) */
[class*="st-key-card"] { background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
  padding: 22px 22px 10px; box-shadow: 0 1px 2px rgba(11,27,51,.04), 0 8px 24px -16px rgba(11,27,51,.18); }
.card-title { display: flex; align-items: center; gap: 9px; font-weight: 650; font-size: 15.5px;
  color: var(--ink); padding-bottom: 12px; margin-bottom: 6px; border-bottom: 1px solid var(--line); }
.card-title .ms { color: var(--primary); font-size: 21px; }
[data-testid="stExpander"] details { background: var(--surface); border: 1px solid var(--line) !important;
  border-radius: 16px; }
[data-testid="stWidgetLabel"] p { font-weight: 550; color: #23344F; }

/* Buttons */
.stButton button { border-radius: 12px; font-weight: 600; min-height: 46px; border: 1px solid var(--line);
  background: var(--surface); color: var(--ink); transition: all .15s ease; }
.stButton button:hover { border-color: var(--primary); color: var(--primary); background: var(--primary-soft); }
.st-key-predict button { min-height: 56px; font-size: 17px; border: none; color: #fff;
  background: linear-gradient(135deg, #163A9E, #1F4FD8); box-shadow: 0 10px 24px -12px rgba(31,79,216,.8); }
.st-key-predict button:hover { color: #fff; background: linear-gradient(135deg, #0B1B33, #163A9E); }
.st-key-predict button p { font-size: 17px; }

/* Result */
.result { background: var(--surface); border: 1px solid var(--line); border-radius: 20px; padding: 26px;
  margin-top: 10px; box-shadow: 0 18px 40px -24px rgba(11,27,51,.35); animation: rise .35s ease-out; }
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.result .top { display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600;
  letter-spacing: .04em; text-transform: uppercase; color: var(--muted); }
.result .top .ms { font-size: 19px; color: var(--primary); }
.result .main { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 14px; margin: 8px 0 18px; }
.result .grade { font-size: 60px; font-weight: 800; letter-spacing: -.03em; color: var(--ink); line-height: 1; }
.result .of { font-size: 22px; font-weight: 600; color: var(--muted); }
.chip { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; font-weight: 650;
  padding: 6px 12px; border-radius: 999px; align-self: center; }
.chip .ms { font-size: 18px; }
.chip.good { color: var(--good); background: var(--good-soft); }
.chip.neutral { color: var(--neutral); background: var(--neutral-soft); }
.chip.danger { color: var(--danger); background: var(--danger-soft); }
.scale { position: relative; height: 12px; border-radius: 999px; margin: 6px 0 8px;
  background: linear-gradient(90deg, #F6C9C4 0%, #F6C9C4 47.5%, #CFDCFB 47.5%, #CFDCFB 67.5%, #BFE6D6 67.5%, #BFE6D6 100%); }
.scale .range { position: absolute; top: -3px; height: 18px; border-radius: 999px;
  background: rgba(31,79,216,.18); border: 1px dashed rgba(31,79,216,.6); }
.scale .marker { position: absolute; top: 50%; width: 22px; height: 22px; border-radius: 50%; background: var(--ink);
  border: 4px solid #fff; box-shadow: 0 2px 8px rgba(11,27,51,.35); transform: translate(-50%, -50%); }
.scale .avg { position: absolute; top: -6px; width: 2px; height: 24px; background: var(--muted); }
.scale-labels { position: relative; height: 18px; font-size: 12px; color: var(--muted); }
.scale-labels span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.facts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 18px; }
.fact { background: #F7F9FC; border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; }
.fact .k { display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--muted); }
.fact .k .ms { font-size: 17px; }
.fact .v { font-size: 17px; font-weight: 700; color: var(--ink); margin-top: 4px; }
.note { display: flex; gap: 10px; font-size: 13.5px; line-height: 1.55; color: #3B4C66; margin-top: 16px; }
.note .ms { color: var(--muted); font-size: 19px; }

/* How it works + limitations */
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.step { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 18px; }
.step .num { display: inline-flex; align-items: center; justify-content: center; width: 40px; height: 40px;
  border-radius: 12px; background: var(--primary-soft); color: var(--primary); }
.step .t { font-weight: 650; color: var(--ink); margin: 12px 0 4px; font-size: 15px; }
.step .d { font-size: 13.5px; line-height: 1.55; color: var(--muted); }
.limits { background: #FFFBF2; border: 1px solid #F3E3BC; border-radius: 16px; padding: 18px 20px; margin-top: 12px; }
.limits .t { display: flex; align-items: center; gap: 8px; font-weight: 650; color: #7A4B00; margin-bottom: 8px; }
.limits ul { margin: 0; padding-left: 20px; color: #5C4A26; font-size: 13.5px; line-height: 1.65; }
.foot { margin-top: 34px; padding-top: 20px; border-top: 1px solid var(--line); font-size: 12.5px;
  color: var(--muted); line-height: 1.7; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px; }
.foot a { color: var(--primary); text-decoration: none; }
.foot .ms { font-size: 16px; margin-right: 4px; }

@media (max-width: 640px) {
  .hero { padding: 26px 22px 22px; border-radius: 18px; }
  .stats { grid-template-columns: repeat(2, 1fr); }
  .steps, .facts { grid-template-columns: 1fr; }
  .result .grade { font-size: 50px; }
  [class*="st-key-card"] { padding: 18px 16px 6px; }
}
</style>
""", unsafe_allow_html=True)


def icon(name):
    return f'<span class="ms">{name}</span>'


def section(icon_name, title, subtitle):
    st.markdown(f'<div class="section">{icon(icon_name)}<div><div class="h">{title}</div>'
                f'<div class="s">{subtitle}</div></div></div>', unsafe_allow_html=True)


def card_title(icon_name, title):
    st.markdown(f'<div class="card-title">{icon(icon_name)}{title}</div>', unsafe_allow_html=True)


# ---------- Hero ----------
st.markdown(f"""
<div class="hero">
<div class="title">Student Grade Predictor</div>
<p class="lead">Estimate a student's final Portuguese grade on the 0&ndash;20 scale from their study habits,
school history and family background. The prediction comes from a machine-learning model trained on
real records of 649 secondary-school students.</p>
</div>
<div class="stats">
<div class="stat">{icon("model_training")}<div class="value">SVR</div><div class="label">Support Vector Regression, best of 4 models</div></div>
<div class="stat">{icon("straighten")}<div class="value">&plusmn;2.1 pts</div><div class="label">Average error on unseen students (MAE)</div></div>
<div class="stat">{icon("monitoring")}<div class="value">2.87</div><div class="label">Root mean squared error on the test set</div></div>
<div class="stat">{icon("groups")}<div class="value">649</div><div class="label">Students in the UCI dataset</div></div>
</div>
""", unsafe_allow_html=True)

# ---------- Examples ----------
section("bolt", "Start with an example", "Fill the form with a ready-made student profile, or enter your own values below.")
e1, e2, e3 = st.columns(3)
e1.button("Strong student", icon=":material/trending_up:", on_click=load_example,
          args=("strong",), width="stretch")
e2.button("At-risk student", icon=":material/trending_down:", on_click=load_example,
          args=("at_risk",), width="stretch")
e3.button("Reset to typical", icon=":material/restart_alt:", on_click=load_example,
          width="stretch")

# ---------- Inputs ----------
section("edit_note", "Student details", "The most influential factors are shown first.")

with st.container(key="card_study"):
    card_title("menu_book", "Study habits and school history")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Past class failures", list(FAILURES), key="failures",
                     format_func=FAILURES.get,
                     help="The strongest factor in our analysis.")
        st.selectbox("Weekly study time", list(STUDYTIME), key="studytime",
                     format_func=STUDYTIME.get)
        st.segmented_control("Plans to go to university", YES_NO, key="higher",
                             format_func=yes_no)
    with c2:
        st.slider("School absences", 0, 32, key="absences", help="Number of missed school days.")
        st.slider("Workday alcohol consumption", 1, 5, key="Dalc",
                  help="1 = very low, 5 = very high")
        st.segmented_control("School", ["GP", "MS"], key="school",
                             format_func={"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}.get)

with st.container(key="card_family"):
    card_title("family_restroom", "Family background")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Mother's education", list(EDUCATION), key="Medu", format_func=EDUCATION.get)
    with c2:
        st.selectbox("Father's education", list(EDUCATION), key="Fedu", format_func=EDUCATION.get)

with st.expander("More details (optional, typical values are pre-filled)", icon=":material/tune:"):
    c1, c2 = st.columns(2)
    with c1:
        st.slider("Age", 15, 22, key="age")
        st.segmented_control("Sex", ["F", "M"], key="sex",
                             format_func={"F": "Female", "M": "Male"}.get)
        st.segmented_control("Home address", ["U", "R"], key="address",
                             format_func={"U": "Urban", "R": "Rural"}.get)
        st.segmented_control("Family size", ["LE3", "GT3"], key="famsize",
                             format_func={"LE3": "3 or fewer", "GT3": "More than 3"}.get)
        st.segmented_control("Parents' status", ["T", "A"], key="Pstatus",
                             format_func={"T": "Living together", "A": "Apart"}.get)
        st.selectbox("Mother's job", list(JOBS), key="Mjob", format_func=JOBS.get)
        st.selectbox("Father's job", list(JOBS), key="Fjob", format_func=JOBS.get)
        st.selectbox("Reason for choosing the school", ["course", "home", "reputation", "other"],
                     key="reason", format_func={"course": "Course preference", "home": "Close to home",
                                                "reputation": "School reputation", "other": "Other"}.get)
        st.selectbox("Guardian", ["mother", "father", "other"], key="guardian",
                     format_func=str.capitalize)
        st.selectbox("Travel time to school", list(TRAVELTIME), key="traveltime",
                     format_func=TRAVELTIME.get)
    with c2:
        st.segmented_control("Extra educational support", YES_NO, key="schoolsup", format_func=yes_no)
        st.segmented_control("Family educational support", YES_NO, key="famsup", format_func=yes_no)
        st.segmented_control("Extra paid classes", YES_NO, key="paid", format_func=yes_no)
        st.segmented_control("Extra-curricular activities", YES_NO, key="activities", format_func=yes_no)
        st.segmented_control("Attended nursery school", YES_NO, key="nursery", format_func=yes_no)
        st.segmented_control("Internet access at home", YES_NO, key="internet", format_func=yes_no)
        st.segmented_control("In a romantic relationship", YES_NO, key="romantic", format_func=yes_no)
        st.slider("Quality of family relationships", 1, 5, key="famrel", help="1 = very bad, 5 = excellent")
        st.slider("Free time after school", 1, 5, key="freetime", help="1 = very low, 5 = very high")
        st.slider("Going out with friends", 1, 5, key="goout", help="1 = very low, 5 = very high")
        st.slider("Weekend alcohol consumption", 1, 5, key="Walc", help="1 = very low, 5 = very high")
        st.slider("Current health status", 1, 5, key="health", help="1 = very bad, 5 = very good")

st.write("")
predict = st.button("Predict final grade", key="predict", type="primary",
                    icon=":material/insights:", width="stretch")

# ---------- Result ----------
if predict:
    # A segmented control can be cleared by clicking the selected option again
    values = {key: st.session_state[key] if st.session_state[key] is not None else DEFAULTS[key]
              for key in DEFAULTS}
    grade = min(max(float(model.predict(pd.DataFrame([values]))[0]), 0.0), 20.0)
    low, high = max(grade - MAE, 0.0), min(grade + MAE, 20.0)
    band, tone = grade_band(grade)
    tone_icon = {"good": "check_circle", "neutral": "info", "danger": "warning"}[tone]
    diff = grade - CLASS_AVERAGE
    pct = lambda v: f"{v / 20 * 100:.2f}%"  # noqa: E731
    st.markdown(f"""
<div class="result">
<div class="top">{icon("insights")}Predicted final grade</div>
<div class="main"><span class="grade">{grade:.1f}</span><span class="of">/ 20</span>
<span class="chip {tone}">{icon(tone_icon)}{band}</span></div>
<div class="scale">
<div class="range" style="left:{pct(low)};width:{pct(high - low)}"></div>
<div class="avg" style="left:{pct(CLASS_AVERAGE)}" title="Class average"></div>
<div class="marker" style="left:{pct(grade)}"></div>
</div>
<div class="scale-labels"><span style="left:0;transform:none">0</span><span style="left:50%">10 &middot; pass mark</span>
<span style="left:100%;transform:translateX(-100%)">20</span></div>
<div class="facts">
<div class="fact"><div class="k">{icon("swap_horiz")}Likely range</div><div class="v">{low:.0f} &ndash; {high:.0f}</div></div>
<div class="fact"><div class="k">{icon("groups")}Class average</div><div class="v">{CLASS_AVERAGE} ({diff:+.1f})</div></div>
<div class="fact"><div class="k">{icon("flag")}Pass mark</div><div class="v">10 / 20</div></div>
</div>
<div class="note">{icon("info")}<div>The model is usually within about {MAE} points of the real grade, so the real result
will most likely fall in the shaded range. The vertical line on the scale marks the class average.</div></div>
</div>
""", unsafe_allow_html=True)

# ---------- How it works ----------
section("lightbulb", "How it works", "A short look at what happens when you press Predict.")
st.markdown(f"""
<div class="steps">
<div class="step"><div class="num">{icon("edit_note")}</div><div class="t">1. You describe a student</div>
<div class="d">30 characteristics: study habits, past failures, absences, family and school background.</div></div>
<div class="step"><div class="num">{icon("hub")}</div><div class="t">2. The model compares</div>
<div class="d">A pre-trained Support Vector Regression model relates the profile to patterns learned from 519 training students.</div></div>
<div class="step"><div class="num">{icon("analytics")}</div><div class="t">3. You get an estimate</div>
<div class="d">A predicted final grade with its likely range, compared with the class average and the pass mark.</div></div>
</div>
<div class="foot">
<div>{icon("database")}Data: P. Cortez and A. Silva, <a href="https://archive.ics.uci.edu/dataset/320/student+performance" target="_blank">UCI Student Performance dataset</a></div>
<div>{icon("groups")}Team 74: Aruzhan Altynbekova, Zhassulan Abdilkakov, Arsen Shakirov</div>
</div>
""", unsafe_allow_html=True)
