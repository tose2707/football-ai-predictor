import difflib
import hmac
import math
import requests
import pandas as pd
import numpy as np
import streamlit as st
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV

# รองรับทั้ง scikit-learn เวอร์ชันใหม่ (>=1.6) และเวอร์ชันเก่า
try:
    from sklearn.frozen import FrozenEstimator
    def make_calibrator(model, method="sigmoid"):
        return CalibratedClassifierCV(FrozenEstimator(model), method=method)
except ImportError:
    def make_calibrator(model, method="sigmoid"):
        return CalibratedClassifierCV(model, method=method, cv="prefit")

# ==========================================
# 1. ตั้งค่าหน้าเว็บ & CSS ธีม Dark Mode
# ==========================================
st.set_page_config(page_title="AI Football Predictor & Value Bet", page_icon="⚽", layout="wide")

st.markdown("""
<style>
div[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-left: 4px solid #10B981;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: #10B981;
    transform: translateY(-2px);
}
div[data-testid="stMetricLabel"] { color: #94A3B8; font-size: 0.95rem; font-weight: 600; }
div[data-testid="stMetricValue"] { color: #F8FAFC; font-size: 1.8rem; font-weight: 700; }

div[data-baseweb="tab-list"] {
    gap: 8px; background-color: #1E293B; padding: 6px;
    border-radius: 12px; border: 1px solid #334155;
}
button[data-baseweb="tab"] {
    background-color: transparent; border-radius: 8px; padding: 8px 16px;
    color: #94A3B8; font-weight: 600; transition: all 0.2s ease;
}
button[data-baseweb="tab"]:hover { color: #F8FAFC; background-color: rgba(255, 255, 255, 0.05); }
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: rgba(16, 185, 129, 0.18); color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.4);
}
div[data-baseweb="tab-highlight"] { display: none; }

div.stButton > button, div.stFormSubmitButton > button {
    border-radius: 10px; font-weight: 600; padding: 0.5rem 1.2rem; transition: all 0.2s ease;
}
div.stButton > button[kind="secondary"], div.stFormSubmitButton > button[kind="secondary"] {
    background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155;
}
div.stButton > button[kind="secondary"]:hover, div.stFormSubmitButton > button[kind="secondary"]:hover {
    border-color: #10B981; color: #10B981; transform: translateY(-1px);
}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, #10B981 0%, #059669 100%);
    color: #FFFFFF; border: none; box-shadow: 0 4px 14px rgba(16, 185, 129, 0.35);
}
div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.55); transform: translateY(-2px);
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. ระบบล็อกรหัสผ่าน (ทำงานเฉพาะเมื่อตั้งค่า APP_PASSWORD ใน Secrets)
# ==========================================
def get_secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default

APP_PASSWORD = get_secret("APP_PASSWORD", "")

def check_password():
    if not APP_PASSWORD:
        return True
    if st.session_state.get("password_correct", False):
        return True

    st.title("🔒 กรุณาเข้าสู่ระบบ")
    with st.form("login_form"):
        password = st.text_input("รหัสผ่าน (Password)", type="password")
        submitted = st.form_submit_button("เข้าสู่ระบบ", type="primary")
    if submitted:
        if hmac.compare_digest(password, APP_PASSWORD):
            st.session_state["password_correct"] = True
            st.rerun()
        else:
            st.error("❌ รหัสผ่านไม่ถูกต้อง")
    return False

if not check_password():
    st.stop()

# เตรียมพื้นที่เก็บพอร์ตคืนนี้
if "portfolio_slip" not in st.session_state:
    st.session_state["portfolio_slip"] = []

# ==========================================
# 3. ตั้งค่าลีก & ราคาต่อรองเอเชีย & เส้นสูง/ต่ำ & จับคู่ชื่อทีม
# ==========================================
LEAGUES = {
    "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League (อังกฤษ)": {"csv": "E0",  "odds_sport": "soccer_epl"},
    "🇪🇸 La Liga (สเปน)":           {"csv": "SP1", "odds_sport": "soccer_spain_la_liga"},
    "🇩🇪 Bundesliga (เยอรมนี)":      {"csv": "D1",  "odds_sport": "soccer_germany_bundesliga"},
    "🇮🇹 Serie A (อิตาลี)":          {"csv": "I1",  "odds_sport": "soccer_italy_serie_a"},
}

AH_LINES = {
    "เสมอ (0)": 0.0,
    "ปป. (0.25)": 0.25,
    "ครึ่งลูก (0.5)": 0.5,
    "ครึ่งควบลูก (0.75)": 0.75,
    "หนึ่งลูก (1.0)": 1.0,
    "ลูกควบลูกครึ่ง (1.25)": 1.25,
    "ลูกครึ่ง (1.5)": 1.5,
    "ลูกครึ่งควบสอง (1.75)": 1.75,
    "สองลูก (2.0)": 2.0,
    "สองลูกควบสองลูกครึ่ง (2.25)": 2.25,
    "สองลูกครึ่ง (2.5)": 2.5,
}

OU_LINES = {
    "1.5 (ลูกครึ่ง)": 1.5,
    "1.75 (ลูกครึ่งควบสอง)": 1.75,
    "2.0 (สองลูก)": 2.0,
    "2.25 (สองลูกควบสองลูกครึ่ง)": 2.25,
    "2.5 (สองลูกครึ่ง)": 2.5,
    "2.75 (สองลูกครึ่งควบสาม)": 2.75,
    "3.0 (สามลูก)": 3.0,
    "3.25 (สามลูกควบสามลูกครึ่ง)": 3.25,
    "3.5 (สามลูกครึ่ง)": 3.5,
    "3.75 (สามลูกครึ่งควบสี่)": 3.75,
    "4.0 (สี่ลูก)": 4.0,
    "4.25 (สี่ลูกควบสี่ลูกครึ่ง)": 4.25,
    "4.5 (สี่ลูกครึ่ง)": 4.5,
}

SPECIAL_TEAM_MAP = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Wolverhampton Wanderers": "Wolves", "Nottingham Forest": "Nott'm Forest",
    "Atletico Madrid": "Ath Madrid", "Athletic Bilbao": "Ath Bilbao",
    "Real Betis": "Betis", "Real Sociedad": "Sociedad", "Celta Vigo": "Celta",
    "Borussia Dortmund": "Dortmund", "Borussia Monchengladbach": "M'gladbach",
    "Bayer Leverkusen": "Leverkusen", "Eintracht Frankfurt": "Ein Frankfurt",
    "AC Milan": "Milan", "Inter Milan": "Inter", "AS Roma": "Roma", "Hellas Verona": "Verona",
}

def match_team_name(api_name, valid_csv_teams):
    if api_name in SPECIAL_TEAM_MAP and SPECIAL_TEAM_MAP[api_name] in valid_csv_teams:
        return SPECIAL_TEAM_MAP[api_name]
    if api_name in valid_csv_teams:
        return api_name
    matches = difflib.get_close_matches(api_name, valid_csv_teams, n=1, cutoff=0.5)
    return matches[0] if matches else api_name

def find_closest_ah_line_label(abs_point):
    best_label = "ครึ่งลูก (0.5)"
    best_diff = 999.0
    for lbl, val in AH_LINES.items():
        d = abs(abs_point - val)
        if d < best_diff:
            best_diff = d
            best_label = lbl
    return best_label

def decimal_to_hk(dec_odd):
    return round(max(dec_odd - 1.0, 0.05), 2)

def fetch_single_match_odds(api_key, sport_key, home_csv, away_csv, valid_teams):
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
    params = {
        "apiKey": api_key,
        "regions": "uk,eu",
        "markets": "h2h,spreads",
        "oddsFormat": "decimal",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    matches = resp.json()
    remaining = resp.headers.get("x-requests-remaining", "N/A")

    target_match = None
    for m in matches:
        h_mapped = match_team_name(m.get("home_team", ""), valid_teams)
        a_mapped = match_team_name(
