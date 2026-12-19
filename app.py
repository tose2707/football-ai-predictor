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
        a_mapped = match_team_name(m.get("away_team", ""), valid_teams)
        if h_mapped == home_csv and a_mapped == away_csv:
            target_match = m
            break

    if not target_match:
        return None, remaining

    h_raw = target_match.get("home_team", "")
    a_raw = target_match.get("away_team", "")
    best_h = best_d = best_a = 0.0

    spread_candidates = {}
    for bk in target_match.get("bookmakers", []):
        for mkt in bk.get("markets", []):
            mkey = mkt.get("key")
            if mkey == "h2h":
                for out in mkt.get("outcomes", []):
                    name = out.get("name")
                    price = float(out.get("price", 0.0))
                    if name == h_raw:
                        best_h = max(best_h, price)
                    elif name == a_raw:
                        best_a = max(best_a, price)
                    elif name == "Draw":
                        best_d = max(best_d, price)
            elif mkey == "spreads":
                h_out = a_out = None
                for out in mkt.get("outcomes", []):
                    if out.get("name") == h_raw:
                        h_out = out
                    elif out.get("name") == a_raw:
                        a_out = out
                if h_out and a_out and h_out.get("point") is not None and a_out.get("point") is not None:
                    h_pt = float(h_out["point"])
                    a_pt = float(a_out["point"])
                    h_pr = float(h_out["price"])
                    a_pr = float(a_out["price"])
                    mag = round(abs(h_pt), 2)
                    closeness = abs(h_pr - 1.90) + abs(a_pr - 1.90)
                    prev = spread_candidates.get(mag)
                    if not prev or closeness < prev["closeness"]:
                        spread_candidates[mag] = {
                            "closeness": closeness,
                            "h_pt": h_pt,
                            "a_pt": a_pt,
                            "h_dec": h_pr,
                            "a_dec": a_pr,
                        }

    chosen_spread = None
    if spread_candidates:
        best_mag = min(spread_candidates.keys(), key=lambda k: spread_candidates[k]["closeness"])
        chosen_spread = spread_candidates[best_mag]

    return {
        "commence_time": target_match.get("commence_time", ""),
        "best_h": best_h,
        "best_d": best_d,
        "best_a": best_a,
        "spread": chosen_spread,
    }, remaining

# ==========================================
# 4. โหลดข้อมูล + เทรนโมเดล & ฟังก์ชันคำนวณ
# ==========================================
@st.cache_resource(show_spinner="กำลังโหลดสถิติย้อนหลังและเทรนโมเดล XGBoost...")
def load_and_train(csv_code):
    urls = [
        f"https://www.football-data.co.uk/mmz4281/2425/{csv_code}.csv",
        f"https://www.football-data.co.uk/mmz4281/2526/{csv_code}.csv",
        f"https://www.football-data.co.uk/mmz4281/2627/{csv_code}.csv",
    ]
    dfs = []
    for u in urls:
        try:
            dfs.append(pd.read_csv(u))
        except Exception:
            pass

    df = pd.concat(dfs, ignore_index=True)
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HST", "AST"]
    df = df[cols].dropna()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values("Date").reset_index(drop=True)

    state = {
        "elo": {}, "last_date": {},
        "home_gf": {}, "home_ga": {}, "home_sot": {},
        "away_gf": {}, "away_ga": {}, "away_sot": {},
        "h2h": {}, "elo_history": {}, "form_history": {},
        "league_avg_h": float(df["FTHG"].mean()),
        "league_avg_a": float(df["FTAG"].mean()),
    }
    features = {k: [] for k in [
        "home_elo", "away_elo", "home_rest", "away_rest",
        "home_venue_gf_5", "home_venue_ga_5", "away_venue_gf_5", "away_venue_ga_5",
        "home_venue_sot_5", "away_venue_sot_5", "h2h_home_rate"
    ]}

    K_FACTOR, HOME_ADV, MAX_REST = 30, 65, 14

    for _, row in df.iterrows():
        h, a, curr_date = row["HomeTeam"], row["AwayTeam"], row["Date"]
        h_elo, a_elo = state["elo"].get(h, 1500.0), state["elo"].get(a, 1500.0)
        h_rest = min((curr_date - state["last_date"][h]).days, MAX_REST) if h in state["last_date"] else 7
        a_rest = min((curr_date - state["last_date"][a]).days, MAX_REST) if a in state["last_date"] else 7

        features["home_elo"].append(h_elo)
        features["away_elo"].append(a_elo)
        features["home_rest"].append(h_rest)
        features["away_rest"].append(a_rest)
        features["home_venue_gf_5"].append(np.mean(state["home_gf"].get(h, [1.5])[-5:]))
        features["home_venue_ga_5"].append(np.mean(state["home_ga"].get(h, [1.2])[-5:]))
        features["home_venue_sot_5"].append(np.mean(state["home_sot"].get(h, [5.0])[-5:]))
        features["away_venue_gf_5"].append(np.mean(state["away_gf"].get(a, [1.1])[-5:]))
        features["away_venue_ga_5"].append(np.mean(state["away_ga"].get(a, [1.5])[-5:]))
        features["away_venue_sot_5"].append(np.mean(state["away_sot"].get(a, [4.0])[-5:]))

        h2h_scores = state["h2h"].get((h, a), [])
        features["h2h_home_rate"].append(np.mean(h2h_scores[-5:]) if h2h_scores else 0.5)

        exp_h = 1 / (1 + 10 ** ((a_elo - (h_elo + HOME_ADV)) / 400))
        actual_h = 1.0 if row["FTR"] == "H" else (0.5 if row["FTR"] == "D" else 0.0)

        state["elo"][h] = h_elo + K_FACTOR * (actual_h - exp_h)
        state["elo"][a] = a_elo + K_FACTOR * ((1 - actual_h) - (1 - exp_h))
        state["last_date"][h] = curr_date
        state["last_date"][a] = curr_date

        state["elo_history"].setdefault(h, []).append({"Date": curr_date, "Elo": state["elo"][h]})
        state["elo_history"].setdefault(a, []).append({"Date": curr_date, "Elo": state["elo"][a]})

        res_h = "W" if row["FTR"] == "H" else ("D" if row["FTR"] == "D" else "L")
        res_a = "W" if row["FTR"] == "A" else ("D" if row["FTR"] == "D" else "L")
        state["form_history"].setdefault(h, []).append(res_h)
        state["form_history"].setdefault(a, []).append(res_a)

        state["home_gf"].setdefault(h, []).append(row["FTHG"])
        state["home_ga"].setdefault(h, []).append(row["FTAG"])
        state["home_sot"].setdefault(h, []).append(row["HST"])
        state["away_gf"].setdefault(a, []).append(row["FTAG"])
        state["away_ga"].setdefault(a, []).append(row["FTHG"])
        state["away_sot"].setdefault(a, []).append(row["AST"])
        state["h2h"].setdefault((h, a), []).append(actual_h)
        state["h2h"].setdefault((a, h), []).append(1.0 - actual_h)

    for col, vals in features.items():
        df[col] = vals

    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    df["rest_diff"] = df["home_rest"] - df["away_rest"]
    df["venue_sot_diff"] = df["home_venue_sot_5"] - df["away_venue_sot_5"]

    df_model = df.iloc[100:].reset_index(drop=True)
    feature_cols = [
        "home_elo", "away_elo", "elo_diff", "home_rest", "away_rest", "rest_diff",
        "home_venue_gf_5", "home_venue_ga_5", "away_venue_gf_5", "away_venue_ga_5",
        "home_venue_sot_5", "away_venue_sot_5", "venue_sot_diff", "h2h_home_rate"
    ]

    X = df_model[feature_cols]
    y = LabelEncoder().fit_transform(df_model["FTR"])  # 0='A', 1='D', 2='H'

    split_pt = int(len(X) * 0.8)
    base_model = XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss",
        n_estimators=150, learning_rate=0.03, max_depth=3,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=2.0, random_state=42
    )
    base_model.fit(X.iloc[:split_pt], y[:split_pt])

    cal_model = make_calibrator(base_model, method="sigmoid")
    cal_model.fit(X.iloc[split_pt:], y[split_pt:])

    teams = sorted(list(state["elo"].keys()))
    last_updated = df["Date"].max().strftime("%Y-%m-%d")
    return cal_model, feature_cols, state, teams, last_updated

def predict_match(model, feature_cols, state, home, away, h_rest=7, a_rest=7):
    h_elo, a_elo = state["elo"].get(home, 1500.0), state["elo"].get(away, 1500.0)
    h_sot = np.mean(state["home_sot"].get(home, [5.0])[-5:])
    a_sot = np.mean(state["away_sot"].get(away, [4.0])[-5:])
    h2h_scores = state["h2h"].get((home, away), [])

    row = pd.DataFrame([{
        "home_elo": h_elo, "away_elo": a_elo, "elo_diff": h_elo - a_elo,
        "home_rest": h_rest, "away_rest": a_rest, "rest_diff": h_rest - a_rest,
        "home_venue_gf_5": np.mean(state["home_gf"].get(home, [1.5])[-5:]),
        "home_venue_ga_5": np.mean(state["home_ga"].get(home, [1.2])[-5:]),
        "away_venue_gf_5": np.mean(state["away_gf"].get(away, [1.1])[-5:]),
        "away_venue_ga_5": np.mean(state["away_ga"].get(away, [1.5])[-5:]),
        "home_venue_sot_5": h_sot, "away_venue_sot_5": a_sot,
        "venue_sot_diff": h_sot - a_sot,
        "h2h_home_rate": np.mean(h2h_scores[-5:]) if h2h_scores else 0.5
    }])[feature_cols]

    prob_a, prob_d, prob_h = model.predict_proba(row)[0]
    return prob_h, prob_d, prob_a, h_elo, a_elo

def poisson_pmf(k, lam):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def predict_score_poisson(state, home, away):
    avg_h = state.get("league_avg_h", 1.5)
    avg_a = state.get("league_avg_a", 1.2)

    h_gf = np.mean(state["home_gf"].get(home, [avg_h])[-8:])
    h_ga = np.mean(state["home_ga"].get(home, [avg_a])[-8:])
    a_gf = np.mean(state["away_gf"].get(away, [avg_a])[-8:])
    a_ga = np.mean(state["away_ga"].get(away, [avg_h])[-8:])

    exp_h = max((h_gf / avg_h) * (a_ga / avg_h) * avg_h, 0.15)
    exp_a = max((a_gf / avg_a) * (h_ga / avg_a) * avg_a, 0.15)

    matrix = {}
    total_p = 0.0
    for i in range(9):
        pi = poisson_pmf(i, exp_h)
        for j in range(9):
            p = pi * poisson_pmf(j, exp_a)
            matrix[(i, j)] = p
            total_p += p

    for k in matrix:
        matrix[k] /= total_p

    scores = sorted([(f"{i} - {j}", p) for (i, j), p in matrix.items()], key=lambda x: x[1], reverse=True)
    prob_over_25 = sum(p for (i, j), p in matrix.items() if i + j >= 3)
    prob_btts = sum(p for (i, j), p in matrix.items() if i >= 1 and j >= 1)
    return exp_h, exp_a, scores[:3], prob_over_25, prob_btts, matrix

def calc_side_ev(p_full_win, p_half_win, p_half_loss, p_full_loss, odd_val, use_my_hk):
    if use_my_hk:
        if odd_val >= 0:
            profit_full = odd_val
            loss_full = 1.0
        else:
            k = abs(odd_val)
            profit_full = 1.0
            loss_full = k
    else:
        profit_full = max(odd_val - 1.0, 0.0)
        loss_full = 1.0
    return (p_full_win * profit_full) + (p_half_win * 0.5 * profit_full) - (p_half_loss * 0.5 * loss_full) - (p_full_loss * loss_full)

def analyze_asian_handicap(matrix, fav_is_home, line, fav_in, dog_in, is_my_hk):
    wf = wh = push = lh = lf = 0.0
    for (i, j), p in matrix.items():
        diff = (i - j) if fav_is_home else (j - i)
        margin = round(diff - line, 2)
        if margin >= 0.5:
            wf += p
        elif margin == 0.25:
            wh += p
        elif margin == 0.0:
            push += p
        elif margin == -0.25:
            lh += p
        else:
            lf += p

    ev_fav = calc_side_ev(wf, wh, lh, lf, fav_in, is_my_hk)
    ev_dog = calc_side_ev(lf, lh, wh, wf, dog_in, is_my_hk)

    fav_win_eq = wf + 0.5 * wh
    dog_win_eq = lf + 0.5 * lh
    fair_fav_net = (dog_win_eq / fav_win_eq) if fav_win_eq > 0 else 99.0
    fair_dog_net = (fav_win_eq / dog_win_eq) if dog_win_eq > 0 else 99.0

    return {
        "wf": wf, "wh": wh, "push": push, "lh": lh, "lf": lf,
        "ev_fav": ev_fav, "ev_dog": ev_dog,
        "fair_fav_net": fair_fav_net, "fair_dog_net": fair_dog_net,
    }

def analyze_over_under(matrix, line, over_in, under_in, is_my_hk):
    wf = wh = push = lh = lf = 0.0
    for (i, j), p in matrix.items():
        margin = round((i + j) - line, 2)
        if margin >= 0.5:
            wf += p
        elif margin == 0.25:
            wh += p
        elif margin == 0.0:
            push += p
        elif margin == -0.25:
            lh += p
        else:
            lf += p

    ev_over = calc_side_ev(wf, wh, lh, lf, over_in, is_my_hk)
    ev_under = calc_side_ev(lf, lh, wh, wf, under_in, is_my_hk)

    over_eq = wf + 0.5 * wh
    under_eq = lf + 0.5 * lh
    fair_over_net = (under_eq / over_eq) if over_eq > 0 else 99.0
    fair_under_net = (over_eq / under_eq) if under_eq > 0 else 99.0

    return {
        "wf": wf, "wh": wh, "push": push, "lh": lh, "lf": lf,
        "ev_over": ev_over, "ev_under": ev_under,
        "fair_over_net": fair_over_net, "fair_under_net": fair_under_net,
    }

def generate_investment_summary(
    home_team, away_team, fav_name, dog_name, fav_is_home,
    ah_line, line_label, fav_in, dog_in, is_my_hk,
    ah_res, prob_h, prob_d, prob_a,
    exp_h, exp_a, top_scores, ou_line, ou_res, prob_btts, ev_threshold
):
    ev_fav = ah_res["ev_fav"]
    ev_dog = ah_res["ev_dog"]
    best_ah_ev = max(ev_fav, ev_dog)

    if best_ah_ev >= ev_threshold:
        if ev_fav >= ev_dog:
            action = f"✅ **แนะนำลงเงิน: ฝั่งต่อ {fav_name} ({line_label})** @ {fav_in:+.2f}"
            reason_ah = f"มีค่าคาดหวัง (EV) **+{ev_fav*100:.1f}%** โอกาสได้เต็ม/ได้ครึ่งรวม **{(ah_res['wf']+ah_res['wh'])*100:.1f}%** คุ้มกว่าค่าน้ำที่ตลาดเปิด"
        else:
            action = f"✅ **แนะนำลงเงิน: ฝั่งรอง {dog_name} (+{ah_line:g})** @ {dog_in:+.2f}"
            reason_ah = f"มีค่าคาดหวัง (EV) **+{ev_dog*100:.1f}%** โอกาสไม่แพ้ขาด/กินเต็ม-กินครึ่งรวม **{(ah_res['lf']+ah_res['lh'])*100:.1f}%** ราคามีความคุ้มค่าสูง"
    else:
        action = "⏸️ **แนะนำ: ผ่าน / รอดูราคา (No Value Bet)**"
        reason_ah = f"ยังไม่มีฝั่งไหนที่ EV ผ่านเกณฑ์ขั้นต่ำ **+{ev_threshold*100:.0f}%** (ฝั่งต่อ EV {ev_fav*100:+.1f}% | ฝั่งรอง EV {ev_dog*100:+.1f}%) การฝืนเล่นระยะยาวเสียเปรียบเจ้ามือ"

    xg_total = exp_h + exp_a
    p_o = ou_res["wf"] + 0.5 * ou_res["wh"]
    p_u = ou_res["lf"] + 0.5 * ou_res["lh"]
    if p_o >= 0.55:
        goal_view = f"เส้น **{ou_line:g} ลูก** เอียงไปทาง **สูง ({p_o*100:.1f}%**, xG รวม {xg_total:.2f} ลูก)"
    elif p_u >= 0.55:
        goal_view = f"เส้น **{ou_line:g} ลูก** เอียงไปทาง **ต่ำ ({p_u*100:.1f}%**, xG รวม {xg_total:.2f} ลูก)"
    else:
        goal_view = f"เส้น **{ou_line:g} ลูก** โอกาสสูสี (สูง {p_o*100:.1f}% / ต่ำ {p_u*100:.1f}%, xG รวม {xg_total:.2f} ลูก)"

    warnings = []
    if is_my_hk and ((fav_is_home and fav_in < 0) or (not fav_is_home and dog_in < 0)):
        warnings.append("มีราคาน้ำแดงมาเลย์ (เสียไม่เต็ม 1 หน่วยเวลาแพ้ แต่ได้เต็ม 1 หน่วยเวลาชนะ)")
    if ah_line >= 1.5 and ah_res["wf"] < 0.30:
        warnings.append(f"ราคาต่อ {line_label} ค่อนข้างสูง แต่โอกาสยิงขาดกินเต็มมีเพียง {ah_res['wf']*100:.1f}% ต้องลุ้นเหนื่อย")
    if abs(prob_h - prob_a) < 0.08:
        warnings.append("ความน่าจะเป็นของสองทีมค่อนข้างสูสี เกมพลิกง่าย ควรแบ่งเงินเล่นพอประมาณ")
    if not warnings:
        warnings.append("เป็นข้อมูลจากสถิติบอลลีกเท่านั้น ควรเช็กตัวจริงเจ็บ/แบนและสภาพอากาศก่อนเตะอีกครั้ง")

    return action, reason_ah, goal_view, warnings, top_scores[0][0]

def generate_quant_guru_brief(
    home_team, away_team, fav_name, dog_name, fav_is_home,
    ah_line, line_label, fav_in, dog_in, is_my_hk,
    ah_res, prob_h, prob_d, prob_a, h_elo, a_elo,
    odd_h, odd_d, odd_a,
    ou_line, ou_line_label, ou_over_in, ou_under_in, ou_is_hk, ou_res,
    exp_h, exp_a, top_scores, prob_btts, ev_threshold
):
    def net_b(odd_val, use_hk):
        if use_hk:
            return odd_val if odd_val >= 0 else (1.0 / abs(odd_val))
        return max(odd_val - 1.0, 0.01)

    def kelly_quarter(ev, b):
        if ev <= 0 or b <= 0:
            return 0.0
        full_k = ev / b
        return min(full_k * 0.25, 0.05)

    ev_h = (prob_h * odd_h) - 1.0
    ev_d = (prob_d * odd_d) - 1.0
    ev_a = (prob_a * odd_a) - 1.0

    candidates = [
        {"market": "1X2", "pick": f"{home_team} ชนะ (H)", "ev": ev_h, "b": odd_h - 1.0, "odd_txt": f"{odd_h:.2f}", "prob": prob_h},
        {"market": "1X2", "pick": "เสมอ (D)", "ev": ev_d, "b": odd_d - 1.0, "odd_txt": f"{odd_d:.2f}", "prob": prob_d},
        {"market": "1X2", "pick": f"{away_team} ชนะ (A)", "ev": ev_a, "b": odd_a - 1.0, "odd_txt": f"{odd_a:.2f}", "prob": prob_a},
        {"market": "Asian Handicap", "pick": f"ฝั่งต่อ {fav_name} ({line_label})", "ev": ah_res["ev_fav"], "b": net_b(fav_in, is_my_hk), "odd_txt": f"{fav_in:+.2f}" if is_my_hk else f"{fav_in:.2f}", "prob": ah_res["wf"] + 0.5 * ah_res["wh"]},
        {"market": "Asian Handicap", "pick": f"ฝั่งรอง {dog_name} (+{ah_line:g})", "ev": ah_res["ev_dog"], "b": net_b(dog_in, is_my_hk), "odd_txt": f"{dog_in:+.2f}" if is_my_hk else f"{dog_in:.2f}", "prob": ah_res["lf"] + 0.5 * ah_res["lh"]},
        {"market": f"สูง/ต่ำ {ou_line:g}", "pick": f"สูง {ou_line:g} ลูก (Over)", "ev": ou_res["ev_over"], "b": net_b(ou_over_in, ou_is_hk), "odd_txt": f"{ou_over_in:+.2f}" if ou_is_hk else f"{ou_over_in:.2f}", "prob": ou_res["wf"] + 0.5 * ou_res["wh"]},
        {"market": f"สูง/ต่ำ {ou_line:g}", "pick": f"ต่ำ {ou_line:g} ลูก (Under)", "ev": ou_res["ev_under"], "b": net_b(ou_under_in, ou_is_hk), "odd_txt": f"{ou_under_in:+.2f}" if ou_is_hk else f"{ou_under_in:.2f}", "prob": ou_res["lf"] + 0.5 * ou_res["lh"]},
    ]
    best = max(candidates, key=lambda x: x["ev"])
    stake_pct = kelly_quarter(best["ev"], best["b"]) * 100.0

    if best["ev"] >= ev_threshold:
        verdict = f"🎯 ฟันธงสาย Quant: **กด {best['pick']}** (ตลาด {best['market']} @ {best['odd_txt']})"
        edge_txt = (
            f"ตัวเลขไม่โกหกครับ หน้านี้มี **Edge (EV) +{best['ev']*100:.1f}%** "
            f"ซึ่งชนะเกณฑ์ขั้นต่ำ (+{ev_threshold*100:.0f}%) ที่เราตั้งไว้ "
            f"โอกาสทำเงินโดยประมาณอยู่ที่ **{best['prob']*100:.1f}%**"
        )
        sizing_txt = f"แนะนำจัดสรรทุนแบบ **Quarter-Kelly ที่ ~{stake_pct:.2f}% ของพอร์ต** (คุมความผันผวนระยะยาว)"
    else:
        verdict = "🛑 ฟันธงสาย Quant: **หมอบ / ข้ามคู่นี้ (No Bet)**"
        edge_txt = (
            f"ดีที่สุดที่หาได้ตอนนี้คือ **{best['pick']}** แต่ EV อยู่ที่ **{best['ev']*100:+.1f}%** "
            f"ซึ่งยังไม่ผ่านเกณฑ์ **+{ev_threshold*100:.0f}%** "
            f"สาย Quant จะไม่ฝืนเล่นคู่ที่เจ้ามือตั้งราคาได้เปรียบเราครับ"
        )
        sizing_txt = "สัดส่วนเงินลงทุน: **0% (เก็บกระสุนไว้รอคู่ที่ EV เป็นบวกชัดเจน)**"

    xg_tot = exp_h + exp_a
    fair_o_show = ou_res["fair_over_net"] if ou_is_hk else (ou_res["fair_over_net"] + 1.0)
    fair_u_show = ou_res["fair_under_net"] if ou_is_hk else (ou_res["fair_under_net"] + 1.0)
    totals_txt = (
        f"เส้น **{ou_line_label}** (xG รวม **{xg_tot:.2f}**) — "
        f"สูงกินเต็ม **{ou_res['wf']*100:.1f}%** / ต่ำกินเต็ม **{ou_res['lf']*100:.1f}%** | "
        f"Fair สูง/ต่ำ **{fair_o_show:.2f} / {fair_u_show:.2f}** | "
        f"EV สูง **{ou_res['ev_over']*100:+.1f}%** / EV ต่ำ **{ou_res['ev_under']*100:+.1f}%**"
    )

    elo_gap = h_elo - a_elo
    notes = [f"ค่าพลัง Elo เจ้าบ้านนำอยู่ **{elo_gap:+.0f}** จุด (สกอร์เต็ง 1: **{top_scores[0][0]}**, BTTS: **{prob_btts*100:.1f}%**)"]
    if abs(exp_h - exp_a) < ah_line - 0.5 and ah_line >= 1.0:
        notes.append(f"ราคาต่อ {line_label} ดูแพงกว่าผลต่าง xG ({exp_h - exp_a:+.2f} ลูก) ถ้าเจ้ามือกล้าต่อแรงผิดปกติ ให้เช็กข่าวตัวเจ็บ/โรเตชันก่อนเสมอ")
    if (is_my_hk and (fav_in < 0 or dog_in < 0)) or (ou_is_hk and (ou_over_in < 0 or ou_under_in < 0)):
        notes.append("มีค่าน้ำแดงมาเลย์ ระบบคำนวณแบบ 'เสียไม่เต็ม-ได้เต็ม' ให้แล้วเรียบร้อย")

    return verdict, edge_txt, sizing_txt, totals_txt, notes, best, stake_pct

# ==========================================
# 5. Sidebar & โหลดโมเดลตามลีก
# ==========================================
with st.sidebar:
    st.header("⚙️ ตั้งค่าระบบ")
    selected_league = st.selectbox("🏆 เลือกลีกฟุตบอล", list(LEAGUES.keys()))
    league_cfg = LEAGUES[selected_league]

    ev_threshold = st.slider("เกณฑ์ขั้นต่ำ Value Bet (EV %)", 0, 20, 5) / 100.0
    max_odds_filter = st.slider("จำกัดราคาสูงสุด (Max Odds)", 2.0, 25.0, 5.0, 0.5)

    st.divider()
    st.subheader("💼 คุมหน้าตักพอร์ต (Risk Manager)")
    bankroll = st.number_input("เงินทุนรวมในพอร์ต (บาท)", min_value=100, max_value=10000000, value=10000, step=500)
    daily_risk_cap_pct = st.slider("เพดานความเสี่ยงรวมต่อคืน (%)", 2.0, 30.0, 15.0, 1.0)

    st.divider()
    default_api_key = get_secret("ODDS_API_KEY", "")
    odds_api_key = st.text_input("The Odds API Key", value=default_api_key, type="password")

    if st.button("🔄 รีเฟรชข้อมูลและเทรนใหม่"):
        st.cache_resource.clear()
        st.rerun()

    if APP_PASSWORD:
        st.divider()
        if st.button("🚪 ออกจากระบบ"):
            st.session_state["password_correct"] = False
            st.rerun()

model, feat_cols, state, teams, last_updated = load_and_train(league_cfg["csv"])

st.title(f"⚽ {selected_league} — AI Predictor & Value Bet")
st.caption(f"โมเดล: Calibrated XGBoost + Poisson (1X2, Asian Handicap, Over/Under & Score) | อัปเดตสถิติล่าสุด: {last_updated}")

slip_count = len(st.session_state["portfolio_slip"])
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 ทำนายคู่เดียว & ราคาต่อรอง",
    "📅 สแกนโปรแกรมนัดถัดไป (API)",
    "📊 อันดับ Elo & กราฟฟอร์มทีม",
    f"💼 จัดการพอร์ตคืนนี้ ({slip_count})"
])

# ==========================================
# แท็บ 1: ทำนายคู่เดียว + ปุ่มดึงราคาเฉพาะคู่ที่เลือก
# ==========================================
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        home_team = st.selectbox("ทีมเหย้า (Home)", teams, index=0)
        h_rest = st.slider("จำนวนวันพักเจ้าบ้าน", 2, 14, 7)
    with c2:
        away_team = st.selectbox("ทีมเยือน (Away)", teams, index=1 if len(teams) > 1 else 0)
        a_rest = st.slider("จำนวนวันพักทีมเยือน", 2, 14, 7)

    if home_team != away_team:
        b_col1, b_col2 = st.columns([1.4, 2.6])
        with b_col1:
            fetch_clicked = st.button("📡 ดึงราคาคู่ที่เลือกจาก API", type="primary", use_container_width=True)
        with b_col2:
            if not odds_api_key:
                st.caption("กรอก The Odds API Key ที่แถบด้านซ้ายเพื่อดึงราคาอัตโนมัติ")
            else:
                st.caption(f"ดึงเฉพาะคู่ **{home_team} vs {away_team}** (ประหยัดโควตา API)")

        if fetch_clicked:
            if not odds_api_key:
                st.warning("กรุณากรอก The Odds API Key ที่แถบด้านซ้ายก่อนครับ")
            else:
                try:
                    with st.spinner(f"กำลังดึงราคา {home_team} vs {away_team}..."):
                        data_match, rem = fetch_single_match_odds(
                            odds_api_key, league_cfg["odds_sport"], home_team, away_team, teams
                        )
                    if not data_match:
                        st.info(f"ไม่พบราคาเปิดของคู่ **{home_team} vs {away_team}** ในโปรแกรมนัดถัดไปขณะนี้ (โควตาคงเหลือ: {rem})")
                    else:
                        if data_match["best_h"] > 1.0:
                            st.session_state["odd_h"] = float(data_match["best_h"])
                        if data_match["best_d"] > 1.0:
                            st.session_state["odd_d"] = float(data_match["best_d"])
                        if data_match["best_a"] > 1.0:
                            st.session_state["odd_a"] = float(data_match["best_a"])

                        sp = data_match.get("spread")
                        if sp:
                            h_pt = sp["h_pt"]
                            a_pt = sp["a_pt"]
                            if h_pt <= a_pt:
                                st.session_state["fav_side"] = f"🏠 {home_team} ต่อ"
                                mag = abs(h_pt)
                                fav_dec, dog_dec = sp["h_dec"], sp["a_dec"]
                            else:
                                st.session_state["fav_side"] = f"✈️ {away_team} ต่อ"
                                mag = abs(a_pt)
                                fav_dec, dog_dec = sp["a_dec"], sp["h_dec"]

                            st.session_state["line_label"] = find_closest_ah_line_label(mag)
                            fmt_curr = st.session_state.get("odd_fmt", "มาเลย์ / ฮ่องกง (เช่น 0.81 หรือ -0.99)")
                            if fmt_curr.startswith("มาเลย์"):
                                st.session_state["fav_in"] = float(decimal_to_hk(fav_dec))
                                st.session_state["dog_in"] = float(decimal_to_hk(dog_dec))
                            else:
                                st.session_state["fav_in"] = float(fav_dec)
                                st.session_state["dog_in"] = float(dog_dec)

                        st.success(
                            f"ดึงราคา **{home_team} vs {away_team}** สำเร็จ! "
                            f"1X2: {data_match['best_h']:.2f} / {data_match['best_d']:.2f} / {data_match['best_a']:.2f} "
                            f"(โควตา API คงเหลือ: {rem})"
                        )
                        st.rerun()
                except Exception as e:
                    st.error(f"ดึงราคาไม่สำเร็จ: {e}")

    st.subheader("💰 กรอกราคาต่อรองตลาด (Decimal Odds 1X2)")
    o1, o2, o3 = st.columns(3)
    odd_h = o1.number_input("เจ้าบ้านชนะ (H)", min_value=1.01, value=st.session_state.get("odd_h", 2.00), step=0.05, key="odd_h")
    odd_d = o2.number_input("เสมอ (D)", min_value=1.01, value=st.session_state.get("odd_d", 3.50), step=0.05, key="odd_d")
    odd_a = o3.number_input("ทีมเยือนชนะ (A)", min_value=1.01, value=st.session_state.get("odd_a", 3.80), step=0.05, key="odd_a")

    if home_team == away_team:
        st.warning("กรุณาเลือกทีมเหย้าและทีมเยือนให้ต่างกัน")
    else:
        prob_h, prob_d, prob_a, h_elo, a_elo = predict_match(model, feat_cols, state, home_team, away_team, h_rest, a_rest)
        exp_h, exp_a, top_scores, prob_over_25, prob_btts, score_matrix = predict_score_poisson(state, home_team, away_team)

        # --- ส่วนที่ 1: ผลแพ้-ชนะ 1X2 & Value Bet ---
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric(f"🏠 {home_team} ชนะ", f"{prob_h*100:.1f}%", f"Fair Odds: {1/prob_h:.2f} | Elo: {h_elo:.0f}")
        m2.metric("🤝 เสมอ", f"{prob_d*100:.1f}%", f"Fair Odds: {1/prob_d:.2f}")
        m3.metric(f"✈️ {away_team} ชนะ", f"{prob_a*100:.1f}%", f"Fair Odds: {1/prob_a:.2f} | Elo: {a_elo:.0f}")

        st.subheader("🔥 ผลวิเคราะห์ Value Bet (1X2)")
        ev_h, ev_d, ev_a = (prob_h * odd_h) - 1, (prob_d * odd_d) - 1, (prob_a * odd_a) - 1
        found = False
        for label, odd, ev in [(f"{home_team} ชนะ (H)", odd_h, ev_h), ("เสมอ (D)", odd_d, ev_d), (f"{away_team} ชนะ (A)", odd_a, ev_a)]:
            if ev >= ev_threshold and odd <= max_odds_filter:
                st.success(f"✅ **VALUE BET:** {label} @ {odd:.2f} | Expected Value (EV) = **+{ev*100:.1f}%**")
                found = True
        if not found:
            st.info(f"➖ ยังไม่พบหน้าที่มี EV เกินเกณฑ์ {ev_threshold*100:.0f}% (EV สูงสุดตอนนี้คือ {max(ev_h, ev_d, ev_a)*100:+.1f}%)")

        # --- ส่วนที่ 2: ราคาต่อรองเอเชียแบบไทย (Asian Handicap) ---
        st.divider()
        st.subheader("⚖️ วิเคราะห์ราคาต่อรองเอเชีย (Asian Handicap)")

        fav_options = [f"🏠 {home_team} ต่อ", f"✈️ {away_team} ต่อ"]
        default_fav = st.session_state.get("fav_side", fav_options[0])
        if default_fav not in fav_options:
            default_fav = fav_options[0]

        line_options = list(AH_LINES.keys())
        default_line = st.session_state.get("line_label", line_options[2])
        if default_line not in line_options:
            default_line = line_options[2]

        fmt_options = ["มาเลย์ / ฮ่องกง (เช่น 0.81 หรือ -0.99)", "รวมทุน (เช่น 1.90)"]
        default_fmt = st.session_state.get("odd_fmt", fmt_options[0])
        if default_fmt not in fmt_options:
            default_fmt = fmt_options[0]

        ah1, ah2, ah3 = st.columns([1.3, 1.3, 1.4])
        with ah1:
            fav_side = st.selectbox("ฝั่งทีมต่อ", fav_options, index=fav_options.index(default_fav), key="fav_side")
            fav_is_home = fav_side.startswith("🏠")
        with ah2:
            line_label = st.selectbox("ราคาต่อรอง", line_options, index=line_options.index(default_line), key="line_label")
            ah_line = AH_LINES[line_label]
        with ah3:
            odd_fmt = st.radio("รูปแบบค่าน้ำ", fmt_options, index=fmt_options.index(default_fmt), horizontal=True, key="odd_fmt")
            is_my_hk = odd_fmt.startswith("มาเลย์")

        k1, k2 = st.columns(2)
        fav_name = home_team if fav_is_home else away_team
        dog_name = away_team if fav_is_home else home_team
        if is_my_hk:
            fav_in = k1.number_input(f"ค่าน้ำฝั่งต่อ ({fav_name} -{ah_line:g})", min_value=-5.00, max_value=10.00, value=float(st.session_state.get("fav_in", 0.90)), step=0.05, key="fav_in")
            dog_in = k2.number_input(f"ค่าน้ำฝั่งรอง ({dog_name} +{ah_line:g})", min_value=-5.00, max_value=10.00, value=float(st.session_state.get("dog_in", 0.95)), step=0.05, key="dog_in")
        else:
            fav_in = k1.number_input(f"ค่าน้ำฝั่งต่อ ({fav_name} -{ah_line:g})", min_value=1.05, max_value=20.00, value=max(float(st.session_state.get("fav_in", 1.90)), 1.05), step=0.05, key="fav_in_dec")
            dog_in = k2.number_input(f"ค่าน้ำฝั่งรอง ({dog_name} +{ah_line:g})", min_value=1.05, max_value=20.00, value=max(float(st.session_state.get("dog_in", 1.95)), 1.05), step=0.05, key="dog_in_dec")

        ah_res = analyze_asian_handicap(score_matrix, fav_is_home, ah_line, fav_in, dog_in, is_my_hk)

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(f"🔥 {fav_name} กินเต็ม", f"{ah_res['wf']*100:.1f}%", f"กินครึ่ง: {ah_res['wh']*100:.1f}%" if ah_res["wh"] > 0 else "ไม่มีกินครึ่ง")
        p2.metric(f"🛡️ {dog_name} กินเต็ม", f"{ah_res['lf']*100:.1f}%", f"กินครึ่ง: {ah_res['lh']*100:.1f}%" if ah_res["lh"] > 0 else "ไม่มีกินครึ่ง")
        p3.metric("🤝 ยก / คืนทุน", f"{ah_res['push']*100:.1f}%", f"เรต {line_label}")

        fair_fav_show = ah_res["fair_fav_net"] if is_my_hk else (ah_res["fair_fav_net"] + 1.0)
        fair_dog_show = ah_res["fair_dog_net"] if is_my_hk else (ah_res["fair_dog_net"] + 1.0)
        p4.metric("💎 ค่าน้ำที่เหมาะสม (Fair)", f"{fair_fav_show:.2f} / {fair_dog_show:.2f}", "ฝั่งต่อ / ฝั่งรอง")

        ev_fav, ev_dog = ah_res["ev_fav"], ah_res["ev_dog"]
        if ev_fav >= ev_threshold and ev_fav >= ev_dog:
            st.success(f"✅ **VALUE BET (แฮนดิแคป):** เลือก **ฝั่งต่อ {fav_name} (-{ah_line:g})** @ {fav_in:+.2f} | EV = **+{ev_fav*100:.1f}%**")
        elif ev_dog >= ev_threshold and ev_dog > ev_fav:
            st.success(f"✅ **VALUE BET (แฮนดิแคป):** เลือก **ฝั่งรอง {dog_name} (+{ah_line:g})** @ {dog_in:+.2f} | EV = **+{ev_dog*100:.1f}%**")
        else:
            st.info(f"➖ ราคานี้ยังไม่มีฝั่งไหนคุ้มเกินเกณฑ์ EV {ev_threshold*100:.0f}% (ฝั่งต่อ EV {ev_fav*100:+.1f}% | ฝั่งรอง EV {ev_dog*100:+.1f}%)")

        # --- ส่วนที่ 2.5: วิเคราะห์ตลาดสูง/ต่ำ (Over/Under ทุกเส้นราคา) ---
        st.divider()
        st.subheader("📉 วิเคราะห์ Value Bet & Fair Odds ตลาดสูง/ต่ำ (Over/Under)")

        ou_top1, ou_top2 = st.columns([1.4, 1.6])
        with ou_top1:
            ou_line_label = st.selectbox("เลือกเส้นราคาสูง/ต่ำ (ออดซ)", list(OU_LINES.keys()), index=4, key="ou_line_label")
            ou_line = OU_LINES[ou_line_label]
        with ou_top2:
            ou_fmt = st.radio(
                "รูปแบบค่าน้ำสูง/ต่ำ",
                ["มาเลย์ / ฮ่องกง (เช่น 0.82 หรือ -0.90)", "รวมทุน (เช่น 1.85)"],
                horizontal=True,
                key="ou_fmt"
            )
            ou_is_hk = ou_fmt.startswith("มาเลย์")

        ou_k1, ou_k2 = st.columns(2)
        if ou_is_hk:
            ou_over_in = ou_k1.number_input(f"ค่าน้ำฝั่งสูง (Over {ou_line:g})", min_value=-5.00, max_value=10.00, value=0.82, step=0.05, key="ou_over_hk")
            ou_under_in = ou_k2.number_input(f"ค่าน้ำฝั่งต่ำ (Under {ou_line:g})", min_value=-5.00, max_value=10.00, value=1.06, step=0.05, key="ou_under_hk")
        else:
            ou_over_in = ou_k1.number_input(f"ค่าน้ำฝั่งสูง (Over {ou_line:g})", min_value=1.05, max_value=20.00, value=1.82, step=0.05, key="ou_over_dec")
            ou_under_in = ou_k2.number_input(f"ค่าน้ำฝั่งต่ำ (Under {ou_line:g})", min_value=1.05, max_value=20.00, value=2.06, step=0.05, key="ou_under_dec")

        ou_res = analyze_over_under(score_matrix, ou_line, ou_over_in, ou_under_in, ou_is_hk)
        fair_over_show = ou_res["fair_over_net"] if ou_is_hk else (ou_res["fair_over_net"] + 1.0)
        fair_under_show = ou_res["fair_under_net"] if ou_is_hk else (ou_res["fair_under_net"] + 1.0)

        u1, u2, u3, u4 = st.columns(4)
        u1.metric(f"📈 สูง {ou_line:g} กินเต็ม", f"{ou_res['wf']*100:.1f}%", f"ได้ครึ่ง: {ou_res['wh']*100:.1f}%" if ou_res["wh"] > 0 else "ไม่มีได้ครึ่ง")
        u2.metric(f"📉 ต่ำ {ou_line:g} กินเต็ม", f"{ou_res['lf']*100:.1f}%", f"ได้ครึ่ง: {ou_res['lh']*100:.1f}%" if ou_res["lh"] > 0 else "ไม่มีได้ครึ่ง")
        u3.metric("🤝 ยก / คืนทุน", f"{ou_res['push']*100:.1f}%", f"xG รวม: {exp_h + exp_a:.2f}")
        u4.metric("💎 Fair สูง / ต่ำ", f"{fair_over_show:.2f} / {fair_under_show:.2f}", "ค่าน้ำที่เหมาะสม")

        ev_over, ev_under = ou_res["ev_over"], ou_res["ev_under"]
        if ev_over >= ev_threshold and ev_over >= ev_under:
            st.success(f"✅ **VALUE BET (สูง/ต่ำ):** เลือก **สูง {ou_line:g} ลูก (Over)** @ {ou_over_in:+.2f} | EV = **+{ev_over*100:.1f}%**")
        elif ev_under >= ev_threshold and ev_under > ev_over:
            st.success(f"✅ **VALUE BET (สูง/ต่ำ):** เลือก **ต่ำ {ou_line:g} ลูก (Under)** @ {ou_under_in:+.2f} | EV = **+{ev_under*100:.1f}%**")
        else:
            st.info(
                f"➖ เส้น {ou_line:g} ลูก ยังไม่คุ้มเกินเกณฑ์ EV {ev_threshold*100:.0f}% "
                f"(สูง EV {ev_over*100:+.1f}% | ต่ำ EV {ev_under*100:+.1f}%)"
            )

        # --- ส่วนที่ 3: กล่องสรุปผลการวิเคราะห์ & แนะนำการลงทุน ---
        st.divider()
        st.subheader("🧠 สรุปผลการวิเคราะห์ & แนะนำการลงทุน")

        action_txt, reason_ah_txt, goal_view_txt, warn_list, top1_score = generate_investment_summary(
            home_team, away_team, fav_name, dog_name, fav_is_home,
            ah_line, line_label, fav_in, dog_in, is_my_hk,
            ah_res, prob_h, prob_d, prob_a,
            exp_h, exp_a, top_scores, ou_line, ou_res, prob_btts, ev_threshold
        )

        with st.container(border=True):
            st.markdown(f"### {action_txt}")
            st.markdown(f"- **เหตุผลด้านราคาต่อรอง:** {reason_ah_txt}")
            st.markdown(f"- **แนวโน้มสกอร์ & ประตู:** {goal_view_txt} | สกอร์เต็ง 1 คือ **{top1_score}**")
            st.markdown(f"- **ข้อควรระวัง:** {' • '.join(warn_list)}")

        # --- กล่องบทวิเคราะห์ฉบับกูรูสาย Quant ---
        st.divider()
        st.subheader("🎙️ บทวิเคราะห์ฉบับกูรูสาย Quant")

        q_verdict, q_edge, q_sizing, q_totals, q_notes, q_best, q_stake_pct = generate_quant_guru_brief(
            home_team, away_team, fav_name, dog_name, fav_is_home,
            ah_line, line_label, fav_in, dog_in, is_my_hk,
            ah_res, prob_h, prob_d, prob_a, h_elo, a_elo,
            odd_h, odd_d, odd_a,
            ou_line, ou_line_label, ou_over_in, ou_under_in, ou_is_hk, ou_res,
            exp_h, exp_a, top_scores, prob_btts, ev_threshold
        )

        with st.container(border=True):
            st.markdown(f"### {q_verdict}")
            st.markdown(f"📊 **มุมมองเชิงตัวเลข:** {q_edge}")
            st.markdown(f"💰 **การบริหารหน้าตัก:** {q_sizing}")
            st.markdown(f"⚽ **มุมมองสูง/ต่ำ (Totals):** {q_totals}")
            st.markdown(f"⚠️ **Quant Risk Note:** {' | '.join(q_notes)}")

            if q_best["ev"] >= ev_threshold:
                if st.button("➕ เพิ่มคู่นี้ลงพอร์ตคืนนี้ (Auto-Scale)", type="primary", use_container_width=True, key="add_to_slip"):
                    match_id = f"{home_team} vs {away_team}"
                    # กันกดซ้ำคู่เดียวกัน: แทนที่รายการเก่าของคู่นี้เสมอ
                    st.session_state["portfolio_slip"] = [
                        item for item in st.session_state["portfolio_slip"]
                        if item["คู่แข่งขัน"] != match_id
                    ]
                    st.session_state["portfolio_slip"].append({
                        "ลีก": selected_league.split(" ")[1] if " " in selected_league else selected_league,
                        "คู่แข่งขัน": match_id,
                        "ตลาด": q_best["market"],
                        "หน้าแนะนำ": q_best["pick"],
                        "ค่าน้ำ": q_best["odd_txt"],
                        "EV (%)": round(q_best["ev"] * 100.0, 2),
                        "Kelly ดิบ (%)": round(q_stake_pct, 2),
                        "หมายเหตุ": "⚠️ EV สูงผิดปกติ เช็กข่าวก่อนกด" if q_best["ev"] >= 0.20 else "ปกติ"
                    })
                    st.success(f"เพิ่ม **{match_id} ({q_best['pick']})** ลงแท็บ 💼 จัดการพอร์ตคืนนี้ แล้ว!")
                    st.rerun()

        # --- ส่วนที่ 4: ทำนายสกอร์ & สูง/ต่ำ (Poisson Model) ---
        st.divider()
        st.subheader("⚽ ทำนายสกอร์ & สูง/ต่ำ (Poisson Model)")

        s1, s2, s3 = st.columns(3)
        s1.metric("🥇 สกอร์เต็ง 1", top_scores[0][0], f"โอกาสเกิด {top_scores[0][1]*100:.1f}%")
        s2.metric("🥈 สกอร์เต็ง 2", top_scores[1][0], f"โอกาสเกิด {top_scores[1][1]*100:.1f}%")
        s3.metric("🥉 สกอร์เต็ง 3", top_scores[2][0], f"โอกาสเกิด {top_scores[2][1]*100:.1f}%")

        g1, g2, g3 = st.columns(3)
        g1.metric("🎯 คาดการณ์ประตู (xG)", f"{exp_h:.2f} - {exp_a:.2f}", f"รวม {exp_h + exp_a:.2f} ลูก")
        g2.metric("📈 สูง 2.5 ลูก (Over 2.5)", f"{prob_over_25*100:.1f}%", f"ต่ำ 2.5 ลูก: {(1-prob_over_25)*100:.1f}%")
        g3.metric("⚔️ ยิงทั้งสองฝั่ง (BTTS)", f"{prob_btts*100:.1f}%", f"ไม่ยิงทั้งคู่: {(1-prob_btts)*100:.1f}%")

        st.divider()
        chart_df = pd.DataFrame({
            "ผลลัพธ์": [f"{home_team} ชนะ", "เสมอ", f"{away_team} ชนะ"],
            "ความน่าจะเป็น (%)": [prob_h * 100, prob_d * 100, prob_a * 100]
        }).set_index("ผลลัพธ์")
        st.bar_chart(chart_df)

# ==========================================
# แท็บ 2: สแกน The Odds API
# ==========================================
with tab2:
    st.subheader("📅 สแกนโปรแกรมและราคาตลาดอัตโนมัติ")
    if not odds_api_key:
        st.info("กรุณากรอก **The Odds API Key** ที่แถบด้านซ้าย (สมัครฟรีที่ the-odds-api.com)")
    else:
        if st.button("🚀 ดึงราคาตลาดและสแกน Value Bet", type="primary"):
            try:
                url = f"https://api.the-odds-api.com/v4/sports/{league_cfg['odds_sport']}/odds/"
                params = {"apiKey": odds_api_key, "regions": "uk,eu", "markets": "h2h", "oddsFormat": "decimal"}
                resp = requests.get(url, params=params, timeout=15)
                resp.raise_for_status()
                matches = resp.json()
                remaining = resp.headers.get("x-requests-remaining", "N/A")

                rows = []
                for m in matches:
                    dt = pd.to_datetime(m["commence_time"]).tz_localize(None)
                    h_raw, a_raw = m["home_team"], m["away_team"]
                    h, a = match_team_name(h_raw, teams), match_team_name(a_raw, teams)

                    best_h, best_d, best_a = 0.0, 0.0, 0.0
                    for bk in m.get("bookmakers", []):
                        for mkt in bk.get("markets", []):
                            if mkt["key"] == "h2h":
                                for out in mkt["outcomes"]:
                                    if out["name"] == h_raw: best_h = max(best_h, out["price"])
                                    elif out["name"] == a_raw: best_a = max(best_a, out["price"])
                                    elif out["name"] == "Draw": best_d = max(best_d, out["price"])

                    if best_h == 0 or best_d == 0 or best_a == 0:
                        continue

                    hr = min(max((dt - state["last_date"][h]).days, 2), 14) if h in state["last_date"] else 7
                    ar = min(max((dt - state["last_date"][a]).days, 2), 14) if a in state["last_date"] else 7
                    ph, pd_val, pa, _, _ = predict_match(model, feat_cols, state, h, a, hr, ar)

                    ev_map = {
                        f"Home ({h})": ((ph * best_h) - 1.0, best_h),
                        "Draw": ((pd_val * best_d) - 1.0, best_d),
                        f"Away ({a})": ((pa * best_a) - 1.0, best_a),
                    }
                    best_pick = max(ev_map, key=lambda k: ev_map[k][0])
                    best_ev, pick_odd = ev_map[best_pick]
                    is_value = (best_ev >= ev_threshold) and (pick_odd <= max_odds_filter)

                    rows.append({
                        "วัน-เวลา (UTC)": dt.strftime("%Y-%m-%d %H:%M"),
                        "คู่แข่งขัน": f"{h} vs {a}",
                        "H (%)": round(ph * 100, 1), "D (%)": round(pd_val * 100, 1), "A (%)": round(pa * 100, 1),
                        "Best Odds (H/D/A)": f"{best_h:.2f} / {best_d:.2f} / {best_a:.2f}",
                        "หน้าแนะนำ": best_pick if is_value else "-",
                        "EV สูงสุด (%)": round(best_ev * 100, 1),
                        "สถานะ": "🔥 VALUE BET" if is_value else "ปกติ"
                    })

                if not rows:
                    st.warning("ยังไม่พบโปรแกรมที่เปิดราคาในขณะนี้")
                else:
                    res_df = pd.DataFrame(rows).sort_values("EV สูงสุด (%)", ascending=False)
                    def highlight_value(r):
                        return ["background-color: rgba(16, 185, 129, 0.25); font-weight: bold"] * len(r) if r["สถานะ"] == "🔥 VALUE BET" else [""] * len(r)

                    styled = res_df.style.apply(highlight_value, axis=1).format({
                        "H (%)": "{:.1f}%", "D (%)": "{:.1f}%", "A (%)": "{:.1f}%", "EV สูงสุด (%)": "{:+.1f}%"
                    })
                    value_count = (res_df["สถานะ"] == "🔥 VALUE BET").sum()
                    st.success(f"สแกนทั้งหมด {len(res_df)} คู่ | พบ Value Bet **{value_count}** คู่ (โควตา API คงเหลือ: {remaining})")
                    st.dataframe(styled, use_container_width=True, hide_index=True)

                    csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("⬇️ ดาวน์โหลดผลสแกนเป็น CSV", csv_bytes, f"value_bets_{league_cfg['csv']}.csv", "text/csv")
            except Exception as e:
                st.error(f"ดึงข้อมูลไม่สำเร็จ: {e}")

# ==========================================
# แท็บ 3: อันดับ Elo & กราฟฟอร์ม
# ==========================================
with tab3:
    st.subheader("🏆 ตารางอันดับ Elo Rating ปัจจุบัน")
    icon_map = {"W": "🟢", "D": "🟡", "L": "🔴"}
    elo_rows = []
    for t in teams:
        recent_5 = state["form_history"].get(t, [])[-5:]
        form_str = " ".join(icon_map[r] for r in recent_5) if recent_5 else "-"
        hist = state["elo_history"].get(t, [])
        elo_now = state["elo"].get(t, 1500.0)
        elo_5_ago = hist[-6]["Elo"] if len(hist) >= 6 else (hist[0]["Elo"] if hist else 1500.0)

        elo_rows.append({
            "ทีม": t, "Elo ปัจจุบัน": round(elo_now, 1),
            "แนวโน้ม (5 นัด)": round(elo_now - elo_5_ago, 1),
            "ฟอร์ม 5 นัดหลัง": form_str,
            "ยิงเฉลี่ยในบ้าน": round(np.mean(state["home_gf"].get(t, [0])[-5:]), 2),
            "ยิงเฉลี่ยนอกบ้าน": round(np.mean(state["away_gf"].get(t, [0])[-5:]), 2),
        })

    elo_df = pd.DataFrame(elo_rows).sort_values("Elo ปัจจุบัน", ascending=False).reset_index(drop=True)
    elo_df.index = elo_df.index + 1
    st.dataframe(
        elo_df.style.format({"Elo ปัจจุบัน": "{:.1f}", "แนวโน้ม (5 นัด)": "{:+.1f}", "ยิงเฉลี่ยในบ้าน": "{:.2f}", "ยิงเฉลี่ยนอกบ้าน": "{:.2f}"}),
        use_container_width=True
    )

    st.divider()
    st.subheader("📈 กราฟเปรียบเทียบพัฒนาการค่า Elo ย้อนหลัง")
    selected_teams = st.multiselect("เลือกทีมที่ต้องการเปรียบเทียบ", teams, default=elo_df["ทีม"].head(3).tolist())
    if selected_teams:
        frames = [pd.DataFrame(state["elo_history"][t]).set_index("Date").rename(columns={"Elo": t}) for t in selected_teams if state["elo_history"].get(t)]
        if frames:
            st.line_chart(pd.concat(frames, axis=1).sort_index().ffill(), use_container_width=True)

# ==========================================
# แท็บ 4: จัดการพอร์ตคืนนี้ (Auto-Scale Risk Manager)
# ==========================================
with tab4:
    st.subheader("💼 จัดการพอร์ต & คุมหน้าตักรวมหลายคู่")
    slip = st.session_state["portfolio_slip"]

    if not slip:
        st.info("ยังไม่มีคู่ในพอร์ตคืนนี้ — ไปที่แท็บ 1 แล้วกดปุ่ม **'➕ เพิ่มคู่นี้ลงพอร์ตคืนนี้ (Auto-Scale)'** ใต้บทวิเคราะห์กูรูสาย Quant ได้เลยครับ")
    else:
        raw_total_pct = sum(item["Kelly ดิบ (%)"] for item in slip)
        if raw_total_pct > daily_risk_cap_pct:
            scale_factor = daily_risk_cap_pct / raw_total_pct
            scaled_status = f"ย่อสัดส่วนอัตโนมัติ (×{scale_factor:.2f})"
        else:
            scale_factor = 1.0
            scaled_status = "ไม่เกินเพดานความเสี่ยง"

        display_rows = []
        total_stake_baht = 0.0
        weighted_ev_num = 0.0
        for item in slip:
            final_pct = item["Kelly ดิบ (%)"] * scale_factor
            stake_baht = round(bankroll * (final_pct / 100.0), 0)
            total_stake_baht += stake_baht
            weighted_ev_num += stake_baht * (item["EV (%)"] / 100.0)
            display_rows.append({
                "ลีก": item["ลีก"],
                "คู่แข่งขัน": item["คู่แข่งขัน"],
                "ตลาด": item["ตลาด"],
                "หน้าแนะนำ": item["หน้าแนะนำ"],
                "ค่าน้ำ": item["ค่าน้ำ"],
                "EV (%)": item["EV (%)"],
                "Kelly ดิบ (%)": item["Kelly ดิบ (%)"],
                "สัดส่วนจริง (%)": round(final_pct, 2),
                "เงินแนะนำ (บาท)": int(stake_baht),
                "หมายเหตุ": item["หมายเหตุ"],
            })

        portfolio_ev_pct = (weighted_ev_num / total_stake_baht * 100.0) if total_stake_baht > 0 else 0.0

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("จำนวนคู่ในพอร์ต", f"{len(slip)} คู่", "1 บิลต่อ 1 คู่")
        pm2.metric("ความเสี่ยงดิบรวม", f"{raw_total_pct:.2f}%", f"เพดาน {daily_risk_cap_pct:.0f}% ({scaled_status})")
        pm3.metric("เงินลงรวมคืนนี้", f"{int(total_stake_baht):,} บาท", f"{(total_stake_baht/bankroll)*100:.2f}% ของทุน {bankroll:,}")
        pm4.metric("EV เฉลี่ยทั้งชุด", f"{portfolio_ev_pct:+.2f}%", f"กำไรคาดหวัง {weighted_ev_num:+,.0f} บาท")

        if raw_total_pct > daily_risk_cap_pct:
            st.warning(
                f"⚖️ สัดส่วนดิบรวม (**{raw_total_pct:.2f}%**) เกินเพดานที่ตั้งไว้ (**{daily_risk_cap_pct:.0f}%**) — "
                f"ระบบย่อเงินทุกคู่ลงเหลือ **×{scale_factor:.2f}** ของขนาดเดิมให้แล้ว"
            )

        if any(item["EV (%)"] >= 20.0 for item in slip):
            st.warning("⚠️ มีคู่ที่ **EV สูงเกิน +20%** ในพอร์ต ควรเช็กข่าวตัวเจ็บ/โรเตชันและเส้นราคาให้ชัวร์ก่อนกดจริงครับ")

        slip_df = pd.DataFrame(display_rows)
        st.dataframe(
            slip_df.style.format({
                "EV (%)": "{:+.1f}%",
                "Kelly ดิบ (%)": "{:.2f}%",
                "สัดส่วนจริง (%)": "{:.2f}%",
                "เงินแนะนำ (บาท)": "{:,}",
            }),
            use_container_width=True,
            hide_index=True
        )

        act1, act2, act3 = st.columns([2, 1, 1])
        with act1:
            remove_target = st.selectbox("เลือกคู่ที่ต้องการลบออก", [x["คู่แข่งขัน"] for x in slip])
        with act2:
            st.write("")
            if st.button("🗑️ ลบคู่ที่เลือก", use_container_width=True):
                st.session_state["portfolio_slip"] = [x for x in slip if x["คู่แข่งขัน"] != remove_target]
                st.rerun()
        with act3:
            st.write("")
            if st.button("🧹 ล้างพอร์ตทั้งหมด", use_container_width=True):
                st.session_state["portfolio_slip"] = []
                st.rerun()

        csv_slip = slip_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ ดาวน์โหลดโพยพอร์ตคืนนี้ (CSV)", csv_slip, "tonight_portfolio_slip.csv", "text/csv")
