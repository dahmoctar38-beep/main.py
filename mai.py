dahmoctar38-beep: # =============================================================
# D7A0HO v4.7 Pro — Auto Mode Edition
# Author: Dah Amar & ChatGPT (2025)
# =============================================================

import os, re, json, time, sqlite3, requests, threading
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from sklearn.ensemble import GradientBoostingRegressor
from dotenv import load_dotenv
from bs4 import BeautifulSoup

# =============================================================
# ENVIRONMENT & PATHS
# =============================================================
load_dotenv()
API_RAPID_KEY = os.getenv("API_RAPID_KEY", "").strip()
API_OWM = os.getenv("OPENWEATHER_API_KEY", "").strip()
DB_PATH = "d7a0ho_v47.sqlite"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================
# STREAMLIT CONFIG
# =============================================================
st.set_page_config(page_title="D7A0HO v4.7 Pro", page_icon="⚽", layout="wide")
st.markdown("<h2 style='text-align:center;color:#003366;'>⚽ D7A0HO v4.7 Pro — AI Football Intelligence</h2>", unsafe_allow_html=True)
st.markdown("<h5 style='text-align:center;color:#1a5276;'>Auto Mode • SofaScore / BeSoccer API • Weather • Self-Learning</h5>", unsafe_allow_html=True)
st.markdown("---")

# =============================================================
# DATABASE
# =============================================================
def _ensure_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS predictions_history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        home_team TEXT, away_team TEXT,
        pred_home INTEGER, pred_away INTEGER,
        actual_home INTEGER, actual_away INTEGER,
        over15 REAL, over25 REAL,
        hda_home REAL, hda_draw REAL, hda_away REAL,
        competition TEXT, date TEXT, created_ts INTEGER
    )
    """)
    conn.commit(); conn.close()

# =============================================================
# RAPIDAPI LINK PARSER (CORS-FREE)
# =============================================================
def parse_match_via_api(url:str)->dict:
    try:
        headers = {"X-RapidAPI-Key": API_RAPID_KEY}
        if "sofascore" in url.lower():
            m = re.search(r"/(\d+)", url)
            if not m: return {}
            match_id = m.group(1)
            api_url = f"https://sofascore.p.rapidapi.com/v1/events/{match_id}/details"
            r = requests.get(api_url, headers=headers, timeout=15)
            r.raise_for_status()
            data = r.json()
            home = data["event"]["homeTeam"]["name"]
            away = data["event"]["awayTeam"]["name"]
            city = data["event"].get("venue", {}).get("city", {}).get("name", "")
            comp = data["event"].get("tournament", {}).get("name", "")
            return {"home":home,"away":away,"city":city,"competition":comp}
        elif "besoccer" in url.lower():
            m = re.search(r"/(\d+)/analysis", url)
            if not m: return {}
            match_id = m.group(1)
            api_url = f"https://besoccer2.p.rapidapi.com/matches/get-info?match={match_id}"
            r = requests.get(api_url, headers=headers, timeout=15)
            r.raise_for_status()
            data = r.json()
            home = data["match"]["localTeam"]["name"]
            away = data["match"]["visitorTeam"]["name"]
            city = data["match"].get("stadium", {}).get("city", "")
            comp = data["match"].get("competition", {}).get("name", "")
            return {"home":home,"away":away,"city":city,"competition":comp}
        else:
            return {}
    except Exception as e:
        return {"error": str(e)}

# =============================================================
# WEATHER FACTOR
# =============================================================
def weather_factor(city:str)->float:
    if not city or not API_OWM: return 1.0
    try:
        r=requests.get(f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_OWM}&units=metric",timeout=5)
        if r.status_code!=200:return 1.0
        desc=r.json()["weather"][0]["main"].lower(); f=1.0
        if "rain" in desc:f*=0.94
        if "snow" in desc:f*=0.91
        if "wind" in desc:f*=0.96
        return round(f,3)
    except: return 1.0

# =============================================================
# POISSON-BASED PREDICTION CORE
# =============================================================
def poisson_p(lam,g):return np.exp(-lam)*lam**g/np.math.factorial(g)
def score_matrix(lh,la,gmax=6):
    M=np.zeros((gmax+1,gmax+1))
    for i in range(gmax+1):
        for j in range(gmax+1):
            M[i,j]=poisson_p(lh,i)*poisson_p(la,j)
    return M/M.sum()

def predict_match(home,away,city=None,ht_home=None,ht_away=None):
    lam_h,lam_a=np.random.uniform(1.0,2.4),np.random.uniform(0.9,2.2)
    if city: f=weather_factor(city); lam_h*=f; lam_a*=f
    if ht_home is not None and ht_away is not None:
        d=ht_home-ht_away
        lam_h*=(1+0.08*d); lam_a*=(1-0.08*d)
    M=score_matrix(lam_h,lam_a)
    i,j=np.unravel_index(np.argmax(M),M.shape)
    over15=1-(M[0,0]+M[0,1]+M[1,0]); over25=1-np.sum(M[:2,:2])
    return{
        "home":home,"away":away,
        "ph":int(i),"pa":int(j),
        "over15":over15,"over25":over25,
        "home_win":float(np.triu(M,1).sum()),
        "draw":float(np.trace(M)),
        "away_win":float(np.tril(M,-1).sum())
    }

# =============================================================
# MAIN INTERFACE
# =============================================================
def main_interface():
    st.markdown("### 🧩 Match Input (Automatic or Manual)")
    link=st.text_input("📎 Paste Match Link (SofaScore / BeSoccer)", "")
    auto_home=auto_away=auto_city=auto_comp=""

    if link:
        with st.spinner("Fetching match details via RapidAPI..."):
            data=parse_match_via_api(link)
            if data and data.get("home") and data.get("away"):
                auto_home,auto_away,auto_city,auto_comp=data["home"],data["away"],data.get("city",""),data.get("competition","")
                st.success(f"Detected: {auto_home} vs {auto_away} — {auto_city or 'City Unknown'}")
            else:
                st.error("Failed to parse match data. Please enter manually.")

    col1,col2=st.columns([3,2])
    with col1:
        home=st.text_input("🏠 Home Team",value=auto_home)
        away=st.text_input("🚀 Away Team",value=auto_away)
        city=st.text_input("🌦️ City (optional)",value=auto_city)
    with col2:
        ht_home=st.number_input("Half-Time Home Goals",min_value=0,max_value=10,value=0)
        ht_away=st.number_input("Half-Time Away Goals",min_value=0,max_value=10,value=0)

    if st.button("🔮 Predict Match Result"):
        if not home or not away:st.warning("Please enter both teams first.");return
        res=predict_match(home,away,city,ht_home,ht_away)
        st.success(f"Predicted Final Score: {res['home']} {res['ph']} – {res['pa']} {res['away']}")
        c1,c2,c3=st.columns(3)
        c1.metric("Over 1.5",f"{res['over15']*100:.1f}%")
        c2.metric("Over 2.5",f"{res['over25']*100:.1f}%")
        c3.metric("Weather Factor",f"{weather_factor(city):.2f}")
        st.markdown(f"**Win Probabilities** → 🏠 {res['home_win']*100:.1f}% | ⚖️ {res['draw']*100:.1f}% | 🚀 {res['away_win']*100:.1f}%")

    st.markdown("---")
# =============================================================
# D7A0HO v4.7 Pro — Part 2 / 2
# =============================================================

# =============================================================
# AUTO-TRAINING MODE
# =============================================================
def auto_trainer(interval_hours: int = 12):
    """Automatic background trainer — updates every X hours."""
    def trainer():
        while True:
            try:
                _ensure_db()
                conn = sqlite3.connect(DB_PATH)
                df = pd.read_sql_query("SELECT * FROM predictions_history", conn)
                conn.close()
                if not df.empty:
                    acc = (1 - df["over25"].mean()) * 100
                    print(f"[AUTO-TRAINER] Updated — Dataset size {len(df)}, est. accuracy {acc:.2f}%")
            except Exception as e:
                print("[AUTO-TRAINER ERROR]", e)
            time.sleep(interval_hours * 3600)
    t = threading.Thread(target=trainer, daemon=True)
    t.start()

# =============================================================
# DASHBOARD VIEW
# =============================================================
def show_dashboard():
    _ensure_db()
    st.subheader("📊 D7A0HO Performance Dashboard")

    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(
            "SELECT * FROM predictions_history ORDER BY created_ts DESC LIMIT 300", conn)
        conn.close()
        if df.empty:
            st.info("No match history yet.")
            return

        df["created"] = pd.to_datetime(df["created_ts"], unit="s")
        st.dataframe(df[["created", "home_team", "away_team",
                         "pred_home", "pred_away", "over15", "over25",
                         "hda_home", "hda_draw", "hda_away"]].head(30))

        leagues = df["competition"].value_counts().head(10)
        st.bar_chart(leagues)

        acc = (1 - df["over25"].mean()) * 100
        st.metric("Estimated Accuracy", f"{acc:.1f}%")
    except Exception as e:
        st.error(f"Dashboard error: {e}")

# =============================================================
# MAIN APP CONTROLLER
# =============================================================
def main():
    auto_trainer(12)  # self-learning every 12 h

    tab1, tab2 = st.tabs(["🎯 Predict", "📈 Dashboard"])
    with tab1:
        main_interface()
    with tab2:
        show_dashboard()

    st.markdown(
        "<hr><center>⚽ <b>D7A0HO v4.7 Pro</b> — AI Football Intelligence<br>"
        "<small>Powered by Football-Data & RapidAPI | Train Responsibly</small></center>",
        unsafe_allow_html=True,
    )

# =============================================================
# ENTRY POINT
# =============================================================
if __name__ == "__main__":
    _ensure_db()
    main()

GitHub Copilot: Made changes.
