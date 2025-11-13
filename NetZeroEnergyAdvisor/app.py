# app.py
# Streamlit dashboard for Net Zero Energy Advisor
# Uses 3 trained models + user input-based recommendation system
# Now with beautiful recommendation box styling 💡

import streamlit as st
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# -----------------------
# Paths
# -----------------------
BASE = Path(__file__).resolve().parent
DATA_RAW = BASE / "data" / "raw"
MODELS = BASE / "models"

# -----------------------
# Helper Functions
# -----------------------
def load_and_unwrap(path):
    """Load joblib object and return (model, features)."""
    obj = joblib.load(path)
    if hasattr(obj, "predict"):
        return obj, getattr(obj, "feature_names_in_", None)
    if isinstance(obj, dict):
        if "model" in obj and hasattr(obj["model"], "predict"):
            return obj["model"], obj.get("features", None)
        for v in obj.values():
            if hasattr(v, "predict"):
                return v, obj.get("features", None)
    return None, None


def safe_read_energy(nrows=5000):
    path = DATA_RAW / "energydata_complete.csv"
    usecols = ["date", "Appliances", "T1", "RH_1", "T_out", "RH_out"]
    df = pd.read_csv(path, usecols=usecols, parse_dates=["date"], nrows=nrows, low_memory=True)
    return df


def safe_read_solar(nrows=5000):
    path = DATA_RAW / "Plant_1_Generation_Data.csv"
    usecols = ["DATE_TIME", "DAILY_YIELD", "AC_POWER", "DC_POWER"]
    df = pd.read_csv(path, usecols=usecols, parse_dates=["DATE_TIME"], nrows=nrows, low_memory=True)
    return df

# -----------------------
# Recommendation System
# -----------------------
def give_recommendation(consumption, solar, balance, user_data):
    home_size = user_data["home_size"]
    appliances = user_data["num_appliances"]
    panels = user_data["num_panels"]

    # Base recommendation by balance
    if balance > 50:
        status = "success"
        title = "✅ Great job! You’re generating more energy than you consume."
        rec = (
            "- Store extra energy in batteries or export to the grid.\n"
            "- Clean solar panels monthly for best efficiency.\n"
        )
    elif -50 <= balance <= 50:
        status = "warning"
        title = "⚖️ Almost Net-Zero! You're close to balancing consumption and generation."
        rec = (
            "- Use appliances during peak sunlight.\n"
            "- Slightly increase solar output or reduce load by 5–10%.\n"
        )
    else:
        status = "error"
        title = "⚠️ High Consumption Alert! You consume more energy than you generate."
        rec = (
            "- Add 2–3 more solar panels.\n"
            "- Use energy-efficient appliances.\n"
            "- Reduce evening power use or invest in battery backup.\n"
        )

    # Personalized recommendations
    if home_size > 2000 or appliances > 15:
        rec += "\n🏠 Your home is large — consider installing **smart thermostats** or **zoning HVAC**."
    elif panels < 6:
        rec += "\n☀️ You have fewer panels — adding 2–3 more could help reach Net-Zero."

    return status, title, rec

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Net-Zero Energy Advisor", layout="wide")
st.title("🌞 Net-Zero Energy Advisor Dashboard")

# -----------------------
# Load Models
# -----------------------
mlr_model, mlr_features = load_and_unwrap(MODELS / "mlr_consumption.pkl")
svr_model, svr_features = load_and_unwrap(MODELS / "svr_solar.pkl")
xgb_model, xgb_features = load_and_unwrap(MODELS / "xgb_netbalance.pkl")

if any(m is None for m in [mlr_model, svr_model, xgb_model]):
    st.error("⚠️ Could not load one or more model files. Check your 'models/' folder.")
    st.stop()

# -----------------------
# Load Datasets
# -----------------------
df_energy = safe_read_energy()
df_solar = safe_read_solar()

if "DATE_TIME" in df_solar.columns:
    df_solar["DATE"] = pd.to_datetime(df_solar["DATE_TIME"]).dt.date
    daily = df_solar.groupby("DATE").agg({"DAILY_YIELD": "sum"}).reset_index()
else:
    daily = pd.DataFrame({"DATE": [], "DAILY_YIELD": []})

# -----------------------
# User Input Section
# -----------------------
st.sidebar.header("🏠 User Information")
user_data = {
    "home_size": st.sidebar.number_input("Home Size (sq. ft.)", 500, 5000, 1500),
    "num_appliances": st.sidebar.slider("No. of Appliances", 5, 30, 12),
    "num_panels": st.sidebar.slider("No. of Solar Panels", 2, 20, 6),
}
st.sidebar.write("Adjust inputs to get personalized advice!")

# -----------------------
# Model Predictions
# -----------------------
st.subheader("⚙️ Select Data Point for Prediction")

idx = st.slider("📅 Select Data Point (by Index)", 10, min(500, len(df_energy) - 1), 100)
selected_time = df_energy["date"].iloc[idx]
st.info(f"🕒 **Selected Timestamp:** {selected_time}")

def build_mlr_input(df, idx):
    vals = df["Appliances"].astype(float).reset_index(drop=True)
    i = min(idx, len(vals) - 1)
    lag_vals = vals.iloc[max(0, i - 3):i].tolist()
    while len(lag_vals) < 3:
        lag_vals.insert(0, lag_vals[0] if lag_vals else 0)

    if mlr_features is not None and len(mlr_features) > 0:
        cols = {}
        for f in mlr_features:
            if f.startswith("lag_"):
                if f == "lag_1": cols[f] = lag_vals[-1]
                elif f == "lag_2": cols[f] = lag_vals[-2]
                elif f == "lag_3": cols[f] = lag_vals[-3]
            else:
                cols[f] = df[f].iloc[i] if f in df.columns else 0
        return pd.DataFrame([cols])
    else:
        return pd.DataFrame({
            "lag_1": [lag_vals[-1]],
            "lag_2": [lag_vals[-2]],
            "lag_3": [lag_vals[-3]],
        })

X_mlr = build_mlr_input(df_energy, idx)
y_mlr_pred = float(mlr_model.predict(X_mlr)[0])

if not daily.empty:
    X_svr = pd.DataFrame({"DAILY_YIELD": [daily["DAILY_YIELD"].iloc[-1]]})
    y_svr_pred = float(svr_model.predict(X_svr)[0])
else:
    y_svr_pred = 0

X_xgb = pd.DataFrame({"consumption": [y_mlr_pred], "solar": [y_svr_pred]})
y_xgb_pred = float(xgb_model.predict(X_xgb)[0])

# -----------------------
# Visualization
# -----------------------
st.header("📊 Model Predictions Overview")

col1, col2, col3 = st.columns(3)

with col1:
    plt.figure(figsize=(3, 2))
    plt.plot(df_energy["Appliances"].iloc[max(0, idx - 24):idx + 1], marker='o')
    plt.title("Energy Consumption")
    st.pyplot(plt.gcf())
    st.metric("Predicted Consumption (Wh)", f"{y_mlr_pred:.2f}")

with col2:
    if not daily.empty:
        plt.figure(figsize=(3, 2))
        plt.plot(daily["DAILY_YIELD"].iloc[-30:], marker='o')
        plt.title("Solar Generation")
        st.pyplot(plt.gcf())
    st.metric("Predicted Solar (kWh)", f"{y_svr_pred:.2f}")

with col3:
    plt.figure(figsize=(3, 2))
    plt.bar(["Consumption", "Solar", "Balance"], [y_mlr_pred, y_svr_pred, y_xgb_pred])
    plt.title("Net Balance")
    st.pyplot(plt.gcf())
    st.metric("Net Energy Balance", f"{y_xgb_pred:.2f}")

# -----------------------
# Recommendations (Styled Box)
# -----------------------
st.header("💡 Smart Energy Recommendation")

status, title, rec = give_recommendation(y_mlr_pred, y_svr_pred, y_xgb_pred, user_data)

# Color styling for recommendation box
if status == "success":
    bg_color = "#e8f5e9"  # light green
    border_color = "#2e7d32"
elif status == "warning":
    bg_color = "#fff8e1"  # light yellow
    border_color = "#f9a825"
else:
    bg_color = "#ffebee"  # light red
    border_color = "#c62828"

st.markdown(
    f"""
    <div style="
        background-color:{bg_color};
        border-left: 6px solid {border_color};
        padding: 1.2em;
        border-radius: 8px;
        margin-top: 10px;
        ">
        <h4 style="color:{border_color}; margin-bottom:0.5em;">{title}</h4>
        <p style="font-size: 16px; color:#333; white-space: pre-line;">{rec}</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")
st.caption("Models: MLR | SVR | XGBoost • Data: Kaggle Energy + Solar • Smart Net-Zero Recommendations")
