# -*- coding: utf-8 -*-
"""HHS UAC Analytics - Streamlit Community Cloud version (reads data from GitHub)."""

import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend for cloud servers

st.set_page_config(page_title="HHS UAC Analytics", layout="wide")
st.title("HHS Unaccompanied Alien Children (UAC) Analytics")

# ---------------------------------------------------------------------------
# DATA SOURCE CONFIG  -> edit GITHUB_USER (and BRANCH / folder if different)
# ---------------------------------------------------------------------------
GITHUB_USER = "raobmr"
GITHUB_REPO = "HHS_UAC_PROJECT_NEW"
GITHUB_BRANCH = "main"
GITHUB_FOLDER = "data_set"
FILENAME = "HHS_Unaccompanied_Alien_Children_Program.csv"

DEFAULT_URL = (
    f"https://raw.githubusercontent.com/{GITHUB_USER}/{GITHUB_REPO}/"
    f"{GITHUB_BRANCH}/{GITHUB_FOLDER}/{FILENAME}"
)

# Optional: set DATA_URL in the app's Secrets (Manage app > Settings > Secrets)
try:
    DEFAULT_URL = st.secrets.get("DATA_URL", DEFAULT_URL)
except Exception:
    pass

# Local fallback (works if the CSV is also in the repo): <repo>/data_set/<file>
_HERE = Path(__file__).resolve().parent
LOCAL_CANDIDATES = [
    _HERE / GITHUB_FOLDER / FILENAME,
    _HERE.parent / GITHUB_FOLDER / FILENAME,
]

COL_APPREHENDED = "Children apprehended and placed in CBP custody*"
COL_IN_CBP = "Children in CBP custody"
COL_TRANSFERRED = "Children transferred out of CBP custody"
COL_IN_HHS = "Children in HHS Care"
COL_DISCHARGED = "Children discharged from HHS Care"

NUMERIC_COLS = [COL_APPREHENDED, COL_IN_CBP, COL_TRANSFERRED,
                COL_IN_HHS, COL_DISCHARGED]


@st.cache_data(ttl=3600, show_spinner="Downloading dataset from GitHub...")
def read_csv_from_url(url: str) -> pd.DataFrame:
    return pd.read_csv(url)


@st.cache_data(show_spinner=False)
def read_csv_from_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner="Preparing data...")
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.dropna(how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]

    date_col = next((c for c in df.columns if c.lower() == "date"), None)
    if date_col is None:
        raise KeyError(
            f"No 'Date' column found. Available columns: {df.columns.tolist()}")

    missing = [c for c in NUMERIC_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns: {missing}. "
                       f"Available columns: {df.columns.tolist()}")

    df["Date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    for col in NUMERIC_COLS:
        cleaned = df[col].astype(str).str.replace(
            ",", "", regex=False).str.strip()
        df[col] = pd.to_numeric(cleaned, errors="coerce")

    apprehended = df[COL_APPREHENDED]
    in_cbp = df[COL_IN_CBP]
    transferred = df[COL_TRANSFERRED]
    in_hhs = df[COL_IN_HHS]
    discharged = df[COL_DISCHARGED]

    df["CBP_Net_Flow"] = apprehended - transferred
    df["HHS_Net_Flow"] = transferred - discharged
    df["System_Inflow"] = apprehended
    df["System_Exit"] = discharged
    df["Net_Pipeline_Flow"] = df["System_Inflow"] - df["System_Exit"]
    df["CBP_Backlog_Change"] = apprehended - transferred
    df["HHS_Shelter_Accumulation"] = transferred - discharged

    df["transfer_efficiency"] = np.where(
        in_cbp > 0, transferred / in_cbp, np.nan)
    df["discharge_effectiveness"] = np.where(
        in_hhs > 0, discharged / in_hhs, np.nan)
    df["pipeline_throughput_ratio"] = np.where(
        apprehended > 0, discharged / apprehended, np.nan)
    df["est_cbp_days"] = np.where(
        transferred > 0, in_cbp / transferred, np.nan)
    df["est_hhs_days"] = np.where(discharged > 0, in_hhs / discharged, np.nan)
    df["est_total_days"] = df["est_cbp_days"] + df["est_hhs_days"]
    df["net_hhs_change"] = np.where(
        discharged > 0, transferred / discharged, np.nan)

    df["cbp_stock"] = in_cbp
    df["transfers_to_hhs"] = transferred
    df["discharges_hhs"] = discharged
    df["cbp_inflow"] = apprehended
    df["hhs_stock"] = in_hhs
    df["pipeline_throughput"] = transferred + discharged

    prior_total_stock = (in_cbp + in_hhs).shift(1)
    df["backlog_accumulation_rate"] = np.where(
        prior_total_stock > 0, df["Net_Pipeline_Flow"] / prior_total_stock, np.nan)

    df["Discharge_Rolling_Mean"] = discharged.rolling(
        window=7, min_periods=1).mean()
    df["Sudden_Reunification_Drop"] = discharged < (
        df["Discharge_Rolling_Mean"] * 0.5)

    roll_mean = df["discharge_effectiveness"].rolling(
        window=7, min_periods=1).mean()
    roll_std = (df["discharge_effectiveness"]
                .rolling(window=7, min_periods=1).std(ddof=0).fillna(0))
    df["outcome_stability_score"] = np.clip(
        1 - (roll_std / (roll_mean + 1e-6)), 0, 1)

    df["Day_Name"] = df["Date"].dt.day_name()
    df["Day_Num"] = df["Date"].dt.weekday
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    return df


# ---------------------------------------------------------------------------
# Load data: 1) GitHub URL  2) local repo file  3) manual upload
# ---------------------------------------------------------------------------
st.sidebar.header("Data source")
data_url = st.sidebar.text_input("GitHub raw CSV URL", value=DEFAULT_URL)

raw_df, source_label = None, ""

if data_url and "YOUR-GITHUB-USERNAME" not in data_url:
    try:
        raw_df = read_csv_from_url(data_url)
        source_label = f"GitHub: {data_url}"
    except Exception as exc:  # network / 404 / parse errors
        st.warning(f"Could not read the GitHub URL ({type(exc).__name__}). "
                   "Trying other sources...")

if raw_df is None:
    for p in LOCAL_CANDIDATES:
        if p.exists():
            raw_df = read_csv_from_path(str(p))
            source_label = f"Repo file: {p.name}"
            break

if raw_df is None:
    st.error("Dataset could not be loaded from GitHub or the local repo.")
    st.caption("Set GITHUB_USER in the script (or paste the raw CSV URL in the "
               "sidebar), or upload the CSV below.")
    uploaded_file = st.file_uploader("Upload HHS UAC CSV", type=["csv"])
    if uploaded_file is None:
        st.stop()
    raw_df = pd.read_csv(uploaded_file)
    source_label = f"Uploaded: {uploaded_file.name}"

try:
    df = prepare(raw_df)
except KeyError as exc:
    st.error(str(exc))
    st.stop()

if df.empty:
    st.error("The dataset has no valid dated rows.")
    st.stop()

st.caption(f"Data source -> {source_label}  |  Rows: {len(df):,}  |  "
           f"{df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}")

# ---------------------------------------------------------------------------
# Summary KPIs
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg Daily Apprehensions", f"{df[COL_APPREHENDED].mean():.1f}")
c2.metric("Avg Daily Transfers", f"{df[COL_TRANSFERRED].mean():.1f}")
c3.metric("Avg Daily Discharges", f"{df[COL_DISCHARGED].mean():.1f}")
c4.metric("Avg Population in HHS Care", f"{df[COL_IN_HHS].mean():.1f}")

# 1. Active Caseload Trend
st.subheader("Active Caseload & Average Benchmark")
avg_caseload = df[COL_IN_HHS].mean()
fig_case, ax_case = plt.subplots(figsize=(12, 4.5))
ax_case.plot(df["Date"], df[COL_IN_HHS], label="Children in HHS Care",
             color="teal", linewidth=1.5)
ax_case.axhline(avg_caseload, color="red", linestyle="--",
                label=f"Average ({avg_caseload:,.0f})")
ax_case.set_title("UAC Program: Active Caseload Tracking")
ax_case.set_xlabel("Date")
ax_case.set_ylabel("Active Children in Care")
ax_case.legend()
ax_case.grid(True, linestyle="--", alpha=0.5)
fig_case.tight_layout()
st.pyplot(fig_case)
plt.close(fig_case)

# 2. Weekday vs Weekend Chart
st.subheader("Care Transition Patterns: Weekdays vs. Weekends")
week_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
              "Friday", "Saturday", "Sunday"]
pattern_df = (
    df.groupby(["Day_Num", "Day_Name"], as_index=False)
    .size()
    .rename(columns={"size": "Transition_Count"})
)
pattern_df["Day_Name"] = pd.Categorical(
    pattern_df["Day_Name"], categories=week_order, ordered=True)
pattern_df = pattern_df.sort_values("Day_Name")
pattern_df["Day_Type"] = np.where(
    pattern_df["Day_Num"] >= 5, "Weekend (Sat-Sun)", "Weekday (Mon-Fri)")

fig_wk = px.bar(
    pattern_df,
    x="Day_Name",
    y="Transition_Count",
    color="Day_Type",
    color_discrete_map={"Weekday (Mon-Fri)": "#1f77b4",
                        "Weekend (Sat-Sun)": "#ff7f0e"},
    labels={"Day_Name": "Day of Week", "Transition_Count": "Total Transitions",
            "Day_Type": "Schedule"},
    text_auto=True,
    title="Care Transition Patterns: Weekdays and Weekends",
    template="plotly_white",
)
st.plotly_chart(fig_wk, width="stretch")

# 3. Month-over-Month Averages
st.subheader("Month-over-Month Pipeline Averages")
mom_cols = [COL_APPREHENDED, COL_TRANSFERRED, COL_DISCHARGED]
mom_trends = df.groupby("YearMonth")[mom_cols].mean()
st.dataframe(mom_trends.tail(6).round(1), width="stretch")

fig_mom, ax_mom = plt.subplots(figsize=(12, 4.5))
mom_trends.plot(kind="bar", ax=ax_mom, width=0.8)
ax_mom.set_title("UAC Program: Month-over-Month Pipeline Averages")
ax_mom.set_xlabel("Month")
ax_mom.set_ylabel("Average Daily Count")
ax_mom.legend(["Apprehensions (CBP)", "Transfers to HHS",
              "Discharges (Sponsors)"])
ax_mom.grid(axis="y", linestyle="--", alpha=0.5)
plt.setp(ax_mom.get_xticklabels(), rotation=45, ha="right")
fig_mom.tight_layout()
st.pyplot(fig_mom)
plt.close(fig_mom)

# 4. Discharge Stability & Sudden Drops
st.subheader("Discharge Performance & Sudden Drops")
sudden_drops = df[df["Sudden_Reunification_Drop"]]
fig_disc, ax_disc = plt.subplots(figsize=(12, 4.5))
ax_disc.plot(df["Date"], df[COL_DISCHARGED], label="Daily Discharges",
             color="cornflowerblue", alpha=0.7)
ax_disc.plot(df["Date"], df["Discharge_Rolling_Mean"], label="7-Day Rolling Mean",
             color="darkblue", linewidth=2)
if not sudden_drops.empty:
    ax_disc.scatter(sudden_drops["Date"], sudden_drops[COL_DISCHARGED],
                    color="red", label="Sudden Drops", zorder=5)
ax_disc.set_title("UAC Program: Outcome Stability & Discharge Performance")
ax_disc.set_xlabel("Date")
ax_disc.set_ylabel("Number of Children Discharged")
ax_disc.legend()
ax_disc.grid(True, linestyle="--", alpha=0.5)
fig_disc.tight_layout()
st.pyplot(fig_disc)
plt.close(fig_disc)
