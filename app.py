import streamlit as st
import pandas as pd

st.set_page_config(page_title="Medical Device Recall & Refusal Intelligence", layout="wide")

st.title("🏥 Medical Device Recall & Refusal Pattern Mining")
st.markdown("End-to-end NLP clustering, fuzzy entity resolution, and supplier risk scoring on live FDA device enforcement data.")

# Load processed datasets
df = pd.read_csv("data/processed/device_patterns_scored.csv", parse_dates=["event_date"])
leaderboard = pd.read_csv("data/processed/exporter_risk_leaderboard.csv")

# Sidebar Filters
st.sidebar.header("Filter Regulatory Records")
countries = ["All"] + sorted(df["origin_country"].dropna().unique().tolist())
selected_country = st.sidebar.selectbox("Origin Country", countries)

severities = ["All"] + sorted(df["severity_class"].dropna().unique().tolist())
selected_sev = st.sidebar.selectbox("Severity Classification", severities)

filtered_df = df.copy()
if selected_country != "All":
    filtered_df = filtered_df[filtered_df["origin_country"] == selected_country]
if selected_sev != "All":
    filtered_df = filtered_df[filtered_df["severity_class"] == selected_sev]

# Top KPI Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Incidents", len(filtered_df))
col2.metric("Unique Manufacturers", filtered_df["exporter_canonical"].nunique())
col3.metric("Class I (High Severity)", int((filtered_df["severity_class"] == "Class I (High)").sum()))
col4.metric("Failure Mode Clusters", filtered_df["failure_theme"].nunique())

st.divider()

# Charts & Leaderboard Tabs
tab1, tab2, tab3 = st.tabs(["📊 Root-Cause Clusters & Pareto", "🏆 Supplier Risk Leaderboard", "🔍 Raw Incident Explorer"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Discovered Failure Mode Clusters")
        theme_counts = filtered_df["failure_theme"].value_counts().reset_index()
        theme_counts.columns = ["Failure Theme", "Incident Count"]
        st.dataframe(theme_counts, use_container_width=True, hide_index=True)
    with c2:
        st.subheader("Pareto Analysis Chart")
        st.image("data/processed/charts/pareto_failure_modes.png", use_container_width=True)

with tab2:
    st.subheader("Top Flagged Manufacturers (After RapidFuzz Deduplication)")
    st.dataframe(leaderboard.head(20), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Search & Inspect Individual FDA Records")
    search = st.text_input("Search recall description or manufacturer name:")
    view_df = filtered_df
    if search:
        view_df = view_df[
            view_df["reason_text"].str.contains(search, case=False, na=False) |
            view_df["exporter_canonical"].str.contains(search, case=False, na=False)
        ]
    st.dataframe(
        view_df[["incident_id", "event_date", "exporter_canonical", "origin_country", "severity_class", "failure_theme", "reason_text"]].head(100),
        use_container_width=True,
        hide_index=True
    )