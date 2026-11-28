import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure output directory exists
os.makedirs("data/processed/charts", exist_ok=True)

# 1. Load scored dataset
df = pd.read_csv("data/processed/device_patterns_scored.csv", parse_dates=["event_date"])

# 2. Compute composite risk score per incident
severity_weights = {"Class I (High)": 5.0, "Class II (Moderate)": 2.5, "Class III (Low)": 1.0}
device_weights = {"Class III": 2.0, "Class II": 1.3, "Class I": 1.0}

df["incident_risk_score"] = (
    df["severity_class"].map(severity_weights) * df["device_class"].map(device_weights)
)

# Aggregate Exporter Risk Leaderboard
risk_board = (
    df.groupby(["exporter_canonical", "origin_country"])
    .agg(
        total_incidents=("incident_id", "count"),
        class_1_high=("severity_class", lambda s: (s == "Class I (High)").sum()),
        avg_risk_score=("incident_risk_score", "mean"),
        cumulative_risk=("incident_risk_score", "sum"),
    )
    .sort_values("cumulative_risk", ascending=False)
    .reset_index()
)

risk_board.to_csv("data/processed/exporter_risk_leaderboard.csv", index=False)
print("=== Exporter Risk-Scoring Leaderboard ===")
print(risk_board.to_string(index=False))

# 3. Plot 1: Pareto Chart of Failure Themes
theme_counts = df["failure_theme"].value_counts()
cum_pct = theme_counts.cumsum() / theme_counts.sum() * 100

fig, ax1 = plt.subplots(figsize=(10, 5))
short_labels = [t.split(":")[0] for t in theme_counts.index]

ax1.bar(short_labels, theme_counts.values, color="#2b5c8f", alpha=0.85)
ax1.set_ylabel("Incident Count", color="#2b5c8f", fontweight="bold")
ax1.set_title("Pareto Analysis of Device Refusal Root-Cause Clusters", fontweight="bold")

ax2 = ax1.twinx()
ax2.plot(short_labels, cum_pct.values, color="#d9534f", marker="o", linewidth=2)
ax2.set_ylabel("Cumulative Percentage (%)", color="#d9534f", fontweight="bold")
ax2.set_ylim(0, 110)

plt.tight_layout()
plt.savefig("data/processed/charts/pareto_failure_modes.png", dpi=150)
plt.close()

# 4. Plot 2: Heatmap of Exporter vs. Failure Theme
pivot = pd.crosstab(df["exporter_canonical"], df["failure_theme"].apply(lambda x: x.split(":")[0]))

plt.figure(figsize=(9, 5))
sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", cbar_kws={"label": "Refusal Count"})
plt.title("Exporter vs. Failure Mode Cluster Heatmap", fontweight="bold")
plt.xlabel("Root-Cause Cluster")
plt.ylabel("Canonical Exporter")
plt.tight_layout()
plt.savefig("data/processed/charts/exporter_failure_heatmap.png", dpi=150)
plt.close()

print("\nSaved charts to data/processed/charts/ and leaderboard to data/processed/exporter_risk_leaderboard.csv")