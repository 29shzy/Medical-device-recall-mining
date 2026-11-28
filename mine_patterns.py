import re
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Load data and clean missing text/names from real API records
df = pd.read_csv("data/raw/device_refusals.csv", parse_dates=["event_date"])
df["reason_text"] = df["reason_text"].fillna("No reason provided").astype(str)
df["exporter_raw"] = df["exporter_raw"].fillna("Unknown Firm").astype(str)

# 2. Clean & standardize exporter names via fuzzy matching
def basic_clean(name):
    name = name.upper()
    name = re.sub(r"\b(LTD|LIMITED|INC|CORP|CO|GMBH|LLC|LP)\b\.?", "", name)
    return re.sub(r"[^A-Z0-9 ]", "", name).strip()

df["exporter_clean"] = df["exporter_raw"].apply(basic_clean)
unique_names = df["exporter_clean"].unique().tolist()
canonical_map = {}

for name in unique_names:
    if name in canonical_map:
        continue
    matches = process.extract(name, unique_names, scorer=fuzz.token_sort_ratio, score_cutoff=85)
    for match_name, score, _ in matches:
        canonical_map[match_name] = name

df["exporter_canonical"] = df["exporter_clean"].map(canonical_map)

# 3. TF-IDF vectorization + Pure-NumPy K-Means clustering
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=300)
X_tfidf = vectorizer.fit_transform(df["reason_text"]).toarray()

def run_kmeans(X, k=4, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)]
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.array([
            X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return labels, centroids

k = 4
df["cluster_id"], centroids = run_kmeans(X_tfidf, k=k, seed=42)

# Extract top keywords per cluster to auto-label themes
terms = vectorizer.get_feature_names_out()
order_centroids = centroids.argsort()[:, ::-1]
cluster_labels = {}

for i in range(k):
    top_terms = ", ".join([terms[ind] for ind in order_centroids[i, :4]])
    cluster_labels[i] = f"Cluster {i}: {top_terms}"

df["failure_theme"] = df["cluster_id"].map(cluster_labels)

# 4. Summarize failure themes & top flagged exporters
df.to_csv("data/processed/device_patterns_scored.csv", index=False)

print("=== Discovered Failure Mode Clusters ===")
print(df["failure_theme"].value_counts().to_string())

print("\n=== Top 10 Exporters by Refusal/Recall Count (After Deduplication) ===")
summary = (
    df.groupby(["exporter_canonical", "origin_country"])
    .agg(total_refusals=("incident_id", "count"), high_severity=("severity_class", lambda s: (s == "Class I (High)").sum()))
    .sort_values("total_refusals", ascending=False)
    .head(10)
)
print(summary.to_string())