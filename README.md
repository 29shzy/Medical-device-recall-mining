\# 🏥 Medical Device Recall \& Refusal Pattern Mining



An end-to-end regulatory intelligence and NLP data science pipeline that ingests live U.S. FDA medical device enforcement/recall data, resolves noisy manufacturer names using fuzzy string matching, clusters unstructured failure descriptions into root-cause themes, and serves an interactive executive risk dashboard.



\## 🚀 Key Capabilities

\* \*\*Live API Ingestion (`src/fetch\_openfda.py`):\*\* Pulls real-time medical device enforcement records from the openFDA API (`api.fda.gov/device/enforcement.json`), with a synthetic log generator (`src/make\_device\_logs.py`) for offline testing.

\* \*\*Fuzzy Entity Resolution (`src/mine\_patterns.py`):\*\* Standardizes and deduplicates fragmented manufacturer names (e.g., merging legal suffixes and casing variants) using `RapidFuzz` (`token\_sort\_ratio`).

\* \*\*Unsupervised Root-Cause Clustering (`src/mine\_patterns.py`):\*\* Vectorizes unstructured recall descriptions with TF-IDF (1–2 n-grams) and applies K-Means clustering to surface dominant failure modes (sterility issues, labeling/expiration errors, connector/device defects).

\* \*\*Composite Risk Scoring \& Visual Analytics (`src/risk\_and\_visuals.py`):\*\* Weights incidents by FDA recall classification (Class I/II/III) and device class to rank high-risk suppliers and generate Pareto and heatmap charts.

\* \*\*Interactive Web Dashboard (`src/app.py`):\*\* Built with Streamlit to filter incidents by country and severity, inspect the supplier risk leaderboard, and search raw regulatory records.



\## 📂 Project Structure

```text

device-refusal-mining/

├── data/

│   ├── raw/                  # Raw API / synthetic device logs

│   └── processed/            # Scored datasets, risk leaderboard \& PNG charts

├── src/

│   ├── fetch\_openfda.py      # Live openFDA API ingestion

│   ├── make\_device\_logs.py   # Synthetic dataset generator

│   ├── mine\_patterns.py      # RapidFuzz entity resolution + TF-IDF/K-Means

│   ├── risk\_and\_visuals.py   # Risk-scoring model + Pareto \& heatmap visuals

│   └── app.py                # Interactive Streamlit web dashboard

├── requirements.txt

└── README.md

