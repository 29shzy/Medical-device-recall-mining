# 🏥 Medical Device Recall & Refusal Pattern Mining
🔗 **Live Interactive Dashboard:** [Launch Streamlit App](https://medical-device-recall-mining-aqfh8racqhtwnrnfwnks4x.streamlit.app)

An end-to-end regulatory intelligence and NLP data science pipeline that ingests live U.S. FDA medical device enforcement/recall data, resolves noisy manufacturer names using fuzzy string matching, clusters unstructured failure descriptions into root-cause themes, and serves an interactive executive risk dashboard.

## 🚀 Key Capabilities
* **Live API Ingestion (`fetch_openfda.py`):** Pulls real-time medical device enforcement records from the openFDA API (`api.fda.gov/device/enforcement.json`), with a synthetic log generator (`make_device_logs.py`) for offline testing.
* **Fuzzy Entity Resolution (`mine_patterns.py`):** Standardizes and deduplicates fragmented manufacturer names (e.g., merging legal suffixes and casing variants) using `RapidFuzz` (`token_sort_ratio`).
* **Unsupervised Root-Cause Clustering (`mine_patterns.py`):** Vectorizes unstructured recall descriptions with TF-IDF (1–2 n-grams) and applies K-Means clustering to surface dominant failure modes (sterility issues, labeling/expiration errors, connector/device defects).
* **Composite Risk Scoring & Visual Analytics (`risk_and_visuals.py`):** Weights incidents by FDA recall classification (Class I/II/III) and device class to rank high-risk suppliers and generate Pareto and heatmap charts.
* **Interactive Web Dashboard (`app.py`):** Built with Streamlit to filter incidents by country and severity, inspect the supplier risk leaderboard, and search raw regulatory records.

## 🛠️ How to Run Locally
```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the end-to-end pipeline
python fetch_openfda.py
python mine_patterns.py
python risk_and_visuals.py

# 4. Launch the interactive dashboard
streamlit run app.py
