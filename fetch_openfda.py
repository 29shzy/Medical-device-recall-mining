import requests
import pandas as pd

print("Fetching live medical device recall records from openFDA API...")

url = "https://api.fda.gov/device/enforcement.json?limit=500"
response = requests.get(url, timeout=15)
response.raise_for_status()
results = response.json().get("results", [])

rows = []
for i, item in enumerate(results):
    # Map FDA Class I / II / III into our project's severity format
    raw_class = item.get("classification", "Class II")
    if "I" == raw_class.replace("Class ", "").strip():
        sev = "Class I (High)"
    elif "III" in raw_class:
        sev = "Class III (Low)"
    else:
        sev = "Class II (Moderate)"

    rows.append({
        "incident_id": item.get("recall_number", f"FDA-{1000+i}"),
        "event_date": pd.to_datetime(item.get("report_date", "20240101"), format="%Y%m%d", errors="coerce"),
        "exporter_raw": item.get("recalling_firm", "Unknown Firm"),
        "origin_country": item.get("country", "United States"),
        "device_class": raw_class,
        "severity_class": sev,
        "reason_text": item.get("reason_for_recall", "No reason provided")
    })

df = pd.DataFrame(rows).dropna(subset=["event_date", "reason_text"])
df.to_csv("data/raw/device_refusals.csv", index=False)
print(f"SUCCESS! Saved {len(df)} real FDA device records to data/raw/device_refusals.csv")