import numpy as np
import pandas as pd

np.random.seed(42)
n = 350

exporters = [
    "MediTech Precision Ltd", "Meditech Precision Limited", "MEDITECH PRECISION LTD.",
    "SinoCare Surgical Co", "Sinocare Surgical Corp",
    "BioPulse Diagnostics GmbH", "Apex Sterile Supplies", "NovaCath Medical Inc"
]
countries = {
    "MediTech Precision Ltd": "China", "Meditech Precision Limited": "China", "MEDITECH PRECISION LTD.": "China",
    "SinoCare Surgical Co": "China", "Sinocare Surgical Corp": "China",
    "BioPulse Diagnostics GmbH": "Germany", "Apex Sterile Supplies": "India", "NovaCath Medical Inc": "Mexico"
}
device_classes = ["Class I", "Class II", "Class III"]

failure_templates = [
    ("Labeling & UDI", "Device label lacks adequate directions for use and missing Unique Device Identifier barcode"),
    ("Labeling & UDI", "Misbranded medical device missing English language instructions and manufacturer address"),
    ("Unapproved Clearance", "Device appears to lack approved 510(k) premarket notification or PMA clearance"),
    ("Unapproved Clearance", "Unapproved Class II diagnostic kit imported without valid marketing authorization"),
    ("Sterility & Packaging", "Compromised sterile barrier seal on surgical catheter pouch risking microbial contamination"),
    ("Sterility & Packaging", "Incomplete ethylene oxide sterilization validation records for single-use syringes"),
    ("Hardware/Software Defect", "Battery voltage drop and firmware alarm failure in portable infusion pump"),
    ("Hardware/Software Defect", "Sensor calibration drift causing inaccurate blood glucose readings"),
]

exp_choice = np.random.choice(exporters, size=n)
template_idx = np.random.choice(len(failure_templates), size=n, p=[0.22, 0.18, 0.20, 0.12, 0.10, 0.08, 0.05, 0.05])

df = pd.DataFrame({
    "incident_id": [f"REF-{5000 + i}" for i in range(n)],
    "event_date": pd.date_range("2024-06-01", periods=n, freq="2D"),
    "exporter_raw": exp_choice,
    "origin_country": [countries[e] for e in exp_choice],
    "device_class": np.random.choice(device_classes, size=n, p=[0.30, 0.55, 0.15]),
    "severity_class": np.random.choice(["Class I (High)", "Class II (Moderate)", "Class III (Low)"], size=n, p=[0.18, 0.62, 0.20]),
    "reason_text": [failure_templates[i][1] for i in template_idx],
})

df.to_csv("data/raw/device_refusals.csv", index=False)
print("Saved data/raw/device_refusals.csv with", len(df), "rows.")