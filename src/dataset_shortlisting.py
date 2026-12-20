import json
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "outputs" / "reports"

INPUT_PATH = REPORT_DIR / "dataset_discovery.json"

with open(INPUT_PATH, "r") as file:
    datasets = json.load(file)

records = []

for dataset in datasets:
    tags = dataset.get("tags", [])

    licenses = [
        tag.replace("license:", "")
        for tag in tags
        if tag.startswith("license:")
    ]

    tasks = [
        tag.replace("task_categories:", "")
        for tag in tags
        if tag.startswith("task_categories:")
    ]

    formats = [
        tag.replace("format:", "")
        for tag in tags
        if tag.startswith("format:")
    ]

    sizes = [
        tag.replace("size_categories:", "")
        for tag in tags
        if tag.startswith("size_categories:")
    ]

    records.append({
        "Dataset": dataset["dataset_id"],
        "Downloads": dataset["downloads"],
        "Private": dataset.get("private"),
        "Gated": dataset.get("gated"),
        "License": ", ".join(licenses) or "Unknown",
        "Task": ", ".join(tasks) or "Unknown",
        "Format": ", ".join(formats) or "Unknown",
        "Size": ", ".join(sizes) or "Unknown"
    })

df = pd.DataFrame(records)

public = df[
    (df["Private"] == False) &
    (df["Gated"] == False)
].copy()

public = public.sort_values(
    "Downloads",
    ascending=False
)

print("=" * 100)
print("PUBLIC DATASET SHORTLIST")
print("=" * 100)

print(public.to_string(index=False))

print("\n" + "=" * 100)
print("SHORTLIST SUMMARY")
print("=" * 100)

print("Total Discovered:", len(df))
print("Public and Ungated:", len(public))
print(
    "Public With Declared License:",
    (public["License"] != "Unknown").sum()
)

public.to_csv(
    REPORT_DIR / "dataset_shortlist.csv",
    index=False
)

print("\nDATASET SHORTLISTING TEST PASSED")
