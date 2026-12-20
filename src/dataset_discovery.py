from huggingface_hub import HfApi
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi()

SEARCH_TERMS = [
    "deepfake",
    "faceforensics",
    "celeb-df",
    "real-fake-faces",
    "ai-generated-faces",
    "140k-real-and-fake-faces"
]

discovered = {}

print("=" * 70)
print("DEEPFAKE DATASET DISCOVERY")
print("=" * 70)

for term in SEARCH_TERMS:

    print(f"\nSearching: {term}")

    try:

        datasets = api.list_datasets(
            search=term,
            sort="downloads",
            limit=10
        )

        for dataset in datasets:

            discovered[dataset.id] = {
                "dataset_id": dataset.id,
                "downloads": dataset.downloads or 0,
                "likes": dataset.likes or 0,
                "private": dataset.private,
                "gated": getattr(dataset, "gated", None),
                "tags": dataset.tags or []
            }

    except Exception as error:

        print(f"Search failed: {error}")

ranked = sorted(
    discovered.values(),
    key=lambda dataset: dataset["downloads"],
    reverse=True
)

print("\n" + "=" * 70)
print("DISCOVERED DATASETS")
print("=" * 70)

for index, dataset in enumerate(ranked[:20], start=1):

    licenses = [
        tag.replace("license:", "")
        for tag in dataset["tags"]
        if tag.startswith("license:")
    ]

    print(f"\nDataset {index}")
    print("Dataset ID:", dataset["dataset_id"])
    print("Downloads:", dataset["downloads"])
    print("Likes:", dataset["likes"])
    print("Private:", dataset["private"])
    print("Gated:", dataset["gated"])
    print("License:", licenses or "Not specified")

report_path = REPORT_DIR / "dataset_discovery.json"

with open(report_path, "w") as file:

    json.dump(ranked, file, indent=4)

print("\n" + "=" * 70)
print("DATASET DISCOVERY SUMMARY")
print("=" * 70)

print("Unique Datasets:", len(ranked))
print("Report Saved:", report_path)

assert ranked, "No datasets discovered"

print("\nDATASET DISCOVERY TEST PASSED")