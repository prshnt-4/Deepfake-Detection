from huggingface_hub import HfApi
from pathlib import Path
import json
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "Sowaiba01/Deepfake"

api = HfApi()

info = api.dataset_info(DATASET_ID)

files = api.list_repo_files(
    repo_id=DATASET_ID,
    repo_type="dataset",
    revision=info.sha
)

extensions = Counter(
    Path(file).suffix.lower()
    for file in files
)

folders = Counter(
    file.split("/")[0]
    for file in files
    if "/" in file
)

print("=" * 70)
print("DATASET FILE INSPECTION")
print("=" * 70)

print("Dataset:", DATASET_ID)
print("Revision:", info.sha)
print("Total Files:", len(files))

print("\nFILE EXTENSIONS")

for extension, count in extensions.most_common():
    print(extension or "No extension", ":", count)

print("\nTOP LEVEL FOLDERS")

for folder, count in folders.most_common():
    print(folder, ":", count)

print("\nFIRST 30 FILES")

for file in files[:30]:
    print(file)

image_files = [
    file for file in files
    if Path(file).suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".webp"
    }
]

archive_files = [
    file for file in files
    if Path(file).suffix.lower() in {
        ".zip", ".tar", ".gz", ".parquet"
    }
]

metadata_files = [
    file for file in files
    if Path(file).suffix.lower() in {
        ".json", ".csv", ".jsonl", ".md"
    }
]

print("\nIMAGE FILES:", len(image_files))

print("\nARCHIVE FILES")

for file in archive_files[:30]:
    print(file)

print("\nMETADATA FILES")

for file in metadata_files[:30]:
    print(file)

report = {
    "dataset_id": DATASET_ID,
    "revision": info.sha,
    "total_files": len(files),
    "extensions": dict(extensions),
    "folders": dict(folders),
    "image_files": image_files,
    "archive_files": archive_files,
    "metadata_files": metadata_files,
    "all_files": files
}

report_path = REPORT_DIR / "dataset_file_inspection.json"

with open(report_path, "w") as file:
    json.dump(report, file, indent=4)

print("\nReport Saved:", report_path)

assert files, "No dataset files found"

print("\nDATASET FILE INSPECTION TEST PASSED")