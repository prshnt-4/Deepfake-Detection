import json
import random
import shutil
import hashlib
import pandas as pd

from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"
DATA_DIR = BASE_DIR / "data" / "evaluation"

INSPECTION_PATH = REPORT_DIR / "dataset_file_inspection.json"

SAMPLES_PER_CLASS = 100
RANDOM_SEED = 42

with open(INSPECTION_PATH, "r") as file:
    inspection = json.load(file)

DATASET_ID = inspection["dataset_id"]
REVISION = inspection["revision"]

image_files = inspection["image_files"]

real_files = sorted([
    path for path in image_files
    if path.startswith("real/")
])

fake_files = sorted([
    path for path in image_files
    if path.startswith("fake/")
])

print("=" * 70)
print("DEEPFAKE DATASET DOWNLOADER")
print("=" * 70)

print("Dataset:", DATASET_ID)
print("Revision:", REVISION)
print("Available Real Images:", len(real_files))
print("Available Fake Images:", len(fake_files))
print("Samples Per Class:", SAMPLES_PER_CLASS)
print("Random Seed:", RANDOM_SEED)

if min(len(real_files), len(fake_files)) < SAMPLES_PER_CLASS:
    raise RuntimeError("Insufficient dataset images")

rng = random.Random(RANDOM_SEED)

selected_files = {
    "real": rng.sample(real_files, SAMPLES_PER_CLASS),
    "fake": rng.sample(fake_files, SAMPLES_PER_CLASS)
}

records = []
failures = []

seen_hashes = set()

for label, files in selected_files.items():

    output_dir = DATA_DIR / label

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nDownloading Class:", label.upper())

    for index, remote_path in enumerate(files, start=1):

        try:

            cached_path = hf_hub_download(
                repo_id=DATASET_ID,
                repo_type="dataset",
                filename=remote_path,
                revision=REVISION
            )

            cached_path = Path(cached_path)

            with Image.open(cached_path) as image:

                image.verify()

            with Image.open(cached_path) as image:

                width, height = image.size
                image_format = image.format

            file_hash = hashlib.sha256(
                cached_path.read_bytes()
            ).hexdigest()

            if file_hash in seen_hashes:
                raise ValueError("Duplicate image detected")

            filename = (
                f"deepguard_{label}_"
                f"{index:04d}{cached_path.suffix}"
            )

            destination = output_dir / filename

            shutil.copy2(
                cached_path,
                destination
            )

            seen_hashes.add(file_hash)

            records.append({
                "dataset": DATASET_ID,
                "revision": REVISION,
                "filename": filename,
                "source_path": remote_path,
                "local_path": str(
                    destination.relative_to(BASE_DIR)
                ),
                "label": label,
                "numeric_label": 0 if label == "real" else 1,
                "width": width,
                "height": height,
                "format": image_format,
                "sha256": file_hash
            })

            print(
                f"[{index}/{len(files)}] "
                f"{filename} | {width}x{height} | OK"
            )

        except Exception as error:

            failures.append({
                "label": label,
                "source_path": remote_path,
                "error": str(error)
            })

            print("FAILED:", remote_path, error)

df = pd.DataFrame(records)

manifest_path = REPORT_DIR / "evaluation_dataset_manifest.csv"

df.to_csv(
    manifest_path,
    index=False
)

failure_path = REPORT_DIR / "dataset_download_failures.json"

with open(failure_path, "w") as file:
    json.dump(failures, file, indent=4)

real_count = sum(
    record["label"] == "real"
    for record in records
)

fake_count = sum(
    record["label"] == "fake"
    for record in records
)

total_size = sum(
    (BASE_DIR / record["local_path"]).stat().st_size
    for record in records
)

print("\n" + "=" * 70)
print("DATASET DOWNLOAD SUMMARY")
print("=" * 70)

print("Real Images:", real_count)
print("Fake Images:", fake_count)
print("Total Images:", len(records))
print("Failed Downloads:", len(failures))
print("Unique Image Hashes:", len(seen_hashes))
print(f"Dataset Size: {total_size / 1024**2:.2f} MiB")
print("Manifest Saved:", manifest_path)

if (
    real_count == SAMPLES_PER_CLASS
    and fake_count == SAMPLES_PER_CLASS
    and not failures
):
    print("\nDATASET DOWNLOAD TEST PASSED")
else:
    print("\nDATASET DOWNLOAD INCOMPLETE")