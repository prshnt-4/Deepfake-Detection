import json
import hashlib
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

MANIFEST_PATH = REPORT_DIR / "evaluation_dataset_manifest.csv"

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(MANIFEST_PATH)

df = pd.read_csv(MANIFEST_PATH)

valid_records = []
invalid_records = []
seen_hashes = set()

print("=" * 70)
print("DEEPFAKE DATASET VALIDATION")
print("=" * 70)

print("Manifest Records:", len(df))

for _, row in df.iterrows():

    try:

        path = BASE_DIR / row["local_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        if row["label"] not in ["real", "fake"]:
            raise ValueError("Invalid class label")

        expected_label = 0 if row["label"] == "real" else 1

        if row["numeric_label"] != expected_label:
            raise ValueError("Numeric label mismatch")

        if path.parent.name != row["label"]:
            raise ValueError("Folder label mismatch")

        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:

            image.load()

            width, height = image.size

            mode = image.mode

            image_format = image.format

        if width != row["width"] or height != row["height"]:
            raise ValueError("Image dimension mismatch")

        current_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if current_hash != row["sha256"]:
            raise ValueError("SHA-256 mismatch")

        if current_hash in seen_hashes:
            raise ValueError("Duplicate image")

        seen_hashes.add(current_hash)

        record = row.to_dict()

        record.update({
            "verified_width": width,
            "verified_height": height,
            "image_mode": mode,
            "verified_format": image_format,
            "file_size_kb": path.stat().st_size / 1024,
            "validation": "PASSED"
        })

        valid_records.append(record)

    except Exception as error:

        invalid_records.append({
            "filename": row["filename"],
            "local_path": row["local_path"],
            "error": str(error)
        })

        print("INVALID:", row["filename"], error)

valid_df = pd.DataFrame(valid_records)

if valid_df.empty:
    raise RuntimeError("No valid images found")

valid_df.to_csv(
    REPORT_DIR / "validated_dataset_manifest.csv",
    index=False
)

with open(
    REPORT_DIR / "dataset_validation_errors.json",
    "w"
) as file:

    json.dump(invalid_records, file, indent=4)

class_counts = valid_df["label"].value_counts()

resolution_counts = (
    valid_df.groupby([
        "verified_width",
        "verified_height"
    ])
    .size()
    .sort_values(ascending=False)
)

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

print(class_counts.to_string())

print("\nIMAGE RESOLUTIONS")

print(resolution_counts.to_string())

print("\nIMAGE MODES")

print(
    valid_df["image_mode"]
    .value_counts()
    .to_string()
)

print("\nIMAGE FORMATS")

print(
    valid_df["verified_format"]
    .value_counts()
    .to_string()
)

total_size = valid_df["file_size_kb"].sum() / 1024

summary = {
    "total_records": len(df),
    "valid_images": len(valid_df),
    "invalid_images": len(invalid_records),
    "unique_hashes": len(seen_hashes),
    "real_images": int(class_counts.get("real", 0)),
    "fake_images": int(class_counts.get("fake", 0)),
    "dataset_size_mib": float(total_size),
    "average_width": float(
        valid_df["verified_width"].mean()
    ),
    "average_height": float(
        valid_df["verified_height"].mean()
    )
}

with open(
    REPORT_DIR / "dataset_validation_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    class_counts.index,
    class_counts.values
)

ax.bar_label(bars, padding=3)

ax.set_title("Evaluation Dataset Class Distribution")
ax.set_xlabel("Class")
ax.set_ylabel("Number of Images")
ax.set_ylim(0, max(class_counts.values) * 1.2)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "dataset_class_distribution.png",
    dpi=150
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    valid_df["file_size_kb"],
    bins=20
)

ax.set_title("Dataset Image File Size Distribution")
ax.set_xlabel("File Size (KiB)")
ax.set_ylabel("Number of Images")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "dataset_file_size_distribution.png",
    dpi=150
)

fig, axes = plt.subplots(
    2,
    5,
    figsize=(15, 7)
)

for row_index, label in enumerate(["real", "fake"]):

    samples = valid_df[
        valid_df["label"] == label
    ].head(5)

    for column_index, ax in enumerate(axes[row_index]):

        ax.axis("off")

        if column_index >= len(samples):
            continue

        sample = samples.iloc[column_index]

        with Image.open(
            BASE_DIR / sample["local_path"]
        ) as source:

            image = source.convert("RGB")

        ax.imshow(image)

        ax.set_title(label.upper())

fig.suptitle("Evaluation Dataset Sample Preview")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "dataset_sample_preview.png",
    dpi=150
)

print("\n" + "=" * 70)
print("DATASET VALIDATION SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

if (
    len(invalid_records) == 0
    and len(valid_df) == 200
    and summary["real_images"] == 100
    and summary["fake_images"] == 100
):

    print("\nDATASET VALIDATION TEST PASSED")

else:

    print("\nDATASET VALIDATION INCOMPLETE")

plt.show()
