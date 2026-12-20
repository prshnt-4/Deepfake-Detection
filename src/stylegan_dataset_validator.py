import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

DATA_DIR = BASE_DIR / "data" / "evaluation" / "stylegan"

MANIFEST_PATH = REPORT_DIR / "stylegan_dataset_manifest.csv"

PREVIOUS_MANIFEST = REPORT_DIR / "validated_dataset_manifest.csv"

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(MANIFEST_PATH)

df = pd.read_csv(MANIFEST_PATH)

records = []
failures = []
seen_hashes = set()
seen_pixels = set()
previous_hashes = set()
previous_pixels = set()

if not PREVIOUS_MANIFEST.exists():
    raise FileNotFoundError(PREVIOUS_MANIFEST)

previous = pd.read_csv(PREVIOUS_MANIFEST)

for _, row in previous.iterrows():

    path = BASE_DIR / row["local_path"]

    previous_hashes.add(
        hashlib.sha256(path.read_bytes()).hexdigest()
    )

    with Image.open(path) as source:

        image = source.convert("RGB")

        previous_pixels.add(
            hashlib.sha256(image.tobytes()).hexdigest()
        )

print("=" * 70)
print("STYLEGAN DATASET VALIDATION")
print("=" * 70)

print("Manifest Records:", len(df))
print("Previous Dataset Images:", len(previous))

for index, row in df.iterrows():

    try:

        path = BASE_DIR / row["local_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        label = str(row["label"]).lower()

        numeric_label = int(row["numeric_label"])

        if label not in {"real", "fake"}:
            raise ValueError("Invalid label")

        expected_label = 0 if label == "real" else 1

        if numeric_label != expected_label:
            raise ValueError("Label mismatch")

        if path.parent.resolve() != (DATA_DIR / label).resolve():
            raise ValueError("Folder and label mismatch")

        file_bytes = path.read_bytes()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if file_hash != row["sha256"]:
            raise ValueError("File hash mismatch")

        if len(file_bytes) != int(row["file_size_bytes"]):
            raise ValueError("File size mismatch")

        with Image.open(path) as source:
            source.verify()

        with Image.open(path) as source:

            image_format = source.format

            image_mode = source.mode

            width, height = source.size

            image = source.convert("RGB")

            image.load()

        pixel_hash = hashlib.sha256(
            image.tobytes()
        ).hexdigest()

        if pixel_hash != row["pixel_sha256"]:
            raise ValueError("Pixel hash mismatch")

        if file_hash in seen_hashes:
            raise ValueError("Duplicate file hash")

        if pixel_hash in seen_pixels:
            raise ValueError("Duplicate pixel hash")

        if file_hash in previous_hashes:
            raise ValueError("Previous dataset file overlap")

        if pixel_hash in previous_pixels:
            raise ValueError("Previous dataset pixel overlap")

        if width != int(row["width"]):
            raise ValueError("Width mismatch")

        if height != int(row["height"]):
            raise ValueError("Height mismatch")

        if image_format != "PNG":
            raise ValueError("Unexpected image format")

        if image_mode != "RGB":
            raise ValueError("Unexpected image mode")

        seen_hashes.add(file_hash)

        seen_pixels.add(pixel_hash)

        record = row.to_dict()

        record.update({
            "verified_width": width,
            "verified_height": height,
            "verified_format": image_format,
            "verified_mode": image_mode,
            "verified_sha256": file_hash,
            "verified_pixel_sha256": pixel_hash,
            "validation_status": "VALID"
        })

        records.append(record)

        if (index + 1) % 50 == 0:

            print(
                f"[{index + 1}/{len(df)}] "
                f"Valid: {len(records)} | "
                f"Invalid: {len(failures)}"
            )

    except Exception as error:

        failures.append({
            "filename": str(row["filename"]),
            "error": str(error)
        })

        print("FAILED:", row["filename"], error)

validated = pd.DataFrame(records)

with open(
    REPORT_DIR / "stylegan_validation_failures.json",
    "w"
) as file:

    json.dump(failures, file, indent=4)

if validated.empty:
    raise RuntimeError("No valid images found")

validated.to_csv(
    REPORT_DIR / "stylegan_validated_manifest.csv",
    index=False
)

real_count = int(
    (validated["label"] == "real").sum()
)

fake_count = int(
    (validated["label"] == "fake").sum()
)

total_size = validated[
    "file_size_bytes"
].sum() / 1024**2

summary = {
    "total_records": len(df),
    "valid_images": len(validated),
    "invalid_images": len(failures),
    "real_images": real_count,
    "fake_images": fake_count,
    "unique_file_hashes": len(seen_hashes),
    "unique_pixel_hashes": len(seen_pixels),
    "previous_dataset_images": len(previous),
    "cross_dataset_file_overlap": len(
        seen_hashes & previous_hashes
    ),
    "cross_dataset_pixel_overlap": len(
        seen_pixels & previous_pixels
    ),
    "dataset_size_mib": float(total_size),
    "average_width": float(
        validated["verified_width"].mean()
    ),
    "average_height": float(
        validated["verified_height"].mean()
    )
}

with open(
    REPORT_DIR / "stylegan_validation_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

print(validated["label"].value_counts())

print("\nIMAGE RESOLUTIONS")

print(
    validated.groupby([
        "verified_width",
        "verified_height"
    ]).size()
)

print("\nIMAGE FORMATS")

print(validated["verified_format"].value_counts())

print("\nIMAGE MODES")

print(validated["verified_mode"].value_counts())

print("\n" + "=" * 70)
print("STYLEGAN DATASET VALIDATION SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

assert len(df) == 400
assert len(validated) == 400
assert real_count == 200
assert fake_count == 200
assert len(seen_hashes) == 400
assert len(seen_pixels) == 400
assert not failures
assert not seen_hashes.intersection(previous_hashes)
assert not seen_pixels.intersection(previous_pixels)

print("\nReports Saved:", REPORT_DIR)

print("\nSTYLEGAN DATASET VALIDATION TEST PASSED")