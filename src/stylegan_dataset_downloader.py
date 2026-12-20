import hashlib
import json
import time
from io import BytesIO
from pathlib import Path

import pandas as pd

from PIL import Image
from datasets import load_dataset
from huggingface_hub import HfApi

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_ID = "RajuFace/140k-Real-and-Fake-Faces"

SPLIT = "test"

SAMPLES_PER_CLASS = 200

SEED = 42

DATA_DIR = BASE_DIR / "data" / "evaluation" / "stylegan"

REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

for label in ["real", "fake"]:
    (DATA_DIR / label).mkdir(parents=True, exist_ok=True)

counts = {
    "real": 0,
    "fake": 0
}

records = []
failures = []
seen_hashes = set()
seen_pixels = set()

previous_manifest = (
    REPORT_DIR / "validated_dataset_manifest.csv"
)

if previous_manifest.exists():
    previous = pd.read_csv(previous_manifest)

    if "sha256" in previous.columns:
        seen_hashes.update(
            previous["sha256"].dropna().astype(str)
        )

    if "local_path" in previous.columns:
        for path in previous["local_path"]:

            with Image.open(BASE_DIR / path) as source:
                image = source.convert("RGB")

                pixel_hash = hashlib.sha256(
                    image.tobytes()
                ).hexdigest()

                seen_pixels.add(pixel_hash)

initial_hashes = len(seen_hashes)

print("=" * 70)
print("STYLEGAN EVALUATION DATASET PREPARATION")
print("=" * 70)

print("Dataset:", DATASET_ID)
print("Split:", SPLIT)
print("Target Real Images:", SAMPLES_PER_CLASS)
print("Target Fake Images:", SAMPLES_PER_CLASS)
print("Random Seed:", SEED)

start_time = time.perf_counter()

revision = HfApi().dataset_info(DATASET_ID).sha

dataset = load_dataset(
    DATASET_ID,
    split=SPLIT,
    revision=revision,
    streaming=True
)

print("Dataset Revision:", revision)
print("\nDataset Features:", dataset.features)

if dataset.features is None:
    raise RuntimeError("Dataset features unavailable")

required_fields = {"image", "label"}

if not required_fields.issubset(dataset.features.keys()):
    raise ValueError("Required dataset fields are missing")

label_feature = dataset.features["label"]

if list(label_feature.names) != ["real", "fake"]:
    raise ValueError(
        f"Unexpected label mapping: {label_feature.names}"
    )

dataset = dataset.shuffle(
    seed=SEED,
    buffer_size=200
)

scanned = 0
duplicates = 0

for index, row in enumerate(dataset):

    scanned += 1

    try:

        numeric_label = int(row["label"])

        if numeric_label not in [0, 1]:
            raise ValueError("Unexpected class label")

        label = (
            "real" if numeric_label == 0 else "fake"
        )

        if counts[label] >= SAMPLES_PER_CLASS:
            continue

        image = row["image"]

        if not isinstance(image, Image.Image):
            raise TypeError("Invalid image object")

        image = image.convert("RGB")

        buffer = BytesIO()

        image.save(
            buffer,
            format="PNG"
        )

        image_bytes = buffer.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        pixel_hash = hashlib.sha256(
            image.tobytes()
        ).hexdigest()

        if (
            image_hash in seen_hashes
            or pixel_hash in seen_pixels
        ):
            duplicates += 1
            continue

        number = counts[label] + 1

        filename = (
            f"stylegan_{label}_{number:04d}.png"
        )

        destination = DATA_DIR / label / filename

        destination.write_bytes(image_bytes)

        counts[label] += 1

        seen_hashes.add(image_hash)
        seen_pixels.add(pixel_hash)

        record = {
            "dataset": DATASET_ID,
            "dataset_revision": revision,
            "split": SPLIT,
            "sampling_seed": SEED,
            "stream_index": index,
            "filename": filename,
            "local_path": str(
                destination.relative_to(BASE_DIR)
            ),
            "label": label,
            "numeric_label": numeric_label,
            "source_type": (
                "FFHQ"
                if numeric_label == 0
                else "StyleGAN"
            ),
            "generator": row.get("generator"),
            "sha256": image_hash,
            "pixel_sha256": pixel_hash,
            "width": image.width,
            "height": image.height,
            "image_mode": image.mode,
            "file_size_bytes": len(image_bytes)
        }

        records.append(record)

        if (
            counts[label] % 20 == 0
            or counts[label] == SAMPLES_PER_CLASS
        ):

            print(
                f"Real: {counts['real']}/"
                f"{SAMPLES_PER_CLASS} | "
                f"Fake: {counts['fake']}/"
                f"{SAMPLES_PER_CLASS} | "
                f"Scanned: {scanned}"
            )

        if all(
            count >= SAMPLES_PER_CLASS
            for count in counts.values()
        ):
            break

    except Exception as error:

        failures.append({
            "stream_index": index,
            "error": str(error)
        })

        print(
            f"FAILED SAMPLE {index}: {error}"
        )

manifest = pd.DataFrame(records)

manifest_path = (
    REPORT_DIR / "stylegan_dataset_manifest.csv"
)

manifest.to_csv(
    manifest_path,
    index=False
)

with open(
    REPORT_DIR / "stylegan_download_failures.json",
    "w"
) as file:

    json.dump(
        failures,
        file,
        indent=4
    )

total_size = sum(
    record["file_size_bytes"]
    for record in records
)

summary = {
    "dataset": DATASET_ID,
    "dataset_revision": revision,
    "split": SPLIT,
    "random_seed": SEED,
    "real_images": counts["real"],
    "fake_images": counts["fake"],
    "total_images": len(records),
    "scanned_samples": scanned,
    "duplicate_images_skipped": duplicates,
    "failed_samples": len(failures),
    "unique_image_hashes": (
        len(seen_hashes) - initial_hashes
    ),
    "dataset_size_mib": total_size / 1024**2,
    "processing_seconds": (
        time.perf_counter() - start_time
    )
}

with open(
    REPORT_DIR / "stylegan_dataset_summary.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("STYLEGAN DATASET DOWNLOAD SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nManifest Saved:", manifest_path)

assert counts["real"] == SAMPLES_PER_CLASS
assert counts["fake"] == SAMPLES_PER_CLASS
assert len(manifest) == SAMPLES_PER_CLASS * 2
assert manifest["sha256"].is_unique
assert manifest["pixel_sha256"].is_unique

print("\nSTYLEGAN DATASET DOWNLOAD TEST PASSED")