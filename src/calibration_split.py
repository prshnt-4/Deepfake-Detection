from pathlib import Path

import json
import pandas as pd

from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

SPLIT_DIR = REPORT_DIR / "calibration"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

MODEL = "community_forensics"

predictions = pd.read_csv(
    REPORT_DIR / "cross_dataset_predictions.csv"
)

data = predictions[
    predictions["model"] == MODEL
].copy()

data = data.reset_index(drop=True)

assert len(data) == 600

assert data["sha256"].nunique() == 600

assert data["fake_score"].between(0, 1).all()

assert data["actual"].isin([0, 1]).all()

assert data["dataset"].isin([
    "deepguard",
    "stylegan"
]).all()

data["stratum"] = (
    data["dataset"].astype(str)
    + "_"
    + data["actual"].astype(str)
)

calibration, remaining = train_test_split(
    data,
    train_size=0.40,
    random_state=SEED,
    stratify=data["stratum"]
)

validation, test = train_test_split(
    remaining,
    test_size=0.50,
    random_state=SEED,
    stratify=remaining["stratum"]
)

calibration = calibration.copy()

validation = validation.copy()

test = test.copy()

calibration["split"] = "calibration"

validation["split"] = "validation"

test["split"] = "test"

splits = {
    "calibration": calibration,
    "validation": validation,
    "test": test
}

print("=" * 70)
print("CALIBRATION DATASET SPLITTING")
print("=" * 70)

print("Selected Model:", MODEL)
print("Total Images:", len(data))
print("Random Seed:", SEED)

summary = []

for name, subset in splits.items():

    print("\n" + "=" * 70)

    print(name.upper(), "SUBSET")

    print("=" * 70)

    print("Total Images:", len(subset))

    print(
        "Real Images:",
        int((subset["actual"] == 0).sum())
    )

    print(
        "Fake Images:",
        int((subset["actual"] == 1).sum())
    )

    print("\nDataset Distribution")

    distribution = pd.crosstab(
        subset["dataset"],
        subset["actual"]
    )

    print(distribution)

    subset.to_csv(
        SPLIT_DIR / f"{name}_predictions.csv",
        index=False
    )

    for dataset in ["deepguard", "stylegan"]:

        group = subset[
            subset["dataset"] == dataset
        ]

        summary.append({
            "split": name,
            "dataset": dataset,
            "total_images": len(group),
            "real_images": int(
                (group["actual"] == 0).sum()
            ),
            "fake_images": int(
                (group["actual"] == 1).sum()
            )
        })

calibration_hashes = set(
    calibration["sha256"]
)

validation_hashes = set(
    validation["sha256"]
)

test_hashes = set(
    test["sha256"]
)

calibration_validation_overlap = len(
    calibration_hashes & validation_hashes
)

calibration_test_overlap = len(
    calibration_hashes & test_hashes
)

validation_test_overlap = len(
    validation_hashes & test_hashes
)

combined = pd.concat(
    [calibration, validation, test],
    ignore_index=True
)

assert len(calibration) == 240

assert len(validation) == 180

assert len(test) == 180

assert len(combined) == 600

assert combined["sha256"].nunique() == 600

assert set(combined["sha256"]) == set(data["sha256"])

assert calibration_validation_overlap == 0

assert calibration_test_overlap == 0

assert validation_test_overlap == 0

for name, subset in splits.items():

    assert (
        subset["actual"].value_counts()[0]
        == subset["actual"].value_counts()[1]
    )

    assert subset["sha256"].is_unique

expected_counts = {
    "calibration": {
        "deepguard": 80,
        "stylegan": 160
    },
    "validation": {
        "deepguard": 60,
        "stylegan": 120
    },
    "test": {
        "deepguard": 60,
        "stylegan": 120
    }
}

for name, subset in splits.items():

    for dataset, count in expected_counts[name].items():

        group = subset[
            subset["dataset"] == dataset
        ]

        assert len(group) == count

        assert (group["actual"] == 0).sum() == count // 2

        assert (group["actual"] == 1).sum() == count // 2

summary_frame = pd.DataFrame(summary)

summary_frame.to_csv(
    SPLIT_DIR / "split_summary.csv",
    index=False
)

combined[
    ["sha256", "dataset", "actual", "split"]
].to_csv(
    SPLIT_DIR / "split_manifest.csv",
    index=False
)

report = {
    "model": MODEL,
    "seed": SEED,
    "total_images": len(data),
    "calibration_images": len(calibration),
    "validation_images": len(validation),
    "test_images": len(test),
    "calibration_validation_overlap":
        calibration_validation_overlap,
    "calibration_test_overlap":
        calibration_test_overlap,
    "validation_test_overlap":
        validation_test_overlap,
    "unique_images": int(
        combined["sha256"].nunique()
    ),
    "class_balance_verified": True,
    "dataset_balance_verified": True,
    "hash_overlap_verified": True
}

with open(
    SPLIT_DIR / "split_report.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("SPLIT DISTRIBUTION")
print("=" * 70)

print(
    summary_frame.to_string(index=False)
)

print("\n" + "=" * 70)
print("CALIBRATION SPLIT SUMMARY")
print("=" * 70)

for key, value in report.items():

    print(f"{key}: {value}")

print("\nReports Saved:", SPLIT_DIR)

print("\nCALIBRATION SPLIT TEST PASSED")