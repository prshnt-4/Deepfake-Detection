import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "outputs" / "reports" / "calibration"

STRATEGY_PATH = (
    REPORT_DIR
    / "strategy_comparison"
    / "strategy_selection.json"
)

ENTROPY_PATH = (
    REPORT_DIR
    / "entropy_threshold"
    / "entropy_threshold_config.json"
)

THRESHOLD_PATH = (
    REPORT_DIR
    / "calibrated_threshold.json"
)

CALIBRATOR_PATH = (
    ROOT
    / "models"
    / "calibration"
    / "platt_scaler.joblib"
)

OUTPUT_PATH = ROOT / "configs" / "inference_config.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    require(
        path.is_file(),
        f"Missing configuration: {path}"
    )

    with open(path) as file:
        return json.load(file)


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_sources(
    strategy,
    entropy,
    threshold
):
    require(
        strategy["selected_strategy"] == "fixed_entropy",
        "Unexpected selected strategy"
    )

    require(
        strategy["all_targets_met"] is True,
        "Strategy targets not satisfied"
    )

    require(
        entropy["target_accuracy_met"] is True,
        "Entropy accuracy target not satisfied"
    )

    for config in [
        strategy,
        entropy,
        threshold
    ]:
        require(
            config["test_subset_used"] is False,
            "Test subset usage detected"
        )

        require(
            config["model"] == "community_forensics",
            "Model configuration mismatch"
        )

        require(
            config["calibration_method"] == "platt",
            "Calibration configuration mismatch"
        )

        require(
            config["validation_images"]
            == strategy["validation_images"],
            "Validation count mismatch"
        )

    require(
        np.isclose(
            entropy["decision_threshold"],
            threshold["selected_threshold"],
            atol=1e-12,
            rtol=0
        ),
        "Decision threshold mismatch"
    )

    require(
        entropy["uncertainty_method"]
        == "predictive_entropy",
        "Uncertainty method mismatch"
    )

    require(
        entropy["entropy_log_base"] == 2,
        "Unexpected entropy logarithm base"
    )

    require(
        0 < entropy["decision_threshold"] < 1,
        "Invalid decision threshold"
    )

    require(
        0 <= entropy["entropy_threshold"] <= 1,
        "Invalid entropy threshold"
    )

    for metric in [
        "coverage",
        "selective_accuracy",
        "selective_risk",
        "remaining_errors"
    ]:
        require(
            np.isclose(
                strategy[metric],
                entropy["metrics"][metric],
                atol=1e-12,
                rtol=0
            ),
            f"Metric mismatch: {metric}"
        )

    require(
        strategy["coverage"]
        >= strategy["minimum_coverage"],
        "Coverage constraint violated"
    )

    require(
        strategy["selective_accuracy"]
        >= strategy["target_accuracy"],
        "Accuracy constraint violated"
    )

    require(
        CALIBRATOR_PATH.is_file(),
        "Platt calibration artifact missing"
    )


def build_config(
    strategy,
    entropy,
    threshold
):
    metrics = entropy["metrics"]

    return {
        "schema_version": "1.0.0",
        "configuration_version": "1.0.0",
        "status": "pending_held_out_test",
        "model": {
            "name": strategy["model"],
            "task": "binary_deepfake_detection",
            "labels": {
                "0": "REAL",
                "1": "FAKE"
            }
        },
        "calibration": {
            "enabled": True,
            "method": "platt",
            "artifact": str(
                CALIBRATOR_PATH.relative_to(ROOT)
            ),
            "artifact_sha256": calculate_sha256(
                CALIBRATOR_PATH
            )
        },
        "classification": {
            "strategy": "fixed_entropy",
            "decision_threshold": float(
                threshold["selected_threshold"]
            ),
            "positive_class": "FAKE",
            "negative_class": "REAL",
            "abstention_class": "INCONCLUSIVE",
            "labels": {
                "-1": "INCONCLUSIVE",
                "0": "REAL",
                "1": "FAKE"
            }
        },
        "uncertainty": {
            "enabled": True,
            "method": "predictive_entropy",
            "log_base": 2,
            "threshold": float(
                entropy["entropy_threshold"]
            ),
            "reject_operator": "greater_than",
            "minimum": 0.0,
            "maximum": 1.0
        },
        "decision_rules": {
            "priority": [
                "uncertainty",
                "binary_classification"
            ],
            "inconclusive": (
                "entropy > entropy_threshold"
            ),
            "real": (
                "entropy <= entropy_threshold "
                "and fake_probability < decision_threshold"
            ),
            "fake": (
                "entropy <= entropy_threshold "
                "and fake_probability >= decision_threshold"
            )
        },
        "validation": {
            "images": strategy["validation_images"],
            "minimum_coverage": strategy["minimum_coverage"],
            "target_accuracy": strategy["target_accuracy"],
            "coverage": metrics["coverage"],
            "selective_accuracy": metrics["selective_accuracy"],
            "selective_risk": metrics["selective_risk"],
            "overall_correct_rate": metrics["overall_correct_rate"],
            "overall_fake_detection_rate": metrics[
                "overall_fake_detection_rate"
            ],
            "accepted_images": metrics["accepted_images"],
            "inconclusive_images": metrics["inconclusive_images"],
            "remaining_errors": metrics["remaining_errors"],
            "error_capture_rate": entropy["error_capture_rate"],
            "all_targets_met": True
        },
        "evaluation": {
            "test_subset_used": False,
            "held_out_test_completed": False,
            "production_validated": False
        },
        "provenance": {
            "strategy_report": str(
                STRATEGY_PATH.relative_to(ROOT)
            ),
            "strategy_report_sha256": calculate_sha256(
                STRATEGY_PATH
            ),
            "entropy_report": str(
                ENTROPY_PATH.relative_to(ROOT)
            ),
            "entropy_report_sha256": calculate_sha256(
                ENTROPY_PATH
            ),
            "threshold_report": str(
                THRESHOLD_PATH.relative_to(ROOT)
            ),
            "threshold_report_sha256": calculate_sha256(
                THRESHOLD_PATH
            )
        }
    }


def export_config(config):
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as file:
        json.dump(
            config,
            file,
            indent=4,
            allow_nan=False
        )

    reconstructed = load_json(OUTPUT_PATH)

    require(
        reconstructed == config,
        "Configuration reconstruction failed"
    )


def main():
    print("=" * 70)
    print("INFERENCE CONFIGURATION EXPORT")
    print("=" * 70)

    strategy = load_json(STRATEGY_PATH)

    entropy = load_json(ENTROPY_PATH)

    threshold = load_json(THRESHOLD_PATH)

    validate_sources(
        strategy,
        entropy,
        threshold
    )

    print("Source Configuration Validation: PASSED")
    print("Calibration Artifact Check: PASSED")
    print("Strategy Consistency Check: PASSED")
    print("Validation Metrics Check: PASSED")
    print("Test Data Usage Check: PASSED")

    config = build_config(
        strategy,
        entropy,
        threshold
    )

    export_config(config)

    print("\n" + "=" * 70)
    print("EXPORTED INFERENCE CONFIGURATION")
    print("=" * 70)

    print(json.dumps(config, indent=4))

    print("\n" + "=" * 70)
    print("EXPORT SUMMARY")
    print("=" * 70)

    print("Model:", config["model"]["name"])
    print("Strategy:", config["classification"]["strategy"])

    print(
        "Decision Threshold:",
        config["classification"]["decision_threshold"]
    )

    print(
        "Entropy Threshold:",
        config["uncertainty"]["threshold"]
    )

    print(
        "Coverage:",
        config["validation"]["coverage"]
    )

    print(
        "Selective Accuracy:",
        config["validation"]["selective_accuracy"]
    )

    print(
        "Configuration Status:",
        config["status"]
    )

    print("Configuration Saved:", OUTPUT_PATH)

    print("\nINFERENCE CONFIGURATION EXPORT PASSED")


if __name__ == "__main__":
    main()