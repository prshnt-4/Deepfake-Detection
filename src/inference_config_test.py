import copy
import json
import tempfile

from pathlib import Path

from inference_config import InferenceConfig


def run_test(name, function, expected_error=None):

    try:

        function()

    except Exception as error:

        if expected_error is not None and isinstance(
            error,
            expected_error
        ):

            print(f"{name}: PASSED")

            return True

        print(f"{name}: FAILED")
        print("Error:", error)

        return False

    if expected_error is not None:

        print(f"{name}: FAILED")
        print("Expected exception was not raised")

        return False

    print(f"{name}: PASSED")

    return True


def validate_modified_config(original, modifier):

    data = copy.deepcopy(original)

    modifier(data)

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "inference_config.json"

        with open(path, "w") as file:

            json.dump(data, file, indent=4)

        return InferenceConfig(path)


def main():

    print("=" * 70)
    print("INFERENCE CONFIGURATION INTEGRITY TESTS")
    print("=" * 70)

    config = InferenceConfig()

    original = config.data

    tests = [
        (
            "Valid Configuration",
            lambda: InferenceConfig(),
            None
        ),
        (
            "Invalid Schema Version",
            lambda: validate_modified_config(
                original,
                lambda data: data.update(
                    {"schema_version": "9.0.0"}
                )
            ),
            ValueError
        ),
        (
            "Missing Configuration Section",
            lambda: validate_modified_config(
                original,
                lambda data: data.pop("uncertainty")
            ),
            ValueError
        ),
        (
            "Unsupported Model",
            lambda: validate_modified_config(
                original,
                lambda data: data["model"].update(
                    {"name": "unknown_model"}
                )
            ),
            ValueError
        ),
        (
            "Invalid Decision Threshold",
            lambda: validate_modified_config(
                original,
                lambda data: data["classification"].update(
                    {"decision_threshold": 1.5}
                )
            ),
            ValueError
        ),
        (
            "Invalid Entropy Threshold",
            lambda: validate_modified_config(
                original,
                lambda data: data["uncertainty"].update(
                    {"threshold": -0.5}
                )
            ),
            ValueError
        ),
        (
            "Unsupported Calibration Method",
            lambda: validate_modified_config(
                original,
                lambda data: data["calibration"].update(
                    {"method": "unknown"}
                )
            ),
            ValueError
        ),
        (
            "Invalid Artifact Fingerprint",
            lambda: validate_modified_config(
                original,
                lambda data: data["calibration"].update(
                    {"artifact_sha256": "0" * 64}
                )
            ),
            ValueError
        ),
        (
            "Missing Calibration Artifact",
            lambda: validate_modified_config(
                original,
                lambda data: data["calibration"].update(
                    {"artifact": "models/missing.joblib"}
                )
            ),
            FileNotFoundError
        ),
        (
            "Artifact Path Traversal",
            lambda: validate_modified_config(
                original,
                lambda data: data["calibration"].update(
                    {"artifact": "../outside.joblib"}
                )
            ),
            ValueError
        ),
        (
            "Unsupported Entropy Base",
            lambda: validate_modified_config(
                original,
                lambda data: data["uncertainty"].update(
                    {"log_base": 10}
                )
            ),
            ValueError
        ),
        (
            "Unsupported Classification Strategy",
            lambda: validate_modified_config(
                original,
                lambda data: data["classification"].update(
                    {"strategy": "unknown"}
                )
            ),
            ValueError
        ),
        (
            "Invalid Classification Labels",
            lambda: validate_modified_config(
                original,
                lambda data: data["classification"].update(
                    {"labels": {"0": "FAKE", "1": "REAL"}}
                )
            ),
            ValueError
        ),
        (
            "Invalid Rejection Operator",
            lambda: validate_modified_config(
                original,
                lambda data: data["uncertainty"].update(
                    {"reject_operator": "less_than"}
                )
            ),
            ValueError
        )
    ]

    results = [
        run_test(name, function, expected_error)
        for name, function, expected_error in tests
    ]

    passed = sum(results)

    failed = len(results) - passed

    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    print("Total Tests:", len(results))
    print("Passed:", passed)
    print("Failed:", failed)

    if failed:

        raise RuntimeError(
            "Configuration integrity tests failed"
        )

    print("\nCONFIGURATION INTEGRITY TESTS PASSED")


if __name__ == "__main__":

    main()