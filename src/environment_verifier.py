import os
import re
import json
import hashlib
import platform

from pathlib import Path
from importlib.metadata import distributions
from datetime import datetime, timezone

import torch

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from model_artifact_verifier import ModelArtifactVerifier


BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    BASE_DIR
    / "reproducibility"
    / "environment_manifest.json"
)

REPORT_PATH = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "reproducibility"
    / "environment_verification.json"
)

EXPECTED_ARTIFACTS = {
    "python_dependencies":
        "reproducibility/requirements-lock.txt",

    "conda_environment":
        "reproducibility/environment.yml",

    "conda_explicit_snapshot":
        "reproducibility/conda-explicit.txt",

    "system_metadata":
        "reproducibility/system_metadata.json",

    "model_artifact_configuration":
        "configs/model_artifacts.json",

    "inference_configuration":
        "configs/inference_config.json",

    "calibration_artifact":
        "models/calibration/platt_scaler.joblib"
}


class EnvironmentVerifier:

    def __init__(self, manifest_path=None):

        self.manifest_path = Path(
            manifest_path or MANIFEST_PATH
        )

        self.manifest = self.load_json(
            self.manifest_path
        )

        self.validate_manifest()

    @staticmethod
    def load_json(path):

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    @staticmethod
    def calculate_sha256(path):

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(chunk)

        return digest.hexdigest()

    def validate_manifest(self):

        required_sections = {
            "schema_version",
            "manifest_version",
            "hash_algorithm",
            "environment",
            "model",
            "inference",
            "source_control",
            "reproducibility_status",
            "artifact_count",
            "artifacts"
        }

        missing = required_sections - set(
            self.manifest
        )

        if missing:

            raise ValueError(
                f"Missing manifest sections: {sorted(missing)}"
            )

        if self.manifest["schema_version"] != "1.0.0":

            raise ValueError(
                "Unsupported manifest schema"
            )

        if self.manifest["manifest_version"] != "1.0.0":

            raise ValueError(
                "Unsupported manifest version"
            )

        if self.manifest["hash_algorithm"] != "sha256":

            raise ValueError(
                "Unsupported hash algorithm"
            )

        artifacts = self.manifest["artifacts"]

        if set(artifacts) != set(EXPECTED_ARTIFACTS):

            raise ValueError(
                "Unexpected manifest artifact set"
            )

        if self.manifest["artifact_count"] != len(
            EXPECTED_ARTIFACTS
        ):

            raise ValueError(
                "Invalid artifact count"
            )

        for name, artifact in artifacts.items():

            if artifact["path"] != EXPECTED_ARTIFACTS[name]:

                raise ValueError(
                    f"Invalid artifact path: {name}"
                )

            fingerprint = artifact["sha256"]

            if not isinstance(fingerprint, str):

                raise ValueError(
                    f"Invalid fingerprint type: {name}"
                )

            if not re.fullmatch(
                r"[a-f0-9]{64}",
                fingerprint
            ):

                raise ValueError(
                    f"Invalid SHA-256 fingerprint: {name}"
                )

            if (
                type(artifact["size_bytes"]) is not int
                or artifact["size_bytes"] <= 0
            ):

                raise ValueError(
                    f"Invalid artifact size: {name}"
                )

    def verify_artifacts(self):

        results = []

        for name, artifact in self.manifest[
            "artifacts"
        ].items():

            path = (
                BASE_DIR / artifact["path"]
            ).resolve()

            if not path.is_relative_to(
                BASE_DIR.resolve()
            ):

                raise ValueError(
                    f"Artifact outside project: {name}"
                )

            exists = path.is_file()

            actual_hash = (
                self.calculate_sha256(path)
                if exists
                else None
            )

            actual_size = (
                path.stat().st_size
                if exists
                else None
            )

            hash_matches = (
                actual_hash == artifact["sha256"]
            )

            size_matches = (
                actual_size == artifact["size_bytes"]
            )

            results.append({
                "artifact": name,
                "path": artifact["path"],
                "exists": exists,
                "expected_sha256": artifact["sha256"],
                "actual_sha256": actual_hash,
                "expected_size": artifact["size_bytes"],
                "actual_size": actual_size,
                "hash_matches": hash_matches,
                "size_matches": size_matches,
                "passed": (
                    exists
                    and hash_matches
                    and size_matches
                )
            })

        return {
            "total": len(results),
            "passed": sum(
                item["passed"]
                for item in results
            ),
            "success": all(
                item["passed"]
                for item in results
            ),
            "details": results
        }

    def read_dependency_snapshot(self):

        path = (
            BASE_DIR
            / EXPECTED_ARTIFACTS["python_dependencies"]
        )

        dependencies = {}

        for line in path.read_text(
            encoding="utf-8"
        ).splitlines():

            line = line.strip()

            if not line or line.startswith("#"):

                continue

            requirement = Requirement(line)

            specifiers = list(
                requirement.specifier
            )

            if (
                requirement.url is not None
                or requirement.marker is not None
                or len(specifiers) != 1
                or specifiers[0].operator != "=="
                or "*" in specifiers[0].version
            ):

                raise ValueError(
                    f"Invalid pinned dependency: {line}"
                )

            name = canonicalize_name(
                requirement.name
            )

            if name in dependencies:

                raise ValueError(
                    f"Duplicate dependency: {name}"
                )

            dependencies[name] = (
                specifiers[0].version
            )

        return dependencies

    def verify_dependencies(self):

        expected = self.read_dependency_snapshot()

        installed = {
            canonicalize_name(
                distribution.metadata["Name"]
            ): distribution.version

            for distribution in distributions()
        }

        missing = sorted(
            set(expected) - set(installed)
        )

        unexpected = sorted(
            set(installed) - set(expected)
        )

        mismatches = []

        for name in sorted(
            expected.keys() & installed.keys()
        ):

            if expected[name] != installed[name]:

                mismatches.append({
                    "package": name,
                    "expected": expected[name],
                    "installed": installed[name]
                })

        count_matches = (
            len(expected)
            == self.manifest["environment"]
            ["python_dependency_count"]
        )

        return {
            "expected_packages": len(expected),
            "installed_packages": len(installed),
            "matching_packages": (
                len(expected)
                - len(missing)
                - len(mismatches)
            ),
            "missing_packages": missing,
            "unexpected_packages": unexpected,
            "version_mismatches": mismatches,
            "snapshot_count_matches": count_matches,
            "success": (
                not missing
                and not unexpected
                and not mismatches
                and count_matches
            )
        }

    @staticmethod
    def selected_device():

        if torch.cuda.is_available():

            return "cuda"

        if torch.backends.mps.is_available():

            return "mps"

        return "cpu"

    def verify_runtime(self):

        expected = self.manifest["environment"]

        actual = {
            "name": os.environ.get(
                "CONDA_DEFAULT_ENV"
            ),
            "python_version": platform.python_version(),
            "pytorch_version": str(torch.__version__),
            "operating_system": platform.system(),
            "architecture": platform.machine(),
            "device": self.selected_device()
        }

        metadata = self.load_json(
            BASE_DIR
            / EXPECTED_ARTIFACTS["system_metadata"]
        )

        expected_numerical = metadata[
            "numerical_settings"
        ]

        actual_numerical = {
            "default_dtype": str(
                torch.get_default_dtype()
            ),
            "torch_num_threads": (
                torch.get_num_threads()
            ),
            "torch_num_interop_threads": (
                torch.get_num_interop_threads()
            ),
            "deterministic_algorithms_enabled": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "float32_matmul_precision": (
                torch.get_float32_matmul_precision()
            )
        }

        checks = []

        for name, value in actual.items():

            checks.append({
                "field": name,
                "expected": expected[name],
                "actual": value,
                "passed": expected[name] == value
            })

        for name, value in actual_numerical.items():

            checks.append({
                "field": name,
                "expected": expected_numerical[name],
                "actual": value,
                "passed": (
                    expected_numerical[name] == value
                )
            })

        return {
            "total": len(checks),
            "passed": sum(
                item["passed"]
                for item in checks
            ),
            "success": all(
                item["passed"]
                for item in checks
            ),
            "details": checks
        }

    def verify_configurations(self):

        model_config = self.load_json(
            BASE_DIR
            / EXPECTED_ARTIFACTS[
                "model_artifact_configuration"
            ]
        )

        inference_config = self.load_json(
            BASE_DIR
            / EXPECTED_ARTIFACTS[
                "inference_configuration"
            ]
        )

        expected_model = self.manifest["model"]

        expected_inference = self.manifest["inference"]

        actual_model = {
            "model_key": model_config["model_key"],
            "model_id": model_config["model_id"],
            "model_revision": model_config[
                "model_revision"
            ],
            "weight_format": model_config[
                "weight_format"
            ],
            "model_artifact_count": len(
                model_config["artifacts"]
            )
        }

        actual_inference = {
            "configuration_version": inference_config[
                "configuration_version"
            ],
            "calibration_method": inference_config[
                "calibration"
            ]["method"],
            "classification_strategy": inference_config[
                "classification"
            ]["strategy"],
            "decision_threshold": inference_config[
                "classification"
            ]["decision_threshold"],
            "entropy_threshold": inference_config[
                "uncertainty"
            ]["threshold"],
            "production_validated": inference_config[
                "evaluation"
            ]["production_validated"]
        }

        checks = []

        for expected, actual in [
            (expected_model, actual_model),
            (expected_inference, actual_inference)
        ]:

            for name, value in actual.items():

                checks.append({
                    "field": name,
                    "expected": expected[name],
                    "actual": value,
                    "passed": expected[name] == value
                })

        checks.append({
            "field": "calibration_artifact_sha256",
            "expected": inference_config[
                "calibration"
            ]["artifact_sha256"],
            "actual": self.manifest["artifacts"][
                "calibration_artifact"
            ]["sha256"],
            "passed": (
                inference_config["calibration"]
                ["artifact_sha256"]
                == self.manifest["artifacts"]
                ["calibration_artifact"]["sha256"]
            )
        })

        checks.append({
            "field": "calibration_artifact_path",
            "expected": EXPECTED_ARTIFACTS[
                "calibration_artifact"
            ],
            "actual": inference_config[
                "calibration"
            ]["artifact"],
            "passed": (
                inference_config["calibration"]["artifact"]
                == EXPECTED_ARTIFACTS["calibration_artifact"]
            )
        })

        checks.append({
            "field": "inference_model_key",
            "expected": model_config["model_key"],
            "actual": inference_config["model"]["name"],
            "passed": (
                model_config["model_key"]
                == inference_config["model"]["name"]
            )
        })

        checks.append({
            "field": "test_subset_used",
            "expected": False,
            "actual": inference_config[
                "evaluation"
            ]["test_subset_used"],
            "passed": (
                inference_config["evaluation"]
                ["test_subset_used"] is False
            )
        })

        return {
            "total": len(checks),
            "passed": sum(
                item["passed"]
                for item in checks
            ),
            "success": all(
                item["passed"]
                for item in checks
            ),
            "details": checks
        }

    def verify_model_artifacts(self):

        verifier = ModelArtifactVerifier()

        report = verifier.verify_all(
            local_files_only=True
        )

        return {
            "total": report["total_artifacts"],
            "passed": report["verified_artifacts"],
            "success": report["integrity_verified"],
            "details": report
        }

    def verify_all(self):

        checks = {}

        checks["artifact_integrity"] = (
            self.verify_artifacts()
        )

        if checks["artifact_integrity"]["success"]:

            operations = {
                "python_dependencies":
                    self.verify_dependencies,

                "runtime_environment":
                    self.verify_runtime,

                "configuration_consistency":
                    self.verify_configurations,

                "model_artifact_integrity":
                    self.verify_model_artifacts
            }

            for name, operation in operations.items():

                try:

                    checks[name] = operation()

                except Exception as error:

                    checks[name] = {
                        "success": False,
                        "error_type": type(error).__name__,
                        "error": str(error)
                    }

        else:

            for name in [
                "python_dependencies",
                "runtime_environment",
                "configuration_consistency",
                "model_artifact_integrity"
            ]:

                checks[name] = {
                    "success": False,
                    "skipped": True,
                    "reason": "ARTIFACT_INTEGRITY_FAILED"
                }

        return {
            "schema_version": "1.0.0",
            "verified_at_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "manifest_version": self.manifest[
                "manifest_version"
            ],
            "total_checks": len(checks),
            "passed_checks": sum(
                item["success"]
                for item in checks.values()
            ),
            "environment_verified": all(
                item["success"]
                for item in checks.values()
            ),
            "checks": checks
        }

    def require_environment(self):

        report = self.verify_all()

        if not report["environment_verified"]:

            failed = [
                name
                for name, result
                in report["checks"].items()
                if not result["success"]
            ]

            raise RuntimeError(
                f"Environment verification failed: {failed}"
            )

        return report


def save_report(report):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )


if __name__ == "__main__":

    print("=" * 70)
    print("ENVIRONMENT REPRODUCIBILITY VERIFICATION")
    print("=" * 70)

    verifier = EnvironmentVerifier()

    report = verifier.verify_all()

    for name, result in report["checks"].items():

        status = (
            "PASS"
            if result["success"]
            else "FAIL"
        )

        print(f"{name:<35} {status}")

    save_report(report)

    print("\nTotal checks:", report["total_checks"])
    print("Passed checks:", report["passed_checks"])

    print(
        "Environment verified:",
        report["environment_verified"]
    )

    print("Report Saved:", REPORT_PATH)

    if not report["environment_verified"]:

        raise SystemExit(1)

    print(
        "\nENVIRONMENT REPRODUCIBILITY "
        "VERIFICATION PASSED"
    )