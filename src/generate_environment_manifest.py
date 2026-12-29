import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    BASE_DIR
    / "reproducibility"
    / "environment_manifest.json"
)

REQUIRED_ARTIFACTS = {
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


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def inspect_artifact(relative_path):

    path = (BASE_DIR / relative_path).resolve()

    if not path.is_relative_to(BASE_DIR.resolve()):

        raise ValueError(
            f"Artifact outside project: {relative_path}"
        )

    if not path.is_file():

        raise FileNotFoundError(
            f"Required artifact missing: {relative_path}"
        )

    if path.stat().st_size == 0:

        raise ValueError(
            f"Empty artifact: {relative_path}"
        )

    return {
        "path": relative_path,
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path)
    }


def inspect_python_dependencies():

    path = (
        BASE_DIR
        / REQUIRED_ARTIFACTS["python_dependencies"]
    )

    dependencies = {}

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line or line.startswith("#"):

            continue

        requirement = Requirement(line)

        specifiers = list(requirement.specifier)

        if (
            requirement.url is not None
            or requirement.marker is not None
            or len(specifiers) != 1
            or specifiers[0].operator != "=="
            or "*" in specifiers[0].version
        ):

            raise ValueError(
                f"Dependency is not exactly pinned: {line}"
            )

        name = canonicalize_name(
            requirement.name
        )

        if name in dependencies:

            raise ValueError(
                f"Duplicate dependency: {name}"
            )

        dependencies[name] = specifiers[0].version

    if not dependencies:

        raise ValueError(
            "No Python dependencies found"
        )

    return dependencies


def validate_configuration_consistency(
    model_config,
    inference_config,
    artifacts
):

    model_key = model_config["model_key"]

    inference_model = (
        inference_config["model"]["name"]
    )

    if model_key != inference_model:

        raise ValueError(
            "Model configuration mismatch"
        )

    expected_hash = (
        inference_config["calibration"]
        ["artifact_sha256"]
    )

    actual_hash = (
        artifacts["calibration_artifact"]
        ["sha256"]
    )

    if expected_hash != actual_hash:

        raise ValueError(
            "Calibration artifact fingerprint mismatch"
        )

    expected_path = (
        inference_config["calibration"]["artifact"]
    )

    if expected_path != REQUIRED_ARTIFACTS[
        "calibration_artifact"
    ]:

        raise ValueError(
            "Calibration artifact path mismatch"
        )

    if inference_config["evaluation"]["test_subset_used"]:

        raise ValueError(
            "Test subset already used in configuration"
        )


def generate_manifest():

    artifacts = {
        name: inspect_artifact(relative_path)

        for name, relative_path
        in REQUIRED_ARTIFACTS.items()
    }

    dependencies = inspect_python_dependencies()

    metadata = load_json(
        BASE_DIR
        / REQUIRED_ARTIFACTS["system_metadata"]
    )

    model_config = load_json(
        BASE_DIR
        / REQUIRED_ARTIFACTS[
            "model_artifact_configuration"
        ]
    )

    inference_config = load_json(
        BASE_DIR
        / REQUIRED_ARTIFACTS[
            "inference_configuration"
        ]
    )

    validate_configuration_consistency(
        model_config,
        inference_config,
        artifacts
    )

    return {
        "schema_version": "1.0.0",

        "manifest_version": "1.0.0",

        "generated_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "hash_algorithm": "sha256",

        "environment": {
            "name": metadata["runtime"][
                "conda_environment"
            ],
            "python_version": metadata["runtime"][
                "python_version"
            ],
            "pytorch_version": metadata["runtime"][
                "pytorch_version"
            ],
            "operating_system": metadata[
                "operating_system"
            ]["system"],
            "architecture": metadata["cpu"][
                "architecture"
            ],
            "device": metadata["accelerator"][
                "selected_device"
            ],
            "python_dependency_count": len(
                dependencies
            )
        },

        "model": {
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
        },

        "inference": {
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
        },

        "source_control": {
            "metadata_capture_commit": metadata[
                "git"
            ]["commit"],
            "working_tree_clean_at_capture": metadata[
                "git"
            ]["working_tree_clean"]
        },

        "reproducibility_status": {
            "dependency_snapshot_created": True,
            "environment_export_created": True,
            "system_metadata_created": True,
            "artifact_fingerprints_created": True,
            "fresh_environment_recreation_tested": False,
            "cross_platform_reproduction_tested": False,
            "bitwise_determinism_verified": False
        },

        "artifact_count": len(artifacts),

        "artifacts": artifacts
    }


def save_manifest(manifest):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            manifest,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    restored = load_json(OUTPUT_PATH)

    if restored != manifest:

        raise RuntimeError(
            "Manifest serialization verification failed"
        )


if __name__ == "__main__":

    print("=" * 70)
    print("ENVIRONMENT REPRODUCIBILITY MANIFEST")
    print("=" * 70)

    manifest = generate_manifest()

    save_manifest(manifest)

    print("\nENVIRONMENT")

    for key, value in manifest["environment"].items():

        print(f"{key}: {value}")

    print("\nARTIFACT FINGERPRINTS")

    for name, artifact in manifest["artifacts"].items():

        print(f"\n{name}")
        print("Path:", artifact["path"])
        print("Size:", artifact["size_bytes"], "bytes")
        print("SHA-256:", artifact["sha256"])

    print(
        "\nTotal Artifacts:",
        manifest["artifact_count"]
    )

    print("Manifest Saved:", OUTPUT_PATH)

    print(
        "\nENVIRONMENT MANIFEST GENERATION PASSED"
    )
    