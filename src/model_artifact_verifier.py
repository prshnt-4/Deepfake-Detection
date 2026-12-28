import json
import hashlib
import re

from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "model_artifacts.json"

EXPECTED_ARTIFACTS = {
    "model.safetensors",
    "config.json",
    "preprocessor_config.json"
}


class ModelArtifactVerifier:

    def __init__(self, config_path=None):

        self.config_path = (
            Path(config_path)
            if config_path is not None
            else CONFIG_PATH
        )

        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Artifact configuration not found: "
                f"{self.config_path}"
            )

        with open(self.config_path) as file:
            self.config = json.load(file)

        self.validate_config()

    def validate_config(self):

        required = {
            "schema_version",
            "model_key",
            "model_id",
            "model_revision",
            "weight_format",
            "hash_algorithm",
            "artifacts"
        }

        missing = required - set(self.config)

        if missing:
            raise ValueError(
                f"Missing configuration fields: {missing}"
            )

        if self.config["schema_version"] != "1.0.0":
            raise ValueError("Unsupported schema version")

        if self.config["model_key"] != "community_forensics":
            raise ValueError("Unsupported model key")

        if self.config["model_id"] != (
            "buildborderless/CommunityForensics-DeepfakeDet-ViT"
        ):
            raise ValueError("Unexpected model repository")

        if not re.fullmatch(
            r"[a-f0-9]{40}",
            self.config["model_revision"]
        ):
            raise ValueError("Invalid model revision")

        if self.config["weight_format"] != "safetensors":
            raise ValueError("Unsupported weight format")

        if self.config["hash_algorithm"] != "sha256":
            raise ValueError("Unsupported hash algorithm")

        artifacts = self.config["artifacts"]

        if set(artifacts) != EXPECTED_ARTIFACTS:
            raise ValueError("Unexpected artifact configuration")

        for filename, fingerprint in artifacts.items():

            if not isinstance(fingerprint, str):
                raise ValueError(
                    f"Invalid fingerprint: {filename}"
                )

            if not re.fullmatch(
                r"[a-f0-9]{64}",
                fingerprint
            ):
                raise ValueError(
                    f"Invalid SHA-256 fingerprint: {filename}"
                )

    @property
    def model_id(self):

        return self.config["model_id"]

    @property
    def model_revision(self):

        return self.config["model_revision"]

    @staticmethod
    def calculate_sha256(path):

        digest = hashlib.sha256()

        with open(path, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def resolve_artifact(
        self,
        filename,
        local_files_only=True
    ):

        if filename not in EXPECTED_ARTIFACTS:
            raise ValueError(
                f"Unsupported artifact: {filename}"
            )

        path = hf_hub_download(
            repo_id=self.model_id,
            filename=filename,
            revision=self.model_revision,
            local_files_only=local_files_only
        )

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {filename}"
            )

        return path

    def verify_artifact(
        self,
        filename,
        local_files_only=True
    ):

        path = self.resolve_artifact(
            filename,
            local_files_only
        )

        expected = self.config["artifacts"][filename]

        actual = self.calculate_sha256(path)

        return {
            "filename": filename,
            "size_bytes": path.stat().st_size,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "verified": actual == expected
        }

    def verify_all(self, local_files_only=True):

        results = []

        for filename in sorted(EXPECTED_ARTIFACTS):

            result = self.verify_artifact(
                filename,
                local_files_only
            )

            results.append(result)

        verified = sum(
            result["verified"]
            for result in results
        )

        return {
            "model_key": self.config["model_key"],
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "hash_algorithm": "sha256",
            "local_files_only": local_files_only,
            "total_artifacts": len(results),
            "verified_artifacts": verified,
            "failed_artifacts": len(results) - verified,
            "integrity_verified": verified == len(results),
            "artifacts": results
        }

    def require_integrity(self, local_files_only=True):

        report = self.verify_all(local_files_only)

        if not report["integrity_verified"]:

            failed = [
                result["filename"]
                for result in report["artifacts"]
                if not result["verified"]
            ]

            raise RuntimeError(
                f"Model artifact integrity failed: {failed}"
            )

        return report


if __name__ == "__main__":

    print("=" * 70)
    print("MODEL ARTIFACT INTEGRITY VERIFICATION")
    print("=" * 70)

    verifier = ModelArtifactVerifier()

    report = verifier.verify_all(
        local_files_only=True
    )

    print("Model:", report["model_id"])
    print("Revision:", report["model_revision"])
    print("Hash Algorithm:", report["hash_algorithm"])

    for artifact in report["artifacts"]:

        print("\n" + "=" * 70)
        print("Artifact:", artifact["filename"])
        print("Size:", artifact["size_bytes"], "bytes")
        print("Expected SHA-256:", artifact["expected_sha256"])
        print("Actual SHA-256:", artifact["actual_sha256"])

        print(
            "Integrity:",
            "PASSED" if artifact["verified"] else "FAILED"
        )

    output_dir = (
        ROOT
        / "outputs"
        / "reports"
        / "model_integrity"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "model_artifact_verification.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("ARTIFACT VERIFICATION SUMMARY")
    print("=" * 70)

    print("Total Artifacts:", report["total_artifacts"])
    print("Verified Artifacts:", report["verified_artifacts"])
    print("Failed Artifacts:", report["failed_artifacts"])
    print("Report Saved:", output_path)

    if not report["integrity_verified"]:
        raise RuntimeError("Model artifact verification failed")

    print("\nMODEL ARTIFACT INTEGRITY PASSED")