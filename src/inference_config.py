import hashlib
import json
import math

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = (
    ROOT / "configs" / "inference_config.json"
)


class InferenceConfig:

    def __init__(self, config_path=None):

        self.config_path = (
            Path(config_path)
            if config_path is not None
            else DEFAULT_CONFIG_PATH
        )

        self.data = self.load()

        self.validate()

        self.verify_artifact_integrity()

    @staticmethod
    def require(condition, message):

        if not condition:
            raise ValueError(message)

    @staticmethod
    def calculate_sha256(path):

        digest = hashlib.sha256()

        with open(path, "rb") as file:

            for block in iter(
                lambda: file.read(65536),
                b""
            ):

                digest.update(block)

        return digest.hexdigest()

    def load(self):

        if not self.config_path.is_file():

            raise FileNotFoundError(
                f"Configuration not found: {self.config_path}"
            )

        with open(self.config_path) as file:

            return json.load(file)

    def validate(self):

        required_sections = [
            "schema_version",
            "configuration_version",
            "status",
            "model",
            "calibration",
            "classification",
            "uncertainty",
            "validation",
            "evaluation"
        ]

        for section in required_sections:

            self.require(
                section in self.data,
                f"Missing configuration section: {section}"
            )

        self.require(
            self.data["schema_version"] == "1.0.0",
            "Unsupported schema version"
        )

        self.require(
            self.model_name == "community_forensics",
            "Unsupported inference model"
        )

        self.require(
            self.data["calibration"]["enabled"] is True,
            "Calibration must be enabled"
        )

        self.require(
            self.calibration_method == "platt",
            "Unsupported calibration method"
        )

        self.require(
            self.strategy == "fixed_entropy",
            "Unsupported classification strategy"
        )

        self.require(
            self.data["uncertainty"]["enabled"] is True,
            "Uncertainty estimation must be enabled"
        )

        self.require(
            self.uncertainty_method == "predictive_entropy",
            "Unsupported uncertainty method"
        )

        self.require(
            self.data["uncertainty"]["log_base"] == 2,
            "Unsupported entropy logarithm base"
        )

        self.require(
            self.data["uncertainty"]["reject_operator"]
            == "greater_than",
            "Unsupported rejection operator"
        )

        self.require(
            math.isfinite(self.decision_threshold)
            and 0 < self.decision_threshold < 1,
            "Invalid decision threshold"
        )

        self.require(
            math.isfinite(self.entropy_threshold)
            and 0 <= self.entropy_threshold <= 1,
            "Invalid entropy threshold"
        )

        self.require(
            self.data["classification"]["labels"] == {
                "-1": "INCONCLUSIVE",
                "0": "REAL",
                "1": "FAKE"
            },
            "Invalid classification labels"
        )

        self.require(
            self.data["model"]["labels"] == {
                "0": "REAL",
                "1": "FAKE"
            },
            "Invalid model labels"
        )

    def verify_artifact_integrity(self):

        artifact = self.calibration_artifact

        if not artifact.is_file():

            raise FileNotFoundError(
                f"Calibration artifact missing: {artifact}"
            )

        expected = self.data[
            "calibration"
        ]["artifact_sha256"]

        actual = self.calculate_sha256(
            artifact
        )

        self.require(
            actual == expected,
            "Calibration artifact integrity check failed"
        )

        return True

    @property
    def model_name(self):

        return self.data["model"]["name"]

    @property
    def calibration_method(self):

        return self.data["calibration"]["method"]

    @property
    def calibration_artifact(self):

        path = (
            ROOT / self.data["calibration"]["artifact"]
        ).resolve()

        self.require(
            path.is_relative_to(ROOT.resolve()),
            "Calibration artifact outside project directory"
        )

        return path

    @property
    def strategy(self):

        return self.data["classification"]["strategy"]

    @property
    def uncertainty_method(self):

        return self.data["uncertainty"]["method"]

    @property
    def decision_threshold(self):

        return float(
            self.data["classification"]["decision_threshold"]
        )

    @property
    def entropy_threshold(self):

        return float(
            self.data["uncertainty"]["threshold"]
        )

    @property
    def configuration_version(self):

        return self.data["configuration_version"]

    @property
    def status(self):

        return self.data["status"]

    @property
    def production_validated(self):

        return self.data["evaluation"]["production_validated"]

    def summary(self):

        return {
            "model": self.model_name,
            "calibration_method": self.calibration_method,
            "calibration_artifact": str(
                self.calibration_artifact
            ),
            "strategy": self.strategy,
            "uncertainty_method": self.uncertainty_method,
            "decision_threshold": self.decision_threshold,
            "entropy_threshold": self.entropy_threshold,
            "configuration_version": self.configuration_version,
            "status": self.status,
            "production_validated": self.production_validated,
            "artifact_integrity_verified": True
        }


if __name__ == "__main__":

    print("=" * 70)
    print("RUNTIME INFERENCE CONFIGURATION")
    print("=" * 70)

    config = InferenceConfig()

    print("Configuration Loading: PASSED")
    print("Schema Validation: PASSED")
    print("Model Validation: PASSED")
    print("Threshold Validation: PASSED")
    print("Artifact Integrity Verification: PASSED")

    print("\n" + "=" * 70)
    print("CONFIGURATION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            config.summary(),
            indent=4
        )
    )

    print("\nRUNTIME CONFIGURATION TEST PASSED")