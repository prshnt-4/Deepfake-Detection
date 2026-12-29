import os
import sys
import json
import platform
import subprocess

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

import torch


BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    BASE_DIR
    / "reproducibility"
    / "system_metadata.json"
)


def run_command(command):

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=10
        )

        return result.stdout.strip()

    except (
        subprocess.SubprocessError,
        OSError
    ):

        return None


def get_package_version(package):

    try:

        return version(package)

    except PackageNotFoundError:

        return None


def get_cpu_information():

    processor = platform.processor()

    if platform.system() == "Darwin":

        processor = (
            run_command([
                "sysctl",
                "-n",
                "machdep.cpu.brand_string"
            ])
            or processor
        )

    return {
        "architecture": platform.machine(),
        "processor": processor,
        "logical_cpu_count": os.cpu_count()
    }


def get_memory_information():

    memory_bytes = None

    if platform.system() == "Darwin":

        result = run_command([
            "sysctl",
            "-n",
            "hw.memsize"
        ])

        if result and result.isdigit():

            memory_bytes = int(result)

    elif platform.system() == "Linux":

        try:

            memory_bytes = (
                os.sysconf("SC_PAGE_SIZE")
                * os.sysconf("SC_PHYS_PAGES")
            )

        except (ValueError, OSError):

            memory_bytes = None

    return {
        "physical_memory_bytes": memory_bytes,
        "physical_memory_gib": (
            round(memory_bytes / (1024 ** 3), 2)
            if memory_bytes is not None
            else None
        )
    }


def get_device_information():

    cuda_available = torch.cuda.is_available()

    mps_built = torch.backends.mps.is_built()

    mps_available = torch.backends.mps.is_available()

    if cuda_available:

        selected_device = "cuda"

    elif mps_available:

        selected_device = "mps"

    else:

        selected_device = "cpu"

    information = {
        "selected_device": selected_device,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "mps_built": mps_built,
        "mps_available": mps_available
    }

    if cuda_available:

        information["cuda_device_count"] = (
            torch.cuda.device_count()
        )

        information["cuda_device_name"] = (
            torch.cuda.get_device_name(0)
        )

    return information


def get_runtime_information():

    return {
        "python_version": platform.python_version(),
        "python_implementation": (
            platform.python_implementation()
        ),
        "python_compiler": platform.python_compiler(),
        "byte_order": sys.byteorder,
        "pip_version": get_package_version("pip"),
        "conda_version": run_command([
            "conda",
            "--version"
        ]),
        "conda_environment": os.environ.get(
            "CONDA_DEFAULT_ENV"
        ),
        "pytorch_version": str(torch.__version__)
    }


def get_numerical_settings():

    return {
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


def get_git_information():

    commit = run_command([
        "git",
        "-C",
        str(BASE_DIR),
        "rev-parse",
        "HEAD"
    ])

    status = run_command([
        "git",
        "-C",
        str(BASE_DIR),
        "status",
        "--porcelain"
    ])

    return {
        "commit": commit,
        "working_tree_clean": (
            status == ""
            if status is not None
            else None
        )
    }


def generate_metadata():

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "macos_version": (
                platform.mac_ver()[0]
                if platform.system() == "Darwin"
                else None
            )
        },
        "cpu": get_cpu_information(),
        "memory": get_memory_information(),
        "runtime": get_runtime_information(),
        "accelerator": get_device_information(),
        "numerical_settings": get_numerical_settings(),
        "git": get_git_information()
    }


def save_metadata(metadata):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            metadata,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    restored = json.loads(
        OUTPUT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if restored != metadata:

        raise RuntimeError(
            "Metadata serialization verification failed"
        )


if __name__ == "__main__":

    print("=" * 70)
    print("SYSTEM METADATA GENERATION")
    print("=" * 70)

    metadata = generate_metadata()

    save_metadata(metadata)

    print(
        json.dumps(
            metadata,
            indent=4
        )
    )

    print("\nMetadata Saved:", OUTPUT_PATH)

    print(
        "\nSYSTEM METADATA GENERATION PASSED"
    )