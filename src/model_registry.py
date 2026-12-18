from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_id: str
    architecture: str
    input_type: str
    description: str
    enabled: bool = True


MODEL_REGISTRY = {
    "vit_baseline": ModelConfig(
        name="ViT Baseline",
        model_id="dima806/deepfake_vs_real_image_detection",
        architecture="Vision Transformer",
        input_type="full_image",
        description="Baseline deepfake image classifier",
        enabled=True
    )
}


def get_model_config(model_key):
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key}")

    return MODEL_REGISTRY[model_key]


def get_enabled_models():
    return {
        key: config
        for key, config in MODEL_REGISTRY.items()
        if config.enabled
    }


def list_models():
    print("=" * 60)
    print("DEEPFAKE MODEL REGISTRY")
    print("=" * 60)

    for key, config in MODEL_REGISTRY.items():
        print(f"\nModel Key: {key}")
        print(f"Name: {config.name}")
        print(f"Model ID: {config.model_id}")
        print(f"Architecture: {config.architecture}")
        print(f"Input Type: {config.input_type}")
        print(f"Description: {config.description}")
        print(f"Enabled: {config.enabled}")

    print(f"\nTotal Models: {len(MODEL_REGISTRY)}")
    print(f"Enabled Models: {len(get_enabled_models())}")


if __name__ == "__main__":
    list_models()

    config = get_model_config("vit_baseline")

    assert config.enabled
    assert config.model_id
    assert len(get_enabled_models()) > 0

    print("\nMODEL REGISTRY TEST PASSED")