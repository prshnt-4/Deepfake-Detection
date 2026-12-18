from transformers import AutoConfig, AutoImageProcessor
from huggingface_hub import HfApi
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi()

MODEL_IDS = [
    "dima806/deepfake_vs_real_image_detection",
    "buildborderless/CommunityForensics-DeepfakeDet-ViT",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2"
]

results = []

print("=" * 70)
print("DEEPFAKE MODEL INSPECTION")
print("=" * 70)

for model_id in MODEL_IDS:

    print(f"\nModel: {model_id}")
    print("-" * 70)

    try:
        config = AutoConfig.from_pretrained(model_id)

        processor = AutoImageProcessor.from_pretrained(
            model_id
        )

        info = api.model_info(model_id)

        card_data = (
            info.card_data.to_dict()
            if info.card_data is not None
            else {}
        )

        result = {
            "model_id": model_id,
            "model_type": config.model_type,
            "architectures": config.architectures,
            "num_labels": config.num_labels,
            "labels": config.id2label,
            "processor": type(processor).__name__,
            "image_size": processor.to_dict().get("size"),
            "image_mean": getattr(processor, "image_mean", None),
            "image_std": getattr(processor, "image_std", None),
            "do_resize": getattr(processor, "do_resize", None),
            "do_rescale": getattr(processor, "do_rescale", None),
            "do_normalize": getattr(processor, "do_normalize", None),
            "downloads": info.downloads,
            "likes": info.likes,
            "license": card_data.get("license"),
            "datasets": card_data.get("datasets"),
            "status": "SUCCESS"
        }

        results.append(result)

        for key, value in result.items():
            print(f"{key}: {value}")

    except Exception as error:

        results.append({
            "model_id": model_id,
            "status": "FAILED",
            "error": str(error)
        })

        print(f"Error: {error}")

report_path = REPORT_DIR / "model_inspection.json"

with open(report_path, "w") as file:
    json.dump(results, file, indent=4)

successful = sum(
    result["status"] == "SUCCESS"
    for result in results
)

print("\n" + "=" * 70)
print("MODEL INSPECTION SUMMARY")
print("=" * 70)

print(f"Total Models: {len(MODEL_IDS)}")
print(f"Successful: {successful}")
print(f"Failed: {len(MODEL_IDS) - successful}")
print(f"Report Saved: {report_path}")

if successful == len(MODEL_IDS):
    print("\nMODEL INSPECTION TEST PASSED")
else:
    print("\nMODEL INSPECTION INCOMPLETE")