from huggingface_hub import HfApi

api = HfApi()

search_terms = [
    "deepfake",
    "deepfake-detection",
    "face-manipulation",
    "ai-image-detector"
]

discovered_models = {}

for term in search_terms:
    models = api.list_models(
    search=term,
    pipeline_tag="image-classification",
    sort="downloads",
    limit=10
)

    for model in models:
        discovered_models[model.id] = model

ranked_models = sorted(
    discovered_models.values(),
    key=lambda model: model.downloads or 0,
    reverse=True
)

print("=" * 70)
print("DEEPFAKE MODEL DISCOVERY")
print("=" * 70)

for index, model in enumerate(ranked_models[:15], start=1):
    print(f"\nModel {index}")
    print(f"Model ID: {model.id}")
    print(f"Downloads: {model.downloads}")
    print(f"Likes: {model.likes}")
    print(f"Library: {model.library_name}")
    print(f"Pipeline: {model.pipeline_tag}")

print("\n" + "=" * 70)
print(f"Unique Models Found: {len(discovered_models)}")

if not discovered_models:
    raise RuntimeError("No suitable models discovered")

print("MODEL DISCOVERY TEST PASSED")