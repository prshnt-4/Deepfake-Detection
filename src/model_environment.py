import torch
import torchvision
import transformers
import huggingface_hub
import safetensors
import PIL

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

print("=" * 60)
print("DEEPFAKE MODEL ENVIRONMENT")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("Hugging Face Hub:", huggingface_hub.__version__)
print("Safetensors:", safetensors.__version__)
print("Pillow:", PIL.__version__)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("\nSelected Device:", device)

tensor = torch.rand(1, 3, 224, 224).to(device)

print("Input Tensor Shape:", tensor.shape)
print("Tensor Device:", tensor.device)
print("Tensor Data Type:", tensor.dtype)

assert tensor.shape == (1, 3, 224, 224)
assert torch.isfinite(tensor).all().item()

print("\nMODEL ENVIRONMENT TEST PASSED")