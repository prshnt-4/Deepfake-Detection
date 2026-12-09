import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Image not found")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Original Image Shape:", image_rgb.shape)

image_resized = cv2.resize(
    image_rgb,
    (224, 224),
    interpolation=cv2.INTER_AREA
)

print("Resized Image Shape:", image_resized.shape)
image_normalized = image_resized.astype(np.float32) / 255.0
print("Normalized Data Type:", image_normalized.dtype)
tensor_hwc = torch.from_numpy(image_normalized)

print("\nNUMPY TO PYTORCH")
print("Tensor Type:", type(tensor_hwc))
print("Tensor Shape:", tensor_hwc.shape)
print("Tensor Data Type:", tensor_hwc.dtype)

tensor_chw = tensor_hwc.permute(2, 0, 1).contiguous()

print("\nHWC TO CHW")
print("Tensor Shape:", tensor_chw.shape)
tensor_batch = tensor_chw.unsqueeze(0)

print("\nBATCH DIMENSION")
print("Batch Shape:", tensor_batch.shape)


if torch.cuda.is_available():
    device = torch.device("cuda")

elif torch.backends.mps.is_available():
    device = torch.device("mps")

else:
    device = torch.device("cpu")

tensor_device = tensor_batch.to(device)

print("\nDEVICE INFORMATION")
print("Selected Device:", device)
print("Tensor Device:", tensor_device.device)

print("\nTENSOR STATISTICS")
print("Minimum:", tensor_device.min().item())
print("Maximum:", tensor_device.max().item())
print("Mean:", tensor_device.mean().item())
print("Total Elements:", tensor_device.numel())

assert tensor_device.shape == (1, 3, 224, 224)
assert tensor_device.dtype == torch.float32
assert tensor_device.min().item() >= 0
assert tensor_device.max().item() <= 1

print("\nTENSOR CONVERSION TEST PASSED")

recovered_image = (
    tensor_device
    .cpu()
    .squeeze(0)
    .permute(1, 2, 0)
    .numpy()
)

assert np.allclose(recovered_image, image_normalized)
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(image_resized)
plt.title("Original Resized Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(recovered_image)
plt.title("Recovered PyTorch Tensor")
plt.axis("off")

plt.tight_layout()
plt.show()
