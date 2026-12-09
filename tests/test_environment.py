import sys
import platform

import numpy as np
import cv2
import PIL
import torch
import torchvision
import transformers
import mediapipe as mp
import streamlit as st
import sklearn
import pandas as pd
import matplotlib


print("=" * 50)
print("DEEPFAKE DETECTION - ENVIRONMENT TEST")
print("=" * 50)

# System information
print("\nSYSTEM INFORMATION")
print("Python:", platform.python_version())
print("Architecture:", platform.machine())
print("Interpreter:", sys.executable)

# Installed libraries
print("\nINSTALLED LIBRARIES")
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("Pillow:", PIL.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("MediaPipe:", mp.__version__)
print("Streamlit:", st.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)

# Device selection
print("\nDEVICE INFORMATION")

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Selected Device:", device)

# Tensor computation test
x = torch.tensor([1.0, 2.0, 3.0], device=device)
result = x * 2

print("Input Tensor:", x)
print("Output Tensor:", result)

# Verify computation
assert torch.allclose(
    result.cpu(),
    torch.tensor([2.0, 4.0, 6.0])
)

print("\n" + "=" * 50)
print("BASIC ENVIRONMENT TEST PASSED")
print("=" * 50)