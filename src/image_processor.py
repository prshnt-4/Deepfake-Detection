import cv2
from pathlib import Path

# Locate project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Sample image path
IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

# Load image
image = cv2.imread(str(IMAGE_PATH))

# Validate image
if image is None:
    raise FileNotFoundError(f"Unable to load image: {IMAGE_PATH}")
height, width, channels = image.shape


print("=" * 50)
print("IMAGE INFORMATION")
print("=" * 50)

print("Image Path:", IMAGE_PATH)
print("Image Type:", type(image))
print("Image Shape:", image.shape)
print("Height:", height)
print("Width:", width)
print("Channels:", channels)

print("Data Type:", image.dtype)
print("Total Pixels:", height * width)
print("Total Values:", image.size)
print("Memory Size:", image.nbytes, "bytes")


print("\nFirst Pixel (BGR):", image[0, 0])


cv2.imshow("Original Image", image)


cv2.waitKey(0)
cv2.destroyAllWindows()
