import sys
from importlib.metadata import version

import numpy as np
from skimage import color

print("Python:", sys.version.split()[0])
print("MediaPipe:", version("mediapipe"))

# One skin-like pixel in RGB
pixel = np.array([[[198, 145, 120]]], dtype=np.uint8)

# Convert RGB to LAB
lab = color.rgb2lab(pixel)
L, a, b = lab[0, 0]

print(f"L = {L:.1f}, a = {a:.1f}, b = {b:.1f}")