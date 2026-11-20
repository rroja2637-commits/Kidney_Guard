import sys, numpy as np
from PIL import Image
from pathlib import Path

raw_stone = Path('dataset/raw/RenSeg-KidneyCT/RenSeg-KidneyCT/RenSeg-KidneyCT/Renal Calculi (Annotated)/Stone- (1).jpg')
img = Image.open(raw_stone).convert('RGB')
arr = np.array(img)
r, g, b = arr[:,:,0].astype(int), arr[:,:,1].astype(int), arr[:,:,2].astype(int)
color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(b - r)))
red_pixels = int(np.sum((r - g > 25) & (r - b > 25) & (arr[:,:,0] > 90)))
total_pixels = arr.shape[0] * arr.shape[1]
print(f"Raw annotated stone: color_diff={color_diff:.2f}, red_pixels={red_pixels}/{total_pixels} ({red_pixels/total_pixels*100:.2f}%)")

sys.path.insert(0, 'backend')
from image_validation import inspect_ct_heuristics
result = inspect_ct_heuristics(img)
print(f"OOD check: is_valid_ct={result['is_valid_ct_candidate']}")
print(f"  color_diff={result['metrics']['color_diff']}")
print(f"  border_mean={result['metrics']['border_mean']}")
print(f"  Warnings: {result['warnings']}")
