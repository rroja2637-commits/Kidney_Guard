import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, 'backend')
from sahi_detector import run_stone_detection

test_dir = Path('dataset/images/test')
normal_files = sorted(test_dir.glob('normal_*.jpg'))

print(f'Auditing {len(normal_files)} normal background test images for False Positives...')
yolo_fps = 0
sahi_fps = 0
yolo_flagged_images = 0
sahi_flagged_images = 0

# Test first 20 normal images for quick audit
sample_files = normal_files[:20]
for idx, f in enumerate(sample_files, 1):
    im = Image.open(f).convert('RGB')
    res_y = run_stone_detection(im, use_sahi=False, confidence_threshold=0.25)
    res_s = run_stone_detection(im, use_sahi=True, confidence_threshold=0.25)
    
    if res_y['stone_count'] > 0:
        yolo_fps += res_y['stone_count']
        yolo_flagged_images += 1
    if res_s['stone_count'] > 0:
        sahi_fps += res_s['stone_count']
        sahi_flagged_images += 1

print(f'Results on {len(sample_files)} Normal Test Slices (Threshold=0.25):')
print(f'  Standard YOLO: {yolo_fps} false stone boxes across {yolo_flagged_images}/{len(sample_files)} images (FP rate: {yolo_fps/len(sample_files):.2f} FP/image)')
print(f'  SAHI:          {sahi_fps} false stone boxes across {sahi_flagged_images}/{len(sample_files)} images (FP rate: {sahi_fps/len(sample_files):.2f} FP/image)')
