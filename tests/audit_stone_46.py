import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, 'backend')
from sahi_detector import run_stone_detection

label_file = Path('dataset/labels/test/stone_0046.txt')
gt_lines = [l.strip() for l in label_file.read_text().strip().split('\n') if l.strip()]
print('=== stone_0046.jpg GROUND TRUTH ===')
print('Number of ground truth stones:', len(gt_lines))
gt_boxes = []
for i, line in enumerate(gt_lines, 1):
    parts = line.split()
    xc, yc, w, h = [float(p) for p in parts[1:]]
    x1, y1 = (xc - w/2) * 512, (yc - h/2) * 512
    x2, y2 = (xc + w/2) * 512, (yc + h/2) * 512
    gt_boxes.append((x1, y1, x2, y2))
    print(f'  GT #{i}: center=({xc*512:.1f}, {yc*512:.1f}), size=({w*512:.1f}x{h*512:.1f} px), bbox=[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}], area={(w*512)*(h*512):.1f}')

img = Image.open('dataset/images/test/stone_0046.jpg')

yolo_res = run_stone_detection(img, use_sahi=False, confidence_threshold=0.25)
print('\n=== STANDARD YOLO DETECTIONS (stone_0046.jpg) ===')
print('Detected:', yolo_res['stone_count'])
for d in yolo_res['detections']:
    print(f'  Stone #{d["stone_id"]}: conf={d["confidence"]*100:.1f}%, bbox={d["bbox"]}, size={d["width_px"]}x{d["height_px"]} px')

sahi_res = run_stone_detection(img, use_sahi=True, confidence_threshold=0.25)
print('\n=== SAHI DETECTIONS (stone_0046.jpg) ===')
print('Detected:', sahi_res['stone_count'])
for d in sahi_res['detections']:
    print(f'  Stone #{d["stone_id"]}: conf={d["confidence"]*100:.1f}%, bbox={d["bbox"]}, size={d["width_px"]}x{d["height_px"]} px')

def iou(box1, box2):
    ix1, iy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    ix2, iy2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    ia = (ix2 - ix1) * (iy2 - iy1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return ia / (a1 + a2 - ia)

print('\n=== MATCHING AUDIT: DO DETECTIONS OVERLAP GROUND TRUTH? ===')
print('Standard YOLO Matches:')
for d in yolo_res['detections']:
    best_iou = max([iou(d['bbox'], gt) for gt in gt_boxes], default=0)
    match_str = f'MATCH (IoU={best_iou:.3f})' if best_iou > 0.1 else 'NO MATCH (False Positive)'
    print(f'  Stone #{d["stone_id"]} ({d["confidence"]*100:.1f}%): {match_str}')

print('\nSAHI Matches:')
for d in sahi_res['detections']:
    best_iou = max([iou(d['bbox'], gt) for gt in gt_boxes], default=0)
    match_str = f'MATCH (IoU={best_iou:.3f})' if best_iou > 0.1 else 'NO MATCH (False Positive)'
    print(f'  Stone #{d["stone_id"]} ({d["confidence"]*100:.1f}%): {match_str}')
