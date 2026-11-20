import sys
sys.path.insert(0, 'backend')
from sahi_detector import run_stone_detection, apply_nms
from PIL import Image

# Test NMS deduplication
test_dets = [
    {'stone_id': 0, 'bbox': [100, 100, 150, 150], 'confidence': 0.9, 'area_px': 2500, 'width_px': 50, 'height_px': 50, 'normalized_bbox': [], 'class_name': 'kidney_stone'},
    {'stone_id': 0, 'bbox': [105, 105, 155, 155], 'confidence': 0.7, 'area_px': 2500, 'width_px': 50, 'height_px': 50, 'normalized_bbox': [], 'class_name': 'kidney_stone'},
    {'stone_id': 0, 'bbox': [300, 300, 350, 350], 'confidence': 0.8, 'area_px': 2500, 'width_px': 50, 'height_px': 50, 'normalized_bbox': [], 'class_name': 'kidney_stone'},
    {'stone_id': 0, 'bbox': [0, 0, 2, 2], 'confidence': 0.6, 'area_px': 4, 'width_px': 2, 'height_px': 2, 'normalized_bbox': [], 'class_name': 'kidney_stone'},
]
result = apply_nms(test_dets, iou_threshold=0.45, min_area_px=16)
print(f'NMS test: {len(test_dets)} raw -> {len(result)} after NMS (expected 2)')
for d in result:
    sid = d['stone_id']
    bbox = d['bbox']
    conf = d['confidence']
    print(f'  Stone {sid}: bbox={bbox}, conf={conf}')

# Test on real stone image - Standard YOLO
stone_img = Image.open('dataset/images/test/stone_0046.jpg')
det = run_stone_detection(stone_img, confidence_threshold=0.25, use_sahi=False)
raw_n = det['raw_detection_count']
nms_n = det['stone_count']
verdict = det['verdict']
print(f'\nStandard YOLO (stone_0046): raw={raw_n}, after_nms={nms_n}')
print(f'  Verdict: {verdict}')

# Test SAHI
det_sahi = run_stone_detection(stone_img, confidence_threshold=0.25, use_sahi=True)
raw_s = det_sahi['raw_detection_count']
nms_s = det_sahi['stone_count']
sup_s = det_sahi['suppressed_duplicates']
verdict_s = det_sahi['verdict']
print(f'SAHI (stone_0046): raw={raw_s}, after_nms={nms_s} (suppressed={sup_s})')
print(f'  Verdict: {verdict_s}')
