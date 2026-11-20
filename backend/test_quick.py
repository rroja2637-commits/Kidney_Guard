import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.database import init_db, get_all_scans
init_db()
scans = get_all_scans(limit=3)
print(f"DB OK: {len(scans)} scans accessible")

from backend.sahi_detector import run_stone_detection
from PIL import Image

img = Image.open("dataset/images/test/stone_0046.jpg")
res = run_stone_detection(img, confidence_threshold=0.40, use_sahi=False)
print(f"YOLOv8 detections: {res['stone_count']}, status: {res['status_label']}")
t = res['timing']
print(f"Timing preprocess={t['preprocess_ms']:.1f}ms inference={t['inference_ms']:.1f}ms total={t['total_processing_ms']:.1f}ms device={t['device']}")

res2 = run_stone_detection(img, confidence_threshold=0.40, use_sahi=True)
print(f"SAHI detections: {res2['stone_count']}, status: {res2['status_label']}")
t2 = res2['timing']
print(f"SAHI Timing preprocess={t2['preprocess_ms']:.1f}ms inference={t2['inference_ms']:.1f}ms total={t2['total_processing_ms']:.1f}ms")
print("ALL BACKEND CHECKS PASSED")
