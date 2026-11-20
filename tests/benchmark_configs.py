import sys
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, 'backend')
from sahi_detector import load_yolo_detector, load_sahi_detector, apply_nms
from model_loader import load_model
from sahi.predict import get_sliced_prediction

test_dir = Path('dataset/images/test')
normal_files = sorted(test_dir.glob('normal_*.jpg'))[:20]
stone_files = sorted(test_dir.glob('stone_*.jpg'))[:20]

yolo_model = load_yolo_detector()
classifier = load_model()

print(f"Benchmarking on {len(normal_files)} Normal Test Images and {len(stone_files)} Stone Test Images...")

def eval_config(name, det_fn):
    normal_fps = 0
    normal_flagged = 0
    stone_detected = 0
    stone_boxes = 0
    
    for f in normal_files:
        im = Image.open(f).convert('RGB')
        boxes = det_fn(im)
        if len(boxes) > 0:
            normal_fps += len(boxes)
            normal_flagged += 1
            
    for f in stone_files:
        im = Image.open(f).convert('RGB')
        boxes = det_fn(im)
        if len(boxes) > 0:
            stone_detected += 1
            stone_boxes += len(boxes)
            
    fp_rate = normal_fps / len(normal_files)
    normal_spec = (len(normal_files) - normal_flagged) / len(normal_files) * 100
    stone_sens = stone_detected / len(stone_files) * 100
    avg_stones = stone_boxes / len(stone_files)
    print(f"\n--- {name} ---")
    print(f"  Normal Specificity: {normal_spec:.1f}% ({len(normal_files)-normal_flagged}/{len(normal_files)} clean)")
    print(f"  Normal FP Rate:     {fp_rate:.2f} false boxes/image (total {normal_fps})")
    print(f"  Stone Sensitivity:  {stone_sens:.1f}% ({stone_detected}/{len(stone_files)} detected)")
    print(f"  Avg Stones/Image:   {avg_stones:.2f}")

# Config 1: Current Standard YOLO @ 0.25
eval_config("1. Standard YOLO @ conf=0.25", lambda im: [
    b for b in yolo_model(im, conf=0.25, verbose=False)[0].boxes
])

# Config 2: Standard YOLO @ conf=0.35
eval_config("2. Standard YOLO @ conf=0.35", lambda im: [
    b for b in yolo_model(im, conf=0.35, verbose=False)[0].boxes
])

# Config 3: SAHI 256x256 @ conf=0.25 (Current Frontend Default)
sahi_model_25 = load_sahi_detector(0.25)
def sahi_25(im):
    np_im = np.array(im)
    res = get_sliced_prediction(np_im, sahi_model_25, slice_height=256, slice_width=256, verbose=False)
    raw = [{"bbox": [int(o.bbox.minx), int(o.bbox.miny), int(o.bbox.maxx), int(o.bbox.maxy)],
            "confidence": float(o.score.value), "area_px": (o.bbox.maxx-o.bbox.minx)*(o.bbox.maxy-o.bbox.miny)} 
           for o in res.object_prediction_list]
    return apply_nms(raw, iou_threshold=0.45, min_area_px=16)

eval_config("3. SAHI 256x256 @ conf=0.25 (Current Default)", sahi_25)

# Config 4: SAHI 256x256 @ conf=0.50
sahi_model_50 = load_sahi_detector(0.50)
def sahi_50(im):
    np_im = np.array(im)
    res = get_sliced_prediction(np_im, sahi_model_50, slice_height=256, slice_width=256, verbose=False)
    raw = [{"bbox": [int(o.bbox.minx), int(o.bbox.miny), int(o.bbox.maxx), int(o.bbox.maxy)],
            "confidence": float(o.score.value), "area_px": (o.bbox.maxx-o.bbox.minx)*(o.bbox.maxy-o.bbox.miny)} 
           for o in res.object_prediction_list]
    return apply_nms(raw, iou_threshold=0.45, min_area_px=16)

eval_config("4. SAHI 256x256 @ conf=0.50", sahi_50)

# Config 5: Two-Stage Clinical Pipeline (Classifier Gating + Adaptive Detection)
def two_stage(im):
    # Stage 1: Whole-Image Triage Classifier
    cls_res = classifier(im, verbose=False)[0]
    p_norm = float(cls_res.probs.data[0])
    p_stone = float(cls_res.probs.data[1])
    
    # If the classifier is confident that the scan is completely Normal (>0.90),
    # suppress detection noise on negative CTs!
    if p_norm > 0.90 and p_stone < 0.10:
        return []
        
    # Stage 2: Localization via YOLO @ 0.30
    boxes = [b for b in yolo_model(im, conf=0.30, verbose=False)[0].boxes]
    return boxes

eval_config("5. Two-Stage Clinical Triage (Classifier Screen -> Detection)", two_stage)
