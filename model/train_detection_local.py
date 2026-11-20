"""
Kidney Guard - Laptop-Feasible YOLOv8 Detection Training
Trains a lightweight YOLOv8n detector on the prepared kidney stone dataset.
Saves weights to backend/model/detect_best.pt.
"""

import os
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
YAML_PATH = ROOT_DIR / "dataset" / "kidney_stone_detect.yaml"
BASE_WEIGHTS = ROOT_DIR / "model" / "yolov8n.pt"
OUTPUT_MODEL = ROOT_DIR / "backend" / "model" / "detect_best.pt"


def train_local_detector(epochs=3, batch=8, imgsz=416):
    print("=" * 70)
    print("KIDNEY GUARD: TRAINING LAPTOP-FEASIBLE YOLOv8 DETECTION MODEL")
    print("=" * 70)

    # Disable ultralytics sync
    os.environ["YOLO_VERBOSE"] = "False"
    os.environ["ULTRALYTICS_AUTO_INSTALL"] = "0"

    print(f"Loading base detection weights from: {BASE_WEIGHTS}")
    model = YOLO(str(BASE_WEIGHTS))

    print(f"Starting training on {YAML_PATH.name} for {epochs} epochs (imgsz={imgsz}, batch={batch})...")
    results = model.train(
        data=str(YAML_PATH),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=2,
        project=str(ROOT_DIR / "runs" / "detect"),
        name="local_yolov8n_stones",
        optimizer="AdamW",
        lr0=0.001,
        save=True,
        verbose=True,
        mosaic=0.3,
        flipud=0.5,
        fliplr=0.5
    )

    # Find best weights and copy to backend/model/detect_best.pt
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = Path(results.save_dir) / "weights" / "last.pt"

    if best_weights.exists():
        OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, OUTPUT_MODEL)
        print(f"\n[SUCCESS] Trained detection model saved to: {OUTPUT_MODEL} ({OUTPUT_MODEL.stat().st_size} bytes)")
    else:
        print("[WARNING] Could not locate trained weights file.")

    return results


if __name__ == "__main__":
    train_local_detector()
