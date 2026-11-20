import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
output_zip = root / "colab" / "kidney_guard_dataset.zip"

print(f"Creating Colab dataset zip at: {output_zip} ...")
with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    # Add kidney_stone_detect.yaml
    yaml_file = root / "dataset" / "kidney_stone_detect.yaml"
    if yaml_file.exists():
        zf.write(yaml_file, arcname="kidney_stone_detect.yaml")
        print("  Added: kidney_stone_detect.yaml")
    
    # Add images
    img_dir = root / "dataset" / "images"
    for img_path in img_dir.rglob("*.*"):
        if img_path.is_file():
            rel = img_path.relative_to(root / "dataset")
            zf.write(img_path, arcname=str(rel).replace("\\", "/"))
            
    # Add labels
    lbl_dir = root / "dataset" / "labels"
    for lbl_path in lbl_dir.rglob("*.txt"):
        if lbl_path.is_file():
            rel = lbl_path.relative_to(root / "dataset")
            zf.write(lbl_path, arcname=str(rel).replace("\\", "/"))

print(f"[SUCCESS] Zip created. Size: {output_zip.stat().st_size / (1024*1024):.2f} MB")
