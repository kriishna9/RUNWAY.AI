# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from pathlib import Path

# ==========================================
# MODEL
# ==========================================

MODEL_PATH = Path("models/best.pt")

if not MODEL_PATH.exists():
    print("ERROR: models/best.pt not found!")
    exit()

print("Loading model...")

model = YOLO(str(MODEL_PATH))


# ==========================================
# VALIDATE MODEL
# ==========================================

print("\nEvaluating runway defect model...\n")

metrics = model.val(
    data="data.yaml",
    imgsz=640,
    batch=8
)


# ==========================================
# OVERALL RESULTS
# ==========================================

precision = metrics.box.mp
recall = metrics.box.mr
map50 = metrics.box.map50
map5095 = metrics.box.map


print("\n======================================")
print("MODEL PERFORMANCE")
print("======================================")

print(f"Precision      : {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall         : {recall:.4f} ({recall * 100:.2f}%)")
print(f"mAP@50         : {map50:.4f} ({map50 * 100:.2f}%)")
print(f"mAP@50-95      : {map5095:.4f} ({map5095 * 100:.2f}%)")


# ==========================================
# CLASS-WISE RESULTS
# ==========================================

print("\n======================================")
print("CLASS-WISE PERFORMANCE")
print("======================================")

class_names = model.names

maps = metrics.box.maps

for class_id, class_name in class_names.items():

    print(
        f"{class_id} {class_name:20} "
        f"mAP50-95 = {maps[class_id] * 100:.2f}%"
    )


print("\n======================================")
print("EVALUATION COMPLETE")
print("======================================")