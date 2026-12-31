from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
DATA_PATH = "data.yaml"

model = YOLO(MODEL_PATH)

metrics = model.val(
    data=DATA_PATH,
    imgsz=960,
    batch=16,
    device="mps",
    plots=True
)

print("\n========== NEW MODEL RESULTS ==========")

print(f"Precision : {metrics.box.mp:.4f} ({metrics.box.mp * 100:.2f}%)")
print(f"Recall    : {metrics.box.mr:.4f} ({metrics.box.mr * 100:.2f}%)")
print(f"mAP50     : {metrics.box.map50:.4f} ({metrics.box.map50 * 100:.2f}%)")
print(f"mAP50-95  : {metrics.box.map:.4f} ({metrics.box.map * 100:.2f}%)")

print("\n========== CLASS-WISE RESULTS ==========")

for name, value in zip(model.names.values(), metrics.box.maps):
    print(f"{name:20s}: {value:.4f} ({value * 100:.2f}%)")