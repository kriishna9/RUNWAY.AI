from ultralytics import YOLO

model = YOLO("models/best.pt")

metrics = model.val(
    data="data.yaml",
    imgsz=960,
    conf=0.25,
    iou=0.50,
    verbose=True
)

print("\n========== MODEL BASELINE ==========")
print(f"Precision : {metrics.box.mp:.4f}")
print(f"Recall    : {metrics.box.mr:.4f}")
print(f"mAP50     : {metrics.box.map50:.4f}")
print(f"mAP50-95  : {metrics.box.map:.4f}")

print("\nPer-class mAP50:")
for name, score in zip(metrics.names.values(), metrics.box.maps):
    print(f"{name}: {score:.4f}")
