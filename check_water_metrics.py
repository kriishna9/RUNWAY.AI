# pyrefly: ignore [missing-import]
from ultralytics import YOLO

model = YOLO("models/best.pt")

metrics = model.val(
    data="data.yaml",
    imgsz=640,
    batch=8,
    plots=True
)

print("\n========== CLASS-WISE RESULTS ==========")

for i, name in model.names.items():
    p = metrics.box.p[i]
    r = metrics.box.r[i]
    ap50 = metrics.box.ap50[i]
    ap = metrics.box.maps[i]

    print(f"\n{name}")
    print(f"Precision : {p * 100:.2f}%")
    print(f"Recall    : {r * 100:.2f}%")
    print(f"mAP@50    : {ap50 * 100:.2f}%")
    print(f"mAP@50-95 : {ap * 100:.2f}%")