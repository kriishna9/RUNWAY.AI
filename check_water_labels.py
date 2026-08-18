from pathlib import Path
# pyrefly: ignore [missing-import]
import cv2
import random

IMAGE_DIR = Path("dataset/water_yolo_clean/images/train")
LABEL_DIR = Path("dataset/water_yolo_clean/labels/train")
OUTPUT_DIR = Path("results/water_label_check_clean")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

images = (
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.jpeg")) +
    list(IMAGE_DIR.glob("*.png"))
)

random.seed(42)
random.shuffle(images)

images = images[:20]

for image_path in images:

    img = cv2.imread(str(image_path))

    if img is None:
        continue

    h, w = img.shape[:2]

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        continue

    box_count = 0

    for line in label_path.read_text().splitlines():

        parts = line.split()

        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        xc *= w
        yc *= h
        bw *= w
        bh *= h

        x1 = int(xc - bw / 2)
        y1 = int(yc - bh / 2)
        x2 = int(xc + bw / 2)
        y2 = int(yc + bh / 2)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            "water",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        box_count += 1

    cv2.putText(
        img,
        f"Boxes: {box_count}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imwrite(
        str(OUTPUT_DIR / image_path.name),
        img
    )

print("Done!")
print("Check:", OUTPUT_DIR)