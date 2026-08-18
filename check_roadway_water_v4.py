from pathlib import Path
# pyrefly: ignore [missing-import]
import cv2
import random
import shutil

BASE = Path(__file__).resolve().parent

IMAGE_DIR = BASE / "dataset" / "roadway_water_yolo" / "images" / "train"
LABEL_DIR = BASE / "dataset" / "roadway_water_yolo" / "labels" / "train"

OUTPUT_DIR = BASE / "results" / "roadway_water_v4_check"

# Old preview remove
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find images
images = []

for extension in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
    images.extend(IMAGE_DIR.glob(extension))

random.seed(42)
random.shuffle(images)

images = images[:20]

print("Checking images:", len(images))

for image_path in images:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        continue

    box_count = 0

    for line in label_path.read_text().splitlines():

        parts = line.strip().split()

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
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            "water",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        box_count += 1

    cv2.putText(
        image,
        f"Water boxes: {box_count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imwrite(
        str(OUTPUT_DIR / image_path.name),
        image
    )

print()
print("=" * 50)
print("VISUAL CHECK CREATED")
print("=" * 50)

print("Output:")
print(OUTPUT_DIR)