# pyrefly: ignore [missing-import]
import cv2
import random
from pathlib import Path

# Final dataset
IMAGE_DIR = Path("dataset/final_dataset/images/train")
LABEL_DIR = Path("dataset/final_dataset/labels/train")

# Output
OUTPUT_DIR = Path("results/water_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WATER_CLASS = 2

water_samples = []

# Find images containing class 2
for label_file in LABEL_DIR.glob("*.txt"):

    lines = label_file.read_text().strip().splitlines()

    for line in lines:

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))

        if class_id == WATER_CLASS:
            water_samples.append(label_file)
            break


print(f"Water-labelled images found: {len(water_samples)}")

if not water_samples:
    print("ERROR: No water labels found!")
    exit()


# Randomly inspect maximum 30 images
samples = random.sample(
    water_samples,
    min(30, len(water_samples))
)


for label_file in samples:

    # Find corresponding image
    image_path = None

    for extension in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:

        candidate = IMAGE_DIR / f"{label_file.stem}{extension}"

        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        continue


    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]


    # Read YOLO labels
    lines = label_file.read_text().strip().splitlines()

    for line in lines:

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))

        # Only water
        if class_id != WATER_CLASS:
            continue

        _, x_center, y_center, box_width, box_height = map(
            float,
            parts
        )

        # YOLO normalized → pixel coordinates
        x1 = int((x_center - box_width / 2) * width)
        y1 = int((y_center - box_height / 2) * height)

        x2 = int((x_center + box_width / 2) * width)
        y2 = int((y_center + box_height / 2) * height)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            "WATER",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    output_path = OUTPUT_DIR / image_path.name

    cv2.imwrite(
        str(output_path),
        image
    )


print("\nDone!")
print(f"Check images inside: {OUTPUT_DIR}")