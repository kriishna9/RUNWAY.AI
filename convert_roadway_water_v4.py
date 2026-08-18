from pathlib import Path
# pyrefly: ignore [missing-import]
import cv2
import shutil
import random

# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "dataset" / "raw" / "roadway_water_v4"

IMAGE_DIR = SOURCE / "images"
MASK_DIR = SOURCE / "labels"

OUTPUT = BASE / "dataset" / "roadway_water_yolo"

# Final project class
WATER_CLASS = 2

random.seed(42)


# ============================================================
# SETTINGS
# ============================================================

# Ignore extremely tiny water regions
MIN_AREA_PERCENT = 0.003

# Merge nearby water regions
MERGE_KERNEL = 15


# ============================================================
# RESET OUTPUT
# ============================================================

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

for split in ["train", "val", "test"]:
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND IMAGE FOR MASK
# ============================================================

def find_image(mask_path):

    number = mask_path.stem.replace("label_", "")

    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:

        candidate = IMAGE_DIR / f"image_{number}{ext}"

        if candidate.exists():
            return candidate

    return None


# ============================================================
# MASK → YOLO BOXES
# ============================================================

def mask_to_boxes(mask):

    h, w = mask.shape[:2]

    # Binary water mask
    binary = (mask == 1).astype("uint8") * 255

    # Merge nearby pieces belonging to same water region
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MERGE_KERNEL, MERGE_KERNEL)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find connected regions
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    image_area = w * h

    for contour in contours:

        area = cv2.contourArea(contour)

        # Remove tiny noise
        if area / image_area < MIN_AREA_PERCENT:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)

        # YOLO normalized format
        xc = (x + bw / 2) / w
        yc = (y + bh / 2) / h

        nw = bw / w
        nh = bh / h

        boxes.append(
            f"{WATER_CLASS} "
            f"{xc:.6f} "
            f"{yc:.6f} "
            f"{nw:.6f} "
            f"{nh:.6f}"
        )

    return boxes


# ============================================================
# PROCESS DATASET
# ============================================================

items = []

mask_files = list(MASK_DIR.glob("*.png"))

print()
print("=" * 60)
print("ROADWAY WATER V4 CONVERSION")
print("=" * 60)

print("Masks found:", len(mask_files))


for mask_path in mask_files:

    image_path = find_image(mask_path)

    if image_path is None:
        print("Missing image:", mask_path.name)
        continue

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        continue

    boxes = mask_to_boxes(mask)

    # Skip images with no usable water region
    if not boxes:
        continue

    items.append(
        (image_path, boxes)
    )


print("Images with usable water:", len(items))


# ============================================================
# SPLIT 70 / 20 / 10
# ============================================================

random.shuffle(items)

total = len(items)

train_end = int(total * 0.70)
val_end = int(total * 0.90)

splits = {
    "train": items[:train_end],
    "val": items[train_end:val_end],
    "test": items[val_end:]
}


# ============================================================
# SAVE
# ============================================================

total_boxes = 0


for split, split_items in splits.items():

    split_boxes = 0

    for index, (image_path, boxes) in enumerate(split_items):

        new_name = (
            f"roadwater_{index:04d}_{image_path.name}"
        )

        destination_image = (
            OUTPUT / "images" / split / new_name
        )

        destination_label = (
            OUTPUT /
            "labels" /
            split /
            f"{Path(new_name).stem}.txt"
        )

        shutil.copy2(
            image_path,
            destination_image
        )

        destination_label.write_text(
            "\n".join(boxes) + "\n"
        )

        split_boxes += len(boxes)

    total_boxes += split_boxes

    print()
    print(split.upper())
    print("Images :", len(split_items))
    print("Boxes  :", split_boxes)


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 60)
print("CONVERSION COMPLETE")
print("=" * 60)

print("Total source masks :", len(mask_files))
print("Usable images      :", len(items))
print("Total water boxes  :", total_boxes)

print()
print("Class mapping:")
print("2 = water")

print()
print("Output:")
print(OUTPUT)