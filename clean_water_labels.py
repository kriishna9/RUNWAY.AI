from pathlib import Path
import shutil
from collections import defaultdict

# ============================================================
# PATHS
# ============================================================

SOURCE = Path("dataset/water_yolo")
OUTPUT = Path("dataset/water_yolo_clean")

WATER_CLASS = 2

# ------------------------------------------------------------
# MERGING SETTINGS
# ------------------------------------------------------------
# Two boxes will be grouped when:
# 1. They overlap sufficiently, OR
# 2. They are very close to each other.
#
# Start conservatively. We will visually inspect afterwards.
# ------------------------------------------------------------

IOU_THRESHOLD = 0.10
GAP_THRESHOLD = 0.035


# ============================================================
# REMOVE OLD CLEAN DATASET
# ============================================================

if OUTPUT.exists():
    print("Removing old cleaned water dataset...")
    shutil.rmtree(OUTPUT)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

for split in ["train", "val", "test"]:
    (OUTPUT / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# YOLO -> XYXY
# ============================================================

def yolo_to_xyxy(x, y, w, h):

    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2

    return [x1, y1, x2, y2]


# ============================================================
# XYXY -> YOLO
# ============================================================

def xyxy_to_yolo(box):

    x1, y1, x2, y2 = box

    x = (x1 + x2) / 2
    y = (y1 + y2) / 2

    w = x2 - x1
    h = y2 - y1

    return x, y, w, h


# ============================================================
# CALCULATE IoU
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width *
        intersection_height
    )

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0

    return intersection / union


# ============================================================
# DISTANCE BETWEEN BOXES
# ============================================================

def box_gap(box1, box2):

    # Horizontal distance
    dx = max(
        box1[0] - box2[2],
        box2[0] - box1[2],
        0
    )

    # Vertical distance
    dy = max(
        box1[1] - box2[3],
        box2[1] - box1[3],
        0
    )

    return (dx ** 2 + dy ** 2) ** 0.5


# ============================================================
# CHECK WHETHER TWO BOXES SHOULD MERGE
# ============================================================

def should_merge(box1, box2):

    iou = calculate_iou(
        box1,
        box2
    )

    gap = box_gap(
        box1,
        box2
    )

    if iou >= IOU_THRESHOLD:
        return True

    if gap <= GAP_THRESHOLD:
        return True

    return False


# ============================================================
# MERGE TWO BOXES
# ============================================================

def combine_boxes(box1, box2):

    return [
        min(box1[0], box2[0]),
        min(box1[1], box2[1]),
        max(box1[2], box2[2]),
        max(box1[3], box2[3])
    ]


# ============================================================
# MERGE ALL RELATED BOXES
# ============================================================

def merge_boxes(boxes):

    if not boxes:
        return []

    boxes = boxes.copy()

    changed = True

    while changed:

        changed = False
        result = []
        used = [False] * len(boxes)

        for i in range(len(boxes)):

            if used[i]:
                continue

            current = boxes[i]

            # Keep expanding the current group until no
            # additional nearby/overlapping boxes are found.
            group_changed = True

            while group_changed:

                group_changed = False

                for j in range(len(boxes)):

                    if i == j or used[j]:
                        continue

                    if should_merge(
                        current,
                        boxes[j]
                    ):

                        current = combine_boxes(
                            current,
                            boxes[j]
                        )

                        used[j] = True
                        group_changed = True
                        changed = True

            used[i] = True
            result.append(current)

        boxes = result

    return boxes


# ============================================================
# FIND IMAGE
# ============================================================

def find_image(split, stem):

    image_directory = (
        SOURCE /
        "images" /
        split
    )

    extensions = [
        ".jpg",
        ".JPG",
        ".jpeg",
        ".JPEG",
        ".png",
        ".PNG"
    ]

    for extension in extensions:

        image = (
            image_directory /
            f"{stem}{extension}"
        )

        if image.exists():
            return image

    return None


# ============================================================
# CLEAN LABEL
# ============================================================

def clean_label(label_file):

    boxes = []

    for line in (
        label_file
        .read_text()
        .splitlines()
    ):

        parts = line.strip().split()

        if len(parts) != 5:
            continue

        try:

            class_id = int(parts[0])

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

        except ValueError:
            continue

        if class_id != WATER_CLASS:
            continue

        # Basic YOLO validation
        if w <= 0 or h <= 0:
            continue

        box = yolo_to_xyxy(
            x,
            y,
            w,
            h
        )

        # Keep coordinates inside normalized image range
        box[0] = max(0.0, min(1.0, box[0]))
        box[1] = max(0.0, min(1.0, box[1]))
        box[2] = max(0.0, min(1.0, box[2]))
        box[3] = max(0.0, min(1.0, box[3]))

        if box[2] <= box[0]:
            continue

        if box[3] <= box[1]:
            continue

        boxes.append(box)

    original_count = len(boxes)

    merged_boxes = merge_boxes(
        boxes
    )

    cleaned_lines = []

    for box in merged_boxes:

        x, y, w, h = xyxy_to_yolo(
            box
        )

        # Final safety check
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        if w <= 0 or h <= 0:
            continue

        cleaned_lines.append(
            f"{WATER_CLASS} "
            f"{x:.6f} "
            f"{y:.6f} "
            f"{w:.6f} "
            f"{h:.6f}"
        )

    return (
        cleaned_lines,
        original_count,
        len(cleaned_lines)
    )


# ============================================================
# PROCESS DATASET
# ============================================================

print()
print("=" * 60)
print("CLEANING WATER DATASET")
print("=" * 60)

total_before = 0
total_after = 0

split_statistics = defaultdict(dict)


for split in [
    "train",
    "val",
    "test"
]:

    print()
    print(
        f"Processing {split.upper()}..."
    )

    label_directory = (
        SOURCE /
        "labels" /
        split
    )

    label_files = list(
        label_directory.glob("*.txt")
    )

    processed_images = 0
    missing_images = 0

    split_before = 0
    split_after = 0


    for label_file in label_files:

        image_file = find_image(
            split,
            label_file.stem
        )

        if image_file is None:

            missing_images += 1
            continue


        (
            cleaned_lines,
            before,
            after

        ) = clean_label(
            label_file
        )


        # Ignore images without valid water
        if not cleaned_lines:
            continue


        # Copy image
        destination_image = (
            OUTPUT /
            "images" /
            split /
            image_file.name
        )

        shutil.copy2(
            image_file,
            destination_image
        )


        # Save cleaned annotation
        destination_label = (
            OUTPUT /
            "labels" /
            split /
            label_file.name
        )

        destination_label.write_text(
            "\n".join(cleaned_lines) +
            "\n"
        )


        processed_images += 1

        split_before += before
        split_after += after


    total_before += split_before
    total_after += split_after


    split_statistics[split] = {

        "images": processed_images,
        "before": split_before,
        "after": split_after,
        "missing": missing_images

    }


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 60)
print("WATER CLEANING RESULTS")
print("=" * 60)


for split in [
    "train",
    "val",
    "test"
]:

    stats = split_statistics[split]

    print()
    print(split.upper())

    print(
        "Images             :",
        stats["images"]
    )

    print(
        "Original boxes     :",
        stats["before"]
    )

    print(
        "Cleaned boxes      :",
        stats["after"]
    )

    print(
        "Boxes removed/merged:",
        stats["before"] -
        stats["after"]
    )

    print(
        "Missing images     :",
        stats["missing"]
    )


print()
print("=" * 60)

print(
    "TOTAL ORIGINAL BOXES :",
    total_before
)

print(
    "TOTAL CLEANED BOXES  :",
    total_after
)

print(
    "TOTAL REDUCTION      :",
    total_before -
    total_after
)


if total_before > 0:

    reduction = (
        (total_before - total_after) /
        total_before *
        100
    )

    print(
        f"REDUCTION PERCENTAGE : "
        f"{reduction:.2f}%"
    )


print("=" * 60)

print()
print(
    "Clean dataset saved to:"
)

print(
    OUTPUT
)

print()
print(
    "Original water_yolo dataset was NOT modified."
)

print()
print("Done!")