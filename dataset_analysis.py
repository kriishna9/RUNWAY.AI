from pathlib import Path
from collections import defaultdict

# ============================================================
# DATASET PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "final_dataset"

# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_NAMES = {
    0: "crack",
    1: "debris",
    2: "water",
    3: "pavement_damage"
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# ANALYZE DATASET
# ============================================================

def analyze_split(split):

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    if not image_dir.exists():
        print(f"❌ Image folder not found: {image_dir}")
        return None

    if not label_dir.exists():
        print(f"❌ Label folder not found: {label_dir}")
        return None

    # Get all images
    images = [
        file for file in image_dir.rglob("*")
        if file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    total_images = len(images)

    # Number of images containing each class
    class_image_count = defaultdict(int)

    # Number of bounding boxes for each class
    class_box_count = defaultdict(int)

    # Images without annotation
    images_without_labels = 0

    # ========================================================
    # PROCESS EACH IMAGE
    # ========================================================

    for image_path in images:

        label_path = label_dir / f"{image_path.stem}.txt"

        # No label file
        if not label_path.exists():

            images_without_labels += 1
            continue

        classes_in_this_image = set()

        with open(label_path, "r") as file:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                # YOLO format:
                # class_id x_center y_center width height

                if len(parts) < 5:
                    continue

                class_id = int(float(parts[0]))

                if class_id not in CLASS_NAMES:
                    continue

                class_name = CLASS_NAMES[class_id]

                # Count bounding box
                class_box_count[class_name] += 1

                # Remember class exists in this image
                classes_in_this_image.add(class_name)

        # Count image only once for each class
        for class_name in classes_in_this_image:

            class_image_count[class_name] += 1

    # ========================================================
    # PRINT RESULT
    # ========================================================

    print("\n" + "=" * 75)

    print(f"{split.upper()} DATASET")

    print("=" * 75)

    print(f"Total Images          : {total_images}")
    print(f"Images Without Labels : {images_without_labels}")

    print("\nCLASS-WISE IMAGE COUNT")
    print("-" * 75)

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_name:<20} : "
            f"{class_image_count[class_name]:>6} images"
        )

    print("\nCLASS-WISE BOUNDING BOX COUNT")
    print("-" * 75)

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_name:<20} : "
            f"{class_box_count[class_name]:>6} boxes"
        )

    return {
        "images": total_images,
        "class_images": dict(class_image_count),
        "class_boxes": dict(class_box_count)
    }


# ============================================================
# RUN TRAIN / VAL / TEST
# ============================================================

results = {}

for split in ["train", "val", "test"]:

    results[split] = analyze_split(split)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n\n")

print("=" * 100)
print("RUNWAY.AI DATASET SUMMARY")
print("=" * 100)

print(
    f"{'Split':<12}"
    f"{'Images':<12}"
    f"{'Crack':<15}"
    f"{'Debris':<15}"
    f"{'Water':<15}"
    f"{'Pavement':<15}"
)

print("-" * 100)

for split in ["train", "val", "test"]:

    result = results.get(split)

    if result is None:
        continue

    print(
        f"{split:<12}"
        f"{result['images']:<12}"
        f"{result['class_images'].get('crack', 0):<15}"
        f"{result['class_images'].get('debris', 0):<15}"
        f"{result['class_images'].get('water', 0):<15}"
        f"{result['class_images'].get('pavement_damage', 0):<15}"
    )


# ============================================================
# TOTAL BOUNDING BOXES
# ============================================================

total_boxes = defaultdict(int)

for split in ["train", "val", "test"]:

    result = results.get(split)

    if result is None:
        continue

    for class_name, count in result["class_boxes"].items():

        total_boxes[class_name] += count


print("\n")
print("=" * 75)
print("TOTAL BOUNDING BOX INSTANCES")
print("=" * 75)

grand_total = 0

for class_name in CLASS_NAMES.values():

    count = total_boxes[class_name]

    grand_total += count

    print(
        f"{class_name:<20} : "
        f"{count:>7} boxes"
    )

print("-" * 75)

print(
    f"{'TOTAL':<20} : "
    f"{grand_total:>7} boxes"
)
