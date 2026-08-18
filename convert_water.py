from pathlib import Path
import shutil
import random
from collections import Counter

# ============================================================
# PATHS
# ============================================================

SOURCE = Path(
    "dataset/raw/Stagnant water and Wet surface Dataset"
)

OUTPUT = Path("dataset/water_yolo")

# Original dataset:
# 0 = water
# 1 = wet surface

ORIGINAL_WATER_CLASS = 0

# Final project:
# 0 = crack
# 1 = debris
# 2 = water
# 3 = pavement_damage

FINAL_WATER_CLASS = 2

RANDOM_SEED = 42


# ============================================================
# CLEAN OLD OUTPUT
# ============================================================

if OUTPUT.exists():
    print("Removing old water_yolo dataset...")
    shutil.rmtree(OUTPUT)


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
# FIND IMAGE BESIDE LABEL
# ============================================================

def find_image(label_file):

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG"
    ]

    # IMPORTANT:
    # Only accept image beside corresponding label.
    # This avoids pairing with another image having same filename.

    for ext in extensions:

        candidate = label_file.with_suffix(ext)

        if candidate.exists():
            return candidate

    return None


# ============================================================
# FIND LABEL FILES
# ============================================================

txt_files = []

for file in SOURCE.rglob("*.txt"):

    if file.name.lower() == "classes.txt":
        continue

    txt_files.append(file)


print("\n======================================")
print("SOURCE DATASET")
print("======================================")

print("Annotation files found:", len(txt_files))


# ============================================================
# EXTRACT PURE WATER ANNOTATIONS
# ============================================================

valid_items = []

statistics = Counter()


for label_file in txt_files:

    try:
        lines = label_file.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()

    except Exception:
        statistics["unreadable_labels"] += 1
        continue


    water_labels = []


    for line in lines:

        parts = line.strip().split()

        if len(parts) != 5:
            statistics["invalid_lines"] += 1
            continue


        try:

            class_id = int(float(parts[0]))

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

        except ValueError:

            statistics["invalid_lines"] += 1
            continue


        # --------------------------------------------
        # Ignore wet surface completely
        # --------------------------------------------

        if class_id != ORIGINAL_WATER_CLASS:
            continue


        # --------------------------------------------
        # Validate YOLO coordinates
        # --------------------------------------------

        if not (
            0 <= x <= 1
            and 0 <= y <= 1
            and 0 < w <= 1
            and 0 < h <= 1
        ):

            statistics["invalid_boxes"] += 1
            continue


        # --------------------------------------------
        # Convert:
        # original class 0
        # ->
        # final project class 2
        # --------------------------------------------

        water_labels.append(

            f"{FINAL_WATER_CLASS} "
            f"{x:.6f} "
            f"{y:.6f} "
            f"{w:.6f} "
            f"{h:.6f}"

        )


    # No water in this image
    if not water_labels:
        continue


    image_file = find_image(label_file)


    if image_file is None:

        statistics["missing_images"] += 1
        continue


    valid_items.append(
        (
            label_file,
            image_file,
            water_labels
        )
    )


print("Water images found:", len(valid_items))


# ============================================================
# REMOVE DUPLICATE IMAGE PATHS
# ============================================================

unique_items = {}

for item in valid_items:

    image_path = item[1].resolve()

    unique_items[image_path] = item


valid_items = list(unique_items.values())


print(
    "Unique water images:",
    len(valid_items)
)


# ============================================================
# SHUFFLE
# ============================================================

random.seed(RANDOM_SEED)

random.shuffle(valid_items)


# ============================================================
# SPLIT 70 / 20 / 10
# ============================================================

total = len(valid_items)

train_count = int(total * 0.70)

val_count = int(total * 0.20)


train_items = valid_items[
    :train_count
]

val_items = valid_items[
    train_count:
    train_count + val_count
]

test_items = valid_items[
    train_count + val_count:
]


splits = {

    "train": train_items,

    "val": val_items,

    "test": test_items

}


# ============================================================
# COPY DATA
# ============================================================

split_box_counts = {}


for split, items in splits.items():

    print(
        f"\nProcessing {split}: "
        f"{len(items)} images"
    )


    box_count = 0


    for index, (
        label_file,
        image_file,
        labels
    ) in enumerate(items):


        # Unique standardized filename

        image_suffix = (
            image_file.suffix.lower()
        )


        new_stem = (
            f"water_{split}_{index:05d}"
        )


        new_image_name = (
            new_stem + image_suffix
        )


        image_destination = (

            OUTPUT
            / "images"
            / split
            / new_image_name

        )


        label_destination = (

            OUTPUT
            / "labels"
            / split
            / f"{new_stem}.txt"

        )


        shutil.copy2(
            image_file,
            image_destination
        )


        label_destination.write_text(

            "\n".join(labels) + "\n",

            encoding="utf-8"

        )


        box_count += len(labels)


    split_box_counts[split] = box_count


# ============================================================
# FINAL REPORT
# ============================================================

print("\n")
print("======================================")
print("WATER DATASET CONVERSION COMPLETE")
print("======================================")


total_images = 0
total_boxes = 0


for split in [
    "train",
    "val",
    "test"
]:

    image_count = len(
        list(
            (
                OUTPUT
                / "images"
                / split
            ).glob("*")
        )
    )


    label_count = len(
        list(
            (
                OUTPUT
                / "labels"
                / split
            ).glob("*.txt")
        )
    )


    boxes = split_box_counts[split]


    total_images += image_count
    total_boxes += boxes


    print(
        f"{split:5} : "
        f"{image_count:5} images | "
        f"{label_count:5} labels | "
        f"{boxes:6} water boxes"
    )


print("--------------------------------------")

print(
    f"TOTAL : "
    f"{total_images} images | "
    f"{total_boxes} water boxes"
)


print("\nClass mapping:")

print(
    "Original 0 (water)"
    " -> Final 2 (water)"
)

print(
    "Original 1 (wet surface)"
    " -> IGNORED"
)


if statistics:

    print("\nSkipped/problematic data:")

    for key, value in statistics.items():

        print(
            f"{key}: {value}"
        )


print("\nDone!")