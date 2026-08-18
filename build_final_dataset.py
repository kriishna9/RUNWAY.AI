from pathlib import Path
import shutil
import random
from collections import defaultdict

# ============================================================
# PATHS
# ============================================================

RDD = Path("dataset/rdd_yolo")
FOD = Path("dataset/fod_yolo")
WATER = Path("dataset/water_yolo_clean")

FINAL = Path("dataset/final_dataset")

random.seed(42)


# ============================================================
# FINAL CLASS MAPPING
# ============================================================

CLASS_NAMES = {
    0: "crack",
    1: "debris",
    2: "water",
    3: "pavement_damage"
}


# ============================================================
# DATASET LIMITS
# ============================================================
#
# Water images contain many bounding boxes,
# therefore water image count is kept much lower.
#
# All images containing pavement_damage will be retained.
# ============================================================

LIMITS = {

    "train": {
        "crack": 1200,
        "debris": 1200,
        "water": 900
    },

    "val": {
        "crack": 350,
        "debris": 350,
        "water": 250
    },

    "test": {
        "crack": 180,
        "debris": 180,
        "water": 120
    }
}


# ============================================================
# REMOVE OLD FINAL DATASET
# ============================================================

if FINAL.exists():

    print("Removing old final dataset...")

    shutil.rmtree(FINAL)


# ============================================================
# CREATE FINAL DIRECTORIES
# ============================================================

for split in ["train", "val", "test"]:

    (FINAL / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (FINAL / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# FIND CORRESPONDING IMAGE
# ============================================================

def find_image(dataset, split, label_file):

    image_dir = dataset / "images" / split

    extensions = [
        ".jpg",
        ".JPG",
        ".jpeg",
        ".JPEG",
        ".png",
        ".PNG"
    ]

    for extension in extensions:

        image_file = (
            image_dir /
            f"{label_file.stem}{extension}"
        )

        if image_file.exists():
            return image_file

    return None


# ============================================================
# READ CLASSES FROM YOLO LABEL
# ============================================================

def get_classes(label_file):

    classes = []

    try:

        lines = label_file.read_text().splitlines()

    except Exception:

        return classes


    for line in lines:

        parts = line.strip().split()

        if len(parts) != 5:
            continue

        try:

            class_id = int(parts[0])

            classes.append(class_id)

        except ValueError:

            continue

    return classes


# ============================================================
# SAVE IMAGE + LABEL
# ============================================================

def save_item(
    image,
    label_text,
    split,
    prefix
):

    new_image_name = (
        f"{prefix}_{image.name}"
    )

    destination_image = (
        FINAL /
        "images" /
        split /
        new_image_name
    )

    destination_label = (
        FINAL /
        "labels" /
        split /
        f"{Path(new_image_name).stem}.txt"
    )

    shutil.copy2(
        image,
        destination_image
    )

    destination_label.write_text(
        label_text.strip() + "\n"
    )


# ============================================================
# ADD RDD DATASET
# ============================================================
#
# Existing mapping:
#
# 0 = crack
# 3 = pavement_damage
#
# Strategy:
#
# Keep ALL images containing pavement_damage.
#
# Sample pure crack images.
# ============================================================

def add_rdd(split):

    label_directory = (
        RDD /
        "labels" /
        split
    )

    label_files = list(
        label_directory.glob("*.txt")
    )

    damage_files = []

    crack_only_files = []


    for label_file in label_files:

        classes = get_classes(
            label_file
        )

        if not classes:
            continue


        # Keep every damage-containing image

        if 3 in classes:

            damage_files.append(
                label_file
            )


        # Pure crack image

        elif 0 in classes:

            crack_only_files.append(
                label_file
            )


    # Randomize crack dataset

    random.shuffle(
        crack_only_files
    )


    crack_limit = (
        LIMITS[split]["crack"]
    )


    crack_only_files = (
        crack_only_files[
            :crack_limit
        ]
    )


    selected_files = (
        damage_files +
        crack_only_files
    )


    added = 0


    for label_file in selected_files:

        image = find_image(
            RDD,
            split,
            label_file
        )

        if image is None:
            continue


        label_text = (
            label_file
            .read_text()
            .strip()
        )


        if not label_text:
            continue


        save_item(
            image,
            label_text,
            split,
            "rdd"
        )


        added += 1


    return (
        added,
        len(damage_files),
        len(crack_only_files)
    )


# ============================================================
# ADD FOD DATASET
# ============================================================
#
# Existing FOD mapping:
#
# 0 = debris
#
# Convert to:
#
# 1 = debris
# ============================================================

def add_fod(split):

    label_directory = (
        FOD /
        "labels" /
        split
    )


    label_files = list(
        label_directory.glob("*.txt")
    )


    random.shuffle(
        label_files
    )


    limit = (
        LIMITS[split]["debris"]
    )


    label_files = (
        label_files[:limit]
    )


    added = 0


    for label_file in label_files:

        image = find_image(
            FOD,
            split,
            label_file
        )


        if image is None:
            continue


        new_lines = []


        for line in (
            label_file
            .read_text()
            .splitlines()
        ):

            parts = (
                line
                .strip()
                .split()
            )


            if len(parts) != 5:
                continue


            # Convert FOD class
            # 0 → 1

            parts[0] = "1"


            new_lines.append(
                " ".join(parts)
            )


        if not new_lines:
            continue


        save_item(
            image,
            "\n".join(new_lines),
            split,
            "fod"
        )


        added += 1


    return added


# ============================================================
# ADD WATER DATASET
# ============================================================
#
# Water dataset already converted:
#
# 2 = water
#
# Because each image contains many water boxes,
# only a small number of images are sampled.
# ============================================================

def add_water(split):

    label_directory = (
        WATER /
        "labels" /
        split
    )


    label_files = list(
        label_directory.glob("*.txt")
    )


    random.shuffle(
        label_files
    )


    limit = (
        LIMITS[split]["water"]
    )


    label_files = (
        label_files[:limit]
    )


    added = 0


    for label_file in label_files:

        image = find_image(
            WATER,
            split,
            label_file
        )


        if image is None:
            continue


        label_text = (
            label_file
            .read_text()
            .strip()
        )


        if not label_text:
            continue


        save_item(
            image,
            label_text,
            split,
            "water"
        )


        added += 1


    return added


# ============================================================
# BUILD FINAL DATASET
# ============================================================

print("\n")
print("=" * 55)

print(
    "BUILDING BALANCED RUNWAY DEFECT DATASET"
)

print("=" * 55)


for split in [
    "train",
    "val",
    "test"
]:

    print(
        f"\n--- {split.upper()} ---"
    )


    (
        rdd_total,
        damage_images,
        crack_images

    ) = add_rdd(split)


    debris_images = (
        add_fod(split)
    )


    water_images = (
        add_water(split)
    )


    print(
        "RDD total images       :",
        rdd_total
    )

    print(
        "Damage-containing imgs :",
        damage_images
    )

    print(
        "Pure crack images      :",
        crack_images
    )

    print(
        "Debris images          :",
        debris_images
    )

    print(
        "Water images           :",
        water_images
    )


# ============================================================
# IMAGE COUNTS
# ============================================================

print("\n")

print("=" * 55)

print(
    "FINAL IMAGE COUNTS"
)

print("=" * 55)


for split in [
    "train",
    "val",
    "test"
]:

    images = list(
        (
            FINAL /
            "images" /
            split
        ).glob("*")
    )


    labels = list(
        (
            FINAL /
            "labels" /
            split
        ).glob("*.txt")
    )


    print(
        f"{split}: "
        f"{len(images)} images | "
        f"{len(labels)} labels"
    )


# ============================================================
# COUNT BOUNDING BOXES
# ============================================================

overall_counts = defaultdict(int)


print("\n")

print("=" * 55)

print(
    "BOUNDING BOX COUNTS PER SPLIT"
)

print("=" * 55)


for split in [
    "train",
    "val",
    "test"
]:

    split_counts = defaultdict(int)


    label_directory = (
        FINAL /
        "labels" /
        split
    )


    for label_file in (
        label_directory.glob("*.txt")
    ):

        for line in (
            label_file
            .read_text()
            .splitlines()
        ):

            parts = (
                line
                .strip()
                .split()
            )


            if len(parts) != 5:
                continue


            try:

                class_id = int(
                    parts[0]
                )

            except ValueError:

                continue


            split_counts[
                class_id
            ] += 1


            overall_counts[
                class_id
            ] += 1


    print(
        f"\n{split.upper()}"
    )


    for class_id in range(4):

        print(
            f"{class_id} "
            f"{CLASS_NAMES[class_id]:18} : "
            f"{split_counts[class_id]}"
        )


# ============================================================
# OVERALL COUNTS
# ============================================================

print("\n")

print("=" * 55)

print(
    "OVERALL BOUNDING BOX COUNTS"
)

print("=" * 55)


for class_id in range(4):

    print(
        f"{class_id} "
        f"{CLASS_NAMES[class_id]:18} : "
        f"{overall_counts[class_id]}"
    )


# ============================================================
# VALIDATE CLASS IDs
# ============================================================

invalid_classes = set()


for split in [
    "train",
    "val",
    "test"
]:

    label_directory = (
        FINAL /
        "labels" /
        split
    )


    for label_file in (
        label_directory.glob("*.txt")
    ):

        for line in (
            label_file
            .read_text()
            .splitlines()
        ):

            parts = (
                line
                .strip()
                .split()
            )


            if len(parts) != 5:
                continue


            try:

                class_id = int(
                    parts[0]
                )

            except ValueError:

                continue


            if class_id not in [
                0,
                1,
                2,
                3
            ]:

                invalid_classes.add(
                    class_id
                )


# ============================================================
# FINAL VALIDATION REPORT
# ============================================================

print("\n")

print("=" * 55)

print(
    "DATASET VALIDATION"
)

print("=" * 55)


if invalid_classes:

    print(
        "ERROR: Invalid class IDs:",
        invalid_classes
    )

else:

    print(
        "Class IDs valid: YES"
    )


print("\nFinal Class Mapping")

print(
    "0 = crack"
)

print(
    "1 = debris"
)

print(
    "2 = water"
)

print(
    "3 = pavement_damage"
)


print("\n")

print("=" * 55)

print(
    "BALANCED DATASET BUILD COMPLETED"
)

print("=" * 55)