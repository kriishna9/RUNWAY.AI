from pathlib import Path
import shutil
from collections import defaultdict

# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent

# Existing V3 dataset
V3 = BASE / "dataset" / "final_dataset"

# New converted roadway-water dataset
ROAD_WATER = BASE / "dataset" / "roadway_water_yolo"

# Hard negatives extracted from your actual videos
DRY_NEGATIVE = (
    BASE / "dataset" / "v4_selected" / "dry_negative"
)

# New V4 dataset
V4 = BASE / "dataset" / "final_dataset_v4"


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "crack",
    1: "debris",
    2: "water",
    3: "pavement_damage"
}


# ============================================================
# REMOVE OLD V4 ONLY
# ============================================================

if V4.exists():

    print("Removing old final_dataset_v4...")

    shutil.rmtree(V4)


# ============================================================
# CREATE V4 DIRECTORIES
# ============================================================

for split in ["train", "val", "test"]:

    (V4 / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (V4 / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG"
}


# ============================================================
# COPY V3
# ============================================================

def copy_v3(split):

    source_images = V3 / "images" / split
    source_labels = V3 / "labels" / split

    added = 0

    for image in source_images.iterdir():

        if image.suffix not in IMAGE_EXTENSIONS:
            continue

        label = (
            source_labels /
            f"{image.stem}.txt"
        )

        if not label.exists():
            print(
                "WARNING: Missing V3 label:",
                image.name
            )
            continue

        destination_image = (
            V4 /
            "images" /
            split /
            image.name
        )

        destination_label = (
            V4 /
            "labels" /
            split /
            label.name
        )

        shutil.copy2(
            image,
            destination_image
        )

        shutil.copy2(
            label,
            destination_label
        )

        added += 1

    return added


# ============================================================
# ADD NEW ROADWAY WATER
# ============================================================

def add_road_water(split):

    source_images = (
        ROAD_WATER /
        "images" /
        split
    )

    source_labels = (
        ROAD_WATER /
        "labels" /
        split
    )

    added = 0

    for image in source_images.iterdir():

        if image.suffix not in IMAGE_EXTENSIONS:
            continue

        label = (
            source_labels /
            f"{image.stem}.txt"
        )

        if not label.exists():
            continue

        # Additional prefix protects against
        # accidental filename collision
        new_name = (
            f"v4rw_{image.name}"
        )

        destination_image = (
            V4 /
            "images" /
            split /
            new_name
        )

        destination_label = (
            V4 /
            "labels" /
            split /
            f"{Path(new_name).stem}.txt"
        )

        shutil.copy2(
            image,
            destination_image
        )

        shutil.copy2(
            label,
            destination_label
        )

        added += 1

    return added


# ============================================================
# GET DRY NEGATIVE IMAGES
# ============================================================

def get_negative_images():

    images = []

    if not DRY_NEGATIVE.exists():
        return images

    for file in DRY_NEGATIVE.iterdir():

        if (
            file.is_file()
            and file.suffix in IMAGE_EXTENSIONS
        ):
            images.append(file)

    return sorted(images)


# ============================================================
# ADD HARD NEGATIVES
# ============================================================

def add_negatives():

    negatives = get_negative_images()

    print(
        "\nHard-negative images found:",
        len(negatives)
    )

    # Deterministic split:
    # 70% train
    # 20% val
    # 10% test

    total = len(negatives)

    train_end = int(total * 0.70)
    val_end = int(total * 0.90)

    splits = {

        "train":
            negatives[:train_end],

        "val":
            negatives[
                train_end:val_end
            ],

        "test":
            negatives[val_end:]
    }

    results = {}

    for split, images in splits.items():

        added = 0

        for index, image in enumerate(images):

            new_name = (
                f"hardneg_{index:04d}_"
                f"{image.name}"
            )

            destination_image = (
                V4 /
                "images" /
                split /
                new_name
            )

            destination_label = (
                V4 /
                "labels" /
                split /
                f"{Path(new_name).stem}.txt"
            )

            shutil.copy2(
                image,
                destination_image
            )

            # IMPORTANT:
            # Empty label = background image
            destination_label.write_text("")

            added += 1

        results[split] = added

    return results


# ============================================================
# BUILD DATASET
# ============================================================

print()
print("=" * 60)
print("BUILDING FINAL RUNWAY DATASET V4")
print("=" * 60)


v3_counts = {}
roadwater_counts = {}


for split in ["train", "val", "test"]:

    print(
        f"\n--- {split.upper()} ---"
    )

    v3_added = copy_v3(split)

    water_added = add_road_water(split)

    v3_counts[split] = v3_added
    roadwater_counts[split] = water_added

    print(
        "V3 images copied       :",
        v3_added
    )

    print(
        "New roadway-water imgs :",
        water_added
    )


negative_counts = add_negatives()


# ============================================================
# FINAL IMAGE COUNTS
# ============================================================

print()
print("=" * 60)
print("FINAL V4 IMAGE COUNTS")
print("=" * 60)


for split in ["train", "val", "test"]:

    image_count = sum(
        1
        for file in (
            V4 /
            "images" /
            split
        ).iterdir()
        if file.suffix in IMAGE_EXTENSIONS
    )

    label_count = len(
        list(
            (
                V4 /
                "labels" /
                split
            ).glob("*.txt")
        )
    )

    print(
        f"{split}: "
        f"{image_count} images | "
        f"{label_count} labels"
    )


# ============================================================
# COUNT BOXES
# ============================================================

overall_counts = defaultdict(int)


print()
print("=" * 60)
print("V4 BOUNDING BOX COUNTS")
print("=" * 60)


for split in ["train", "val", "test"]:

    split_counts = defaultdict(int)

    label_dir = (
        V4 /
        "labels" /
        split
    )

    for label_file in label_dir.glob("*.txt"):

        for line in label_file.read_text().splitlines():

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])

            except ValueError:
                continue

            split_counts[class_id] += 1
            overall_counts[class_id] += 1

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
# VALIDATE LABELS
# ============================================================

invalid_classes = set()

invalid_coordinates = 0


for split in ["train", "val", "test"]:

    label_dir = (
        V4 /
        "labels" /
        split
    )

    for label_file in label_dir.glob("*.txt"):

        for line in label_file.read_text().splitlines():

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            try:

                class_id = int(parts[0])

                coords = list(
                    map(
                        float,
                        parts[1:]
                    )
                )

            except ValueError:
                continue

            if class_id not in CLASS_NAMES:

                invalid_classes.add(
                    class_id
                )

            # YOLO coordinates should
            # normally remain within 0..1

            if any(
                value < 0 or value > 1
                for value in coords
            ):

                invalid_coordinates += 1


# ============================================================
# OVERALL COUNTS
# ============================================================

print()
print("=" * 60)
print("OVERALL V4 BOX COUNTS")
print("=" * 60)


for class_id in range(4):

    print(
        f"{class_id} "
        f"{CLASS_NAMES[class_id]:18} : "
        f"{overall_counts[class_id]}"
    )


# ============================================================
# HARD NEGATIVE REPORT
# ============================================================

print()
print("=" * 60)
print("HARD NEGATIVE COUNTS")
print("=" * 60)


for split in ["train", "val", "test"]:

    print(
        f"{split}: "
        f"{negative_counts.get(split, 0)}"
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

print()
print("=" * 60)
print("V4 DATASET VALIDATION")
print("=" * 60)


if invalid_classes:

    print(
        "ERROR - Invalid classes:",
        invalid_classes
    )

else:

    print(
        "Class IDs valid       : YES"
    )


if invalid_coordinates:

    print(
        "Invalid coordinates   :",
        invalid_coordinates
    )

else:

    print(
        "Coordinates valid     : YES"
    )


print()
print("Final class mapping:")

print("0 = crack")
print("1 = debris")
print("2 = water")
print("3 = pavement_damage")


print()
print("V3 dataset preserved:")
print(V3)

print()
print("New V4 dataset:")
print(V4)


print()
print("=" * 60)
print("FINAL DATASET V4 BUILD COMPLETE")
print("=" * 60)