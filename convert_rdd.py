from pathlib import Path
import xml.etree.ElementTree as ET
import shutil
import random

# ==========================================
# SOURCE DATASETS
# ==========================================

SOURCES = [
    Path("dataset/raw/China_Drone"),
    Path("dataset/raw/China_MotorBike")
]

OUTPUT = Path("dataset/rdd_yolo")

# Final project classes
CLASS_MAP = {
    "D00": 0,   # Longitudinal crack
    "D10": 0,   # Transverse crack
    "D20": 0,   # Alligator crack
    "D40": 3    # Pothole / pavement damage
}


# ==========================================
# FIND ALL XML FILES
# ==========================================

xml_files = []

for source in SOURCES:
    xml_files.extend(source.rglob("*.xml"))

print("XML files found:", len(xml_files))

if len(xml_files) == 0:
    print("ERROR: No XML files found.")
    exit()


# ==========================================
# CREATE OUTPUT FOLDERS
# ==========================================

for split in ["train", "val", "test"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# FIND IMAGE
# ==========================================

def find_image(stem):

    extensions = [
        ".jpg", ".JPG",
        ".jpeg", ".JPEG",
        ".png", ".PNG"
    ]

    for source in SOURCES:

        for ext in extensions:

            matches = list(
                source.rglob(stem + ext)
            )

            if matches:
                return matches[0]

    return None


# ==========================================
# XML → YOLO
# ==========================================

def convert_xml(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")

    if size is None:
        return []

    img_width = float(
        size.find("width").text
    )

    img_height = float(
        size.find("height").text
    )

    labels = []

    for obj in root.findall("object"):

        name = obj.find("name").text.strip()

        # Ignore unwanted classes
        if name not in CLASS_MAP:
            continue

        class_id = CLASS_MAP[name]

        bbox = obj.find("bndbox")

        if bbox is None:
            continue

        xmin = float(
            bbox.find("xmin").text
        )

        ymin = float(
            bbox.find("ymin").text
        )

        xmax = float(
            bbox.find("xmax").text
        )

        ymax = float(
            bbox.find("ymax").text
        )

        # Pascal VOC → YOLO

        x_center = (
            ((xmin + xmax) / 2)
            / img_width
        )

        y_center = (
            ((ymin + ymax) / 2)
            / img_height
        )

        width = (
            (xmax - xmin)
            / img_width
        )

        height = (
            (ymax - ymin)
            / img_height
        )

        if width <= 0 or height <= 0:
            continue

        labels.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

    return labels


# ==========================================
# COLLECT VALID DATA
# ==========================================

valid_items = []

for xml_file in xml_files:

    labels = convert_xml(xml_file)

    if not labels:
        continue

    image_file = find_image(
        xml_file.stem
    )

    if image_file is None:

        print(
            "Image missing:",
            xml_file.stem
        )

        continue

    valid_items.append(
        (
            xml_file,
            image_file,
            labels
        )
    )


print(
    "Useful annotated images:",
    len(valid_items)
)


# ==========================================
# SHUFFLE
# ==========================================

random.seed(42)

random.shuffle(valid_items)


# ==========================================
# SPLIT
# 70% train
# 20% val
# 10% test
# ==========================================

total = len(valid_items)

train_end = int(total * 0.70)

val_end = int(total * 0.90)


splits = {

    "train":
        valid_items[:train_end],

    "val":
        valid_items[
            train_end:val_end
        ],

    "test":
        valid_items[val_end:]
}


# ==========================================
# SAVE
# ==========================================

for split, items in splits.items():

    print(
        f"\nProcessing {split}:",
        len(items)
    )

    for index, (
        xml_file,
        image_file,
        labels
    ) in enumerate(items):

        # Prefix prevents filename conflicts
        new_name = (
            f"rdd_{split}_{index}_"
            f"{image_file.name}"
        )

        destination_image = (
            OUTPUT
            / "images"
            / split
            / new_name
        )

        destination_label = (
            OUTPUT
            / "labels"
            / split
            / f"{Path(new_name).stem}.txt"
        )

        shutil.copy2(
            image_file,
            destination_image
        )

        destination_label.write_text(
            "\n".join(labels) + "\n"
        )


# ==========================================
# FINAL REPORT
# ==========================================

print("\n==============================")
print("RDD CONVERSION COMPLETED")
print("==============================")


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

    print(
        f"{split}: "
        f"{image_count} images | "
        f"{label_count} labels"
    )


# ==========================================
# COUNT CLASSES
# ==========================================

crack_count = 0
damage_count = 0

for split in [
    "train",
    "val",
    "test"
]:

    label_folder = (
        OUTPUT
        / "labels"
        / split
    )

    for label_file in (
        label_folder.glob("*.txt")
    ):

        for line in (
            label_file
            .read_text()
            .splitlines()
        ):

            parts = line.split()

            if not parts:
                continue

            if parts[0] == "0":
                crack_count += 1

            elif parts[0] == "3":
                damage_count += 1


print("\n==============================")
print("BOUNDING BOX COUNTS")
print("==============================")

print(
    "0 crack             :",
    crack_count
)

print(
    "3 pavement_damage   :",
    damage_count
)

print("\nDone!")