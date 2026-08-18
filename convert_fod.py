import os
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# -----------------------------
# PATHS
# -----------------------------
VOC_DIR = Path(
    "dataset/raw/FODPascalVOCFormat-V.2.1/VOC2007"
)

IMAGE_DIR = VOC_DIR / "JPEGImages"
ANNOTATION_DIR = VOC_DIR / "Annotations"

OUTPUT_DIR = Path("dataset/fod_yolo")

# YOLO folders
for split in ["train", "val", "test"]:
    (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


# -----------------------------
# XML → YOLO conversion
# -----------------------------
def convert_annotation(xml_file):

    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find("size")

    img_width = int(size.find("width").text)
    img_height = int(size.find("height").text)

    yolo_labels = []

    for obj in root.findall("object"):

        bbox = obj.find("bndbox")

        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Convert Pascal VOC → YOLO
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height

        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height

        # All FOD objects become class 0 = debris
        class_id = 0

        yolo_labels.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

    return yolo_labels


# -----------------------------
# Get XML files
# -----------------------------
xml_files = list(ANNOTATION_DIR.glob("*.xml"))

print("Total annotations:", len(xml_files))

random.seed(42)
random.shuffle(xml_files)


# -----------------------------
# Dataset split
# 70% Train
# 20% Validation
# 10% Test
# -----------------------------
total = len(xml_files)

train_end = int(total * 0.70)
val_end = int(total * 0.90)

splits = {
    "train": xml_files[:train_end],
    "val": xml_files[train_end:val_end],
    "test": xml_files[val_end:]
}


# -----------------------------
# Convert files
# -----------------------------
for split, files in splits.items():

    print(f"\nProcessing {split}: {len(files)} files")

    for xml_file in files:

        filename = xml_file.stem

        # Find corresponding image
        image_file = IMAGE_DIR / f"{filename}.jpg"

        if not image_file.exists():
            image_file = IMAGE_DIR / f"{filename}.JPG"

        if not image_file.exists():
            image_file = IMAGE_DIR / f"{filename}.jpeg"

        if not image_file.exists():
            print("Image missing:", filename)
            continue

        labels = convert_annotation(xml_file)

        # Copy image
        destination_image = (
            OUTPUT_DIR / "images" / split / image_file.name
        )

        shutil.copy2(image_file, destination_image)

        # Create YOLO label
        label_file = (
            OUTPUT_DIR / "labels" / split / f"{filename}.txt"
        )

        with open(label_file, "w") as f:
            f.write("\n".join(labels))


print("\n--------------------------------")
print("FOD-A conversion completed!")
print("--------------------------------")

for split in ["train", "val", "test"]:

    image_count = len(
        list((OUTPUT_DIR / "images" / split).glob("*"))
    )

    label_count = len(
        list((OUTPUT_DIR / "labels" / split).glob("*.txt"))
    )

    print(
        f"{split}: "
        f"{image_count} images | "
        f"{label_count} labels"
    )

print("\nClass 0 = debris")