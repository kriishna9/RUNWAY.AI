# pyrefly: ignore [missing-import]

from pathlib import Path
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from collections import defaultdict
from datetime import datetime
import json
import sys


# ============================================================
# AI DRONE RUNWAY INSPECTION SYSTEM
# Final V4 Inspection + Tracking + Risk Analysis
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

# ------------------------------------------------------------
# VIDEO CHANGE KARNE KE LIYE SIRF YE LINE CHANGE KARO
# ------------------------------------------------------------

VIDEO_NAME = "4th.MP4"

VIDEO_PATH = BASE_DIR / "videos" / VIDEO_NAME

OUTPUT_PROJECT = BASE_DIR / "results"

OUTPUT_NAME = "final_inspection"

OUTPUT_DIR = OUTPUT_PROJECT / OUTPUT_NAME

SUMMARY_PATH = OUTPUT_DIR / "inspection_summary.json"


# ============================================================
# 2. MODEL SETTINGS
# ============================================================

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 960


# ============================================================
# 3. EXPECTED CLASSES
# ============================================================

EXPECTED_CLASSES = {
    0: "crack",
    1: "debris",
    2: "water",
    3: "pavement_damage"
}


# ============================================================
# 4. SEVERITY CONFIGURATION
# ============================================================

# Base severity of each defect type
SEVERITY_MAP = {
    "crack": "MEDIUM",
    "debris": "HIGH",
    "water": "HIGH",
    "pavement_damage": "HIGH"
}

SEVERITY_SCORE = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3
}


# ============================================================
# 5. CHECK MODEL
# ============================================================

if not MODEL_PATH.exists():

    print("\nERROR: Final V4 model not found!")
    print("Expected:")
    print(MODEL_PATH)

    sys.exit(1)


# ============================================================
# 6. CHECK VIDEO
# ============================================================

if not VIDEO_PATH.exists():

    print("\nERROR: Input video not found!")
    print("Expected:")
    print(VIDEO_PATH)

    sys.exit(1)


# ============================================================
# 7. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 8. LOAD FINAL V4 MODEL
# ============================================================

print("\n" + "=" * 60)
print("AI DRONE RUNWAY INSPECTION SYSTEM")
print("=" * 60)

print("\nLoading FINAL V4 model:")
print(MODEL_PATH)

model = YOLO(str(MODEL_PATH))

print("\nModel classes:")
print(model.names)

print("\nFinal V4 model loaded successfully!")


# ============================================================
# 9. STORAGE FOR TRACKED DEFECTS
# ============================================================

# Stores unique tracker IDs for each class
unique_tracks = defaultdict(set)

# Maximum confidence observed for each defect class
max_confidence = defaultdict(float)

# Total raw detections across all frames
raw_detection_count = defaultdict(int)

processed_frames = 0


# ============================================================
# 10. START VIDEO INSPECTION
# ============================================================

print("\n" + "=" * 60)
print("STARTING RUNWAY INSPECTION")
print("=" * 60)

print("\nInput video:")
print(VIDEO_PATH)

print("\nConfidence threshold:")
print(CONFIDENCE)

print("\nImage size:")
print(IMAGE_SIZE)


# ============================================================
# 11. YOLO TRACKING
# ============================================================

results = model.track(

    source=str(VIDEO_PATH),

    # Keep tracker IDs between frames
    persist=True,

    # Detection threshold
    conf=CONFIDENCE,

    # NMS IoU
    iou=IOU_THRESHOLD,

    # Input resolution
    imgsz=IMAGE_SIZE,

    # Save annotated video
    save=True,

    # Output location
    project=str(OUTPUT_PROJECT),

    name=OUTPUT_NAME,

    exist_ok=True,

    # Display settings
    show_labels=True,
    show_conf=True,
    show_boxes=True,

    # Stream prevents all video results
    # being stored in RAM at once
    stream=True,

    verbose=False
)


# ============================================================
# 12. PROCESS TRACKING RESULTS
# ============================================================

print("\nProcessing frames...")


for result in results:

    processed_frames += 1

    boxes = result.boxes

    if boxes is None:
        continue

    if len(boxes) == 0:
        continue


    # --------------------------------------------------------
    # Process every detected object
    # --------------------------------------------------------

    for index in range(len(boxes)):

        class_id = int(
            boxes.cls[index].item()
        )

        confidence = float(
            boxes.conf[index].item()
        )


        # Ignore unexpected classes
        if class_id not in EXPECTED_CLASSES:
            continue


        class_name = EXPECTED_CLASSES[
            class_id
        ]


        # Raw frame-level detection count
        raw_detection_count[
            class_name
        ] += 1


        # Save highest confidence
        if confidence > max_confidence[class_name]:

            max_confidence[
                class_name
            ] = confidence


        # ----------------------------------------------------
        # TRACK ID
        # ----------------------------------------------------

        if boxes.id is not None:

            track_id = int(
                boxes.id[index].item()
            )

            unique_tracks[
                class_name
            ].add(
                track_id
            )


    # Progress every 100 frames
    if processed_frames % 100 == 0:

        print(
            f"Processed frames: "
            f"{processed_frames}"
        )


# ============================================================
# 13. UNIQUE DEFECT COUNTS
# ============================================================

unique_counts = {}


for class_name in EXPECTED_CLASSES.values():

    unique_counts[class_name] = len(
        unique_tracks[class_name]
    )


total_unique_defects = sum(
    unique_counts.values()
)


# ============================================================
# 14. DETERMINE HIGHEST SEVERITY
# ============================================================

highest_severity = "LOW"

highest_score = 1


for defect_name, count in unique_counts.items():

    if count <= 0:
        continue

    severity = SEVERITY_MAP[
        defect_name
    ]

    score = SEVERITY_SCORE[
        severity
    ]

    if score > highest_score:

        highest_score = score
        highest_severity = severity


# ============================================================
# 15. RUNWAY STATUS LOGIC
# ============================================================

crack_count = unique_counts["crack"]

debris_count = unique_counts["debris"]

water_count = unique_counts["water"]

damage_count = unique_counts[
    "pavement_damage"
]


# Critical foreign object / water / pavement damage
if (
    debris_count > 0
    or water_count > 0
    or damage_count > 0
):

    runway_status = "INSPECTION REQUIRED"


# Multiple cracks
elif crack_count >= 3:

    runway_status = "INSPECTION REQUIRED"


# Small number of cracks
elif crack_count > 0:

    runway_status = "MONITOR"


# Nothing detected
else:

    runway_status = "CLEAR"
    highest_severity = "LOW"


# ============================================================
# 16. CREATE INSPECTION SUMMARY
# ============================================================

inspection_time = datetime.now().strftime(
    "%Y-%m-%d %H:%M:%S"
)


summary = {

    "system":
        "AI Drone Runway Inspection System",

    "model_version":
        "V4",

    "video":
        VIDEO_NAME,

    "inspection_time":
        inspection_time,

    "settings": {

        "confidence_threshold":
            CONFIDENCE,

        "iou_threshold":
            IOU_THRESHOLD,

        "image_size":
            IMAGE_SIZE
    },

    "processed_frames":
        processed_frames,

    "unique_defects": {

        "crack":
            crack_count,

        "debris":
            debris_count,

        "water":
            water_count,

        "pavement_damage":
            damage_count
    },

    "total_unique_defects":
        total_unique_defects,

    "maximum_confidence": {

        class_name:
            round(
                max_confidence[class_name],
                4
            )

        for class_name
        in EXPECTED_CLASSES.values()
    },

    "highest_severity":
        highest_severity,

    "runway_status":
        runway_status
}


# ============================================================
# 17. SAVE JSON REPORT
# ============================================================

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 18. TERMINAL INSPECTION REPORT
# ============================================================

print("\n")
print("=" * 60)
print("RUNWAY INSPECTION SUMMARY")
print("=" * 60)

print(
    f"Video              : "
    f"{VIDEO_NAME}"
)

print(
    f"Processed Frames   : "
    f"{processed_frames}"
)

print("-" * 60)

print(
    f"Crack              : "
    f"{crack_count}"
)

print(
    f"Debris             : "
    f"{debris_count}"
)

print(
    f"Water              : "
    f"{water_count}"
)

print(
    f"Pavement Damage    : "
    f"{damage_count}"
)

print("-" * 60)

print(
    f"Total Defects      : "
    f"{total_unique_defects}"
)

print(
    f"Highest Severity   : "
    f"{highest_severity}"
)

print(
    f"Runway Status      : "
    f"{runway_status}"
)

print("=" * 60)


# ============================================================
# 19. OUTPUT LOCATIONS
# ============================================================

print("\nAnnotated video / tracking result:")
print(OUTPUT_DIR)

print("\nJSON inspection report:")
print(SUMMARY_PATH)

print("\nInspection completed successfully!")