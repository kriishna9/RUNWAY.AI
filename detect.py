# pyrefly: ignore [missing-import]

from pathlib import Path
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
import sys

# ============================================================
# AI DRONE RUNWAY INSPECTION SYSTEM
# Video Detection - Permanent Version
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# detect.py jis folder me hai, wahi project root
BASE_DIR = Path(__file__).resolve().parent

# Final V3 model
MODEL_PATH = BASE_DIR / "models" / "best.pt"

# ------------------------------------------------------------
# VIDEO CHANGE KARNE KE LIYE SIRF YE LINE CHANGE KARNA HAI
# ------------------------------------------------------------

VIDEO_NAME = "4th.MP4"

VIDEO_PATH = BASE_DIR / "videos" / VIDEO_NAME

# Permanent output location
OUTPUT_PROJECT = BASE_DIR / "results"
OUTPUT_NAME = "runway_detection"

OUTPUT_DIR = OUTPUT_PROJECT / OUTPUT_NAME


# ============================================================
# 2. SETTINGS
# ============================================================

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 960


# ============================================================
# 3. CHECK MODEL
# ============================================================

if not MODEL_PATH.exists():

    print("\nERROR: Model nahi mila!")
    print("Expected:")
    print(MODEL_PATH)

    sys.exit(1)


# ============================================================
# 4. CHECK VIDEO
# ============================================================

if not VIDEO_PATH.exists():

    print("\nERROR: Video nahi mila!")
    print("Expected:")
    print(VIDEO_PATH)

    print("\nMake sure:")
    print(f"videos/{VIDEO_NAME}")

    sys.exit(1)


# ============================================================
# 5. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_PROJECT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 6. LOAD MODEL
# ============================================================

print("\n" + "=" * 55)
print("AI DRONE RUNWAY INSPECTION")
print("=" * 55)

print("\nLoading V3 model...")
print(MODEL_PATH)

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")


# ============================================================
# 7. RUN DETECTION
# ============================================================

print("\nStarting runway inspection...")

print("\nInput video:")
print(VIDEO_PATH)

print("\nConfidence threshold:")
print(CONFIDENCE)


results = model.predict(

    # Input video
    source=str(VIDEO_PATH),

    # Minimum detection confidence
    conf=CONFIDENCE,

    # NMS IoU threshold
    iou=IOU_THRESHOLD,

    # YOLO input resolution
    imgsz=IMAGE_SIZE,

    # Save annotated video
    save=True,

    # IMPORTANT:
    # Absolute output path
    project=str(OUTPUT_PROJECT),

    # Folder inside results/
    name=OUTPUT_NAME,

    # Reuse same folder
    exist_ok=True,

    # Show labels
    show_labels=True,

    # Show confidence
    show_conf=True,

    # Show bounding boxes
    show_boxes=True,

    # Terminal information
    verbose=True
)


# ============================================================
# 8. FINISHED
# ============================================================

print("\n" + "=" * 55)
print("RUNWAY INSPECTION COMPLETED")
print("=" * 55)

print("\nInput video:")
print(VIDEO_PATH)

print("\nModel used:")
print(MODEL_PATH)

print("\nConfidence:")
print(CONFIDENCE)

print("\nDetection result saved inside:")
print(OUTPUT_DIR)

print("\nDone!")