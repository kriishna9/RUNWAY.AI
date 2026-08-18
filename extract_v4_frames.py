from pathlib import Path
# pyrefly: ignore [missing-import]
import cv2
import shutil

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_DIR = BASE_DIR / "videos"

OUTPUT_DIR = (
    BASE_DIR /
    "dataset" /
    "v4_raw_frames"
)

# Videos jinse frames lene hain
VIDEOS = [
    "airpot1.mp4",
    "second.mp4",
    "3rd.MP4"
]

# Har 30th frame save hoga
FRAME_INTERVAL = 30

# Maximum frames per video
MAX_FRAMES_PER_VIDEO = 250


# ============================================================
# RESET OUTPUT
# ============================================================

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXTRACT FUNCTION
# ============================================================

def extract_frames(video_name):

    video_path = VIDEO_DIR / video_name

    if not video_path.exists():

        print()
        print("Video not found:")
        print(video_path)

        return 0


    cap = cv2.VideoCapture(
        str(video_path)
    )


    if not cap.isOpened():

        print(
            f"Could not open {video_name}"
        )

        return 0


    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    print()
    print("=" * 55)
    print("VIDEO:", video_name)
    print("=" * 55)

    print(
        "Total frames:",
        total_frames
    )

    print(
        f"FPS: {fps:.2f}"
    )


    frame_number = 0
    saved = 0


    video_stem = Path(
        video_name
    ).stem


    while True:

        success, frame = cap.read()

        if not success:
            break


        if (
            frame_number %
            FRAME_INTERVAL == 0
        ):

            output_name = (
                f"{video_stem}_"
                f"{frame_number:06d}.jpg"
            )

            output_path = (
                OUTPUT_DIR /
                output_name
            )

            cv2.imwrite(
                str(output_path),
                frame
            )

            saved += 1


        if saved >= MAX_FRAMES_PER_VIDEO:
            break


        frame_number += 1


    cap.release()

    print(
        "Frames saved:",
        saved
    )

    return saved


# ============================================================
# PROCESS VIDEOS
# ============================================================

print()
print("=" * 55)
print("V4 FRAME EXTRACTION")
print("=" * 55)

total_saved = 0


for video in VIDEOS:

    total_saved += extract_frames(
        video
    )


# ============================================================
# RESULT
# ============================================================

print()
print("=" * 55)
print("EXTRACTION COMPLETE")
print("=" * 55)

print(
    "Total frames saved:",
    total_saved
)

print()
print(
    "Frames location:"
)

print(
    OUTPUT_DIR
)