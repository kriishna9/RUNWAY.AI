import sys
from pathlib import Path
from datetime import datetime
import sqlite3
import io
import json

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# pyrefly: ignore [missing-import]
import cv2
import streamlit as st

import threading
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import torch

try:
    from database import (
        create_tables,
        create_admin,
        save_inspection,
        get_all_history,
    )
except ImportError:
    from app.database import (
        create_tables,
        create_admin,
        save_inspection,
        get_all_history,
    )

# pyrefly: ignore [missing-import]
from ultralytics import YOLO

# PDF generation
try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )

    REPORTLAB_AVAILABLE = True

except ImportError:
    REPORTLAB_AVAILABLE = False

# ============================================================
# 1. PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

RESULTS_DIR = (
    BASE_DIR
    / "results"
    / "user_inspections"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# INSPECTION HISTORY DATABASE
# ============================================================

def calculate_health_score(counts):

    penalty = (
        counts.get("crack", 0) * 5
        + counts.get("water", 0) * 4
        + counts.get("pavement_damage", 0) * 4
        + counts.get("debris", 0) * 2
    )

    score = max(
        0,
        min(
            100,
            100 - penalty
        )
    )

    if score >= 90:
        label = "GOOD"

    elif score >= 75:
        label = "MONITOR"

    elif score >= 50:
        label = "MAINTENANCE"

    else:
        label = "CRITICAL"

    return score, label

def save_inspection_history(
    summary,
    pdf_path=None
):

    counts = summary.get(
        "unique_defects",
        {}
    )

    score, label = calculate_health_score(
        counts
    )

    summary["health_score"] = score
    summary["health_status"] = label

    summary["pdf_path"] = (
        str(pdf_path)
        if pdf_path
        else None
    )

    # Hardcoding user_id to 1 (Admin) since Auth is removed
    user_id = 1

    try:

        inspection_id = save_inspection(
            int(user_id),
            summary
        )

        summary["inspection_id"] = (
            inspection_id
        )

        return score, label

    except Exception as error:

        st.error(
            "Inspection completed, "
            "but history could not be saved."
        )

        st.exception(
            error
        )

        return score, label

# Initialize database using database.py (This creates the correct schema with user_id)
create_tables()
create_admin()

# ============================================================
# 2. SETTINGS
# ============================================================

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 960
LIVE_CAMERA_CONFIDENCE = 0.25

LIVE_CLASS_THRESHOLDS = {
    "crack": 0.35,
    "debris": 0.35,
    "water": 0.50,
    "pavement_damage": 0.40,
}

CLASS_NAMES = {
    0: "crack",
    1: "debris",
    2: "water",
    3: "pavement_damage",
}

# ============================================================
# 3. PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Runway.AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# 4. PDF REPORT GENERATOR
# ============================================================

def build_pdf_report(summary: dict) -> bytes:
    """
    Generate a PDF inspection report from the completed
    YOLO inspection summary.
    """

    if not REPORTLAB_AVAILABLE:
        raise RuntimeError(
            "ReportLab is not installed. "
            "Run: pip install reportlab"
        )

    defects = summary.get(
        "unique_defects",
        {}
    )

    maximum_confidence = summary.get(
        "maximum_confidence",
        {}
    )

    settings = summary.get(
        "settings",
        {}
    )

    video_name = str(
        summary.get(
            "video",
            "Unknown"
        )
    )

    inspection_time = str(
        summary.get(
            "inspection_time",
            "-"
        )
    )

    model_version = str(
        summary.get(
            "model_version",
            "V4"
        )
    )

    processed_frames = int(
        summary.get(
            "processed_frames",
            0
        )
    )

    total_defects = int(
        summary.get(
            "total_unique_defects",
            0
        )
    )

    crack = int(
        defects.get(
            "crack",
            0
        )
    )

    debris = int(
        defects.get(
            "debris",
            0
        )
    )

    water = int(
        defects.get(
            "water",
            0
        )
    )

    pavement = int(
        defects.get(
            "pavement_damage",
            0
        )
    )

    severity = str(
        summary.get(
            "highest_severity",
            "UNKNOWN"
        )
    )

    runway_status = str(
        summary.get(
            "runway_status",
            "UNKNOWN"
        )
    )

    confidence_threshold = float(
        settings.get(
            "confidence_threshold",
            CONFIDENCE
        )
    )

    iou_threshold = float(
        settings.get(
            "iou_threshold",
            IOU_THRESHOLD
        )
    )

    image_size = int(
        settings.get(
            "image_size",
            IMAGE_SIZE
        )
    )

    # --------------------------------------------------------
    # Create PDF in memory
    # --------------------------------------------------------

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Runway.AI Inspection Report",
        author="Runway.AI",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "RunwayTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#24231F"),
        spaceAfter=5,
    )

    subtitle_style = ParagraphStyle(
        "RunwaySubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#81745D"),
        spaceAfter=18,
    )

    heading_style = ParagraphStyle(
        "RunwayHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#676158"),
        spaceBefore=14,
        spaceAfter=8,
    )

    small_style = ParagraphStyle(
        "RunwaySmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#817B70"),
    )

    story = []

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "RUNWAY.AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "AI DRONE RUNWAY INSPECTION REPORT",
            subtitle_style
        )
    )

    # --------------------------------------------------------
    # Inspection Information
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "INSPECTION INFORMATION",
            heading_style
        )
    )

    information_data = [
        ["Inspection Time", inspection_time],
        ["Input Video", video_name],
        ["Detection Model", f"YOLO · {model_version}"],
        ["Processed Frames", f"{processed_frames:,}"],
        [
            "Confidence Threshold",
            f"{confidence_threshold * 100:.0f}%"
        ],
        [
            "IoU Threshold",
            f"{iou_threshold:.2f}"
        ],
        [
            "YOLO Image Size",
            f"{image_size}px"
        ],
    ]

    information_table = Table(
        information_data,
        colWidths=[
            55 * mm,
            109 * mm
        ]
    )

    information_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#E4DFD3")
            ),
            (
                "BACKGROUND",
                (1, 0),
                (1, -1),
                colors.HexColor("#F4F1E9")
            ),
            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),
            (
                "FONTNAME",
                (1, 0),
                (1, -1),
                "Helvetica"
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, -1),
                colors.HexColor("#3C3A34")
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.35,
                colors.HexColor("#D0C9BB")
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
        ])
    )

    story.append(
        information_table
    )

    # --------------------------------------------------------
    # Defect Summary
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "DEFECT SUMMARY",
            heading_style
        )
    )

    defect_data = [
        ["Defect Type", "Detected"],
        ["Cracks", str(crack)],
        ["Debris", str(debris)],
        ["Water", str(water)],
        ["Pavement Damage", str(pavement)],
        ["TOTAL DEFECTS", str(total_defects)],
    ]

    defect_table = Table(
        defect_data,
        colWidths=[
            125 * mm,
            39 * mm
        ]
    )

    defect_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#DCD6C9")
            ),
            (
                "BACKGROUND",
                (0, 1),
                (-1, -1),
                colors.HexColor("#F4F1E9")
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "FONTNAME",
                (0, 1),
                (-1, -2),
                "Helvetica"
            ),
            (
                "FONTNAME",
                (0, -1),
                (-1, -1),
                "Helvetica-Bold"
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, -1),
                colors.HexColor("#3C3A34")
            ),
            (
                "ALIGN",
                (1, 0),
                (1, -1),
                "RIGHT"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.35,
                colors.HexColor("#D0C9BB")
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
        ])
    )

    story.append(
        defect_table
    )

    # --------------------------------------------------------
    # Inspection Result
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "INSPECTION RESULT",
            heading_style
        )
    )

    result_data = [
        ["Severity", severity],
        ["Runway Status", runway_status],
    ]

    result_table = Table(
        result_data,
        colWidths=[
            55 * mm,
            109 * mm
        ]
    )

    result_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#E4DFD3")
            ),
            (
                "BACKGROUND",
                (1, 0),
                (1, -1),
                colors.HexColor("#F4F1E9")
            ),
            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),
            (
                "FONTNAME",
                (1, 0),
                (1, -1),
                "Helvetica"
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, -1),
                colors.HexColor("#3C3A34")
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.35,
                colors.HexColor("#D0C9BB")
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            ),
        ])
    )

    story.append(
        result_table
    )

    # --------------------------------------------------------
    # Maximum Confidence
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "MAXIMUM DETECTION CONFIDENCE",
            heading_style
        )
    )

    confidence_data = [
        ["Class", "Maximum Confidence"],
        [
            "Crack",
            f"{float(maximum_confidence.get('crack', 0)) * 100:.1f}%"
        ],
        [
            "Debris",
            f"{float(maximum_confidence.get('debris', 0)) * 100:.1f}%"
        ],
        [
            "Water",
            f"{float(maximum_confidence.get('water', 0)) * 100:.1f}%"
        ],
        [
            "Pavement Damage",
            f"{float(maximum_confidence.get('pavement_damage', 0)) * 100:.1f}%"
        ],
    ]

    confidence_table = Table(
        confidence_data,
        colWidths=[
            125 * mm,
            39 * mm
        ]
    )

    confidence_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#DCD6C9")
            ),
            (
                "BACKGROUND",
                (0, 1),
                (-1, -1),
                colors.HexColor("#F4F1E9")
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, -1),
                colors.HexColor("#3C3A34")
            ),
            (
                "ALIGN",
                (1, 0),
                (1, -1),
                "RIGHT"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.35,
                colors.HexColor("#D0C9BB")
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7
            ),
        ])
    )

    story.append(
        confidence_table
    )

    # --------------------------------------------------------
    # Footer text
    # --------------------------------------------------------

    story.append(
        Spacer(
            1,
            18
        )
    )

    story.append(
        Paragraph(
            "This report was generated automatically by "
            "Runway.AI using the YOLO11n computer vision model.",
            small_style
        )
    )

    story.append(
        Spacer(
            1,
            5
        )
    )

    story.append(
        Paragraph(
            "RUNWAY.AI · AI Drone Runway Inspection System",
            small_style
        )
    )

    document.build(
        story
    )

    return pdf_buffer.getvalue()

# ============================================================
# 5. NEUMORPHIC UI
# ============================================================

st.html("""
<style>

/* ==========================================================
   GLOBAL
========================================================== */

.stApp {
    background: #EDE9DF;
    color: #24231F;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

#MainMenu,
footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}

html,
body,
[class*="css"] {
    font-family:
        Inter,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
}

/* ==========================================================
   NAVIGATION
========================================================== */

.nav {
    display: flex;
    align-items: center;
    justify-content: space-between;

    padding: 14px 18px;

    border-radius: 18px;

    background: #EDE9DF;

    box-shadow:
        8px 8px 18px rgba(163, 157, 144, 0.35),
        -8px -8px 18px rgba(255, 255, 255, 0.75);
}

.logo {
    font-size: 21px;
    font-weight: 750;
    letter-spacing: -0.7px;
    color: #24231F;
}

.logo-dot {
    color: #81745D;
}

.online {
    display: inline-flex;
    align-items: center;
    gap: 8px;

    padding: 9px 14px;

    border-radius: 30px;

    background: #EDE9DF;

    box-shadow:
        inset 3px 3px 7px rgba(163, 157, 144, 0.25),
        inset -3px -3px 7px rgba(255, 255, 255, 0.70);

    font-size: 10px;
    font-weight: 700;

    letter-spacing: 1.2px;

    color: #625E55;
}

.online-dot {
    width: 7px;
    height: 7px;

    border-radius: 50%;

    background: #71805E;

    box-shadow:
        0 0 0 3px rgba(113, 128, 94, 0.12);
}

/* ==========================================================
   HERO
========================================================== */

.hero {
    padding-top: 60px;
    padding-bottom: 38px;
}

.eyebrow {
    font-size: 10px;
    letter-spacing: 2.2px;
    font-weight: 700;

    color: #81745D;

    margin-bottom: 15px;
}

.hero-title {
    font-size: 52px;
    line-height: 1.04;

    letter-spacing: -2.3px;

    font-weight: 650;

    margin: 0;

    color: #24231F;
}

.hero-subtitle {
    color: #716D64;

    max-width: 700px;

    font-size: 15px;
    line-height: 1.7;

    margin-top: 18px;
}

/* ==========================================================
   SECTION TITLE
========================================================== */

.section-title {
    font-size: 11px;

    font-weight: 700;

    letter-spacing: 1.7px;

    text-transform: uppercase;

    margin-top: 45px;
    margin-bottom: 17px;

    color: #064E3B;
}

/* ==========================================================
   METRIC CARDS
========================================================== */

.metric-card {
    background: #EDE9DF;

    border: none;

    border-radius: 20px;

    padding: 23px 24px;

    min-height: 135px;

    box-shadow:
        9px 9px 18px rgba(163, 157, 144, 0.36),
        -9px -9px 18px rgba(255, 255, 255, 0.78);

    transition:
        transform 0.2s ease,
        box-shadow 0.2s ease;
}

.metric-card:hover {
    transform: translateY(-2px);

    box-shadow:
        12px 12px 22px rgba(163, 157, 144, 0.38),
        -12px -12px 22px rgba(255, 255, 255, 0.82);
}

.metric-label {
    color: #817B70;

    font-size: 10px;

    letter-spacing: 1.5px;

    text-transform: uppercase;

    font-weight: 700;
}

.metric-value {
    font-size: 33px;

    letter-spacing: -1.2px;

    font-weight: 650;

    margin-top: 22px;

    line-height: 1.1;

    color: #24231F;
}

.metric-small {
    font-size: 20px;
}

/* ==========================================================
   UPLOAD PANEL
========================================================== */

.upload-panel {
    background: #EDE9DF;

    border-radius: 20px;

    padding: 25px;

    margin-top: 15px;

    box-shadow:
        9px 9px 18px rgba(163, 157, 144, 0.36),
        -9px -9px 18px rgba(255, 255, 255, 0.78);
}

/* ==========================================================
   GENERAL PANEL
========================================================== */

.panel {
    background: #EDE9DF;

    border: none;

    border-radius: 20px;

    padding: 25px;

    box-shadow:
        9px 9px 18px rgba(163, 157, 144, 0.36),
        -9px -9px 18px rgba(255, 255, 255, 0.78);
}

.panel-title {
    font-size: 13px;

    font-weight: 700;

    margin-bottom: 20px;

    color: #24231F;
}

/* ==========================================================
   DEFECT ROW
========================================================== */

.defect-row {
    display: flex;

    justify-content: space-between;

    align-items: center;

    padding: 15px 0;

    border-bottom:
        1px solid rgba(100, 95, 85, 0.10);
}

.defect-row:last-child {
    border-bottom: none;
}

.defect-name {
    color: #686359;

    font-size: 14px;
}

.defect-count {
    font-size: 17px;

    font-weight: 650;

    color: #24231F;
}

/* ==========================================================
   STATUS
========================================================== */

.status-box {
    background: #EDE9DF;

    color: #24231F;

    border-radius: 20px;

    padding: 27px;

    margin-top: 18px;

    box-shadow:
        inset 5px 5px 10px rgba(163, 157, 144, 0.30),
        inset -5px -5px 10px rgba(255, 255, 255, 0.70);
}

.status-label {
    font-size: 10px;

    letter-spacing: 1.7px;

    color: #817B70;

    text-transform: uppercase;
}

.status-value {
    font-size: 23px;

    font-weight: 650;

    margin-top: 11px;

    color: #3C3A34;
}

/* ==========================================================
   DETAILS
========================================================== */

.detail-row {
    display: flex;

    justify-content: space-between;

    align-items: center;

    gap: 30px;

    padding: 14px 0;

    border-bottom:
        1px solid rgba(100, 95, 85, 0.10);

    font-size: 13px;
}

.detail-row:last-child {
    border-bottom: none;
}

.detail-label {
    color: #817B70;
}

.detail-value {
    font-weight: 600;

    color: #2C2A25;

    text-align: right;
}

/* ==========================================================
   CONFIDENCE
========================================================== */

.confidence-card {
    background: #EDE9DF;

    border: none;

    border-radius: 20px;

    padding: 22px 23px;

    min-height: 120px;

    box-shadow:
        8px 8px 17px rgba(163, 157, 144, 0.34),
        -8px -8px 17px rgba(255, 255, 255, 0.76);
}

.confidence-top {
    display: flex;

    justify-content: space-between;

    align-items: center;
}

.confidence-name {
    font-size: 11px;

    text-transform: uppercase;

    letter-spacing: 1.3px;

    color: #817B70;

    font-weight: 700;
}

.confidence-value {
    font-size: 22px;

    font-weight: 650;

    color: #24231F;
}

.confidence-track {
    height: 6px;

    width: 100%;

    margin-top: 30px;

    border-radius: 20px;

    background: #DDD8CC;

    box-shadow:
        inset 2px 2px 4px rgba(163, 157, 144, 0.30),
        inset -2px -2px 4px rgba(255, 255, 255, 0.70);

    overflow: hidden;
}

.confidence-fill {
    height: 100%;

    background: #81745D;

    border-radius: 20px;
}

/* ==========================================================
   STREAMLIT FILE UPLOADER
========================================================== */

[data-testid="stFileUploader"] {
    background: #EDE9DF;

    border-radius: 18px;

    padding: 8px;

    box-shadow:
        inset 4px 4px 9px rgba(163, 157, 144, 0.28),
        inset -4px -4px 9px rgba(255, 255, 255, 0.72);
}

[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;

    border: none !important;
}

/* ==========================================================
   BUTTONS
========================================================== */

.stButton > button,
.stDownloadButton > button {
    border: none !important;

    border-radius: 15px !important;

    background: #EDE9DF !important;

    color: #35322C !important;

    font-weight: 700 !important;

    letter-spacing: 0.5px;

    box-shadow:
        7px 7px 14px rgba(163, 157, 144, 0.35),
        -7px -7px 14px rgba(255, 255, 255, 0.75);

    transition:
        box-shadow 0.18s ease,
        transform 0.18s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);

    box-shadow:
        9px 9px 17px rgba(163, 157, 144, 0.38),
        -9px -9px 17px rgba(255, 255, 255, 0.80);
}

.stButton > button:active,
.stDownloadButton > button:active {
    transform: translateY(1px);

    box-shadow:
        inset 4px 4px 8px rgba(163, 157, 144, 0.30),
        inset -4px -4px 8px rgba(255, 255, 255, 0.70);
}

/* ==========================================================
   VIDEO
========================================================== */

[data-testid="stVideo"] {
    border-radius: 20px;

    overflow: hidden;

    box-shadow:
        9px 9px 18px rgba(163, 157, 144, 0.34),
        -9px -9px 18px rgba(255, 255, 255, 0.76);
}

/* ==========================================================
   ALERTS
========================================================== */

[data-testid="stAlert"] {
    border: none !important;

    border-radius: 16px !important;

    background: #D1FAE5 !important;

    color: #24231F !important;

    box-shadow:
        inset 3px 3px 7px rgba(163, 157, 144, 0.20),
        inset -3px -3px 7px rgba(255, 255, 255, 0.65);
}

[data-testid="stAlert"] p {
    color: #24231F !important;
}

/* ==========================================================
   PROGRESS BAR
========================================================== */

[data-testid="stProgress"] > div > div {
    background: #DDD8CC !important;

    border-radius: 20px;
}

[data-testid="stProgress"] > div > div > div {
    background: #81745D !important;

    border-radius: 20px;
}

/* ==========================================================
   FOOTER
========================================================== */

.custom-footer {
    margin-top: 60px;

    padding-top: 22px;

    border-top:
        1px solid rgba(100, 95, 85, 0.10);

    display: flex;

    justify-content: space-between;

    gap: 20px;

    color: #8A857B;

    font-size: 11px;
}

/* ==========================================================
   RESPONSIVE
========================================================== */

@media (max-width: 800px) {
    .hero-title {
        font-size: 40px;
    }

    .custom-footer {
        flex-direction: column;
    }
}

/* Inspection Mode label */
[data-testid="stRadio"] label {
    color: #24231F !important;
}
/* Inspection Mode + options */
[data-testid="stRadio"] label {
    color: #24231F !important;
}
/* Choose a video text */
[data-testid="stFileUploader"] label {
    color: #064E3B !important;
}
/* File uploader - dark emerald text */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {
    color: #24231F !important;
}
[data-testid="stFileUploader"] button {
    background: #FFFFFF !important;
    color: white !important;
}
</style>
""")

# ============================================================
# 6. VISUAL TOP NAVIGATION (Shows on all pages)
# ============================================================

st.html("""
<div class="nav">

    <div class="logo">
        RUNWAY<span class="logo-dot">.</span>AI
    </div>

    <div class="online">
        <span class="online-dot"></span>
        SYSTEM ONLINE
    </div>

</div>
""")

# ============================================================
# 7. HERO
# ============================================================

st.html("""
<div class="hero">

    <div class="eyebrow">
        AI DRONE RUNWAY INSPECTION
    </div>

    <h1 class="hero-title">
        Surface intelligence,<br>
        simplified.
    </h1>

    <div class="hero-subtitle">
        Upload a runway inspection video and let the
        YOLO11n computer vision model analyze cracks, debris,
        water accumulation and pavement damage.
    </div>

</div>
""")

# ============================================================
# 8. MODEL CHECK
# ============================================================

if not MODEL_PATH.exists():

    st.error(
        "YOLO11n model not found."
    )

    st.code(
        str(MODEL_PATH)
    )

    st.stop()

# ============================================================
# 9. UPLOAD SECTION
# ============================================================

st.html("""
<div class="section-title">
    New Inspection
</div>
""")

inspection_mode = st.radio(
    "Inspection Mode",
    ["Video Inspection", "Live Camera"],
    horizontal=True
)

uploaded_file = None

if inspection_mode == "Video Inspection":

    st.html("""
    <div class="upload-panel">

        <div class="panel-title">
            Upload Runway Inspection Video
        </div>

    </div>
    """)

    uploaded_file = st.file_uploader(
        "Choose a video",
        type=[
            "mp4",
            "mov",
            "avi",
            "mkv",
        ],
        help="Upload a runway/drone inspection video.",
    )

    # ============================================================
# LIVE CAMERA DETECTION
# ============================================================

class LiveDetectionProcessor(VideoProcessorBase):

    def __init__(self):

        self.model = YOLO(
            str(MODEL_PATH)
        )

        self.lock = threading.Lock()

        self.counts = {
            "crack": 0,
            "debris": 0,
            "water": 0,
            "pavement_damage": 0
        }

    def recv(self, frame):

        img = frame.to_ndarray(
            format="bgr24"
        )

        # ----------------------------------------------------
        # YOLO11n LIVE DETECTION
        # ----------------------------------------------------

        results = self.model.track(
            img,
            persist=True,
            conf=LIVE_CAMERA_CONFIDENCE,
            iou=IOU_THRESHOLD,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        # ----------------------------------------------------
        # COUNT CURRENT FRAME
        # ----------------------------------------------------

        live_counts = {
            "crack": 0,
            "debris": 0,
            "water": 0,
            "pavement_damage": 0
        }

        if result.boxes is not None:

            for i in range(
                len(result.boxes)
            ):

                cls_id = int(
                    result.boxes.cls[i].item()
                )

                if cls_id in CLASS_NAMES:

                    class_name = CLASS_NAMES[
                        cls_id
                    ]

                    live_counts[
                        class_name
                    ] += 1

        with self.lock:

            self.counts = live_counts

        # ----------------------------------------------------
        # DRAW DETECTIONS
        # ----------------------------------------------------

        annotated = result.plot(
            conf=True,
            labels=True,
            boxes=True
        )

        # ----------------------------------------------------
        # LIVE TITLE
        # ----------------------------------------------------

        cv2.putText(
            annotated,
            "RUNWAY.AI - LIVE DETECTION",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # LIVE COUNTERS
        # ----------------------------------------------------

        y = 70

        for name, count in live_counts.items():

            text = f"{name.upper()}: {count}"

            cv2.putText(
                annotated,
                text,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            y += 30

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )

# ============================================================
# LIVE CAMERA UI
# ============================================================

if inspection_mode == "Live Camera":

    st.html("""
    <div class="section-title">
        Live Camera Inspection
    </div>
    """)

    st.html("""
    <div class="upload-panel">

        <div class="panel-title">
            Real-Time Runway Defect Detection
        </div>

        <p style="
            color:#716D64;
            font-size:13px;
            line-height:1.6;
        ">
            Allow camera access to perform real-time
            runway defect detection using YOLO11n.
        </p>

    </div>
    """)

    st.info(
        "Click START and allow camera access "
        "when your browser asks for permission."
    )

    webrtc_streamer(
        key="runway-live-camera",

        video_processor_factory=
            LiveDetectionProcessor,

         media_stream_constraints={
                    "video": {
                        "width": {
                            "ideal": 1920,
                            "min": 1280
                        },
                        "height": {
                            "ideal": 1080,
                            "min": 720
                        },
                        "frameRate": {
                            "ideal": 30,
                            "max": 30
                        }
                 },
               "audio": False
         },

        async_processing=True
    )

# ============================================================
# 10. PROCESS VIDEO
# ============================================================

if uploaded_file is not None:

    st.video(
        uploaded_file
    )

    st.caption(
        f"Selected video · {uploaded_file.name}"
    )

    analyze = st.button(
        "ANALYZE VIDEO",
        type="primary",
        use_container_width=True,
    )

    if analyze:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        inspection_dir = (
            RESULTS_DIR
            / f"inspection_{timestamp}"
        )

        inspection_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        input_path = (
            inspection_dir
            / uploaded_file.name
        )

        output_path = (
            inspection_dir
            / "annotated_result.mp4"
        )

        summary_path = (
            inspection_dir
            / "inspection_summary.json"
        )

        pdf_path = (
            inspection_dir
            / "inspection_report.pdf"
        )

        # ----------------------------------------------------
        # SAVE INPUT VIDEO
        # ----------------------------------------------------

        with open(
            input_path,
            "wb"
        ) as file:

            file.write(
                uploaded_file.getbuffer()
            )

        # ----------------------------------------------------
        # LOAD MODEL
        # ----------------------------------------------------

        with st.spinner(
            "Loading YOLO11n AI model..."
        ):

            model = YOLO(
                str(MODEL_PATH)
            )

        # ----------------------------------------------------
        # VIDEO INFO
        # ----------------------------------------------------

        cap = cv2.VideoCapture(
            str(input_path)
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:
            fps = 30.0

        width = int(
            cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        height = int(
            cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        total_frames = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        if width <= 0 or height <= 0:

            cap.release()

            st.error(
                "Could not read the uploaded video."
            )

            st.stop()

        # ----------------------------------------------------
        # OUTPUT VIDEO
        # ----------------------------------------------------

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():

            cap.release()

            st.error(
                "Could not create the output video."
            )

            st.stop()

        # ----------------------------------------------------
        # TRACKING DATA
        # ----------------------------------------------------

        unique_tracks = {
            "crack": set(),
            "debris": set(),
            "water": set(),
            "pavement_damage": set(),
        }

        fallback_counts = {
            "crack": 0,
            "debris": 0,
            "water": 0,
            "pavement_damage": 0,
        }

        max_confidence = {
            "crack": 0.0,
            "debris": 0.0,
            "water": 0.0,
            "pavement_damage": 0.0,
        }

        processed_frames = 0

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        progress = st.progress(
            0
        )

        status_text = st.empty()

        # ----------------------------------------------------
        # PROCESS FRAME BY FRAME
        # ----------------------------------------------------

        while True:

            success, frame = cap.read()

            if not success:
                break

            processed_frames += 1

            results = model.track(
                frame,
                persist=True,
                conf=CONFIDENCE,
                iou=IOU_THRESHOLD,
                imgsz=IMAGE_SIZE,
                verbose=False,
            )

            result = results[0]

            # ------------------------------------------------
            # DETECTIONS
            # ------------------------------------------------

            if result.boxes is not None:

                boxes = result.boxes

                for i in range(
                    len(boxes)
                ):

                    cls_id = int(
                        boxes.cls[i].item()
                    )

                    confidence = float(
                        boxes.conf[i].item()
                    )

                    if cls_id not in CLASS_NAMES:
                        continue

                    class_name = CLASS_NAMES[
                        cls_id
                    ]

                    max_confidence[
                        class_name
                    ] = max(
                        max_confidence[
                            class_name
                        ],
                        confidence,
                    )

                    # ----------------------------------------
                    # TRACK ID
                    # ----------------------------------------

                    track_id = None

                    if boxes.id is not None:

                        track_id = int(
                            boxes.id[i].item()
                        )

                    if track_id is not None:

                        unique_tracks[
                            class_name
                        ].add(
                            track_id
                        )

                    else:

                        fallback_counts[
                            class_name
                        ] += 1

            # ------------------------------------------------
            # ANNOTATED FRAME
            # ------------------------------------------------

            annotated = result.plot(
                conf=True,
                labels=True,
                boxes=True,
            )

            # Resize to original dimensions if necessary

            if (
                annotated.shape[1] != width
                or annotated.shape[0] != height
            ):

                annotated = cv2.resize(
                    annotated,
                    (
                        width,
                        height
                    )
                )

            writer.write(
                annotated
            )

            # ------------------------------------------------
            # PROGRESS
            # ------------------------------------------------

            if total_frames > 0:

                percent = (
                    processed_frames
                    / total_frames
                )

                progress.progress(
                    min(
                        percent,
                        1.0
                    )
                )

                status_text.write(
                    f"Analyzing video... "
                    f"{percent * 100:.1f}%"
                )

        # ----------------------------------------------------
        # RELEASE
        # ----------------------------------------------------

        cap.release()
        writer.release()

        progress.empty()
        status_text.empty()

        # ----------------------------------------------------
        # FINAL COUNTS
        # ----------------------------------------------------

        final_counts = {}

        for class_name in CLASS_NAMES.values():

            tracked = len(
                unique_tracks[
                    class_name
                ]
            )

            fallback = fallback_counts[
                class_name
            ]

            final_counts[
                class_name
            ] = tracked + fallback

        total_defects = sum(
            final_counts.values()
        )

        # ----------------------------------------------------
        # SEVERITY
        # ----------------------------------------------------

        if final_counts["crack"] >= 10:

            severity = "HIGH"

        elif (
            final_counts["crack"] >= 5
            or final_counts["water"] >= 5
            or final_counts["pavement_damage"] >= 5
        ):

            severity = "MEDIUM"

        elif total_defects > 0:

            severity = "LOW"

        else:

            severity = "CLEAR"

        # ----------------------------------------------------
        # RUNWAY STATUS
        # ----------------------------------------------------

        if severity == "HIGH":

            runway_status = (
                "INSPECTION REQUIRED"
            )

        elif severity == "MEDIUM":

            runway_status = (
                "MAINTENANCE RECOMMENDED"
            )

        elif severity == "LOW":

            runway_status = (
                "MINOR DEFECTS DETECTED"
            )

        else:

            runway_status = "CLEAR"

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        summary = {

            "system":
                "AI Drone Runway Inspection System",

            "model_version":
                 "YOLO11n",

            "video":
                uploaded_file.name,

            "inspection_time":
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            "settings": {

                "confidence_threshold":
                    CONFIDENCE,

                "iou_threshold":
                    IOU_THRESHOLD,

                "image_size":
                    IMAGE_SIZE,

            },

            "processed_frames":
                processed_frames,

            "unique_defects":
                final_counts,

            "total_unique_defects":
                total_defects,

            "maximum_confidence":
                max_confidence,

            "highest_severity":
                severity,

            "runway_status":
                runway_status,

        }

        # ----------------------------------------------------
        # SAVE JSON SUMMARY
        # ----------------------------------------------------

        with open(
            summary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                default=str
            )

        # ----------------------------------------------------
        # RUNWAY HEALTH SCORE
        # ----------------------------------------------------

        health_score, health_status = calculate_health_score(
            final_counts
        )

        summary["health_score"] = health_score
        summary["health_status"] = health_status

        # ----------------------------------------------------
        # GENERATE PDF
        # ----------------------------------------------------

        if REPORTLAB_AVAILABLE:

            try:

                pdf_bytes = build_pdf_report(
                    summary
                )

                with open(
                    pdf_path,
                    "wb"
                ) as file:

                    file.write(
                        pdf_bytes
                    )

            except Exception as error:

                pdf_path = None

                st.warning(
                    f"PDF generation failed: {error}"
                )

        else:

            pdf_path = None

        # ----------------------------------------------------
        # SAVE SESSION RESULT
        # ----------------------------------------------------

        # ----------------------------------------------------
        # SAVE SESSION RESULT
        # ----------------------------------------------------

        st.session_state[
            "inspection_result"
        ] = {

            "input":
                input_path,

            "output":
                output_path,

            "summary":
                summary,

            "pdf":
                pdf_path,

        }

        # Persist this inspection even after Streamlit restarts.
        history_pdf_path = pdf_path

        if not history_pdf_path:
            possible_reports = list(
                inspection_dir.glob("*.pdf")
            )

            if possible_reports:
                history_pdf_path = possible_reports[0]

        save_inspection_history(
            summary,
            pdf_path=history_pdf_path
        )

        st.success(
            "Inspection completed successfully."
        )

# ============================================================
# 11. CURRENT INSPECTION RESULT
# ============================================================

if "inspection_result" in st.session_state:

    result_data = st.session_state[
        "inspection_result"
    ]

    result_video = result_data[
        "output"
    ]

    data = result_data[
        "summary"
    ]

    pdf_file = result_data.get(
        "pdf"
    )

    defects = data.get(
        "unique_defects",
        {}
    )

    crack = defects.get(
        "crack",
        0
    )

    debris = defects.get(
        "debris",
        0
    )

    water = defects.get(
        "water",
        0
    )

    pavement = defects.get(
        "pavement_damage",
        0
    )

    total = data.get(
        "total_unique_defects",
        0
    )

    severity = data.get(
        "highest_severity",
        "UNKNOWN"
    )

    runway_status = data.get(
        "runway_status",
        "UNKNOWN"
    )

    video_name = data.get(
        "video",
        "Unknown"
    )

    frames = data.get(
        "processed_frames",
        0
    )

    max_confidence = data.get(
        "maximum_confidence",
        {}
    )

    # ========================================================
    # RESULT TITLE
    # ========================================================

    st.html("""
    <div class="section-title">
        Current Inspection
    </div>
    """)

    # ========================================================
    # METRICS
    # ========================================================

    c1, c2, c3, c4 = st.columns(
        4
    )

    with c1:

        st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                Total Defects
            </div>

            <div class="metric-value">
                {total}
            </div>

        </div>
        """)

    with c2:

        st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                Cracks
            </div>

            <div class="metric-value">
                {crack}
            </div>

        </div>
        """)

    with c3:

        st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                Severity
            </div>

            <div class="metric-value metric-small">
                {severity}
            </div>

        </div>
        """)

    with c4:

        st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                Total Frames
            </div>

            <div class="metric-value">
                {frames:,}
            </div>

        </div>
        """)


    # ========================================================
    # RUNWAY HEALTH
    # ========================================================

    health_score = data.get(
        "health_score",
        calculate_health_score(defects)[0]
    )

    health_status = data.get(
        "health_status",
        calculate_health_score(defects)[1]
    )

    st.html(f"""
    <div class="section-title">
        Runway Health
    </div>

    <div class="panel">
        <div class="confidence-top">
            <span class="confidence-name">
                CURRENT VIDEO HEALTH
            </span>
            <span class="confidence-value">
                {health_score}/100 · {health_status}
            </span>
        </div>

        <div class="confidence-track">
            <div
                class="confidence-fill"
                style="width:{health_score}%;"
            ></div>
        </div>
    </div>
    """)

    # ========================================================
   # DETECTION ANALYSIS
   # ========================================================

    st.html("""
    <div class="section-title">
         Detection Analysis
    </div>
     """)

    left, right = st.columns(
           [1.65, 1],
      gap="large"
     )

    # ========================================================
    # VIDEO
    # ========================================================

    with left:

        st.html("""
        <div class="panel-title">
            Annotated Detection Result
        </div>
        """)

        if result_video.exists():

            st.video(
                str(result_video)
            )

            st.caption(
                f"AI inspection result · "
                f"{video_name}"
            )

            with open(
                result_video,
                "rb"
            ) as file:

                video_bytes = file.read()

            st.download_button(
                label="DOWNLOAD RESULT VIDEO",
                data=video_bytes,
                file_name=(
                    "runway_inspection_result.mp4"
                ),
                mime="video/mp4",
                use_container_width=True,
            )

        else:

            st.warning(
                "Annotated result video not found."
            )

    # ========================================================
    # DEFECT ANALYSIS
    # ========================================================

    with right:

        st.html(f"""
        <div class="panel">

            <div class="panel-title">
                This Video · Defect Analysis
            </div>

            <div class="defect-row">

                <span class="defect-name">
                    Crack
                </span>

                <span class="defect-count">
                    {crack}
                </span>

            </div>

            <div class="defect-row">

                <span class="defect-name">
                    Debris
                </span>

                <span class="defect-count">
                    {debris}
                </span>

            </div>

            <div class="defect-row">

                <span class="defect-name">
                    Water
                </span>

                <span class="defect-count">
                    {water}
                </span>

            </div>

            <div class="defect-row">

                <span class="defect-name">
                    Pavement Damage
                </span>

                <span class="defect-count">
                    {pavement}
                </span>

            </div>

        </div>

        <div class="status-box">

            <div class="status-label">
                Runway Status
            </div>

            <div class="status-value">
                {runway_status}
            </div>

        </div>
        """)

    # ========================================================
    # INSPECTION DETAILS
    # ========================================================

    st.html("""
    <div class="section-title">
        Inspection Details
    </div>
    """)

    st.html(f"""
    <div class="panel">

        <div class="detail-row">

            <span class="detail-label">
                Input Video
            </span>

            <span class="detail-value">
                {video_name}
            </span>

        </div>

        <div class="detail-row">

            <span class="detail-label">
                Inspection Time
            </span>

            <span class="detail-value">
                {data.get("inspection_time", "-")}
            </span>

        </div>

        <div class="detail-row">

            <span class="detail-label">
                Processed Frames
            </span>

            <span class="detail-value">
                {frames:,}
            </span>

        </div>

        <div class="detail-row">

            <span class="detail-label">
                Confidence Threshold
            </span>

            <span class="detail-value">
                {CONFIDENCE * 100:.0f}%
            </span>

        </div>

        <div class="detail-row">

            <span class="detail-label">
                IoU Threshold
            </span>

            <span class="detail-value">
                {IOU_THRESHOLD:.2f}
            </span>

        </div>

        <div class="detail-row">

            <span class="detail-label">
                YOLO Image Size
            </span>

            <span class="detail-value">
                {IMAGE_SIZE}px
            </span>

        </div>

        <div class="detail-row">

            <span class="detail-label">
                Detection Model
            </span>

            <span class="detail-value">
                YOLO · V4
            </span>

        </div>

    </div>
    """)

    # ========================================================
    # PDF DOWNLOAD
    # ========================================================

    st.html("""
    <div class="section-title">
        Analysis Report
    </div>
    """)

    if REPORTLAB_AVAILABLE:

        try:

            # Always regenerate from the current summary so
            # the button remains available after Streamlit reruns.

            pdf_bytes = build_pdf_report(
                data
            )

            # Keep a copy in the inspection result folder.

            if pdf_file is not None:

                try:

                    pdf_path = Path(
                        pdf_file
                    )

                    pdf_path.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    pdf_path.write_bytes(
                        pdf_bytes
                    )

                except Exception:
                    pass

            pdf_filename = (
                f"runway_inspection_"
                f"{Path(video_name).stem}_"
                f"report.pdf"
            )

            st.download_button(
                label="DOWNLOAD ANALYSIS REPORT · PDF",
                data=pdf_bytes,
                file_name=pdf_filename,
                mime="application/pdf",
                use_container_width=True,
                key="download_analysis_pdf",
            )

            st.caption(
                "PDF includes inspection information, "
                "defect counts, severity, runway status, "
                "model settings and detection confidence."
            )

        except Exception as error:

            st.error(
                f"Could not generate the PDF report: {error}"
            )

    else:

        st.warning(
            "PDF export is not available yet. "
            "Install ReportLab with: pip install reportlab"
        )

    # ========================================================
    # CONFIDENCE
    # ========================================================

    st.html("""
    <div class="section-title">
        Detection Confidence
    </div>
    """)

    conf1, conf2, conf3, conf4 = st.columns(
        4
    )

    confidence_items = [

        (
            conf1,
            "Crack",
            max_confidence.get(
                "crack",
                0
            ),
        ),

        (
            conf2,
            "Debris",
            max_confidence.get(
                "debris",
                0
            ),
        ),

        (
            conf3,
            "Water",
            max_confidence.get(
                "water",
                0
            ),
        ),

        (
            conf4,
            "Pavement Damage",
            max_confidence.get(
                "pavement_damage",
                0
            ),
        ),

    ]

    for column, name, value in confidence_items:

        percentage = max(
            0,
            min(
                float(value or 0) * 100,
                100
            )
        )

        with column:

            st.html(f"""
            <div class="confidence-card">

                <div class="confidence-top">

                    <span class="confidence-name">
                        {name}
                    </span>

                    <span class="confidence-value">
                        {percentage:.1f}%
                    </span>

                </div>

                <div class="confidence-track">

                    <div
                        class="confidence-fill"
                        style="width:{percentage:.1f}%;">
                    </div>

                </div>

            </div>
            """)

# ============================================================
# 12. FOOTER
# ============================================================

st.html("""
<div class="custom-footer">

    <span>
        RUNWAY.AI · AI Drone Runway Inspection System
    </span>

    <span>
        Computer Vision · YOLO V4
    </span>

</div>
""")