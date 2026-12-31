# RUNWAY.AI

<img width="1666" height="1011" alt="image" src="https://github.com/user-attachments/assets/5d4fecae-a531-44a7-880b-bbc229eb5157" />



✈️ RUNWAY — AI-Powered Drone Runway Inspection System

An AI-powered runway inspection system that uses drone imagery, computer vision, and deep learning to detect potential runway hazards automatically.

RUNWAY is an intelligent AI + Drone-based runway inspection system designed to assist airport authorities in identifying surface-level runway problems from images and videos.

The system uses a YOLO11-based object detection model to detect runway abnormalities such as cracks, debris, standing water, and pavement damage. A web-based dashboard allows users to upload inspection images/videos, analyse them using the trained AI model, and review inspection results.

⸻

🚀 Key Features

Feature	Description
🤖 AI Detection	YOLO11-based object detection for runway abnormalities
🚁 Drone Integration	Designed to work with aerial drone inspection footage
🖼️ Image Analysis	Detect runway issues from individual images
🎥 Video Analysis	Analyse runway inspection videos frame-by-frame
💧 Water Detection	Detect standing water/water accumulation on runway surfaces
🪨 Debris Detection	Identify foreign objects and debris
🕳️ Crack Detection	Detect visible runway cracks
🛣️ Pavement Damage	Identify damaged pavement regions
📊 Inspection Dashboard	Streamlit-based interface for running inspections
🗃️ Inspection History	Store and review previous inspection results
👤 User Management	User accounts and inspection history
📈 Result Visualization	Display detected objects and inspection information

⸻

🧠 Detection Classes

The current AI model focuses on four major runway conditions:

Class	Description
crack	Visible cracks or fractures on the runway surface
debris	Foreign objects or unwanted materials on the runway
water	Standing water or water accumulation
pavement_damage	Damaged or deteriorated pavement areas

⸻

🏗️ System Architecture

                 🚁 DRONE
                    │
                    ▼
          ┌───────────────────┐
          │ Image / Video     │
          │ Collection        │
          └─────────┬─────────┘
                    │
                    ▼
          ┌───────────────────┐
          │ Pre-processing    │
          │ & Frame Extraction│
          └─────────┬─────────┘
                    │
                    ▼
          ┌───────────────────┐
          │ YOLO11 Detection  │
          │      Model        │
          └─────────┬─────────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
      Crack       Debris      Water
                    │
                    ▼
             Pavement Damage
                    │
                    ▼
          ┌───────────────────┐
          │ Result Processing │
          └─────────┬─────────┘
                    │
                    ▼
          ┌───────────────────┐
          │ Streamlit         │
          │ Dashboard         │
          └─────────┬─────────┘
                    │
                    ▼
          📊 Inspection Report

⸻

🛠️ Technology Stack

Category	Technology
Programming Language	Python
AI / Deep Learning	YOLO11
Computer Vision	OpenCV
Data Processing	NumPy, Pandas
Web Interface	Streamlit
Database	SQLite
Model Training	Google Colab
Version Control	Git & GitHub
Drone Platform	DIY Drone / Aerial Imaging
Development Environment	VS Code

⸻

📂 Project Structure

RUNWAY/
│
├── app/
│   ├── dashboard.py
│   ├── database.py
│   ├── css/
│   ├── images/
│   └── js/
│
├── models/
│   └── trained_models/
│
├── dataset/
│
├── results/
│
├── videos/
│
├── detect.py
├── evaluate.py
├── inspect_runway.py
├── train.py
│
├── requirements.txt
├── README.md
└── .gitignore

Note: Large datasets, trained model weights, videos, and generated results may be excluded from the Git repository using .gitignore.

⸻

⚙️ Installation

1. Clone the repository

git clone https://github.com/kriishna9/RUNWAY.git
cd RUNWAY

2. Create a virtual environment

python -m venv venv

3. Activate the environment

macOS / Linux:

source venv/bin/activate

Windows:

venv\Scripts\activate

4. Install dependencies

pip install -r requirements.txt

⸻

▶️ Running the Application

Start the Streamlit dashboard:

streamlit run app/dashboard.py

The application will then be available through the local Streamlit server.

⸻

🔍 AI Detection Workflow

Input Image / Video
        ↓
Pre-processing
        ↓
YOLO11 Inference
        ↓
Object Detection
        ↓
Bounding Boxes
        ↓
Confidence Filtering
        ↓
Result Visualization
        ↓
Inspection History

For video inspection, the system extracts frames from the uploaded video and performs object detection on the selected frames.

⸻

📊 Model Development

The project went through multiple iterations of dataset preparation and model improvement.

A major focus during development was improving water detection performance, as the initial dataset contained fragmented and overlapping water annotations. The annotations were subsequently cleaned and merged to create a more balanced training dataset.

Dataset Development

Version	Purpose
V1	Initial runway detection dataset
V2	Improved annotations and model experiments
V3	Balanced dataset with cleaned water annotations
V4	Further validation and runway inspection experiments

⸻

🎯 Project Objectives

* Automate preliminary runway surface inspection.
* Reduce dependence on completely manual inspection.
* Detect runway hazards using computer vision.
* Support both image and video-based inspection.
* Provide an easy-to-use inspection dashboard.
* Maintain inspection history for future reference.
* Explore the integration of AI with drone-based airport inspection.

⸻

🚁 Future Scope

The system can be further developed with:

* Real-time drone-to-dashboard video streaming
* GPS-based detection location mapping
* Automatic runway condition reports
* Severity classification for detected defects
* Thermal and multispectral drone imagery
* Edge AI inference directly on the drone
* Cloud-based inspection history
* Automated alerts for critical runway hazards
* Integration with airport maintenance systems

⸻

📌 Project Status

Current Status: 🚧 Active Development

The current prototype supports AI-based runway inspection from images and videos through a web-based dashboard.

⸻

👨‍💻 Developer

Krishna Moni Konwar

B.Tech — Computer Science & Engineering

GitHub:
https://github.com/kriishna9

⸻

❤️ Project

RUNWAY — AI-Powered Drone Runway Inspection System

Inspect smarter. Detect faster. Keep runways safer. ✈️🚁


