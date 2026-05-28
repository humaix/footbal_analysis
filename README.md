# ⚽ Football (Soccer) Video Analysis — AI Pipeline

> An end-to-end computer vision pipeline that detects, tracks, and analyses players, goalkeepers, referees, and the ball from a broadcast football video using YOLOv5x + ByteTrack.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Modules](#modules)
- [Training](#training)
- [Results & Accuracy](#results--accuracy)
- [Contributing](#contributing)
- [License](#license)

---

## 🔍 Overview

This project provides a complete **football video analysis pipeline** powered by deep learning. Given a raw broadcast match video, the system automatically:

1. Detects all objects on the pitch (players, goalkeepers, referees, ball) using a **custom-trained YOLOv5x model**.
2. Tracks every object across all frames using **ByteTrack**.
3. Assigns players to teams based on **jersey colour clustering (K-Means)**.
4. Estimates **camera movement** using optical flow (Lucas-Kanade).
5. Transforms pixel coordinates into **real-world pitch metres** via homography.
6. Computes **speed (km/h) and distance (m)** for every tracked player.
7. Determines **ball possession** per frame and aggregates team-level control statistics.
8. Renders a richly **annotated output video** with all overlays.

---

## 🎬 Demo

| Input Frame | Annotated Output |
|:-----------:|:----------------:|
| Raw broadcast video | Players + teams labelled, speed/distance HUD, ball possession bar |

> Input video: `input_videos/08fd33_4.mp4`  
> Output video: `output_videos/output.avi`

---

## ✨ Features

- ✅ **Custom YOLOv5x detection** — trained on a 4-class football dataset (ball, goalkeeper, player, referee)
- ✅ **ByteTrack multi-object tracking** — persistent player IDs across frames
- ✅ **K-Means team colour assignment** — automatic jersey-based team separation
- ✅ **Camera motion compensation** — Lucas-Kanade optical flow
- ✅ **Perspective transform** — pixel → pitch-metre coordinates via homography
- ✅ **Speed & distance estimation** — real-world metrics per player
- ✅ **Ball possession detection** — per-frame and team-level aggregation
- ✅ **Stub caching** — skip re-running tracking/camera steps on repeated runs
- ✅ **Accuracy report script** — per-class confidence stats & mAP summary

---

## 📁 Project Structure

```
footbal_analysis/
│
├── main.py                          # 🚀 Main pipeline entry point
├── show_accuracy.py                 # 📊 Model accuracy & detection stats
├── yolo_inference.py                # 🔬 Standalone YOLO inference (exploratory)
│
├── trackers/
│   ├── tracker.py                   # ByteTrack-based object tracker + annotation drawing
│   └── __init__.py
│
├── team_assigner/
│   ├── team_assigner.py             # K-Means jersey colour → team assignment
│   └── __init__.py
│
├── player_ball_assigner/
│   ├── player_ball_assigner.py      # Nearest-player ball possession logic
│   └── __init__.py
│
├── camera_movement_estimator/
│   ├── camera_movement_estimator.py # Lucas-Kanade optical flow camera motion
│   └── __init__.py
│
├── view_transformer/
│   ├── view_transformer.py          # Homography: pixel → real-world metres
│   └── __init__.py
│
├── speed_and_distance_estimator/
│   ├── speed_and_distance_estimator.py  # Speed (km/h) & distance (m) computation
│   └── __init__.py
│
├── utils/
│   ├── video_utils.py               # read_video / save_video helpers
│   ├── bbox_utils.py                # Bounding-box geometry helpers
│   └── __init__.py
│
├── models/
│   └── best.pt                      # Custom-trained YOLOv5x weights (~186 MB)
│
├── training/
│   └── football_training_yolo_v5.ipynb  # Colab notebook used for training
│
├── football-players-detection.v1i.yolov8/  # Roboflow dataset (YOLOv8 format)
│
├── input_videos/
│   └── 08fd33_4.mp4                 # Sample input broadcast clip
│
├── output_videos/
│   └── output.avi                   # Annotated output video
│
└── stubs/
    ├── track_stubs.pkl              # Cached tracking results
    └── camera_movement_stub.pkl     # Cached camera movement results
```

---

## 🛠️ Requirements

- Python **3.8+**
- CUDA-capable GPU *(recommended for real-time speed; CPU works but is slow)*

### Python Dependencies

```
ultralytics>=8.0
supervision>=0.18
torch>=2.0
torchvision
opencv-python
numpy
scikit-learn
```

Install all at once:

```bash
pip install ultralytics supervision torch torchvision opencv-python numpy scikit-learn
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/footbal_analysis.git
cd footbal_analysis

# 2. (Optional) Create a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

# 3. Install dependencies
pip install ultralytics supervision torch torchvision opencv-python numpy scikit-learn

# 4. Place your input video
# Copy your match clip to:  input_videos/08fd33_4.mp4

# 5. Ensure the model weights exist
# models/best.pt  (~186 MB, not tracked by Git — see note below)
```

> **⚠️ Note on model weights:** `models/best.pt` is **excluded from Git** due to its large size (~186 MB).  
> Download it separately and place it at `models/best.pt`.  
> *(You can host it on Google Drive, HuggingFace Hub, or GitHub Releases.)*

---

## 🚀 Usage

### Run the full pipeline

```bash
python main.py
```

The script will:
1. Read `input_videos/08fd33_4.mp4`
2. Run tracking (or load from `stubs/` cache)
3. Perform all analysis steps
4. Save the annotated video to `output_videos/output.avi`

### Show model accuracy & detection statistics

```bash
python show_accuracy.py
```

Outputs:
- Training metadata (epoch, mAP, architecture)
- Per-class detection stats (avg confidence, max confidence, frames seen)
- Overall performance grade

### Standalone YOLO inference (exploratory)

```bash
python yolo_inference.py
```

---

## 🧩 Modules

| Module | Description |
|--------|-------------|
| `trackers/tracker.py` | Wraps YOLO + ByteTrack; handles stub caching; draws ellipses, triangles, and HUD overlays |
| `team_assigner/team_assigner.py` | Crops player bounding boxes, runs K-Means on top-half pixels to separate two jersey colours |
| `player_ball_assigner/player_ball_assigner.py` | Assigns ball possession to the nearest player using bounding-box distance |
| `camera_movement_estimator/camera_movement_estimator.py` | Lucas-Kanade optical flow on masked frames to extract camera pan/tilt |
| `view_transformer/view_transformer.py` | 4-point homography mapping: pixel coordinates → real-world pitch metres |
| `speed_and_distance_estimator/speed_and_distance_estimator.py` | Computes distance from consecutive positions; derives km/h speed |
| `utils/video_utils.py` | `read_video()` and `save_video()` wrappers around OpenCV |
| `utils/bbox_utils.py` | Helpers: `get_center_of_bbox`, `get_bbox_width`, `measure_distance`, etc. |

---

## 🏋️ Training

The model was trained on a custom Roboflow dataset using YOLOv5x.  
The training notebook is available at:

```
training/football_training_yolo_v5.ipynb
```

**Dataset classes:**
| ID | Class |
|----|-------|
| 0  | ball |
| 1  | goalkeeper |
| 2  | player |
| 3  | referee |

---

## 📊 Results & Accuracy

Run `python show_accuracy.py` to generate a full accuracy report. Example output:

```
============================================================
         YOLOv5x MODEL — TRAINING RESULTS SUMMARY
============================================================
  Model file        : models/best.pt
  Architecture      : YOLOv5x  (DetectionModel)
  Num classes       : 4
  ...

============================================================
  PER-CLASS DETECTION STATS  (input video, conf >= 0.1)
============================================================
  Class          Detections   Avg Conf   Max Conf   Frames seen
  -------------- ---------- ---------- ---------- -------------
  ball                  ...      0.xxx      0.xxx      .../...
  goalkeeper            ...      0.xxx      0.xxx      .../...
  player                ...      0.xxx      0.xxx      .../...
  referee               ...      0.xxx      0.xxx      .../...
```

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to your branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License**.  
See [LICENSE](LICENSE) for details.

---

*Built with ❤️ using YOLOv5, ByteTrack, OpenCV, and Ultralytics.*
