"""
PHASE 2 — YOLO Inference (Exploratory)
Run this script standalone to test the fine-tuned YOLO model.
It is NOT imported by main.py.

Model classes:
  0 = ball
  1 = goalkeeper
  2 = player
  3 = referee

Requires: models/best.pt  (trained externally on Google Colab or Roboflow)
"""

from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
INPUT_VIDEO = "input_videos/08fd33_4.mp4"

model = YOLO(MODEL_PATH)

# Run prediction on the video; results are saved to runs/ by default
results = model.predict(INPUT_VIDEO, conf=0.1, save=True)

print(f"Inference complete. Results saved to: {results[0].save_dir}")
