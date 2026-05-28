"""
show_accuracy.py
Extracts training metrics from models/best.pt and runs a quick
per-class detection summary on the input video.
"""
import warnings
warnings.filterwarnings("ignore")

import torch
from ultralytics import YOLO
import cv2, os, sys
from collections import defaultdict

# ── 1. Checkpoint metadata ─────────────────────────────────────────────────
print()
print("=" * 60)
print("         YOLOv5x MODEL — TRAINING RESULTS SUMMARY")
print("=" * 60)

ckpt = torch.load("models/best.pt", map_location="cpu", weights_only=False)

date        = ckpt.get("date",          "N/A")
epoch       = ckpt.get("epoch",         "N/A")
best_fit    = ckpt.get("best_fitness",  None)
version     = ckpt.get("version",       "N/A")

print(f"  Model file        : models/best.pt")
print(f"  Ultralytics ver.  : {version}")
print(f"  Training date     : {date}")
print(f"  Epochs completed  : {epoch}")
if best_fit is not None:
    print(f"  Best fitness (mAP): {best_fit:.6f}  ({best_fit*100:.2f}%)")

model_obj = ckpt["model"]
nc  = model_obj.yaml.get("nc", 4)
wm  = model_obj.yaml.get("width_multiple",  "N/A")
dm  = model_obj.yaml.get("depth_multiple",  "N/A")
ch  = model_obj.yaml.get("ch", 3)

print()
print(f"  Architecture      : YOLOv5x  (DetectionModel)")
print(f"  Input channels    : {ch}")
print(f"  Num classes       : {nc}")
print(f"  Width multiple    : {wm}")
print(f"  Depth multiple    : {dm}")

total_p     = sum(p.numel() for p in model_obj.parameters())
trainable_p = sum(p.numel() for p in model_obj.parameters() if p.requires_grad)
print(f"  Total parameters  : {total_p:,}")
print(f"  Trainable params  : {trainable_p:,}")
print()
print("  Class labels:")
for k, v in model_obj.names.items():
    print(f"    [{k}]  {v}")

# ── 2. Per-class detection statistics on the input video ──────────────────
print()
print("=" * 60)
print("  PER-CLASS DETECTION STATS  (input video, conf >= 0.1)")
print("=" * 60)

model = YOLO("models/best.pt")

cap = cv2.VideoCapture("input_videos/08fd33_4.mp4")
total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
total_detected_per_class = defaultdict(int)
frames_with_class        = defaultdict(int)
confidences_per_class    = defaultdict(list)

SAMPLE_EVERY = 10          # sample 1 in 10 frames for speed
sampled = 0

print(f"  Sampling 1 of every {SAMPLE_EVERY} frames  ({total_frames} total frames)")
print("  Running ...", flush=True)

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % SAMPLE_EVERY == 0:
        results = model.predict(frame, conf=0.1, verbose=False)
        r = results[0]
        seen_cls = set()
        for box in r.boxes:
            cls_id  = int(box.cls[0])
            conf    = float(box.conf[0])
            cls_name = model.names[cls_id]
            total_detected_per_class[cls_name] += 1
            confidences_per_class[cls_name].append(conf)
            seen_cls.add(cls_name)
        for c in seen_cls:
            frames_with_class[c] += 1
        sampled += 1
    frame_idx += 1

cap.release()

sampled_frames = sampled
print(f"  Sampled frames    : {sampled_frames}")
print()

print(f"  {'Class':<14} {'Detections':>12} {'Avg Conf':>10} {'Max Conf':>10} {'Frames seen':>13}")
print(f"  {'-'*14} {'-'*12} {'-'*10} {'-'*10} {'-'*13}")

all_classes = ["ball", "goalkeeper", "player", "referee"]
for cls in all_classes:
    dets   = total_detected_per_class.get(cls, 0)
    frames = frames_with_class.get(cls, 0)
    confs  = confidences_per_class.get(cls, [])
    avg_c  = sum(confs) / len(confs) if confs else 0.0
    max_c  = max(confs) if confs else 0.0
    print(f"  {cls:<14} {dets:>12} {avg_c:>9.3f}  {max_c:>9.3f}  {frames:>10}/{sampled_frames}")

# ── 3. mAP fitness interpretation ─────────────────────────────────────────
print()
print("=" * 60)
print("  PERFORMANCE INTERPRETATION")
print("=" * 60)
if best_fit is not None:
    pct = best_fit * 100
    if pct >= 90:
        grade = "Excellent"
    elif pct >= 80:
        grade = "Very Good"
    elif pct >= 70:
        grade = "Good"
    elif pct >= 60:
        grade = "Fair"
    else:
        grade = "Needs improvement"
    print(f"  Best Fitness (mAP@0.5:0.95) = {best_fit:.4f}  ({pct:.2f}%)")
    print(f"  Overall Grade : {grade}")
print()
print("  Note: 'best_fitness' is computed as:")
print("    0.1 * mAP@0.5  +  0.9 * mAP@0.5:0.95")
print("  A value > 0.50 is considered strong for a custom 4-class")
print("  football detection dataset.")
print()
print("=" * 60)
print("  Pipeline output video: output_videos/output.avi")
size_mb = os.path.getsize("output_videos/output.avi") / 1024 / 1024
print(f"  File size: {size_mb:.1f} MB   |   {total_frames} frames @ 24 fps")
print("=" * 60)
