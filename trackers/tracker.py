import sys
import warnings
sys.path.append('..')

import cv2
import numpy as np
import pandas as pd
import pickle
import supervision as sv
# Use internal import to avoid FutureWarning in supervision >= 0.28
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    from supervision.tracker.byte_tracker.core import ByteTrack as _ByteTrack
from ultralytics import YOLO

from utils import (
    get_center_of_bbox,
    get_bbox_width,
    get_foot_position,
)


class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.tracker = _ByteTrack()

    # ---------------------------------------------------------------
    # PHASE 3 — Detection & Tracking
    # ---------------------------------------------------------------

    def detect_frames(self, frames):
        """Run batch YOLO inference on a list of frames."""
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i: i + batch_size]
            batch_detections = self.model.predict(batch, conf=0.1)
            detections.extend(batch_detections)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """Detect + track objects across all frames.

        Returns:
            dict with keys "players", "referees", "ball".
            Each value is a list (one entry per frame) of dicts:
              { track_id: {"bbox": [x1, y1, x2, y2]} }
        """
        if read_from_stub and stub_path is not None:
            try:
                with open(stub_path, "rb") as f:
                    tracks = pickle.load(f)
                print(f"[Tracker] Loaded tracks from stub: {stub_path}")
                return tracks
            except FileNotFoundError:
                print(f"[Tracker] Stub not found at {stub_path}, running detection.")

        detections = self.detect_frames(frames)

        tracks = {
            "players": [],
            "referees": [],
            "ball": [],
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names          # {0: 'ball', 1: 'goalkeeper', ...}
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convert to supervision Detections
            detection_sv = sv.Detections.from_ultralytics(detection)

            # Reclassify goalkeepers → players so ByteTrack treats them uniformly
            for obj_idx, class_id in enumerate(detection_sv.class_id):
                if cls_names[class_id] == "goalkeeper":
                    detection_sv.class_id[obj_idx] = cls_names_inv["player"]

            # Run ByteTrack
            detection_with_tracks = self.tracker.update_with_detections(detection_sv)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv.get("player", -1):
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}

                if cls_id == cls_names_inv.get("referee", -1):
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            # Ball: no tracking — use detection only, hardcode track_id=1
            for frame_detection in detection_sv:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                if cls_id == cls_names_inv.get("ball", -1):
                    tracks["ball"][frame_num][1] = {"bbox": bbox}

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)
            print(f"[Tracker] Saved tracks to stub: {stub_path}")

        return tracks

    def interpolate_ball_positions(self, ball_positions):
        """Fill in missing ball bboxes via linear interpolation + backward fill."""
        ball_positions_list = [
            x.get(1, {}).get("bbox", []) for x in ball_positions
        ]

        df = pd.DataFrame(
            ball_positions_list,
            columns=["x1", "y1", "x2", "y2"],
        )

        # Interpolate missing values then backward-fill any remaining NaNs
        df = df.interpolate()
        df = df.bfill()

        # Convert back to list of dicts
        ball_positions = [
            {1: {"bbox": row}} for row in df.to_numpy().tolist()
        ]
        return ball_positions

    # ---------------------------------------------------------------
    # PHASE 6 helper — position tracking
    # ---------------------------------------------------------------

    def add_position_to_tracks(self, tracks):
        """Add "position" key to every tracked object in every frame."""
        for object_name, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info["bbox"]
                    if object_name == "ball":
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object_name][frame_num][track_id]["position"] = position

    # ---------------------------------------------------------------
    # PHASE 4 — Drawing helpers
    # ---------------------------------------------------------------

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        """Draw an ellipse at the bottom of the bounding box."""
        y2 = int(bbox[3])
        x_center = int((bbox[0] + bbox[2]) / 2)
        width = int(get_bbox_width(bbox))

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(width, int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4,
        )

        if track_id is not None:
            rect_width = 40
            rect_height = 20
            x1_rect = x_center - rect_width // 2
            x2_rect = x_center + rect_width // 2
            y1_rect = (y2 - rect_height // 2) + 15
            y2_rect = (y2 + rect_height // 2) + 15

            cv2.rectangle(
                frame,
                (int(x1_rect), int(y1_rect)),
                (int(x2_rect), int(y2_rect)),
                color,
                cv2.FILLED,
            )

            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10

            cv2.putText(
                frame,
                str(track_id),
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )

        return frame

    def draw_triangle(self, frame, bbox, color):
        """Draw a filled inverted triangle above the bounding box."""
        y1 = int(bbox[1])
        x_center = int((bbox[0] + bbox[2]) / 2)

        triangle_points = np.array([
            [x_center, y1],
            [x_center - 10, y1 - 20],
            [x_center + 10, y1 - 20],
        ])

        # Filled triangle
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        # Black border
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 2)

        return frame

    def draw_team_ball_control(self, frame, frame_num, team_ball_control):
        """Overlay semi-transparent panel showing team possession percentages."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (1350, 850), (1900, 970), (255, 255, 255), cv2.FILLED)
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        team_ball_control_till_frame = np.array(team_ball_control[:frame_num + 1])
        team1_frames = np.sum(team_ball_control_till_frame == 1)
        team2_frames = np.sum(team_ball_control_till_frame == 2)
        total = team1_frames + team2_frames

        if total > 0:
            team1_pct = team1_frames / total * 100
            team2_pct = team2_frames / total * 100
        else:
            team1_pct = team2_pct = 0.0

        cv2.putText(
            frame,
            f"Team 1 Ball Control: {team1_pct:.2f}%",
            (1400, 900),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            3,
        )
        cv2.putText(
            frame,
            f"Team 2 Ball Control: {team2_pct:.2f}%",
            (1400, 950),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            3,
        )

        return frame

    def draw_annotations(self, video_frames, tracks, team_ball_control):
        """Draw all annotations (ellipses, triangles, possession panel) on frames."""
        output_video_frames = []

        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            # Draw players
            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

                if player.get("has_ball", False):
                    frame = self.draw_triangle(frame, player["bbox"], (0, 0, 255))

            # Draw referees
            for track_id, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255), track_id)

            # Draw ball
            for track_id, ball in ball_dict.items():
                frame = self.draw_triangle(frame, ball["bbox"], (0, 255, 0))

            # Draw possession panel
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)

            output_video_frames.append(frame)

        return output_video_frames
