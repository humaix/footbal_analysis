import sys
sys.path.append('..')

import cv2
import numpy as np
import pickle

from utils import measure_distance


class CameraMovementEstimator:
    """Estimates camera pan/tilt using Lucas-Kanade optical flow."""

    def __init__(self, frame):
        self.minimum_distance = 5

        # Shi-Tomasi corner detection parameters
        self.features = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=3,
            blockSize=7,
        )

        # Mask: only track features in the top 20 rows and rows 900-1050
        height, width = frame.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[0:20, :] = 255
        mask[900:1050, :] = 255
        self.features["mask"] = mask

        # Lucas-Kanade optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                10,
                0.03,
            ),
        )

    def get_camera_movement(self, frames, read_from_stub=False, stub_path=None):
        """Compute per-frame camera movement (dx, dy) using optical flow."""
        if read_from_stub and stub_path is not None:
            try:
                with open(stub_path, "rb") as f:
                    camera_movement = pickle.load(f)
                print(f"[CameraMovementEstimator] Loaded from stub: {stub_path}")
                return camera_movement
            except FileNotFoundError:
                print("[CameraMovementEstimator] Stub not found, computing.")

        camera_movement = [[0, 0]] * len(frames)

        old_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_features = cv2.goodFeaturesToTrack(old_gray, **self.features)

        for frame_num in range(1, len(frames)):
            frame_gray = cv2.cvtColor(frames[frame_num], cv2.COLOR_BGR2GRAY)

            new_features, status, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, frame_gray, old_features, None, **self.lk_params
            )

            max_distance = 0
            camera_movement_x = 0
            camera_movement_y = 0

            if new_features is not None and status is not None:
                for new, old, st in zip(new_features, old_features, status):
                    if st[0] == 1:
                        new_pt = new.ravel()
                        old_pt = old.ravel()
                        distance = measure_distance(new_pt, old_pt)
                        if distance > max_distance:
                            max_distance = distance
                            camera_movement_x = new_pt[0] - old_pt[0]
                            camera_movement_y = new_pt[1] - old_pt[1]

            if max_distance > self.minimum_distance:
                camera_movement[frame_num] = [camera_movement_x, camera_movement_y]
                old_features = cv2.goodFeaturesToTrack(frame_gray, **self.features)

            old_gray = frame_gray.copy()

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(camera_movement, f)
            print(f"[CameraMovementEstimator] Saved to stub: {stub_path}")

        return camera_movement

    def add_adjust_positions_to_tracks(self, tracks, camera_movement_per_frame):
        """Subtract camera motion from each tracked object's position."""
        for object_name, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info.get("position")
                    if position is None:
                        continue
                    cam_x, cam_y = camera_movement_per_frame[frame_num]
                    position_adjusted = (
                        position[0] - cam_x,
                        position[1] - cam_y,
                    )
                    tracks[object_name][frame_num][track_id]["position_adjusted"] = (
                        position_adjusted
                    )

    def draw_camera_movement(self, frames, camera_movement_per_frame):
        """Overlay camera movement values on each frame."""
        output_frames = []

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (500, 100), (255, 255, 255), cv2.FILLED)
            alpha = 0.6
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            cam_x, cam_y = camera_movement_per_frame[frame_num]
            cv2.putText(
                frame,
                f"Camera Movement X: {cam_x:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                3,
            )
            cv2.putText(
                frame,
                f"Camera Movement Y: {cam_y:.2f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                3,
            )

            output_frames.append(frame)

        return output_frames
