import sys
sys.path.append('..')

import cv2
from collections import defaultdict

from utils import measure_distance, get_foot_position


class SpeedAndDistanceEstimator:
    """Estimates and annotates player speed (km/h) and total distance (m)."""

    def __init__(self):
        self.frame_window = 5
        self.frame_rate = 24

    def add_speed_and_distance_to_tracks(self, tracks):
        """Compute speed and cumulative distance for all non-ball, non-referee objects."""
        total_distance = defaultdict(lambda: defaultdict(float))

        for object_name, object_tracks in tracks.items():
            if object_name in ("ball", "referees"):
                continue

            num_frames = len(object_tracks)

            for frame_num in range(0, num_frames, self.frame_window):
                last_frame = min(frame_num + self.frame_window, num_frames - 1)

                for track_id in object_tracks[frame_num]:
                    if track_id not in object_tracks[last_frame]:
                        continue

                    start = object_tracks[frame_num][track_id].get(
                        "position_transformed"
                    )
                    end = object_tracks[last_frame][track_id].get(
                        "position_transformed"
                    )

                    if start is None or end is None:
                        continue

                    distance = measure_distance(start, end)
                    time_elapsed = (last_frame - frame_num) / self.frame_rate

                    if time_elapsed == 0:
                        continue

                    speed_ms = distance / time_elapsed
                    speed_kmh = speed_ms * 3.6
                    total_distance[object_name][track_id] += distance

                    for batch_frame in range(frame_num, last_frame):
                        if track_id not in object_tracks[batch_frame]:
                            continue
                        tracks[object_name][batch_frame][track_id]["speed"] = speed_kmh
                        tracks[object_name][batch_frame][track_id]["distance"] = (
                            total_distance[object_name][track_id]
                        )

    def draw_speed_and_distance(self, frames, tracks):
        """Annotate speed and distance values on player foot positions."""
        output_frames = []

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            for object_name, object_tracks in tracks.items():
                if object_name in ("ball", "referees"):
                    continue

                for track_id, track_info in object_tracks[frame_num].items():
                    speed = track_info.get("speed")
                    distance = track_info.get("distance")

                    if speed is None or distance is None:
                        continue

                    bbox = track_info["bbox"]
                    foot = get_foot_position(bbox)

                    text_origin = (int(foot[0]), int(foot[1]) + 40)

                    cv2.putText(
                        frame,
                        f"{speed:.2f} km/h",
                        text_origin,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"{distance:.2f} m",
                        (text_origin[0], text_origin[1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2,
                    )

            output_frames.append(frame)

        return output_frames
