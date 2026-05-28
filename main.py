"""
Football (Soccer) Video Analysis — Main Pipeline
=================================================
Phases covered:
  1  Read / write video
  2  YOLO inference  (see yolo_inference.py — exploratory only)
  3  Object tracking (ByteTrack)
  4  Draw annotations
  5  Team assignment + ball acquisition
  6  Camera movement estimation
  7  View transformation (pixel → pitch metres)
  8  Speed & distance estimation
"""

import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Resolve import paths when running from the project root
# ---------------------------------------------------------------------------
sys.path.append(os.path.dirname(__file__))

from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistanceEstimator


def main():
    # -----------------------------------------------------------------------
    # 1. Read input video
    # -----------------------------------------------------------------------
    input_video_path = "input_videos/08fd33_4.mp4"
    print(f"[main] Reading video: {input_video_path}")
    video_frames = read_video(input_video_path)
    print(f"[main] Total frames: {len(video_frames)}")

    # -----------------------------------------------------------------------
    # 2. Object Tracking
    # -----------------------------------------------------------------------
    tracker = Tracker("models/best.pt")

    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=True,
        stub_path="stubs/track_stubs.pkl",
    )

    # -----------------------------------------------------------------------
    # 3. Add foot/center positions to every tracked object
    # -----------------------------------------------------------------------
    tracker.add_position_to_tracks(tracks)

    # -----------------------------------------------------------------------
    # 4. Camera Movement Estimation
    # -----------------------------------------------------------------------
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])

    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
        video_frames,
        read_from_stub=True,
        stub_path="stubs/camera_movement_stub.pkl",
    )

    camera_movement_estimator.add_adjust_positions_to_tracks(
        tracks, camera_movement_per_frame
    )

    # -----------------------------------------------------------------------
    # 5. View Transformation  (pixel → real-world pitch metres)
    # -----------------------------------------------------------------------
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # -----------------------------------------------------------------------
    # 6. Speed & Distance Estimation
    # -----------------------------------------------------------------------
    speed_and_distance_estimator = SpeedAndDistanceEstimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # -----------------------------------------------------------------------
    # 7. Ball Position Interpolation
    # -----------------------------------------------------------------------
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # -----------------------------------------------------------------------
    # 8. Team Assignment
    # -----------------------------------------------------------------------
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])

    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(
                video_frames[frame_num],
                track["bbox"],
                player_id,
            )
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = (
                team_assigner.team_colors[team]
            )

    # -----------------------------------------------------------------------
    # 9. Ball Possession Assignment
    # -----------------------------------------------------------------------
    player_assigner = PlayerBallAssigner()
    team_ball_control = []

    for frame_num, player_track in enumerate(tracks["players"]):
        ball_bbox = tracks["ball"][frame_num].get(1, {}).get("bbox")

        if ball_bbox is not None:
            assigned_player = player_assigner.assign_ball_to_player(
                player_track, ball_bbox
            )
        else:
            assigned_player = -1

        if assigned_player != -1:
            tracks["players"][frame_num][assigned_player]["has_ball"] = True
            team_ball_control.append(
                tracks["players"][frame_num][assigned_player]["team"]
            )
        else:
            # Keep previous possession (or default to team 1 if no history)
            if team_ball_control:
                team_ball_control.append(team_ball_control[-1])
            else:
                team_ball_control.append(1)

    team_ball_control = np.array(team_ball_control)

    # -----------------------------------------------------------------------
    # 10. Draw Annotations
    # -----------------------------------------------------------------------
    output_video_frames = tracker.draw_annotations(
        video_frames, tracks, team_ball_control
    )

    # -----------------------------------------------------------------------
    # 11. Draw Camera Movement Overlay
    # -----------------------------------------------------------------------
    output_video_frames = camera_movement_estimator.draw_camera_movement(
        output_video_frames, camera_movement_per_frame
    )

    # -----------------------------------------------------------------------
    # 12. Draw Speed & Distance Overlay
    # -----------------------------------------------------------------------
    output_video_frames = speed_and_distance_estimator.draw_speed_and_distance(
        output_video_frames, tracks
    )

    # -----------------------------------------------------------------------
    # 13. Save Output Video
    # -----------------------------------------------------------------------
    output_video_path = "output_videos/output.avi"
    save_video(output_video_frames, output_video_path)
    print(f"[main] Done! Output saved to: {output_video_path}")


if __name__ == "__main__":
    main()
