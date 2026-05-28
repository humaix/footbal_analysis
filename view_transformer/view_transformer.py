import sys
sys.path.append('..')

import cv2
import numpy as np


class ViewTransformer:
    """Transforms pixel positions to real-world pitch coordinates."""

    def __init__(self):
        court_width = 68
        court_length = 23.32

        # Pixel corners of the visible pitch region (trapezoidal)
        self.pixel_vertices = np.array([
            [110, 1035],
            [265, 275],
            [910, 260],
            [1640, 915],
        ], dtype=np.float32)

        # Corresponding real-world corners (metres)
        target_vertices = np.array([
            [0, court_width],
            [0, 0],
            [court_length, 0],
            [court_length, court_width],
        ], dtype=np.float32)

        self.perspective_transformer = cv2.getPerspectiveTransform(
            self.pixel_vertices, target_vertices
        )

    def transform_point(self, point):
        """Transform a single pixel point to real-world coordinates.

        Returns None if the point lies outside the pitch quadrilateral.
        """
        p = (int(point[0]), int(point[1]))
        is_inside = cv2.pointPolygonTest(self.pixel_vertices, p, False) >= 0
        if not is_inside:
            return None

        reshaped = np.array(point, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(reshaped, self.perspective_transformer)
        return transformed.reshape(-1, 2)

    def add_transformed_position_to_tracks(self, tracks):
        """Add "position_transformed" to every track that has "position_adjusted"."""
        for object_name, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info.get("position_adjusted")
                    if position is None:
                        continue
                    transformed = self.transform_point(position)
                    if transformed is not None:
                        tracks[object_name][frame_num][track_id][
                            "position_transformed"
                        ] = transformed.squeeze().tolist()
                    else:
                        tracks[object_name][frame_num][track_id][
                            "position_transformed"
                        ] = None
