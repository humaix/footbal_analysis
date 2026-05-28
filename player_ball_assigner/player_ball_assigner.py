import sys
sys.path.append('..')

from utils import get_center_of_bbox, measure_distance


class PlayerBallAssigner:
    """Assigns ball possession to the nearest player."""

    def __init__(self):
        self.max_player_ball_distance = 70

    def assign_ball_to_player(self, players, ball_bbox):
        """Return track_id of player closest to the ball, or -1 if none within range."""
        ball_center = get_center_of_bbox(ball_bbox)

        min_distance = float("inf")
        assigned_player = -1

        for player_id, player in players.items():
            player_bbox = player["bbox"]

            # Check both feet
            left_foot = (player_bbox[0], player_bbox[3])    # (x1, y2)
            right_foot = (player_bbox[2], player_bbox[3])   # (x2, y2)

            dist_left = measure_distance(left_foot, ball_center)
            dist_right = measure_distance(right_foot, ball_center)
            distance = min(dist_left, dist_right)

            if distance < self.max_player_ball_distance and distance < min_distance:
                min_distance = distance
                assigned_player = player_id

        return assigned_player
