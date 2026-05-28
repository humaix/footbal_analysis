import sys
sys.path.append('..')

import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    """Assigns players to teams using KMeans colour clustering."""

    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        self.kmeans = None

    def get_player_color(self, frame, bbox):
        """Extract the dominant jersey colour of a player crop."""
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        player_crop = frame[y1:y2, x1:x2]

        # Take the top half of the crop (mostly jersey, not shorts)
        top_half = player_crop[: player_crop.shape[0] // 2, :]

        # Reshape to (N, 3)
        pixels = top_half.reshape(-1, 3)

        km = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=0)
        km.fit(pixels)

        labels = km.labels_.reshape(top_half.shape[:2])

        # Identify the background cluster: check which cluster dominates the 4 corners
        corner_labels = [
            labels[0, 0],
            labels[0, -1],
            labels[-1, 0],
            labels[-1, -1],
        ]
        non_player_cluster = max(set(corner_labels), key=corner_labels.count)
        player_cluster = 1 - non_player_cluster

        return km.cluster_centers_[player_cluster]

    def assign_team_color(self, frame, player_detections):
        """Cluster players from the first frame into two teams."""
        player_colors = []
        for _, player_info in player_detections.items():
            bbox = player_info["bbox"]
            color = self.get_player_color(frame, bbox)
            player_colors.append(color)

        if len(player_colors) < 2:
            # Fallback: not enough players detected
            self.team_colors = {1: np.array([255, 0, 0]), 2: np.array([0, 0, 255])}
            self.kmeans = None
            return

        km = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=0)
        km.fit(player_colors)

        self.kmeans = km
        self.team_colors = {
            1: km.cluster_centers_[0],
            2: km.cluster_centers_[1],
        }

    def get_player_team(self, frame, player_bbox, player_id):
        """Return team id (1 or 2) for a given player, with caching."""
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        # Hardcoded goalkeeper fix
        if player_id == 91:
            self.player_team_dict[player_id] = 1
            return 1

        if self.kmeans is None:
            self.player_team_dict[player_id] = 1
            return 1

        player_color = self.get_player_color(frame, player_bbox)
        team_id = int(self.kmeans.predict([player_color])[0]) + 1  # 1 or 2

        self.player_team_dict[player_id] = team_id
        return team_id
