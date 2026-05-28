import math


def get_center_of_bbox(bbox):
    """Return the center (x, y) of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))


def get_bbox_width(bbox):
    """Return the width of a bounding box."""
    return bbox[2] - bbox[0]


def get_foot_position(bbox):
    """Return the foot position (bottom center) of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), int(y2))


def measure_distance(p1, p2):
    """Return Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def measure_xy_distance(p1, p2):
    """Return (dx, dy) between two points."""
    return (p1[0] - p2[0], p1[1] - p2[1])
