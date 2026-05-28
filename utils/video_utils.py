import cv2


def read_video(video_path):
    """Read a video file and return a list of frames."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def save_video(output_frames, output_path, fps=24):
    """Save a list of frames to a video file using XVID codec at given fps."""
    if not output_frames:
        print("[save_video] No frames to save.")
        return

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    height, width = output_frames[0].shape[:2]
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in output_frames:
        out.write(frame)

    out.release()
    print(f"[save_video] Saved {len(output_frames)} frames → {output_path}")
