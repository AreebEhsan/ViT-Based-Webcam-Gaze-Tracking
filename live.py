import argparse
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe face mesh indices, in the same order as the 6 landmarks in pXX.txt
# (image left to right: eye corners, then mouth corners).
MP_INDICES = [33, 133, 362, 263, 61, 291]


def make_landmarker(model_path: str):
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_6_points(landmarker, frame_bgr, timestamp_ms: int):
    """Returns a (6, 2) array of pixel coordinates, or None if no face is found."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]
    h, w = frame_bgr.shape[:2]
    return np.array([[lm[i].x * w, lm[i].y * h] for i in MP_INDICES], dtype=np.float64)


def draw_points(frame, pts):
    for k, (x, y) in enumerate(pts):
        cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
        cv2.putText(frame, str(k), (int(x) + 6, int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--landmarker", default="face_landmarker.task")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)   # DirectShow opens faster on Windows
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera {args.camera}")

    landmarker = make_landmarker(args.landmarker)
    t_prev, fps = time.perf_counter(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed")
            break

        pts = detect_6_points(landmarker, frame, int(time.perf_counter() * 1000))
        if pts is not None:
            draw_points(frame, pts)
        else:
            cv2.putText(frame, "no face", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        t_now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
        t_prev = t_now
        h, w = frame.shape[:2]
        cv2.putText(frame, f"{w}x{h}  {fps:.0f} fps", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow("gaze tracker (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
