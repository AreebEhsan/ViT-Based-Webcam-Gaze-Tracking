import argparse
import glob
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.io import loadmat

from preprocess import CAM_N, DIST_N, SIZE, normalization_rotation

"""
Finding the face in each webcam frame with MediaPipe and keeping 6 points which are basically 
4 eye corners + 2 mouth corners in the same order as the dataset.

"""

LANDMARK_IDS = [33, 133, 362, 263, 61, 291] 


# 1. Extracting face landmarks
def create_landmarker(model_path):
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                           running_mode=vision.RunningMode.VIDEO,  # video mode tracks the face between frames
                                           num_faces=1)  # only one user
    
    return vision.FaceLandmarker.create_from_options(options)


"""Returning a 6x2 array of (x, y) in terms of pixel positions"""
def get_six_points(landmarker, frame, timestamp_ms):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe expects RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if len(result.face_landmarks) == 0: # if no face detected
        return None

    face_landmarks = result.face_landmarks[0]
    frame_height, frame_width = frame.shape[:2]
    points = []
    for landmark_id in LANDMARK_IDS:
        point = face_landmarks[landmark_id]
        x = point.x * frame_width   # landmarks are 0-1, convert to pixels
        y = point.y * frame_height
        points.append([x, y])
    return np.array(points, dtype=np.float64)


# 2. Resolving camera, head pose and normalization 

"""since my webcam is not calibrated so use the median focal length of the 15 dataset webcams."""
def guess_focal_length(frame_width, data_dir="data/Data"):
    focal_lengths = []
    for mat_path in glob.glob(f"{data_dir}/p*/Calibration/Camera.mat"):
        camera_matrix = loadmat(mat_path)["cameraMatrix"]
        focal_lengths.append(camera_matrix[0, 0])

    if len(focal_lengths) == 0:
        return 0.8 * frame_width                                 # rough fallback if the data is missing
    return float(np.median(focal_lengths)) * frame_width / 1280  # dataset frames are 1280 px wide


def build_camera_matrix(frame_width, frame_height, focal_length):
    center_x = frame_width / 2     # assume the optical center is the image center
    center_y = frame_height / 2
    return np.array([[focal_length, 0, center_x],
                     [0, focal_length, center_y],
                     [0, 0, 1]], dtype=np.float64)


class HeadPoseEstimator:
    """Finds the head rotation and face center (in mm) from the 6 image points.

    The 6 face-model points are almost flat, so solvePnP can return a mirrored pose.
    To avoid that, I try a few starting guesses and keep the one that fits best.
    """

    def __init__(self, model_path="face_model.npy"):
        self.face_model = np.load(model_path).astype(np.float64)   # 6x3, recovered by face_model.py
        self.flat_face_model = self.face_model.copy()
        self.flat_face_model[:, 2] = 0.0                            # IPPE needs perfectly flat points
        self.last_pose = None                                       # (rvec, tvec) from the previous frame

    def reset(self):
        self.last_pose = None

    def refine_pose(self, image_points, camera_matrix, start_rvec, start_tvec):
        """Runs solvePnP from a starting guess. Returns (rvec, tvec, error) or None if implausible."""
        success, rvec, tvec = cv2.solvePnP(
            self.face_model, image_points, camera_matrix, None,
            start_rvec.copy(), start_tvec.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)

        face_is_behind_camera = tvec[2, 0] <= 0
        head_turn_degrees = np.degrees(np.linalg.norm(rvec))
        if not success or face_is_behind_camera or head_turn_degrees > 70:
            return None

        projected_points, _ = cv2.projectPoints(self.face_model, rvec, tvec, camera_matrix, None)
        projected_points = projected_points.reshape(-1, 2)
        error = np.abs(projected_points - image_points).mean()     # average pixel distance
        return rvec, tvec, error

    def estimate(self, image_points, camera_matrix):
        """Returns (head_rotation_vector, face_center_mm), or None if no good pose is found."""
        # Starting guesses: the two answers from the flat-face solver (IPPE) + last frame's pose
        _, ippe_rvecs, ippe_tvecs, _ = cv2.solvePnPGeneric(
            self.flat_face_model, image_points, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE)
        starting_guesses = list(zip(ippe_rvecs, ippe_tvecs))
        if self.last_pose is not None:
            starting_guesses.append(self.last_pose)

        # Refine each guess and keep the one with the smallest error
        best_fit = None
        for start_rvec, start_tvec in starting_guesses:
            fit = self.refine_pose(image_points, camera_matrix, start_rvec, start_tvec)
            if fit is None:
                continue
            if best_fit is None or fit[2] < best_fit[2]:
                best_fit = fit

        if best_fit is None:
            self.reset()
            return None

        rvec, tvec, _ = best_fit
        self.last_pose = (rvec, tvec)

        # Face center = average of the 6 model points after moving them into camera space
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        points_in_camera = (rotation_matrix @ self.face_model.T).T + tvec.ravel()
        face_center = points_in_camera.mean(axis=0)
        return rvec.ravel(), face_center


def normalize_face(frame, head_rotation, face_center, camera_matrix):
    """Same warp as preprocess.py (no gaze label here). Returns the 224x224 face crop."""
    rotation = normalization_rotation(head_rotation, face_center)               # point virtual camera at the face
    distance = np.linalg.norm(face_center)
    scale = np.diag([1.0, 1.0, DIST_N / distance])                              # move face to 600 mm
    warp_matrix = CAM_N @ scale @ rotation @ np.linalg.inv(camera_matrix)
    face_crop = cv2.warpPerspective(frame, warp_matrix, (SIZE, SIZE))
    return face_crop


# ---------------- Drawing helpers ----------------

def draw_six_points(frame, points):
    for number, (x, y) in enumerate(points):
        cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
        cv2.putText(frame, str(number), (int(x) + 6, int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def show_image_in_corner(frame, image, x, y, label):
    height, width = image.shape[:2]
    frame[y:y + height, x:x + width] = image                       # paste the small image onto the frame
    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 1)
    cv2.putText(frame, label, (x + 4, y + height + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# Main Loop
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--landmarker", default="face_landmarker.task")
    parser.add_argument("--focal", type=float, default=None, help="webcam focal length in pixels")
    parser.add_argument("--reference", default="data/normalized/p00/day01_0005.jpg",
                        help="training crop to show next to the live crop")
    args = parser.parse_args()

    # Opening webcam. Media Foundation gives 30 fps at 720p here, DirectShow only 10.
    camera = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        raise RuntimeError(f"could not open camera {args.camera}")

    # Read one frame to get the real frame size, then build the camera matrix
    success, frame = camera.read()
    if not success:
        raise RuntimeError("camera read failed")
    frame_height, frame_width = frame.shape[:2]
    focal_length = args.focal if args.focal else guess_focal_length(frame_width)
    camera_matrix = build_camera_matrix(frame_width, frame_height, focal_length)
    print(f"frame {frame_width}x{frame_height}, focal length {focal_length:.0f} px")

    training_crop = cv2.imread(args.reference) if Path(args.reference).exists() else None
    landmarker = create_landmarker(args.landmarker)
    head_pose = HeadPoseEstimator()
    previous_time = time.perf_counter()
    fps = 0.0

    while True:
        success, frame = camera.read()
        if not success:
            print("camera read failed")
            break

        # Step 1: 6 face points
        timestamp_ms = int(time.perf_counter() * 1000)
        points = get_six_points(landmarker, frame, timestamp_ms)

        # Step 2: head pose, then the normalized face crop
        pose = None
        if points is not None:
            pose = head_pose.estimate(points, camera_matrix)
        else:
            head_pose.reset()                                       # face lost, start fresh next time

        if pose is not None:
            head_rotation, face_center = pose
            face_crop = normalize_face(frame, head_rotation, face_center, camera_matrix)

            draw_six_points(frame, points)
            show_image_in_corner(frame, face_crop, frame_width - SIZE - 20, 20, "live")
            if training_crop is not None:
                show_image_in_corner(frame, training_crop, frame_width - 2 * SIZE - 40, 20, "training")

            distance_mm = np.linalg.norm(face_center)
            head_turn_degrees = np.degrees(np.linalg.norm(head_rotation))
            cv2.putText(frame, f"distance {distance_mm:.0f} mm  head turn {head_turn_degrees:.0f} deg",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "no face", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        # Frames per second (smoothed so the number doesn't flicker)
        current_time = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(current_time - previous_time, 1e-6)
        previous_time = current_time
        cv2.putText(frame, f"{frame_width}x{frame_height}  {fps:.0f} fps", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow("gaze tracker (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
