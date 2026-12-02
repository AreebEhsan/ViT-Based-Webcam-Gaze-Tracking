import argparse
import csv
import ctypes
import random
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from gaze_demo import load_gaze_model, pitchyaw_to_vector, predict_gaze
from live import (HeadPoseEstimator, build_camera_matrix, create_landmarker, get_six_points,
                  guess_focal_length, normalize_face)
from preprocess import normalization_rotation
from train import BACKBONES

"""
Calibrating the gaze tracker to my screen and testing it.
The gaze ray from the model is intersected with the camera plane (the laptop screen is roughly
in the same plane as the webcam), then a 9-point calibration fits a mapping from that point to
screen pixels. After calibration, a 3x3 grid test measures how often the tracker picks the
right screen region (E2), and the time of each pipeline stage is saved (E3).

"""

SETTLE_SECONDS = 1.0     # time to move the eyes to a new target before recording
RECORD_SECONDS = 1.5     # time spent recording at each target
SMOOTHING_FRAMES = 8     # frames averaged for the live cursor
DWELL_SECONDS = 1.0      # looking at one cell this long selects it in demo mode


# 1. Screen and window

"""Returning the screen size in pixels (Windows), or the values given on the command line"""
def get_screen_size(width_arg, height_arg):
    if width_arg and height_arg:
        return width_arg, height_arg
    try:
        ctypes.windll.user32.SetProcessDPIAware()  # real pixels, not scaled ones
        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    except AttributeError:
        return 1920, 1080  # not on Windows, fallback


def open_fullscreen_window(name):
    cv2.namedWindow(name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


# 2. From one webcam frame to a gaze point on the camera plane

class GazePipeline:
    """Runs landmarks, head pose, normalization and the model on one frame and times each stage."""

    def __init__(self, args):
        self.camera = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)  # same settings as live.py
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.camera.isOpened():
            raise RuntimeError(f"could not open camera {args.camera}")

        success, frame = self.camera.read()
        if not success:
            raise RuntimeError("camera read failed")
        frame_height, frame_width = frame.shape[:2]
        focal_length = args.focal if args.focal else guess_focal_length(frame_width)
        self.camera_matrix = build_camera_matrix(frame_width, frame_height, focal_length)

        self.landmarker = create_landmarker(args.landmarker)
        self.head_pose = HeadPoseEstimator()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_gaze_model(args.checkpoint, args.backbone, self.device)

        self.stage_times = {"capture": [], "landmarks": [], "pose_and_normalize": [], "model": [], "total": []}

    """Returning the gaze point (x, y) in mm on the camera plane, or None if no face or no hit"""
    def next_gaze_point(self):
        frame_start = time.perf_counter()
        success, frame = self.camera.read()
        after_capture = time.perf_counter()
        if not success:
            return None

        points = get_six_points(self.landmarker, frame, int(after_capture * 1000))
        after_landmarks = time.perf_counter()
        if points is None:
            self.head_pose.reset()  # face lost, start fresh next time
            return None

        pose = self.head_pose.estimate(points, self.camera_matrix)
        if pose is None:
            return None
        head_rotation, face_center = pose
        face_crop = normalize_face(frame, head_rotation, face_center, self.camera_matrix)
        rotation = normalization_rotation(head_rotation, face_center)
        after_pose = time.perf_counter()

        pitch, yaw = predict_gaze(self.model, face_crop, self.device)
        after_model = time.perf_counter()

        # Rotate the gaze back into camera space and follow the ray until it hits the camera plane (z = 0)
        gaze_camera = rotation.T @ pitchyaw_to_vector(pitch, yaw)
        if gaze_camera[2] >= -1e-6:  # looking away from the screen plane
            return None
        ray_length = -face_center[2] / gaze_camera[2]
        hit_point = face_center + ray_length * gaze_camera

        self.stage_times["capture"].append(after_capture - frame_start)
        self.stage_times["landmarks"].append(after_landmarks - after_capture)
        self.stage_times["pose_and_normalize"].append(after_pose - after_landmarks)
        self.stage_times["model"].append(after_model - after_pose)
        self.stage_times["total"].append(after_model - frame_start)
        return hit_point[:2]

    def close(self):
        self.landmarker.close()
        self.camera.release()


# 3. Calibration: a mapping from camera-plane mm to screen pixels

"""Fitting screen = [x, y, 1] @ weights by least squares (an affine map, 6 numbers)"""
def fit_calibration(plane_points, screen_points):
    plane_points = np.asarray(plane_points, dtype=np.float64)
    inputs = np.column_stack([plane_points, np.ones(len(plane_points))])  # add a column of ones for the offset
    weights, _, _, _ = np.linalg.lstsq(inputs, np.asarray(screen_points, dtype=np.float64), rcond=None)
    return weights  # 3x2


def apply_calibration(weights, plane_point):
    return np.array([plane_point[0], plane_point[1], 1.0]) @ weights


"""Which 3x3 cell a screen point falls in, as (row, column), clipped to the screen"""
def cell_of_point(screen_point, screen_width, screen_height):
    column = int(np.clip(screen_point[0] / screen_width * 3, 0, 2))
    row = int(np.clip(screen_point[1] / screen_height * 3, 0, 2))
    return row, column


# 4. Drawing

def blank_screen(screen_width, screen_height):
    return np.zeros((screen_height, screen_width, 3), dtype=np.uint8)


def draw_grid(canvas, screen_width, screen_height, highlight_cell=None, color=(0, 140, 255)):
    if highlight_cell is not None:
        row, column = highlight_cell
        x0, y0 = column * screen_width // 3, row * screen_height // 3
        cv2.rectangle(canvas, (x0, y0), (x0 + screen_width // 3, y0 + screen_height // 3), color, -1)
    for i in range(1, 3):  # grid lines
        cv2.line(canvas, (i * screen_width // 3, 0), (i * screen_width // 3, screen_height), (90, 90, 90), 2)
        cv2.line(canvas, (0, i * screen_height // 3), (screen_width, i * screen_height // 3), (90, 90, 90), 2)


def draw_text(canvas, text, y, size=1.0):
    cv2.putText(canvas, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2)


# 5. Recording at a target

"""Showing a screen for SETTLE + RECORD seconds and returning the gaze points recorded at the end"""
def record_at_target(pipeline, window, canvas):
    recorded = []
    start = time.perf_counter()
    while time.perf_counter() - start < SETTLE_SECONDS + RECORD_SECONDS:
        gaze_point = pipeline.next_gaze_point()
        recording = time.perf_counter() - start > SETTLE_SECONDS
        if recording and gaze_point is not None:
            recorded.append(gaze_point)
        cv2.imshow(window, canvas)
        if cv2.waitKey(1) & 0xFF == 27:  # Esc quits
            raise KeyboardInterrupt
    return recorded


def wait_for_space(pipeline, window, canvas):
    while True:
        pipeline.next_gaze_point()  # keep the camera and head pose running
        cv2.imshow(window, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # space
            return
        if key == 27:
            raise KeyboardInterrupt


def run_calibration(pipeline, window, screen_width, screen_height):
    targets = [(x * screen_width, y * screen_height) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
    plane_points, screen_points = [], []

    intro = blank_screen(screen_width, screen_height)
    draw_text(intro, "Calibration: look at each red dot until it moves. Keep your head still.", 80)
    draw_text(intro, "Press SPACE to start, Esc to quit.", 130)
    wait_for_space(pipeline, window, intro)

    for target_x, target_y in targets:
        canvas = blank_screen(screen_width, screen_height)
        cv2.circle(canvas, (int(target_x), int(target_y)), 18, (0, 0, 255), -1)
        cv2.circle(canvas, (int(target_x), int(target_y)), 4, (255, 255, 255), -1)
        recorded = record_at_target(pipeline, window, canvas)
        if len(recorded) < 5:  # face lost for most of this target, skip it
            print(f"skipped target ({target_x:.0f}, {target_y:.0f}): only {len(recorded)} samples")
            continue
        plane_points.append(np.median(recorded, axis=0))  # median ignores blinks and outliers
        screen_points.append([target_x, target_y])

    if len(plane_points) < 4:
        raise RuntimeError("calibration failed: not enough targets with a visible face")

    weights = fit_calibration(plane_points, screen_points)
    fitted = np.array([apply_calibration(weights, p) for p in plane_points])
    residual_px = np.linalg.norm(fitted - np.array(screen_points), axis=1).mean()
    print(f"calibration: {len(plane_points)} of 9 targets used, mean fit error {residual_px:.0f} px")
    return weights


# 6. 3x3 grid test (E2)

def run_grid_test(pipeline, window, weights, screen_width, screen_height, trials_per_cell, results_dir, timestamp):
    trial_cells = [(row, column) for row in range(3) for column in range(3)] * trials_per_cell
    random.shuffle(trial_cells)  # random order so the user can't anticipate

    intro = blank_screen(screen_width, screen_height)
    draw_text(intro, f"Grid test: {len(trial_cells)} trials. Look at the center of the orange cell.", 80)
    draw_text(intro, "No cursor is shown during the test. Press SPACE to start.", 130)
    wait_for_space(pipeline, window, intro)

    rows_for_csv = []
    for trial_number, target_cell in enumerate(trial_cells, start=1):
        canvas = blank_screen(screen_width, screen_height)
        draw_grid(canvas, screen_width, screen_height, highlight_cell=target_cell)
        draw_text(canvas, f"trial {trial_number}/{len(trial_cells)}", 50, 0.8)
        recorded = record_at_target(pipeline, window, canvas)

        if len(recorded) == 0:
            predicted_cell, screen_point = None, (np.nan, np.nan)
        else:
            plane_point = np.median(recorded, axis=0)
            screen_point = apply_calibration(weights, plane_point)
            predicted_cell = cell_of_point(screen_point, screen_width, screen_height)

        target_center = ((target_cell[1] + 0.5) * screen_width / 3, (target_cell[0] + 0.5) * screen_height / 3)
        error_px = float(np.hypot(screen_point[0] - target_center[0], screen_point[1] - target_center[1]))
        correct = predicted_cell == target_cell
        rows_for_csv.append([trial_number, target_cell[0], target_cell[1],
                             None if predicted_cell is None else predicted_cell[0],
                             None if predicted_cell is None else predicted_cell[1],
                             int(correct), f"{screen_point[0]:.0f}", f"{screen_point[1]:.0f}",
                             f"{error_px:.0f}", len(recorded)])

    csv_path = results_dir / f"grid_test_{timestamp}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "target_row", "target_col", "pred_row", "pred_col", "correct",
                         "pred_x", "pred_y", "error_px", "samples"])
        writer.writerows(rows_for_csv)

    accuracy = 100 * np.mean([row[5] for row in rows_for_csv])
    errors = [float(row[8]) for row in rows_for_csv if row[8] != "nan"]
    print(f"grid test: {accuracy:.1f}% correct ({sum(r[5] for r in rows_for_csv)}/{len(rows_for_csv)}), "
          f"median distance to cell center {np.median(errors):.0f} px")
    print(f"saved {csv_path}")
    return accuracy


# 7. Demo mode: smoothed cursor and dwell selection

def run_demo(pipeline, window, weights, screen_width, screen_height):
    recent_points = deque(maxlen=SMOOTHING_FRAMES)
    dwell_cell, dwell_start, selected_cell, selected_time = None, None, None, 0.0

    while True:
        gaze_point = pipeline.next_gaze_point()
        canvas = blank_screen(screen_width, screen_height)

        if gaze_point is not None:
            recent_points.append(apply_calibration(weights, gaze_point))
        if len(recent_points) > 0:
            cursor = np.mean(recent_points, axis=0)  # moving average removes jitter
            current_cell = cell_of_point(cursor, screen_width, screen_height)

            # Dwell selection: the same cell for DWELL_SECONDS counts as a click
            if current_cell != dwell_cell:
                dwell_cell, dwell_start = current_cell, time.perf_counter()
            elif time.perf_counter() - dwell_start > DWELL_SECONDS:
                selected_cell, selected_time = current_cell, time.perf_counter()
                dwell_start = time.perf_counter()

            if selected_cell is not None and time.perf_counter() - selected_time < 0.4:
                draw_grid(canvas, screen_width, screen_height, highlight_cell=selected_cell, color=(0, 200, 0))
            else:
                draw_grid(canvas, screen_width, screen_height, highlight_cell=current_cell, color=(60, 60, 60))
            cursor_x = int(np.clip(cursor[0], 0, screen_width - 1))
            cursor_y = int(np.clip(cursor[1], 0, screen_height - 1))
            cv2.circle(canvas, (cursor_x, cursor_y), 20, (0, 0, 255), 3)
        else:
            draw_grid(canvas, screen_width, screen_height)
            draw_text(canvas, "no face", 120)

        draw_text(canvas, "Demo: look around. Holding your gaze on a cell for 1 s selects it. Esc to quit.", 50, 0.8)
        cv2.imshow(window, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return


# 8. Timing summary (E3)

def save_timing(stage_times, results_dir, timestamp):
    timing_path = results_dir / f"timing_{timestamp}.csv"
    with open(timing_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "mean_ms", "median_ms", "frames"])
        for stage, times in stage_times.items():
            if len(times) == 0:
                continue
            times_ms = 1000 * np.array(times)
            writer.writerow([stage, f"{times_ms.mean():.2f}", f"{np.median(times_ms):.2f}", len(times_ms)])
            print(f"{stage:>20s}: mean {times_ms.mean():6.2f} ms  median {np.median(times_ms):6.2f} ms")
    print(f"saved {timing_path}")


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--landmarker", default="face_landmarker.task")
    parser.add_argument("--focal", type=float, default=None, help="webcam focal length in pixels")
    parser.add_argument("--backbone", choices=BACKBONES, default="deit")
    parser.add_argument("--checkpoint", default="runs/deit_test-p05-p06-p07-p08-p09/model.pt")
    parser.add_argument("--screen-width", type=int, default=None)
    parser.add_argument("--screen-height", type=int, default=None)
    parser.add_argument("--trials-per-cell", type=int, default=3, help="3 gives 27 grid trials")
    parser.add_argument("--skip-test", action="store_true", help="calibrate, then go straight to demo mode")
    args = parser.parse_args()

    screen_width, screen_height = get_screen_size(args.screen_width, args.screen_height)
    print(f"screen {screen_width}x{screen_height}")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    pipeline = GazePipeline(args)
    window = "gaze calibration"
    open_fullscreen_window(window)
    try:
        weights = run_calibration(pipeline, window, screen_width, screen_height)
        np.save(results_dir / f"calibration_{timestamp}.npy", weights)
        if not args.skip_test:
            run_grid_test(pipeline, window, weights, screen_width, screen_height,
                          args.trials_per_cell, results_dir, timestamp)
        run_demo(pipeline, window, weights, screen_width, screen_height)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        save_timing(pipeline.stage_times, results_dir, timestamp)
        pipeline.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
