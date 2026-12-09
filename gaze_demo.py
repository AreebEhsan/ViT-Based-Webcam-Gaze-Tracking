import argparse
import time

import cv2
import numpy as np
import timm
import torch

from live import (HeadPoseEstimator, build_camera_matrix, create_landmarker, draw_six_points,
                  get_six_points, guess_focal_length, normalize_face, show_image_in_corner)
from preprocess import SIZE, normalization_rotation
from train import BACKBONES, MEAN, STD

"""
Running the trained gaze model on the live webcam: live.py gives the 6 face points along with head pose
and the normalized face crop; this file feeds that crop to the model and draws the predicted
gaze as an arrow on the crop and on the webcam frame

"""


# 1. Loading the trained model
def load_gaze_model(checkpoint_path, backbone, device):
    model = timm.create_model(BACKBONES[backbone], pretrained=False, num_classes=2)  # same architecture as training
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()  # inference mode
    return model


# 2. Predicting gaze

"""Returning (pitch, yaw) in radians, in the normalized camera's frame"""
def predict_gaze(model, face_crop, device):
    image = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0  # same steps as GazeDataset
    image = (image - MEAN) / STD
    image = image.transpose(2, 0, 1)  # HWC -> CHW
    batch = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).to(device)  # batch of 1

    with torch.no_grad():
        output = model(batch)
    pitch, yaw = output[0].float().cpu().numpy()
    return float(pitch), float(yaw)


"""Unit gaze direction from (pitch, yaw), the inverse of gaze_to_pitchyaw in preprocess.py"""
def pitchyaw_to_vector(pitch, yaw):
    return np.array([-np.cos(pitch) * np.sin(yaw),
                     -np.sin(pitch),
                     -np.cos(pitch) * np.cos(yaw)])


# 3. Drawing the gaze

def draw_gaze_on_crop(face_crop, gaze_normalized):
    center = (SIZE // 2, SIZE // 2)
    end_x = int(center[0] + 80 * gaze_normalized[0])  # x and y of the gaze vector point right and down
    end_y = int(center[1] + 80 * gaze_normalized[1])
    cv2.arrowedLine(face_crop, center, (end_x, end_y), (0, 0, 255), 2, tipLength=0.2)


def draw_gaze_on_frame(frame, face_center, gaze_camera, camera_matrix, length_mm=150):
    start_3d = face_center
    end_3d = face_center + length_mm * gaze_camera  # a point 15 cm along the gaze ray
    start_2d = camera_matrix @ start_3d  # project both points into the image
    end_2d = camera_matrix @ end_3d
    start_px = (int(start_2d[0] / start_2d[2]), int(start_2d[1] / start_2d[2]))
    end_px = (int(end_2d[0] / end_2d[2]), int(end_2d[1] / end_2d[2]))
    cv2.arrowedLine(frame, start_px, end_px, (0, 0, 255), 3, tipLength=0.2)


# Main Loop
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--landmarker", default="face_landmarker.task")
    parser.add_argument("--focal", type=float, default=None, help="webcam focal length in pixels")
    parser.add_argument("--backbone", choices=BACKBONES, default="deit")
    parser.add_argument("--checkpoint", default="runs/deit_test-p05-p06-p07-p08-p09/model.pt",
                        help="trained model.pt from train.py")
    args = parser.parse_args()

    # Opening webcam, same settings as live.py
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

    landmarker = create_landmarker(args.landmarker)
    head_pose = HeadPoseEstimator()

    # Loading the trained gaze model (GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gaze_model = load_gaze_model(args.checkpoint, args.backbone, device)
    print(f"gaze model {args.backbone} from {args.checkpoint} on {device}")

    previous_time = time.perf_counter()
    fps = 0.0

    while True:
        success, frame = camera.read()
        if not success:
            print("camera read failed")
            break

        # Face points and head pose (from live.py)
        timestamp_ms = int(time.perf_counter() * 1000)
        points = get_six_points(landmarker, frame, timestamp_ms)

        pose = None
        if points is not None:
            pose = head_pose.estimate(points, camera_matrix)
        else:
            head_pose.reset()  # face lost, start fresh next time

        if pose is not None:
            head_rotation, face_center = pose
            face_crop = normalize_face(frame, head_rotation, face_center, camera_matrix)
            rotation = normalization_rotation(head_rotation, face_center)  # same rotation the warp used

            # Predict gaze on the normalized crop, then rotate it back into camera space
            model_start = time.perf_counter()
            pitch, yaw = predict_gaze(gaze_model, face_crop, device)
            model_ms = (time.perf_counter() - model_start) * 1000
            gaze_normalized = pitchyaw_to_vector(pitch, yaw)
            gaze_camera = rotation.T @ gaze_normalized  # undo the normalization rotation

            draw_gaze_on_crop(face_crop, gaze_normalized)
            draw_gaze_on_frame(frame, face_center, gaze_camera, camera_matrix)
            draw_six_points(frame, points)
            show_image_in_corner(frame, face_crop, frame_width - SIZE - 20, 20, "live")

            cv2.putText(frame, f"pitch {np.degrees(pitch):.1f}  yaw {np.degrees(yaw):.1f} deg  model {model_ms:.0f} ms",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "no face", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        # Frames per second (smoothed so the number doesn't flicker)
        current_time = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(current_time - previous_time, 1e-6)
        previous_time = current_time
        cv2.putText(frame, f"{frame_width}x{frame_height}  {fps:.0f} fps", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow("gaze demo (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
