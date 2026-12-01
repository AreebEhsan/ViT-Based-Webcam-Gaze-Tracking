"""Find a webcam setting that gives more than 10 fps.

Tries two Windows backends (DirectShow, Media Foundation), two resolutions, and
requesting MJPG before or after the resolution. Prints the measured fps and the
format the camera actually delivered for each combination.
"""
import time

import cv2

BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}
SIZES = [(1280, 720), (640, 480)]
MJPG = cv2.VideoWriter_fourcc(*"MJPG")


def measure(backend, size, mjpg_first):
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        return None
    if mjpg_first:
        cap.set(cv2.CAP_PROP_FOURCC, MJPG)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if not mjpg_first:
        cap.set(cv2.CAP_PROP_FOURCC, MJPG)
    cap.set(cv2.CAP_PROP_FPS, 30)

    for _ in range(10):                      # let exposure settle
        cap.read()
    n, t0 = 0, time.time()
    while time.time() - t0 < 3:
        ok, frame = cap.read()
        n += ok
    fps = n / (time.time() - t0)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    shape = frame.shape[:2][::-1] if ok else None
    cap.release()
    return fps, fourcc, shape


for name, backend in BACKENDS.items():
    for size in SIZES:
        for mjpg_first in (True, False):
            r = measure(backend, size, mjpg_first)
            order = "MJPG first" if mjpg_first else "MJPG after"
            if r is None:
                print(f"{name:5s} {size[0]}x{size[1]} {order}: could not open")
            else:
                fps, fourcc, shape = r
                print(f"{name:5s} {size[0]}x{size[1]} {order}: {fps:5.1f} fps, format {fourcc}, got {shape}")
