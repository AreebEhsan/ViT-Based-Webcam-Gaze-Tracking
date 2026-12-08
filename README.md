# ViT-Based Webcam Gaze Tracking for Accessible Computer Interaction
 
CS 444 (Deep Learning for Computer Vision, UIUC, Fall 2026) final project by Areeb Ehsan.
 
The project fine-tunes an ImageNet-pretrained DeiT-Small and a ResNet-50 to predict gaze direction from a face image, compares the two on people they were not trained on (MPIIFaceGaze) and runs the DeiT model live on a laptop webcam in order to use a dwell based communication interface.
 
## Files
 
| File | Description |
|---|---|
| `face_model.py` | Extracts the 6-point 3D face model used by the MPIIFaceGaze head-pose labels (saved as `face_model.npy`) |
| `preprocess.py` | Normalizes MPIIFaceGaze into 224 x 224 face crops with (pitch, yaw) labels (Zhang et al., ETRA 2018) |
| `train.py` | Fine-tunes DeiT-Small or ResNet-50 (timm) with a chosen set of held-out people; writes `model.pt` and `metrics.json` |
| `analyze_runs.py` | Reads all `runs/*/metrics.json`, prints per-person results and paired tests, saves tables and plots to `results/run_analysis/` |
| `compare_ablations.py` | Compares the 3-fold runs: learning rate 3e-4 for both models and DeiT-Small without pretraining |
| `camtest.py` | Measures webcam fps for each Windows capture backend and setting |
| `live.py` | Webcam, MediaPipe face landmarks, head pose and live face normalization |
| `gaze_demo.py` | Runs the trained model on the webcam and draws the predicted gaze |
| `calibrate.py` | 9-point calibration from gaze to screen, then the 27-trial 3 x 3 grid test |
| `user_interface.py` | The gaze communication interface board (features: dwell selection, text-to-speech, optional typing task) |
| `phrases.json`, `history.json` | Phrase groups and saved history used by the board |
| `face_landmarker.task` | MediaPipe Face Landmarker model file |
| `runs*/` | `metrics.json` for every training run (model weights are not in the repo) |
| `results/` | Logs from the live tests: grid tests, calibrations, timing, board logs, typing tasks |
 
## Setup
 
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
 
`requirements-lock.txt` lists the exact package versions I used. For training on a GPU, install the CUDA build of PyTorch from pytorch.org first.
 
## Data
 
MPIIFaceGaze is not included (license: CC BY-NC-SA 4.0). The original dataset can be downloaded from the project page:
https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/its-written-all-over-your-face-full-face-appearance-based-gaze-estimation
 
Extract it so that `data/Data/p00/p00.txt` and `data/Data/p00/Calibration/Camera.mat` exist (same for p01 to p14) or pass another folder with `--src`.
 
## Reproducing the results
 
1. Normalize the dataset (writes `data/normalized/`):
 
```
python preprocess.py
```
 
2. Train. The default arguments are the recipe used for every reported run: 10 epochs, batch 64, AdamW, lr 1e-4, weight decay 0.05, half-epoch warmup.
 
   Leave-one-person-out (15 runs per model):
 
```
foreach ($p in 0..14) { python train.py --backbone deit --test ("p{0:D2}" -f $p) }
foreach ($p in 0..14) { python train.py --backbone resnet --test ("p{0:D2}" -f $p) }
```
 
   3-fold (5 people held out per fold), for each backbone:
 
```
python train.py --backbone deit --test p00 p01 p02 p03 p04
python train.py --backbone deit --test p05 p06 p07 p08 p09
python train.py --backbone deit --test p10 p11 p12 p13 p14
```
 
   The extra 3-fold experiments use the same three folds with:
   `--backbone resnet --lr 3e-4 --out runs_resnet_lr3e-4`,
   `--backbone deit --lr 3e-4 --out runs_deit_lr3e-4`,
   `--backbone deit --no-pretrained --out runs_deit_scratch`.
 
3. Analyze:
 
```
python analyze_runs.py
python compare_ablations.py
```
 
## Running the live system
 
Model weights (`model.pt`, about 90 MB each) are not in the repo, so train first. `calibrate.py` and `gaze_demo.py` load `runs/deit_test-p05-p06-p07-p08-p09/model.pt` by default; `user_interface.py` loads `runs/deit_test-p14/model.pt`. Use `--checkpoint` to choose another.
 
```
python live.py                                  # check the camera, landmarks and normalized crop
python gaze_demo.py                             # live gaze prediction
python calibrate.py                             # calibration, then the 27-trial grid test
python user_interface.py                        # communication board
python user_interface.py --task "I NEED WATER"  # timed typing task
```
 
Press SPACE to start calibration and Esc to quit. The live tools were only tested on Windows: they use the Media Foundation camera backend, read the screen size from Windows (or pass `--screen-width` and `--screen-height`), and speak through Windows text-to-speech.
 
## Main results
 
Leave-one-person-out on MPIIFaceGaze: DeiT-Small 4.85° vs ResNet-50 5.56° mean angular error, DeiT better for 11 of 15 people (paired t-test p = 0.017). Live, one user: 77 of 81 grid trials correct over three sessions. Full details are in the report.
 
## Acknowledgements
 
- MPIIFaceGaze: Zhang, Sugano, Fritz, Bulling, CVPRW 2017
- Data normalization: Zhang, Sugano, Bulling, ETRA 2018
- Pretrained models: timm (Wightman), DeiT (Touvron et al., ICML 2021), ResNet (He et al., CVPR 2016)
- Face landmarks: MediaPipe Face Landmarker (Google)
 