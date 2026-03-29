# MediaPipe Pose Tracker

Cleaned project focused on a single real-time pose tracking workflow using MediaPipe.

## Install

```powershell
pip install -r requirements.txt
```

## Download Tasks Models

The tracker now uses the newer MediaPipe Tasks Vision API, so you need the `.task` model files locally before running:

```powershell
mkdir models
curl.exe -L https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task -o models/pose_landmarker_full.task
curl.exe -L https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task -o models/hand_landmarker.task
```

## Run with webcam

```powershell
python src/test.py
```

Camera selection now defaults to [config/camera.json](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/config/camera.json). Change `"source"` to another camera index such as `1` or `2`.

## Run with a video file

```powershell
python src/test.py --source path\to\video.mp4
```

You can also point to a different config file:

```powershell
python src/test.py --config config\camera.json
```

## Save annotated output

```powershell
python src/test.py --output output\pose_tracking.mp4
```

## Hand Counter

The app now shows a right-hand vertical counter from `0` to `100`. Raising your right hand increases the value toward `100`, and lowering it decreases the value toward `0`.

## Full Hand Tracking

The tracker now runs the MediaPipe Tasks Pose Landmarker and Hand Landmarker together, so each detected hand includes the full palm and finger skeleton. The on-screen overlay shows whether pose and hand tracking are active, and the physics circle can react to palm and fingertip points instead of only a single hand point.

## GPU Delegate

`config/camera.json` now requests `"delegate": "gpu"`, and the code creates MediaPipe Tasks with an explicit `BaseOptions.Delegate.GPU` flag where supported. On Windows, the app now chooses `Delegate.CPU` automatically because MediaPipe Tasks GPU delegation is not available there, and other unsupported runtimes also fall back to CPU.

## Extend controls

Runtime orchestration now lives in [src/pose_tracker/app.py](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/app.py), pose estimation in [src/pose_tracker/pose.py](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/pose.py), config loading in [src/pose_tracker/config.py](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/config.py), and interactive controls in [src/pose_tracker/controls](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/controls).

To add a new future control, implement the control in `src/pose_tracker/controls/` and register it in `src/pose_tracker/controls/__init__.py` without changing the main app loop.

Press `Q` or `Esc` to stop the preview window.
