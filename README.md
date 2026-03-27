# MediaPipe Pose Tracker

Cleaned project focused on a single real-time pose tracking workflow using MediaPipe.

## Install

```powershell
pip install -r requirements.txt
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

## Extend controls

Runtime orchestration now lives in [src/pose_tracker/app.py](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/app.py), pose estimation in [src/pose_tracker/pose.py](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/pose.py), config loading in [src/pose_tracker/config.py](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/config.py), and interactive controls in [src/pose_tracker/controls](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/src/pose_tracker/controls).

To add a new future control, implement the control in `src/pose_tracker/controls/` and register it in `src/pose_tracker/controls/__init__.py` without changing the main app loop.

Press `Q` or `Esc` to stop the preview window.
