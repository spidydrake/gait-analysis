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

## Save annotated output and landmark CSV

```powershell
python src/test.py --output output\pose_tracking.mp4 --log-csv logs\pose_landmarks.csv
```

Press `Q` or `Esc` to stop the preview window.
