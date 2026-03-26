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

Set `"compute_device"` to `"cpu"` or `"gpu"` in your config file to choose where inference should run.

## CPU and GPU configs

Use [config/cpu.json](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/config/cpu.json) for the standard CPU path:

```powershell
python src/test.py --config config\cpu.json
```

Use [config/gpu.json](/c:/Users/spidy/Documents/visual%20studio%20code/gait%20analysis/config/gpu.json) for the MediaPipe Tasks GPU path:

```powershell
python src/test.py --config config\gpu.json
```

`config/gpu.json` requires a MediaPipe `.task` pose model at `models\pose_landmarker.task`. On Windows, MediaPipe GPU delegate is not supported, so the script will fall back to CPU when `gpu_fallback_to_cpu` is `true`.

You can also override the config directly from the command line:

```powershell
python src/test.py --compute-device cpu
python src/test.py --compute-device gpu
```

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
