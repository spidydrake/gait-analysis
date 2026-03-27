from __future__ import annotations

import os
import warnings

# Keep MediaPipe/TFLite startup output focused on actionable app messages.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings(
    "ignore",
    message=r"SymbolDatabase\.GetPrototype\(\) is deprecated\..*",
    category=UserWarning,
    module=r"google\.protobuf\.symbol_database",
)

from pose_tracker import main


if __name__ == "__main__":
    raise SystemExit(main())
