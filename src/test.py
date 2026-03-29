from __future__ import annotations

import os
import sys
import warnings

# Keep MediaPipe/TFLite startup output focused on actionable app messages.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
warnings.filterwarnings(
    "ignore",
    message=r"SymbolDatabase\.GetPrototype\(\) is deprecated\..*",
    category=UserWarning,
    module=r"google\.protobuf\.symbol_database",
)


class _FilteredStderr:
    def __init__(self, wrapped) -> None:
        self._wrapped = wrapped
        self._buffer = ""
        self.encoding = getattr(wrapped, "encoding", "utf-8")

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._write_line(line + "\n")
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self._write_line(self._buffer)
            self._buffer = ""
        self._wrapped.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._wrapped, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._wrapped.fileno()

    def _write_line(self, line: str) -> None:
        if "inference_feedback_manager.cc:114" in line:
            return
        if "Feedback manager requires a model with a single signature inference" in line:
            return
        if "All log messages before absl::InitializeLog() is called are written to STDERR" in line:
            return
        self._wrapped.write(line)


sys.stderr = _FilteredStderr(sys.stderr)

from pose_tracker import main


if __name__ == "__main__":
    raise SystemExit(main())
