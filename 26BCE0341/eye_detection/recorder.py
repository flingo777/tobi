"""CSV logging of EyeFeatures - the file handed to Team 5."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from .schema import CSV_COLUMNS, EyeFeatures


class FeatureRecorder:
    def __init__(self, out_dir: Path | str, user_id: str):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = out_dir / f"eye_features_{user_id}_{stamp}.csv"
        self.user_id = user_id
        self._file = self.path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self.rows = 0

    def write(self, features: EyeFeatures) -> None:
        self._writer.writerow(features.to_row(self.user_id))
        self.rows += 1

    def close(self) -> None:
        self._file.close()
