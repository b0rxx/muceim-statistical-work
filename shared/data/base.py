"""Base abstractions for SOLID dataset fetching and local resolution."""

from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

from shared.core.io import DATA_ROOT, SLIDES_ROOT, ensure_dir

DRIVE_DATA_FILES_FOLDER_ID = "1BdU6VdRA2OBOA_KaICAJW2KKfsmK_GEs"


class DatasetFetcher(ABC):
    """Abstract fetcher resolving course datasets into git-ignored data/."""

    @property
    @abstractmethod
    def domain(self) -> str:
        """Short domain key used by CLI (e.g. 'insurance', 'hurricanes', 'timeseries')."""

    @property
    @abstractmethod
    def filenames(self) -> tuple[str, ...]:
        """Required dataset filenames belonging to this domain."""

    @property
    def target_dir(self) -> Path:
        return DATA_ROOT / self.domain

    def resolve(self, filename: str, *, auto_fetch: bool = True) -> Path:
        """Return local path to filename, linking from slides/Data Files or fetching if missing."""
        ensure_dir(self.target_dir)
        dest = self.target_dir / filename
        if dest.exists():
            return dest

        slides_candidate = SLIDES_ROOT / "Data Files" / filename
        if slides_candidate.exists():
            shutil.copy2(slides_candidate, dest)
            return dest

        if auto_fetch:
            self.fetch(force=False)
            if dest.exists():
                return dest

        raise FileNotFoundError(
            f"Dataset '{filename}' not found in {self.target_dir} or {slides_candidate}. "
            f"Run: .venv/bin/python -m shared.data.fetch --domain {self.domain}"
        )

    def fetch(self, *, force: bool = False) -> list[Path]:
        """Populate target_dir from local slides/Data Files or Google Drive."""
        ensure_dir(self.target_dir)
        resolved: list[Path] = []
        missing: list[str] = []

        for fname in self.filenames:
            dest = self.target_dir / fname
            if dest.exists() and not force:
                resolved.append(dest)
                continue
            slides_src = SLIDES_ROOT / "Data Files" / fname
            if slides_src.exists():
                shutil.copy2(slides_src, dest)
                resolved.append(dest)
            else:
                missing.append(fname)

        if missing:
            drive_cache = ensure_dir(DATA_ROOT / "_drive_cache")
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--with",
                    "gdown",
                    "gdown",
                    "--folder",
                    f"https://drive.google.com/drive/folders/{DRIVE_DATA_FILES_FOLDER_ID}",
                    "-O",
                    str(drive_cache),
                ],
                check=True,
            )
            for fname in missing:
                src = drive_cache / fname
                if src.exists():
                    dest = self.target_dir / fname
                    shutil.copy2(src, dest)
                    resolved.append(dest)

        return resolved
