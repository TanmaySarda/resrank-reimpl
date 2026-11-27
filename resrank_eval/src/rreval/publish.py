"""Upload the results folder as a new version of a Kaggle dataset (small: a few MB), optionally on a timer."""
from __future__ import annotations

import contextlib
import io
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional


def stage_results(results_dir: str | Path, stage_dir: str | Path) -> int:
    """Hard-link every finished file into stage_dir (skipping half-written .tmp files). Returns the file count."""
    results_dir, stage_dir = Path(results_dir), Path(stage_dir)
    shutil.rmtree(stage_dir, ignore_errors=True)
    n = 0
    for src in sorted(results_dir.rglob("*")):
        if not src.is_file() or src.name.endswith(".tmp"):
            continue
        dst = stage_dir / src.relative_to(results_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        n += 1
    return n


def _default_uploader() -> Callable:
    import kagglehub

    def upload(handle: str, folder: str, version_notes: str = "") -> None:
        buf = io.StringIO()
        logging.disable(logging.INFO)
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                kagglehub.dataset_upload(handle, folder, version_notes=version_notes)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"{type(e).__name__}: {e}\n{buf.getvalue()[-600:]}") from e
        finally:
            logging.disable(logging.NOTSET)

    return upload


def upload_results(handle: str, results_dir: str | Path, notes: str = "", uploader: Optional[Callable] = None,
                   stage_dir: Optional[str | Path] = None) -> int:
    """Upload everything under results_dir as the whole content of a new dataset version."""
    if "/" not in handle:
        raise ValueError("handle must look like '<kaggle-username>/<dataset-name>'")
    uploader = uploader or _default_uploader()
    stage = Path(stage_dir or Path(results_dir).parent / "_upload_results")
    n = stage_results(results_dir, stage)
    if n == 0:
        raise FileNotFoundError(f"nothing to upload under {results_dir}")
    try:
        uploader(handle, str(stage), version_notes=notes)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return n


def count_entries(results_dir: str | Path) -> int:
    return sum(1 for _ in Path(results_dir).glob("entries/*/*.json"))


def watch(handle: str, results_dir: str | Path, interval_s: float, stop_file: str | Path,
          uploader: Optional[Callable] = None, log: Callable = print, sleep: Callable = time.sleep) -> int:
    """Upload whenever new entries appeared, every interval_s seconds, until stop_file exists (then once more).
    Returns the number of uploads made. A failed upload is reported and retried at the next interval."""
    last, uploads = -1, 0
    while True:
        stopping = Path(stop_file).exists()
        n = count_entries(results_dir)
        if n != last and n > 0:
            try:
                files = upload_results(handle, results_dir, f"{n} entries", uploader)
                last, uploads = n, uploads + 1
                log(f"[publish] uploaded {files} files ({n} entries) to {handle}")
            except Exception as e:  # noqa: BLE001
                log(f"[publish] WARNING: upload failed ({type(e).__name__}: {e}); will retry")
        if stopping:
            return uploads
        sleep(interval_s)
