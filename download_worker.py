"""Standalone worker process for resumable Hugging Face model downloads."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import tqdm as hf_tqdm


def get_repo_cached_bytes(repo_id: str, cache_dir: Path | None = None) -> int:
    """Sums completed blob sizes for a Hugging Face repository."""
    if not repo_id or "/" not in repo_id:
        return 0
    if cache_dir is not None:
        hub_dir = cache_dir
    else:
        hub_override = os.environ.get("HF_HUB_CACHE", "").strip()
        if hub_override:
            hub_dir = Path(hub_override)
        else:
            hub_dir = (
                Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
                / "hub"
            )
    blobs_dir = hub_dir / f"models--{repo_id.replace('/', '--')}" / "blobs"
    if not blobs_dir.is_dir():
        return 0

    total = 0
    for entry in blobs_dir.iterdir():
        name = entry.name
        if name.endswith(".incomplete") or name.endswith(".lock"):
            continue
        try:
            if entry.exists():
                total += entry.stat().st_size
        except OSError:
            pass
    return total


def _fetch_total_bytes(repo_id: str, fallback_bytes: int) -> int:
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
        total = sum((getattr(s, "size", 0) or 0) for s in (info.siblings or []))
        if total > 0:
            return int(total)
    except Exception:
        pass
    return max(1, int(fallback_bytes))


class _WorkerTracker:
    """Thread-safe progress tracker for snapshot_download / hf-xet bars."""

    def __init__(self, total_bytes: int, initial_cached_bytes: int) -> None:
        self._lock = threading.Lock()
        self._next_id = 0
        self._base_total = max(1, int(total_bytes))
        self._initial_cached = max(0, int(initial_cached_bytes))
        self._bars: dict[int, tuple[str, int, int]] = {}
        self._samples: deque[tuple[float, int]] = deque(maxlen=40)

    def next_bar_id(self) -> int:
        with self._lock:
            bar_id = self._next_id
            self._next_id += 1
            return bar_id

    @staticmethod
    def classify_bar(desc: str, unit: str | None, unit_scale: bool) -> str:
        lower = (desc or "").lower()
        if "fetching" in lower:
            return "files"
        if "reconstruct" in lower:
            return "reconstruct"
        if unit == "B" or unit_scale or "download" in lower or "bytes" in lower:
            return "download"
        return "other"

    def update_bar(self, bar_id: int, role: str, current: int, total: int) -> None:
        with self._lock:
            self._bars[bar_id] = (role, max(0, int(current)), max(0, int(total)))

    def snapshot_dict(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            download_cur = 0
            download_tot = 0
            reconstruct_cur = 0
            reconstruct_tot = 0
            files_done = 0
            files_total = 0

            for role, cur, tot in self._bars.values():
                if role == "download":
                    download_cur += cur
                    download_tot += tot
                elif role == "reconstruct":
                    reconstruct_cur += cur
                    reconstruct_tot += tot
                elif role == "files":
                    files_done += cur
                    files_total += tot

            session_bytes = max(download_cur, reconstruct_cur)
            total_bytes = max(
                self._base_total,
                self._initial_cached + max(download_tot, reconstruct_tot),
            )
            downloaded_bytes = min(total_bytes, self._initial_cached + session_bytes)

            self._samples.append((now, downloaded_bytes))
            while len(self._samples) > 2 and (now - self._samples[0][0]) > 3.0:
                self._samples.popleft()

            speed_bps = 0.0
            if len(self._samples) >= 2:
                t0, b0 = self._samples[0]
                dt = now - t0
                if dt > 0.05 and downloaded_bytes >= b0:
                    speed_bps = (downloaded_bytes - b0) / dt

            percent = (
                min(100.0, (downloaded_bytes / total_bytes) * 100.0)
                if total_bytes > 0
                else 0.0
            )
            speed_mb_s = speed_bps / (1024 * 1024)
            eta_seconds = (
                (total_bytes - downloaded_bytes) / speed_bps
                if speed_bps > 1024 and downloaded_bytes < total_bytes
                else None
            )

            return {
                "downloaded_bytes": downloaded_bytes,
                "total_bytes": total_bytes,
                "percent": round(percent, 2),
                "speed_mb_s": round(speed_mb_s, 2),
                "eta_seconds": round(eta_seconds, 1) if eta_seconds is not None else None,
                "files_done": files_done,
                "files_total": files_total,
            }


def _make_worker_tqdm(tracker: _WorkerTracker):
    class _WorkerTqdm(hf_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._tracker_id = tracker.next_bar_id()
            desc = str(kwargs.get("desc") or "")
            unit = kwargs.get("unit")
            unit_scale = bool(kwargs.get("unit_scale", False))
            self._tracker_role = tracker.classify_bar(desc, unit, unit_scale)
            self._tracked_n = int(kwargs.get("initial") or 0)
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                max(self._tracked_n, int(getattr(self, "n", 0) or 0)),
                int(getattr(self, "total", 0) or 0),
            )

        def update(self, n: float | None = 1) -> bool | None:
            if n is not None:
                self._tracked_n += int(n)
            res = super().update(n)
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                max(self._tracked_n, int(getattr(self, "n", 0) or 0)),
                int(getattr(self, "total", 0) or 0),
            )
            return res

        def reset(self, total: float | None = None) -> None:
            self._tracked_n = 0
            res = super().reset(total=total)
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                int(getattr(self, "n", 0) or 0),
                int(getattr(self, "total", 0) or 0),
            )
            return res

        def close(self) -> None:
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                max(self._tracked_n, int(getattr(self, "n", 0) or 0)),
                int(getattr(self, "total", 0) or 0),
            )
            return super().close()

    return _WorkerTqdm


def _emit(prefix: str, payload: dict[str, Any]) -> None:
    print(f"{prefix}:{json.dumps(payload)}", flush=True)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if len(sys.argv) < 3:
        _emit("ERROR", {"message": "Usage: download_worker.py <repo_id> <fallback_bytes>"})
        return 2

    repo_id = sys.argv[1]
    fallback_bytes = int(sys.argv[2])

    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        raise SystemExit(0)

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_signal)

    total_bytes = _fetch_total_bytes(repo_id, fallback_bytes)
    initial_cached = min(total_bytes, get_repo_cached_bytes(repo_id))
    tracker = _WorkerTracker(total_bytes=total_bytes, initial_cached_bytes=initial_cached)
    _emit("PROGRESS", tracker.snapshot_dict())

    def _reporter() -> None:
        while not stop_event.wait(0.25):
            _emit("PROGRESS", tracker.snapshot_dict())

    reporter_thread = threading.Thread(target=_reporter, daemon=True)
    reporter_thread.start()

    try:
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            tqdm_class=_make_worker_tqdm(tracker),
        )
        stop_event.set()
        reporter_thread.join(timeout=1.0)
        _emit("DONE", {"path": str(snapshot_path), "total_bytes": total_bytes})
        return 0
    except SystemExit:
        stop_event.set()
        return 0
    except Exception as exc:
        stop_event.set()
        _emit("ERROR", {"message": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
