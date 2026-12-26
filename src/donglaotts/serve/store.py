"""Server-side storage of what the server generated: every audio is kept on disk with its settings (so the history survives a restart,
can be played, downloaded and deleted later, and an API client can fetch the file again by id).

    <outputs_dir>/<id>.<wav|flac|mp3>     the audio exactly as it was returned
    <outputs_dir>/<id>.json           text, voice, model, seconds, settings, creation time

`id` sorts by time (`YYYYMMDD-HHMMSS-<ms><counter>`, 6 hex digits); the oldest items are removed when there are more than `max_items`.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


class OutputStore:
    def __init__(self, root: str | Path | None, max_items: int = 1000):
        self.root = Path(root) if root else None
        self.max_items = max_items
        self._lock = threading.Lock()
        self._n = 0
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.root is not None

    def save(self, audio: bytes, ext: str, meta: dict) -> str | None:
        """Write the audio and its metadata; returns the id (None when storage is off)."""
        if not self.root:
            return None
        now = time.time()
        with self._lock:
            self._n = (self._n + 1) % 4096
            oid = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{int(now * 1000) % 1000:03x}{self._n:03x}"
        meta = {"id": oid, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ext": ext, **meta}
        with self._lock:
            self._atomic(self.root / f"{oid}.{ext}", audio)
            self._atomic(self.root / f"{oid}.json", json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
            self._prune()
        return oid

    @staticmethod
    def _atomic(path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def _ids(self) -> list[str]:
        return (
            sorted((p.stem for p in self.root.glob("*.json") if _ID.fullmatch(p.stem)), reverse=True)
            if self.root
            else []
        )

    def _prune(self) -> None:
        for oid in self._ids()[self.max_items :]:
            self.delete(oid)

    def count(self) -> int:
        return len(self._ids())

    def list(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Newest first."""
        out = []
        for oid in self._ids()[offset : offset + limit]:
            try:
                out.append(json.loads((self.root / f"{oid}.json").read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out

    def meta(self, oid: str) -> dict | None:
        if not self.root or not _ID.fullmatch(oid):
            return None
        try:
            return json.loads((self.root / f"{oid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def audio_path(self, oid: str) -> Path | None:
        m = self.meta(oid)
        p = self.root / f"{oid}.{m['ext']}" if m else None
        return p if p and p.is_file() else None

    def delete(self, oid: str) -> bool:
        if not self.root or not _ID.fullmatch(oid):
            return False
        found = False
        for p in self.root.glob(f"{oid}.*"):
            p.unlink(missing_ok=True)
            found = True
        return found

    def clear(self) -> int:
        n = 0
        for oid in self._ids():
            n += self.delete(oid)
        return n
