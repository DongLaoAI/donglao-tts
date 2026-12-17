"""Manifest access for large jsonl datasets."""

import logging
import os
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def willneed(path: str) -> None:
    """Hint: read the whole file into the page cache, sequentially and asynchronously (no effect on failure)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def prepare_block_index(path: str) -> None:
    """Build the offset index and the pack-id sidecar once, in the main process (before the loader processes start)."""
    LazyEntries(path, 0, 1).ensure_pack_ids()


class LazyEntries:
    """This rank's stride of manifest lines, read on demand via an offset index.

    Large manifests (tens of GB) would otherwise be held as per-process string
    lists by every loader subprocess. The index is a uint64 array of line-start
    offsets cached next to the manifest; the lines themselves stay on disk and
    are served through the (shared, reclaimable) page cache.
    """

    def __init__(self, path: str, rank: int, world_size: int) -> None:
        self._path = Path(path)
        self._rank = rank
        self._world = world_size
        self._offsets = None
        self._file = None
        self._ensure_index()

    def _index_path(self) -> Path:
        return self._path.with_name(self._path.name + ".idx")

    def _ensure_index(self) -> None:
        idx = self._index_path()
        src = self._path.stat()
        if idx.exists():
            meta = idx.stat()
            if meta.st_mtime >= src.st_mtime and meta.st_size > 8:
                return
        offsets = [0]
        with self._path.open("rb") as f:
            for line in f:
                offsets.append(offsets[-1] + len(line))
        arr = np.asarray(offsets, dtype=np.uint64)
        tmp = idx.with_name(idx.name + f".tmp.{os.getpid()}")
        arr.tofile(tmp)
        os.replace(tmp, idx)  # concurrent builders write identical content
        logger.info(f"indexed {len(arr) - 1} lines of {self._path.name}")

    # pack id of each manifest line: "..., "pack": 12, "lat": [...]" (the JSON key; a transcript cannot contain an unescaped quote)
    _PACK_RE = re.compile(rb'"pack": (\d+), "lat"')

    def _packs_path(self) -> Path:
        return self._path.with_name(self._path.name + ".packs.npy")

    def ensure_pack_ids(self) -> Path:
        """Sidecar <manifest>.packs.npy: int32 pack id of every line (-1 = line without one). One sequential pass, cached."""
        p = self._packs_path()
        if p.exists() and p.stat().st_mtime >= self._path.stat().st_mtime:
            return p
        ids = []
        with self._path.open("rb") as f:
            for line in f:
                m = self._PACK_RE.search(line)
                ids.append(int(m.group(1)) if m else -1)
        tmp = p.with_name(p.name + f".tmp.{os.getpid()}.npy")
        np.save(tmp, np.asarray(ids, dtype=np.int32))
        os.replace(tmp, p)
        logger.info(f"pack ids of {len(ids)} lines of {self._path.name} -> {p.name}")
        return p

    def pack_ids(self) -> np.ndarray | None:
        """Pack id of each of THIS rank's lines (same stride as the entries); None if the manifest has no pack field."""
        ids = np.load(self.ensure_pack_ids())[self._rank :: self._world]
        return None if len(ids) == 0 or bool((ids < 0).any()) else ids

    def _load(self) -> None:
        all_offsets = np.fromfile(self._index_path(), dtype=np.uint64)
        starts, ends = all_offsets[:-1], all_offsets[1:]
        self._starts = starts[self._rank :: self._world]
        self._ends = ends[self._rank :: self._world]
        self._offsets = True
        willneed(str(self._path))  # lines are read one by one at random: pull the file into the page cache sequentially

    def __len__(self) -> int:
        if self._offsets is None:
            self._load()
        return len(self._starts)

    def __getitem__(self, i: int) -> str:
        if self._offsets is None:
            self._load()
        if self._file is None:
            self._file = self._path.open("rb")
        # pread: positional read with no shared file offset (get_entry may run on the loader's I/O
        # threads; seek()+read() on a shared handle would race).
        start, end = int(self._starts[i]), int(self._ends[i])
        return os.pread(self._file.fileno(), end - start, start).decode()

    def __getstate__(self) -> dict[str, object]:
        return {"_path": self._path, "_rank": self._rank, "_world": self._world}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._offsets = None
        self._file = None


def load_entries(path: str, rank: int, world_size: int) -> LazyEntries:
    entries = LazyEntries(path, rank, world_size)
    logger.info(f"indexed {len(entries)} entries from {path} (rank {rank}/{world_size})")
    assert len(entries), f"no entries for rank {rank} in {path}"
    return entries
