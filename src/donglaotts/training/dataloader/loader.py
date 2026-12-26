"""Training data loader.

Two kinds of manifest rows (see docs/DATA.md):
  * packed rows (`pack`, `lat`, `stitch`): codec latents are read from the packed store, no audio is touched (training);
  * audio rows (`path`, `words`): the codec encoder runs on the audio in the trainer (validation).
One sample = a random word-boundary cut of an utterance: audio before the cut is the voice prompt, audio after it is the
target, paired with the phonemes of the words after the cut. Lines are sharded across ranks by line index.
"""

import json
import logging
import os
import queue
import random
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
import torch

from donglaottsv2.speaker_table import SpeakerTable

from . import audio
from .containers import Batch, Entry
from .manifest import load_entries
from .phone_table import PhoneTable

logger = logging.getLogger(__name__)


T = TypeVar("T")


def _willneed(path: str) -> None:
    """Ask the kernel to read the whole file into the page cache, sequentially and asynchronously.

    Samples are small random reads from a store far larger than the cache of a cold start; on a
    spinning disk those seeks cap training at ~1 it/s. Pulling a pack in with one sequential read the
    first time it is touched makes the whole store warm after a few thousand steps (also after a
    restart or an eviction). A hint only: failure (no fadvise, odd filesystem) changes nothing."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def _read_files(q: "queue.Queue[str]") -> None:
    """Read queued files start to end (into the page cache; the bytes are discarded)."""
    buf = bytearray(16 << 20)
    while True:
        path = q.get()
        try:
            with open(path, "rb", buffering=0) as f:
                while f.readinto(buf):
                    pass
        except OSError:
            pass


def _prefetch(iterator: Iterator[T], depth: int = 4) -> Iterator[T]:
    """Run the (synchronous, IO-bound) loader in a background thread.

    Closing the returned generator (explicitly, or when it is dropped half-read, as validation
    does after num_valid_batches) stops the thread and closes `iterator`. Without that the thread
    blocked forever on a full queue, pinning the source generator, its IO pool and the queued
    batches: one leaked thread set per validation, ~0.3 GiB each, which over a long run filled
    host RAM and starved the page cache."""
    q: queue.Queue[T | BaseException | None] = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item: T | BaseException | None) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def worker():
        try:
            for item in iterator:
                if not put(item):
                    break
        except BaseException as exc:  # noqa: BLE001 -- re-raised in the consumer
            put(exc)
        else:
            put(None)
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()  # runs the source generator's cleanup (its IO pool) on this thread

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        while True:  # free the queued batches now, not when the thread notices the flag
            try:
                q.get_nowait()
            except queue.Empty:
                break


MIN_CUT_SEC = 1.0  # keep at least this much audio on both sides of a cut
TRAIL_SEC = 0.2  # silence kept after the last word, so EOS has a consistent target


def eligible_cuts(
    entry: "Entry", max_voice_prompt_sec: float, min_cut_sec: float = MIN_CUT_SEC
) -> list[tuple[float, int]] | None:
    """(cut seconds, index of the first word after the cut) for every word boundary a training
    sample may be cut at; the loader draws one uniformly, the packer precomputes all of them."""
    if not entry.words:
        raise UnalignedEntry(f"{entry.path}: no word alignments; run training/scripts/align_data.py first")
    cuts = []
    for i in range(1, len(entry.words)):
        prev, cur = entry.words[i - 1], entry.words[i]
        if prev["end"] is None or cur["start"] is None:
            continue
        cut = 0.5 * (prev["end"] + cur["start"])
        if cut >= min_cut_sec and entry.duration - cut >= min_cut_sec:
            cuts.append((cut, i))
    if cuts:
        window = max_voice_prompt_sec if max_voice_prompt_sec > 0 else float("inf")
        eligible = [
            (c, i) for c, i in cuts if entry.words[i - 1].get("end") is not None and entry.words[i - 1]["end"] < window
        ]
        cuts = eligible or cuts[:1]  # degenerate windows: earliest valid cut
    return cuts or None


def last_word_end(entry: "Entry") -> float | None:
    spoken = [w for w in entry.words or [] if any(c.isalnum() for c in w["word"])]
    if not spoken or spoken[-1].get("end") is None:
        return None
    return max(w["end"] for w in spoken if w.get("end") is not None)


def latent_cut_frames(cut: float, stored: int, frame_rate: float) -> int:
    return min(max(round(cut * frame_rate), 1), stored - 1)


def latent_target_frames(
    entry: "Entry", cut_frames: int, stored: int, frame_rate: float, max_duration_sec: float
) -> int:
    cut_sec = cut_frames / frame_rate
    end = entry.duration
    last = last_word_end(entry)
    if last is not None and last > cut_sec:
        end = min(entry.duration, last + TRAIL_SEC)
    target_frames = int(min(end - cut_sec, max_duration_sec) * frame_rate)
    return max(1, min(target_frames, stored - cut_frames))


class UnalignedEntry(ValueError):
    """A manifest entry without word alignments (see training/scripts/align_data.py)."""


class DataLoader:
    # Augmentation knobs; class defaults keep instances built without __init__ (tests) valid.
    prompt_trim_max_sec: float = 0.0
    final_punct_dropout: float = 0.0
    phones: PhoneTable | None = None
    speaker_table: SpeakerTable | None = None

    def __init__(
        self,
        jsonl: str,
        tokenize: Callable[[str], list[int]],
        batch_size: int,
        sample_rate: int,
        frame_rate: float,
        max_duration_sec: float,
        max_voice_prompt_sec: float,
        rank: int,
        world_size: int,
        seed: int = 0,
        shuffle: bool = True,
        io_workers: int = 16,
        num_bucket_batches: int = 1,
        prompt_trim_max_sec: float = 0.0,
        final_punct_dropout: float = 0.0,
        shuffle_block_units: int = 0,
        warm_window: bool = False,
        block_seed: int | None = None,
        prefetch_files: bool = True,
        phones: str | None = None,
        speaker_emb: str | None = None,
    ):
        self.shuffle_block_units = shuffle_block_units
        self.warm_window = warm_window
        self.prefetch_files = prefetch_files  # block mode: one loader process per rank reads the windows ahead
        self._prefetch_q: queue.Queue[str] | None = None
        # unit order / window choice: the SAME seed in every loader process, so they all work on the same window of units
        self._unit_rng = random.Random(seed if block_seed is None else block_seed)
        self._groups: dict[int, np.ndarray] | None = None
        self.jsonl = jsonl
        # precomputed phoneme ids (phone_table.py): the text tokens come from this table instead of `tokenize`
        self.phones = PhoneTable(phones) if phones else None
        self.num_bucket_batches = num_bucket_batches
        self.entries = load_entries(jsonl, rank, world_size)
        if self.phones is not None:
            n_lines = os.path.getsize(self.entries._index_path()) // 8 - 1
            assert self.phones.rows == n_lines, f"{phones}: {self.phones.rows} rows but {jsonl} has {n_lines} lines"
        # v2: precomputed speaker embeddings (speaker_table.py), one row per manifest line
        self.speaker_table = SpeakerTable(speaker_emb) if speaker_emb else None
        if self.speaker_table is not None:
            n_lines = os.path.getsize(self.entries._index_path()) // 8 - 1
            assert len(self.speaker_table) == n_lines, (
                f"{speaker_emb}: {len(self.speaker_table)} rows but {jsonl} has {n_lines} lines"
            )
        self.tokenize = tokenize
        self.batch_size = batch_size
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.max_duration_sec = max_duration_sec
        self.max_voice_prompt_sec = max_voice_prompt_sec
        self.prompt_trim_max_sec = prompt_trim_max_sec
        self.final_punct_dropout = final_punct_dropout
        self.shuffle = shuffle
        self.io_workers = io_workers
        self._failures = 0
        self.rng = random.Random(seed)
        self.frame_size = int(sample_rate / frame_rate)
        meta_path = Path(jsonl).with_suffix(".meta.json")
        self.stitch_frames = 0
        self.latent_dim = 64  # the pack's .meta.json ("latent_dim") is authoritative
        self.pack = False
        self._mm: dict[str, np.memmap] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.stitch_frames = int(meta["stitch_frames"])
            self.pack = bool(meta.get("pack"))
            self.latent_dim = int(meta.get("latent_dim", 64))
            self.latents_root = Path(jsonl).parent
            logger.info(f"latent mode: stitch_frames={self.stitch_frames} from {meta_path.name}")

    MIN_CUT_SEC = 1.0  # keep at least this much audio on both sides of a cut
    TRAIL_SEC = 0.2  # silence kept after the last word, so EOS has a consistent target

    def _cap_prompt(self, prompt: npt.NDArray[np.float32]) -> tuple[npt.NDArray[np.float32], int]:
        """Truncate the prompt to the configured cap; collation pads to batch max."""
        if self.max_voice_prompt_sec > 0:
            prompt_samples = int(self.max_voice_prompt_sec * self.sample_rate)
            prompt = prompt[:prompt_samples]
        if self.prompt_trim_max_sec > 0:
            drop = int(self.rng.uniform(0.0, self.prompt_trim_max_sec) * self.sample_rate)
            prompt = prompt[: max(len(prompt) - drop, min(len(prompt), self.sample_rate))]
        return prompt, len(prompt)

    def _text_tokens(self, entry: Entry, text: str, first_word: int) -> torch.Tensor:
        """Text tokens of `text` (= the words of `entry` from first_word on): the tokenizer, or the precomputed phoneme ids."""
        if self.phones is None:
            return self._tokens(text)
        if entry.words is not None and self.phones.n_words(entry.row) != len(entry.words):
            raise ValueError(
                f"{entry.path}: phoneme table has {self.phones.n_words(entry.row)} words, the row {len(entry.words)}"
            )
        ids = self.phones.suffix(entry.row, first_word)
        if len(ids) == 0:
            raise ValueError(f"{entry.path}: no phonemes after word {first_word}")
        # same augmentation as _tokens: only a final period goes, "?" and "!" change how the sentence is said
        if (
            self.final_punct_dropout > 0
            and self.rng.random() < self.final_punct_dropout
            and ids[-1] == self.phones.period_id
            and len(ids) > 1
        ):
            ids = ids[:-1]
        return torch.from_numpy(ids)

    def _tokens(self, text: str) -> torch.Tensor:
        """Tokenize the target text, dropping a final period with probability
        final_punct_dropout so unpunctuated prompts are in distribution. Only the
        period goes: "?" and "!" change how the sentence is said."""
        if self.final_punct_dropout > 0 and self.rng.random() < self.final_punct_dropout:
            text = re.sub(r"\.\s*$", "", text) or text
        return torch.tensor(self.tokenize(text), dtype=torch.long)

    @staticmethod
    def _last_word_end(entry: Entry) -> float | None:
        """End of the last aligned word, i.e. where the speech actually stops.

        None when the entry carries no alignment, which is the documented
        manifest format without `words`, or when its last spoken word is
        unaligned: aligners leave words such as "1943" without times, and
        trimming at the word before would cut a sentence-final number out of
        the audio while the transcript keeps it. Trailing punctuation-only
        words ("»", "?") are not spoken and are skipped.
        """
        spoken = [w for w in entry.words or [] if any(c.isalnum() for c in w["word"])]
        if not spoken or spoken[-1].get("end") is None:
            return None
        return max(w["end"] for w in spoken if w.get("end") is not None)

    def _choose_cut(self, entry: Entry) -> tuple[float, str, int] | None:
        """(cut in seconds, transcript of the words after it, index of the first of those words), None without a valid cut."""
        # Cut the utterance at a random point between two aligned words: audio before the cut =
        # voice conditioning, audio after = target, paired with the remaining words as text.
        cuts = eligible_cuts(entry, self.max_voice_prompt_sec, self.MIN_CUT_SEC)
        if not cuts:
            return None
        cut, i = self.rng.choice(cuts)
        return cut, " ".join(w["word"] for w in entry.words[i:]), i

    def _sample(self, entry: Entry) -> tuple[Any, ...]:
        """Audio rows: (wav, tokens, prompt wav, prompt samples); packed rows: _sample_pack's tuple."""
        if entry.lat is not None:
            return self._sample_pack(entry)
        chosen = self._choose_cut(entry)
        if chosen is not None:
            cut, text, w0 = chosen
            tokens = self._text_tokens(entry, text, w0)
            # Trim to the last word (plus a short tail) rather than the end
            # of the file: 12% of utterances carry >1s of trailing silence,
            # and training on it teaches the model to emit silence instead of
            # EOS, so generations never terminate. dora does the same thing
            # via align_wav_on_words.
            end = entry.duration
            last = self._last_word_end(entry)
            if last is not None and last > cut:
                end = min(entry.duration, last + self.TRAIL_SEC)
            wav = audio._load_window(
                entry.path,
                entry.start + cut,
                min(end - cut, self.max_duration_sec),
                self.sample_rate,
            )
            # The prompt is everything from the utterance start to the
            # cut (bounded by the window via cut selection).
            prompt, length = self._cap_prompt(audio._load_window(entry.path, entry.start, cut, self.sample_rate))
            return wav, tokens, prompt, length
        last = self._last_word_end(entry)
        end = min(entry.duration, last + self.TRAIL_SEC) if last is not None else entry.duration
        duration = min(end, self.max_duration_sec)
        wav = audio._load_window(entry.path, entry.start, duration, self.sample_rate)
        tokens = self._text_tokens(entry, entry.transcript, 0)
        # No alignment: voice prompt from a random window of the same file.
        fallback_sec = self.max_voice_prompt_sec if self.max_voice_prompt_sec > 0 else 3.0
        prompt_start = self.rng.uniform(0, max(0.0, entry.duration - fallback_sec))
        prompt, length = self._cap_prompt(
            audio._load_window(entry.path, entry.start + prompt_start, fallback_sec, self.sample_rate)
        )
        return wav, tokens, prompt, length

    def _latent_prompt(self, lat: torch.Tensor, cut_frames: int) -> torch.Tensor:
        stored = lat.shape[0]
        cap = max(1, int(self.max_voice_prompt_sec * self.frame_rate)) if self.max_voice_prompt_sec > 0 else stored
        if cut_frames > 0:
            return self._trim_prompt_frames(lat[: min(cut_frames, cap)])
        start = self.rng.randint(0, max(0, stored - cap))
        return self._trim_prompt_frames(lat[start : start + cap])

    def _trim_prompt_frames(self, prompt: torch.Tensor) -> torch.Tensor:
        """Drop a uniform 0..prompt_trim_max_sec tail (in frames), keeping >= 1 s."""
        if self.prompt_trim_max_sec <= 0:
            return prompt
        drop = self.rng.randint(0, int(round(self.prompt_trim_max_sec * self.frame_rate)))
        keep = max(prompt.shape[0] - drop, min(prompt.shape[0], int(self.frame_rate)))
        return prompt[:keep]

    def _mmap(self, entry: Entry, kind: str) -> np.memmap:
        path = str(self.latents_root / "pack" / f"{entry.pack:05d}.{kind}.bin")
        if path not in self._mm:
            if not (self.shuffle and self.shuffle_block_units > 0):
                _willneed(path)
            self._mm[path] = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, self.latent_dim)
        return self._mm[path]

    def _sample_pack(self, entry: Entry) -> tuple[Any, ...]:
        """(cold stitch latents, tokens, prompt latents, tail latents, target frames), straight
        from the packed store: no audio is read and Mimi is not run."""
        assert entry.lat is not None and entry.stitch is not None
        off, stored = entry.lat
        lat_all = self._mmap(entry, "lat")
        chosen = self._choose_cut(entry)
        if chosen is None or stored <= 1:
            cut_frames, text, w0 = 0, entry.transcript, 0
        else:
            cut_frames, text, w0 = latent_cut_frames(chosen[0], stored, self.frame_rate), chosen[1], chosen[2]
        tokens = self._text_tokens(entry, text, w0)
        target_frames = latent_target_frames(entry, cut_frames, stored, self.frame_rate, self.max_duration_sec)
        n = min(self.stitch_frames, target_frames)
        if cut_frames == 0:  # a cold start at the utterance start is the stored encode itself
            stitch = torch.from_numpy(np.array(lat_all[off : off + n]))
        else:
            s_off, s_n = entry.stitch[str(cut_frames)]
            assert s_n == n, (entry.path, cut_frames, s_n, n)
            stitch = torch.from_numpy(np.array(self._mmap(entry, "stitch")[s_off : s_off + n]))
        lo = off + cut_frames + n
        tail = torch.from_numpy(np.array(lat_all[lo : off + cut_frames + target_frames]))
        prompt = torch.from_numpy(np.array(lat_all[off : off + stored]))
        return stitch, tokens, self._latent_prompt(prompt, cut_frames), tail, target_frames

    @staticmethod
    def _pad_latents(seqs: tuple[torch.Tensor, ...], min_len: int) -> torch.Tensor:
        length = max(min_len, max(s.shape[0] for s in seqs))
        out = torch.zeros(len(seqs), length, seqs[0].shape[-1])
        for b, s in enumerate(seqs):
            out[b, : s.shape[0]] = s
        return out

    def _collate_latent(self, batch: list[tuple[Any, ...]]) -> Batch:
        stitches, tokens, prompts, tails, target_frames = zip(*batch, strict=True)
        num_prompt_frames = torch.tensor([max(1, p.shape[0]) for p in prompts], dtype=torch.long)
        # packed store: the cold stitch is already latents
        return Batch(
            torch.zeros(len(stitches), 1, 0),
            torch.tensor(target_frames, dtype=torch.long),
            list(tokens),
            torch.zeros(len(stitches), 1, 0),
            num_prompt_frames,
            tail_latents=self._pad_latents(tuple(torch.cat([a, b]) for a, b in zip(stitches, tails, strict=True)), 0),
            prompt_latents=self._pad_latents(prompts, 1),
        )

    def get_entry(self, index: int) -> Entry:
        d = json.loads(self.entries[index])
        return Entry(
            d["path"],
            float(d["duration"]),
            d["transcript"],
            d.get("words"),
            float(d.get("start", 0.0)),
            d.get("pack"),
            d.get("lat"),
            d.get("stitch"),
            row=self.entries._rank + index * self.entries._world,
        )

    def _sample_or_none(self, entry: Entry) -> tuple[Any, ...] | None:
        try:
            sample = self._sample(entry)
            if self.speaker_table is not None:  # rides as the last element, taken off again in _collate
                sample = (*sample, self.speaker_table.sample(entry.row, self.rng))
            return sample
        except UnalignedEntry:
            raise
        except Exception as exc:  # noqa: BLE001 — skip unreadable samples, whatever the cause
            self._failures += 1
            if self._failures % 1000 == 1:
                logger.warning(f"skipping unreadable sample ({self._failures} so far): {exc}")
            return None

    def __iter__(self) -> Iterator[Batch]:
        # Batches are produced in a background thread (the loader is IO-bound)
        # so the GPU never waits on network storage.
        return _prefetch(self._batches())

    def _batches(self) -> Iterator[Batch]:
        self._failures = 0
        # Each sample is two small reads from network storage, so the loader is
        # latency-bound rather than CPU-bound: fetching a batch's samples
        # concurrently keeps the GPUs fed. sphn releases the GIL, so threads are
        # enough. Without this a cold, wide corpus starves training (~2x).
        need = max(1, self.num_bucket_batches) * self.batch_size
        if len(self.entries) < need:
            raise ValueError(
                f"{len(self.entries)} entries in this loader's shard of {self.jsonl}, but the "
                f"first batch needs num_bucket_batches x batch_size = {need}. Lower "
                "data.num_bucket_batches (1 disables length bucketing), data.loader_procs or "
                "batch_size, use fewer ranks, or point at a larger manifest."
            )
        pool = ThreadPoolExecutor(max_workers=self.io_workers)
        try:
            yield from self._batches_with(pool)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _unit_groups(self) -> dict[int, np.ndarray]:
        """pack id -> indices (into this loader's entries) of the rows stored in that pack file."""
        if self._groups is None:
            ids = self.entries.pack_ids()
            if ids is None:
                raise ValueError(f"data.shuffle_block_units needs a packed manifest (pack ids): {self.jsonl}")
            order = np.argsort(ids, kind="stable")
            bounds = np.flatnonzero(np.diff(ids[order])) + 1
            self._groups = {int(ids[g[0]]): g for g in np.split(order, bounds) if len(g)}
        return self._groups

    def _hint_units(self, units: list[int]) -> None:
        """Queue these pack files for the background reader (one thread, files read sequentially IN ORDER: the current
        window is fully cached before the next one starts, instead of both competing for the disk head)."""
        if not self.prefetch_files:
            return
        if self._prefetch_q is None:
            self._prefetch_q = queue.Queue()
            threading.Thread(target=_read_files, args=(self._prefetch_q,), daemon=True, name="pack-prefetch").start()
        for u in units:
            for k in ("lat", "stitch"):
                self._prefetch_q.put(str(self.latents_root / "pack" / f"{u:05d}.{k}.bin"))

    def _warm_units(self, units: list[int], key: int) -> None:
        """Make sure these pack files are in the page cache before any of their rows is served: ONE loader process at a time
        (flock on a per-window file shared by the sibling processes) reads them start to end, the others wait and then find the
        pages cached. Eight processes streaming the same files at different offsets seek against each other (measured: ~36 MB/s
        on a disk that streams ~130 MB/s); one stream does not. With this the rows of a window never become random disk reads."""
        import contextlib
        import fcntl

        buf = bytearray(16 << 20)
        use_lock = (
            os.environ.get("DONGLAO_WARM_LOCK", "1") == "1"
        )  # 0 = every process streams the files by itself (A/B test)
        with (
            open(f"/tmp/donglaotts_warm_{os.getppid()}_{key}.lock", "w")
            if use_lock
            else contextlib.nullcontext() as lock
        ):
            if use_lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
            for u in units:
                for k in ("lat", "stitch"):
                    try:
                        with open(self.latents_root / "pack" / f"{u:05d}.{k}.bin", "rb", buffering=0) as f:
                            while f.readinto(buf):
                                pass
                    except OSError:
                        pass

    def _epoch_windows(self) -> Iterator[list[int]]:
        """Row indices of one epoch, one list per window.

        Plain shuffle: a single window with every row. Block shuffle (data.shuffle_block_units = B): the pack files (work units
        of ~600 consecutive utterances) are put in a random order, cut into windows of B files and the rows of one window are
        shuffled among themselves. The store is read from a spinning disk and is larger than RAM: a fully random row order
        pulls whole pack files for one row each (and thrashes the cache), while a window is read ONCE, sequentially, and the
        next window is prefetched while this one is trained on. Every loader process uses the same unit order."""
        if not (self.shuffle and self.shuffle_block_units > 0):
            order = list(range(len(self.entries)))
            if self.shuffle:
                self.rng.shuffle(order)
            yield order
            return
        groups = self._unit_groups()
        units = sorted(groups)
        self._unit_rng.shuffle(units)
        b = self.shuffle_block_units
        slices = [units[i : i + b] for i in range(0, len(units), b)]
        self._hint_units(slices[0])
        for k, sl in enumerate(slices):
            if k + 1 < len(slices):
                self._hint_units(slices[k + 1])
            if self.warm_window:
                self._warm_units(sl, k)
            window = np.concatenate([groups[u] for u in sl]).tolist()
            self.rng.shuffle(window)
            # unmap the previous window's pack files: otherwise every process keeps all ~13k files of the store mapped
            # (RSS grows by the touched pages without bound, and mapped pages are evicted less readily than plain cache)
            self._mm.clear()
            yield window

    def _batches_with(self, pool: ThreadPoolExecutor) -> Iterator[Batch]:
        while True:
            yielded = 0
            samples = []
            for window in self._epoch_windows():
                for chunk_start in range(0, len(window), self.batch_size):
                    chunk = window[chunk_start : chunk_start + self.batch_size]
                    # Parse sequentially, outside the pool: get_entry is GIL-bound
                    # (unlike sphn's audio reads), so parsing it on the worker
                    # threads just contends with itself instead of overlapping.
                    chunk_entries = [self.get_entry(i) for i in chunk]
                    got = [s for s in pool.map(self._sample_or_none, chunk_entries) if s is not None]
                    samples.extend(got)
                    # Sort a pool of batches by row length so rows in a batch have similar lengths.
                    pool_size = max(1, self.num_bucket_batches) * self.batch_size
                    if len(samples) < pool_size:
                        continue
                    samples.sort(key=self._row_len)
                    n = len(samples) // self.batch_size
                    batches = [samples[i * self.batch_size : (i + 1) * self.batch_size] for i in range(n)]
                    samples = samples[n * self.batch_size :]
                    if self.shuffle:
                        self.rng.shuffle(batches)
                    for batch in batches:
                        yielded += 1
                        yield self._collate(batch)
            if not yielded:
                raise ValueError(
                    f"no readable samples in {self.jsonl}: every entry failed to load "
                    f"({self._failures} failures). Check the paths in the manifest."
                )

    def _row_len(self, sample: tuple[Any, ...]) -> float:
        """Voice prompt + text tokens + target audio frames: what a row costs after padding."""
        if self.stitch_frames:  # (stitch wav, tokens, prompt latents, tail latents, target frames)
            return sample[2].shape[0] + len(sample[1]) + int(sample[4])
        wav, tokens, _prompt, prompt_samples = sample[:4]
        return (prompt_samples + len(wav)) * self.frame_rate / self.sample_rate + len(tokens)

    def _collate(self, batch: list[tuple[Any, ...]]) -> Batch:
        speaker = None
        if self.speaker_table is not None:
            speaker = torch.stack([s[-1] for s in batch])
            batch = [s[:-1] for s in batch]
        out = self._collate_latent(batch) if self.stitch_frames else self._collate_audio(batch)
        out.speaker = speaker
        return out

    def _collate_audio(self, batch: list[tuple[Any, ...]]) -> Batch:
        wavs, tokens, prompts, prompt_lens = zip(*batch, strict=True)
        max_len = max(len(w) for w in wavs)
        audio = torch.zeros(len(wavs), 1, max_len)
        frames = torch.zeros(len(wavs), dtype=torch.long)
        for b, w in enumerate(wavs):
            audio[b, 0, : len(w)] = torch.from_numpy(w)
            frames[b] = max(1, int(len(w) * self.frame_rate / self.sample_rate))
        max_prompt = max(len(p) for p in prompts)
        voice = torch.zeros(len(prompts), 1, max_prompt)
        for b, pr in enumerate(prompts):
            voice[b, 0, : len(pr)] = torch.from_numpy(pr)
        num_voice_prompt_frames = torch.tensor(
            [max(1, int(n * self.frame_rate / self.sample_rate)) for n in prompt_lens],
            dtype=torch.long,
        )
        return Batch(audio, frames, list(tokens), voice, num_voice_prompt_frames)
