"""Block shuffle of the packed store: windows of pack files, same unit order in every loader process."""

import json
from pathlib import Path

from donglaotts.training.dataloader.loader import DataLoader
from donglaotts.training.dataloader.manifest import LazyEntries


def _manifest(tmp: Path, units: int = 10, rows: int = 7) -> Path:
    lines = []
    for u in range(units):
        for j in range(rows):
            lines.append(
                json.dumps(
                    {
                        "duration": 1.0,
                        "transcript": f"t{u}_{j}",
                        "speaker": "s",
                        "words": [],
                        "path": f"{u}/{j}",
                        "pack": 100 + 3 * u,
                        "lat": [0, 5],
                        "stitch": {},
                    }
                )
            )
    p = tmp / "train_packed.jsonl"
    p.write_text("\n".join(lines) + "\n")
    (tmp / "train_packed.meta.json").write_text(json.dumps({"pack": True, "stitch_frames": 12, "latent_dim": 64}))
    return p


def _loader(p, rank, world, seed, block_seed=7, units=3):
    return DataLoader(
        str(p),
        lambda t: [1],
        4,
        24000,
        12.5,
        30.0,
        5.0,
        rank,
        world,
        seed=seed,
        shuffle=True,
        shuffle_block_units=units,
        block_seed=block_seed,
    )


def test_pack_ids_sidecar_follows_the_rank_stride(tmp_path):
    p = _manifest(tmp_path)
    e = LazyEntries(str(p), 1, 3)
    ids = e.pack_ids()
    assert len(ids) == len(e) and (tmp_path / "train_packed.jsonl.packs.npy").exists()
    assert all(json.loads(e[i])["pack"] == int(ids[i]) for i in range(len(e)))


def test_windows_cover_every_row_once_and_group_units(tmp_path):
    p = _manifest(tmp_path)
    ld = _loader(p, 0, 1, seed=0)
    ld._hint_units = lambda units: None
    wins = list(ld._epoch_windows())
    assert [len(w) for w in wins] == [21, 21, 21, 7]  # 10 units, windows of 3 units (7 rows each)
    assert sorted(i for w in wins for i in w) == list(range(70))
    for w in wins:
        assert len({json.loads(ld.entries[i])["pack"] for i in w}) <= 3
        assert len(w) == 0 or w != sorted(w)  # rows shuffled inside the window


def test_loader_processes_follow_the_same_windows(tmp_path):
    p = _manifest(tmp_path)
    packs = []
    for rank in range(2):  # two loader processes, different row seeds
        ld = _loader(p, rank, 2, seed=rank, block_seed=11)
        ld._hint_units = lambda units: None
        packs.append([{json.loads(ld.entries[i])["pack"] for i in w} for w in ld._epoch_windows()])
    assert packs[0] == packs[1]  # identical unit sets per window
    ld = _loader(p, 0, 1, seed=0, block_seed=12)
    ld._hint_units = lambda units: None
    other = [{json.loads(ld.entries[i])["pack"] for i in w} for w in ld._epoch_windows()]
    assert other != packs[0]  # another seed, another order


def test_hints_next_window_while_training_on_the_current_one(tmp_path):
    p = _manifest(tmp_path)
    ld = _loader(p, 0, 1, seed=0)
    ld.latents_root = tmp_path
    seen = []
    ld._hint_units = lambda units: seen.append(list(units))
    it = ld._epoch_windows()
    next(it)
    assert len(seen) == 2  # window 0 and window 1 requested before window 0 is used
    next(it)
    assert len(seen) == 3
    assert not set(seen[0]) & set(seen[1])


def test_plain_shuffle_is_unchanged(tmp_path):
    p = _manifest(tmp_path)
    ld = DataLoader(str(p), lambda t: [1], 4, 24000, 12.5, 30.0, 5.0, 0, 1, seed=0, shuffle=True)
    wins = list(ld._epoch_windows())
    assert len(wins) == 1 and sorted(wins[0]) == list(range(70))
