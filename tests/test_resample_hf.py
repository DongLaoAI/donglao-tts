"""numpy resampler (same output as SciPy) and the stdlib Hugging Face downloader (no network: the HTTP layer is faked)."""

import hashlib
import io
import json
import math

import numpy as np
import pytest

from donglaotts import _hf
from donglaotts.resample import resample


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000])
def test_resample_matches_scipy(sr):
    signal = pytest.importorskip("scipy.signal")
    t = np.arange(sr * 2) / sr
    x = (0.5 * np.sin(2 * np.pi * 330 * t) + 0.1 * np.sin(2 * np.pi * 2100 * t)).astype(np.float32)
    g = math.gcd(sr, 24000)
    ref = signal.resample_poly(x, 24000 // g, sr // g).astype(np.float32)
    got = resample(x, sr, 24000)
    assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-5


def test_resample_same_rate_is_identity():
    x = np.random.default_rng(0).normal(size=100).astype(np.float32)
    assert resample(x, 24000, 24000) is not None and np.array_equal(resample(x, 24000, 24000), x)


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_snapshot_download_filters_resumes_and_checks(tmp_path, monkeypatch):
    big = b"x" * 1000
    files = {"a/model.bin": big, "a/other.txt": b"hi", "README.md": b"card"}
    api = {
        "siblings": [
            {
                "rfilename": k,
                "size": len(v),
                "lfs": {"sha256": hashlib.sha256(v).hexdigest()} if k.endswith(".bin") else None,
            }
            for k, v in files.items()
        ]
    }
    fetched = []

    def fake_open(url, headers=None, retries=4):
        if "/api/models/" in url:
            return _Resp(json.dumps(api).encode())
        name = url.split("/resolve/main/")[1]
        fetched.append(name)
        return _Resp(files[name])

    monkeypatch.setattr(_hf, "_open", fake_open)
    out = _hf.snapshot_download("o/n", allow_patterns=["a/*.bin", "README*"], local_dir=tmp_path)
    assert (tmp_path / "a" / "model.bin").read_bytes() == big and (tmp_path / "README.md").exists()
    assert not (tmp_path / "a" / "other.txt").exists() and out == str(tmp_path)
    assert not list(tmp_path.rglob("*.part"))
    fetched.clear()
    _hf.snapshot_download("o/n", allow_patterns=["a/*.bin", "README*"], local_dir=tmp_path)
    assert fetched == []  # present with the right size: nothing is fetched again


def test_snapshot_download_rejects_bad_ids_and_paths(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        _hf.list_files("not a repo")
    api = {"siblings": [{"rfilename": "../evil.txt", "size": 1, "lfs": None}]}
    monkeypatch.setattr(_hf, "_open", lambda *a, **k: _Resp(json.dumps(api).encode()))
    with pytest.raises(ValueError, match="unsafe"):
        _hf.snapshot_download("o/n", local_dir=tmp_path / "x")
