"""Pronunciation dictionary: matching rules, phoneme entries, reload on change, REST editing."""

import json
import os
from pathlib import Path

import pytest

from donglaotts.lexicon import Lexicon, get_lexicon, set_lexicon

pytest.importorskip("sea_g2p")


@pytest.fixture(autouse=True)
def _reset():
    yield
    set_lexicon(None)


def test_text_replacement_whole_word_ignoring_case():
    lex = Lexicon({"zalo": "da lô", "gửi tin": "nhắn tin"})
    assert lex.apply_text("Zalo, ZALO và zalopay; Gửi  tin nhé") == "da lô, da lô và zalopay; nhắn tin nhé"


def test_phoneme_entry_replaces_exactly_that_word():
    read = lambda s: f"[{s}]"  # noqa: E731
    lex = Lexicon({"otp": "/o t e/", "zalo": "da lô"})
    assert lex.phonemize("gửi mã OTP qua zalo.", read) == "[gửi mã] o t e [qua da lô.]"
    assert lex.phonemize("OTP.", read) == "o t e."  # closing punctuation sticks to the word
    assert Lexicon({}).phonemize("xin chào", read) == "[xin chào]"


def test_validation():
    for bad in ({"": "x"}, {"a": ""}, {"a": 1}):
        with pytest.raises(ValueError):
            Lexicon(bad)


def test_phonemize_uses_the_dictionary_and_follows_the_file(tmp_path):
    from donglaotts import phonemize

    f = tmp_path / "lex.json"
    set_lexicon(f)  # the file does not exist yet: no dictionary
    base = str(phonemize("Gửi qua zalo nhé."))
    f.write_text(json.dumps({"zalo": "da lô"}), encoding="utf-8")
    assert str(phonemize("Gửi qua zalo nhé.")) == str(phonemize("Gửi qua da lô nhé.")) != base
    f.write_text(json.dumps({"zalo": "/zzz/"}), encoding="utf-8")
    os.utime(f, ns=(1, f.stat().st_mtime_ns + 5_000_000_000))  # a new mtime, whatever the file system's resolution
    assert "zzz" in str(phonemize("Gửi qua zalo nhé."))
    f.write_text("{not json", encoding="utf-8")
    os.utime(f, ns=(1, f.stat().st_mtime_ns + 5_000_000_000))
    with pytest.raises(ValueError, match="not valid JSON"):
        get_lexicon()


def test_phonemes_value_is_not_touched():
    from donglaotts import Phonemes

    set_lexicon({"zalo": "da lô"})
    assert Phonemes("zalo") == "zalo"  # a Phonemes value is spoken as it is; _encode_text skips the dictionary


WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "v1"


@pytest.mark.skipif(not (WEIGHTS / "pytorch" / "phonemes.json").exists(), reason="no weights/v1")
def test_onnx_frontend_applies_it():
    from donglaotts.onnx.frontend import PhonemeFrontend

    fe = PhonemeFrontend(WEIGHTS / "pytorch" / "phonemes.json")
    before = fe.encode("Gửi qua zalo nhé.").tolist()
    set_lexicon({"zalo": "da lô"})
    assert fe.encode("Gửi qua zalo nhé.").tolist() != before
    assert fe.encode("Gửi qua zalo nhé.").tolist() == fe.encode("Gửi qua da lô nhé.").tolist()


@pytest.mark.skipif(not (WEIGHTS / "pytorch" / "student" / "model.safetensors").exists(), reason="no weights/v1")
def test_rest_edit_and_apply(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from donglaotts.serve.app import create_app

    f = tmp_path / "lexicon.json"
    c = TestClient(
        create_app(
            str(WEIGHTS), ["student"], device="cpu", voices_dir=str(tmp_path / "v"), outputs_dir="", lexicon=str(f)
        )
    )
    assert c.get("/api/lexicon").json()["entries"] == {}
    r = c.put("/api/lexicon", json={"entries": {"zalo": "da lô", "OTP": "/o t e/"}})
    assert r.status_code == 200 and json.loads(f.read_text(encoding="utf-8")) == {"zalo": "da lô", "OTP": "/o t e/"}
    ph = c.post("/api/phonemize", data={"text": "Qua zalo nhé."}).json()["phonemes"]
    assert ph == c.post("/api/phonemize", data={"text": "Qua da lô nhé."}).json()["phonemes"]
    assert c.put("/api/lexicon", json={"entries": {"a": ""}}).status_code == 400
    assert c.get("/api/lexicon").json()["entries"] == {
        "zalo": "da lô",
        "OTP": "/o t e/",
    }  # a rejected edit changes nothing


def test_torch_synthesize_paths_use_the_dictionary(monkeypatch):
    """`synthesize` and `synthesize_batch` must read the dictionary too (they once skipped it; only `stream` used it)."""
    torch = pytest.importorskip("torch")
    from donglaotts import inference
    from donglaotts.inference import DongLaoTTS

    class Tok:
        dropped = 0

        def encode(self, text):
            return [ord(c) % 90 for c in str(text)]

    class Stop(Exception):
        pass

    def generate(model, rows, *a, **k):
        seen.append(rows[0].tolist())
        raise Stop

    seen: list[list[int]] = []
    tts = object.__new__(DongLaoTTS)
    tts.tokenizer, tts.device, tts.frame_rate = Tok(), torch.device("cpu"), 12.5
    from types import SimpleNamespace

    tts.flow_lm = None
    tts._lock = __import__("threading").RLock()
    tts.config = SimpleNamespace(default_temperature=0.5, default_cfg_coef=1.0, default_eos_threshold=-4)
    monkeypatch.setattr(inference, "generate", generate)
    set_lexicon({"zalo": "da lô"})
    for call in (
        lambda: tts._synthesize_one("Tải Zalo", torch.zeros(1, 64), 0.5, 1.0, -4, 2, 5),
        lambda: tts.synthesize_batch(["Tải Zalo"], torch.zeros(1, 64)),
    ):
        with pytest.raises(Stop):
            call()
    assert seen[0] == seen[1]
    assert seen[0] != [ord(c) % 90 for c in "Tải Zalo."]  # the word was respelled
