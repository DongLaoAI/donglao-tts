"""Release plumbing: HF repo naming/layout (hub.py) and model-card templates (scripts/prepare_hf.py)."""

import importlib.util
from pathlib import Path

import pytest

from donglaotts import hub

ROOT = Path(__file__).resolve().parents[1]


def _prepare_hf():
    spec = importlib.util.spec_from_file_location("prepare_hf", ROOT / "scripts" / "prepare_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repo_id():
    assert hub.repo_id("o/DongLao-TTS-v1", "pytorch") == "o/DongLao-TTS-v1"
    assert hub.repo_id("o/DongLao-TTS-v1", "f16-gguf") == "o/DongLao-TTS-v1-f16-gguf"
    assert hub.repo_id("o/DongLao-TTS-v1", "gguf") == "o/DongLao-TTS-v1-f16-gguf"
    with pytest.raises(ValueError):
        hub.repo_id("o/x", "bogus")


def test_download_release_layout(tmp_path, monkeypatch):
    from donglaotts import _hf

    calls = []
    monkeypatch.setattr(_hf, "snapshot_download", lambda **kw: calls.append(kw))
    hub.download_release("o/B", tmp_path, ["pytorch", "onnx", "q8_0-gguf"], ["student", "teacher"])
    by_repo = {c["repo_id"]: c for c in calls}
    assert set(by_repo) == {"o/B", "o/B-onnx", "o/B-q8_0-gguf"}
    assert (
        "teacher/model.safetensors" in by_repo["o/B"]["allow_patterns"]
        and "codec/*" in by_repo["o/B"]["allow_patterns"]
    )
    assert not any("checkpoint.pt" in x for x in by_repo["o/B"]["allow_patterns"])
    assert by_repo["o/B"]["local_dir"] == str(tmp_path / "pytorch")
    assert by_repo["o/B-onnx"]["local_dir"] == str(tmp_path / "onnx" / "student")
    assert by_repo["o/B-q8_0-gguf"]["local_dir"] == str(tmp_path / "gguf" / "student")


def test_model_cards_render_in_both_languages():
    m = _prepare_hf()
    common = dict(OWNER="o", BASE="o/DongLao-TTS-v1")
    gguf = dict(
        common, PRECISION="f16", SIZE="1", RTF="1", FIRST="1", RAM="1", PRECISION_NOTE_EN="n", PRECISION_NOTE_VI="n"
    )
    for tpl, vals in (("DongLao-TTS-v1", common), ("onnx", common), ("gguf", gguf)):
        for lang in ("en", "vi"):
            text = m.render(f"{tpl}.{lang}.md", lang, vals)  # asserts no unresolved {{...}}
            assert "\n# " in text


def test_bilingual_docs_pair_up():
    for en in sorted((ROOT / "docs").glob("*.md")):
        assert (ROOT / "docs" / "vi" / en.name).exists(), en.name
        assert "vi/" + en.name in en.read_text(encoding="utf-8").split("\n", 1)[0]
    assert (ROOT / "README.vi.md").exists()  # README.md is English, README.vi.md Vietnamese
    assert (ROOT / "CONTRIBUTING.en.md").exists()
    assert (ROOT / "cpp" / "README.en.md").exists()


def test_checkpoints_come_from_the_main_repo(tmp_path, monkeypatch):
    from donglaotts import _hf

    calls = []
    monkeypatch.setattr(_hf, "snapshot_download", lambda **kw: calls.append(kw))
    hub.download_release("o/B", tmp_path, ["checkpoints"], ["student", "teacher"])
    assert calls[0]["repo_id"] == "o/B"
    assert calls[0]["allow_patterns"] == ["student/checkpoint.pt", "teacher/checkpoint.pt"]


def test_cards_vietnamese_default_with_samples_and_citation(tmp_path):
    import json

    m = _prepare_hf()
    manifest = json.loads((ROOT / "hf" / "samples" / "samples.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"vi", "en", "mix"}
    for voices in manifest.values():
        for v in voices:
            assert (ROOT / "hf" / "samples" / v["ref"]).exists()
            assert v["clones"] and all((ROOT / "hf" / "samples" / c["file"]).exists() for c in v["clones"])
    out = tmp_path / "out"
    out.mkdir()
    m.write_cards(out, "DongLao-TTS-v1", dict(OWNER="o", BASE="o/DongLao-TTS-v1"))
    vi, en = (out / "README.md").read_text(encoding="utf-8"), (out / "README.en.md").read_text(encoding="utf-8")
    assert "## Giới thiệu" in vi and "## Introduction" in en
    assert "[English](README.en.md)" in vi and "[Tiếng Việt](README.md)" in en
    for text in (vi, en):
        assert text.count("<audio") == 6 and "resolve/main/samples/vi/ref_1.wav" in text
        assert "Y Hop Nguyen and Van Toi Giap and Nhat Nam Mai" in text
        for link in ("arxiv.org/abs/2509.06926", "github.com/kyutai-labs/pocket-tts", "huggingface.co/OPPOer/CuteTTS"):
            assert link in text
        for col in ("RTF", "VRAM", "RAM"):
            assert col in text


def test_every_card_has_voice_prompt_guide_and_python_api():
    m = _prepare_hf()
    common = dict(OWNER="o", BASE="o/DongLao-TTS-v1")
    gguf = dict(
        common, PRECISION="f16", SIZE="1", RTF="1", FIRST="1", RAM="1", PRECISION_NOTE_EN="n", PRECISION_NOTE_VI="n"
    )
    for tpl, vals in (("DongLao-TTS-v1", common), ("onnx", common), ("gguf", gguf)):
        vi, en = m.render(f"{tpl}.vi.md", "vi", vals), m.render(f"{tpl}.en.md", "en", vals)
        assert "## Tạo voice prompt" in vi and "## API Python" in vi
        assert "## Create a voice prompt" in en and "## Python API" in en
        assert "save_voice" in vi and "save_voice" in en or tpl == "gguf"


def test_v2_model_cards_render():
    m = _prepare_hf()
    sizes = dict(SIZE_PT="1", SIZE_ONNX="1", SIZE_F32="1", SIZE_F16="1", SIZE_Q8="1", SIZE="1", PRECISION="f16")
    vals = dict(OWNER="o", BASE="o/DongLao-TTS-v2", **sizes)
    for tpl in ("DongLao-TTS-v2", "onnx-v2", "gguf-v2"):
        for lang in ("en", "vi"):
            text = m.render(f"{tpl}.{lang}.md", lang, vals)
            assert "\n# DongLao-TTS v2" in text and "CC BY-NC 4.0" in text and "license: mit" in text
            assert "DongLaoTTS.load_voice" not in text  # the class method returns a v1 voice
