"""Weights-folder handling of `from_pretrained` / `say` (no model is loaded)."""

import pytest

pytest.importorskip("torch")


def test_missing_teacher_says_how_to_download_it(tmp_path):
    from donglaotts import DongLaoTTS

    (tmp_path / "pytorch" / "student").mkdir(parents=True)  # a release that only has the student
    with pytest.raises(FileNotFoundError, match=r"--variants student,teacher"):
        DongLaoTTS.from_pretrained(tmp_path, variant="teacher")


def test_say_onnx_rejects_the_teacher():
    from typer.testing import CliRunner

    from donglaotts.cli import app

    r = CliRunner().invoke(
        app, ["say", "x", "--voice", "preset:hoang-nam", "--backend", "onnx", "--variant", "teacher"]
    )
    assert r.exit_code != 0 and "only has the student" in r.output.replace("\n", " ").replace("│", "")
