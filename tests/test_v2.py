"""DongLao-TTS v2 (speaker embedding): voice format, training/inference agreement, speaker tables. Needs no weights."""

import json
import random
from functools import partial

import numpy as np
import pytest
import torch

from donglaotts.models.sampling import generate
from donglaotts.training.args import TrainArgs
from donglaotts.training.modules.builders import build_flow_lm, load_model_config
from donglaotts.training.modules.conditioner import build_sequences_with_conditions
from donglaotts.training.modules.model import TrainableTTS
from donglaotts.training.modules.samplers import LSD, lsd_decode
from donglaottsv2.speaker_table import SpeakerTable, crop_plan
from donglaottsv2.voice import SPEAKER_ROWS, check_voice, pack_voice, split_voice

TINY = {
    "flow_lm.transformer.d_model": 64,
    "flow_lm.transformer.dim_feedforward": 128,
    "flow_lm.transformer.num_heads": 4,
    "flow_lm.transformer.num_layers": 2,
    "flow_lm.flow.dim": 64,
    "flow_lm.flow.depth": 2,
    "flow_lm.lookup_table.dim": 64,
    "flow_lm.lookup_table.n_bins": 4,
}


def _tiny(tmp_path) -> TrainableTTS:
    (tmp_path / "phonemes.json").write_text(json.dumps({"symbols": [" ", ".", "a", "b"]}))
    torch.manual_seed(0)
    fl = build_flow_lm(load_model_config("v2/teacher.yaml", TINY, tmp_path))
    for p in fl.parameters():  # random everywhere, zero-initialised layers included: every path must matter
        torch.nn.init.normal_(p, std=0.05)
    fl.emb_mean.zero_()
    fl.emb_std.fill_(1.0)
    return TrainableTTS(fl, LSD(), TrainArgs()).eval()


def _voice(seed: int, frames: int = 7) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(pack_voice(rng.standard_normal(256), rng.standard_normal((frames, 64))))


def test_voice_format():
    voice = _voice(0)
    speaker, latents = split_voice(voice)
    assert voice.shape == (SPEAKER_ROWS + 7, 64) and speaker.shape == (256,) and latents.shape == (7, 64)
    assert abs(float(speaker.norm()) - 1.0) < 1e-5
    with pytest.raises(ValueError):  # a v1 voice (latents only) is refused
        check_voice(3.0 * torch.randn(50, 64))


@torch.no_grad()
def test_training_sequences_match_inference(tmp_path):
    """Teacher forcing the generated latents must reproduce them: same prefix (speaker token included) and head."""
    model = _tiny(tmp_path)
    fl = model.flow_lm
    tokens = [torch.tensor([2, 0, 3, 1])]
    voice = _voice(1)
    speaker, latents = split_voice(voice)
    noises: list[torch.Tensor] = []
    out = generate(fl, tokens, [voice], max_frames=6, temp=0.5, eos_threshold=1e9, noises=noises)[0]
    assert out.shape == (6, 64)
    z = model.backbone_z(fl, out[None], tokens, latents[None], None, cfg_dropout=False, speaker=speaker[None])
    prev = torch.cat([torch.zeros(1, 64), out[:-1]])  # the head reads the frame before (none for the first)
    head = partial(fl.flow_net, z[0], spk=speaker[None].expand(6, -1), prev=prev)
    again = lsd_decode(head, torch.cat(noises), 1)
    assert float((again - out).abs().max()) < 1e-4
    other = split_voice(_voice(2))[0]
    changed = lsd_decode(partial(fl.flow_net, z[0], spk=other[None].expand(6, -1), prev=prev), torch.cat(noises), 1)
    assert float((changed - out).abs().max()) > 1e-3  # the head does read the speaker


@torch.no_grad()
def test_prefix_has_separators(tmp_path):
    model = _tiny(tmp_path)
    fl = model.flow_lm
    tokens, voice = torch.tensor([2, 3, 1]), _voice(1)
    speaker, latents = split_voice(voice)
    text = fl.text_prefix(fl.conditioner(tokens[None])[0])
    infer = torch.cat([fl.bos_before_voice[0], fl.voice_prefix(voice), text])
    assert infer.shape[0] == 1 + 2 + 7 + 1 + 3 + 1  # bos, speaker + end, voice + end, text + end
    x, lengths, _ = build_sequences_with_conditions(
        model.args, torch.zeros(1, 2, 64), [tokens], latents[None], False, fl, speaker=speaker[None]
    )
    assert int(lengths) == infer.shape[0]
    torch.testing.assert_close(x[0, : int(lengths)], infer)
    x, lengths, _ = build_sequences_with_conditions(
        model.args, torch.zeros(1, 2, 64), [tokens], latents[None], False, fl, force_null=True, speaker=speaker[None]
    )
    assert int(lengths) == 1  # the CFG null branch is [bos] alone


def test_forward_uses_speaker_and_requires_it(tmp_path):
    model = _tiny(tmp_path).train()
    model.args.voice_dropout = model.args.text_dropout = 0.0
    latents, mask = torch.randn(2, 5, 64), torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    tokens = [torch.tensor([2, 3]), torch.tensor([3, 1, 2])]
    prompt, speaker = torch.randn(2, 4, 64), torch.nn.functional.normalize(torch.randn(2, 256), dim=-1)
    loss, _ = model(latents, mask, tokens, prompt, speaker=speaker)
    loss.backward()
    fl = model.flow_lm
    assert float(fl.lm_speaker_proj.weight.grad.abs().sum()) > 0
    assert float(fl.flow_net.spk_final.weight.grad.abs().sum()) > 0
    for p in (fl.spk_end_emb, fl.voice_end_emb, fl.text_end_emb, fl.flow_net.prev_fusion.cond_proj.weight):
        assert float(p.grad.abs().sum()) > 0
    with pytest.raises(ValueError):
        model(latents, mask, tokens, prompt)


def test_speaker_table_takes_another_utterance(tmp_path):
    emb = np.zeros((4, 2, 8), np.float16)
    for row, axis in ((0, 0), (1, 1), (2, 2)):  # row 3 (its own speaker) failed: all zeros
        emb[row, :, axis] = 1.0
    np.save(tmp_path / "t.emb.npy", emb)
    np.save(tmp_path / "t.spk.npy", np.array([0, 0, 1, 2], np.int32))
    table = SpeakerTable(str(tmp_path / "t"))
    rng = random.Random(0)
    assert len(table) == 4
    for _ in range(10):
        assert int(table.sample(0, rng).argmax()) == 1  # the other utterance of speaker 0
        assert int(table.sample(2, rng).argmax()) == 2  # one utterance: its own crops
    assert float(table.sample(3, rng).norm()) == 0.0


def test_crop_plan():
    assert crop_plan(16000, 16000, 3, "a", 0) == [(0, 16000)] * 3
    plan = crop_plan(16000 * 20, 16000, 4, "a", 0)
    assert plan == crop_plan(16000 * 20, 16000, 4, "a", 0)
    assert all(3 * 16000 <= n <= 10 * 16000 and start + n <= 16000 * 20 for start, n in plan)
