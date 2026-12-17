"""Text side of the model: a lookup table over phoneme ids (the front end is `donglaotts.phoneme`)."""

import torch
from torch import nn

from donglaotts.phoneme import PhonemeTokenizer


class LUTConditioner(nn.Module):
    """Phoneme lookup table.

    Args:
        n_bins: number of phoneme symbols (one extra row is the padding id).
        tokenizer_path: json {"symbols": [...]} of the phoneme vocabulary.
        dim: embedding width (the backbone's d_model).
    """

    def __init__(self, n_bins: int, tokenizer_path: str, dim: int):
        super().__init__()
        self.dim = dim
        self.tokenizer = PhonemeTokenizer(n_bins, tokenizer_path)
        self.embed = nn.Embedding(n_bins + 1, dim)  # n_bins + 1 for padding

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed(tokens)
