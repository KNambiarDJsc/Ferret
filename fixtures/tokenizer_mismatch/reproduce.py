"""Reproduction: TOKENIZER_MODEL_MISMATCH.

Tokens were added to the tokenizer (vocab_size grew) but the model's input
embedding table was never resized, so some token ids can't be embedded.
"""

import sys

import torch
import torch.nn as nn

from ferret.checks.base import CheckContext
from ferret.checks.tokenizer import check_tokenizer_model_mismatch
from ferret.config import FerretConfig


class FakeTokenizer:
    vocab_size = 32100  # grew after adding special tokens


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(32000, 8)  # never resized to match tokenizer

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)


ctx = CheckContext(config=FerretConfig.default(), tokenizer=FakeTokenizer(), model=TinyModel())
findings = check_tokenizer_model_mismatch(ctx)

failed = [f for f in findings if f.status == "failed"]
for f in findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
