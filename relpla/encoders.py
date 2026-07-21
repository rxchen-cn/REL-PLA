from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from transformers import EsmModel, EsmTokenizer, RobertaModel, RobertaTokenizer


class FrozenProteinEncoder(nn.Module):
    def __init__(self, model_name: str, max_length: int = 1080):
        super().__init__()
        self.model = EsmModel.from_pretrained(model_name)
        self.tokenizer = EsmTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.hidden_size = int(self.model.config.hidden_size)
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, proteins: List[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self.tokenizer(
            proteins,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = self.model(**inputs)
        return out.last_hidden_state.float().cpu(), inputs["attention_mask"].long().cpu()


class FrozenLigandEncoder(nn.Module):
    def __init__(self, model_name: str, max_length: int = 256):
        super().__init__()
        self.model = RobertaModel.from_pretrained(model_name)
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.hidden_size = int(self.model.config.hidden_size)
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, smiles: List[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self.tokenizer(
            smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = self.model(**inputs)
        return out.last_hidden_state.float().cpu(), inputs["attention_mask"].long().cpu()
