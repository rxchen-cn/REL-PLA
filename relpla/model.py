from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ModelConfig, PromptConfig


def _to_torch_dtype(name: str) -> torch.dtype:
    name = name.lower()
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        encoder_hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_size)
        self.encoder_norm = nn.LayerNorm(encoder_hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
            kdim=encoder_hidden_size,
            vdim=encoder_hidden_size,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        key_padding_mask = None
        if encoder_attention_mask is not None:
            key_padding_mask = encoder_attention_mask == 0

        attn_out, _ = self.cross_attn(
            query=self.query_norm(query_tokens),
            key=self.encoder_norm(encoder_hidden_states),
            value=self.encoder_norm(encoder_hidden_states),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query_tokens = query_tokens + self.out_dropout(attn_out)
        query_tokens = query_tokens + self.ffn(self.ffn_norm(query_tokens))
        return query_tokens


class LearnedTokenAbstractor(nn.Module):
    def __init__(
        self,
        encoder_hidden_size: int,
        llm_hidden_size: int,
        num_queries: int,
        num_layers: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float,
        append_eos_token: bool,
    ) -> None:
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, encoder_hidden_size) * 0.02)
        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    hidden_size=encoder_hidden_size,
                    encoder_hidden_size=encoder_hidden_size,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=intermediate_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_proj = nn.Linear(encoder_hidden_size, llm_hidden_size)
        self.append_eos_token = append_eos_token
        self.eos_token = (
            nn.Parameter(torch.randn(1, 1, llm_hidden_size) * 0.02) if append_eos_token else None
        )

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        query_tokens = self.query_tokens.expand(encoder_hidden_states.shape[0], -1, -1)
        for layer in self.layers:
            query_tokens = layer(query_tokens, encoder_hidden_states, encoder_attention_mask)
        query_tokens = self.output_proj(query_tokens)
        if self.eos_token is not None:
            eos = self.eos_token.expand(query_tokens.shape[0], -1, -1)
            query_tokens = torch.cat([query_tokens, eos], dim=1)
        return query_tokens


class RelPLARegressor(nn.Module):
    def __init__(self, model_cfg: ModelConfig, prompt_cfg: PromptConfig) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.prompt_cfg = prompt_cfg

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.llm_path, use_fast=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.llm_path, use_fast=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_cfg.llm_path,
            torch_dtype=_to_torch_dtype(model_cfg.torch_dtype),
        )
        hidden_size = int(self.llm.config.hidden_size)
        if model_cfg.lora_enable:
            self._apply_lora(model_cfg)
        if model_cfg.freeze_llm and not model_cfg.lora_enable:
            for p in self.llm.parameters():
                p.requires_grad = False

        self.hidden_size = hidden_size
        self.protein_abstractor = LearnedTokenAbstractor(
            encoder_hidden_size=1280,
            llm_hidden_size=hidden_size,
            num_queries=model_cfg.protein_num_queries,
            num_layers=model_cfg.protein_abstractor_layers,
            num_attention_heads=model_cfg.protein_abstractor_heads,
            intermediate_size=model_cfg.protein_abstractor_intermediate_size,
            dropout=model_cfg.abstractor_dropout,
            append_eos_token=model_cfg.append_modality_eos,
        )
        self.ligand_abstractor = LearnedTokenAbstractor(
            encoder_hidden_size=384,
            llm_hidden_size=hidden_size,
            num_queries=model_cfg.ligand_num_queries,
            num_layers=model_cfg.ligand_abstractor_layers,
            num_attention_heads=model_cfg.ligand_abstractor_heads,
            intermediate_size=model_cfg.ligand_abstractor_intermediate_size,
            dropout=model_cfg.abstractor_dropout,
            append_eos_token=model_cfg.append_modality_eos,
        )
        self.reg_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(model_cfg.reg_head_dropout),
            nn.Linear(hidden_size // 4, 1),
        )

    def _llm_embed_dtype(self) -> torch.dtype:
        return self.llm.get_input_embeddings().weight.dtype

    def _reg_head_dtype(self) -> torch.dtype:
        return next(self.reg_head.parameters()).dtype

    def _apply_lora(self, model_cfg: ModelConfig) -> None:
        try:
            from peft import LoraConfig, get_peft_model
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "peft is required for LoRA. Install peft or disable lora_enable."
            ) from exc

        lora_cfg = LoraConfig(
            r=model_cfg.lora_r,
            lora_alpha=model_cfg.lora_alpha,
            lora_dropout=model_cfg.lora_dropout,
            target_modules=model_cfg.lora_target_modules,
            task_type="CAUSAL_LM",
            bias="none",
        )
        self.llm = get_peft_model(self.llm, lora_cfg)

    def format_affinity_text(self, y: float) -> str:
        value = self.prompt_cfg.affinity_text_format.format(float(y))
        return f"{self.prompt_cfg.affinity_prefix}{value}"

    def format_similarity_text(self, s: float) -> str:
        value = self.prompt_cfg.similarity_text_format.format(float(s))
        return f"{self.prompt_cfg.similarity_prefix}{value}"

    def _encode_text_ids(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _embed_ids(self, ids: Sequence[int], device: torch.device) -> torch.Tensor:
        if len(ids) == 0:
            return torch.empty(0, self.hidden_size, device=device)
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
        embed = self.llm.get_input_embeddings()(input_ids)
        return embed[0]

    def _abstract_complex(
        self,
        protein_hidden_states: torch.Tensor,
        protein_attention_mask: torch.Tensor,
        ligand_hidden_states: torch.Tensor,
        ligand_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        protein_tokens = self.protein_abstractor(protein_hidden_states, protein_attention_mask)
        ligand_tokens = self.ligand_abstractor(ligand_hidden_states, ligand_attention_mask)
        return torch.cat([protein_tokens, ligand_tokens], dim=1)

    def build_prompt_tensors(
        self,
        query_tokens: torch.Tensor,
        neighbor_tokens: torch.Tensor,
        neighbor_y: torch.Tensor,
        neighbor_s: torch.Tensor,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        bsz, k, _, _ = neighbor_tokens.shape
        llm_dtype = self._llm_embed_dtype()
        prompt_embeds: List[torch.Tensor] = []
        lengths: List[int] = []

        for b in range(bsz):
            parts: List[torch.Tensor] = []
            if self.prompt_cfg.use_bos_token:
                bos = getattr(self.tokenizer, "bos_token_id", None)
                if bos is not None:
                    parts.append(self._embed_ids([bos], device))

            parts.append(self._embed_ids(self._encode_text_ids(self.prompt_cfg.header_text), device))

            for i in range(k):
                parts.append(self._embed_ids(self._encode_text_ids(f"[Reference {i + 1}]\n"), device))
                parts.append(neighbor_tokens[b, i].to(dtype=llm_dtype))
                parts.append(self._embed_ids(self._encode_text_ids("\n"), device))
                aff_text = self.format_affinity_text(float(neighbor_y[b, i].item()))
                sim_text = self.format_similarity_text(float(neighbor_s[b, i].item()))
                line_text = f"{aff_text} {sim_text}\n\n"
                parts.append(self._embed_ids(self._encode_text_ids(line_text), device))

            parts.append(self._embed_ids(self._encode_text_ids(self.prompt_cfg.query_text), device))
            parts.append(query_tokens[b].to(dtype=llm_dtype))
            parts.append(self._embed_ids(self._encode_text_ids("\n" + self.prompt_cfg.affinity_prefix), device))

            one = torch.cat(parts, dim=0)
            prompt_embeds.append(one)
            lengths.append(one.shape[0])

        max_len = max(lengths)
        embed_batch = torch.zeros(
            bsz,
            max_len,
            self.hidden_size,
            dtype=llm_dtype,
            device=device,
        )
        attn = torch.zeros(bsz, max_len, dtype=torch.long, device=device)
        for i, one in enumerate(prompt_embeds):
            length = one.shape[0]
            embed_batch[i, :length] = one
            attn[i, :length] = 1

        return {
            "inputs_embeds": embed_batch,
            "attention_mask": attn,
            "lengths": torch.tensor(lengths, dtype=torch.long, device=device),
        }

    def forward(
        self,
        query_h_p: torch.Tensor,
        query_h_l: torch.Tensor,
        query_m_p: torch.Tensor,
        query_m_l: torch.Tensor,
        neighbor_h_p: torch.Tensor,
        neighbor_h_l: torch.Tensor,
        neighbor_m_p: torch.Tensor,
        neighbor_m_l: torch.Tensor,
        neighbor_y: torch.Tensor,
        neighbor_s: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = query_h_p.device
        bsz, k, _, _ = neighbor_h_p.shape

        query_tokens = self._abstract_complex(
            protein_hidden_states=query_h_p,
            protein_attention_mask=query_m_p,
            ligand_hidden_states=query_h_l,
            ligand_attention_mask=query_m_l,
        )

        neigh_tokens = self._abstract_complex(
            protein_hidden_states=neighbor_h_p.reshape(bsz * k, neighbor_h_p.shape[2], neighbor_h_p.shape[3]),
            protein_attention_mask=neighbor_m_p.reshape(bsz * k, neighbor_m_p.shape[2]),
            ligand_hidden_states=neighbor_h_l.reshape(bsz * k, neighbor_h_l.shape[2], neighbor_h_l.shape[3]),
            ligand_attention_mask=neighbor_m_l.reshape(bsz * k, neighbor_m_l.shape[2]),
        ).reshape(bsz, k, -1, self.hidden_size)

        prompt = self.build_prompt_tensors(
            query_tokens=query_tokens,
            neighbor_tokens=neigh_tokens,
            neighbor_y=neighbor_y,
            neighbor_s=neighbor_s,
            device=device,
        )

        out = self.llm(
            inputs_embeds=prompt["inputs_embeds"],
            attention_mask=prompt["attention_mask"],
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        last_hidden = out.hidden_states[-1]
        last_idx = prompt["attention_mask"].sum(dim=1) - 1
        pooled = last_hidden[torch.arange(last_hidden.shape[0], device=device), last_idx]
        pooled = pooled.to(dtype=self._reg_head_dtype())

        pred = self.reg_head(pooled).squeeze(-1)
        ret: Dict[str, torch.Tensor] = {"pred": pred}
        if labels is not None:
            ret["loss"] = F.mse_loss(pred, labels)
        return ret
